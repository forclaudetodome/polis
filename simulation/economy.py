"""The POLIS macroeconomic model.

A quarterly, aggregate, stock-flow-aware model of a small open economy with:
  * 100 household percentile groups (reported as deciles)
  * a business sector with six ownership-relevant sectors
  * government (spending lines, transfers, the full tax system, debt)
  * a central bank (Taylor rule or government-set rate, QE)
  * a simplified external sector
Flows are annualised £bn; stocks are £bn.  Real quantities are in base-year
(2026) prices.  All behaviour comes from explicit equations documented in
MODEL_DOCUMENTATION.md.  No AI or external service is used.
"""
from __future__ import annotations

import copy
import math
from collections import deque
from typing import Dict, List, Optional

import numpy as np

from presets.governments import reference_policy
from simulation import businesses as biz
from simulation import external_sector as ext
from simulation import government as gov
from simulation import households as hh
from simulation import inflation as infl
from simulation import labour_market as lab
from simulation import monetary_policy as mon
from simulation import taxation as tax
from simulation.params import CALIBRATION, default_params
from simulation.policy import POLICY_DEFS, SECTORS, SPENDING_LINES, describe_value, validate_policy
from simulation.shocks import SHOCK_TYPES, Shock, aggregate_effects, draw_random_shocks, noise_series

START_YEAR = 2027
HH_PER_GROUP = CALIBRATION["households"] * 1e6 / hh.N


def quarter_label(t: int) -> str:
    return f"{START_YEAR + t // 4}Q{t % 4 + 1}"


def _soft_clip(x, limit):
    return limit * math.tanh(x / limit)


class Economy:
    """Run with `step()`; read results from `history` (list of dicts) and `events`."""

    def __init__(self, policy: dict, params: Optional[dict] = None, seed: int = 42,
                 random_shocks: bool = False, start_mode: str = "common", horizon: int = 160,
                 manual_shocks: Optional[List[Shock]] = None, noise: bool = True,
                 government_name: str = "Custom"):
        self.prm = default_params()
        if params:
            self.prm.update(params)
        self.seed = int(seed)
        self.horizon = int(horizon)
        self.random_shocks_enabled = bool(random_shocks)
        self.noise_enabled = bool(noise)
        self.government_name = government_name
        self.start_mode = start_mode
        self.ref = validate_policy(reference_policy())
        self.policy = validate_policy(policy)
        self.initial_policy = copy.deepcopy(self.policy)
        self.manual_shocks: List[Shock] = list(manual_shocks or [])
        self.random_shocks: List[Shock] = draw_random_shocks(self.seed, self.horizon + 400) if random_shocks else []
        self.noise = noise_series(self.seed, self.horizon + 400)
        self.events: List[dict] = []
        self.history: List[dict] = []
        self.policy_schedule: List[dict] = []
        self.t = 0
        self._calibrate()
        # The new government inherits the reference (UK-style) settings and
        # implements its programme: ownership changes are paid for, prices react
        # to indirect-tax changes and budgets phase in.
        target_policy = self.policy
        self.policy = copy.deepcopy(self.ref)
        self._prev_policy = copy.deepcopy(self.ref)
        n_changes = len(self.set_policy(target_policy, log=False))
        self.policy_schedule = []
        # The reference (UK-style) government already governs the baseline
        # country, so it simply inherits the actual baseline conditions.
        if start_mode == "inherited" and n_changes:
            self._burn_in(40)
        self._record()
        self.baseline = copy.deepcopy(self.history[0])
        self._log("Simulation", f"{government_name} government takes office "
                  f"({'inherited conditions after 10 years of its policies' if start_mode == 'inherited' else 'common baseline conditions'}"
                  f"{'' if start_mode == 'inherited' or not n_changes else f'; {n_changes} settings differ from the previous government'}).")

    # ------------------------------------------------------------------
    # Calibration to the baseline country under the reference (UK) policy
    # ------------------------------------------------------------------
    def _calibrate(self):
        c, prm, ref = CALIBRATION, self.prm, self.ref
        Y0 = c["gdp0"]
        self.Y0 = Y0
        s = {}
        s["P"] = 1.0            # GDP deflator
        s["CPI"] = 1.0
        s["Y"] = Y0
        s["Ystar"] = Y0
        s["gap"] = 0.0
        s["u"] = c["u0"]
        s["u_star"] = c["nairu0"]
        s["part"] = 0.79
        s["wap"] = c["labour_force"] / s["part"]
        s["pop"] = c["population"]
        s["L"] = c["labour_force"]
        s["N"] = s["L"] * (1 - s["u"])
        g_trend = prm["tfp_growth"] + 0.004
        self.g_trend = g_trend
        # capital stocks consistent with balanced growth
        s["K"] = c["i_business"] * Y0 / (prm["delta_k"] + g_trend)
        self.k_ratio = s["K"] * (1 + g_trend / prm["inv_adjust"]) / Y0
        pub_inv0 = sum(ref[k] * w for k, w in gov.INVESTMENT_LINES.items()) * Y0
        s["Kg"] = pub_inv0 / (prm["delta_g"] + g_trend)
        s["H"] = ref["education"] * Y0 / (prm["delta_h"] + g_trend)
        rnd0 = (ref["rnd"] + c["private_rnd"] + ref["rnd_subsidy"]) * Y0
        s["R"] = rnd0 / (prm["delta_r"] + g_trend)
        s["green"] = ref["green_invest"] * Y0 / (0.04 + g_trend)
        self.stock0 = {k: s[k] for k in ("K", "Kg", "H", "R", "green")}
        self.green_ratio0 = s["green"] / Y0
        s["A_l"] = 1.0
        s["health"] = 1.0
        s["energy"] = 1.0           # world energy price index
        s["Pw"] = 1.0               # world price level
        s["WD"] = 1.0               # world demand index
        s["log_e"] = 0.0            # exchange rate (log, + = stronger)
        s["uncertainty"] = 0.0
        s["pending_cost"] = 0.0     # cost-push not yet passed into prices
        s["tfp_shock_level"] = 0.0
        # pipelines for lagged effects (real flows)
        self.pipe_infra = deque([pub_inv0 + ref["green_invest"] * Y0] * int(prm["lag_infra"]), maxlen=int(prm["lag_infra"]))
        self.pipe_edu = deque([ref["education"] * Y0] * int(prm["lag_education"]), maxlen=int(prm["lag_education"]))
        self.pipe_rnd = deque([rnd0] * int(prm["lag_rnd"]), maxlen=int(prm["lag_rnd"]))
        # rates
        s["i"] = c["bank_rate0"]
        s["pi_e"] = c["expectations0"]
        s["cpi_yoy"] = c["inflation0"]
        s["mortgage"] = c["mortgage0"]
        s["r_long"] = c["gilt10_0"]
        s["qe"] = ref["qe_target"]
        self.qe_eff0 = mon.qe_yield_effect(ref["qe_target"], prm["qe_yield_effect"])
        self.term_premium = c["gilt10_0"] - (0.5 * c["bank_rate0"] + 0.5 * (prm["r_neutral"] + ref["inflation_target"])) + self.qe_eff0
        self.r_world = c["bank_rate0"] - c["expectations0"]
        s["i_conv"] = 0.0349
        s["debt"] = c["debt0"] * Y0
        s["risk_prem"] = 0.0
        # distributions
        self.dist = hh.base_distributions()
        self.mpc = hh.mpc_schedule(prm["mpc_bottom"], prm["mpc_top"])
        self.eti = hh.eti_schedule(prm["eti_low"], prm["eti_high"], prm["eti_top"])
        s["holdings"] = self.dist["wealth_share"] * c["wealth_to_gdp"] * Y0   # asset units (Pa0 = 1)
        s["Pa"] = 1.0
        s["valuation"] = 1.0
        # wage level: compensation incl. employer NI = labour share x GDP
        hours = c["hours"]
        self.hours = hours
        # first pass at employer NI effective rate using a provisional wage level
        Wn = c["labour_share"] * Y0 * 1000 / (s["N"] * hours * 1.12)
        for _ in range(3):
            wages_p = self.dist["wage_share"] * Wn * s["N"] * hours / 1000
            per_earner = wages_p * 1e9 / (HH_PER_GROUP * self.dist["earners"])
            er = tax.employer_ni(per_earner, ref["employer_ni"], ref["employer_ni_threshold"])
            er_eff = float(np.sum(er * self.dist["earners"] * HH_PER_GROUP) / 1e9 / wages_p.sum())
            Wn = c["labour_share"] * Y0 * 1000 / (s["N"] * hours * (1 + er_eff))
        s["Wn"] = Wn
        self.Wn0 = Wn
        self.er_eff0 = er_eff
        self.median_wage0 = c["median_hourly_wage"]
        self.ref["_bite"] = ref["min_wage"] / self.median_wage0
        # reference hourly wage by group (for the minimum-wage spillover zone)
        self.w_hourly_ref = per_earner / hours
        self.mw_spill = np.clip((1.5 - self.w_hourly_ref / ref["min_wage"]) / 0.5, 0.0, 1.0)
        # reference marginal tax rates (for taxable-income elasticities)
        cap_total0 = 0.16 * Y0
        gross_pp = (wages_p + 0.5 * self.dist["cap_share"] * cap_total0) * 1e9 / (HH_PER_GROUP * self.dist["earners"])
        self.mtr_ref = (tax.marginal_income_tax_rate(gross_pp, ref["income_tax_bands"], ref["pa_taper"])
                        + tax.employee_ni_marginal(per_earner, ref["employee_ni"]))
        self.wedge_ref = self._tax_wedge(ref, 1.0)
        self.net_rate_ref = self._avg_net_rate(ref, wages_p, per_earner, 1.0)
        self.markup_ref = biz.aggregate_markup(ref, prm)
        s["markup"] = self.markup_ref
        self.public_gos_ref = biz.public_gos_share(ref)
        self.labour_share0 = c["labour_share"]
        s["labour_share"] = c["labour_share"]
        s["mw_uplift_share"] = 0.0
        # demand components at baseline
        self.eff_shares = {k: v / Y0 for k, v in gov.spending_lines(ref, Y0, 1.0).items()}
        G0 = gov.government_purchases(gov.spending_lines(ref, Y0, 1.0), ref["green_invest"] * Y0, 0.0)
        s["G"] = G0
        s["I_bus"] = c["i_business"] * Y0
        s["I_house"] = c["i_housing"] * Y0
        s["X"] = c["exports"] * Y0
        s["M"] = c["imports"] * Y0
        s["C"] = Y0 - s["I_bus"] - s["I_house"] - G0 - s["X"] + s["M"]
        raw_m = {"c": 0.25, "i": 0.35, "g": 0.10, "x": 0.30}
        base_m = raw_m["c"] * s["C"] + raw_m["i"] * (s["I_bus"] + s["I_house"]) + raw_m["g"] * G0 + raw_m["x"] * s["X"]
        scale = s["M"] / base_m
        self.m_props = {k: v * scale for k, v in raw_m.items()}
        self.X0, self.I_house0 = s["X"], s["I_house"]
        self.uc0 = self._user_cost(ref, c["gilt10_0"] + c["corp_spread"], c["expectations0"], s["I_bus"])
        self.mortgage0 = c["mortgage0"]
        self.r_long0 = c["gilt10_0"]
        self.profit_share0 = None
        self.scales = {k: 1.0 for k in ("it", "ee", "er", "ct", "vat", "cgt", "iht", "prop")}
        self.cscale = 1.0
        self.s = s
        self.c_share0 = s["C"] / Y0
        self.other_scale = (c["rev_other"] - ref["tariff"] * 0.6 * s["M"] / Y0) / ref["other_receipts"]
        # Run the income block with unit scales, then set scales so that the
        # reference policy reproduces the revenue targets (iterate: the corporate
        # base depends on employer NI and VAT).
        interest0 = gov.debt_interest(s["debt"], s["qe"] * Y0, s["i_conv"], s["cpi_yoy"], s["i"])
        tgt = {"it": "rev_income_tax", "ee": "rev_employee_ni", "er": "rev_employer_ni", "ct": "rev_corp_tax",
               "vat": "rev_vat", "cgt": "rev_cgt", "iht": "rev_iht", "prop": "rev_property"}
        for _ in range(3):
            inc = self._income_block(ref, s, s["C"], s["X"], s["M"], s["I_bus"], interest0, s["P"], s["CPI"],
                                     Y0, Y0, s["N"], s["u"], Wn)
            for k, key in tgt.items():
                self.scales[k] = c[key] * Y0 / max(inc["raw"][k], 1e-9)
        inc = self._income_block(ref, s, s["C"], s["X"], s["M"], s["I_bus"], interest0, s["P"], s["CPI"], Y0, Y0,
                                 s["N"], s["u"], Wn)
        self.profit_share0 = inc["profit_share"]
        self.labour_share0 = inc["comp"] / Y0
        s["labour_share"] = self.labour_share0
        s["profit_share"] = inc["profit_share"]
        self.inc = inc
        # consumption scale so that the consumption function reproduces C0
        target = self._consumption_target(inc["yd"], s["holdings"] * s["Pa"], s["CPI"], s["mortgage"], 1.0)
        self.cscale = s["C"] / target
        self.yd_prev = inc["yd"]
        s["YD_total"] = float(inc["yd"].sum())
        self.median_yd0 = float(np.median(inc["yd"]))
        self.gap_hist = deque([0.0, 0.0, 0.0, 0.0], maxlen=4)
        # last five quarterly observations (t-4 ... t) for year-on-year rates
        self.cpi_hist = deque([1 / (1 + c["inflation0"]) ** ((4 - k) / 4) for k in range(5)], maxlen=5)
        self.y_hist = deque([Y0 / (1 + g_trend) ** ((4 - k) / 4) for k in range(5)], maxlen=5)
        self.svc0 = self._service_spending(ref, Y0, 1.0, s["pop"])

    # ------------------------------------------------------------------
    # helper calculations
    # ------------------------------------------------------------------
    def _tax_wedge(self, pol, index):
        med = 32_000.0 * index
        it = float(tax.marginal_income_tax_rate(np.array([med]), pol["income_tax_bands"], pol["pa_taper"], index)[0])
        ee = float(tax.employee_ni_marginal(np.array([med]), pol["employee_ni"], index)[0])
        return 1.0 - (1.0 - it - ee) / ((1.0 + pol["employer_ni"]) * (1.0 + 0.5 * pol["vat"]))

    def _avg_net_rate(self, pol, wages_p, per_earner, index):
        it = tax.marginal_income_tax_rate(per_earner, pol["income_tax_bands"], pol["pa_taper"], index)
        ee = tax.employee_ni_marginal(per_earner, pol["employee_ni"], index)
        w = wages_p / wages_p.sum()
        return float(np.sum(w * (1 - it - ee)) / (1 + 0.5 * pol["vat"]))

    def _user_cost(self, pol, corp_rate_nominal, pi_e, i_bus):
        subsidy_rate = (pol["business_subsidy"] * 0.5 + 0.004 * pol["protection"]) / max(CALIBRATION["i_business"], 0.01)
        r_real = corp_rate_nominal + 0.3 * pol["reserve_req"] - pi_e
        return ((max(r_real, -0.01) + self.prm["delta_k"] + 0.04)
                * tax.user_cost_factor(pol["corp_tax"], self.prm["capital_allowance"]) * max(1 - subsidy_rate, 0.3))

    def _service_spending(self, pol, ystar_nominal, P, pop):
        lines = gov.spending_lines(pol, ystar_nominal, P)
        w = {"healthcare": 0.35, "education": 0.30, "public_wages": 0.15, "infrastructure": 0.10, "housing": 0.05,
             "admin": 0.05}
        return {k: lines[k] / P / pop for k in w}

    def _consumption_target(self, yd, wealth, cpi, mortgage, conf):
        real = (np.sum(self.mpc * yd) + self.prm["mpw"] * np.sum(wealth)) / cpi
        rate_eff = 1 - self.prm["c_rate_sens"] * (mortgage - self.mortgage0)
        return self.cscale * real * max(rate_eff, 0.5) * conf

    # ------------------------------------------------------------------
    # Income, taxes and transfers by household group
    # ------------------------------------------------------------------
    def _income_block(self, pol, s, C, X, M, I_bus, gov_interest, P, CPI, Y, Ystar, N, u, Wn, lines=None):
        prm = self.prm
        index = CPI   # tax thresholds uprated with consumer prices
        nominal_gdp = P * Y
        trend_nominal = P * Ystar
        # --- wages ---
        wage_bill = Wn * N * self.hours / 1000.0             # £bn, before employer NI
        median_wage = self.median_wage0 * Wn / self.Wn0
        bite = pol["min_wage"] / self.median_wage0   # minimum wage is uprated with average earnings
        rel = max(bite / self.ref["_bite"], 0.75)
        mult = rel ** (0.6 * self.mw_spill)
        union_comp = 1.0 - 0.25 * (pol["union"] - self.ref["union"]) - 0.15 * (math.sqrt(s["H"] / self.stock0["H"]) - 1)
        base = self.dist["wage_share"] ** union_comp
        inc_u = np.exp(-hh.PCT / 0.3)
        inc_u = inc_u / inc_u.mean()
        emp = np.clip(1 - 3.0 * (u - CALIBRATION["u0"]) * inc_u, 0.2, 1.5)
        wshare = base * emp
        wshare = wshare / wshare.sum()
        wages_p = wshare * wage_bill * mult
        uplift = float(wages_p.sum() - wage_bill)
        wage_bill_total = float(wages_p.sum())
        per_earner = wages_p * 1e9 / (HH_PER_GROUP * self.dist["earners"])
        er = tax.employer_ni(per_earner, pol["employer_ni"], pol["employer_ni_threshold"], index)
        er_total = float(np.sum(er * self.dist["earners"]) * HH_PER_GROUP / 1e9) * self.scales["er"]
        comp = wage_bill_total + er_total
        # --- indirect taxes ---
        C_nom = C * CPI
        vat_rev = pol["vat"] * 0.5 * C_nom / (1 + 0.5 * pol["vat"]) * self.scales["vat"]
        tariff_rev = pol["tariff"] * 0.6 * M * P
        # other receipts (excise duties, levies, fees): half follow GDP, half follow consumption
        other_rev = pol["other_receipts"] * self.other_scale * (0.5 * nominal_gdp + 0.5 * C_nom / self.c_share0)
        # --- subsidies to business ---
        subsidies = (pol["business_subsidy"] + pol["rnd_subsidy"] + 0.005 * pol["protection"]) * trend_nominal \
            + pol["export_subsidy"] * X * P
        # --- property values ---
        housing_wealth = self.dist["housing_share"] * CALIBRATION["housing_wealth_share"] * CALIBRATION["wealth_to_gdp"] \
            * self.Y0 * s["Pa"]
        prop_hh = pol["property_tax"] * housing_wealth * self.scales["prop"]
        prop_bus = pol["property_tax"] * 0.6 * housing_wealth.sum() * self.scales["prop"]
        # --- operating surplus and corporation tax ---
        gos = nominal_gdp - comp - vat_rev - other_rev * 0.5 - tariff_rev + subsidies - prop_bus
        public_share = biz.public_gos_share(pol)
        gos_private = gos * (1 - public_share)
        gos_public = gos * public_share
        depreciation = prm["delta_k"] * s["K"] * P
        ct_base = gos_private - depreciation * (1 - public_share)
        ct = tax.corporate_tax(ct_base, pol["corp_tax"], self.ref["corp_tax"], prm["cit_shift_semi"]) * self.scales["ct"]
        # private-sector profitability: after-tax profits per unit of private output
        profit_share = max(gos_private - ct, 1.0) / (nominal_gdp * max(1 - public_share, 0.2))
        payout = 0.75 * max(gos_private - depreciation * (1 - public_share) - ct, 0.0) * 0.8
        cap_total = payout + 0.5 * gov_interest
        cap_p = self.dist["cap_share"] * cap_total
        # imputed rent and other non-taxed property income, following housing wealth
        imputed_p = 0.075 * trend_nominal * self.dist["housing_share"] * s["valuation"]
        # --- personal taxes ---
        earners = self.dist["earners"]
        gross_pp = (wages_p + 0.5 * cap_p) * 1e9 / (HH_PER_GROUP * earners)
        mtr = (tax.marginal_income_tax_rate(gross_pp, pol["income_tax_bands"], pol["pa_taper"], index)
               + tax.employee_ni_marginal(per_earner, pol["employee_ni"], index))
        taxable = tax.eti_adjusted_income(gross_pp, mtr, self.mtr_ref, self.eti)
        it_p = tax.income_tax(taxable, pol["income_tax_bands"], pol["pa_taper"], index) * earners * HH_PER_GROUP / 1e9
        it_p = it_p * self.scales["it"]
        ee_p = tax.employee_ni(per_earner, pol["employee_ni"], index) * earners * HH_PER_GROUP / 1e9 * self.scales["ee"]
        wealth_p = s["holdings"] * s["Pa"]
        wealth_pp = wealth_p * 1e9 / HH_PER_GROUP
        fin_wealth = wealth_p - housing_wealth * 0.8
        cgt_resp = ((1 - pol["cgt"]) / (1 - self.ref["cgt"])) ** 0.7
        gains = 0.025 * np.maximum(fin_wealth, 0) * cgt_resp * (hh.PCT > 0.5)
        cgt_p = pol["cgt"] * gains * self.scales["cgt"]
        iht_thr = pol["iht_threshold"] * index
        iht_avoid = ((1 - pol["iht"]) / (1 - self.ref["iht"])) ** 0.5
        iht_p = pol["iht"] * 0.013 * np.maximum(wealth_pp - iht_thr, 0) * HH_PER_GROUP / 1e9 * iht_avoid * self.scales["iht"]
        wt_thr = pol["wealth_tax_threshold"] * index
        wt_p = pol["wealth_tax"] * np.maximum(wealth_pp - wt_thr, 0) * HH_PER_GROUP / 1e9 \
            * math.exp(-prm["wealth_tax_avoid"] * pol["wealth_tax"])
        # --- transfers ---
        if lines is None:
            lines = gov.spending_lines(pol, trend_nominal, P)
        unemployed = s["L"] * u
        avg_wage_annual = Wn * self.hours
        ub_total = unemployed * 1e6 * pol["unemp_replacement"] * avg_wage_annual * 0.6 / 1e9
        ubi_total = pol["ubi"] * CALIBRATION["adults"] * (s["pop"] / CALIBRATION["population"]) * 1e6 / 1e9 * index
        mw_for_jobs = (pol["min_wage"] if pol["min_wage"] > 0 else 0.6 * self.median_wage0) * s["Wn"] / self.Wn0
        pj_total = pol["public_jobs"] * s["L"] * 1e6 * 1.1 * mw_for_jobs * self.hours / 1e9
        transfers = {
            "welfare": lines["welfare"], "pensions": lines["pensions"],
            "child_benefit": pol["child_benefit"] * trend_nominal,
            "housing_benefit": pol["housing_benefit"] * trend_nominal,
            "in_work_credit": pol["in_work_credit"] * trend_nominal,
            "unemployment": ub_total,
        }
        ben_p = sum(hh.INCIDENCE[k] * v for k, v in transfers.items())
        ben_p = ben_p + ubi_total * self.dist["adults"] / self.dist["adults"].sum()
        pj_p = hh.INCIDENCE["public_jobs"] * pj_total
        # public housing lowers housing costs for lower deciles (in-kind income)
        inkind_housing = hh.INCIDENCE["public_housing"] * (lines["housing"] - self.ref["housing"] * trend_nominal) * 0.5
        gross_market = wages_p + cap_p + pj_p + imputed_p
        yd = gross_market + ben_p + inkind_housing - it_p - ee_p - prop_hh
        yd = np.maximum(yd, 0.02 * (gross_market + ben_p) + 1e-3)
        raw = {"it": float(it_p.sum() / self.scales["it"]), "ee": float(ee_p.sum() / self.scales["ee"]),
               "er": er_total / self.scales["er"], "ct": ct / self.scales["ct"], "vat": vat_rev / self.scales["vat"],
               "cgt": float(cgt_p.sum() / self.scales["cgt"]), "iht": float(iht_p.sum() / self.scales["iht"]),
               "prop": float((prop_hh.sum() + prop_bus) / self.scales["prop"])}
        revenue = {
            "Income tax": float(it_p.sum()), "Employee NI": float(ee_p.sum()), "Employer NI": er_total,
            "Corporation tax": ct, "VAT": vat_rev, "Capital gains tax": float(cgt_p.sum()),
            "Inheritance tax": float(iht_p.sum()), "Property tax": float(prop_hh.sum() + prop_bus),
            "Wealth tax": float(wt_p.sum()), "Tariffs": tariff_rev,
            "Public enterprise surplus": 0.5 * (gos_public - self.public_gos_ref * gos),
            "Other receipts": other_rev,
        }
        return dict(raw=raw, revenue=revenue, yd=yd, wages_p=wages_p, cap_p=cap_p, ben_p=ben_p + pj_p + inkind_housing,
                    tax_p=it_p + ee_p + prop_hh, wealth_tax_p=cgt_p + iht_p + wt_p, gross_market=gross_market,
                    transfers=transfers, ubi_total=ubi_total, pj_total=pj_total, subsidies=subsidies,
                    comp=comp, wage_bill=wage_bill_total, er_total=er_total, uplift=uplift, bite=bite,
                    median_wage=median_wage, profit_share=profit_share, gos=gos, gos_public=gos_public,
                    tariff_rev=tariff_rev, per_earner=per_earner, lines=lines, mtr=mtr)

    # ------------------------------------------------------------------
    def _burn_in(self, quarters):
        saved_noise, saved_rand = self.noise_enabled, self.random_shocks
        manual = self.manual_shocks
        self.noise_enabled, self.random_shocks, self.manual_shocks = False, [], []
        for _ in range(quarters):
            self._advance(record=False)
        self.noise_enabled, self.random_shocks, self.manual_shocks = saved_noise, saved_rand, manual
        self.t = 0
        self.events = []
        self.s["uncertainty"] = 0.0

    def _log(self, category, text, t=None):
        tt = self.t if t is None else t
        self.events.append({"t": tt, "quarter": quarter_label(tt), "category": category, "text": text})

    # ------------------------------------------------------------------
    # Policy changes
    # ------------------------------------------------------------------
    def set_policy(self, new_policy: dict, log: bool = True):
        """Apply a new policy from the current quarter onward.  Logs changes,
        finances nationalisations/privatisations and raises policy uncertainty."""
        new = validate_policy(new_policy)
        old = self.policy
        changes = []
        unc = 0.0
        for d in POLICY_DEFS:
            a, b = old.get(d.key), new.get(d.key)
            if a == b:
                continue
            changes.append(f"{d.label}: {describe_value(d.key, a)} → {describe_value(d.key, b)}")
            if d.kind in ("pct", "pct_gdp", "float", "gbp") and d.hi > d.lo:
                unc += abs(float(b) - float(a)) / (d.hi - d.lo)
        if old.get("income_tax_bands") != new.get("income_tax_bands"):
            changes.append("Income tax bands changed: " + "; ".join(
                f"{b['rate'] * 100:.0f}% from £{b['threshold']:,.0f}" for b in new["income_tax_bands"]))
            unc += 0.05
        for line in SPENDING_LINES:
            if old.get(f"{line}_mode") != new.get(f"{line}_mode"):
                changes.append(f"{line} spending now set {'in real £bn' if new[f'{line}_mode'] == 'abs' else 'as % of GDP'}")
        # ownership changes are financial transactions
        nominal_gdp = self.s["P"] * self.s["Y"]
        for sct in SECTORS:
            d_own = new[f"own_{sct}"] - old[f"own_{sct}"]
            if abs(d_own) > 1e-9:
                value = biz.SECTOR_DATA[sct]["weight"] * nominal_gdp * 1.5 * abs(d_own)
                if d_own > 0:
                    self.s["debt"] += value
                    self._log("Industrial", f"Nationalisation of {d_own * 100:.0f}% of {sct}: compensation "
                              f"£{value:,.0f}bn added to public debt.")
                else:
                    proceeds = value * 0.85
                    self.s["debt"] -= proceeds
                    self._log("Industrial", f"Privatisation of {-d_own * 100:.0f}% of {sct}: proceeds "
                              f"£{proceeds:,.0f}bn reduce public debt.")
        self.s["uncertainty"] += 2.0 * unc
        self.policy = new
        if changes:
            self.policy_schedule.append({"t": self.t, "policy": copy.deepcopy(new)})
            if log:
                for ch in changes:
                    self._log("Policy", ch)
        return changes

    def add_shock(self, shock: Shock):
        self.manual_shocks.append(shock)
        self._log("Shock", f"Scheduled: {shock.kind} (magnitude {shock.magnitude:.1f}, {shock.duration} quarters) "
                  f"from {quarter_label(shock.start)}.")

    def all_shocks(self):
        return self.manual_shocks + self.random_shocks

    # ------------------------------------------------------------------
    # One quarter
    # ------------------------------------------------------------------
    def step(self, n: int = 1):
        for _ in range(n):
            self._advance(record=True)

    def _advance(self, record=True):
        prm, pol, s = self.prm, self.policy, self.s
        self.t += 1
        t = self.t
        nz = {k: (v[t] if self.noise_enabled and t < len(v) else 0.0) for k, v in self.noise.items()}
        mitig = self._shock_mitigation(pol)
        shocks = self.all_shocks()
        sh = aggregate_effects(shocks, t, mitig)
        for shk in shocks:
            if shk.start == t:
                self._log("Shock", f"{shk.kind} hits ({'random' if shk.source == 'random' else 'manual'}, "
                          f"magnitude {shk.magnitude:.1f}, {shk.duration} quarters). "
                          f"{SHOCK_TYPES[shk.kind]['description']}")
                bank_loss = SHOCK_TYPES[shk.kind].get("bank_loss", 0.0)
                if bank_loss:
                    cost = bank_loss * shk.magnitude * (1 - 0.6 * pol["regulation"]) * (0.4 + 0.6 * pol["own_banking"]) \
                        * s["P"] * s["Y"]
                    s["debt"] += cost
                    self._log("Fiscal", f"Bank rescue/recapitalisation adds £{cost:,.0f}bn to public debt.")
        conf = 1.0 + sh.get("confidence", 0.0) / 100 + nz["demand"]

        # ---------------- monetary policy and financial conditions ----------------
        prev_i = s["i"]
        cb_qe = 0.0
        if pol["cb_independent"]:
            self.r_n_est = mon.update_neutral_estimate(getattr(self, "r_n_est", prm["r_neutral"]), s["gap"], prm)
            s["i"], shadow = mon.taylor_rate(s["i"], s["cpi_yoy"], s["pi_e"], s["gap"], pol["inflation_target"],
                                             pol["stance"], prm, self.r_n_est)
            # at the lower bound the bank adds QE in proportion to the negative shadow rate
            s["cb_qe"] = s.get("cb_qe", 0.0) + 0.25 * (float(np.clip(-shadow * 10, 0.0, 0.4)) - s.get("cb_qe", 0.0))
            cb_qe = s["cb_qe"]
            if abs(s["i"] - getattr(self, "_last_logged_rate", s["i"])) >= 0.0025 - 1e-9:
                direction = "raises" if s["i"] > self._last_logged_rate else "cuts"
                self._log("Monetary", f"Central bank {direction} Bank Rate to {s['i'] * 100:.2f}%.")
                self._last_logged_rate = s["i"]
            elif not hasattr(self, "_last_logged_rate"):
                self._last_logged_rate = s["i"]
        else:
            s["i"] = float(pol["base_rate"])
            self._last_logged_rate = s["i"]
        s["qe"] = mon.qe_step(s["qe"], pol["qe_target"] + cb_qe, 0.0075 + 0.5 * cb_qe / 10)
        debt_ratio = s["debt"] / (s["P"] * s["Y"])
        deficit_prev = getattr(self, "_deficit_ratio", 0.04)
        monetisation = 0.0 if pol["cb_independent"] else max(s["qe"] - 0.3, 0) + max(deficit_prev - 0.06, 0) * 2 * (s["qe"] > 0.2)
        s["risk_prem"] = mon.sovereign_risk_premium(debt_ratio, prm, sh.get("gov_risk", 0.0) / 100)
        qe_eff = mon.qe_yield_effect(s["qe"], prm["qe_yield_effect"])
        exp_policy = prm["r_neutral"] + 0.5 * pol["inflation_target"] + 0.5 * s["pi_e"]
        rl_target = mon.long_rate_target(s["i"], exp_policy, self.term_premium, s["risk_prem"], qe_eff)
        s["r_long"] = mon.partial(s["r_long"], max(rl_target, 0.0), prm["longrate_adjust"])
        credit = sh.get("credit_spread", 0.0) / 100
        m_target = 0.5 * s["i"] + 0.5 * s["r_long"] + 0.0025 + credit * 0.7 + 0.2 * pol["reserve_req"]
        s["mortgage"] = mon.partial(s["mortgage"], m_target, prm["mortgage_adjust"])
        corp_rate = s["r_long"] + CALIBRATION["corp_spread"] + credit
        # nominal exchange rate (log, + = appreciation): interest parity with a risk
        # premium; relative price levels then determine the real exchange rate, so
        # persistent domestic deflation (inflation) restores (erodes) competitiveness.
        rdiff = (s["i"] - s["pi_e"]) - self.r_world
        prev_log_e = s["log_e"]
        s["log_e"] = ext.exchange_rate_step(s["log_e"], rdiff, s["risk_prem"], sh.get("fx", 0.0) / 100, prm)
        rer = math.exp(s["log_e"]) * s["P"] / s["Pw"]

        # ---------------- supply side ----------------
        pubinv_real = s.get("_pubinv_real", self.pipe_infra[-1])
        cap = prm["public_invest_cap"] * s["Ystar"]
        eff_inv = pubinv_real if pubinv_real <= cap else cap + 0.5 * (pubinv_real - cap)
        self.pipe_infra.append(eff_inv)
        self.pipe_edu.append(s.get("_edu_real", self.pipe_edu[-1]))
        self.pipe_rnd.append(s.get("_rnd_real", self.pipe_rnd[-1]))
        s["Kg"] += (self.pipe_infra[0] - prm["delta_g"] * s["Kg"]) / 4
        s["H"] += (self.pipe_edu[0] - prm["delta_h"] * s["H"]) / 4
        s["R"] += (self.pipe_rnd[0] - prm["delta_r"] * s["R"]) / 4
        s["green"] += (s.get("_green_real", pol["green_invest"] * s["Ystar"]) - 0.04 * s["green"]) / 4
        s["K"] += (s["I_bus"] - prm["delta_k"] * s["K"]) / 4
        s["K"] = max(s["K"], 1.0)
        s["A_l"] *= (1 + prm["tfp_growth"]) ** 0.25
        # labour supply
        s["wap"] += (pol["net_migration"] / 1000 * 0.8 - 0.0015 * s["wap"]) / 4
        s["pop"] += (pol["net_migration"] / 1000 + 0.001 * s["pop"]) / 4
        health_real_pc = gov.line_nominal(pol, "healthcare", s["P"] * s["Ystar"], s["P"]) / s["P"] / s["pop"]
        health_target = (health_real_pc / self.svc0["healthcare"]) ** 0.3 * (0.85 + 0.15 * pol["own_healthcare"]) \
            / (0.85 + 0.15 * self.ref["own_healthcare"])
        s["health"] += 0.05 * (health_target - s["health"])
        index = s["CPI"]
        per_earner = self.inc["per_earner"]
        net_rate = self._avg_net_rate(pol, self.inc["wages_p"], per_earner, index)
        ubi_ratio = pol["ubi"] * index / max(s["Wn"] * self.hours, 1.0)
        part_target = lab.participation_target(
            0.79, net_rate, self.net_rate_ref, pol["unemp_replacement"] - self.ref["unemp_replacement"],
            pol["welfare"] - self.ref["welfare"], ubi_ratio, s["health"],
            pol["in_work_credit"] - self.ref["in_work_credit"], prm)
        s["part"] += 0.08 * (part_target - s["part"])
        labour_shock = 1 + sh.get("labour_supply", 0.0) / 100
        s["L"] = s["wap"] * s["part"] * labour_shock
        # structural unemployment
        wedge = self._tax_wedge(pol, index)
        median_wage = self.median_wage0 * s["Wn"] / self.Wn0
        bite = pol["min_wage"] / self.median_wage0
        u_star_target = lab.structural_unemployment_target(CALIBRATION["nairu0"], pol, self.ref, wedge,
                                                           self.wedge_ref, bite, prm, ubi_ratio)
        s["u_star"] += prm["nairu_adjust"] * (u_star_target - s["u_star"]) + prm["hysteresis"] * (s["u"] - s["u_star"])
        s["u_star"] = float(np.clip(s["u_star"], 0.02, 0.3))
        # TFP
        subsidy_share = pol["business_subsidy"] + 0.005 * pol["protection"]
        log_z = (prm["elas_infra"] * math.log(s["Kg"] / self.stock0["Kg"])
                 + prm["elas_human"] * 0.5 * math.log(max(s["H"], 1) / self.stock0["H"])
                 + prm["elas_rnd"] * math.log(max(s["R"], 1) / self.stock0["R"])
                 + biz.ownership_log_tfp(pol, prm) - biz.ownership_log_tfp(self.ref, prm)
                 + biz.product_market_log_tfp(pol, prm, subsidy_share)
                 - biz.product_market_log_tfp(self.ref, prm, self.ref["business_subsidy"] + 0.005 * self.ref["protection"])
                 + 0.05 * math.log(s["health"]))
        # TFP effects of policy phase in gradually (firms reorganise over ~3 years)
        s["log_z"] = s.get("log_z", 0.0) + 0.08 * (log_z - s.get("log_z", 0.0))
        s["tfp_shock_level"] = 0.7 * s["tfp_shock_level"] + nz["tfp"]
        tfp_level = math.exp(s["log_z"] + sh.get("tfp", 0.0) / 100 + s["tfp_shock_level"])
        # effective labour: real part of the taxable-income response
        ratio = np.clip((1 - self.inc["mtr"]) / np.maximum(1 - self.mtr_ref, 0.02), 0.05, 20)
        w = self.inc["wages_p"] / self.inc["wages_p"].sum()
        effort = float(np.sum(w * ratio ** (self.eti * prm["real_supply_share"])))
        Le = s["L"] * (1 - s["u_star"]) * effort
        if not hasattr(self, "_Le0"):
            self._Le0 = CALIBRATION["labour_force"] * (1 - CALIBRATION["nairu0"])
        alpha = prm["alpha"]
        ystar_raw = (s["K"] / self.stock0["K"]) ** alpha * (s["A_l"] * Le / self._Le0) ** (1 - alpha) * tfp_level
        disruption = sh.get("imports_disruption", 0.0) / 100
        s["Ystar"] = self.Y0 * ystar_raw * (1 - 0.25 * disruption)

        # ---------------- fiscal spending ----------------
        trend_nom = s["P"] * s["Ystar"]
        # departmental budgets move toward the new settings over about a year
        target_lines = gov.spending_lines(pol, trend_nom, s["P"])
        for k, v in target_lines.items():
            self.eff_shares[k] += 0.3 * (v / trend_nom - self.eff_shares[k])
        lines = {k: v * trend_nom for k, v in self.eff_shares.items()}
        self._lines = lines
        green_nom = pol["green_invest"] * trend_nom
        mw_for_jobs = (pol["min_wage"] if pol["min_wage"] > 0 else 0.6 * self.median_wage0) * s["Wn"] / self.Wn0
        pj_nom = pol["public_jobs"] * s["L"] * 1e6 * 1.1 * mw_for_jobs * self.hours / 1e9
        G_nom = gov.government_purchases(lines, green_nom, pj_nom)
        G = G_nom / s["P"]
        s["_pubinv_real"] = sum(lines[k] * w_ for k, w_ in gov.INVESTMENT_LINES.items()) / s["P"] + green_nom / s["P"]
        s["_edu_real"] = lines["education"] / s["P"]
        priv_rnd = (CALIBRATION["private_rnd"] * s["Ystar"] * (s["I_bus"] / (CALIBRATION["i_business"] * s["Ystar"])) ** 0.5
                    + 1.0 * pol["rnd_subsidy"] * s["Ystar"])
        s["_rnd_real"] = lines["rnd"] / s["P"] + priv_rnd
        s["_green_real"] = green_nom / s["P"]

        # ---------------- demand ----------------
        wealth = s["holdings"] * s["Pa"]
        c_target = self._consumption_target(self.yd_prev, wealth, s["CPI"], s["mortgage"], conf)
        s["C"] = s["C"] + prm["c_adjust"] * (c_target - s["C"])
        # business investment
        y_exp = 0.5 * np.mean(list(self.y_hist)[1:]) * (1 + self.g_trend / 2) + 0.5 * s["Ystar"]
        uc = self._user_cost(pol, corp_rate, s["pi_e"], s["I_bus"])
        s["uncertainty"] *= 0.75
        env = conf * (1 - prm["uncertainty_cost"] * min(s["uncertainty"], 5.0))
        # private firms respond to the user cost and profitability; public
        # enterprises invest to maintain their share of the capital stock
        pub = biz.public_gos_share(pol)
        k_priv = biz.desired_capital(self.k_ratio, y_exp, uc, self.uc0, s["profit_share"], self.profit_share0, env, prm)
        k_star = (1 - pub) * k_priv + pub * self.k_ratio * y_exp
        i_target = prm["delta_k"] * s["K"] + prm["inv_adjust"] * (k_star - s["K"])
        i_target = float(np.clip(i_target, 0.3 * prm["delta_k"] * s["K"], 3 * prm["delta_k"] * s["K"]))
        s["I_bus"] = s["I_bus"] + 0.5 * (i_target - s["I_bus"])
        # residential investment
        h_target = self.I_house0 * (s["Ystar"] / self.Y0) * max(1 - prm["housing_rate_sens"] * (s["mortgage"] - self.mortgage0), 0.3) \
            * (s["valuation"]) ** 0.5 * conf
        s["I_house"] += 0.3 * (h_target - s["I_house"])
        # exports and imports
        s["WD"] *= (1 + prm["world_growth"]) ** 0.25 * (1 + nz["world"] * 0.25)
        wd = s["WD"] * (1 + sh.get("world_demand", 0.0) / 100)
        manuf_tilt = 1 + 0.05 * pol["protection"]
        x_target = ext.export_target(self.X0, wd, rer, pol["tariff"] - self.ref["tariff"],
                                     pol["export_subsidy"], manuf_tilt, prm)
        s["X"] += 0.3 * (x_target - s["X"])
        I_total = s["I_bus"] + s["I_house"]
        prev_gap = s["gap"]
        M = ext.import_volume(self.m_props, s["C"], I_total, G, s["X"], rer, pol["tariff"],
                              prev_gap, disruption, prm, pol["protection"]) \
            / ((1 + self.ref["tariff"]) ** (-prm["tariff_import_elas"]))
        s["M"] = M
        Y = s["C"] + I_total + G + s["X"] - s["M"]
        gap = Y / s["Ystar"] - 1
        gap = _soft_clip(gap, 0.15)
        Y = s["Ystar"] * (1 + gap)
        # capacity limits: demand beyond what the soft capacity constraint allows
        # is met by imports (or, if demand collapses, imports fall), so the
        # expenditure identity Y = C + I + G + X - M always holds.
        s["M"] = s["C"] + I_total + G + s["X"] - Y
        s["G"] = G
        s["Y"], s["gap"] = Y, gap
        self.gap_hist.append(gap)

        # ---------------- labour market ----------------
        pj_effect = pol["public_jobs"] * 0.7
        okun = lab.okun_coefficient(pol["epl"], prm)
        s["u"] = lab.unemployment_step(s["u"], s["u_star"], gap, okun, pj_effect, prm)
        s["N"] = s["L"] * (1 - s["u"])

        # ---------------- wages and prices ----------------
        trend_prod = self.g_trend - 0.004 + 0.25 * (s["log_z"] - getattr(self, "_prev_log_z", s["log_z"])) * 4
        self._prev_log_z = s["log_z"]
        markup = biz.aggregate_markup(pol, prm)
        ls_target = (self.labour_share0 + 0.08 * (pol["union"] - self.ref["union"])
                     - 0.4 * (markup - self.markup_ref) + 0.5 * s["mw_uplift_share"])
        union_push = 0.0
        pi_w = lab.wage_growth(s["pi_e"], trend_prod, s["u"], s["u_star"], s["labour_share"], ls_target, prm, union_push)
        # cost-push channels: markups, minimum wage uplift, employer payroll tax (short-run), VAT, energy
        pending_add = (markup - s["markup"])
        s["markup"] = markup
        vat_effect = 4 * prm["vat_passthrough"] * (math.log(1 + 0.5 * pol["vat"]) - math.log(1 + 0.5 * self._prev_policy["vat"]))
        er_change = (pol["employer_ni"] - self._prev_policy["employer_ni"]) * 0.5 * self.labour_share0
        pending_add += er_change
        s["pending_cost"] += pending_add
        release = 0.25 * s["pending_cost"]
        s["pending_cost"] -= release
        # energy prices: AR(1) around shock path
        log_en = 0.9 * math.log(s["energy"]) + nz["energy"]
        en_level = math.exp(log_en)
        s["energy"] = en_level
        energy_world = en_level * (1 + sh.get("energy_price", 0.0) / 100)
        dep = 0.9 * math.exp(-3.0 * (s["green"] / s["Ystar"] - self.green_ratio0))
        energy_cpi_log = dep * math.log(energy_world) - s["log_e"]
        prev_ecl = getattr(self, "_energy_cpi_log", 0.0)
        energy_inf = 4 * (energy_cpi_log - prev_ecl) + CALIBRATION["world_inflation"]
        self._energy_cpi_log = energy_cpi_log
        gap_lag = 0.5 * (self.gap_hist[-2] + self.gap_hist[-3])
        cost_push = sh.get("cost_push", 0.0) / 100 + nz["price"] / 100 + 4 * release + 0.1 * dep * (energy_inf - 0.02)
        pi_core = infl.core_inflation(s["pi_e"], gap_lag, pi_w, trend_prod, cost_push, 0.0, prm)
        pi_core = float(np.clip(pi_core, -0.10, 0.60))
        tariff_infl = 4 * (math.log(1 + pol["tariff"]) - math.log(1 + self._prev_policy["tariff"]))
        import_inf = CALIBRATION["world_inflation"] - 4 * (s["log_e"] - prev_log_e) + tariff_infl + 4 * disruption * 0.1
        pi_cpi = infl.cpi_inflation(pi_core, import_inf, energy_inf, vat_effect,
                                    prm["energy_cpi_weight"] * dep / 0.9, prm["import_cpi_weight"])
        pi_cpi = float(np.clip(pi_cpi, -0.15, 1.0))
        s["P"] *= (1 + pi_core / 4)
        s["CPI"] *= (1 + pi_cpi / 4)
        s["Pw"] *= (1 + CALIBRATION["world_inflation"] / 4)
        s["Wn"] *= (1 + float(np.clip(pi_w, -0.1, 0.6)) / 4)
        self.cpi_hist.append(s["CPI"])
        s["cpi_yoy"] = s["CPI"] / self.cpi_hist[0] - 1
        s["cpi_q"] = pi_cpi
        s["pi_core"] = pi_core
        s["pi_w"] = pi_w
        anchor = mon.anchoring_weight(pol["cb_independent"], pol["stance"], prm, monetisation)
        s["pi_e"] = mon.update_expectations(s["pi_e"], s["cpi_yoy"], pol["inflation_target"], anchor)

        # ---------------- incomes, taxes, transfers ----------------
        i_eff_prev = s["i_conv"]
        s["i_conv"] = i_eff_prev + (s["r_long"] - i_eff_prev) / 24
        nominal_gdp = s["P"] * Y
        qe_hold = s["qe"] * nominal_gdp
        interest = gov.debt_interest(s["debt"], qe_hold, s["i_conv"], s["cpi_yoy"], s["i"])
        inc = self._income_block(pol, s, s["C"], s["X"], s["M"], s["I_bus"], interest, s["P"], s["CPI"],
                                 Y, s["Ystar"], s["N"], s["u"], s["Wn"], lines)
        self.inc = inc
        s["labour_share"] = inc["comp"] / nominal_gdp
        s["profit_share"] = inc["profit_share"]
        s["mw_uplift_share"] = inc["uplift"] / max(inc["wage_bill"], 1)
        mw_cost = (s["mw_uplift_share"] - getattr(self, "_prev_uplift", s["mw_uplift_share"])) * prm["mw_price_passthrough"] \
            * self.labour_share0
        self._prev_uplift = s["mw_uplift_share"]
        s["pending_cost"] += mw_cost

        # ---------------- government budget ----------------
        revenue = inc["revenue"]
        spending = {
            **{k: v for k, v in inc["lines"].items()},
            "Green investment": green_nom,
            "Public employment programme": inc["pj_total"],
            "Unemployment benefits": inc["transfers"]["unemployment"],
            "Child benefits": inc["transfers"]["child_benefit"],
            "Housing benefits": inc["transfers"]["housing_benefit"],
            "In-work credits": inc["transfers"]["in_work_credit"],
            "Universal basic income": inc["ubi_total"],
            "Business, R&D and export subsidies": inc["subsidies"],
            "Debt interest": interest,
        }
        total_rev = float(sum(revenue.values()))
        total_spend = float(sum(spending.values()))
        deficit = total_spend - total_rev
        s["debt"] = gov.debt_step(s["debt"], deficit)
        self._deficit_ratio = deficit / nominal_gdp
        self._revenue, self._spending = revenue, spending

        # ---------------- wealth and asset prices ----------------
        val_target = (math.exp(-8.0 * (s["r_long"] - self.r_long0)) * conf
                      * (1 + sh.get("asset_prices", 0.0) / 100)
                      * (1 - 12.0 * (pol["property_tax"] - self.ref["property_tax"]) * CALIBRATION["housing_wealth_share"]))
        s["valuation"] += 0.25 * (max(val_target, 0.2) - s["valuation"])
        s["Pa"] = s["P"] * (s["Ystar"] / self.Y0) * s["valuation"]
        targets_p = self.mpc * inc["yd"] + prm["mpw"] * s["holdings"] * s["Pa"]
        c_nom_p = s["C"] * s["CPI"] * targets_p / targets_p.sum()
        savings_p = inc["yd"] - c_nom_p
        s["holdings"] = np.maximum(s["holdings"] + (savings_p / 4 - inc["wealth_tax_p"] / 4) / s["Pa"], 0.0)
        self.yd_prev = inc["yd"]
        self.c_p = c_nom_p
        self.y_hist.append(Y)
        self._prev_policy = copy.deepcopy(pol)
        if record:
            self._record()
            self._detect_events()

    def _shock_mitigation(self, pol):
        """Policy settings that change the severity of particular shocks."""
        dep = 0.9 * math.exp(-3.0 * (self.s["green"] / self.s["Ystar"] - self.green_ratio0))
        return {
            "Global financial crisis:credit_spread": (1 - 0.5 * pol["regulation"]) * (1 - 0.3 * pol["own_banking"]) * (1 + pol["reserve_req"]),
            "Global financial crisis:asset_prices": 1 - 0.3 * pol["regulation"],
            "Energy crisis:energy_price": dep / 0.9 * (1 - 0.3 * pol["own_energy"]),
            "Oil price spike:energy_price": dep / 0.9,
            "Financial market crisis:gov_risk": max(self.s["debt"] / (self.s["P"] * self.s["Y"]), 0.3) / 0.95,
            "Pandemic:confidence": 1 - 0.3 * pol["healthcare"] / 0.084 + 0.3,
        }

    # ------------------------------------------------------------------
    # Recording
    # ------------------------------------------------------------------
    def _record(self):
        s, pol = self.s, self.policy
        inc = self.inc
        nominal_gdp = s["P"] * s["Y"]
        yd = inc["yd"]
        yd_real = yd / s["CPI"]
        wealth = s["holdings"] * s["Pa"]
        rev = getattr(self, "_revenue", inc["revenue"])
        spend = getattr(self, "_spending", None)
        total_rev = float(sum(rev.values()))
        if spend is None:
            qe_hold = s["qe"] * nominal_gdp
            interest = gov.debt_interest(s["debt"], qe_hold, s["i_conv"], s["cpi_yoy"], s["i"])
            spend = {**inc["lines"], "Green investment": pol["green_invest"] * s["P"] * s["Ystar"],
                     "Public employment programme": inc["pj_total"],
                     "Unemployment benefits": inc["transfers"]["unemployment"],
                     "Child benefits": inc["transfers"]["child_benefit"],
                     "Housing benefits": inc["transfers"]["housing_benefit"],
                     "In-work credits": inc["transfers"]["in_work_credit"],
                     "Universal basic income": inc["ubi_total"],
                     "Business, R&D and export subsidies": inc["subsidies"], "Debt interest": interest}
        total_spend = float(sum(spend.values()))
        y_prev4 = self.y_hist[0] if self.history else s["Y"] / (1 + self.g_trend)
        prev = self.history[-1] if self.history else None
        gdp_growth_q = (s["Y"] / prev["gdp_real"]) ** 4 - 1 if prev else self.g_trend
        rec = {
            "t": self.t, "quarter": quarter_label(self.t), "year": START_YEAR + self.t / 4,
            "gdp_real": s["Y"], "gdp_nominal": nominal_gdp, "potential": s["Ystar"], "output_gap": s["gap"],
            "gdp_growth_yoy": s["Y"] / y_prev4 - 1 if self.history else self.g_trend,
            "gdp_growth_q_ann": gdp_growth_q,
            "gdp_per_capita": s["Y"] * 1e9 / (s["pop"] * 1e6), "population": s["pop"],
            "C": s["C"], "I_bus": s["I_bus"], "I_house": s["I_house"], "G": s["G"], "X": s["X"], "M": s["M"],
            "inflation": s["cpi_yoy"], "inflation_q": s.get("cpi_q", s["cpi_yoy"]), "core_inflation": s.get("pi_core", s["pi_e"]),
            "expected_inflation": s["pi_e"], "wage_growth": s.get("pi_w", s["pi_e"] + 0.01),
            "price_level": s["CPI"], "deflator": s["P"],
            "unemployment": s["u"], "nairu": s["u_star"], "participation": s["part"], "labour_force": s["L"],
            "employment": s["N"], "productivity": s["Y"] * 1e9 / (s["N"] * 1e6 * self.hours),
            "real_wage": s["Wn"] / s["CPI"], "min_wage_bite": inc["bite"], "labour_share": s["labour_share"],
            "profit_share": s["profit_share"],
            "bank_rate": s["i"], "gilt_10y": s["r_long"], "mortgage_rate": s["mortgage"], "qe_stock": s["qe"],
            "real_rate": s["i"] - s["pi_e"], "exchange_rate": math.exp(s["log_e"]), "risk_premium": s["risk_prem"],
            "revenue": total_rev, "spending": total_spend, "deficit": total_spend - total_rev,
            "revenue_gdp": total_rev / nominal_gdp, "spending_gdp": total_spend / nominal_gdp,
            "deficit_gdp": (total_spend - total_rev) / nominal_gdp, "debt": s["debt"], "debt_gdp": s["debt"] / nominal_gdp,
            "debt_interest": spend["Debt interest"], "debt_interest_gdp": spend["Debt interest"] / nominal_gdp,
            "primary_deficit_gdp": (total_spend - spend["Debt interest"] - total_rev) / nominal_gdp,
            "trade_balance_gdp": (s["X"] - s["M"]) / s["Y"],
            "gini": hh.gini(yd), "gini_market": hh.gini(inc["gross_market"]),
            "top10_share": hh.top_share(yd, 0.1), "bottom10_share": hh.bottom_share(yd, 0.1),
            "poverty": hh.relative_poverty(yd), "wealth_top10": hh.top_share(wealth, 0.1), "wealth_gini": hh.gini(wealth),
            "median_disp_income_real": float(np.median(yd_real)) * 1e9 / HH_PER_GROUP,
            "mean_disp_income_real": float(np.mean(yd_real)) * 1e9 / HH_PER_GROUP,
            "household_disp_income_real": float(np.sum(yd_real)),
            "tfp_index": math.exp(s.get("log_z", 0.0)), "public_capital": s["Kg"], "private_capital": s["K"],
            "human_capital_index": math.sqrt(s["H"] / self.stock0["H"]), "rnd_stock_index": s["R"] / self.stock0["R"],
            "health_index": s["health"], "energy_price": s["energy"], "uncertainty": s["uncertainty"],
            "asset_prices": s["Pa"] / s["CPI"], "markup": s["markup"],
            "public_services_index": self._public_services_index(),
            "deciles": {
                "disp_income": (hh.to_deciles(yd) * 1e9 / HH_PER_GROUP).tolist(),
                "market_income": (hh.to_deciles(inc["gross_market"]) * 1e9 / HH_PER_GROUP).tolist(),
                "taxes": (hh.to_deciles(inc["tax_p"]) * 1e9 / HH_PER_GROUP).tolist(),
                "benefits": (hh.to_deciles(inc["ben_p"]) * 1e9 / HH_PER_GROUP).tolist(),
                "wealth": (hh.to_deciles(wealth) * 1e9 / HH_PER_GROUP).tolist(),
                "consumption": (hh.to_deciles(getattr(self, "c_p", self.mpc * yd)) * 1e9 / HH_PER_GROUP).tolist(),
                "savings": (hh.to_deciles(yd - getattr(self, "c_p", self.mpc * yd)) * 1e9 / HH_PER_GROUP).tolist(),
                "price_level": s["CPI"],
            },
            "revenue_breakdown": {k: float(v) for k, v in rev.items()},
            "spending_breakdown": {k: float(v) for k, v in spend.items()},
            "sectors": biz.sector_output_shares(pol, s["energy"], s["health"], s["Kg"] / self.stock0["Kg"],
                                                s["mortgage"] - self.mortgage0, math.exp(s["log_e"]) * s["P"] / s["Pw"]),
        }
        self.history.append(rec)

    def _public_services_index(self):
        svc = self._service_spending(self.policy, self.s["P"] * self.s["Ystar"], self.s["P"], self.s["pop"])
        w = {"healthcare": 0.35, "education": 0.30, "public_wages": 0.15, "infrastructure": 0.10, "housing": 0.05,
             "admin": 0.05}
        return float(sum(w[k] * (max(svc[k], 0) / self.svc0[k]) ** 0.5 for k in w))

    def _detect_events(self):
        h = self.history
        if len(h) < 3:
            return
        cur, prev, prev2 = h[-1], h[-2], h[-3]
        in_rec = getattr(self, "_in_recession", False)
        if not in_rec and cur["gdp_real"] < prev["gdp_real"] < prev2["gdp_real"]:
            self._in_recession = True
            self._log("Economy", "Recession: real GDP has fallen for two consecutive quarters.")
        elif in_rec and cur["gdp_real"] > prev["gdp_real"] > prev2["gdp_real"]:
            self._in_recession = False
            self._log("Economy", "Recovery: two consecutive quarters of growth end the recession.")
        for key, levels, label, fmt in [
            ("inflation", [0.05, 0.10, 0.20], "CPI inflation", "{:.1%}"),
            ("unemployment", [0.07, 0.10, 0.15], "Unemployment", "{:.1%}"),
            ("debt_gdp", [1.0, 1.25, 1.5, 2.0], "Public debt", "{:.0%} of GDP"),
            ("deficit_gdp", [0.06, 0.10], "Budget deficit", "{:.1%} of GDP"),
            ("risk_premium", [0.01, 0.03], "Sovereign risk premium", "{:.1%}"),
        ]:
            for lv in levels:
                if prev[key] < lv <= cur[key]:
                    self._log("Economy" if key in ("inflation", "unemployment") else "Fiscal",
                              f"{label} rises above {fmt.format(lv)}.")
                elif prev[key] >= lv > cur[key]:
                    self._log("Economy" if key in ("inflation", "unemployment") else "Fiscal",
                              f"{label} falls below {fmt.format(lv)}.")
        if prev["deficit_gdp"] > 0 >= cur["deficit_gdp"]:
            self._log("Fiscal", "The government budget moves into surplus.")
        elif prev["deficit_gdp"] <= 0 < cur["deficit_gdp"]:
            self._log("Fiscal", "The government budget moves back into deficit.")
        if cur["inflation"] < 0 <= prev["inflation"]:
            self._log("Economy", "Deflation: consumer prices are falling year on year.")

    # convenience
    def latest(self) -> dict:
        return self.history[-1]
