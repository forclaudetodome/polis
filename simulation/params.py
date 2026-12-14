"""Behavioural parameters, elasticities and calibration targets for POLIS.

Every parameter carries a central value, a plausible low/high range (used by the
sensitivity-analysis page) and a short justification.  Values are *model
assumptions* informed by the empirical literature; they are not estimates for any
particular country.  See MODEL_DOCUMENTATION.md for discussion.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class Param:
    value: float
    low: float
    high: float
    group: str
    description: str


P = Param
PARAMETERS: Dict[str, Param] = {
    # ---------------- Production and growth ----------------
    "alpha": P(0.33, 0.28, 0.38, "Supply", "Capital share in Cobb-Douglas production."),
    "delta_k": P(0.055, 0.045, 0.07, "Supply", "Annual depreciation of private capital."),
    "delta_g": P(0.035, 0.025, 0.05, "Supply", "Annual depreciation of public infrastructure capital."),
    "delta_h": P(0.03, 0.02, 0.05, "Supply", "Annual turnover of the education-capital stock (cohort replacement)."),
    "delta_r": P(0.12, 0.08, 0.18, "Supply", "Annual depreciation of the R&D knowledge stock."),
    "tfp_growth": P(0.008, 0.004, 0.012, "Supply", "Exogenous labour-augmenting technical progress per year."),
    "elas_infra": P(0.08, 0.03, 0.12, "Supply", "Output elasticity of public capital (Bom & Ligthart meta-analysis ~0.08)."),
    "elas_human": P(0.15, 0.08, 0.25, "Supply", "Elasticity of TFP to the (square-rooted) education-capital index."),
    "elas_rnd": P(0.07, 0.03, 0.11, "Supply", "Elasticity of TFP to the R&D knowledge stock (Griliches-type estimates 0.05-0.10)."),
    "public_invest_cap": P(0.04, 0.03, 0.06, "Supply", "Public investment above this share of GDP is absorbed at half efficiency."),
    "lag_infra": P(6, 3, 10, "Supply", "Quarters between infrastructure spending and capital becoming productive."),
    "lag_education": P(12, 6, 20, "Supply", "Quarters between education spending and graduates entering the workforce."),
    "lag_rnd": P(8, 4, 12, "Supply", "Quarters between R&D spending and productive knowledge."),
    # ---------------- Households ----------------
    "mpc_bottom": P(0.95, 0.85, 1.0, "Households", "Marginal propensity to consume out of disposable income, poorest percentile."),
    "mpc_top": P(0.55, 0.40, 0.70, "Households", "Marginal propensity to consume, richest percentile."),
    "mpw": P(0.035, 0.02, 0.05, "Households", "Marginal propensity to consume out of net wealth (annual)."),
    "c_adjust": P(0.35, 0.2, 0.5, "Households", "Quarterly partial adjustment of consumption towards its target."),
    "c_rate_sens": P(1.2, 0.6, 2.0, "Households", "% fall in consumption per 1pp rise in the effective mortgage rate."),
    "ubi_participation": P(0.30, 0.0, 0.6, "Households", "Participation fall (pp) per 1% of average wage paid as UBI x 100 (income effect)."),
    # ---------------- Business ----------------
    "inv_sigma": P(0.5, 0.25, 1.0, "Business", "Elasticity of desired capital to the user cost of capital (Chirinko et al.)."),
    "inv_adjust": P(0.25, 0.15, 0.4, "Business", "Share of the gap between desired and actual capital closed per year."),
    "inv_profit_elas": P(0.5, 0.2, 0.8, "Business", "Elasticity of desired capital to the profit share."),
    "capital_allowance": P(0.6, 0.4, 0.9, "Business", "Present value of tax depreciation allowances per £ of investment (z)."),
    "housing_rate_sens": P(4.0, 2.0, 6.0, "Business", "% fall in residential investment per 1pp rise in mortgage rates."),
    "cit_shift_semi": P(1.2, 0.5, 2.0, "Business", "Semi-elasticity of the reported corporate profit base to the tax rate (profit shifting)."),
    "subsidy_tfp_drag": P(0.4, 0.1, 0.8, "Business", "% TFP loss per 1% of GDP of untargeted business subsidies (misallocation)."),
    "uncertainty_cost": P(0.02, 0.0, 0.05, "Business", "Investment loss per unit of policy-uncertainty index."),
    # ---------------- Labour ----------------
    "okun": P(0.45, 0.3, 0.6, "Labour", "Okun coefficient: fall in unemployment rate per 1% positive output gap."),
    "u_adjust": P(0.35, 0.2, 0.5, "Labour", "Quarterly adjustment of unemployment to its Okun-implied value."),
    "nairu_adjust": P(0.06, 0.03, 0.12, "Labour", "Quarterly adjustment of structural unemployment to its policy-determined level."),
    "hysteresis": P(0.03, 0.0, 0.08, "Labour", "Quarterly pull of structural unemployment towards actual unemployment."),
    "tax_wedge_u": P(0.12, 0.05, 0.25, "Labour", "pp rise in structural unemployment per pp rise in the labour tax wedge (Bassanini & Duval ~0.28)."),
    "repl_u": P(0.06, 0.03, 0.12, "Labour", "pp rise in structural unemployment per pp rise in benefit replacement rate."),
    "union_u": P(5.0, 2.0, 8.0, "Labour", "pp rise in structural unemployment per unit rise in union bargaining index (0-1)."),
    "epl_u": P(1.0, 0.0, 2.0, "Labour", "pp rise in structural unemployment per unit rise in employment protection index."),
    "mw_u_coef": P(25.0, 10.0, 50.0, "Labour", "Structural unemployment penalty = coef x max(0, bite - safe)^2 (pp)."),
    "mw_bite_safe": P(0.60, 0.55, 0.70, "Labour", "Minimum-wage bite (to median) below which employment effects are negligible."),
    "wage_phillips": P(0.8, 0.5, 1.2, "Labour", "pp fall in wage growth per pp unemployment gap."),
    "labour_share_ec": P(0.15, 0.08, 0.25, "Labour", "Annual error-correction of wages towards the bargained labour share."),
    "eti_low": P(0.10, 0.05, 0.2, "Labour", "Elasticity of taxable income, bottom 90%."),
    "eti_high": P(0.25, 0.1, 0.4, "Labour", "Elasticity of taxable income, 90th-99th percentile."),
    "eti_top": P(0.40, 0.2, 0.8, "Labour", "Elasticity of taxable income, top 1%."),
    "real_supply_share": P(0.3, 0.1, 0.5, "Labour", "Share of taxable-income response that is real (hours/effort) rather than avoidance."),
    "part_wage_elas": P(0.10, 0.05, 0.3, "Labour", "Participation elasticity to the average net-of-tax rate."),
    # ---------------- Prices and money ----------------
    "phillips_kappa": P(0.20, 0.08, 0.35, "Prices", "pp rise in annualised core inflation per 1% output gap (2-quarter lag)."),
    "wage_passthrough": P(0.30, 0.15, 0.5, "Prices", "Pass-through of excess unit labour cost growth into prices."),
    "anchor_independent": P(0.35, 0.2, 0.5, "Prices", "Weight of the inflation target in expectations with an independent central bank."),
    "anchor_dependent": P(0.15, 0.05, 0.25, "Prices", "Weight of the inflation target in expectations without independence."),
    "taylor_pi": P(1.5, 1.2, 2.0, "Prices", "Taylor-rule response to inflation deviations (neutral stance)."),
    "taylor_gap": P(0.5, 0.25, 1.0, "Prices", "Taylor-rule response to the output gap."),
    "rate_smoothing": P(0.75, 0.5, 0.9, "Prices", "Interest-rate smoothing in the central bank reaction function."),
    "r_neutral": P(0.01, 0.0, 0.02, "Prices", "Neutral real policy rate."),
    "mortgage_adjust": P(0.15, 0.08, 0.3, "Prices", "Quarterly pass-through of Bank Rate to the effective mortgage rate (fixed-rate rollover)."),
    "longrate_adjust": P(0.30, 0.15, 0.5, "Prices", "Quarterly adjustment of the 10-year yield."),
    "qe_yield_effect": P(0.07, 0.03, 0.12, "Prices", "pp fall in long yields per 1% of GDP of QE holdings (diminishing)."),
    "risk_prem_debt": P(0.03, 0.01, 0.06, "Prices", "Sovereign risk premium coefficient on (debt/GDP - threshold)^1.5."),
    "debt_threshold": P(1.0, 0.8, 1.3, "Prices", "Debt-to-GDP ratio above which a sovereign risk premium emerges."),
    "energy_cpi_weight": P(0.08, 0.05, 0.12, "Prices", "Weight of energy in the consumer price index."),
    "import_cpi_weight": P(0.20, 0.15, 0.3, "Prices", "Weight of non-energy imports in the consumer price index."),
    "vat_passthrough": P(0.75, 0.5, 1.0, "Prices", "Share of a VAT change passed to consumer prices."),
    "mw_price_passthrough": P(0.5, 0.2, 0.8, "Prices", "Share of minimum-wage cost increases passed to prices."),
    # ---------------- External ----------------
    "x_price_elas": P(0.6, 0.3, 1.0, "External", "Export price elasticity to the real exchange rate."),
    "m_price_elas": P(0.5, 0.3, 0.9, "External", "Import price elasticity to the real exchange rate."),
    "tariff_import_elas": P(1.5, 0.8, 2.5, "External", "Import volume elasticity to tariffs."),
    "retaliation": P(0.6, 0.0, 1.0, "External", "Share of home tariffs matched by trading-partner retaliation."),
    "fx_rate_sens": P(2.5, 1.0, 4.0, "External", "% appreciation per 1pp real interest differential."),
    "world_growth": P(0.0125, 0.005, 0.025, "External", "Trend real growth of export markets."),
    "tariff_tfp": P(0.15, 0.05, 0.3, "External", "Log-TFP loss per unit average tariff rate (reduced competition/specialisation)."),
    # ---------------- Industrial ----------------
    "reg_tfp": P(0.04, 0.01, 0.08, "Industry", "Log-TFP loss per unit increase in regulatory intensity (compliance burden)."),
    "comp_tfp": P(0.03, 0.01, 0.06, "Industry", "Log-TFP gain per unit increase in competition-policy strength."),
    "protection_tfp": P(0.03, 0.01, 0.06, "Industry", "Log-TFP loss per unit strategic-industry protection."),
    "ownership_eff_scale": P(1.0, 0.0, 2.0, "Industry", "Scale on sector-specific efficiency penalties of state ownership."),
    "markup_scale": P(1.0, 0.5, 1.5, "Industry", "Scale on sector markups in private natural-monopoly sectors."),
    "wealth_tax_avoid": P(8.0, 3.0, 15.0, "Industry", "Semi-elasticity of the wealth-tax base to the wealth-tax rate."),
}


def default_params() -> Dict[str, float]:
    return {k: v.value for k, v in PARAMETERS.items()}


# ---------------------------------------------------------------------------
# Calibration targets for the baseline country (UK-like, 2026-27).  Shares of
# nominal GDP unless stated.  See presets/governments.py for sources.
# ---------------------------------------------------------------------------
CALIBRATION = {
    "gdp0": 3050.0,            # £bn nominal GDP, annual rate (2026)
    "population": 69.5,        # million
    "adults": 54.0,            # million
    "households": 28.5,        # million
    "labour_force": 34.5,      # million
    "u0": 0.048,               # unemployment rate
    "nairu0": 0.048,
    "hours": 1600.0,           # average annual hours per worker
    "median_hourly_wage": 19.0,
    "labour_share": 0.50,      # compensation incl. employer taxes / GDP
    "i_business": 0.105, "i_housing": 0.045, "exports": 0.30, "imports": 0.31,
    "private_rnd": 0.012,
    # revenue targets (share of GDP) under the UK reference policy
    "rev_income_tax": 0.096, "rev_employee_ni": 0.023, "rev_employer_ni": 0.041,
    "rev_corp_tax": 0.032, "rev_vat": 0.063, "rev_cgt": 0.0055, "rev_iht": 0.003,
    "rev_property": 0.032, "rev_other": 0.1177,
    "debt0": 0.95,             # public sector net debt / GDP
    "debt_interest0": 0.035,   # debt interest / GDP (2025-26 outturn ~3.5%)
    "wealth_to_gdp": 5.5,      # household net wealth / GDP
    "housing_wealth_share": 0.55,
    "bank_rate0": 0.04, "inflation0": 0.035, "expectations0": 0.03,
    "gilt10_0": 0.045, "mortgage0": 0.045, "corp_spread": 0.02,
    "world_inflation": 0.02,
}
