"""POLIS - an interactive government and macroeconomic simulator.

Run with:  streamlit run app.py
Everything is computed locally from the equations in /simulation; no AI or
external API is called.
"""
from __future__ import annotations

import copy
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from presets.governments import BASELINE_DATE, PRESETS, PRESET_NAMES, get_policy
from simulation import performance as perf
from simulation import scenarios as scn
from simulation.economy import Economy, quarter_label
from simulation.params import PARAMETERS, default_params
from simulation.policy import (CATEGORIES, POLICY_INDEX, SECTORS, SPENDING_LINES, defs_for_tab, describe_value,
                               normalise_bands, policy_diff, validate_policy)
from simulation.shocks import SHOCK_TYPES, Shock, draw_random_shocks
from visualisation import charts as ch

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="POLIS - Government & Economy Simulator", page_icon="🏛️", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 1.2rem; padding-bottom: 2rem;}
div[data-testid="stMetricValue"] {font-size: 1.55rem;}
.polis-title {font-size: 1.9rem; font-weight: 700; letter-spacing: .04em; margin-bottom: 0;}
.polis-sub {color: #666; margin-top: 0; font-size: .95rem;}
.small-note {color:#666; font-size:.82rem;}
.status-pill {display:inline-block; padding:2px 10px; border-radius:12px; font-size:.8rem; font-weight:600;}
</style>
""", unsafe_allow_html=True)

PAGES = ["Dashboard", "Government", "Economy", "Inequality", "Scenarios", "Events & shocks", "Performance",
         "Sensitivity", "Model documentation"]
TAB_FOR_CATEGORY = {c: c for c in CATEGORIES}


# ---------------------------------------------------------------------------
# State management
# ---------------------------------------------------------------------------
def _init_state():
    ss = st.session_state
    if "econ" in ss:
        return
    ss.gov_name = "UK-style (2026)"
    ss.start_mode = "inherited"
    ss.seed = 2026
    ss.random_shocks = False
    ss.params = default_params()
    ss.running = False
    ss.speed = 4.0
    ss.horizon = 80
    ss.ver = 0
    ss.weights = dict(perf.DEFAULT_WEIGHTS)
    ss.compare = None
    scn.ensure_sample_scenarios()
    _new_economy(get_policy(ss.gov_name))


def _new_economy(policy, manual_shocks=None):
    ss = st.session_state
    ss.econ = Economy(policy, params=ss.params, seed=ss.seed, random_shocks=ss.random_shocks,
                      start_mode=ss.start_mode, manual_shocks=manual_shocks or [], horizon=max(ss.horizon, 160),
                      government_name=ss.gov_name)
    ss.policy = copy.deepcopy(ss.econ.policy)
    ss.ver += 1
    ss.running = False


def apply_policy(new_policy):
    """Apply a policy change.  Before the first quarter it redefines the
    government's starting programme; afterwards it takes effect from the next
    quarter and is logged."""
    ss = st.session_state
    new_policy = validate_policy(new_policy)
    if ss.econ.t == 0:
        shocks = list(ss.econ.manual_shocks)
        ss.econ = Economy(new_policy, params=ss.params, seed=ss.seed, random_shocks=ss.random_shocks,
                          start_mode=ss.start_mode, manual_shocks=shocks, horizon=max(ss.horizon, 160),
                          government_name=ss.gov_name)
    else:
        ss.econ.set_policy(new_policy)
    ss.policy = copy.deepcopy(new_policy)


def _display(d, v):
    if d.kind in ("pct", "pct_gdp"):
        return float(v) * 100
    if d.kind in ("float", "gbp"):
        return float(v)
    return v


def _from_display(d, v):
    if d.kind in ("pct", "pct_gdp"):
        return float(v) / 100
    if d.kind == "gbp":
        return float(v)
    return v


def _on_change(key, wkey):
    ss = st.session_state
    d = POLICY_INDEX[key]
    new = copy.deepcopy(ss.policy)
    new[key] = _from_display(d, ss[wkey])
    apply_policy(new)
    # keep the same control shown on other tabs in sync
    for k in list(ss.keys()):
        if isinstance(k, str) and k.startswith(f"w|{ss.ver}|") and k.endswith(f"|{key}") and k != wkey:
            ss[k] = ss[wkey]


def policy_control(d, tab, disabled=False):
    ss = st.session_state
    wkey = f"w|{ss.ver}|{tab}|{d.key}"
    if wkey not in ss:
        ss[wkey] = _display(d, ss.policy[d.key])
    common = dict(key=wkey, on_change=_on_change, args=(d.key, wkey), help=d.description, disabled=disabled)
    if d.kind in ("pct", "pct_gdp"):
        step = max(d.step * 100, 0.01)
        st.slider(d.label + (" (% of GDP)" if d.kind == "pct_gdp" else " (%)"), d.lo * 100, d.hi * 100, step=step,
                  format="%.2f%%" if step < 0.1 else "%.1f%%", **common)
    elif d.kind == "gbp":
        st.number_input(d.label, min_value=float(d.lo), max_value=float(d.hi), step=float(d.step), format="%.0f", **common)
    elif d.kind == "float":
        st.slider(d.label, float(d.lo), float(d.hi), step=float(d.step), **common)
    elif d.kind == "bool":
        st.toggle(d.label, **common)
    elif d.kind == "choice":
        st.selectbox(d.label, d.choices, **common)
    st.caption(f"**Current:** {describe_value(d.key, ss.policy[d.key])}. {d.description} "
               f"*Economic purpose:* {d.purpose}")


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------
def pct(x, d=1):
    return f"{x * 100:.{d}f}%"


def money_bn(x):
    return f"£{x:,.0f}bn"


def kpi(col, label, cur, prev, fmt, invert=False, help=None):
    delta = None
    if prev is not None:
        dv = cur - prev
        delta = (f"{dv * 100:+.2f} pp" if fmt == "pct" else f"{dv:+.3f}" if fmt == "x" else f"{dv:+,.0f}")
    val = pct(cur) if fmt == "pct" else (money_bn(cur) if fmt == "bn" else f"{cur:,.0f}" if fmt == "int" else f"{cur:.3f}")
    col.metric(label, val, delta, delta_color="inverse" if invert else "normal", help=help)


def hist():
    return st.session_state.econ.history


# ---------------------------------------------------------------------------
# Sidebar: government formation and simulation controls
# ---------------------------------------------------------------------------
def sidebar():
    ss = st.session_state
    econ = ss.econ
    with st.sidebar:
        st.markdown('<p class="polis-title">POLIS</p><p class="polis-sub">Government & macroeconomic simulator</p>',
                    unsafe_allow_html=True)
        page = st.radio("Navigate", PAGES, label_visibility="collapsed", key="page")
        st.divider()
        st.markdown(f"**{econ.government_name}** government  \n**{quarter_label(econ.t)}** · quarter {econ.t} of {ss.horizon}")
        st.progress(min(econ.t / max(ss.horizon, 1), 1.0))
        c1, c2 = st.columns(2)
        if ss.running:
            if c1.button("⏸ Pause", width="stretch"):
                ss.running = False
                st.rerun()
        else:
            if c1.button("▶ Run", width="stretch", type="primary", disabled=econ.t >= ss.horizon):
                ss.running = True
                st.rerun()
        if c2.button("⟲ Restart", width="stretch", help="Return to the original starting point with the "
                     "government's initial policies (later policy changes are discarded; scheduled shocks kept)."):
            shocks = [s for s in econ.manual_shocks]
            init = copy.deepcopy(econ.initial_policy)
            _new_economy(init, shocks)
            st.rerun()
        c3, c4 = st.columns(2)
        if c3.button("+1 quarter", width="stretch", disabled=ss.running):
            econ.step(1)
            st.rerun()
        if c4.button("+1 year", width="stretch", disabled=ss.running):
            econ.step(4)
            st.rerun()
        ss.speed = st.slider("Speed (quarters per second)", 0.5, 10.0, float(ss.speed), 0.5)
        ss.horizon = st.select_slider("Run until (quarters)", [20, 40, 60, 80, 100, 120, 160],
                                      value=ss.horizon if ss.horizon in [20, 40, 60, 80, 100, 120, 160] else 80)
        st.divider()
        with st.expander("Form a new government", expanded=econ.t == 0 and econ.government_name == "UK-style (2026)"):
            name = st.selectbox("Government", PRESET_NAMES, index=PRESET_NAMES.index(ss.gov_name)
                                if ss.gov_name in PRESET_NAMES else 0)
            st.caption(PRESETS[name]["description"])
            mode = st.radio("Starting conditions", ["inherited", "common"], horizontal=True,
                            index=0 if ss.start_mode == "inherited" else 1,
                            format_func=lambda m: "Inherited" if m == "inherited" else "Common baseline",
                            help="Inherited: the economy has already run for 10 years under this government's "
                                 "policies. Common baseline: every government starts from the same UK-calibrated "
                                 "country and implements its programme on day one.")
            seed = st.number_input("Random seed", 0, 10_000_000, int(ss.seed), 1)
            rnd = st.toggle("Random external shocks", value=ss.random_shocks)
            if st.button("Form government", type="primary", width="stretch"):
                ss.gov_name, ss.start_mode, ss.seed, ss.random_shocks = name, mode, int(seed), rnd
                _new_economy(get_policy(name))
                st.rerun()
        st.caption("All results come from the model's equations. No AI services are used.")
    return page


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
def page_dashboard():
    econ = st.session_state.econ
    h = hist()
    cur = h[-1]
    prev = h[-5] if len(h) >= 5 else (h[0] if len(h) > 1 else None)
    st.markdown(f"## Republic of Polis · {cur['quarter']}")
    st.caption(f"A fictional economy calibrated to the UK in {BASELINE_DATE}. Governing: **{econ.government_name}** "
               f"({'inherited' if econ.start_mode == 'inherited' else 'common-baseline'} start). "
               "Deltas compare with four quarters earlier.")
    c = st.columns(6)
    P = (lambda k: prev[k]) if prev else (lambda k: None)
    kpi(c[0], "Real GDP", cur["gdp_real"], P("gdp_real"), "bn")
    kpi(c[1], "GDP growth (yoy)", cur["gdp_growth_yoy"], P("gdp_growth_yoy"), "pct")
    kpi(c[2], "CPI inflation", cur["inflation"], P("inflation"), "pct", invert=True)
    kpi(c[3], "Unemployment", cur["unemployment"], P("unemployment"), "pct", invert=True)
    kpi(c[4], "Public debt / GDP", cur["debt_gdp"], P("debt_gdp"), "pct", invert=True)
    kpi(c[5], "Gini (disposable)", cur["gini"], P("gini"), "x", invert=True)
    c = st.columns(6)
    kpi(c[0], "GDP per person (£)", cur["gdp_per_capita"], P("gdp_per_capita"), "int")
    kpi(c[1], "Bank Rate", cur["bank_rate"], P("bank_rate"), "pct")
    kpi(c[2], "Budget deficit / GDP", cur["deficit_gdp"], P("deficit_gdp"), "pct", invert=True)
    kpi(c[3], "Output gap", cur["output_gap"], P("output_gap"), "pct")
    kpi(c[4], "Relative poverty", cur["poverty"], P("poverty"), "pct", invert=True)
    kpi(c[5], "Median household income (£, real)", cur["median_disp_income_real"], P("median_disp_income_real"), "int")

    ev = econ.events
    l, r = st.columns(2)
    l.plotly_chart(ch.line_chart(h, ["gdp_real", "potential"], ["Real GDP", "Potential output"],
                                 "Real GDP and potential (£bn, 2026 prices)", events=ev), width="stretch")
    r.plotly_chart(ch.line_chart(h, ["inflation", "bank_rate"], ["CPI inflation", "Bank Rate"],
                                 "Inflation and interest rates", pct=True, events=ev,
                                 ref_line=econ.policy["inflation_target"] * 100), width="stretch")
    l, r = st.columns(2)
    l.plotly_chart(ch.line_chart(h, ["unemployment", "nairu"], ["Unemployment", "Structural (NAIRU)"],
                                 "Unemployment", pct=True, events=ev), width="stretch")
    r.plotly_chart(ch.line_chart(h, ["debt_gdp", "deficit_gdp"], ["Debt", "Deficit"],
                                 "Public finances (% of GDP)", pct=True, events=ev), width="stretch")
    l, r = st.columns([3, 2])
    with l:
        st.plotly_chart(ch.line_chart(h, ["gini", "top10_share", "poverty"], ["Gini", "Top 10% income share", "Poverty rate"],
                                      "Inequality", pct=True, events=ev), width="stretch")
    with r:
        st.markdown("#### Latest events")
        recent = list(reversed(econ.events[-10:]))
        if recent:
            for e in recent:
                st.markdown(f"<span class='small-note'>{e['quarter']} · **{e['category']}**</span>  \n{e['text']}",
                            unsafe_allow_html=True)
        sc = perf.objective_scores(h)
        st.markdown(f"#### Overall performance score: **{perf.overall_score(sc, st.session_state.weights):.0f}/100**")
        st.caption("Using your objective weights (Performance page). Scores show trade-offs, not a single right answer.")


def page_government():
    ss = st.session_state
    econ = ss.econ
    cur = hist()[-1]
    st.markdown("## Government control panel")
    if econ.t == 0:
        st.info("The simulation has not started: changes here redefine the government's starting programme. "
                "After the first quarter, every change is logged and takes effect from the next quarter.")
    else:
        st.caption("Changes take effect from the next quarter and are recorded in the event log. Spending changes "
                   "phase in over about a year; investment in infrastructure, education and R&D affects productivity "
                   "with multi-year lags.")
    c = st.columns(5)
    c[0].metric("Revenue", pct(cur["revenue_gdp"]), help="Share of GDP")
    c[1].metric("Spending", pct(cur["spending_gdp"]))
    c[2].metric("Deficit", pct(cur["deficit_gdp"]))
    c[3].metric("Debt", pct(cur["debt_gdp"], 0))
    c[4].metric("Debt interest", pct(cur["debt_interest_gdp"]))
    tabs = st.tabs(["Taxation", "Expenditure", "Monetary policy", "Labour market", "Industrial policy",
                    "Social policy", "Budget overview"])
    with tabs[0]:
        tab_taxation()
    with tabs[1]:
        tab_expenditure()
    with tabs[2]:
        tab_monetary()
    with tabs[3]:
        _generic_tab("Labour market")
    with tabs[4]:
        tab_industrial()
    with tabs[5]:
        _generic_tab("Social policy")
    with tabs[6]:
        l, r = st.columns(2)
        l.plotly_chart(ch.breakdown_bar(cur["revenue_breakdown"], "Revenue by source (% of GDP)", cur["gdp_nominal"],
                                        ch.SERIES[0], 420), width="stretch")
        r.plotly_chart(ch.breakdown_bar(cur["spending_breakdown"], "Spending by programme (% of GDP)",
                                        cur["gdp_nominal"], ch.SERIES[1], 520), width="stretch")
        st.plotly_chart(ch.line_chart(hist(), ["revenue_gdp", "spending_gdp", "primary_deficit_gdp", "debt_interest_gdp"],
                                      ["Revenue", "Spending", "Primary deficit", "Debt interest"],
                                      "Budget over time (% of GDP)", pct=True), width="stretch")


def _generic_tab(tab):
    defs = defs_for_tab(tab)
    cols = st.columns(2)
    for i, d in enumerate(defs):
        with cols[i % 2]:
            policy_control(d, tab)


def tab_taxation():
    ss = st.session_state
    st.markdown("#### Income tax bands")
    st.caption("Each row is a band: the rate applies to individual income from its threshold up to the next "
               "threshold. Edit rates and thresholds, add new bands with the + row, or delete bands. The first band "
               "(0%) is the personal allowance. Thresholds are uprated with consumer prices.")
    bands = ss.policy["income_tax_bands"]
    df = pd.DataFrame([{"Band": b["name"], "Threshold (£)": float(b["threshold"]), "Rate (%)": b["rate"] * 100}
                       for b in bands])
    edited = st.data_editor(df, num_rows="dynamic", width="stretch", key=f"bands|{ss.ver}",
                            column_config={"Threshold (£)": st.column_config.NumberColumn(min_value=0, step=500, format="£%d"),
                                           "Rate (%)": st.column_config.NumberColumn(min_value=0.0, max_value=95.0, step=0.5,
                                                                                     format="%.1f%%")})
    new_bands = normalise_bands([{"name": r["Band"], "threshold": r["Threshold (£)"], "rate": (r["Rate (%)"] or 0) / 100}
                                 for _, r in edited.dropna(subset=["Threshold (£)"]).iterrows()])
    if new_bands != normalise_bands(bands):
        new = copy.deepcopy(ss.policy)
        new["income_tax_bands"] = new_bands
        apply_policy(new)
        st.rerun()
    st.divider()
    _generic_tab("Taxation")


def tab_expenditure():
    ss = st.session_state
    econ = ss.econ
    s = econ.s
    trend_nom = s["P"] * s["Ystar"]
    st.caption("Each line can be set as a share of trend GDP (grows with the economy) or as a fixed real amount in "
               "£bn at 2026 prices (uprated with inflation). Only purchases of goods, services and staff count in G; "
               "pensions and welfare are transfers that enter household income, so nothing is double-counted.")
    cols = st.columns(2)
    for i, line in enumerate(SPENDING_LINES):
        d = POLICY_INDEX[line]
        with cols[i % 2]:
            with st.container(border=True):
                mkey = f"mode|{ss.ver}|{line}"
                mode_now = ss.policy.get(f"{line}_mode", "pct")
                mode = st.radio(f"{d.label}: set as", ["pct", "abs"], index=0 if mode_now == "pct" else 1,
                                format_func=lambda m: "% of GDP" if m == "pct" else "£bn (2026 prices)",
                                horizontal=True, key=mkey)
                if mode != mode_now:
                    new = copy.deepcopy(ss.policy)
                    new[f"{line}_mode"] = mode
                    if mode == "abs":
                        new[f"{line}_abs"] = round(new[line] * trend_nom / s["P"], 1)
                    else:
                        if new.get(f"{line}_abs") is not None:
                            new[line] = float(np.clip(new[f"{line}_abs"] * s["P"] / trend_nom, d.lo, d.hi))
                    apply_policy(new)
                    st.rerun()
                if mode == "pct":
                    policy_control(d, "Expenditure")
                else:
                    akey = f"abs|{ss.ver}|{line}"
                    val = st.number_input(f"{d.label} (£bn, 2026 prices)", 0.0, 5000.0,
                                          float(ss.policy.get(f"{line}_abs") or 0.0), 1.0, key=akey, help=d.description)
                    if abs(val - float(ss.policy.get(f"{line}_abs") or 0.0)) > 1e-9:
                        new = copy.deepcopy(ss.policy)
                        new[f"{line}_abs"] = val
                        apply_policy(new)
                    st.caption(f"≈ {val * s['P'] / trend_nom * 100:.2f}% of trend GDP now. {d.purpose}")


def tab_monetary():
    ss = st.session_state
    cur = hist()[-1]
    indep = ss.policy["cb_independent"]
    c = st.columns(4)
    c[0].metric("Bank Rate (actual)", pct(cur["bank_rate"], 2))
    c[1].metric("10-year gilt yield", pct(cur["gilt_10y"], 2))
    c[2].metric("Effective mortgage rate", pct(cur["mortgage_rate"], 2))
    c[3].metric("QE holdings", pct(cur["qe_stock"], 1) + " of GDP")
    if indep:
        st.info("The central bank is independent: it sets Bank Rate itself using a Taylor-type rule with your "
                "inflation target and stance, and adds QE at the lower bound. Your base-rate setting is ignored "
                "until you remove independence.")
    cols = st.columns(2)
    for i, d in enumerate(defs_for_tab("Monetary policy")):
        with cols[i % 2]:
            policy_control(d, "Monetary policy", disabled=(d.key == "base_rate" and indep))
    st.caption("Transmission lags: Bank Rate reaches the effective mortgage rate gradually (about 15% per quarter as "
               "fixed-rate deals roll over), consumption and investment respond over several quarters, and the "
               "output gap feeds into inflation with a two-quarter lag. The exchange-rate channel acts faster.")


def tab_industrial():
    ss = st.session_state
    defs = [d for d in defs_for_tab("Industrial policy") if not d.key.startswith("own_")]
    cols = st.columns(2)
    for i, d in enumerate(defs):
        with cols[i % 2]:
            policy_control(d, "Industrial policy")
    st.markdown("#### Ownership of major sectors")
    st.caption("Raising public ownership nationalises part of a sector: compensation at about 1.5x sector output is "
               "added to public debt. Lowering it privatises, with sale proceeds (at a 15% discount) reducing debt.")
    cols = st.columns(3)
    from simulation.businesses import SECTOR_DATA
    for i, sct in enumerate(SECTORS):
        d = POLICY_INDEX[f"own_{sct}"]
        with cols[i % 3]:
            with st.container(border=True):
                policy_control(d, "Industrial policy")
                b1, b2 = st.columns(2)
                if b1.button("Nationalise", key=f"nat|{ss.ver}|{sct}", width="stretch",
                             disabled=ss.policy[d.key] >= 1.0):
                    new = copy.deepcopy(ss.policy)
                    new[d.key] = 1.0
                    apply_policy(new)
                    st.session_state.ver += 1
                    st.rerun()
                if b2.button("Privatise", key=f"priv|{ss.ver}|{sct}", width="stretch",
                             disabled=ss.policy[d.key] <= 0.0):
                    new = copy.deepcopy(ss.policy)
                    new[d.key] = 0.0
                    apply_policy(new)
                    st.session_state.ver += 1
                    st.rerun()
                st.caption(f"Sector size ≈ {SECTOR_DATA[sct]['weight'] * 100:.1f}% of GDP. Efficiency cost of full "
                           f"public ownership: {SECTOR_DATA[sct]['eff'] * 100:.0f}% of sector TFP; private markup "
                           f"before regulation: {SECTOR_DATA[sct]['markup'] * 100:.0f}%.")


def page_economy():
    h = hist()
    ev = st.session_state.econ.events
    cur = h[-1]
    st.markdown("## The economy")
    t1, t2, t3, t4, t5, t6 = st.tabs(["GDP & demand", "Supply & productivity", "Labour market", "Prices & money",
                                      "Business & sectors", "Households & external"])
    with t1:
        st.plotly_chart(ch.gdp_components(h), width="stretch")
        l, r = st.columns(2)
        l.plotly_chart(ch.stacked_area(h, ["C", "I_bus", "I_house", "G"],
                                       ["Consumption", "Business investment", "Housing investment", "Government"],
                                       "Domestic demand (% of GDP)", share_of="gdp_real"), width="stretch")
        r.plotly_chart(ch.line_chart(h, ["gdp_growth_yoy", "gdp_growth_q_ann"], ["Year on year", "Quarter (annualised)"],
                                     "Real GDP growth", pct=True, events=ev), width="stretch")
    with t2:
        l, r = st.columns(2)
        l.plotly_chart(ch.line_chart(h, ["output_gap"], ["Output gap"], "Aggregate demand vs supply: output gap",
                                     pct=True, events=ev, ref_line=0), width="stretch")
        r.plotly_chart(ch.line_chart(h, ["productivity"], ["Output per hour (£, 2026 prices)"], "Labour productivity"),
                       width="stretch")
        l, r = st.columns(2)
        l.plotly_chart(ch.line_chart(h, ["tfp_index", "human_capital_index", "rnd_stock_index", "health_index"],
                                     ["Policy-driven TFP", "Education capital", "R&D stock", "Population health"],
                                     "Drivers of productivity (index, start = 1)"), width="stretch")
        r.plotly_chart(ch.line_chart(h, ["private_capital", "public_capital"], ["Private capital", "Public infrastructure"],
                                     "Capital stocks (£bn, 2026 prices)"), width="stretch")
    with t3:
        l, r = st.columns(2)
        l.plotly_chart(ch.line_chart(h, ["unemployment", "nairu"], ["Unemployment", "Structural (NAIRU)"],
                                     "Cyclical vs structural unemployment", pct=True, events=ev), width="stretch")
        r.plotly_chart(ch.line_chart(h, ["participation"], ["Participation rate"], "Labour-force participation", pct=True),
                       width="stretch")
        l, r = st.columns(2)
        l.plotly_chart(ch.line_chart(h, ["wage_growth", "inflation"], ["Nominal wage growth", "CPI inflation"],
                                     "Wage pressure", pct=True), width="stretch")
        r.plotly_chart(ch.line_chart(h, ["employment", "labour_force"], ["Employment", "Labour force"],
                                     "Employment (millions)"), width="stretch")
        st.caption(f"Minimum wage bite (to median hourly pay): {cur['min_wage_bite']:.2f}. Labour share of GDP: "
                   f"{pct(cur['labour_share'])}.")
    with t4:
        l, r = st.columns(2)
        l.plotly_chart(ch.line_chart(h, ["inflation", "core_inflation", "expected_inflation"],
                                     ["CPI", "Domestic (core)", "Expectations"], "Inflation", pct=True, events=ev),
                       width="stretch")
        r.plotly_chart(ch.line_chart(h, ["bank_rate", "gilt_10y", "mortgage_rate"], ["Bank Rate", "10-year gilt", "Mortgage rate"],
                                     "Interest rates", pct=True), width="stretch")
        l, r = st.columns(2)
        l.plotly_chart(ch.line_chart(h, ["exchange_rate"], ["Exchange rate (index, + = stronger)"], "Exchange rate"),
                       width="stretch")
        r.plotly_chart(ch.line_chart(h, ["risk_premium", "qe_stock"], ["Sovereign risk premium", "QE (% of GDP)"],
                                     "Financial conditions", pct=True), width="stretch")
    with t5:
        l, r = st.columns(2)
        l.plotly_chart(ch.line_chart(h, ["I_bus"], ["Business investment"], "Business investment (£bn, 2026 prices)"),
                       width="stretch")
        r.plotly_chart(ch.line_chart(h, ["profit_share", "labour_share"], ["Private after-tax profit share", "Labour share"],
                                     "Factor shares", pct=True), width="stretch")
        l, r = st.columns(2)
        l.plotly_chart(ch.sector_pie(cur["sectors"], "Output by sector (indicative)"), width="stretch")
        own = st.session_state.econ.policy
        r.dataframe(pd.DataFrame([{"Sector": s.capitalize(), "Public ownership": pct(own[f'own_{s}'], 0),
                                   "Share of GDP": pct(cur["sectors"][s])} for s in SECTORS]),
                    hide_index=True, width="stretch")
        r.caption(f"Average markup over cost: {pct(cur['markup'])}. Policy uncertainty index: {cur['uncertainty']:.2f} "
                  "(large policy changes temporarily deter investment).")
    with t6:
        l, r = st.columns(2)
        l.plotly_chart(ch.line_chart(h, ["household_disp_income_real"], ["Household disposable income"],
                                     "Real household disposable income (£bn, 2026 prices)"), width="stretch")
        r.plotly_chart(ch.line_chart(h, ["asset_prices"], ["Real asset prices"], "Asset prices (index)"),
                       width="stretch")
        l, r = st.columns(2)
        l.plotly_chart(ch.line_chart(h, ["X", "M"], ["Exports", "Imports"], "Trade (£bn, 2026 prices)"),
                       width="stretch")
        r.plotly_chart(ch.line_chart(h, ["trade_balance_gdp"], ["Trade balance"], "Trade balance (% of GDP)", pct=True,
                                     ref_line=0), width="stretch")


def page_inequality():
    h = hist()
    econ = st.session_state.econ
    cur, first = h[-1], h[0]
    st.markdown("## Inequality and household incomes")
    st.caption("Households are modelled as 100 equal-sized groups ranked by baseline market income and reported as "
               "deciles (D1 = lowest). Incomes are £ per household per year in current prices. Poverty = share of "
               "households below 60% of median disposable income (not equivalised).")
    c = st.columns(5)
    kpi(c[0], "Gini (disposable)", cur["gini"], first["gini"], "x", invert=True)
    kpi(c[1], "Gini (market income)", cur["gini_market"], first["gini_market"], "x", invert=True)
    kpi(c[2], "Top 10% income share", cur["top10_share"], first["top10_share"], "pct")
    kpi(c[3], "Bottom 10% income share", cur["bottom10_share"], first["bottom10_share"], "pct")
    kpi(c[4], "Top 10% wealth share", cur["wealth_top10"], first["wealth_top10"], "pct")
    st.caption("Deltas compare with the start of the government's term.")
    d, d0 = cur["deciles"], first["deciles"]
    l, r = st.columns(2)
    l.plotly_chart(ch.decile_bars({"Market income": d["market_income"], "Disposable income": d["disp_income"]},
                                  f"Income by decile, {cur['quarter']}"), width="stretch")
    r.plotly_chart(ch.decile_bars({"Taxes paid": d["taxes"], "Benefits received": d["benefits"]},
                                  "Direct taxes and cash/in-kind benefits by decile"), width="stretch")
    l, r = st.columns(2)
    defl = d["price_level"] / d0["price_level"]
    real_change = [(a / defl / b - 1) * 100 for a, b in zip(d["disp_income"], d0["disp_income"])]
    l.plotly_chart(ch.decile_bars({"Real change in disposable income (%)": real_change},
                                  f"Real disposable income change since {first['quarter']} (%)", money=False),
                   width="stretch")
    r.plotly_chart(ch.decile_bars({"Consumption": d["consumption"], "Saving": d["savings"]},
                                  "Consumption and saving by decile"), width="stretch")
    l, r = st.columns(2)
    l.plotly_chart(ch.decile_bars({"Net wealth": d["wealth"]}, "Average household wealth by income decile"),
                   width="stretch")
    r.plotly_chart(ch.lorenz({first["quarter"]: d0["disp_income"], cur["quarter"]: d["disp_income"]}),
                   width="stretch")
    l, r = st.columns(2)
    l.plotly_chart(ch.line_chart(h, ["gini", "gini_market", "wealth_gini"], ["Disposable income", "Market income", "Wealth"],
                                 "Gini coefficients", pct=True, events=econ.events), width="stretch")
    r.plotly_chart(ch.line_chart(h, ["poverty", "top10_share", "bottom10_share"],
                                 ["Relative poverty", "Top 10% share", "Bottom 10% share"],
                                 "Poverty and income shares", pct=True), width="stretch")
    st.dataframe(pd.DataFrame({
        "Decile": [f"D{i}" for i in range(1, 11)],
        "Market income (£)": np.round(d["market_income"]), "Taxes (£)": np.round(d["taxes"]),
        "Benefits (£)": np.round(d["benefits"]), "Disposable income (£)": np.round(d["disp_income"]),
        "Consumption (£)": np.round(d["consumption"]), "Saving (£)": np.round(d["savings"]),
        "Wealth (£)": np.round(d["wealth"])}), hide_index=True, width="stretch")


COMPARE_METRICS = [("gdp_real", "Real GDP (£bn)", False), ("gdp_per_capita", "GDP per person (£)", False),
                   ("gdp_growth_yoy", "GDP growth (yoy)", True), ("inflation", "CPI inflation", True),
                   ("unemployment", "Unemployment", True), ("debt_gdp", "Public debt (% GDP)", True),
                   ("deficit_gdp", "Budget deficit (% GDP)", True), ("gini", "Gini (disposable)", True),
                   ("poverty", "Relative poverty", True), ("productivity", "Output per hour (£)", False),
                   ("household_disp_income_real", "Household disposable income (£bn real)", False)]


def page_scenarios():
    ss = st.session_state
    econ = ss.econ
    st.markdown("## Scenarios")
    with st.container(border=True):
        st.markdown("#### Save the current simulation")
        c1, c2, c3 = st.columns([2, 3, 1])
        name = c1.text_input("Scenario name", value=f"{econ.government_name} {quarter_label(econ.t)}")
        notes = c2.text_input("Notes", value="")
        c3.write("")
        if c3.button("Save", type="primary", width="stretch"):
            path = scn.save_scenario(scn.scenario_from_economy(econ, name, notes))
            st.success(f"Saved to {path.relative_to(ROOT)}")
    saved = scn.list_scenarios()
    st.markdown("#### Saved scenarios")
    if not saved:
        st.info("No saved scenarios yet.")
    else:
        rows = []
        for s in saved:
            res = s.get("results", {})
            end = lambda k: res.get(k, [np.nan])[-1] if res.get(k) else np.nan
            rows.append({"Name": s["name"], "Government": s.get("government"), "Start": s.get("start_mode"),
                         "Quarters": s.get("quarters"), "Policy changes": len(s.get("policy_schedule", [])),
                         "Shocks": len(s.get("manual_shocks", [])), "Random shocks": s.get("random_shocks"),
                         "Seed": s.get("seed"), "End GDP (£bn)": round(end("gdp_real")),
                         "End debt": pct(end("debt_gdp"), 0), "End Gini": round(end("gini"), 3),
                         "Saved": s.get("saved_at")})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        c1, c2, c3 = st.columns([3, 1, 1])
        pick = c1.selectbox("Select a saved scenario", [s["name"] for s in saved])
        if c2.button("Load", width="stretch"):
            s = scn.load_scenario(pick)
            ss.gov_name = s.get("government", ss.gov_name)
            ss.seed, ss.random_shocks, ss.start_mode = s.get("seed", 42), s.get("random_shocks", False), s.get("start_mode", "common")
            ss.params = {**default_params(), **s.get("params", {})}
            ss.econ = scn.run_scenario(s, s.get("quarters", 0))
            ss.econ.initial_policy = validate_policy(s["initial_policy"])
            ss.policy = copy.deepcopy(ss.econ.policy)
            ss.ver += 1
            ss.running = False
            st.rerun()
        if c3.button("Delete", width="stretch"):
            scn.delete_scenario(pick)
            st.rerun()
        with st.expander("Historical results of a saved scenario"):
            s = scn.load_scenario(pick)
            res = s.get("results", {})
            if res:
                n = len(res["gdp_real"])
                pseudo = [{"quarter": quarter_label(i), **{k: res[k][i] for k in res}} for i in range(n)]
                l, r = st.columns(2)
                l.plotly_chart(ch.line_chart(pseudo, ["gdp_real"], ["Real GDP"], f"{pick}: real GDP"), width="stretch")
                r.plotly_chart(ch.line_chart(pseudo, ["inflation", "unemployment", "debt_gdp"],
                                             ["Inflation", "Unemployment", "Debt/GDP"], f"{pick}: key indicators", pct=True),
                               width="stretch")

    st.divider()
    st.markdown("#### Compare scenarios side by side")
    names = [s["name"] for s in saved]
    options = ["(current simulation)"] + names
    chosen = st.multiselect("Scenarios to compare", options, default=names[:3] if len(names) >= 2 else options[:2])
    c1, c2, c3 = st.columns(3)
    quarters = c1.slider("Horizon (quarters)", 8, 160, 80, 4)
    harmon = c2.toggle("Identical conditions", value=True,
                       help="Run every scenario from the common baseline with the reference scenario's seed, random "
                            "shocks, manual shocks and parameters, so differences come only from policy.")
    reference = c3.selectbox("Reference scenario (conditions & policy diff)", chosen or options)
    if st.button("Run comparison", type="primary", disabled=len(chosen) < 2):
        current = scn.scenario_from_economy(econ, "(current simulation)")
        pool = {s["name"]: s for s in saved}
        pool["(current simulation)"] = current
        sel = [pool[n] for n in chosen]
        with st.spinner("Running scenarios under identical conditions..."):
            runs = scn.compare_scenarios(sel, quarters, harmonise=harmon, reference=pool[reference])
        ss.compare = {"runs": {k: v.history for k, v in runs.items()}, "pool": {n: pool[n] for n in chosen},
                      "reference": reference, "quarters": quarters}
    if ss.compare:
        cmp_ = ss.compare
        runs = cmp_["runs"]
        cols = st.columns(2)
        for i, (k, lab, is_pct) in enumerate(COMPARE_METRICS):
            cols[i % 2].plotly_chart(ch.comparison_lines(runs, k, lab, pct=is_pct), width="stretch")
        rows = []
        for n, hist_ in runs.items():
            end = hist_[-1]
            g = (end["gdp_real"] / hist_[0]["gdp_real"]) ** (4 / max(len(hist_) - 1, 1)) - 1
            rows.append({"Scenario": n, "Avg GDP growth": pct(g, 2), "End GDP (£bn)": f"{end['gdp_real']:,.0f}",
                         "End GDP/person (£)": f"{end['gdp_per_capita']:,.0f}",
                         "Avg inflation": pct(np.mean([x["inflation"] for x in hist_[1:]]), 2),
                         "Avg unemployment": pct(np.mean([x["unemployment"] for x in hist_[1:]]), 2),
                         "End debt": pct(end["debt_gdp"], 0), "End deficit": pct(end["deficit_gdp"]),
                         "End Gini": f"{end['gini']:.3f}", "End poverty": pct(end["poverty"]),
                         "Score": f"{perf.overall_score(perf.objective_scores(hist_), ss.weights):.0f}"})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.plotly_chart(ch.radar({n: perf.objective_scores(hst) for n, hst in runs.items()}), width="stretch")
        st.markdown("##### Which policies differ?")
        ref = cmp_["pool"][cmp_["reference"]]
        for n, s in cmp_["pool"].items():
            if n == cmp_["reference"]:
                continue
            diff = policy_diff(ref["initial_policy"], s["initial_policy"])
            with st.expander(f"{n} vs {cmp_['reference']}: {len(diff)} initial settings differ; "
                             f"{len(s.get('policy_schedule', []))} later policy changes"):
                if diff:
                    st.dataframe(pd.DataFrame(diff, columns=["Policy", cmp_["reference"], n]), hide_index=True,
                                 width="stretch")
        st.markdown("##### Policy attribution")
        st.caption("Switch one policy area at a time from the reference scenario's settings to another scenario's, "
                   "holding everything else equal, to see which areas generate the difference at the horizon. "
                   "Policy interactions mean the parts need not add up to the total.")
        others = [n for n in cmp_["pool"] if n != cmp_["reference"]]
        if others:
            alt = st.selectbox("Attribute differences for", others)
            if st.button("Run attribution"):
                metrics = ["gdp_real", "unemployment", "inflation", "debt_gdp", "gini", "poverty"]
                with st.spinner("Running counterfactual simulations..."):
                    rows = scn.attribute_differences(ref, cmp_["pool"][alt], cmp_["quarters"], metrics)
                df = pd.DataFrame(rows)
                df["gdp_real"] = df["gdp_real"].map(lambda v: f"{v:+,.0f} £bn")
                for m in metrics[1:]:
                    df[m] = df[m].map(lambda v: f"{v * 100:+.2f} pp" if m != "gini" else f"{v:+.3f}")
                df.columns = ["Policy area", "Real GDP", "Unemployment", "Inflation", "Debt/GDP", "Gini", "Poverty"]
                st.dataframe(df, hide_index=True, width="stretch")


def page_events():
    ss = st.session_state
    econ = ss.econ
    st.markdown("## Events and economic shocks")
    l, r = st.columns([2, 3])
    with l:
        with st.container(border=True):
            st.markdown("#### Introduce a shock")
            kind = st.selectbox("Shock", list(SHOCK_TYPES))
            st.caption(SHOCK_TYPES[kind]["description"])
            start = st.number_input("Starts in quarter", econ.t + 1, econ.t + 200, econ.t + 1, 1,
                                    help=f"Next quarter is {econ.t + 1} ({quarter_label(econ.t + 1)}).")
            duration = st.slider("Duration (quarters)", 1, 16, int(SHOCK_TYPES[kind]["duration"]))
            mag = st.slider("Magnitude (1 = severe historical episode)", -1.0, 3.0, 1.0, 0.1)
            if st.button("Schedule shock", type="primary", width="stretch"):
                econ.add_shock(Shock(kind, int(start), int(duration), float(mag)))
                st.rerun()
        with st.container(border=True):
            st.markdown("#### Random external shocks")
            on = st.toggle("Enable random shocks", value=econ.random_shocks_enabled,
                           help="Drawn from the seed for the whole horizon, so scenarios with the same seed face the "
                                "same shocks.")
            if on != econ.random_shocks_enabled:
                econ.random_shocks_enabled = on
                econ.random_shocks = draw_random_shocks(econ.seed, econ.horizon + 400) if on else []
                ss.random_shocks = on
                econ._log("Simulation", f"Random external shocks {'enabled' if on else 'disabled'}.")
                st.rerun()
            upcoming = [s for s in econ.random_shocks if s.start > econ.t]
            st.caption(f"{len(econ.random_shocks)} random shocks drawn for this seed; future ones are hidden from "
                       "the government until they hit." if on else "Random shocks are off.")
    with r:
        st.markdown("#### Scheduled and past manual shocks")
        if econ.manual_shocks:
            for i, s in enumerate(econ.manual_shocks):
                c1, c2 = st.columns([5, 1])
                status = "upcoming" if s.start > econ.t else ("active" if s.start + s.duration > econ.t else "past")
                c1.markdown(f"**{s.kind}** · {quarter_label(s.start)} · {s.duration} quarters · magnitude "
                            f"{s.magnitude:.1f} · *{status}*")
                if s.start > econ.t and c2.button("Remove", key=f"rm{i}"):
                    econ.manual_shocks.pop(i)
                    econ._log("Shock", f"Scheduled {s.kind} cancelled.")
                    st.rerun()
        else:
            st.caption("No manual shocks yet.")
        st.plotly_chart(ch.event_timeline(hist(), econ.events), width="stretch")
    st.markdown("#### Event log")
    cats = sorted({e["category"] for e in econ.events})
    show = st.multiselect("Categories", cats, default=cats)
    log = [e for e in reversed(econ.events) if e["category"] in show]
    st.dataframe(pd.DataFrame([{"Quarter": e["quarter"], "Category": e["category"], "Event": e["text"]} for e in log]),
                 hide_index=True, width="stretch", height=420)


def page_performance():
    ss = st.session_state
    h = hist()
    st.markdown("## Government performance")
    st.caption("Set how much your government cares about each objective. The overall score is a weighted average; "
               "the individual indicators are always shown, because different priorities justify different policies.")
    l, r = st.columns([1, 2])
    with l:
        for k, desc in perf.OBJECTIVES.items():
            ss.weights[k] = st.slider(k, 0.0, 5.0, float(ss.weights.get(k, 1.0)), 0.5, help=desc, key=f"wt_{k}")
        if st.button("Reset weights"):
            ss.weights = dict(perf.DEFAULT_WEIGHTS)
            for k in perf.OBJECTIVES:
                st.session_state.pop(f"wt_{k}", None)
            st.rerun()
    with r:
        sc = perf.objective_scores(h)
        st.metric("Overall weighted score", f"{perf.overall_score(sc, ss.weights):.1f} / 100")
        start_sc = perf.objective_scores(h, 0)
        st.plotly_chart(ch.radar({f"Start ({h[0]['quarter']})": start_sc, f"Now ({h[-1]['quarter']})": sc}),
                        width="stretch")
    st.dataframe(pd.DataFrame([{"Objective": k, "Score": f"{v:.0f}", "Weight": ss.weights[k], "How it is measured": perf.OBJECTIVES[k]}
                               for k, v in sc.items()]), hide_index=True, width="stretch")
    if len(h) > 1:
        sh = perf.score_history(h, ss.weights)
        keys = ["Overall", "Economic growth", "Price stability", "Full employment", "Fiscal sustainability",
                "Income equality", "Poverty reduction", "Living standards"]
        st.plotly_chart(ch.line_chart(sh, keys, keys, "Scores over time (0-100)", height=380), width="stretch")


def page_sensitivity():
    ss = st.session_state
    econ = ss.econ
    st.markdown("## Sensitivity analysis")
    st.caption("Re-run the current government's programme (its initial policies and any later changes, with the same "
               "seed and shocks) under different behavioural assumptions to see how much the conclusions depend on "
               "them.")
    base = scn.scenario_from_economy(econ, "current")
    groups = sorted({p.group for p in PARAMETERS.values()})
    c1, c2, c3 = st.columns(3)
    group = c1.selectbox("Parameter group", groups)
    pnames = [k for k, p in PARAMETERS.items() if p.group == group]
    pname = c2.selectbox("Parameter", pnames, format_func=lambda k: f"{k}: {PARAMETERS[k].description[:60]}")
    quarters = c3.slider("Horizon (quarters)", 8, 160, max(econ.t, 40), 4)
    metric_opts = {lab: (k, p) for k, lab, p in COMPARE_METRICS}
    metric_lab = st.selectbox("Outcome", list(metric_opts))
    mkey, mpct = metric_opts[metric_lab]
    p = PARAMETERS[pname]
    st.caption(f"**{pname}** — {p.description} Central {p.value}, range {p.low} to {p.high}.")
    if st.button("Run sensitivity for this parameter", type="primary"):
        runs = {}
        for lab, val in [("Low", p.low), ("Central", ss.params.get(pname, p.value)), ("High", p.high)]:
            prm = {**ss.params, pname: val}
            runs[f"{lab} ({val})"] = scn.run_scenario(base, quarters, params=prm).history
        st.plotly_chart(ch.comparison_lines(runs, mkey, f"{metric_lab}: sensitivity to {pname}", pct=mpct, height=360),
                        width="stretch")
    if st.button(f"Tornado chart for all {group} parameters"):
        central = scn.run_scenario(base, quarters, params=ss.params).history[-1][mkey]
        rows = []
        with st.spinner("Running..."):
            for k in pnames:
                lo = scn.run_scenario(base, quarters, params={**ss.params, k: PARAMETERS[k].low}).history[-1][mkey]
                hi = scn.run_scenario(base, quarters, params={**ss.params, k: PARAMETERS[k].high}).history[-1][mkey]
                f = 100 if mpct else 1
                rows.append({"param": k, "low": (lo - central) * f, "high": (hi - central) * f})
        st.plotly_chart(ch.tornado(rows, metric_lab + (" (pp)" if mpct else "")), width="stretch")
    with st.expander("Change model assumptions for the current simulation"):
        st.caption("Changes restart the current government from its starting point with the new assumptions.")
        c1, c2 = st.columns([3, 1])
        k = c1.selectbox("Assumption", list(PARAMETERS), format_func=lambda k: f"{k} ({PARAMETERS[k].group})", key="pe_k")
        v = c1.number_input("Value", value=float(ss.params[k]), key=f"pe_v_{k}", format="%.4f")
        if c2.button("Apply & restart"):
            ss.params[k] = v
            _new_economy(copy.deepcopy(econ.initial_policy), list(econ.manual_shocks))
            st.rerun()
        if c2.button("Reset all"):
            ss.params = default_params()
            _new_economy(copy.deepcopy(econ.initial_policy), list(econ.manual_shocks))
            st.rerun()
        changed = {k: v for k, v in ss.params.items() if abs(v - PARAMETERS[k].value) > 1e-12}
        st.write("Non-default assumptions:", changed or "none")


def page_docs():
    st.markdown("## Model documentation")
    doc = ROOT / "MODEL_DOCUMENTATION.md"
    t1, t2 = st.tabs(["Equations, assumptions & limitations", "Parameter table"])
    with t1:
        st.markdown(doc.read_text() if doc.exists() else "MODEL_DOCUMENTATION.md not found.")
    with t2:
        st.dataframe(pd.DataFrame([{"Parameter": k, "Group": p.group, "Central": p.value, "Low": p.low, "High": p.high,
                                    "Description": p.description} for k, p in PARAMETERS.items()]),
                     hide_index=True, width="stretch", height=700)


# ---------------------------------------------------------------------------
_init_state()
page = sidebar()
{"Dashboard": page_dashboard, "Government": page_government, "Economy": page_economy, "Inequality": page_inequality,
 "Scenarios": page_scenarios, "Events & shocks": page_events, "Performance": page_performance,
 "Sensitivity": page_sensitivity, "Model documentation": page_docs}[page]()

# Auto-advance loop: one quarter per rerun while running.
if st.session_state.running:
    econ = st.session_state.econ
    if econ.t >= st.session_state.horizon:
        st.session_state.running = False
        st.toast("Reached the end of the simulation horizon.")
    else:
        time.sleep(1.0 / st.session_state.speed)
        econ.step(1)
        st.rerun()
