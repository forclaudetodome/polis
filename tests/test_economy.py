"""Core model behaviour: accounting identities, calibration and policy responses."""
import math

import numpy as np
import pytest

from presets.governments import PRESET_NAMES, get_policy
from simulation.economy import Economy
from simulation.households import gini, relative_poverty
from simulation.policy import POLICY_DEFS, validate_policy
from simulation.taxation import income_tax, marginal_income_tax_rate
from simulation.policy import default_bands


def run(policy=None, q=40, **kw):
    e = Economy(policy or get_policy("UK-style (2026)"), noise=False, **kw)
    e.step(q)
    return e


def test_baseline_calibration_matches_uk_targets():
    e = Economy(get_policy("UK-style (2026)"), noise=False)
    r = e.history[0]
    assert r["gdp_nominal"] == pytest.approx(3050, rel=1e-6)
    assert r["revenue_gdp"] == pytest.approx(0.414, abs=0.003)     # OBR 2026-27: 41.4%
    assert r["spending_gdp"] == pytest.approx(0.456, abs=0.003)    # OBR 2026-27: 45.6%
    assert r["debt_gdp"] == pytest.approx(0.95, abs=1e-6)
    assert r["inflation"] == pytest.approx(0.035)
    assert r["bank_rate"] == pytest.approx(0.04)
    assert 0.30 < r["gini"] < 0.38
    assert 0.08 < r["poverty"] < 0.18


def test_gdp_expenditure_identity_holds_every_quarter():
    e = run(get_policy("Socialist"), 60)
    for r in e.history:
        assert r["C"] + r["I_bus"] + r["I_house"] + r["G"] + r["X"] - r["M"] == pytest.approx(r["gdp_real"], rel=1e-9)


def test_uk_baseline_is_stable_over_twenty_years():
    e = run(q=80)
    r = e.history[-1]
    assert 0.005 < np.mean([h["gdp_growth_yoy"] for h in e.history[-20:]]) < 0.03
    assert 0.0 < r["inflation"] < 0.04
    assert 0.03 < r["unemployment"] < 0.07
    assert abs(r["output_gap"]) < 0.03


def test_income_tax_schedule_uk_2026():
    bands = default_bands()
    tax = income_tax(np.array([12_570, 30_000, 60_000, 130_000]), bands, True)
    assert tax[0] == pytest.approx(0)
    assert tax[1] == pytest.approx(0.2 * (30_000 - 12_570))
    assert tax[2] == pytest.approx(0.2 * 37_700 + 0.4 * (60_000 - 50_270))
    mtr = marginal_income_tax_rate(np.array([110_000]), bands, True)
    assert mtr[0] == pytest.approx(0.6)          # allowance taper


def test_new_tax_band_raises_revenue():
    p = get_policy("UK-style (2026)")
    p2 = validate_policy({**p, "income_tax_bands": p["income_tax_bands"] + [{"name": "Intermediate", "threshold": 35_000, "rate": 0.30}]})
    a, b = run(p, 8), run(p2, 8)
    assert b.history[-1]["revenue_breakdown"]["Income tax"] > a.history[-1]["revenue_breakdown"]["Income tax"]


def test_inequality_measures():
    assert gini(np.ones(100)) == pytest.approx(0.0, abs=1e-9)
    assert gini(np.r_[np.zeros(99), 1.0]) == pytest.approx(0.99, abs=1e-9)
    assert relative_poverty(np.ones(100)) == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("key,delta", [("corp_tax", 0.10), ("vat", 0.05), ("employer_ni", 0.05)])
def test_tax_increases_raise_revenue_and_lower_output(key, delta):
    base = get_policy("UK-style (2026)")
    hi = {**base, key: base[key] + delta}
    a, b = run(base, 40), run(hi, 40)
    assert np.mean([h["revenue_gdp"] for h in b.history[1:5]]) > np.mean([h["revenue_gdp"] for h in a.history[1:5]])
    assert b.history[-1]["potential"] < a.history[-1]["potential"]


def test_corporation_tax_reduces_investment_over_time():
    base = get_policy("UK-style (2026)")
    a, b = run(base, 40), run({**base, "corp_tax": 0.35}, 40)
    assert b.history[-1]["private_capital"] < a.history[-1]["private_capital"]


def test_public_investment_boosts_demand_now_and_productivity_later():
    base = get_policy("UK-style (2026)")
    a, b = run(base, 60), run({**base, "infrastructure": 0.045}, 60)
    assert b.history[4]["output_gap"] > a.history[4]["output_gap"]          # demand effect
    assert b.history[-1]["public_capital"] > a.history[-1]["public_capital"]
    assert b.history[-1]["potential"] > a.history[-1]["potential"]          # supply effect, lagged
    assert b.history[4]["debt"] > a.history[4]["debt"]                       # financed by borrowing


def test_minimum_wage_raises_low_incomes_and_structural_unemployment():
    base = get_policy("UK-style (2026)")
    a, b = run(base, 40), run({**base, "min_wage": 16.0}, 40)
    assert b.history[-1]["deciles"]["market_income"][1] > a.history[-1]["deciles"]["market_income"][1]
    assert b.history[-1]["nairu"] > a.history[-1]["nairu"]


def test_monetary_policy_acts_with_a_lag():
    base = {**get_policy("UK-style (2026)"), "cb_independent": False, "base_rate": 0.04}
    tight = {**base, "base_rate": 0.07}
    a, b = run(base, 16), run(tight, 16)
    d_inf = [b.history[t]["core_inflation"] - a.history[t]["core_inflation"] for t in range(1, 17)]
    # small immediate effect, growing over time
    assert abs(d_inf[0]) < abs(min(d_inf))
    assert min(d_inf[4:]) < min(d_inf[:2])
    assert b.history[8]["mortgage_rate"] - a.history[8]["mortgage_rate"] < 0.03   # gradual pass-through
    assert b.history[1]["mortgage_rate"] - a.history[1]["mortgage_rate"] < 0.01
    assert b.history[8]["C"] < a.history[8]["C"]
    assert b.history[8]["I_bus"] < a.history[8]["I_bus"]


def test_central_bank_independence_overrides_government_rate():
    base = {**get_policy("UK-style (2026)"), "cb_independent": True, "base_rate": 0.15}
    e = run(base, 4)
    assert e.history[-1]["bank_rate"] < 0.08


def test_every_numeric_policy_has_an_effect():
    base = get_policy("UK-style (2026)")
    ref = run(base, 12)
    watch = ["gdp_real", "inflation", "unemployment", "debt", "gini", "revenue", "spending", "bank_rate", "potential",
             "participation", "poverty", "public_services_index", "wealth_top10"]
    for d in POLICY_DEFS:
        if d.kind not in ("pct", "pct_gdp", "float", "gbp", "bool", "choice"):
            continue
        p = dict(base)
        if d.kind == "bool":
            p[d.key] = not base[d.key]
        elif d.kind == "choice":
            p[d.key] = [c for c in d.choices if c != base[d.key]][0]
        else:
            p[d.key] = base[d.key] + 0.25 * (d.hi - d.lo) if base[d.key] + 0.25 * (d.hi - d.lo) <= d.hi else d.lo
        if d.key == "base_rate":
            p["cb_independent"] = False
        if d.key == "wealth_tax_threshold":
            p["wealth_tax"] = 0.01
        e = run(validate_policy(p), 12)
        changed = any(abs(e.history[-1][k] - ref.history[-1][k]) > 1e-9 for k in watch)
        assert changed, f"policy {d.key} has no effect"


def test_no_nan_under_extreme_policies_and_shocks():
    from simulation.shocks import SHOCK_TYPES, Shock
    for name in PRESET_NAMES:
        p = get_policy(name)
        shocks = [Shock(k, 5 + 3 * i, 4, 1.5) for i, k in enumerate(SHOCK_TYPES)]
        e = Economy(p, seed=3, random_shocks=True, manual_shocks=shocks)
        e.step(80)
        for r in e.history:
            for k, v in r.items():
                if isinstance(v, float):
                    assert math.isfinite(v), (name, k)
