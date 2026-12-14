"""Government budget constraint and debt dynamics."""
import pytest

from presets.governments import PRESET_NAMES, get_policy
from simulation.economy import Economy


@pytest.mark.parametrize("name", PRESET_NAMES)
def test_debt_accumulates_deficits(name):
    e = Economy(get_policy(name), seed=1, random_shocks=True)
    for _ in range(40):
        before = e.s["debt"]
        n_events = len(e.events)
        e.step()
        r = e.history[-1]
        # financial transactions (nationalisation, bank rescues) are logged events
        fin = any(("debt" in ev["text"]) for ev in e.events[n_events:])
        if not fin:
            assert r["debt"] == pytest.approx(before + r["deficit"] / 4, rel=1e-9)


def test_revenue_and_spending_breakdowns_sum_to_totals():
    e = Economy(get_policy("Social Democratic"))
    e.step(12)
    r = e.history[-1]
    assert sum(r["revenue_breakdown"].values()) == pytest.approx(r["revenue"])
    assert sum(r["spending_breakdown"].values()) == pytest.approx(r["spending"])
    assert r["deficit"] == pytest.approx(r["spending"] - r["revenue"])


def test_nationalisation_is_debt_financed_and_privatisation_reduces_debt():
    e = Economy(get_policy("UK-style (2026)"), noise=False)
    e.step(2)
    d0 = e.s["debt"]
    p = dict(e.policy)
    p["own_energy"] = 1.0
    e.set_policy(p)
    assert e.s["debt"] > d0
    d1 = e.s["debt"]
    p["own_energy"] = 0.0
    e.set_policy(p)
    assert e.s["debt"] < d1


def test_higher_spending_raises_debt_relative_to_baseline():
    base = get_policy("UK-style (2026)")
    a = Economy(base, noise=False)
    b = Economy({**base, "healthcare": base["healthcare"] + 0.02}, noise=False)
    a.step(20)
    b.step(20)
    assert b.history[-1]["debt"] > a.history[-1]["debt"]


def test_debt_interest_responds_to_rates():
    base = {**get_policy("UK-style (2026)"), "cb_independent": False}
    a = Economy({**base, "base_rate": 0.03}, noise=False)
    b = Economy({**base, "base_rate": 0.07}, noise=False)
    a.step(12)
    b.step(12)
    assert b.history[-1]["debt_interest"] > a.history[-1]["debt_interest"]


def test_spending_absolute_mode_is_fixed_in_real_terms():
    p = get_policy("UK-style (2026)")
    p["defence_mode"] = "abs"
    p["defence_abs"] = 100.0
    e = Economy(p, noise=False)
    e.step(40)
    r = e.history[-1]
    assert r["spending_breakdown"]["defence"] / r["deflator"] == pytest.approx(100.0, rel=0.02)
