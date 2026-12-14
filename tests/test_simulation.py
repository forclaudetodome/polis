"""Simulation control, presets, shocks, scenarios and reproducibility."""
import re
from pathlib import Path

import pytest

from presets.governments import PRESET_NAMES, PRESETS, get_policy
from simulation import performance as perf
from simulation import scenarios as scn
from simulation.economy import Economy
from simulation.shocks import SHOCK_TYPES, Shock

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize("name", PRESET_NAMES)
@pytest.mark.parametrize("mode", ["common", "inherited"])
def test_presets_run_twenty_years(name, mode):
    e = Economy(get_policy(name), start_mode=mode, random_shocks=True, seed=11)
    e.step(80)
    assert e.t == 80 and len(e.history) == 81


def test_presets_are_distinct_and_editable():
    pols = [PRESETS[n]["policy"] for n in PRESET_NAMES if n != "Custom"]
    assert len({str(sorted((k, str(v)) for k, v in p.items())) for p in pols}) == len(pols)
    p = get_policy("Libertarian")
    p["corp_tax"] = 0.3
    assert get_policy("Libertarian")["corp_tax"] != 0.3          # presets are copied, not mutated


def test_quarterly_advance_and_labels():
    e = Economy(get_policy("UK-style (2026)"))
    e.step()
    assert e.history[-1]["quarter"] == "2027Q2"
    e.step(4)
    assert e.history[-1]["quarter"] == "2028Q2"


def test_reproducible_with_same_seed():
    a = Economy(get_policy("Centre-Left"), seed=7, random_shocks=True)
    b = Economy(get_policy("Centre-Left"), seed=7, random_shocks=True)
    a.step(60)
    b.step(60)
    assert a.history[-1]["gdp_real"] == b.history[-1]["gdp_real"]
    c = Economy(get_policy("Centre-Left"), seed=8, random_shocks=True)
    c.step(60)
    assert c.history[-1]["gdp_real"] != a.history[-1]["gdp_real"]


def test_random_shocks_independent_of_policy():
    a = Economy(get_policy("Socialist"), seed=5, random_shocks=True)
    b = Economy(get_policy("Libertarian"), seed=5, random_shocks=True)
    assert [s.to_dict() for s in a.random_shocks] == [s.to_dict() for s in b.random_shocks]


@pytest.mark.parametrize("kind", list(SHOCK_TYPES))
def test_each_shock_moves_the_economy(kind):
    base = Economy(get_policy("UK-style (2026)"), noise=False)
    hit = Economy(get_policy("UK-style (2026)"), noise=False, manual_shocks=[Shock(kind, 2, 4, 1.0)])
    base.step(10)
    hit.step(10)
    keys = ["gdp_real", "inflation", "potential", "unemployment"]
    assert any(abs(hit.history[6][k] - base.history[6][k]) > 1e-6 for k in keys)
    assert any(e["category"] == "Shock" and kind in e["text"] for e in hit.events)


def test_financial_crisis_causes_recession_event():
    e = Economy(get_policy("UK-style (2026)"), noise=False, manual_shocks=[Shock("Global financial crisis", 3, 6, 1.5)])
    e.step(16)
    assert any("Recession" in ev["text"] for ev in e.events)
    assert min(h["gdp_growth_q_ann"] for h in e.history[3:10]) < 0


def test_policy_changes_are_logged_and_replayed(tmp_path):
    e = Economy(get_policy("UK-style (2026)"), seed=3)
    e.step(4)
    p = dict(e.policy)
    p["vat"] = 0.25
    e.set_policy(p)
    e.step(8)
    assert any("VAT" in ev["text"] for ev in e.events if ev["category"] == "Policy")
    s = scn.scenario_from_economy(e, "test run")
    scn.save_scenario(s, tmp_path)
    loaded = scn.load_scenario("test run", tmp_path)
    replay = scn.run_scenario(loaded, 12)
    assert replay.history[-1]["gdp_real"] == pytest.approx(e.history[-1]["gdp_real"], rel=1e-12)


def test_scenario_comparison_uses_identical_conditions(tmp_path):
    scn.ensure_sample_scenarios(tmp_path)
    saved = scn.list_scenarios(tmp_path)
    assert len(saved) == 3
    runs = scn.compare_scenarios(saved, 40, harmonise=True)
    econs = list(runs.values())
    shocks = [[s.to_dict() for s in e.random_shocks] for e in econs]
    assert all(s == shocks[0] for s in shocks)
    assert all(e.history[0]["gdp_real"] == econs[0].history[0]["gdp_real"] for e in econs)
    assert len({round(e.history[-1]["gdp_real"], 6) for e in econs}) == 3
    rows = scn.attribute_differences(saved[0], saved[2], 20, ["gdp_real", "gini"])
    assert rows[-1]["Policy area"] == "All differences together"


def test_performance_scores_bounded_and_weighted():
    e = Economy(get_policy("Centre-Right"))
    e.step(20)
    sc = perf.objective_scores(e.history)
    assert set(sc) == set(perf.OBJECTIVES)
    assert all(0 <= v <= 100 for v in sc.values())
    w = {k: 0 for k in sc}
    w["Income equality"] = 1
    assert perf.overall_score(sc, w) == pytest.approx(sc["Income equality"])


def test_no_ai_apis_are_used():
    pattern = re.compile(r"\b(openai|anthropic|langchain|google\.generativeai|cohere|requests|httpx|urllib)\b")
    for path in list(ROOT.glob("*.py")) + list(ROOT.glob("simulation/*.py")) + list(ROOT.glob("presets/*.py")) \
            + list(ROOT.glob("visualisation/*.py")):
        text = path.read_text()
        imports = [ln for ln in text.splitlines() if ln.strip().startswith(("import ", "from "))]
        assert not any(pattern.search(ln) for ln in imports), path
