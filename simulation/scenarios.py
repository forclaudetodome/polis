"""Scenario saving, loading, replay and comparison.

A scenario stores everything needed to reproduce a run exactly: the
government's initial policy, every later policy change (with its quarter),
manual shocks, the random seed, the random-shock switch, the starting-condition
mode and any parameter overrides.  Results are recomputed deterministically.
"""
from __future__ import annotations

import copy
import json
import re
import time
from pathlib import Path
from typing import Dict, List, Optional

from simulation.economy import Economy
from simulation.policy import CATEGORIES, POLICY_DEFS, SPENDING_LINES, validate_policy
from simulation.shocks import Shock

DEFAULT_DIR = Path(__file__).resolve().parent.parent / "data" / "saved_scenarios"

SUMMARY_KEYS = ["gdp_real", "gdp_per_capita", "gdp_growth_yoy", "inflation", "unemployment", "debt_gdp",
                "deficit_gdp", "gini", "poverty", "productivity", "household_disp_income_real",
                "median_disp_income_real", "bank_rate"]


def _slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", name.strip())[:80] or "scenario"


def scenario_from_economy(econ: Economy, name: str, notes: str = "") -> dict:
    return {
        "name": name,
        "notes": notes,
        "saved_at": time.strftime("%Y-%m-%d %H:%M"),
        "government": econ.government_name,
        "start_mode": econ.start_mode,
        "seed": econ.seed,
        "random_shocks": econ.random_shocks_enabled,
        "noise": econ.noise_enabled,
        "params": {k: v for k, v in econ.prm.items()},
        "initial_policy": copy.deepcopy(econ.initial_policy),
        "policy_schedule": copy.deepcopy(econ.policy_schedule),
        "manual_shocks": [s.to_dict() for s in econ.manual_shocks],
        "quarters": econ.t,
        "results": {k: [r[k] for r in econ.history] for k in SUMMARY_KEYS},
    }


def save_scenario(scn: dict, directory: Path = DEFAULT_DIR) -> Path:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{_slug(scn['name'])}.json"
    path.write_text(json.dumps(scn, indent=1, default=float))
    return path


def list_scenarios(directory: Path = DEFAULT_DIR) -> List[dict]:
    directory = Path(directory)
    if not directory.exists():
        return []
    out = []
    for p in sorted(directory.glob("*.json")):
        try:
            d = json.loads(p.read_text())
            d["_path"] = str(p)
            out.append(d)
        except (json.JSONDecodeError, OSError):
            continue
    return out


def load_scenario(name: str, directory: Path = DEFAULT_DIR) -> Optional[dict]:
    for s in list_scenarios(directory):
        if s["name"] == name:
            return s
    return None


def delete_scenario(name: str, directory: Path = DEFAULT_DIR) -> bool:
    s = load_scenario(name, directory)
    if s:
        Path(s["_path"]).unlink(missing_ok=True)
        return True
    return False


def build_economy(scn: dict, seed=None, random_shocks=None, shocks=None, start_mode=None,
                  params=None, horizon=160) -> Economy:
    return Economy(
        validate_policy(scn["initial_policy"]),
        params=params if params is not None else scn.get("params"),
        seed=scn.get("seed", 42) if seed is None else seed,
        random_shocks=scn.get("random_shocks", False) if random_shocks is None else random_shocks,
        start_mode=scn.get("start_mode", "common") if start_mode is None else start_mode,
        manual_shocks=[Shock.from_dict(d) for d in (scn.get("manual_shocks", []) if shocks is None else shocks)],
        noise=scn.get("noise", True),
        horizon=horizon,
        government_name=scn.get("government", scn.get("name", "Scenario")),
    )


def run_scenario(scn: dict, quarters: Optional[int] = None, **overrides) -> Economy:
    """Replay a scenario: initial policy, then each scheduled change at its quarter."""
    q = int(quarters if quarters is not None else max(scn.get("quarters", 80), 1))
    econ = build_economy(scn, horizon=max(q, 160), **overrides)
    schedule = sorted(scn.get("policy_schedule", []), key=lambda e: e["t"])
    idx = 0
    for _ in range(q):
        while idx < len(schedule) and schedule[idx]["t"] <= econ.t:
            econ.set_policy(schedule[idx]["policy"])
            idx += 1
        econ.step()
    return econ


def compare_scenarios(scenarios: List[dict], quarters: int, harmonise: bool = True,
                      reference: Optional[dict] = None) -> Dict[str, Economy]:
    """Run several scenarios over the same horizon.  With `harmonise`, every
    scenario uses the reference scenario's seed, random-shock setting, manual
    shocks, parameters and *common* starting conditions, so differences come
    only from policy."""
    ref = reference or (scenarios[0] if scenarios else None)
    out = {}
    for scn in scenarios:
        if harmonise and ref is not None:
            econ = run_scenario(scn, quarters, seed=ref.get("seed", 42), random_shocks=ref.get("random_shocks", False),
                                shocks=ref.get("manual_shocks", []), start_mode="common", params=ref.get("params"))
        else:
            econ = run_scenario(scn, quarters)
        out[scn["name"]] = econ
    return out


def _policy_with_group(base: dict, other: dict, category: str) -> dict:
    p = copy.deepcopy(base)
    for d in POLICY_DEFS:
        if d.category == category:
            p[d.key] = copy.deepcopy(other.get(d.key, p.get(d.key)))
    if category == "Taxation":
        p["income_tax_bands"] = copy.deepcopy(other["income_tax_bands"])
    if category == "Expenditure":
        for line in SPENDING_LINES:
            p[f"{line}_mode"] = other.get(f"{line}_mode", "pct")
            p[f"{line}_abs"] = other.get(f"{line}_abs")
    return p


def attribute_differences(base: dict, alt: dict, quarters: int, metrics: List[str]) -> List[dict]:
    """Which policy areas generate the difference between two scenarios?

    Starting from the base scenario's initial policy, each policy category is
    switched to the alternative's settings one at a time (all else equal, same
    seed and shocks, common start).  Reports the change in each metric at the
    horizon.  Interactions mean contributions need not sum to the total."""
    kw = dict(seed=base.get("seed", 42), random_shocks=base.get("random_shocks", False),
              shocks=base.get("manual_shocks", []), start_mode="common", params=base.get("params"))
    strip = lambda s: {**s, "policy_schedule": []}
    e_base = run_scenario(strip(base), quarters, **kw)
    e_alt = run_scenario({**strip(alt), "initial_policy": alt["initial_policy"]}, quarters, **kw)
    base_end = e_base.history[-1]
    rows = []
    for cat in CATEGORIES:
        pol = _policy_with_group(validate_policy(base["initial_policy"]), validate_policy(alt["initial_policy"]), cat)
        if pol == validate_policy(base["initial_policy"]):
            continue
        e = run_scenario({**strip(base), "initial_policy": pol}, quarters, **kw)
        end = e.history[-1]
        rows.append({"Policy area": cat, **{m: end[m] - base_end[m] for m in metrics}})
    rows.append({"Policy area": "All differences together",
                 **{m: e_alt.history[-1][m] - base_end[m] for m in metrics}})
    return rows


def scale_spending(policy: dict, programme_share: float) -> dict:
    """Scale the ten spending lines so that programme spending (excluding debt
    interest) is approximately `programme_share` of GDP."""
    p = copy.deepcopy(policy)
    others = p["child_benefit"] + p["housing_benefit"] + p["in_work_credit"] + p["business_subsidy"] \
        + p["rnd_subsidy"] + p["green_invest"] + 0.005 * p["protection"] + 0.0025
    lines_total = sum(p[k] for k in SPENDING_LINES)
    factor = max(programme_share - others, 0.0) / lines_total
    for k in SPENDING_LINES:
        p[k] = round(p[k] * factor, 4)
    return validate_policy(p)


def ensure_sample_scenarios(directory: Path = DEFAULT_DIR):
    """Create the three example scenarios from the specification if absent."""
    from presets.governments import get_policy
    directory = Path(directory)
    if list(directory.glob("Example_*.json")):
        return
    base = get_policy("UK-style (2026)")
    # (name, corporation tax, income tax bands, programme spending, VAT, employee NI, employer NI, other receipts)
    specs = [
        ("Example A - low tax, 35% spending", 0.20, [(12_570, 0.18), (50_270, 0.35), (150_000, 0.40)], 0.315,
         0.15, 0.06, 0.12, 0.095),
        ("Example B - mid tax, 45% spending", 0.30, [(12_570, 0.22), (50_270, 0.42), (125_140, 0.47)], 0.415,
         0.20, 0.08, 0.15, 0.114),
        ("Example C - high tax, 55% spending", 0.40, [(12_570, 0.25), (45_000, 0.47), (100_000, 0.55)], 0.515,
         0.24, 0.11, 0.18, 0.13),
    ]
    for name, ct, bands, prog, vat, ee, er, other in specs:
        p = scale_spending(base, prog)
        p.update(corp_tax=ct, vat=vat, employee_ni=ee, employer_ni=er, other_receipts=other)
        p["income_tax_bands"] = [{"name": "Personal allowance", "threshold": 0, "rate": 0.0}] + [
            {"name": n, "threshold": t, "rate": r} for n, (t, r) in zip(["Basic rate", "Higher rate", "Additional rate"], bands)]
        p = validate_policy(p)
        econ = Economy(p, seed=2026, random_shocks=True, start_mode="common", government_name=name)
        econ.step(80)
        save_scenario(scenario_from_economy(econ, name, notes="Example scenario from the POLIS specification."),
                      directory)
