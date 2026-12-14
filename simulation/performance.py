"""Government performance scoring.

Each objective is scored 0-100 from transparent indicator mappings.  The
overall score is a weighted average using the user's own weights; there is no
"correct" weighting, so individual indicators are always shown as well.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np

OBJECTIVES = {
    "Economic growth": "Average annual growth of real GDP per person over the last year (1% = 50, 3% = 100, -1% = 0).",
    "Price stability": "Distance of CPI inflation from 2% (on target = 100; 5pp away = 0).",
    "Full employment": "Unemployment rate (3% or less = 100; 13% = 0).",
    "Fiscal sustainability": "Debt above 60% of GDP, deficits above 3% and debt interest above 3% of GDP reduce the score.",
    "Income equality": "Gini coefficient of household disposable income (0.25 = 100; 0.45 = 0).",
    "Poverty reduction": "Share of households below 60% of median disposable income (5% = 100; 25% = 0).",
    "Productivity growth": "Annualised growth of output per hour over the last two years (2% = 100; 0% = 30; -1% = 0).",
    "Public service provision": "Index of real per-person spending on health, education, public services and infrastructure "
                                "(diminishing returns; baseline = 60).",
    "Living standards": "Annualised growth of real median household disposable income since the government took office "
                        "(2% = 100; 0% = 40; -2% = 0).",
}
DEFAULT_WEIGHTS = {k: 1.0 for k in OBJECTIVES}


def _clip(x):
    return float(np.clip(x, 0.0, 100.0))


def objective_scores(history: List[dict], upto: int | None = None) -> Dict[str, float]:
    h = history if upto is None else history[: upto + 1]
    cur = h[-1]
    first = h[0]
    lag4 = h[-5] if len(h) >= 5 else first
    lag8 = h[-9] if len(h) >= 9 else first
    years4 = max((cur["t"] - lag4["t"]) / 4, 0.25)
    years8 = max((cur["t"] - lag8["t"]) / 4, 0.25)
    g = (cur["gdp_per_capita"] / lag4["gdp_per_capita"]) ** (1 / years4) - 1 if cur["t"] > lag4["t"] else cur["gdp_growth_yoy"]
    prod = (cur["productivity"] / lag8["productivity"]) ** (1 / years8) - 1 if cur["t"] > lag8["t"] else 0.01
    yrs = max((cur["t"] - first["t"]) / 4, 0.25)
    ls = (cur["median_disp_income_real"] / first["median_disp_income_real"]) ** (1 / yrs) - 1 if cur["t"] > first["t"] else 0.0
    debt, deficit, interest = cur["debt_gdp"] * 100, cur["deficit_gdp"] * 100, cur["debt_interest_gdp"] * 100
    fiscal = 100 - 0.6 * max(debt - 60, 0) - 8 * max(deficit - 3, 0) - 10 * max(interest - 3, 0)
    prod_score = 30 + 35 * prod * 100 if prod >= 0 else 30 + 30 * prod * 100
    ls_score = 40 + 30 * ls * 100 if ls >= 0 else 40 + 20 * ls * 100
    return {
        "Economic growth": _clip(50 + 25 * (g * 100 - 1)),
        "Price stability": _clip(100 - 20 * abs(cur["inflation"] * 100 - 2)),
        "Full employment": _clip(100 - 10 * (cur["unemployment"] * 100 - 3)),
        "Fiscal sustainability": _clip(fiscal),
        "Income equality": _clip(100 - 500 * (cur["gini"] - 0.25)),
        "Poverty reduction": _clip(100 - 5 * (cur["poverty"] * 100 - 5)),
        "Productivity growth": _clip(prod_score),
        "Public service provision": _clip(60 + 133 * (cur["public_services_index"] - 1)),
        "Living standards": _clip(ls_score),
    }


def overall_score(scores: Dict[str, float], weights: Dict[str, float]) -> float:
    tot = sum(max(weights.get(k, 0), 0) for k in scores)
    if tot <= 0:
        return float(np.mean(list(scores.values())))
    return float(sum(scores[k] * max(weights.get(k, 0), 0) for k in scores) / tot)


def score_history(history: List[dict], weights: Dict[str, float]) -> List[dict]:
    out = []
    for i in range(len(history)):
        sc = objective_scores(history, i)
        out.append({"t": history[i]["t"], "quarter": history[i]["quarter"], **sc,
                    "Overall": overall_score(sc, weights)})
    return out
