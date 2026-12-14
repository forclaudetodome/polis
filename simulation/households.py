"""Household sector: 100 percentile groups of households (ranked by baseline
market income), aggregated to deciles for reporting.

Each group has an equal number of households.  The groups receive shares of the
aggregate wage bill and capital income, receive transfers according to
programme-specific incidence profiles, pay taxes through the actual tax
schedules, consume according to group-specific propensities and accumulate
wealth.  No individual agents are simulated.
"""
from __future__ import annotations

from statistics import NormalDist

import numpy as np

N = 100
PCT = (np.arange(N) + 0.5) / N   # percentile mid-points in (0, 1)


def _norm_ppf(q):
    nd = NormalDist()
    return np.array([nd.inv_cdf(float(x)) for x in q])


def base_distributions():
    """Baseline shares of wage income, capital income, earners and adults per
    household for each percentile group.  Shapes are calibrated so that the
    baseline (UK reference policy) gives a market-income Gini near 0.50 and a
    disposable-income Gini near 0.34, in line with ONS household statistics."""
    z = _norm_ppf(PCT)
    wage_raw = np.exp(0.85 * z)
    # workless and retired households dominate the bottom of the market-income distribution
    workless = np.clip((0.30 - PCT) / 0.30, 0.0, 1.0)
    wage_raw *= (1.0 - 0.97 * workless)
    wage_raw[-1] *= 1.8          # top-percentile pay (bonuses, executives)
    wage_raw[-5:-1] *= 1.15
    cap_raw = 0.15 + np.exp(1.3 * z) + 12.0 * (PCT > 0.99) + 1.5 * (PCT > 0.95)
    earners = np.clip(0.35 + 1.4 * PCT ** 0.6, 0.35, 1.75)
    earners = np.where(PCT < 0.15, 0.35 + 0.6 * PCT / 0.15, earners)
    adults = 1.45 + 0.6 * PCT
    # wealth holdings (relative), correlated with but more concentrated than income
    wealth_raw = 0.05 + np.exp(1.3 * z) + 25.0 * (PCT > 0.99) + 2.5 * (PCT > 0.95)
    wealth_raw[:10] += 0.6 * (1 - PCT[:10] / 0.10)  # asset-rich, income-poor retirees
    housing_raw = 0.2 + np.exp(0.7 * z)            # housing wealth less concentrated
    return {
        "wage_share": wage_raw / wage_raw.sum(),
        "cap_share": cap_raw / cap_raw.sum(),
        "earners": earners,
        "adults": adults,
        "wealth_share": wealth_raw / wealth_raw.sum(),
        "housing_share": housing_raw / housing_raw.sum(),
    }


def _shape(f):
    f = np.maximum(f, 1e-9)
    return f / f.sum()


def _from_deciles(profile):
    """Smooth a decile incidence profile onto the 100 percentile groups."""
    centres = (np.arange(10) + 0.5) / 10
    return _shape(np.interp(PCT, centres, profile))


# Incidence of each cash transfer across percentile groups (sums to 1).  The
# welfare and pension profiles follow the shape of ONS "Effects of taxes and
# benefits" decile tables (bottom decile reduced for non-take-up).
INCIDENCE = {
    "welfare": _from_deciles([0.50, 0.60, 0.45, 0.30, 0.20, 0.12, 0.07, 0.04, 0.02, 0.01]),
    "pensions": _from_deciles([0.12, 0.25, 0.30, 0.30, 0.27, 0.22, 0.17, 0.12, 0.08, 0.06]),
    "child_benefit": _shape(np.exp(-((PCT - 0.45) / 0.30) ** 2) + 0.05),
    "housing_benefit": _from_deciles([0.6, 0.7, 0.45, 0.25, 0.12, 0.06, 0.03, 0.02, 0.01, 0.0]),
    "in_work_credit": _shape(np.exp(-((PCT - 0.30) / 0.12) ** 2)),
    "unemployment": _shape(np.exp(-PCT / 0.25)),
    "public_jobs": _shape(np.exp(-((PCT - 0.18) / 0.12) ** 2)),
    "public_housing": _shape(np.exp(-PCT / 0.35)),
}


def mpc_schedule(mpc_bottom: float, mpc_top: float) -> np.ndarray:
    return mpc_bottom + (mpc_top - mpc_bottom) * PCT ** 1.5


def eti_schedule(low: float, high: float, top: float) -> np.ndarray:
    return np.where(PCT > 0.99, top, np.where(PCT > 0.90, high, low))


# ---------------------------------------------------------------------------
# Inequality statistics on equal-weight groups
# ---------------------------------------------------------------------------
def gini(values: np.ndarray) -> float:
    v = np.sort(np.maximum(np.asarray(values, dtype=float), 0.0))
    n = v.size
    total = v.sum()
    if total <= 0:
        return 0.0
    cum = np.cumsum(v)
    return float((n + 1 - 2 * np.sum(cum) / total) / n)


def top_share(values: np.ndarray, frac: float) -> float:
    v = np.sort(np.asarray(values, dtype=float))
    k = max(1, int(round(frac * v.size)))
    return float(v[-k:].sum() / max(v.sum(), 1e-12))


def bottom_share(values: np.ndarray, frac: float) -> float:
    v = np.sort(np.asarray(values, dtype=float))
    k = max(1, int(round(frac * v.size)))
    return float(v[:k].sum() / max(v.sum(), 1e-12))


def relative_poverty(values: np.ndarray, line: float = 0.6) -> float:
    """Share of households below `line` x median, with linear interpolation
    between percentile groups (each group = 1% of households)."""
    v = np.sort(np.asarray(values, dtype=float))
    med = np.interp(0.5, PCT, v)
    thresh = line * med
    if thresh <= v[0]:
        return 0.0
    return float(np.interp(thresh, v, PCT))


def to_deciles(values: np.ndarray) -> np.ndarray:
    return np.asarray(values, dtype=float).reshape(10, 10).mean(axis=1)
