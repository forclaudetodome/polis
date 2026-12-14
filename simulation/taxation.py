"""Tax schedules.  All functions are vectorised over arrays of individual
incomes (in £ per year, current prices) so that tax can be computed for each of
the 100 household percentile groups.
"""
from __future__ import annotations

import numpy as np

# Statutory employee NI thresholds (2026-27, £/year).  Indexed with nominal wages.
NI_PRIMARY = 12_570.0
NI_UPPER = 50_270.0
NI_UPPER_RATE = 0.02
PA_TAPER_START = 100_000.0


def _band_arrays(bands, index: float = 1.0):
    thr = np.array([b["threshold"] for b in bands], dtype=float) * index
    rates = np.array([b["rate"] for b in bands], dtype=float)
    return thr, rates


def income_tax(income: np.ndarray, bands, pa_taper: bool, index: float = 1.0) -> np.ndarray:
    """Income tax due on individual income given a progressive band schedule.

    `bands` is a sorted list of {threshold, rate}; the first band normally has a
    zero rate (the personal allowance).  If `pa_taper` is on, every band
    threshold above zero is shifted down by half of income above £100k, until the
    first positive threshold (the allowance) is exhausted.  Thresholds are
    multiplied by `index` (cash uprating with prices).
    """
    income = np.maximum(np.asarray(income, dtype=float), 0.0)
    thr, rates = _band_arrays(bands, index)
    shift = np.zeros_like(income)
    if pa_taper and len(thr) > 1 and rates[0] == 0.0:
        allowance = thr[1]
        shift = np.minimum(np.maximum(income - PA_TAPER_START * index, 0.0) / 2.0, allowance)
    tax = np.zeros_like(income)
    # Thresholds between zero and the taper start move down with the allowance
    # (as UK higher-rate threshold = allowance + basic band); higher ones are fixed.
    shifted = (thr > 0) & (thr <= PA_TAPER_START * index)
    for j in range(len(thr)):
        lower = np.maximum(thr[j] - (shift if shifted[j] else 0.0), 0.0)
        if j + 1 < len(thr):
            upper = np.maximum(thr[j + 1] - (shift if shifted[j + 1] else 0.0), 0.0)
        else:
            upper = np.full_like(income, np.inf)
        tax += rates[j] * np.clip(income - lower, 0.0, np.maximum(upper - lower, 0.0))
    return tax


def marginal_income_tax_rate(income: np.ndarray, bands, pa_taper: bool, index: float = 1.0) -> np.ndarray:
    """Numerical marginal rate (captures the allowance taper)."""
    income = np.asarray(income, dtype=float)
    h = 100.0 * index
    return (income_tax(income + h, bands, pa_taper, index) - income_tax(income, bands, pa_taper, index)) / h


def employee_ni(earnings: np.ndarray, rate: float, index: float = 1.0) -> np.ndarray:
    e = np.maximum(np.asarray(earnings, dtype=float), 0.0)
    pt, uel = NI_PRIMARY * index, NI_UPPER * index
    return rate * np.clip(e - pt, 0.0, uel - pt) + NI_UPPER_RATE * np.maximum(e - uel, 0.0)


def employee_ni_marginal(earnings: np.ndarray, rate: float, index: float = 1.0) -> np.ndarray:
    e = np.asarray(earnings, dtype=float)
    return np.where(e < NI_PRIMARY * index, 0.0, np.where(e < NI_UPPER * index, rate, NI_UPPER_RATE))


def employer_ni(earnings: np.ndarray, rate: float, threshold: float, index: float = 1.0) -> np.ndarray:
    return rate * np.maximum(np.asarray(earnings, dtype=float) - threshold * index, 0.0)


def corporate_tax(profit_base: float, rate: float, ref_rate: float, semi_elasticity: float) -> float:
    """Corporation tax with profit shifting: the reported base shrinks
    exponentially as the rate rises above the reference (international) rate."""
    base = max(profit_base, 0.0) * float(np.exp(-semi_elasticity * (rate - ref_rate)))
    return rate * base


def user_cost_factor(rate: float, allowance_pv: float) -> float:
    """Hall-Jorgenson tax factor (1 - t z)/(1 - t)."""
    return (1.0 - rate * allowance_pv) / max(1.0 - rate, 0.05)


def eti_adjusted_income(gross: np.ndarray, mtr: np.ndarray, mtr_ref: np.ndarray, eti: np.ndarray) -> np.ndarray:
    """Reported taxable income responds to the net-of-tax rate with elasticity eti."""
    ratio = np.clip((1.0 - mtr) / np.maximum(1.0 - mtr_ref, 0.02), 0.05, 20.0)
    return gross * ratio ** eti
