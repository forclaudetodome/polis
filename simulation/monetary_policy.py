"""Central bank and interest-rate transmission."""
from __future__ import annotations

import numpy as np

STANCE = {"Dovish": dict(pi=1.25, gap=0.8, anchor=-0.05),
          "Neutral": dict(pi=1.0, gap=1.0, anchor=0.0),
          "Hawkish": dict(pi=1.4, gap=0.6, anchor=0.07)}
ZLB = 0.001


def taylor_rate(prev_rate, cpi_yoy, expected_inf, gap, target, stance, prm, r_neutral=None):
    """Smoothed Taylor rule: i* = r_n + pi_e + a_pi (pi - pi*) + a_y gap.
    Returns (rate, shadow_rate); the shadow rate is the unconstrained target
    and can be negative, in which case the bank turns to QE."""
    s = STANCE.get(stance, STANCE["Neutral"])
    a_pi = prm["taylor_pi"] * s["pi"]
    a_y = prm["taylor_gap"] * s["gap"]
    rn = prm["r_neutral"] if r_neutral is None else r_neutral
    target_rate = rn + expected_inf + a_pi * (cpi_yoy - target) + a_y * gap
    rho = prm["rate_smoothing"]
    rate = rho * prev_rate + (1 - rho) * target_rate
    return float(np.clip(rate, ZLB, 0.25)), float(target_rate)


def update_neutral_estimate(r_n, gap, prm):
    """The central bank slowly revises its estimate of the neutral real rate
    when output persistently deviates from potential (bounded)."""
    return float(np.clip(r_n + 0.01 * gap, prm["r_neutral"] - 0.02, prm["r_neutral"] + 0.03))


def anchoring_weight(independent: bool, stance: str, prm, qe_monetisation: float = 0.0):
    base = prm["anchor_independent"] if independent else prm["anchor_dependent"]
    w = base + STANCE.get(stance, STANCE["Neutral"])["anchor"] - 0.5 * max(qe_monetisation, 0.0)
    return float(np.clip(w, 0.02, 0.7))


def update_expectations(prev_exp, cpi_yoy, target, anchor):
    adaptive = 0.7 * prev_exp + 0.3 * cpi_yoy
    return anchor * target + (1 - anchor) * adaptive


def qe_step(stock, target, max_pace_per_quarter=0.0075):
    """Move QE holdings toward target at a limited pace (share of GDP per quarter)."""
    return stock + float(np.clip(target - stock, -max_pace_per_quarter, max_pace_per_quarter))


def qe_yield_effect(qe_stock, coef):
    """Diminishing effect of QE on long yields (pp, as fraction)."""
    return coef * 100 * np.log1p(max(qe_stock, 0.0) * 4) / 4 / 100


def sovereign_risk_premium(debt_ratio, prm, extra=0.0):
    excess = max(debt_ratio - prm["debt_threshold"], 0.0)
    return float(min(prm["risk_prem_debt"] * excess ** 1.5 + extra, 0.12))


def long_rate_target(policy_rate, expected_policy_rate, term_premium, risk_premium, qe_effect):
    return 0.5 * policy_rate + 0.5 * expected_policy_rate + term_premium + risk_premium - qe_effect


def partial(prev, target, speed):
    return prev + speed * (target - prev)
