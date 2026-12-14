"""Labour market: participation, structural unemployment (NAIRU), Okun's law
and wage setting."""
from __future__ import annotations

import numpy as np


def structural_unemployment_target(ref_u, pol, ref, wedge, wedge_ref, bite, prm, ubi_ratio=0.0):
    """Policy-determined structural unemployment (fraction).

    u* = u*_ref + b_w (wedge - wedge_ref) + b_r (rr - rr_ref) + b_u (union - union_ref)
         + b_e (epl - epl_ref) + mw_coef [max(0, bite - safe)^2 - max(0, bite_ref - safe)^2]
    Coefficients follow OECD panel evidence (Bassanini & Duval 2006) scaled down
    for a single economy; see MODEL_DOCUMENTATION.md.
    """
    d = prm["tax_wedge_u"] * (wedge - wedge_ref)
    d += prm["repl_u"] * (pol["unemp_replacement"] - ref["unemp_replacement"])
    # Calmfors-Driffill hump: highly coordinated bargaining internalises wage externalities
    hump = lambda x: 4.0 * x * (1.0 - x)
    d += prm["union_u"] / 100 * (hump(pol["union"]) - hump(ref["union"]))
    d += prm["epl_u"] / 100 * (pol["epl"] - ref["epl"])
    safe = prm["mw_bite_safe"]
    d += prm["mw_u_coef"] / 100 * (max(0.0, bite - safe) ** 2 - max(0.0, ref["_bite"] - safe) ** 2)
    # Effects overlap rather than add up: concave in both directions, and
    # frictional unemployment bounds how far policy can push u* down.
    if d >= 0:
        d = 0.06 * (1.0 - np.exp(-d / 0.06))
    else:
        d = -0.018 * (1.0 - np.exp(d / 0.018))
    return float(np.clip(ref_u + d, 0.02, 0.25))


def okun_coefficient(epl, prm):
    """Strict employment protection dampens cyclical employment adjustment."""
    return prm["okun"] * (1.0 - 0.35 * epl)


def unemployment_step(u_prev, u_star, gap, okun_coef, public_jobs_effect, prm):
    target = u_star - okun_coef * gap - public_jobs_effect
    u = u_prev + prm["u_adjust"] * (target - u_prev)
    return float(np.clip(u, 0.01, 0.40))


def participation_target(ref_part, net_rate, net_rate_ref, repl_change, welfare_change, ubi_ratio,
                         health_index, credit_change, prm):
    p = ref_part
    p *= (net_rate / max(net_rate_ref, 0.05)) ** prm["part_wage_elas"]
    p -= 0.03 * repl_change                       # generous out-of-work benefits
    p -= 0.25 * welfare_change                    # means-test tapers (per 1.0 = 100% of GDP)
    p -= prm["ubi_participation"] / 100 * ubi_ratio * 100
    p += 0.02 * (health_index - 1.0)
    p += 0.5 * credit_change                      # in-work credits encourage participation
    return float(np.clip(p, 0.5, 0.9))


def wage_growth(expected_inf, trend_prod, u, u_star, labour_share, labour_share_target, prm, union_push=0.0):
    """Annualised nominal wage growth: expectations + trend productivity
    - Phillips term + error correction towards the bargained labour share."""
    return (expected_inf + trend_prod - prm["wage_phillips"] * (u - u_star)
            + prm["labour_share_ec"] * (labour_share_target - labour_share) / 0.5
            + union_push)
