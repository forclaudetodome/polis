"""Business sector: six ownership-relevant sectors plus the rest of the
economy, markups, the efficiency effects of ownership and product-market policy,
and the desired capital stock."""
from __future__ import annotations

import numpy as np

from simulation.policy import SECTORS

# weight: share of GDP; eff: TFP penalty at full public ownership (sector-level,
# informed by the privatisation literature, e.g. Megginson & Netter 2001);
# markup: private-ownership price markup over cost (natural-monopoly sectors high).
SECTOR_DATA = {
    "energy":        dict(weight=0.030, eff=0.08, markup=0.15),
    "transport":     dict(weight=0.045, eff=0.05, markup=0.10),
    "healthcare":    dict(weight=0.080, eff=0.03, markup=0.06),
    "banking":       dict(weight=0.070, eff=0.10, markup=0.12),
    "telecoms":      dict(weight=0.035, eff=0.10, markup=0.12),
    "manufacturing": dict(weight=0.090, eff=0.15, markup=0.05),
}
REST_WEIGHT = 1.0 - sum(d["weight"] for d in SECTOR_DATA.values())
REST_MARKUP = 0.10


def ownership_log_tfp(policy, prm) -> float:
    """Log TFP contribution of public ownership (<= 0)."""
    out = 0.0
    for s in SECTORS:
        d = SECTOR_DATA[s]
        out += d["weight"] * np.log(1.0 - prm["ownership_eff_scale"] * d["eff"] * policy[f"own_{s}"])
    return float(out)


def sector_markups(policy, prm) -> dict:
    reg, comp = policy["regulation"], policy["competition"]
    out = {}
    for s in SECTORS:
        d = SECTOR_DATA[s]
        out[s] = prm["markup_scale"] * d["markup"] * (1 - policy[f"own_{s}"]) * (1 - 0.4 * reg) * (1 - 0.5 * comp)
    out["rest"] = prm["markup_scale"] * REST_MARKUP * (1 - 0.5 * comp) * (1 - 0.15 * reg) * (1 + 0.3 * policy["protection"])
    return out


def aggregate_markup(policy, prm) -> float:
    m = sector_markups(policy, prm)
    return sum(SECTOR_DATA[s]["weight"] * m[s] for s in SECTORS) + REST_WEIGHT * m["rest"]


def public_gos_share(policy) -> float:
    """Share of the economy's gross operating surplus earned by public enterprises."""
    return sum(SECTOR_DATA[s]["weight"] * policy[f"own_{s}"] for s in SECTORS)


def product_market_log_tfp(policy, prm, subsidy_share) -> float:
    """Regulation, competition, protection, tariffs and subsidies (log TFP)."""
    return (-prm["reg_tfp"] * policy["regulation"]
            + prm["comp_tfp"] * policy["competition"]
            - prm["protection_tfp"] * policy["protection"]
            - prm["tariff_tfp"] * policy["tariff"]
            - prm["subsidy_tfp_drag"] * subsidy_share)


def sector_output_shares(policy, energy_price_rel, health_rel, infra_rel, credit_spread_gap, rer):
    """Indicative sector shares of GDP (for reporting): base weights tilted by
    demand conditions, then normalised."""
    tilt = {
        "energy": energy_price_rel ** 0.15,
        "transport": infra_rel ** 0.2,
        "healthcare": health_rel ** 0.6,
        "banking": float(np.exp(-0.05 * credit_spread_gap * 100)),
        "telecoms": 1.0,
        "manufacturing": (1 + 0.08 * policy["protection"]) * rer ** -0.5,
    }
    shares = {s: SECTOR_DATA[s]["weight"] * tilt[s] for s in SECTORS}
    rest = REST_WEIGHT
    total = sum(shares.values()) + rest
    out = {s: v / total for s, v in shares.items()}
    out["rest of economy"] = rest / total
    return out


def desired_capital(k_ratio, expected_output, user_cost, user_cost_ref, profit_share, profit_share_ref,
                    env, prm):
    ps = max(profit_share, 0.05) / max(profit_share_ref, 0.05)
    return (k_ratio * expected_output * (user_cost / user_cost_ref) ** (-prm["inv_sigma"])
            * ps ** prm["inv_profit_elas"] * env)
