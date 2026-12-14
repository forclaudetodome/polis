"""Simplified external sector: exports, imports and the exchange rate."""
from __future__ import annotations

import numpy as np


def export_target(x_ref, world_demand, rer, tariff, export_subsidy, manuf_tilt, prm):
    """X = X_ref * WD * RER^-eta_x * (1+s)^1.0 * retaliation * manufacturing capacity."""
    retaliation = (1 + prm["retaliation"] * tariff) ** (-prm["tariff_import_elas"])
    countervail = 1 + 0.5 * export_subsidy   # half of subsidy offset abroad
    return x_ref * world_demand * rer ** (-prm["x_price_elas"]) * countervail * retaliation * manuf_tilt


def import_volume(m_props, C, I, G, X, rer, tariff, gap, disruption, prm, protection=0.0):
    base = m_props["c"] * C + m_props["i"] * I + m_props["g"] * G + m_props["x"] * X
    price = rer ** prm["m_price_elas"]
    tariff_f = (1 + tariff) ** (-prm["tariff_import_elas"])
    bottleneck = 1 + 0.6 * max(gap, 0.0)       # excess demand leaks abroad
    return base * price * tariff_f * bottleneck * (1 - 0.05 * protection) * (1 - disruption)


def exchange_rate_step(log_e_prev, real_rate_diff, risk_premium, shock_fx, prm):
    """Partial adjustment of the log real exchange rate (higher = stronger) to an
    interest-parity-style equilibrium."""
    target = prm["fx_rate_sens"] * real_rate_diff - 3.0 * risk_premium + shock_fx
    return float(np.clip(log_e_prev + 0.35 * (target - log_e_prev), -0.8, 0.8))
