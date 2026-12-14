"""Inflation: expectations-augmented Phillips curve with cost-push channels."""
from __future__ import annotations


def core_inflation(expected_inf, gap_lagged, wage_growth, trend_prod, cost_push, markup_change, prm):
    """Annualised domestic (core) inflation.

    pi_d = pi_e + kappa * gap_{t-2..t-1} + psi (w - prod - pi_e) + cost_push + markup change
    The output-gap term is lagged, so interest-rate changes (which act on the
    gap through consumption and investment) affect inflation only with a delay.
    """
    ulc_pressure = wage_growth - trend_prod - expected_inf
    return (expected_inf + prm["phillips_kappa"] * gap_lagged
            + prm["wage_passthrough"] * ulc_pressure + cost_push + markup_change)


def cpi_inflation(core, import_inf, energy_inf, vat_effect, energy_weight, import_weight):
    """CPI inflation = weighted domestic, import and energy components + indirect-tax effect."""
    dom_w = 1.0 - energy_weight - import_weight
    return dom_w * core + import_weight * import_inf + energy_weight * energy_inf + vat_effect
