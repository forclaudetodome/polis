"""Government spending, budget constraint and debt accumulation.

Spending lines set as a share of GDP are applied to *trend* nominal GDP
(potential output x price level), so they do not mechanically fall in a
recession.  Lines switched to absolute mode are fixed in real terms (base-year
£bn) and uprated with prices.

Only purchases of goods, services and public employees' labour enter G in the
GDP identity.  Cash transfers (pensions, welfare, UBI, benefits) and subsidies
enter household or business income instead, avoiding double counting.
"""
from __future__ import annotations

from simulation.policy import SPENDING_LINES, spending_mode_key

# Share of each line that is a purchase of domestic output counted in G.
G_CONTENT = {"healthcare": 0.9, "education": 1.0, "defence": 1.0, "infrastructure": 1.0, "welfare": 0.0,
             "pensions": 0.0, "housing": 1.0, "rnd": 1.0, "public_wages": 1.0, "admin": 0.4}
# Lines that add to the public capital stock (with lags).
INVESTMENT_LINES = {"infrastructure": 1.0, "housing": 0.5}
TRANSFER_LINES = ("welfare", "pensions")


def line_nominal(policy, line, trend_nominal_gdp, price_level):
    if policy.get(spending_mode_key(line), "pct") == "abs" and policy.get(f"{line}_abs") is not None:
        return float(policy[f"{line}_abs"]) * price_level
    return float(policy[line]) * trend_nominal_gdp


def spending_lines(policy, trend_nominal_gdp, price_level):
    return {line: line_nominal(policy, line, trend_nominal_gdp, price_level) for line in SPENDING_LINES}


def government_purchases(lines, green_invest_nominal, public_jobs_nominal):
    """Nominal G (government consumption + investment) in the GDP identity."""
    return sum(lines[k] * G_CONTENT[k] for k in lines) + green_invest_nominal + public_jobs_nominal


def debt_step(debt, deficit_annual, financial_transactions=0.0):
    """Quarterly budget constraint: B_t = B_{t-1} + deficit/4 + financial transactions."""
    return debt + deficit_annual / 4.0 + financial_transactions


def debt_interest(debt, qe_holdings, conv_rate, cpi_yoy, bank_rate, index_linked_share=0.25):
    """Interest on debt held outside the central bank at the effective gilt
    rate (a quarter index-linked to CPI), plus Bank Rate on reserves created by
    QE (the consolidated public sector pays Bank Rate on QE-financed debt)."""
    market = max(debt - qe_holdings, 0.0)
    eff = (1 - index_linked_share) * conv_rate + index_linked_share * (cpi_yoy + 0.005)
    return market * max(eff, 0.0) + qe_holdings * bank_rate
