"""Policy schema: every adjustable government policy, with its range,
units, description and economic purpose.  A *policy* is a plain dict so that it
serialises directly to JSON for scenario saving.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Dict, List, Optional

SECTORS = ["energy", "transport", "healthcare", "banking", "telecoms", "manufacturing"]
SECTOR_LABELS = {s: s.capitalize() for s in SECTORS}

SPENDING_LINES = ["healthcare", "education", "defence", "infrastructure", "welfare",
                  "pensions", "housing", "rnd", "public_wages", "admin"]


@dataclass(frozen=True)
class PolicyDef:
    key: str
    label: str
    category: str
    kind: str          # 'pct' (stored as fraction), 'pct_gdp' (fraction of GDP), 'float', 'bool', 'choice', 'gbp'
    lo: float = 0.0
    hi: float = 1.0
    step: float = 0.01
    description: str = ""
    purpose: str = ""
    choices: Optional[List[str]] = None
    tabs: tuple = ()     # extra tabs where the same control also appears


D = PolicyDef
POLICY_DEFS: List[PolicyDef] = [
    # ---------------- Taxation (bands are edited separately) ----------------
    D("pa_taper", "Taper personal allowance above £100k", "Taxation", "bool",
      description="Withdraw £1 of the first band's allowance for every £2 of income above £100,000.",
      purpose="Raises effective marginal rates (to ~60%) in the £100k-£125k range; adds revenue from high earners."),
    D("corp_tax", "Corporation tax", "Taxation", "pct", 0.0, 0.6, 0.005,
      "Tax on company profits after capital allowances.",
      "Raises revenue from profits; increases the user cost of capital, lowering desired investment and encouraging profit shifting."),
    D("vat", "VAT / consumption tax", "Taxation", "pct", 0.0, 0.35, 0.005,
      "Standard rate of value-added tax on consumption (about half of spending is at the standard rate).",
      "Broad-based revenue; raises consumer prices one-off and reduces real disposable income; regressive relative to income."),
    D("cgt", "Capital gains tax", "Taxation", "pct", 0.0, 0.6, 0.01,
      "Tax on realised capital gains (higher-rate).",
      "Taxes wealth accumulation; realisations fall sharply as the rate rises (lock-in effect)."),
    D("iht", "Inheritance tax rate", "Taxation", "pct", 0.0, 0.7, 0.01,
      "Tax on estates above the threshold.", "Reduces intergenerational wealth concentration; base erodes through avoidance."),
    D("iht_threshold", "Inheritance tax threshold (£)", "Taxation", "gbp", 0, 3_000_000, 25_000,
      "Estate value exempt from inheritance tax (incl. residence allowance).", "Determines how many estates pay."),
    D("employee_ni", "Employee National Insurance (main rate)", "Taxation", "pct", 0.0, 0.25, 0.005,
      "Payroll tax on employee earnings between the primary threshold and upper earnings limit (2% above).",
      "Raises revenue from earnings; increases the labour tax wedge."),
    D("employer_ni", "Employer National Insurance / payroll tax", "Taxation", "pct", 0.0, 0.3, 0.005,
      "Payroll tax paid by employers on earnings above the secondary threshold.",
      "Raises labour costs; short run falls on profits and employment, long run mostly passed back into lower wages.",
      tabs=("Labour market",)),
    D("employer_ni_threshold", "Employer NI threshold (£/yr)", "Taxation", "gbp", 0, 20_000, 250,
      "Annual earnings below which no employer payroll tax is due.", "Protects low-paid jobs from payroll costs."),
    D("property_tax", "Property tax (% of property value per year)", "Taxation", "pct", 0.0, 0.03, 0.0005,
      "Effective annual tax on residential and commercial property values (council tax + business rates equivalent).",
      "Hard-to-avoid revenue; capitalises into lower property prices; relatively regressive across incomes."),
    D("other_receipts", "Excise duties, levies and other receipts", "Taxation", "pct_gdp", 0.0, 0.2, 0.001,
      "Fuel, alcohol and tobacco duties, stamp duties, levies, fees and other receipts (share of GDP; half "
      "of the base moves with consumption).",
      "Broad revenue with modest behavioural effects; the consumption-linked half raises prices slightly."),
    # ---------------- Expenditure ----------------
    D("healthcare", "Healthcare", "Expenditure", "pct_gdp", 0.0, 0.15, 0.001,
      "Public spending on health services.", "Raises population health, participation and public-service quality.",
      tabs=("Social policy",)),
    D("education", "Education", "Expenditure", "pct_gdp", 0.0, 0.10, 0.001,
      "Schools, further and higher education.", "Builds human capital with a long lag (~3 years); raises long-run productivity and compresses wage dispersion.",
      tabs=("Social policy",)),
    D("defence", "Defence", "Expenditure", "pct_gdp", 0.0, 0.08, 0.001,
      "Armed forces and procurement.", "Adds to aggregate demand; little direct effect on productivity in this model."),
    D("infrastructure", "Infrastructure", "Expenditure", "pct_gdp", 0.0, 0.08, 0.001,
      "Transport, utilities and digital public investment.", "Raises demand now and the public capital stock (and productivity) after ~6 quarters."),
    D("welfare", "Means-tested working-age welfare", "Expenditure", "pct_gdp", 0.0, 0.12, 0.001,
      "Universal-credit-style income support for low-income working-age households.",
      "Reduces poverty with high MPC recipients; withdrawal tapers modestly reduce participation.",
      tabs=("Social policy", "Labour market")),
    D("pensions", "State pensions", "Expenditure", "pct_gdp", 0.0, 0.12, 0.001,
      "State pension and pensioner benefits.", "Supports retiree incomes (concentrated in lower-middle deciles).",
      tabs=("Social policy",)),
    D("housing", "Public housing", "Expenditure", "pct_gdp", 0.0, 0.05, 0.001,
      "Social housing construction and community amenities.", "Adds to demand and public capital; lowers housing costs for the bottom half."),
    D("rnd", "Public research and development", "Expenditure", "pct_gdp", 0.0, 0.04, 0.0005,
      "Government-funded research.", "Builds the knowledge stock with an ~2-year lag; raises TFP with diminishing returns."),
    D("public_wages", "Public sector wages (other services)", "Expenditure", "pct_gdp", 0.0, 0.12, 0.001,
      "Pay bill for police, justice, local government and civil service (health/education pay is inside those lines).",
      "Public employment demand; raises public-service quality."),
    D("admin", "General administration and other services", "Expenditure", "pct_gdp", 0.0, 0.08, 0.001,
      "Non-pay running costs, local services, overseas aid and other programmes.",
      "Only 60% is domestic purchases counted in GDP; little productivity effect."),
    # ---------------- Monetary ----------------
    D("cb_independent", "Central bank independence", "Monetary policy", "bool",
      description="If on, the central bank sets Bank Rate with a Taylor-type rule given your target and stance; your rate setting is ignored.",
      purpose="Raises credibility (expectations anchor more strongly to target) but removes direct control of rates."),
    D("base_rate", "Central bank base rate", "Monetary policy", "pct", 0.0, 0.20, 0.0025,
      "Policy interest rate (used when the central bank is not independent).",
      "Transmits with lags to mortgage rates, corporate borrowing, the exchange rate and asset prices."),
    D("qe_target", "Quantitative easing stock (% of GDP)", "Monetary policy", "pct_gdp", 0.0, 0.5, 0.005,
      "Target central-bank holdings of government bonds; moves at most 3% of GDP per year.",
      "Lowers long-term yields and raises asset prices; makes debt interest more sensitive to Bank Rate."),
    D("stance", "Monetary policy stance", "Monetary policy", "choice", choices=["Dovish", "Neutral", "Hawkish"],
      description="Mandate emphasis: weight on inflation vs output.",
      purpose="Hawkish raises the inflation response and credibility; dovish responds more to output."),
    D("reserve_req", "Reserve requirement", "Monetary policy", "pct", 0.0, 0.2, 0.005,
      "Share of deposits banks must hold as non-interest-bearing reserves.",
      "Acts as a tax on banking: widens lending spreads, lowering investment; slightly reduces crisis severity."),
    D("inflation_target", "Inflation target", "Monetary policy", "pct", 0.0, 0.06, 0.0025,
      "CPI inflation target.", "The anchor for expectations and the central bank reaction function."),
    # ---------------- Labour ----------------
    D("min_wage", "National minimum wage (£/hour)", "Labour market", "float", 0.0, 30.0, 0.05,
      "Statutory hourly wage floor (0 = none).",
      "Raises low-end pay; above ~60% of the median wage it raises structural unemployment and prices (nonlinear)."),
    D("epl", "Employment protection (0-1)", "Labour market", "float", 0.0, 1.0, 0.01,
      "Strictness of dismissal rules and contract regulation.",
      "Dampens cyclical unemployment swings (lower Okun coefficient) but slightly raises structural unemployment."),
    D("union", "Trade union bargaining strength (0-1)", "Labour market", "float", 0.0, 1.0, 0.01,
      "Coverage and power of collective bargaining.",
      "Raises the bargained labour share and compresses wages; raises structural unemployment and lowers profitability."),
    D("unemp_replacement", "Unemployment benefit replacement rate", "Labour market", "pct", 0.0, 0.9, 0.01,
      "Benefit for the unemployed as a share of the average wage.",
      "Automatic stabiliser and poverty relief; higher rates raise structural unemployment."),
    D("public_jobs", "Public employment programme (% of labour force)", "Labour market", "pct", 0.0, 0.08, 0.0025,
      "Directly funded jobs at 110% of the minimum wage.",
      "Reduces unemployment (with ~30% displacement) at fiscal cost; little productivity gain."),
    D("net_migration", "Net migration (thousands/year)", "Labour market", "float", -200, 1000, 10,
      "Labour supply assumption: annual net inward migration.",
      "Raises labour force and potential output; GDP per capita effect depends on participation."),
    # ---------------- Industrial ----------------
    D("business_subsidy", "Business subsidies", "Industrial policy", "pct_gdp", 0.0, 0.05, 0.001,
      "General subsidies to firms (grants, investment aid).",
      "Lowers the cost of capital, raising investment; misallocation lowers TFP."),
    D("rnd_subsidy", "R&D subsidies / tax credits", "Industrial policy", "pct_gdp", 0.0, 0.02, 0.0005,
      "Support for private research.", "Crowds in private R&D roughly one-for-one; raises the knowledge stock."),
    D("green_invest", "Green energy investment", "Industrial policy", "pct_gdp", 0.0, 0.04, 0.0005,
      "Public investment in renewables, grid and storage.",
      "Adds demand now; over time reduces energy import dependence and exposure to energy price shocks."),
    D("protection", "Strategic industry protection (0-1)", "Industrial policy", "float", 0.0, 1.0, 0.01,
      "Support and shielding for strategic manufacturing.",
      "Supports manufacturing output and jobs; costs ~0.5% of GDP at full strength and lowers competitive pressure."),
    D("tariff", "Average import tariff", "Industrial policy", "pct", 0.0, 0.5, 0.005,
      "Average tariff on imported goods and services.",
      "Raises revenue and import prices, cuts imports, invites retaliation on exports, reduces TFP."),
    D("export_subsidy", "Export subsidies (% of exports)", "Industrial policy", "pct", 0.0, 0.1, 0.0025,
      "Subsidies to exporters.", "Raises exports at fiscal cost; partially offset by trading-partner countervailing duties."),
    D("competition", "Competition policy strength (0-1)", "Industrial policy", "float", 0.0, 1.0, 0.01,
      "Antitrust, merger control and market-entry policy.", "Reduces markups (prices, profit share) and raises productivity."),
    D("regulation", "Regulatory intensity (0-1)", "Industrial policy", "float", 0.0, 1.0, 0.01,
      "Breadth and stringency of product-market and financial regulation.",
      "Restrains monopoly markups and financial-crisis severity; compliance costs reduce TFP."),
    *[D(f"own_{s}", f"Public ownership: {s}", "Industrial policy", "pct", 0.0, 1.0, 0.05,
        f"Share of the {s} sector in public ownership. Raising it nationalises (compensation is debt-financed); lowering it privatises.",
        "State ownership removes private markups and returns the operating surplus to the Treasury, "
        "but carries sector-specific efficiency costs.") for s in SECTORS],
    # ---------------- Social ----------------
    D("ubi", "Universal basic income (£/adult/year)", "Social policy", "gbp", 0, 20_000, 250,
      "Unconditional payment to every adult.", "Floors incomes and cuts poverty at high gross cost; small negative participation effect."),
    D("child_benefit", "Child benefits", "Social policy", "pct_gdp", 0.0, 0.03, 0.0005,
      "Payments to families with children.", "Supports families across the lower and middle deciles."),
    D("housing_benefit", "Housing benefits", "Social policy", "pct_gdp", 0.0, 0.03, 0.0005,
      "Help with rent for low-income households.", "Strongly targeted on the bottom deciles."),
    D("in_work_credit", "In-work tax credits", "Social policy", "pct_gdp", 0.0, 0.03, 0.0005,
      "Earnings top-ups for low-paid working households.", "Raises low incomes while slightly raising participation."),
    D("wealth_tax", "Annual wealth tax", "Social policy", "pct", 0.0, 0.05, 0.001,
      "Annual tax on household net wealth above the threshold (redistribution policy).",
      "Reduces wealth concentration; base erodes rapidly through avoidance and emigration."),
    D("wealth_tax_threshold", "Wealth tax threshold (£)", "Social policy", "gbp", 0, 10_000_000, 100_000,
      "Household wealth exempt from the wealth tax.", "Determines how many households pay."),
]
POLICY_INDEX: Dict[str, PolicyDef] = {d.key: d for d in POLICY_DEFS}

CATEGORIES = ["Taxation", "Expenditure", "Monetary policy", "Labour market", "Industrial policy", "Social policy"]


def defs_for_tab(tab: str) -> List[PolicyDef]:
    return [d for d in POLICY_DEFS if d.category == tab or tab in d.tabs]


def default_bands():
    return [
        {"name": "Personal allowance", "threshold": 0, "rate": 0.0},
        {"name": "Basic rate", "threshold": 12_570, "rate": 0.20},
        {"name": "Higher rate", "threshold": 50_270, "rate": 0.40},
        {"name": "Additional rate", "threshold": 125_140, "rate": 0.45},
    ]


def normalise_bands(bands: List[dict]) -> List[dict]:
    """Sort bands by threshold, clip rates, ensure a zero-threshold band exists."""
    clean = []
    for b in bands:
        try:
            thr = float(b.get("threshold", 0) or 0)
            rate = float(b.get("rate", 0) or 0)
        except (TypeError, ValueError):
            continue
        clean.append({"name": str(b.get("name") or "Band"), "threshold": max(0.0, thr),
                      "rate": min(max(rate, 0.0), 0.95)})
    clean.sort(key=lambda b: b["threshold"])
    if not clean or clean[0]["threshold"] > 0:
        clean.insert(0, {"name": "Personal allowance", "threshold": 0.0, "rate": 0.0})
    return clean


def spending_mode_key(line: str) -> str:
    return f"{line}_mode"


def validate_policy(policy: dict) -> dict:
    """Return a copy with every value clipped to its legal range."""
    p = copy.deepcopy(policy)
    for d in POLICY_DEFS:
        if d.key not in p:
            continue
        if d.kind in ("pct", "pct_gdp", "float", "gbp"):
            p[d.key] = float(min(max(float(p[d.key]), d.lo), d.hi))
        elif d.kind == "bool":
            p[d.key] = bool(p[d.key])
    p["income_tax_bands"] = normalise_bands(p.get("income_tax_bands", default_bands()))
    for line in SPENDING_LINES:
        p.setdefault(spending_mode_key(line), "pct")
        p.setdefault(f"{line}_abs", None)
    return p


def describe_value(key: str, value) -> str:
    d = POLICY_INDEX.get(key)
    if d is None:
        return str(value)
    if d.kind in ("pct", "pct_gdp"):
        return f"{100 * float(value):.2f}%" + (" of GDP" if d.kind == "pct_gdp" else "")
    if d.kind == "gbp":
        return f"£{float(value):,.0f}"
    if d.kind == "bool":
        return "On" if value else "Off"
    if d.key == "min_wage":
        return f"£{float(value):.2f}/hr"
    return f"{value:.2f}" if isinstance(value, float) else str(value)


def policy_diff(a: dict, b: dict) -> List[tuple]:
    """List (label, value_a, value_b) for policies that differ between a and b."""
    out = []
    for d in POLICY_DEFS:
        va, vb = a.get(d.key), b.get(d.key)
        if va != vb and not (isinstance(va, float) and isinstance(vb, float) and abs(va - vb) < 1e-12):
            out.append((d.label, describe_value(d.key, va), describe_value(d.key, vb)))
    ba, bb = normalise_bands(a.get("income_tax_bands", [])), normalise_bands(b.get("income_tax_bands", []))
    if ba != bb:
        fmt = lambda bs: "; ".join(f"{x['rate']*100:.0f}% from £{x['threshold']:,.0f}" for x in bs)
        out.append(("Income tax bands", fmt(ba), fmt(bb)))
    return out
