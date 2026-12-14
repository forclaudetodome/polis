"""Preset government policy configurations.

The presets are *plausible policy packages*, not caricatures.  None is tuned to
produce better outcomes: all run through exactly the same equations, and every
value is editable after selection.

UK-style current government
---------------------------
Baseline date: 2026-27 fiscal year, conditions as of mid-December 2026.
ACTUAL UK STATISTICS used (with sources):
  * Income tax 2026-27: personal allowance £12,570 (tapered above £100k), basic
    20% to £50,270, higher 40% to £125,140, additional 45%.  Employee Class 1
    NICs 8% (2% above UEL); employer 15% above £5,000 (£96/week).  CGT 18%/24%.
    IHT 40% above £325k + £175k residence band.  Corporation tax 25% main rate.
    Source: HM Treasury, Budget 2025 Overview of Tax Legislation and Rates,
    Annex A (gov.uk).  VAT standard rate 20% (HMRC).
  * National Living Wage £12.71/hour from April 2026 (gov.uk press release
    "National Living Wage increases to £12.71 per hour").
  * Bank Rate 4.00% after the 25bp rise on 4 November 2026; CPI 3.5% in
    September 2026 (Bank of England Monetary Policy Summary, November 2026).
  * CPI 3.6% in October 2026 (ONS, Consumer price inflation October 2026).
  * Unemployment 4.7% (Jun-Aug 2026, ONS labour market release, reported
    20 Oct 2026); OBR projects ~5.0% average for 2026-27.
  * Receipts 41.4% of GDP, total managed expenditure 45.6% of GDP, borrowing
    4.2% of GDP, public sector net debt ~96% of GDP in 2026-27 (OBR Economic and
    Fiscal Outlook, October 2026).  PSND 94.2% of GDP in April 2026 and debt
    interest ~3.5% of GDP in 2025-26 (ONS Public sector finances, April 2026).
MODEL ASSUMPTIONS (not official statistics):
  * The split of spending across the ten lines is an approximation based on
    historical PESA functional shares scaled to TME of 45.6% of GDP.
  * Index values (employment protection, union strength, regulation,
    competition, protection, sector ownership shares) are judgemental
    mappings onto 0-1 scales.
  * Property tax is an effective rate combining council tax and business rates.
  * The QE stock (~16% of GDP) approximates the Asset Purchase Facility after
    quantitative tightening in 2025-26.
"""
from __future__ import annotations

import copy

from simulation.policy import SECTORS, SPENDING_LINES, validate_policy

BASELINE_DATE = "2026-12 (fiscal year 2026-27)"


def _bands(*pairs):
    names = ["Personal allowance", "Basic rate", "Higher rate", "Additional rate", "Top rate", "Band 6"]
    out = [{"name": names[0], "threshold": 0, "rate": 0.0}]
    for i, (thr, rate) in enumerate(pairs):
        out.append({"name": names[min(i + 1, len(names) - 1)], "threshold": thr, "rate": rate})
    return out


def _policy(bands, pa_taper, corp, vat, cgt, iht, iht_thr, ee_ni, er_ni, er_thr, prop,
            spend, monetary, labour, industry, ownership, social, other):
    p = {"income_tax_bands": bands, "pa_taper": pa_taper, "corp_tax": corp, "vat": vat, "other_receipts": other,
         "cgt": cgt, "iht": iht, "iht_threshold": iht_thr, "employee_ni": ee_ni,
         "employer_ni": er_ni, "employer_ni_threshold": er_thr, "property_tax": prop}
    p.update(dict(zip(SPENDING_LINES, spend)))
    p.update(dict(zip(["cb_independent", "base_rate", "qe_target", "stance", "reserve_req",
                       "inflation_target"], monetary)))
    p.update(dict(zip(["min_wage", "epl", "union", "unemp_replacement", "public_jobs",
                       "net_migration"], labour)))
    p.update(dict(zip(["business_subsidy", "rnd_subsidy", "green_invest", "protection", "tariff",
                       "export_subsidy", "competition", "regulation"], industry)))
    p.update({f"own_{s}": v for s, v in zip(SECTORS, ownership)})
    p.update(dict(zip(["ubi", "child_benefit", "housing_benefit", "in_work_credit", "wealth_tax",
                       "wealth_tax_threshold"], social)))
    return validate_policy(p)


# spending order: healthcare, education, defence, infrastructure, welfare, pensions,
#                 housing, rnd, public_wages, admin   (all % of GDP)
# ownership order: energy, transport, healthcare, banking, telecoms, manufacturing
PRESETS = {
    "Socialist": dict(
        description="High progressive taxes, extensive welfare and public investment, broad public ownership, "
                    "strong labour protections and regulation, large public sector.",
        policy=_policy(_bands((12_570, 0.25), (40_000, 0.45), (100_000, 0.60)), True, 0.35, 0.21, 0.40, 0.50, 325_000,
                       0.11, 0.18, 5_000, 0.009,
                       [0.095, 0.055, 0.020, 0.035, 0.050, 0.062, 0.015, 0.012, 0.070, 0.050],
                       [True, 0.04, 0.16, "Dovish", 0.0, 0.02],
                       [15.50, 0.85, 0.60, 0.40, 0.02, 250],
                       [0.010, 0.004, 0.012, 0.50, 0.06, 0.003, 0.50, 0.85],
                       [1.0, 1.0, 1.0, 0.5, 0.6, 0.25],
                       [0, 0.009, 0.015, 0.005, 0.01, 1_000_000], 0.120)),
    "Social Democratic": dict(
        description="Progressive taxation with a broad VAT base, high spending on health and education, mixed "
                    "ownership, strong collective bargaining, active industrial policy.",
        policy=_policy(_bands((12_570, 0.25), (45_000, 0.47), (100_000, 0.52)), True, 0.22, 0.25, 0.30, 0.30, 400_000,
                       0.09, 0.20, 5_000, 0.006,
                       [0.090, 0.055, 0.020, 0.030, 0.042, 0.060, 0.010, 0.010, 0.065, 0.050],
                       [True, 0.04, 0.16, "Neutral", 0.0, 0.02],
                       [14.00, 0.60, 0.75, 0.55, 0.005, 300],
                       [0.006, 0.004, 0.009, 0.20, 0.02, 0.001, 0.75, 0.60],
                       [0.5, 0.6, 0.9, 0.1, 0.2, 0.05],
                       [0, 0.010, 0.008, 0.003, 0.0, 2_000_000], 0.130)),
    "Centre-Left": dict(
        description="Moderately progressive taxes, mixed economy, moderate spending, regulated markets, "
                    "targeted welfare and higher public investment.",
        policy=_policy(_bands((12_570, 0.21), (50_270, 0.42), (125_140, 0.47)), True, 0.28, 0.21, 0.28, 0.40, 500_000,
                       0.08, 0.16, 5_000, 0.006,
                       [0.086, 0.047, 0.022, 0.028, 0.036, 0.057, 0.010, 0.009, 0.061, 0.043],
                       [True, 0.04, 0.16, "Neutral", 0.0, 0.02],
                       [13.50, 0.55, 0.35, 0.25, 0.003, 300],
                       [0.006, 0.0035, 0.007, 0.15, 0.02, 0.0005, 0.65, 0.60],
                       [0.3, 0.6, 0.85, 0.05, 0.0, 0.02],
                       [0, 0.006, 0.011, 0.003, 0.0, 2_000_000], 0.115)),
    "UK-style (2026)": dict(
        description="Historically grounded approximation of UK policy settings in 2026-27 (see sources). "
                    "Simplified: it does not capture every feature of the UK tax and benefit system.",
        policy=_policy(_bands((12_570, 0.20), (50_270, 0.40), (125_140, 0.45)), True, 0.25, 0.20, 0.24, 0.40, 500_000,
                       0.08, 0.15, 5_000, 0.0055,
                       [0.084, 0.042, 0.023, 0.025, 0.036, 0.056, 0.008, 0.0075, 0.060, 0.050],
                       [True, 0.04, 0.16, "Neutral", 0.0, 0.02],
                       [12.71, 0.35, 0.22, 0.17, 0.0, 300],
                       [0.005, 0.003, 0.004, 0.10, 0.02, 0.0, 0.60, 0.50],
                       [0.05, 0.35, 0.80, 0.02, 0.0, 0.01],
                       [0, 0.005, 0.010, 0.0, 0.0, 2_000_000], 0.114)),
    "Centre-Right": dict(
        description="Lower taxes than the social democratic preset, emphasis on private investment, moderate "
                    "public spending, competitive markets, targeted welfare, lighter regulation.",
        policy=_policy(_bands((14_000, 0.20), (55_000, 0.40), (150_000, 0.45)), False, 0.21, 0.20, 0.20, 0.40, 650_000,
                       0.08, 0.138, 5_000, 0.005,
                       [0.080, 0.040, 0.025, 0.025, 0.030, 0.054, 0.006, 0.008, 0.056, 0.046],
                       [True, 0.04, 0.16, "Neutral", 0.0, 0.02],
                       [12.00, 0.35, 0.18, 0.15, 0.0, 250],
                       [0.004, 0.004, 0.003, 0.05, 0.02, 0.0, 0.70, 0.40],
                       [0.0, 0.25, 0.75, 0.0, 0.0, 0.0],
                       [0, 0.0045, 0.009, 0.0, 0.0, 2_000_000], 0.110)),
    "Conservative / Liberal": dict(
        description="Lower corporation and income taxes, a smaller public sector, more private provision, "
                    "reduced redistribution, deregulation, focus on productivity and enterprise.",
        policy=_policy(_bands((15_000, 0.18), (60_000, 0.38), (200_000, 0.42)), False, 0.17, 0.18, 0.15, 0.20, 1_000_000,
                       0.06, 0.12, 6_000, 0.0045,
                       [0.070, 0.036, 0.025, 0.022, 0.024, 0.050, 0.004, 0.007, 0.050, 0.040],
                       [True, 0.04, 0.10, "Hawkish", 0.0, 0.02],
                       [11.00, 0.25, 0.12, 0.12, 0.0, 250],
                       [0.002, 0.003, 0.002, 0.0, 0.01, 0.0, 0.70, 0.30],
                       [0.0, 0.10, 0.60, 0.0, 0.0, 0.0],
                       [0, 0.003, 0.007, 0.0, 0.0, 2_000_000], 0.100)),
    "Libertarian": dict(
        description="Minimal government: low flat income tax, low consumption and corporate taxes, minimal "
                    "regulation and welfare, private ownership, free trade, no industrial policy.",
        policy=_policy(_bands((20_000, 0.15),), False, 0.10, 0.10, 0.0, 0.0, 1_000_000,
                       0.02, 0.05, 10_000, 0.004,
                       [0.035, 0.025, 0.020, 0.015, 0.010, 0.030, 0.0, 0.003, 0.030, 0.025],
                       [True, 0.04, 0.0, "Hawkish", 0.0, 0.02],
                       [0.0, 0.05, 0.05, 0.05, 0.0, 300],
                       [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 0.10],
                       [0.0, 0.0, 0.20, 0.0, 0.0, 0.0],
                       [0, 0.0, 0.002, 0.0, 0.0, 2_000_000], 0.060)),
}
PRESETS["Custom"] = dict(
    description="Start from the UK-style settings and set every policy yourself.",
    policy=copy.deepcopy(PRESETS["UK-style (2026)"]["policy"]))

REFERENCE_PRESET = "UK-style (2026)"
PRESET_NAMES = list(PRESETS.keys())


def get_policy(name: str) -> dict:
    return copy.deepcopy(PRESETS[name]["policy"])


def reference_policy() -> dict:
    return get_policy(REFERENCE_PRESET)
