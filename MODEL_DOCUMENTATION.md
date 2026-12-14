# POLIS model documentation

POLIS is a **simplified** quarterly macroeconomic model of a fictional small open economy, the Republic of
Polis, calibrated to the United Kingdom in 2026-27. Every result comes from the equations below; there are
no AI agents, no randomly moving indicators and no external services. Behavioural parameters are listed with
ranges in `simulation/params.py` (and in the app's *Model documentation → Parameter table*), and each can
be changed for sensitivity testing.

It is not a forecasting model and does not reproduce every feature of the UK economy. Its job is to make the
main transmission channels of policy explicit, internally consistent and open to inspection.

## 1. Structure and units

* Time step: one quarter. Flows are **annualised £bn**; stocks are £bn. Real values are in 2026 prices.
* Sectors: households (100 equal-sized percentile groups, reported as deciles), businesses (six
  ownership-relevant sectors plus the rest of the economy), government, central bank/financial system,
  external sector. No individual agents.
* Order of calculation each quarter: shocks → monetary policy and financial conditions → supply side →
  fiscal spending → demand (C, I, G, X, M) → labour market → wages and prices → incomes, taxes and transfers →
  government budget and debt → wealth and asset prices → event detection.
* Most behavioural responses use last quarter's incomes or gaps, which creates realistic lags and avoids
  simultaneous-equation solving (no numerical instability).

## 2. Output and demand

**Expenditure identity (holds exactly every quarter):**

`Y = C + I_business + I_housing + G + X − M`

`G` counts only government purchases of goods, services and staff (health, education, defence,
infrastructure, public housing, public R&D, public-sector pay, 40% of administration, green investment and
any public employment programme). Pensions, welfare, benefits, UBI and subsidies are transfers: they enter
household or business income and affect GDP only through spending, so nothing is double-counted.

**Capacity:** the output gap `gap = Y/Y* − 1` is soft-limited with `0.15·tanh(gap/0.15)`. Demand beyond the
limit is met by imports, so the identity still holds.

**Consumption** (partial adjustment, `λ_c = 0.35` per quarter):

`C*_t = κ · [Σ_p mpc_p · YD_p,t−1 + mpw · Wealth_t−1] / CPI · (1 − θ_c (m_t − m_0)) · confidence`

* `mpc_p` rises from 0.55 (richest) to 0.95 (poorest), so redistribution changes demand.
* `mpw = 0.035` (wealth effect), `θ_c = 1.2` (% consumption per pp effective mortgage rate).
* `κ` is calibrated once so that the reference (UK) policy reproduces baseline consumption.

**Business investment** (stock adjustment, neoclassical user cost with accelerator):

`K* = k · Y^e · (UC/UC_0)^−σ · (π/π_0)^ε · env` for the private part of the economy; publicly owned
sectors invest to keep their share of capital (`K* = k·Y^e`).

`UC = (r_corp − π^e + δ + 0.04) · (1 − τ_c z)/(1 − τ_c) · (1 − subsidy rate)`

`I = δK + a (K* − K)`, smoothed, bounded between 0.3δK and 3δK.

* `σ = 0.5` (Chirinko et al.), `ε = 0.5` profit-share elasticity, `a = 0.25`/yr, `z = 0.6` present value
  of capital allowances, `δ = 5.5%`.
* `Y^e` blends recent output and potential (accelerator). `env` includes confidence and a **policy
  uncertainty** penalty: large policy changes temporarily deter investment (`2%` per unit, decaying 25% per
  quarter).
* Corporation tax therefore raises revenue immediately but lowers desired capital, capital accumulation,
  potential output and (via the labour share) wages over several years.

**Housing investment:** `I_h* = I_h0 · (Y*/Y_0) · (1 − 4(m − m_0)) · valuation^0.5 · confidence`.

**Exports and imports:**

`X* = X_0 · WD · RER^−0.6 · (1 + 0.5 s_x) · (1 + 0.6 τ_m)^−1.5`  (partial adjustment 0.3/quarter)

`M = (m_c C + m_i I + m_g G + m_x X) · RER^0.5 · (1 + τ_m)^−1.5 · (1 + 0.6 max(gap,0)) · (1 − disruption)`

`RER = e · P / P_world`. World demand grows at 1.25% a year; world inflation is 2%. Tariffs invite 60%
retaliation.

## 3. Supply side and productivity

`Y* = Y_0 · (K/K_0)^α · (A·L_e / L_e0)^(1−α) · TFP`, α = 0.33

* `A` grows at 0.8% a year (labour-augmenting technology).
* Effective labour `L_e = labour force × (1 − u*) × effort`, where effort is the real part (30%) of the
  taxable-income response to marginal tax rates (`ETI` 0.10 / 0.25 / 0.40 for bottom 90% / next 9% / top 1%).
* **TFP** (phases in at 8% of the gap per quarter, so policy changes take ~3 years to bite):

`ln TFP = 0.08 ln(Kg/Kg0) + 0.15·½ ln(H/H0) + 0.07 ln(R/R0) + ownership + product-market + 0.05 ln(health) + shocks`

| Stock | Accumulation | Lag before productive |
|---|---|---|
| Public capital `Kg` | infrastructure + ½ public housing + green investment; δ = 3.5% | 6 quarters |
| Education capital `H` | education spending; δ = 3% (cohort turnover) | 12 quarters |
| Knowledge `R` | public R&D + private R&D (crowded in 1:1 by R&D subsidies); δ = 12% | 8 quarters |

Public investment above 4% of GDP is absorbed at half efficiency (diminishing returns). Not all spending is
equally productive: defence, administration and transfers have no direct productivity effect.

* **Ownership:** each sector's state share `o_s` costs `w_s · ln(1 − φ_s o_s)` of TFP
  (φ: manufacturing 15%, banking and telecoms 10%, energy 8%, transport 5%, healthcare 3%), but removes the
  private markup in that sector and transfers its operating surplus to the Treasury.
* **Product-market policy:** regulation `−0.04`, competition `+0.03`, protection `−0.03`, tariffs `−0.15`
  per unit, untargeted subsidies `−0.4` per 1% of GDP (log TFP, relative to the reference settings).

## 4. Labour market

* **Participation** (adjusts 8%/quarter): elasticity 0.10 to the average net-of-tax rate; falls with the
  benefit replacement rate, means-tested welfare (withdrawal tapers) and UBI (income effect); rises with
  in-work credits and population health.
* **Labour force** grows with net migration (80% of migrants of working age) and falls 0.15%/yr with ageing.
* **Structural unemployment u\*** (adjusts 6%/quarter, plus hysteresis of 3% of `u − u*` per quarter):

`d = 0.12 Δwedge + 0.06 Δreplacement + 0.05 Δhump(union) + 0.01 ΔEPL + 0.25 [max(0, bite − 0.6)² − ref]`

  where `hump(x) = 4x(1−x)` (Calmfors-Driffill: highly coordinated bargaining is less harmful than
  intermediate) and `bite` = minimum wage / median hourly wage. Effects overlap, so `d` enters concavely:
  `u* = u*_ref + 0.06(1 − e^(−d/0.06))` if d > 0, `u*_ref − 0.018(1 − e^(d/0.018))` if d < 0 (frictional floor).
  Coefficients are scaled-down OECD panel estimates (Bassanini & Duval 2006).
* **Okun's law** (unemployment adjusts 35%/quarter): `u_target = u* − β·gap − 0.7·public jobs`,
  `β = 0.45 · (1 − 0.35·EPL)` — strict employment protection dampens cyclical swings.
* **Minimum wage:** expressed in 2026 £ and uprated with average earnings. It raises pay for groups whose
  baseline hourly pay is below 1.5× the reference minimum wage (spillover fading to zero), with elasticity
  0.6 to its relative level; removing it lets low pay fall by at most 25% (market floor). The added wage bill
  pushes up prices (50% pass-through over a year) and the labour share target; employment effects come
  through the nonlinear bite term in u\*.

**Wages:** `π_w = π^e + g_prod − 0.8 (u − u*) + 0.15 (s_L* − s_L)/0.5`,
`s_L* = s_L0 + 0.08 Δunion − 0.4 Δmarkup + 0.5 (minimum-wage uplift share)`. The error-correction term
means a higher employer payroll tax is borne by profits and jobs in the short run and passed back to workers
as lower wages over several years.

## 5. Prices and inflation

Domestic (core) inflation, annualised:

`π_d = π^e + κ · ½(gap_t−1 + gap_t−2) + ψ (π_w − g_prod − π^e) + cost push`

* `κ = 0.20` (Phillips curve), `ψ = 0.30` (unit labour cost pass-through).
* Cost push includes markup changes (competition, ownership, regulation), minimum-wage costs,
  half of employer-NI changes, energy pass-through, supply shocks and small seeded noise.

CPI inflation `= (1 − w_E − w_M) π_d + w_M π_imports + w_E π_energy + VAT effect` with energy weight 8%
(reduced by green investment: dependence `0.9·exp(−3·Δ green capital/GDP)`), import weight 20%, import
inflation `= 2% − 4Δln e + tariff changes`, and VAT pass-through 75% in the quarter it changes.

**Expectations:** `π^e_t = λ·target + (1 − λ)(0.7 π^e_t−1 + 0.3 π_t)`, with anchoring λ = 0.35 with an
independent central bank, 0.15 without; ±0.05–0.07 for dovish/hawkish stances; lowered by monetary financing
(large QE with big deficits without independence).

**Why rate changes act with a delay:** Bank Rate → effective mortgage rate (15% of the gap closes each quarter
as fixed-rate deals roll over) and 10-year yield (30%/quarter) → consumption and investment (partial
adjustment) → output gap → inflation (two-quarter lag). Only the exchange-rate channel is fast. In tests,
a 3pp rate rise has almost no effect on core inflation in the first quarter and its largest effect after
1–2 years.

## 6. Monetary policy and finance

* **Independent central bank:** `i = 0.75 i_t−1 + 0.25 [r_n + π^e + a_π(π − π*) + a_y gap]`, with
  a_π = 1.5, a_y = 0.5 (scaled by stance), floor 0.1%. The bank slowly re-estimates the neutral rate
  (`r_n += 0.01·gap` per quarter, bounded) and, at the lower bound, adds QE in proportion to the negative
  shadow rate. With independence on, the government's rate setting is ignored.
* **Government-set rate:** Bank Rate = the user's setting.
* **Long rate:** `r_L → ½ i + ½ E[i] + term premium + sovereign risk premium − QE effect`.
  QE effect `= 0.07·ln(1 + 4·QE/GDP)/4`. Sovereign risk premium `= 0.03·max(debt/GDP − 1, 0)^1.5`
  (+ shocks), capped at 12%.
* **Mortgage rate** → `½ i + ½ r_L + 0.25% + spreads + 0.2·reserve requirement`.
* **Corporate borrowing** `= r_L + 2% + credit spread shocks + 0.3·reserve requirement`.
* **Exchange rate:** `ln e → 2.5 (real rate differential) − 3 (risk premium) + shocks` (35% per quarter).
  Relative price levels then move the real exchange rate, so persistent domestic inflation erodes, and
  deflation restores, competitiveness.

## 7. Government finances

* Spending lines are set as shares of **trend** nominal GDP (`P·Y*`), so they do not shrink in a recession,
  or as fixed real £bn uprated with prices. Departmental budgets move toward new settings at 30% per quarter.
* Taxes are computed on the tax bases each quarter:
  * **Income tax:** the actual band schedule (editable, any number of bands, optional allowance taper) applied
    to each group's income per earner (wages + half of capital income), after the taxable-income response.
    Thresholds are uprated with CPI.
  * **Employee/employer NI:** 2026-27 thresholds (primary £12,570, UEL £50,270, 2% above; employer above the
    chosen secondary threshold).
  * **Corporation tax:** `τ_c · (private operating surplus − depreciation) · e^(−1.2(τ_c − 25%))` (profit
    shifting: revenue peaks and then falls at high rates).
  * **VAT:** on consumption, about half standard-rated.
  * **CGT** (realisations fall with elasticity 0.7), **IHT** (1.3% of estates pass each year, avoidance
    elasticity 0.5), **property tax** (on housing and commercial property; capitalises into prices),
    **wealth tax** (above threshold, base shrinks with semi-elasticity 8), **tariffs**, **excise and other
    receipts** (half linked to GDP, half to consumption), and the operating surplus of nationalised firms.
  * Revenue scales for each tax are calibrated once so the UK reference policy reproduces OBR 2026-27
    receipts (41.4% of GDP). The same scales apply to every government.
* **Automatic stabilisers:** unemployment benefits = unemployed × replacement rate × average wage × 60%
  coverage; tax receipts follow their bases.
* **Debt interest** = market-held debt × effective gilt rate (a quarter index-linked to CPI; the conventional
  rate converges to the 10-year yield as debt rolls over, ~6 years) + QE-financed debt × Bank Rate (interest
  on reserves).
* **Budget constraint:** `Debt_t = Debt_t−1 + (Spending − Revenue)/4 + financial transactions`.
  Financial transactions are nationalisation compensation (≈1.5 × sector output × share acquired, debt-financed),
  privatisation proceeds (at a 15% discount) and bank rescue costs in financial crises. Tests verify this
  identity every quarter for every preset.

## 8. Households and inequality

* 100 groups ranked by baseline market income. Wage income shares follow a log-normal shape with a workless
  bottom and a top-earnings tail; capital income and wealth are far more concentrated. Shapes are calibrated
  so the reference policy gives a market-income Gini ≈ 0.52, disposable-income Gini ≈ 0.35, top-10% wealth
  share ≈ 55% and relative poverty ≈ 12% (households, not equivalised).
* Wage distribution responds to unemployment (job losses concentrated at the bottom), union strength
  (compression), education capital (compression) and the minimum wage.
* Capital income = 75% of private after-tax profits × 80% domestically owned + half of debt interest;
  imputed rent (7.5% of GDP) follows housing wealth.
* Transfers follow programme incidence profiles shaped on ONS *Effects of taxes and benefits* tables:
  welfare and housing benefit concentrated at the bottom, pensions in the lower-middle, child benefit in the
  middle, UBI equal per adult, unemployment benefit following unemployment incidence.
* `YD = wages + capital income + imputed rent + transfers − income tax − NI − property tax`; saving
  `= YD − C`; wealth holdings accumulate saving and are revalued with an asset price index that responds to
  long rates, confidence, property tax and shocks. CGT, IHT and wealth tax are paid out of wealth.
* Statistics: Gini, top-10% and bottom-10% income shares, relative poverty (below 60% of median), wealth Gini
  and top-10% wealth share, plus decile tables of income, taxes, benefits, consumption, saving and wealth.

## 9. Shocks

Each shock maps to model drivers (confidence, credit spreads, asset prices, energy prices, world demand, TFP,
labour supply, cost push, sovereign risk, exchange rate, import disruption). Profiles ramp in, persist for the
chosen duration and decay with a two-quarter half-life (technology shocks are permanent). Policy settings
change severity: regulation and public banking soften financial crises; green investment and public energy
ownership soften energy shocks; debt levels amplify bond-market crises. Random shocks (3% chance per quarter)
and small demand/supply/price noise are drawn from the seed **for the whole horizon in advance**, so runs with
the same seed face identical shocks whatever the policy.

## 10. Starting conditions and presets

* *Common baseline*: every government starts from the UK-calibrated country (debt 95% of GDP, Bank Rate 4%,
  CPI 3.5%) and implements its programme on day one (ownership changes paid for, budgets phase in).
* *Inherited*: the economy first runs 10 years under the chosen government's policies with no shocks, so
  the government inherits conditions consistent with its own policies. The UK-style preset always starts
  from the actual 2026-27 baseline.
* Each preset was checked to have a roughly comparable primary balance (−0.6% to −1.3% of GDP) at the
  baseline, so no preset is set up to succeed or fail by an unfunded programme.

## 11. Calibration sources (UK, 2026-27)

HM Treasury *Budget 2025 Overview of Tax Legislation and Rates* (2026-27 rates and thresholds); OBR
*Economic and Fiscal Outlook, October 2026* (receipts 41.4%, TME 45.6%, borrowing 4.2%, net debt ~96% of GDP,
growth ~1¼%, unemployment ~5%); ONS *Public sector finances April 2026* (PSND 94.2% of GDP; debt interest
~3.5% of GDP in 2025-26); Bank of England *Monetary Policy Summary, November 2026* (Bank Rate 4%, CPI 3.5% in
September); ONS CPI October 2026 (3.6%); ONS labour market (unemployment 4.7%, Jun–Aug 2026); National
Living Wage £12.71 (April 2026). The split of spending across lines, the 0–1 policy indices, sector ownership
shares and the distribution shapes are **model assumptions**, not official statistics.

## 12. Limitations

* One-good, aggregate model: no input-output structure, no explicit financial-sector balance sheets, no
  housing market beyond an asset price index, no regional detail.
* No demographic ageing of pension costs beyond the fixed share setting; population ageing only trims labour
  supply.
* Expectations are adaptive-plus-anchoring, not rational; there are no forward-looking fiscal expectations
  (e.g. Ricardian effects) beyond the debt-driven risk premium.
* Households are ranked by baseline market income and do not move between groups; poverty is measured at
  household level without equivalisation.
* Many elasticities are uncertain (see ranges). The **Sensitivity** page re-runs any programme under low and
  high values and draws tornado charts; conclusions that flip under plausible ranges should not be trusted.
* Environmental outcomes, public-service quality beyond spending, political economy and behaviour of other
  countries are not modelled.
* Results are illustrative of mechanisms, not forecasts. The model does not imply that any ideology is
  correct: different weights on growth, equality, stability and public services justify different choices.
