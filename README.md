# POLIS — Government & Macroeconomic Simulator

Take control of the government of the Republic of Polis, a fictional economy calibrated to the UK in
2026-27. Set taxes, spending, monetary policy, labour-market rules, industrial and social policy, then advance
time quarter by quarter and watch the economy respond. All outcomes come from an explicit aggregate
macroeconomic model (see `MODEL_DOCUMENTATION.md`). **No AI services or external APIs are used.**

## Quick start

Requires Python 3.10+.

```bash
cd polis
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Your browser opens at http://localhost:8501. Usage statistics are switched off in `.streamlit/config.toml`,
so the app makes no outbound calls.

Run the tests:

```bash
python -m pytest -q
```

## How to play

1. **Form a government** (sidebar): choose a preset, the starting conditions (*Inherited*: the economy has
   already run 10 years under that government's policies; *Common baseline*: every government starts from
   the same UK-calibrated country) and a random seed. Random external shocks can be on or off.
2. **Set policy** on the *Government* page: taxation (including editable and addable income tax bands),
   expenditure (as % of GDP or fixed real £bn), monetary policy, labour market, industrial policy and
   ownership, and social policy. Every control shows its current value, a description and its economic
   purpose. Before the first quarter, changes redefine the starting programme. Afterwards they take effect
   from the next quarter and are logged.
3. **Advance time**: ▶ Run / ⏸ Pause, +1 quarter, +1 year, adjustable speed, ⟲ Restart (back to the
   starting point with the government's initial programme).
4. **Watch the results** on the *Dashboard*, *Economy* (GDP composition, supply, labour market, prices and
   money, business and sectors, households and trade) and *Inequality* (deciles, Lorenz curve, poverty,
   wealth) pages.
5. **Introduce shocks** on *Events & shocks* (10 shock types with adjustable start, duration and magnitude)
   and read the event log of policy changes, shocks, recessions, rate decisions and fiscal milestones.
6. **Save and compare scenarios** on *Scenarios*: comparisons re-run every scenario under identical starting
   conditions, seed and shocks; tables show which policies differ; *policy attribution* switches one policy
   area at a time to show what generated the differences. Three example scenarios (low, middle and high tax
   and spending) are included.
7. **Judge performance** on *Performance*: weight nine objectives yourself. Individual scores are always
   shown, because there is no single correct weighting.
8. **Test assumptions** on *Sensitivity*: re-run your programme with low, central and high values of any
   behavioural parameter, draw tornado charts, or change assumptions for the current run.

## Government presets

Socialist · Social Democratic · Centre-Left · UK-style (2026) · Centre-Right · Conservative / Liberal ·
Libertarian · Custom. Presets are plausible policy packages, not caricatures, and each starts with a similar
primary budget balance. All are fully editable. The UK-style preset uses actual 2026-27 tax rates and
thresholds, the £12.71 National Living Wage, Bank Rate of 4% and OBR fiscal aggregates (sources are in
`presets/governments.py`). Its spending split, policy indices and ownership shares are model assumptions.

## Project layout

```
app.py                      Streamlit dashboard
simulation/
  economy.py                the model: calibration, quarterly step, recording, events
  households.py             100 household groups, incidence, inequality statistics
  businesses.py             sectors, ownership, markups, desired capital
  government.py             spending lines, G accounting, debt and interest
  taxation.py               tax schedules (bands, NI, corporation tax, ETI)
  monetary_policy.py        Taylor rule, QE, yields, risk premium
  labour_market.py          participation, NAIRU, Okun, wages
  inflation.py              Phillips curve and CPI composition
  external_sector.py        exports, imports, exchange rate
  shocks.py                 shock definitions, profiles, seeded random draws
  policy.py                 every adjustable policy: range, units, description, purpose
  params.py                 behavioural parameters with ranges, calibration targets
  scenarios.py              save/load/replay/compare/attribution
  performance.py            objective scores and weighting
presets/governments.py      the eight government presets and UK sources
visualisation/charts.py     Plotly chart builders
tests/                      pytest suite (model, budget, simulation, dashboard)
data/saved_scenarios/       saved scenarios (JSON)
```

## Reproducibility

A scenario file stores the initial policy, every later policy change with its quarter, manual shocks, the
seed, the random-shock setting, the starting-condition mode and parameter overrides. Replaying it reproduces
the run exactly.
