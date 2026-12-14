"""Economic shocks.  A shock has a type, start quarter, duration (quarters) and
magnitude (1.0 = a severe historical-scale episode).  Shocks ramp in over one
quarter, persist for their duration and then decay with a two-quarter half-life
(technology shocks are permanent).  Each shock maps onto a small set of
exogenous drivers of the model; the economic consequences follow from the
model's equations.

Random shocks are pre-drawn from a seeded generator for the whole horizon, so
that scenario comparisons with the same seed face identical shocks regardless
of policy.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List

import numpy as np

# Effects at magnitude 1.0.  Keys are model drivers:
#  confidence: % change in consumer/business confidence
#  credit_spread: pp added to corporate/mortgage spreads
#  asset_prices: % change in asset valuations
#  energy_price: % change in world energy prices
#  world_demand: % change in export-market demand
#  tfp: % change in TFP (temporary unless permanent)
#  labour_supply: % change in effective labour supply
#  cost_push: pp added to annualised core inflation
#  gov_risk: pp added to sovereign risk premium
#  fx: % change in exchange rate
#  imports_disruption: % fall in import availability
SHOCK_TYPES: Dict[str, dict] = {
    "Global financial crisis": dict(effects=dict(confidence=-8, credit_spread=3.0, asset_prices=-25, world_demand=-5,
                                                 tfp=-1.0), duration=6, bank_loss=0.05,
                                    description="Banking crisis: credit spreads jump, asset prices fall, world demand drops."),
    "Energy crisis": dict(effects=dict(energy_price=120, confidence=-3, cost_push=1.0), duration=6,
                          description="Gas and electricity prices more than double."),
    "Oil price spike": dict(effects=dict(energy_price=50, confidence=-1), duration=4,
                            description="Crude oil prices rise sharply."),
    "Pandemic": dict(effects=dict(labour_supply=-6, confidence=-12, tfp=-3, world_demand=-8, cost_push=0.5),
                     duration=4, description="Lockdowns cut labour supply, consumption and trade."),
    "Technological breakthrough": dict(effects=dict(tfp=3.0, confidence=2), duration=12, permanent=True,
                                       description="A general-purpose technology diffuses, raising TFP permanently."),
    "Productivity shock": dict(effects=dict(tfp=-2.0), duration=8,
                               description="Temporary fall in productivity (use a negative magnitude for a boom)."),
    "Consumer confidence collapse": dict(effects=dict(confidence=-10), duration=4,
                                         description="Households cut spending and raise precautionary saving."),
    "Trading partner recession": dict(effects=dict(world_demand=-8, confidence=-2), duration=6,
                                      description="Export markets contract."),
    "Financial market crisis": dict(effects=dict(gov_risk=2.0, asset_prices=-15, fx=-10, credit_spread=1.0,
                                                 confidence=-4), duration=4,
                                    description="Bond and currency markets lose confidence: yields jump, currency falls."),
    "Supply-chain disruption": dict(effects=dict(cost_push=3.0, imports_disruption=6, tfp=-1.0), duration=4,
                                    description="Shipping and input shortages raise costs and cut imports."),
}


@dataclass
class Shock:
    kind: str
    start: int
    duration: int
    magnitude: float = 1.0
    source: str = "manual"   # 'manual' or 'random'

    def to_dict(self):
        return asdict(self)

    @staticmethod
    def from_dict(d):
        return Shock(kind=d["kind"], start=int(d["start"]), duration=int(d["duration"]),
                     magnitude=float(d.get("magnitude", 1.0)), source=d.get("source", "manual"))


def intensity(shock: Shock, t: int) -> float:
    """Profile multiplier in [0, 1] at quarter t."""
    if t < shock.start:
        return 0.0
    spec = SHOCK_TYPES[shock.kind]
    k = t - shock.start
    if spec.get("permanent"):
        return min(1.0, (k + 1) / max(shock.duration, 1))
    if k < shock.duration:
        return 1.0 if k > 0 else 0.6
    return 0.5 ** ((k - shock.duration + 1) / 2.0)


def aggregate_effects(shocks: List[Shock], t: int, mitigation: Dict[str, float] | None = None) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for s in shocks:
        w = intensity(s, t) * s.magnitude
        if w == 0.0:
            continue
        for key, val in SHOCK_TYPES[s.kind]["effects"].items():
            m = (mitigation or {}).get(f"{s.kind}:{key}", 1.0)
            out[key] = out.get(key, 0.0) + val * w * m
    return out


def draw_random_shocks(seed: int, horizon: int, prob_per_quarter: float = 0.03) -> List[Shock]:
    rng = np.random.default_rng(seed + 7919)
    kinds = [k for k in SHOCK_TYPES if k != "Technological breakthrough"] + ["Technological breakthrough"]
    shocks = []
    t = 4
    while t < horizon:
        if rng.random() < prob_per_quarter:
            kind = kinds[rng.integers(len(kinds))]
            mag = float(np.round(rng.uniform(0.4, 1.1), 2))
            dur = max(2, int(SHOCK_TYPES[kind]["duration"] * rng.uniform(0.6, 1.3)))
            shocks.append(Shock(kind, t, dur, mag, "random"))
            t += dur + 4
        else:
            t += 1
    return shocks


def noise_series(seed: int, horizon: int) -> Dict[str, np.ndarray]:
    """Small i.i.d. disturbances to demand, supply and prices (seeded)."""
    rng = np.random.default_rng(seed)
    return {
        "demand": rng.normal(0, 0.003, horizon),
        "tfp": rng.normal(0, 0.002, horizon),
        "price": rng.normal(0, 0.25, horizon),     # pp annualised inflation
        "energy": rng.normal(0, 0.04, horizon),     # log energy price innovation
        "world": rng.normal(0, 0.004, horizon),
    }
