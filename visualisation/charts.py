"""Plotly chart builders for the POLIS dashboard.

Palette: a validated categorical order (blue, orange, aqua, yellow, magenta,
green, violet, red) assigned in fixed order; one y-axis per chart; thin 2px
lines; recessive grid; unified hover.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import plotly.graph_objects as go

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
STATUS = {"good": "#0aac23", "warning": "#fbb315", "serious": "#f18a59", "critical": "#dc3c3d"}
DIVERGING = ("#257de0", "#efefef", "#f47230")


def _layout(fig: go.Figure, title: str = "", height: int = 320, yfmt: Optional[str] = None,
            ysuffix: str = "", legend: bool = True) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color=TEXT), x=0, xanchor="left"),
        height=height, margin=dict(l=10, r=10, t=40 if title else 10, b=10),
        paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
        font=dict(family="Inter, Segoe UI, Helvetica, Arial, sans-serif", size=12, color=TEXT2),
        hovermode="x unified", showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1, font=dict(size=11)),
    )
    fig.update_xaxes(showgrid=False, linecolor=AXIS, tickfont=dict(color=TEXT2))
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=AXIS, tickfont=dict(color=TEXT2),
                     tickformat=yfmt, ticksuffix=ysuffix)
    return fig


def line_chart(history: List[dict], keys: Sequence[str], labels: Sequence[str], title: str = "",
               pct: bool = False, height: int = 300, events: Optional[List[dict]] = None,
               scale: float = 1.0, yfmt: Optional[str] = None, ref_line: Optional[float] = None) -> go.Figure:
    x = [h["quarter"] for h in history]
    fig = go.Figure()
    for i, (k, lab) in enumerate(zip(keys, labels)):
        y = [h[k] * (100 if pct else scale) for h in history]
        fig.add_trace(go.Scatter(x=x, y=y, name=lab, mode="lines" if len(x) > 2 else "lines+markers",
                                 line=dict(width=2, color=SERIES[i % 8]), marker=dict(size=8),
                                 hovertemplate=f"{lab}: %{{y:.2f}}{'%' if pct else ''}<extra></extra>"))
    if ref_line is not None:
        fig.add_hline(y=ref_line, line=dict(color=AXIS, width=1, dash="dot"))
    if events:
        for ev in events:
            if ev["category"] == "Shock" and "hits" in ev["text"] and ev["t"] < len(history):
                fig.add_vrect(x0=history[max(ev["t"] - 1, 0)]["quarter"], x1=history[ev["t"]]["quarter"],
                              fillcolor="#ec4647", opacity=0.08, line_width=0)
    return _layout(fig, title, height, yfmt or (".1f" if pct else None), "%" if pct else "", legend=len(keys) > 1)


def stacked_area(history: List[dict], keys: Sequence[str], labels: Sequence[str], title: str = "",
                 share_of: Optional[str] = None, height: int = 320) -> go.Figure:
    x = [h["quarter"] for h in history]
    fig = go.Figure()
    for i, (k, lab) in enumerate(zip(keys, labels)):
        y = [h[k] / h[share_of] * 100 if share_of else h[k] for h in history]
        fig.add_trace(go.Scatter(x=x, y=y, name=lab, mode="lines", stackgroup="one",
                                 line=dict(width=0.5, color=SERIES[i % 8]),
                                 hovertemplate=f"{lab}: %{{y:.1f}}<extra></extra>"))
    return _layout(fig, title, height, ".0f", "%" if share_of else "")


def gdp_components(history: List[dict], title="GDP by expenditure component (£bn, 2026 prices)") -> go.Figure:
    x = [h["quarter"] for h in history]
    comps = [("C", "Consumption"), ("I_bus", "Business investment"), ("I_house", "Housing investment"),
             ("G", "Government purchases")]
    fig = go.Figure()
    for i, (k, lab) in enumerate(comps):
        fig.add_trace(go.Bar(x=x, y=[h[k] for h in history], name=lab, marker_color=SERIES[i],
                             hovertemplate=f"{lab}: £%{{y:,.0f}}bn<extra></extra>"))
    fig.add_trace(go.Bar(x=x, y=[h["X"] - h["M"] for h in history], name="Net exports", marker_color=SERIES[4],
                         hovertemplate="Net exports: £%{y:,.0f}bn<extra></extra>"))
    fig.add_trace(go.Scatter(x=x, y=[h["gdp_real"] for h in history], name="GDP", mode="lines",
                             line=dict(color=TEXT, width=2), hovertemplate="GDP: £%{y:,.0f}bn<extra></extra>"))
    fig.update_layout(barmode="relative", bargap=0.15)
    return _layout(fig, title, 360)


def breakdown_bar(data: Dict[str, float], title: str, denom: float, color: str = SERIES[0],
                  height: int = 360) -> go.Figure:
    items = sorted(data.items(), key=lambda kv: kv[1])
    labels = [k.replace("_", " ").capitalize() if k.islower() else k for k, _ in items]
    vals = [v / denom * 100 for _, v in items]
    fig = go.Figure(go.Bar(x=vals, y=labels, orientation="h", marker_color=color,
                           text=[f"{v:.1f}%" for v in vals], textposition="outside",
                           hovertemplate="%{y}: %{x:.2f}% of GDP<extra></extra>"))
    fig.update_layout(hovermode="closest")
    return _layout(fig, title, height, ".0f", "%", legend=False)


def decile_bars(series: Dict[str, Sequence[float]], title: str, money: bool = True, height: int = 340) -> go.Figure:
    x = [f"D{i}" for i in range(1, 11)]
    fig = go.Figure()
    for i, (lab, vals) in enumerate(series.items()):
        fig.add_trace(go.Bar(x=x, y=list(vals), name=lab, marker_color=SERIES[i % 8],
                             hovertemplate=f"{lab} %{{x}}: £%{{y:,.0f}}<extra></extra>" if money
                             else f"{lab} %{{x}}: %{{y:.2f}}<extra></extra>"))
    fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.05, hovermode="closest")
    return _layout(fig, title, height, ",.0f" if money else None, legend=len(series) > 1)


def lorenz(curves: Dict[str, Sequence[float]], title="Lorenz curve of household disposable income") -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 100], y=[0, 100], mode="lines", name="Perfect equality",
                             line=dict(color=AXIS, dash="dot", width=1)))
    for i, (lab, vals) in enumerate(curves.items()):
        v = np.sort(np.asarray(vals, dtype=float))
        cum = np.concatenate([[0], np.cumsum(v) / v.sum() * 100])
        xs = np.linspace(0, 100, len(cum))
        fig.add_trace(go.Scatter(x=xs, y=cum, mode="lines", name=lab, line=dict(width=2, color=SERIES[i % 8])))
    fig.update_xaxes(title="Cumulative share of households (%)")
    fig.update_yaxes(title="Cumulative share of income (%)")
    return _layout(fig, title, 340)


def radar(scores: Dict[str, Dict[str, float]], title="Performance against objectives") -> go.Figure:
    fig = go.Figure()
    for i, (lab, sc) in enumerate(scores.items()):
        cats = list(sc.keys())
        fig.add_trace(go.Scatterpolar(r=list(sc.values()) + [list(sc.values())[0]], theta=cats + [cats[0]],
                                      name=lab, line=dict(color=SERIES[i % 8], width=2), fill="toself",
                                      opacity=0.55))
    fig.update_layout(polar=dict(radialaxis=dict(range=[0, 100], gridcolor=GRID), angularaxis=dict(gridcolor=GRID)),
                      hovermode="closest")
    return _layout(fig, title, 420)


def comparison_lines(runs: Dict[str, List[dict]], key: str, label: str, pct: bool = False,
                     height: int = 260) -> go.Figure:
    fig = go.Figure()
    for i, (name, hist) in enumerate(runs.items()):
        fig.add_trace(go.Scatter(x=[h["quarter"] for h in hist], y=[h[key] * (100 if pct else 1) for h in hist],
                                 name=name, mode="lines" if len(hist) > 2 else "lines+markers",
                                 line=dict(width=2, color=SERIES[i % 8]),
                                 hovertemplate=f"{name}: %{{y:,.2f}}{'%' if pct else ''}<extra></extra>"))
    return _layout(fig, label, height, ".1f" if pct else ",.0f", "%" if pct else "", legend=True)


def sector_pie(shares: Dict[str, float], title="Output by sector") -> go.Figure:
    fig = go.Figure(go.Pie(labels=[k.capitalize() for k in shares], values=list(shares.values()), hole=0.55,
                           marker=dict(colors=SERIES[:6] + ["#d4d4d4"], line=dict(color="#ffffff", width=2)),
                           sort=False, textinfo="label+percent"))
    fig.update_layout(hovermode="closest")
    return _layout(fig, title, 340, legend=False)


def event_timeline(history: List[dict], events: List[dict]) -> go.Figure:
    cats = ["Policy", "Shock", "Monetary", "Economy", "Fiscal", "Industrial", "Simulation"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[h["quarter"] for h in history], y=[h["output_gap"] * 100 for h in history],
                             name="Output gap (%)", mode="lines", line=dict(color=AXIS, width=2), yaxis="y"))
    for i, c in enumerate(cats):
        evs = [e for e in events if e["category"] == c and e["t"] < len(history)]
        if not evs:
            continue
        fig.add_trace(go.Scatter(x=[history[e["t"]]["quarter"] for e in evs], y=[history[e["t"]]["output_gap"] * 100 for e in evs],
                                 mode="markers", name=c, text=[e["text"] for e in evs],
                                 marker=dict(size=10, color=SERIES[i % 8], line=dict(color="#ffffff", width=2)),
                                 hovertemplate="%{text}<extra>" + c + "</extra>"))
    fig.update_layout(hovermode="closest")
    return _layout(fig, "Event timeline over the output gap (%)", 360, ".1f", "%")


def tornado(rows: List[dict], metric_label: str) -> go.Figure:
    rows = sorted(rows, key=lambda r: abs(r["high"] - r["low"]))
    fig = go.Figure()
    fig.add_trace(go.Bar(y=[r["param"] for r in rows], x=[r["low"] for r in rows], orientation="h",
                         name="Low value", marker_color=SERIES[0]))
    fig.add_trace(go.Bar(y=[r["param"] for r in rows], x=[r["high"] for r in rows], orientation="h",
                         name="High value", marker_color=SERIES[1]))
    fig.update_layout(barmode="overlay", hovermode="closest")
    return _layout(fig, f"Change in {metric_label} vs central assumptions", max(300, 28 * len(rows) + 80))
