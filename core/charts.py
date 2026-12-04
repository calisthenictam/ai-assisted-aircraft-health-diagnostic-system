"""Reusable Plotly figures."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from core import config, ui


def sensor_history(raw: pd.DataFrame, sensors: list[str], detector=None, height: int = 220) -> go.Figure:
    fig = make_subplots(rows=len(sensors), cols=1, shared_xaxes=True, vertical_spacing=0.04,
                        subplot_titles=[config.sensor_label(s) for s in sensors])
    for i, s in enumerate(sensors, start=1):
        fig.add_trace(go.Scatter(x=raw["cycle"], y=raw[s], mode="lines", name="Reading each flight",
                                 line=dict(color="#93D3F5", width=1), showlegend=i == 1, legendgroup="raw"), row=i, col=1)
        fig.add_trace(go.Scatter(x=raw["cycle"], y=raw[s].rolling(config.ROLL_WINDOWS[0], min_periods=1).mean(),
                                 mode="lines", name="Average of last 5 flights", line=dict(color=ui.NAVY_2, width=2),
                                 showlegend=i == 1, legendgroup="smooth"), row=i, col=1)
        if detector is not None:
            c = f"{s}_mean{config.ROLL_WINDOWS[0]}"
            mu, sd = detector.baseline_mean[c], detector.baseline_std[c]
            lo, hi = mu - config.Z_THRESHOLD * sd, mu + config.Z_THRESHOLD * sd
            fig.add_hrect(y0=lo, y1=hi, fillcolor="#0EA5E9", opacity=0.08, line_width=0, row=i, col=1)
            fig.add_hline(y=mu, line_dash="dot", line_color="#0284C7", line_width=1, row=i, col=1)
    fig.update_layout(height=height * len(sensors) + 60, margin=dict(t=40, b=30),
                      legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0))
    fig.update_annotations(font_size=11)
    return fig


def anomaly_trend(scores: pd.DataFrame, threshold: float, alerts: pd.DataFrame | None = None, height: int = 300) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=scores["cycle"], y=scores["anomaly_score"], mode="lines", name="anomaly score",
                             line=dict(color=ui.NAVY_2, width=2)))
    flagged = scores[scores["anomaly_flag"]]
    fig.add_trace(go.Scatter(x=flagged["cycle"], y=flagged["anomaly_score"], mode="markers", name="flagged cycle",
                             marker=dict(color=ui.STATUS["Review"], size=5)))
    fig.add_hline(y=threshold, line_dash="dash", line_color=ui.STATUS["Review"], annotation_text="calibrated threshold")
    if alerts is not None and not alerts.empty:
        for a in alerts.itertuples():
            fig.add_vline(x=a.cycle, line_color=ui.SEVERITY.get(a.severity, ui.SLATE), line_dash="dot",
                          annotation_text=a.alert_type, annotation_position="top left")
    fig.update_layout(height=height, xaxis_title="Operating cycle", yaxis_title="Isolation Forest score")
    return fig


def rul_trend(scores: pd.DataFrame, true_rul: pd.Series | None = None, height: int = 300) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=pd.concat([scores["cycle"], scores["cycle"][::-1]]),
                             y=pd.concat([scores["rul_upper"], scores["rul_lower"][::-1]]),
                             fill="toself", fillcolor="rgba(47,128,237,0.15)", line=dict(width=0), name="80% interval"))
    fig.add_trace(go.Scatter(x=scores["cycle"], y=scores["predicted_rul"], mode="lines", name="predicted RUL",
                             line=dict(color=ui.NAVY_2, width=2)))
    if true_rul is not None:
        fig.add_trace(go.Scatter(x=scores["cycle"], y=true_rul.clip(upper=config.RUL_CAP), mode="lines",
                                 name=f"true RUL (capped at {config.RUL_CAP}; evaluation only)",
                                 line=dict(color="#38BDF8", dash="dash")))
    fig.add_hline(y=config.RUL_REVIEW_THRESHOLD, line_dash="dot", line_color=ui.STATUS["Watch"], annotation_text="planning review threshold")
    fig.update_layout(height=height, xaxis_title="Operating cycle", yaxis_title="RUL (cycles)")
    return fig


def deviation_bars(deviations: list[dict], height: int = 360) -> go.Figure:
    df = pd.DataFrame(deviations).sort_values("z")
    colors = [ui.STATUS["Review"] if abs(z) > config.Z_THRESHOLD else ("#D97706" if abs(z) > 2 else "#7DD3FC") for z in df["z"]]
    fig = go.Figure(go.Bar(x=df["z"], y=df["label"], orientation="h", marker_color=colors,
                           text=[f"{z:+.1f}" for z in df["z"]], textposition="outside", cliponaxis=False))
    for x in (-config.Z_THRESHOLD, config.Z_THRESHOLD):
        fig.add_vline(x=x, line_dash="dash", line_color=ui.SLATE)
    fig.update_layout(height=height, xaxis_title="Deviation from healthy fleet baseline (SD)", yaxis_title=None,
                      margin=dict(l=10, r=50, t=20, b=40))
    return fig


def hypothesis_bars(hypotheses: list[dict], status_by_id: dict[str, str], height: int = 300) -> go.Figure:
    """Possible explanations ranked by evidence strength, coloured by the double-check result."""
    colors = {"supported": ui.NAVY_2, "partially supported": "#D97706"}
    rows = sorted(hypotheses, key=lambda h: h["strength"])
    labels = [f"{h['id']}: {h['title'][:58]}{'...' if len(h['title']) > 58 else ''}" for h in rows]
    stats = [status_by_id.get(h["id"], "") for h in rows]
    fig = go.Figure(go.Bar(
        x=[h["strength"] for h in rows], y=labels, orientation="h",
        marker_color=[colors.get(s, "#B6C6DA") for s in stats],
        text=[f"{h['strength']:.2f} · {s}" for h, s in zip(rows, stats)], textposition="outside",
        hovertext=[f"<b>{h['id']}</b>: {h['title']}<br>Evidence strength {h['strength']:.2f}<br>Double-check: {s}"
                   for h, s in zip(rows, stats)], hoverinfo="text"))
    fig.update_layout(height=height, xaxis=dict(range=[0, 1.25], title="Evidence strength (0 = none, 1 = very strong)"),
                      yaxis_title=None, margin=dict(l=10, r=20, t=10, b=40), showlegend=False)
    return fig
