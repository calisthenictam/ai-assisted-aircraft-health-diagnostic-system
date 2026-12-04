"""Simulated telemetry replay (no live aircraft connectivity)."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from core import config, data, ui
from models.alerts import AlertSettings
from pipelines.replay import TelemetryReplay

ui.setup("Simulated Telemetry", "Flight-by-flight replay of recorded engine data")
data.ready()
ui.simulated_badge()

status = data.engine_status()
sensors = data.feature_spec()["informative_sensors"]
det, rul_model = data.models()

with st.sidebar:
    st.markdown("### Warning settings")
    z_thr = st.slider("How far a sensor must drift", 2.0, 5.0, float(config.Z_THRESHOLD), 0.5,
                      help="In standard deviations from a healthy engine. Higher = fewer warnings.")
    persistence = st.slider("Flights in a row before warning", 1, 10, config.PERSISTENCE_CYCLES,
                            help="Stops a single odd reading from raising a warning.")
    rul_thr = st.slider("Warn when flights left drops below", 10, 100, config.RUL_REVIEW_THRESHOLD, 5)
    margin = st.slider("Extra safety margin on the warning score", 0.0, 0.10, 0.0, 0.01,
                       help="Raise it to make the warning less sensitive.")

aircraft_ids = sorted(status["aircraft_id"].unique(), key=lambda a: int(a.split("-")[-1]))
c1, c2, c3, c4 = st.columns([1.3, 1, 1, 1])
ac = c1.selectbox("Aircraft", aircraft_ids, index=aircraft_ids.index(config.DEMO_AIRCRAFT))
engines = status[status["aircraft_id"] == ac].sort_values("position")
engine_key = ui.engine_choice_key("replay", ac, 2 if ac == config.DEMO_AIRCRAFT else 1)
pos = c2.radio("Engine", engines["position"].tolist(), horizontal=True, format_func=lambda p: f"Engine {p}",
               key=engine_key)
speed = c3.slider("Flights per step", 1, 20, 3)
interval = c4.select_slider("Seconds per step", [0.5, 1.0, 2.0, 3.0], value=1.0)
eid = int(engines.loc[engines["position"] == pos, "engine_id"].iloc[0])
with st.expander("Aircraft", expanded=True):
    ui.aircraft_chart("replay", ac, config.aircraft_type_name(int(ac.split("-")[-1])), engines, pos)
shown = st.multiselect("Sensors to show", sensors, default=[s for s in ("s3", "s4", "s11", "s9") if s in sensors],
                       format_func=config.sensor_label, max_selections=6)

key = (eid, z_thr, persistence, rul_thr, margin)
if st.session_state.get("replay_key") != key:
    raw = data.q("SELECT * FROM raw_test WHERE engine_id = ? ORDER BY cycle", (eid,))
    st.session_state["replay"] = TelemetryReplay(
        raw, sensors, det, rul_model, z_threshold=z_thr,
        settings=AlertSettings(persistence_cycles=persistence, rul_review_threshold=rul_thr, score_margin=margin))
    st.session_state["replay_key"] = key
    st.session_state["running"] = False
rp: TelemetryReplay = st.session_state["replay"]

b = st.columns(6)
if b[0].button("Pause" if st.session_state.get("running") else "Start", type="primary", use_container_width=True):
    st.session_state["running"] = not st.session_state.get("running")
if b[1].button("Next flight", use_container_width=True):
    rp.step(1)
if b[2].button("Skip 10 flights", use_container_width=True):
    rp.step(10)
if b[3].button("Run to first alert", use_container_width=True):
    hit = rp.run_until_alert(alert_type=None)
    if hit is None:
        st.toast("This engine never raises a warning in its recorded history.")
if b[4].button("Reset", use_container_width=True):
    st.session_state.pop("replay_key")
    st.rerun()
investigate = b[5].button("Investigate at this cycle", use_container_width=True)
if investigate and rp.observations:
    st.session_state["investigate"] = {"engine_id": eid, "cycle": int(rp.observations[-1]["cycle"])}
    st.switch_page("pages/3_Diagnostic_Centre.py")


@st.fragment(run_every=interval if st.session_state.get("running") else None)
def live_panel():
    if st.session_state.get("running"):
        if rp.finished(eid):
            st.session_state["running"] = False
        else:
            rp.step(speed)
    obs = rp.observations_frame()
    total = rp.total_cycles(eid)
    done = rp.position[eid]
    st.progress(done / total, text=f"Played {done} of {total} recorded flights"
                + (" · running" if st.session_state.get("running") else " · paused"))
    if obs.empty:
        st.info("Press **Start** or **Run to first alert**.")
        return
    last = obs.iloc[-1]
    m = st.columns(5)
    m[0].metric("Flight number", int(last["cycle"]))
    m[1].metric("Warning score", f"{last['anomaly_score']:.3f}", f"{last['anomaly_score'] - last['anomaly_threshold']:+.3f} vs line", delta_color="inverse")
    m[2].metric("Unusual sensors", int(last["n_abnormal_sensors"]), help=f"Sensors more than {z_thr:.1f} standard deviations from a healthy engine")
    m[3].metric("Flights left", f"{last['predicted_rul']:.0f}", help=f"Most likely between {last['rul_lower']:.0f} and {last['rul_upper']:.0f}")
    m[4].metric("Warnings", len(rp.alerts))

    rows = len(shown) + 2
    fig = make_subplots(rows=rows, cols=1, shared_xaxes=True, vertical_spacing=0.03,
                        subplot_titles=[config.sensor_label(s) for s in shown] + ["Warning score (red line = warning)", "Flights left (orange line = planning limit)"])
    for i, s in enumerate(shown, start=1):
        fig.add_trace(go.Scatter(x=obs["cycle"], y=obs[s], mode="lines", line=dict(color=ui.NAVY_2, width=1.5), showlegend=False), row=i, col=1)
        cm = f"{s}_mean{config.ROLL_WINDOWS[0]}"
        mu, sd = det.baseline_mean[cm], det.baseline_std[cm]
        fig.add_hrect(y0=mu - z_thr * sd, y1=mu + z_thr * sd, fillcolor="#0EA5E9", opacity=0.08, line_width=0, row=i, col=1)
    fig.add_trace(go.Scatter(x=obs["cycle"], y=obs["anomaly_score"], mode="lines", line=dict(color=ui.NAVY, width=2), showlegend=False), row=rows - 1, col=1)
    fig.add_hline(y=float(last["anomaly_threshold"]) + margin, line_dash="dash", line_color=ui.STATUS["Review"], row=rows - 1, col=1)
    fig.add_trace(go.Scatter(x=obs["cycle"], y=obs["predicted_rul"], mode="lines", line=dict(color=ui.ACCENT, width=2), showlegend=False), row=rows, col=1)
    fig.add_hline(y=rul_thr, line_dash="dot", line_color=ui.STATUS["Watch"], row=rows, col=1)
    for a in rp.alerts:
        fig.add_vline(x=a["cycle"], line_dash="dot", line_color=ui.SEVERITY.get(a["severity"], ui.SLATE))
    fig.update_layout(height=150 * rows + 60, margin=dict(t=30, b=20))
    fig.update_annotations(font_size=10)
    st.plotly_chart(fig, use_container_width=True, key=f"live_{done}")
    if rp.alerts:
        st.markdown("**Warnings so far**")
        df = pd.DataFrame(rp.alerts)[["cycle", "alert_type", "severity", "anomaly_score", "predicted_rul", "abnormal_sensors", "message"]].rename(columns={"cycle": "Flight", "alert_type": "Type", "severity": "Severity", "anomaly_score": "Warning score",
                         "predicted_rul": "Flights left", "abnormal_sensors": "Unusual sensors", "message": "What happened",
                         "alert_id": "Warning ID"})
        st.dataframe(df.iloc[::-1], hide_index=True, use_container_width=True)


live_panel()
