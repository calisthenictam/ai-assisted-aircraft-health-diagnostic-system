"""Page 2 - Aircraft Health: individual aircraft and engine profiles."""
from __future__ import annotations

import streamlit as st

from core import charts, config, data, ui

ui.setup("Aircraft Health", "Engine condition over time")
data.ready()

status = data.engine_status()
aircraft_ids = sorted(status["aircraft_id"].unique(), key=lambda a: int(a.split("-")[-1]))
default_ac = st.session_state.get("selected_aircraft", config.DEMO_AIRCRAFT)
ac = st.selectbox("Aircraft", aircraft_ids, index=aircraft_ids.index(default_ac) if default_ac in aircraft_ids else 0)
st.session_state["selected_aircraft"] = ac
meta = data.q("SELECT * FROM aircraft WHERE aircraft_id = ?", (ac,)).iloc[0]
st.caption(f"{meta['aircraft_type']} · {meta['operator']} · {meta['home_base']}")

engines = status[status["aircraft_id"] == ac].sort_values("position")
cols = st.columns(len(engines))
for col, (_, e) in zip(cols, engines.iterrows()):
    with col:
        st.markdown(f"**Engine {e['position']}** · {e['engine_serial']} " + ui.pill(e["health_category"], ui.STATUS[e["health_category"]]),
                    unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        c1.metric("Flights so far", int(e["current_cycle"]))
        c2.metric("Flights left (estimate)", f"{e['predicted_rul']:.0f}", help=f"Most likely between {e['rul_lower']:.0f} and {e['rul_upper']:.0f} flights (80% range)")
        c3.metric("Warning score", f"{e['anomaly_score']:.3f}", delta=f"{e['anomaly_score'] - e['anomaly_threshold']:+.3f} vs line",
                  delta_color="inverse")
        st.caption(f"Unusual sensors: {e['abnormal_sensors'] or 'none'}")

ui.section("Pick an engine")
engine_key = ui.engine_choice_key("health", ac, 2 if ac == config.DEMO_AIRCRAFT else 1)
pos = st.radio("Show details for", engines["position"].tolist(), horizontal=True,
               format_func=lambda p: f"Engine {p}", key=engine_key)
ui.aircraft_chart("health", ac, meta["aircraft_type"], engines, pos)
eng = engines[engines["position"] == pos].iloc[0]
eid = int(eng["engine_id"])
raw = data.q("SELECT * FROM raw_test WHERE engine_id = ? ORDER BY cycle", (eid,))
scores = data.q("SELECT * FROM engine_scores WHERE engine_id = ? ORDER BY cycle", (eid,))
alerts = data.q("SELECT * FROM alerts WHERE engine_id = ? ORDER BY cycle", (eid,))
det, _ = data.models()
sensors = data.feature_spec()["informative_sensors"]

t1, t2, t3, t4 = st.tabs(["Sensor readings", "Warning score", "Flights left", "Warnings & reports"])
with t1:
    default = [s for s in ["s3", "s4", "s11", "s9"] if s in sensors]
    chosen = st.multiselect("Sensors", sensors, default=default, format_func=config.sensor_label)
    if chosen:
        st.plotly_chart(charts.sensor_history(raw, chosen, det, height=190), use_container_width=True)
        st.caption("Light blue: each flight · Dark blue: 5-flight average · Shaded band: healthy range (±3 SD) · "
                   "Dotted line: healthy average")
with t2:
    st.plotly_chart(charts.anomaly_trend(scores, float(scores["anomaly_threshold"].iloc[0]), alerts), use_container_width=True)
    st.caption("Above the red line = behaving differently from a healthy engine")
with t3:
    show_truth = st.checkbox("Also show NASA's true answer (the model never sees this)", value=False)
    truth = data.q("SELECT cycle, rul FROM features_test WHERE engine_id = ? ORDER BY cycle", (eid,))["rul"] if show_truth else None
    st.plotly_chart(charts.rul_trend(scores, truth), use_container_width=True)
with t4:
    st.markdown("**Warnings raised**")
    if alerts.empty:
        st.info("No warnings.")
    else:
        st.dataframe(alerts[["alert_id", "cycle", "alert_type", "severity", "anomaly_score", "predicted_rul", "abnormal_sensors", "message"]].rename(columns={"cycle": "Flight", "alert_type": "Type", "severity": "Severity", "anomaly_score": "Warning score",
                         "predicted_rul": "Flights left", "abnormal_sensors": "Unusual sensors", "message": "What happened",
                         "alert_id": "Warning ID"}),
                     hide_index=True, use_container_width=True)
    st.markdown("**Investigation reports**")
    from reports.generator import list_reports

    reps = list_reports()
    reps = reps[reps["aircraft_id"] == ac] if not reps.empty else reps
    if reps.empty:
        st.info("No reports yet.")
    else:
        st.dataframe(reps[["report_id", "generated_utc", "engine_position", "cycle", "priority", "evidence_confidence", "review_status"]],
                     hide_index=True, use_container_width=True)
    if st.button("Investigate this engine in the Diagnostic Centre", type="primary"):
        st.session_state["investigate"] = {"engine_id": eid, "cycle": None}
        st.switch_page("pages/3_Diagnostic_Centre.py")
