"""Page 1 - Fleet Overview."""
from __future__ import annotations

import plotly.express as px
import streamlit as st

from core import config, data, ui

ui.setup("Fleet Overview", "Status of every aircraft and engine")
data.ready()

status = data.engine_status()
alerts = data.q("SELECT * FROM alerts")
open_anomaly = alerts[(alerts["alert_type"] == "ANOMALY") & alerts["engine_id"].isin(status.loc[status["active_anomaly"], "engine_id"])]
low_rul_ids = status.loc[status["predicted_rul"] < config.RUL_REVIEW_THRESHOLD, "engine_id"]
open_rul = alerts[(alerts["alert_type"] == "RUL_LOW") & alerts["engine_id"].isin(low_rul_ids)]
active_alerts = len(open_anomaly.groupby("engine_id").tail(1)) + len(open_rul)

c = st.columns(5)
with c[0]:
    ui.card("Aircraft", status["aircraft_id"].nunique(), "fictional fleet")
with c[1]:
    ui.card("Engines", len(status), "simulated by NASA")
with c[2]:
    ui.card("Open warnings", active_alerts, f"{len(alerts)} raised in total")
with c[3]:
    ui.card("Need review", int((status["health_category"] == "Review").sum()), "engines")
with c[4]:
    ui.card("Average life left", f"{status['predicted_rul'].mean():.0f}", "flights (estimate)")

st.write("")
a, b = st.columns([1, 1.4])
with a:
    ui.section("Fleet health")
    dist = status["health_category"].value_counts().reindex(["Normal", "Watch", "Review"]).fillna(0).reset_index()
    dist.columns = ["category", "engines"]
    fig = px.bar(dist, x="category", y="engines", color="category", color_discrete_map=ui.STATUS, text="engines")
    fig.update_layout(showlegend=False, height=330, xaxis_title=None, yaxis_title="Engines")
    st.plotly_chart(fig, use_container_width=True)
    st.caption(f"Review: persistent warning or < {config.RUL_REVIEW_THRESHOLD} flights left · "
               f"Watch: < {2 * config.RUL_REVIEW_THRESHOLD} flights left or a recent warning")
with b:
    ui.section("Warning score vs life left")
    fig = px.scatter(status, x="predicted_rul", y="anomaly_score", color="health_category",
                     color_discrete_map=ui.STATUS, hover_data=["aircraft_id", "position", "engine_id", "n_abnormal_sensors"],
                     labels={"predicted_rul": "Flights left (estimate)", "anomaly_score": "Warning score",
                             "health_category": "Status", "aircraft_id": "Aircraft"})
    fig.add_hline(y=float(status["anomaly_threshold"].iloc[0]), line_dash="dash", line_color=ui.SLATE,
                  annotation_text="warning line")
    fig.update_layout(height=330)
    st.plotly_chart(fig, use_container_width=True)

ui.section("All engines")
f1, f2, f3 = st.columns([2, 2, 1])
search = f1.text_input("Search", placeholder="Aircraft (B787-23), aircraft type (787) or engine serial")
cats = f2.multiselect("Status", ["Review", "Watch", "Normal"], default=["Review", "Watch", "Normal"])
only_alerts = f3.checkbox("Only engines with warnings")
view = status[status["health_category"].isin(cats)].copy()
if search:
    s = search.strip().lower()
    view = view[view["aircraft_id"].str.lower().str.contains(s) | view["engine_serial"].str.lower().str.contains(s)
                | (view["engine_id"].astype(str) == s)]
if only_alerts:
    view = view[view["alert_count"] > 0]
view["aircraft_type"] = view["aircraft_id"].map(lambda a: config.aircraft_type_name(int(a.split("-")[-1])))
view = view.sort_values(["health_category", "predicted_rul"], key=lambda x: x.map({"Review": 0, "Watch": 1, "Normal": 2}) if x.name == "health_category" else x)
st.dataframe(
    view[["aircraft_id", "aircraft_type", "position", "health_category", "predicted_rul", "rul_lower", "rul_upper",
          "anomaly_score", "abnormal_sensors", "alert_count", "current_cycle", "engine_serial", "engine_id"]],
    use_container_width=True, hide_index=True, height=420,
    column_config={
        "aircraft_id": "Aircraft", "aircraft_type": "Type", "position": "Engine", "health_category": "Status",
        "predicted_rul": st.column_config.ProgressColumn("Flights left", min_value=0, max_value=float(config.RUL_CAP), format="%.0f"),
        "rul_lower": st.column_config.NumberColumn("At least", format="%.0f", help="80% range: low end"),
        "rul_upper": st.column_config.NumberColumn("At most", format="%.0f", help="80% range: high end"),
        "anomaly_score": st.column_config.NumberColumn("Warning score", format="%.3f"),
        "abnormal_sensors": "Unusual sensors", "alert_count": "Warnings", "current_cycle": "Flights so far",
        "engine_serial": "Engine serial", "engine_id": "NASA engine no.",
    },
)
st.caption(f"{len(view)} engines")
