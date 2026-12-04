"""Page 4 - Predictive Maintenance: RUL ranking and measured model evaluation."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core import charts, config, data, ui

ui.setup("Predictive Maintenance", "Remaining-life estimates and model accuracy")
data.ready()

m = data.metrics()
sel = m["selected_model"]
status = data.engine_status()
ev = data.q("SELECT * FROM rul_test_evaluation ORDER BY engine_id")

c = st.columns(4)
with c[0]:
    ui.card("Model used", sel.replace("_", " ").title(), "picked because it scored best in training")
with c[1]:
    ui.card("Typical error", f"±{m['test'][sel]['last_cycle_rmse']:.0f} flights", "on 100 engines it never saw")
with c[2]:
    ui.card("Average miss", f"{m['test'][sel]['last_cycle_mae']:.0f} flights", "same test engines")
with c[3]:
    ui.card("Range was right", f"{m['test'][sel]['interval_coverage_last_cycle_capped']:.0%}",
            "of the time (target: 80%)")

st.write("")
t1, t2, t3, t4 = st.tabs(["Engines by flights left", "Model details", "Predicted vs real", "Warning accuracy"])
with t1:
    n = st.slider("How many engines to show (fewest flights left first)", 10, len(status), 25)
    rank = status.sort_values("predicted_rul").head(n).copy()
    rank["engine"] = rank["aircraft_id"] + " E" + rank["position"].astype(str)
    fig = go.Figure(go.Bar(
        x=rank["predicted_rul"], y=rank["engine"], orientation="h",
        marker_color=[ui.STATUS[cat] for cat in rank["health_category"]],
        error_x=dict(type="data", symmetric=False, array=rank["rul_upper"] - rank["predicted_rul"],
                     arrayminus=rank["predicted_rul"] - rank["rul_lower"], color=ui.SLATE, thickness=1),
        text=rank["predicted_rul"].round(0).astype(int), textposition="outside"))
    fig.add_vline(x=config.RUL_REVIEW_THRESHOLD, line_dash="dash", line_color=ui.STATUS["Watch"], annotation_text="planning threshold")
    fig.update_layout(height=max(380, 22 * n), yaxis=dict(autorange="reversed"), xaxis_title="Predicted RUL (cycles) with 80% interval")
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Whiskers show the 80% range")

with t2:
    rows = []
    for name in m["cv"]:
        rows.append({"model": name.replace("_", " "), "selected": name == sel,
                     "CV RMSE": m["cv"][name]["cv_rmse_mean"], "CV RMSE SD": m["cv"][name]["cv_rmse_std"],
                     "CV MAE": m["cv"][name]["cv_mae_mean"],
                     "Test RMSE (last cycle)": m["test"][name]["last_cycle_rmse"],
                     "Test MAE (last cycle)": m["test"][name]["last_cycle_mae"],
                     "Test RMSE vs capped truth": m["test"][name]["last_cycle_rmse_vs_capped_truth"],
                     "PHM08 score": m["test"][name]["last_cycle_phm08_score"],
                     "Test RMSE all rows (capped)": m["test"][name]["all_rows_rmse_vs_capped_truth"]})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True,
                 column_config={k: st.column_config.NumberColumn(k, format="%.2f") for k in rows[0] if k not in ("model", "selected")})
    st.markdown(
        f"""
- **Selection:** {m['selection_metric']} ({m['cv'][sel]['folds']} folds; engines never shared between fit and validation folds).
- **Target:** RUL capped at {m['rul_cap']} cycles (piecewise-linear degradation assumption).
- **Final evaluation:** official FD001 test set, scored once; true RUL values are used only to compute errors.
- **Features:** {m['n_features']} trailing-window features from {len(m['sensors'])} informative sensors (no future observations).
- {m['test_note']}
        """
    )
    b = pd.DataFrame(m["interval_bins"])
    b["band"] = b.apply(lambda r: f"{r['low']:.0f}-{'∞' if r['high'] > 1e9 else int(r['high'])}", axis=1)
    st.markdown("**Prediction uncertainty by band**")
    st.dataframe(b[["band", "q_low", "q_high", "n"]].rename(columns={"band": "Predicted RUL band", "q_low": "Lower offset",
                 "q_high": "Upper offset", "n": "OOF rows"}), hide_index=True)

with t3:
    fig = px.scatter(ev, x="true_rul", y="predicted_rul", hover_data=["engine_id", "last_cycle"],
                     labels={"true_rul": "True RUL (cycles)", "predicted_rul": "Predicted RUL (cycles)"})
    fig.add_trace(go.Scatter(x=[0, ev["true_rul"].max()], y=[0, ev["true_rul"].max()], mode="lines",
                             name="perfect prediction", line=dict(color=ui.SLATE, dash="dash")))
    fig.add_hline(y=config.RUL_CAP, line_dash="dot", line_color=ui.SLATE_LIGHT, annotation_text="training cap")
    fig.update_layout(height=430)
    a, bcol = st.columns([1.3, 1])
    a.plotly_chart(fig, use_container_width=True)
    err = px.histogram(ev, x="error", nbins=25, labels={"error": "Prediction error (predicted - true), cycles"})
    err.update_layout(height=430)
    bcol.plotly_chart(err, use_container_width=True)
    st.caption("Each dot is a test engine; the diagonal is a perfect prediction")
    st.markdown("**Prediction over time**")
    status["label"] = status.apply(data.engine_label, axis=1)
    pick = st.selectbox("Engine", status["engine_id"], format_func=lambda i: status.set_index("engine_id")["label"][i])
    sc = data.q("SELECT * FROM engine_scores WHERE engine_id = ? ORDER BY cycle", (int(pick),))
    truth = data.q("SELECT rul FROM features_test WHERE engine_id = ? ORDER BY cycle", (int(pick),))["rul"]
    st.plotly_chart(charts.rul_trend(sc, truth), use_container_width=True)

with t4:
    an = m["anomaly"]
    st.markdown(f"Threshold **{an['threshold']:.4f}** = {an['calibration']['threshold_quantile']:.1%} quantile of scores on early-life "
                f"cycles of {an['calibration']['calibration_engines']} training engines held out from fitting "
                f"(forest fitted on {an['calibration']['fit_engines']} engines).")
    rows = []
    for k in ("train_heldout_engines", "test"):
        for band, v in an[k]["bands"].items():
            rows.append({"dataset": an[k]["dataset"], "true RUL band": band, "rows": v["rows"],
                         "Isolation Forest flag rate": v["if_flag_rate"], "combined anomaly flag rate": v["anomaly_flag_rate"]})
    df = pd.DataFrame(rows)
    st.dataframe(df, hide_index=True, use_container_width=True,
                 column_config={c: st.column_config.NumberColumn(c, format="%.3f") for c in ("Isolation Forest flag rate", "combined anomaly flag rate")})
    fig = px.bar(df, x="true RUL band", y="combined anomaly flag rate", color="dataset", barmode="group")
    fig.update_layout(height=340, yaxis_tickformat=".0%")
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Warning rate by true remaining life; above 125 flights it is the false-alarm rate")
