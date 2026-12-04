"""Score the monitored (simulated) fleet with saved models and derive alerts/status."""
from __future__ import annotations

import pandas as pd

from core import config
from database import db
from models.alerts import AlertEngine, AlertSettings
from models.rul import evaluate_on_test
from models.training import load_models
from pipelines.logging_utils import get_logger

log = get_logger(__name__)


def score_frame(features: pd.DataFrame, det, rul_model) -> pd.DataFrame:
    sc = det.score(features)
    pi = rul_model.predict_with_interval(features)
    sc["predicted_rul"] = pi["predicted_rul"].to_numpy()
    sc["rul_lower"] = pi["rul_lower"].to_numpy()
    sc["rul_upper"] = pi["rul_upper"].to_numpy()
    return sc


def derive_alerts(scored: pd.DataFrame, settings: AlertSettings | None = None) -> pd.DataFrame:
    eng = AlertEngine(settings or AlertSettings())
    rows = []
    for rec in scored.sort_values(["engine_id", "cycle"]).to_dict("records"):
        rows.extend(eng.update(rec))
    df = pd.DataFrame(rows)
    if not df.empty:
        df.insert(0, "alert_id", [f"ALT-{r.engine_id:03d}-{r.cycle:03d}-{r.alert_type[:3]}" for r in df.itertuples()])
    return df


def health_category(row) -> str:
    if row["predicted_rul"] < config.RUL_REVIEW_THRESHOLD or row["active_anomaly"]:
        return "Review"
    if row["predicted_rul"] < 2 * config.RUL_REVIEW_THRESHOLD or row["recent_anomaly_rate"] > 0:
        return "Watch"
    return "Normal"


def run() -> dict:
    det, rul_model = load_models()
    test = db.query("SELECT * FROM features_test ORDER BY engine_id, cycle")
    scored = score_frame(test, det, rul_model)
    alerts = derive_alerts(scored)
    engines = db.query("SELECT * FROM engines")
    if not alerts.empty:
        alerts = alerts.merge(engines[["engine_id", "aircraft_id"]], on="engine_id", how="left")

    # latest status per engine (= last observed cycle of each truncated test trajectory)
    last = scored.groupby("engine_id").tail(1).copy()
    recent = scored.groupby("engine_id").tail(config.PERSISTENCE_CYCLES)
    last["active_anomaly"] = last["engine_id"].map(recent.groupby("engine_id")["anomaly_flag"].all())
    recent10 = scored.groupby("engine_id").tail(10)
    last["recent_anomaly_rate"] = last["engine_id"].map(recent10.groupby("engine_id")["anomaly_flag"].mean())
    last["health_category"] = last.apply(health_category, axis=1)
    status = last.merge(engines, on="engine_id", how="left")
    keep = ["engine_id", "aircraft_id", "position", "engine_serial", "measurement_source", "cycle",
            "anomaly_score", "anomaly_threshold", "anomaly_flag", "n_abnormal_sensors", "abnormal_sensors",
            "max_abs_z", "predicted_rul", "rul_lower", "rul_upper", "active_anomaly",
            "recent_anomaly_rate", "health_category"]
    status = status[keep].rename(columns={"cycle": "current_cycle"})
    if not alerts.empty:
        n_alerts = alerts.groupby("engine_id").size()
        status["alert_count"] = status["engine_id"].map(n_alerts).fillna(0).astype(int)
    else:
        status["alert_count"] = 0

    db.write_table("engine_scores", scored)
    db.write_table("alerts", alerts if not alerts.empty else pd.DataFrame(columns=["alert_id", "engine_id"]))
    db.write_table("engine_status", status)
    # held-out evaluation table for the dashboard, recomputed from the saved model so a fresh
    # deployment that only ships artifacts (no retraining) still has it
    _, ev = evaluate_on_test(rul_model, test)
    ev["model"] = rul_model.name
    db.write_table("rul_test_evaluation", ev)
    summary = status["health_category"].value_counts().to_dict()
    log.info("Scored %d rows; %d alerts; status %s", len(scored), len(alerts), summary)
    return {"alerts": len(alerts), "status": summary}


if __name__ == "__main__":
    print(run())
