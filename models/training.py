"""Train, select, evaluate and save both models. Run via ``python scripts/train_models.py``."""
from __future__ import annotations

import json
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd

from core import config
from database import db
from models.anomaly import AnomalyDetector
from models.rul import RULModel, _interval_bins, candidate_models, cross_validate, evaluate_on_test
from pipelines.logging_utils import get_logger
from pipelines.process import load_feature_spec

log = get_logger(__name__)


def _anomaly_evaluation(det: AnomalyDetector, df: pd.DataFrame, label: str) -> dict:
    """Flag rates by true-RUL band (measured). Healthy band ~ false-alarm proxy."""
    sc = det.score(df)
    sc["rul"] = df["rul"].to_numpy()
    bands = {"rul>125": sc["rul"] > 125, "50<rul<=125": (sc["rul"] > 50) & (sc["rul"] <= 125),
             "20<rul<=50": (sc["rul"] > 20) & (sc["rul"] <= 50), "rul<=20": sc["rul"] <= 20}
    out = {}
    for k, m in bands.items():
        if m.sum():
            out[k] = {"rows": int(m.sum()), "if_flag_rate": float(sc.loc[m, "if_flag"].mean()),
                      "anomaly_flag_rate": float(sc.loc[m, "anomaly_flag"].mean())}
    return {"dataset": label, "bands": out}


def train_all() -> dict:
    spec = load_feature_spec()
    sensors, feats = spec["informative_sensors"], spec["feature_columns"]
    train = db.query("SELECT * FROM features_train ORDER BY engine_id, cycle")
    test = db.query("SELECT * FROM features_test ORDER BY engine_id, cycle")

    # ---------------- Model A
    det = AnomalyDetector(sensors=sensors).fit(train)
    held_out_ids = det.calibration["calibration_engine_ids"]
    anomaly_eval = {
        "threshold": det.threshold,
        "calibration": det.calibration,
        "train_heldout_engines": _anomaly_evaluation(det, train[train["engine_id"].isin(held_out_ids)], "train (calibration engines)"),
        "test": _anomaly_evaluation(det, test, "official test set (truncated trajectories)"),
    }
    log.info("Anomaly threshold %.4f; eval %s", det.threshold, anomaly_eval["test"])

    # ---------------- Model B
    cv, oof = cross_validate(train, feats)
    best = min(cv, key=lambda k: cv[k]["cv_rmse_mean"])
    log.info("CV results: %s -> selected %s", {k: round(v["cv_rmse_mean"], 2) for k, v in cv.items()}, best)
    resid = train["rul_capped"].to_numpy() - oof[best]
    bins = _interval_bins(oof[best], resid, 0.8)

    test_results, eval_frames = {}, {}
    for name in cv:
        est = candidate_models()[name].fit(train[feats], train["rul_capped"])
        name_oof = oof[name]
        m = RULModel(name=name, estimator=est, features=feats,
                     interval_bins=_interval_bins(name_oof, train["rul_capped"].to_numpy() - name_oof, 0.8))
        test_results[name], eval_frames[name] = evaluate_on_test(m, test)
        if name == best:
            final = m
    log.info("Test (last cycle) RMSE: %s", {k: round(v["last_cycle_rmse"], 2) for k, v in test_results.items()})

    config.ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(det, config.ARTIFACT_DIR / "anomaly_detector.joblib", compress=3)
    joblib.dump(final, config.ARTIFACT_DIR / "rul_model.joblib", compress=3)
    metrics = {
        "trained_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": config.DATASET_ID,
        "rul_cap": config.RUL_CAP,
        "selection_metric": "GroupKFold (by engine) validation RMSE on training engines",
        "selected_model": best,
        "cv": cv,
        "test": test_results,
        "test_note": "Official test set used once for final evaluation; non-selected models shown for transparency only.",
        "interval_bins": bins,
        "anomaly": anomaly_eval,
        "n_features": len(feats),
        "sensors": sensors,
    }
    (config.ARTIFACT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    ev = eval_frames[best].copy()
    ev["model"] = best
    db.write_table("rul_test_evaluation", ev)
    return metrics


def load_models() -> tuple[AnomalyDetector, RULModel]:
    return (joblib.load(config.ARTIFACT_DIR / "anomaly_detector.joblib"),
            joblib.load(config.ARTIFACT_DIR / "rul_model.joblib"))


def load_metrics() -> dict:
    return json.loads((config.ARTIFACT_DIR / "metrics.json").read_text())


if __name__ == "__main__":
    m = train_all()
    print(json.dumps({k: m[k] for k in ("selected_model", "cv")}, indent=2))
    print(json.dumps({k: {kk: round(vv, 3) for kk, vv in v.items() if isinstance(vv, float)} for k, v in m["test"].items()}, indent=2))
    print(np.round(m["anomaly"]["threshold"], 4))
