"""Models: grouped splits, inference, anomaly detection, alerts, replay parity and reported metrics."""
from __future__ import annotations

import numpy as np
import pytest
from sklearn.model_selection import GroupKFold

from core import config
from database import db
from models.alerts import AlertEngine, AlertSettings
from models.rul import cross_validate, evaluate_on_test
from models.training import load_metrics, load_models
from pipelines import features
from pipelines.process import load_feature_spec
from pipelines.replay import TelemetryReplay


@pytest.fixture(scope="module")
def train_df(built_db):
    return db.query("SELECT * FROM features_train ORDER BY engine_id, cycle")


@pytest.fixture(scope="module")
def test_df(built_db):
    df = db.query("SELECT * FROM features_test ORDER BY engine_id, cycle")
    if "rul" not in df.columns:
        df = features.add_test_rul(df, db.query("SELECT * FROM test_rul_truth"))
    return df


def test_group_kfold_keeps_engines_separate(train_df):
    groups = train_df["engine_id"].to_numpy()
    seen_val = set()
    for fit_idx, val_idx in GroupKFold(n_splits=config.N_SPLITS).split(train_df, groups=groups):
        fit_e, val_e = set(groups[fit_idx]), set(groups[val_idx])
        assert not fit_e & val_e
        seen_val |= val_e
    assert seen_val == set(groups)  # every engine validated exactly once


def test_cross_validate_runs_on_engine_subset(train_df):
    sub = train_df[train_df.engine_id <= 15]
    spec = load_feature_spec()
    res, oof = cross_validate(sub, spec["feature_columns"][:12])
    assert set(res) == {"linear_regression", "random_forest", "hist_gradient_boosting"}
    for r in res.values():
        assert np.isfinite(r["cv_rmse_mean"]) and r["folds"] == config.N_SPLITS


def test_model_selected_by_cv_not_test_set():
    """Selection uses grouped CV on training engines only; the test set is evaluated afterwards."""
    m = load_metrics()
    best_cv = min(m["cv"], key=lambda k: m["cv"][k]["cv_rmse_mean"])
    assert m["selected_model"] == best_cv
    assert "GroupKFold" in m["selection_metric"]
    cal = m["anomaly"]["calibration"]
    assert cal["fit_engines"] + cal["calibration_engines"] == 100  # IF fit/calibrated on training engines only


def test_rul_inference_outputs(test_df):
    _, rul = load_models()
    last = test_df.sort_values("cycle").groupby("engine_id").tail(1)
    pi = rul.predict_with_interval(last)
    assert len(pi) == 100
    assert np.isfinite(pi.to_numpy(dtype=float)).all()
    assert (pi["rul_lower"] <= pi["predicted_rul"]).all() and (pi["predicted_rul"] <= pi["rul_upper"]).all()
    assert (pi["predicted_rul"] >= 0).all()


def test_reported_test_metrics_are_reproducible(test_df):
    """Figures shown in the dashboard/README must match a fresh evaluation."""
    m = load_metrics()
    sel = m["selected_model"]
    _, rul = load_models()
    fresh, ev = evaluate_on_test(rul, test_df)
    assert fresh["last_cycle_rmse"] == pytest.approx(m["test"][sel]["last_cycle_rmse"], abs=1e-6)
    assert fresh["last_cycle_mae"] == pytest.approx(m["test"][sel]["last_cycle_mae"], abs=1e-6)
    assert len(ev) == 100


def test_anomaly_detector_separates_healthy_and_degraded(train_df):
    det, _ = load_models()
    early = train_df[train_df.cycle.between(10, 40)]
    late = train_df[train_df["rul"] <= 10]
    fr_early = det.score(early)["anomaly_flag"].mean()
    fr_late = det.score(late)["anomaly_flag"].mean()
    assert fr_early < 0.05
    assert fr_late > 0.8


def test_anomaly_scores_have_explanations(test_df):
    det, _ = load_models()
    row = test_df.iloc[[-1]]
    sc = det.score(row)
    for col in ("anomaly_score", "anomaly_threshold", "anomaly_flag", "n_abnormal_sensors"):
        assert col in sc.columns
    exp = det.explain(row.iloc[0])
    assert exp and all("sensor" in e for e in exp)


def test_alert_engine_requires_persistence():
    eng = AlertEngine(AlertSettings(persistence_cycles=3))
    base = {"engine_id": 1, "anomaly_threshold": 0.5, "predicted_rul": 100, "n_abnormal_sensors": 2}
    fired = []
    for c, s in enumerate([0.6, 0.6, 0.4, 0.6, 0.6, 0.6, 0.7], start=1):
        fired += eng.update({**base, "cycle": c, "anomaly_score": s})
    anomaly = [a for a in fired if a["alert_type"] == "ANOMALY"]
    assert len(anomaly) == 1 and anomaly[0]["cycle"] == 6  # interrupted run at cycle 3 resets the count


def test_replay_matches_batch_scoring(demo_engine, built_db):
    det, rul = load_models()
    spec = load_feature_spec()
    raw = db.query("SELECT * FROM raw_test WHERE engine_id = ? ORDER BY cycle", [demo_engine])
    rp = TelemetryReplay(raw=raw, sensors=spec["informative_sensors"], detector=det, rul_model=rul)
    first = rp.run_until_alert()
    rp.step(rp.total_cycles(demo_engine))
    obs = rp.observations_frame().set_index("cycle")
    batch = db.query("SELECT * FROM engine_scores WHERE engine_id = ? ORDER BY cycle", [demo_engine]).set_index("cycle")
    assert len(obs) == len(batch) == len(raw)
    np.testing.assert_allclose(obs["predicted_rul"], batch["predicted_rul"], atol=1e-9)
    np.testing.assert_allclose(obs["anomaly_score"], batch["anomaly_score"], atol=1e-9)
    batch_alerts = db.query("SELECT * FROM alerts WHERE engine_id = ? AND alert_type = 'ANOMALY' ORDER BY cycle", [demo_engine])
    assert first is not None and first["cycle"] == int(batch_alerts["cycle"].iloc[0])
