"""Model A: anomaly detection (Isolation Forest + statistical baseline).

Healthy baseline = early-life observations (cycle <= BASELINE_CYCLES) of the
TRAINING engines. The dataset documentation states every engine starts in normal
operation, so early cycles are the most defensible "normal" reference.

* the scaler and the per-sensor baseline statistics are fitted on baseline rows of
  80% of training engines;
* the Isolation Forest is fitted on the same rows;
* the alert threshold is calibrated on baseline rows of the remaining 20% of
  training engines (unseen by the forest), so its false-alarm rate is measured
  out-of-sample.

An anomaly means "unusual relative to the healthy baseline". It is not proof of a
specific mechanical failure.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import GroupShuffleSplit

from core import config


def smooth_col(sensor: str) -> str:
    return f"{sensor}_mean{config.ROLL_WINDOWS[0]}"


@dataclass
class AnomalyDetector:
    sensors: list[str]
    baseline_mean: dict = field(default_factory=dict)
    baseline_std: dict = field(default_factory=dict)
    threshold: float = 0.0
    threshold_quantile: float = 0.995
    forest: IsolationForest | None = None
    calibration: dict = field(default_factory=dict)

    # ------------------------------------------------------------------ fit
    def fit(self, train_features: pd.DataFrame) -> "AnomalyDetector":
        base = train_features[(train_features["cycle"] <= config.BASELINE_CYCLES) & (train_features["cycle"] >= config.ROLL_WINDOWS[0])]
        splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=config.RANDOM_STATE)
        fit_idx, cal_idx = next(splitter.split(base, groups=base["engine_id"]))
        fit_rows, cal_rows = base.iloc[fit_idx], base.iloc[cal_idx]
        cols = [smooth_col(s) for s in self.sensors]
        self.baseline_mean = fit_rows[cols].mean().to_dict()
        self.baseline_std = fit_rows[cols].std(ddof=0).replace(0, 1e-9).to_dict()
        self.forest = IsolationForest(n_estimators=200, random_state=config.RANDOM_STATE, n_jobs=-1)
        self.forest.fit(self._z(fit_rows))
        cal_scores = self._raw_scores(cal_rows)
        self.threshold = float(np.quantile(cal_scores, self.threshold_quantile))
        self.calibration = {
            "fit_engines": int(fit_rows["engine_id"].nunique()),
            "calibration_engines": int(cal_rows["engine_id"].nunique()),
            "fit_rows": int(len(fit_rows)),
            "calibration_rows": int(len(cal_rows)),
            "calibration_engine_ids": sorted(int(e) for e in cal_rows["engine_id"].unique()),
            "threshold_quantile": self.threshold_quantile,
        }
        return self

    # --------------------------------------------------------------- score
    def _z(self, df: pd.DataFrame) -> np.ndarray:
        cols = [smooth_col(s) for s in self.sensors]
        mu = np.array([self.baseline_mean[c] for c in cols])
        sd = np.array([self.baseline_std[c] for c in cols])
        return (df[cols].to_numpy(dtype=float) - mu) / sd

    def _raw_scores(self, df: pd.DataFrame) -> np.ndarray:
        return -self.forest.score_samples(self._z(df))

    def score(self, df: pd.DataFrame, z_threshold: float = config.Z_THRESHOLD,
              min_sensors: int = config.MIN_ABNORMAL_SENSORS) -> pd.DataFrame:
        """Score rows; returns engine_id, cycle, scores, flags and per-sensor z-values."""
        if df.empty:
            return pd.DataFrame()
        z = self._z(df)
        raw = self._raw_scores(df)
        absz = np.abs(z)
        abnormal_mask = absz > z_threshold
        out = pd.DataFrame({"engine_id": df["engine_id"].to_numpy(), "cycle": df["cycle"].to_numpy()})
        out["anomaly_score"] = raw
        out["anomaly_threshold"] = self.threshold
        out["if_flag"] = raw > self.threshold
        out["n_abnormal_sensors"] = abnormal_mask.sum(axis=1)
        out["max_abs_z"] = absz.max(axis=1)
        out["stat_flag"] = out["n_abnormal_sensors"] >= min_sensors
        out["anomaly_flag"] = out["if_flag"] | out["stat_flag"]
        names = np.array(self.sensors)
        out["abnormal_sensors"] = [",".join(names[m][np.argsort(-a[m])]) for m, a in zip(abnormal_mask, absz)]
        for i, s in enumerate(self.sensors):
            out[f"z_{s}"] = z[:, i]
        return out

    def explain(self, row: pd.Series, top: int = 6) -> list[dict]:
        """Per-sensor deviation from baseline for one scored+featurised row."""
        items = []
        for s in self.sensors:
            c = smooth_col(s)
            zval = float(row[f"z_{s}"]) if f"z_{s}" in row else float((row[c] - self.baseline_mean[c]) / self.baseline_std[c])
            items.append({
                "sensor": s,
                "label": config.sensor_label(s),
                "value": float(row[s]) if s in row else None,
                "smoothed_value": float(row[c]) if c in row else None,
                "baseline_mean": float(self.baseline_mean[c]),
                "baseline_std": float(self.baseline_std[c]),
                "z": zval,
                "direction": "above" if zval > 0 else "below",
            })
        return sorted(items, key=lambda d: -abs(d["z"]))[:top]
