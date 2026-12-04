"""Model B: Remaining Useful Life regression.

* Candidates: Linear Regression (baseline), Random Forest, Histogram Gradient Boosting.
* Selection: GroupKFold by engine on the TRAINING set only (no engine appears in
  both a fit fold and its validation fold).
* Final evaluation: the official FD001 test set, scored once with the selected model.
  True test RUL is only used to compute errors; it is never a model input.
* Uncertainty: an 80% interval from out-of-fold residual quantiles, binned by
  predicted RUL. Its coverage on the test set is measured and reported, not assumed.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from core import config


def candidate_models() -> dict:
    return {
        "linear_regression": make_pipeline(StandardScaler(), LinearRegression()),
        "random_forest": RandomForestRegressor(
            n_estimators=120, max_depth=12, min_samples_leaf=8, max_features=0.4,
            n_jobs=-1, random_state=config.RANDOM_STATE),
        "hist_gradient_boosting": HistGradientBoostingRegressor(
            max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40,
            l2_regularization=1.0, random_state=config.RANDOM_STATE),
    }


def rmse(y, p) -> float:
    return float(np.sqrt(mean_squared_error(y, p)))


def phm08_score(y_true, y_pred) -> float:
    """Asymmetric PHM08 challenge score (late predictions penalised more). Lower is better."""
    d = np.asarray(y_pred, float) - np.asarray(y_true, float)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)))


@dataclass
class RULModel:
    name: str
    estimator: object
    features: list[str]
    interval_bins: list[dict] = field(default_factory=list)
    interval_level: float = 0.8

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return np.clip(self.estimator.predict(df[self.features]), 0, None)

    def predict_with_interval(self, df: pd.DataFrame) -> pd.DataFrame:
        p = self.predict(df)
        lo, hi = np.empty_like(p), np.empty_like(p)
        for i, v in enumerate(p):
            b = self._bin(v)
            lo[i] = max(0.0, v + b["q_low"])
            hi[i] = v + b["q_high"]
        return pd.DataFrame({"predicted_rul": p, "rul_lower": lo, "rul_upper": hi}, index=df.index)

    def _bin(self, v: float) -> dict:
        for b in self.interval_bins:
            if b["low"] <= v < b["high"]:
                return b
        return self.interval_bins[-1]


def _interval_bins(pred: np.ndarray, resid: np.ndarray, level: float) -> list[dict]:
    a = (1 - level) / 2
    edges = [0, 40, 80, np.inf]
    bins = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (pred >= lo) & (pred < hi)
        r = resid[m] if m.sum() >= 30 else resid
        bins.append({"low": float(lo), "high": float(hi), "q_low": float(np.quantile(r, a)),
                     "q_high": float(np.quantile(r, 1 - a)), "n": int(m.sum())})
    return bins


def cross_validate(train: pd.DataFrame, features: list[str], target: str = "rul_capped") -> tuple[dict, dict]:
    """GroupKFold by engine. Returns per-model metrics and out-of-fold predictions."""
    gkf = GroupKFold(n_splits=config.N_SPLITS)
    X, y, groups = train[features], train[target].to_numpy(), train["engine_id"].to_numpy()
    results, oof = {}, {}
    for name, est in candidate_models().items():
        preds = np.zeros(len(train))
        fold_rmse, fold_mae = [], []
        for fit_idx, val_idx in gkf.split(X, y, groups):
            assert not set(groups[fit_idx]) & set(groups[val_idx]), "engine leakage between folds"
            m = candidate_models()[name]
            m.fit(X.iloc[fit_idx], y[fit_idx])
            p = np.clip(m.predict(X.iloc[val_idx]), 0, None)
            preds[val_idx] = p
            fold_rmse.append(rmse(y[val_idx], p))
            fold_mae.append(float(mean_absolute_error(y[val_idx], p)))
        results[name] = {
            "cv_rmse_mean": float(np.mean(fold_rmse)), "cv_rmse_std": float(np.std(fold_rmse)),
            "cv_mae_mean": float(np.mean(fold_mae)), "cv_mae_std": float(np.std(fold_mae)),
            "folds": config.N_SPLITS,
        }
        oof[name] = preds
    return results, oof


def evaluate_on_test(model: RULModel, test: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Evaluate on the official test set: last observed cycle per engine (standard) and all rows."""
    last = test.sort_values("cycle").groupby("engine_id").tail(1)
    pi = model.predict_with_interval(last)
    ev = pd.DataFrame({
        "engine_id": last["engine_id"].to_numpy(),
        "last_cycle": last["cycle"].to_numpy(),
        "true_rul": last["rul"].to_numpy(),
        "predicted_rul": pi["predicted_rul"].to_numpy(),
        "rul_lower": pi["rul_lower"].to_numpy(),
        "rul_upper": pi["rul_upper"].to_numpy(),
    })
    ev["error"] = ev["predicted_rul"] - ev["true_rul"]
    capped_true = ev["true_rul"].clip(upper=config.RUL_CAP)
    all_pred = model.predict(test)
    metrics = {
        "last_cycle_rmse": rmse(ev["true_rul"], ev["predicted_rul"]),
        "last_cycle_mae": float(mean_absolute_error(ev["true_rul"], ev["predicted_rul"])),
        "last_cycle_rmse_vs_capped_truth": rmse(capped_true, ev["predicted_rul"]),
        "last_cycle_phm08_score": phm08_score(ev["true_rul"], ev["predicted_rul"]),
        "all_rows_rmse_vs_capped_truth": rmse(test["rul_capped"], all_pred),
        "all_rows_mae_vs_capped_truth": float(mean_absolute_error(test["rul_capped"], all_pred)),
        "interval_level": model.interval_level,
        "interval_coverage_last_cycle_capped": float(((capped_true >= ev["rul_lower"]) & (capped_true <= ev["rul_upper"])).mean()),
        "mean_error_last_cycle": float(ev["error"].mean()),
        "n_engines": int(len(ev)),
    }
    return metrics, ev
