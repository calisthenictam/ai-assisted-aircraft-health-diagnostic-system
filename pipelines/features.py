"""Causal feature engineering and RUL labelling.

Every rolling statistic is computed per engine over the current and *previous*
observations only (trailing windows), so a feature at cycle t never depends on
cycle t+1 or later. ``tests/test_features.py`` checks this by truncating
trajectories and confirming the features do not change.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from core import config


def find_constant_features(train: pd.DataFrame, threshold: float = config.CONSTANT_STD_THRESHOLD) -> list[str]:
    """Sensors/settings whose relative standard deviation in *training* data is negligible."""
    const = []
    for c in config.SETTING_COLS + config.SENSOR_COLS:
        x = train[c].astype(float)
        scale = max(abs(x.mean()), 1e-9)
        # quantised near-constant channels (e.g. two distinct readings) carry no trend
        if x.std(ddof=0) / scale < threshold or x.nunique() <= 2:
            const.append(c)
    return const


def informative_sensors(train: pd.DataFrame) -> list[str]:
    const = set(find_constant_features(train))
    return [s for s in config.SENSOR_COLS if s not in const]


def compute_features(df: pd.DataFrame, sensors: list[str]) -> pd.DataFrame:
    """Return ``df`` plus trailing rolling mean/std/slope features for ``sensors``.

    ``df`` must contain engine_id, cycle and the sensor columns. Rows are sorted by
    engine and cycle first; the original order is not preserved.
    """
    out = df.sort_values(config.ID_COLS).reset_index(drop=True).copy()
    short, long_ = config.ROLL_WINDOWS
    w = config.TREND_WINDOW
    names = []
    for s in sensors:
        names += [f"{s}_mean{short}", f"{s}_mean{long_}", f"{s}_std{long_}", f"{s}_slope{w}"]
    result = np.zeros((len(out), len(names)))
    # Each window is evaluated exactly (no running sums), so a feature computed on a
    # truncated history is bit-identical to the same feature computed in batch.
    bounds = np.flatnonzero(np.r_[True, out["engine_id"].to_numpy()[1:] != out["engine_id"].to_numpy()[:-1], True])
    cyc = out["cycle"].to_numpy(dtype=float)
    vals = out[sensors].to_numpy(dtype=float)
    for a, b in zip(bounds[:-1], bounds[1:]):
        xw = _windows(cyc[a:b], w)
        for j in range(len(sensors)):
            y = vals[a:b, j]
            yw_long = _windows(y, max(long_, w))
            col = 4 * j
            result[a:b, col] = np.nanmean(yw_long[:, -short:], axis=1)
            result[a:b, col + 1] = np.nanmean(yw_long[:, -long_:], axis=1)
            cnt = np.sum(~np.isnan(yw_long[:, -long_:]), axis=1)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                sd = np.nanstd(yw_long[:, -long_:], axis=1, ddof=1)
            result[a:b, col + 2] = np.where(cnt >= 2, sd, 0.0)
            yw = yw_long[:, -w:]
            xm = np.nanmean(np.where(np.isnan(yw), np.nan, xw), axis=1, keepdims=True)
            ym = np.nanmean(yw, axis=1, keepdims=True)
            dx = np.where(np.isnan(yw), 0.0, np.nan_to_num(xw - xm))
            num = np.sum(dx * np.nan_to_num(yw - ym), axis=1)
            den = np.sum(dx * dx, axis=1)
            result[a:b, col + 3] = np.where(den > 0, num / np.where(den > 0, den, 1), 0.0)
    feat_df = pd.DataFrame(result, columns=names, index=out.index)
    return pd.concat([out, feat_df], axis=1)


def _windows(arr: np.ndarray, w: int) -> np.ndarray:
    """Trailing windows of length ``w`` (NaN-padded at the start): row t = arr[t-w+1 .. t]."""
    padded = np.concatenate([np.full(w - 1, np.nan), arr.astype(float)])
    return np.lib.stride_tricks.sliding_window_view(padded, w)


def feature_columns(sensors: list[str]) -> list[str]:
    short, long_ = config.ROLL_WINDOWS
    w = config.TREND_WINDOW
    cols = ["cycle"]
    for s in sensors:
        cols += [s, f"{s}_mean{short}", f"{s}_mean{long_}", f"{s}_std{long_}", f"{s}_slope{w}"]
    return cols


def add_train_rul(df: pd.DataFrame, cap: int = config.RUL_CAP) -> pd.DataFrame:
    """Training labels: cycles remaining until the recorded failure (last cycle)."""
    out = df.copy()
    max_cycle = out.groupby("engine_id")["cycle"].transform("max")
    out["rul"] = (max_cycle - out["cycle"]).astype(int)
    out["rul_capped"] = out["rul"].clip(upper=cap)
    return out


def add_test_rul(df: pd.DataFrame, truth: pd.DataFrame) -> pd.DataFrame:
    """Evaluation-only labels for the test set (NEVER used as model inputs)."""
    out = df.merge(truth, on="engine_id", how="left")
    last = out.groupby("engine_id")["cycle"].transform("max")
    out["rul"] = (out["true_rul"] + last - out["cycle"]).astype(int)
    out["rul_capped"] = out["rul"].clip(upper=config.RUL_CAP)
    return out.drop(columns=["true_rul"])
