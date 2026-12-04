"""Loading, schema validation and data-quality checks for C-MAPSS text files."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from core import config


class SchemaError(ValueError):
    """Raised when a file does not match the expected 26-column C-MAPSS schema."""


@dataclass
class ValidationReport:
    name: str
    n_rows: int = 0
    n_engines: int = 0
    n_columns: int = 0
    schema_ok: bool = False
    missing_values: dict = field(default_factory=dict)
    non_finite_values: dict = field(default_factory=dict)
    duplicate_rows: int = 0
    duplicate_engine_cycles: int = 0
    non_positive_cycles: int = 0
    engines_with_cycle_gaps: list = field(default_factory=list)
    was_sorted: bool = True
    issues: list = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.schema_ok and not self.issues

    def as_dict(self) -> dict:
        d = self.__dict__.copy()
        d["ok"] = self.ok
        return d


def read_cmapss(path: Path) -> pd.DataFrame:
    """Read a whitespace-separated C-MAPSS file and validate the column count."""
    df = pd.read_csv(path, sep=r"\s+", header=None, engine="python")
    df = df.dropna(axis=1, how="all")  # trailing whitespace columns
    if df.shape[1] != len(config.RAW_COLUMNS):
        raise SchemaError(f"{Path(path).name}: expected {len(config.RAW_COLUMNS)} columns, found {df.shape[1]}")
    df.columns = config.RAW_COLUMNS
    return df


def validate_frame(df: pd.DataFrame, name: str) -> ValidationReport:
    rep = ValidationReport(name=name, n_rows=len(df), n_columns=df.shape[1])
    missing_cols = [c for c in config.RAW_COLUMNS if c not in df.columns]
    if missing_cols:
        rep.issues.append(f"missing columns: {missing_cols}")
        return rep
    rep.schema_ok = list(df.columns[: len(config.RAW_COLUMNS)]) == config.RAW_COLUMNS
    numeric = df[config.RAW_COLUMNS].apply(pd.to_numeric, errors="coerce")
    coerced = (numeric.isna() & df[config.RAW_COLUMNS].notna()).sum()
    if coerced.any():
        rep.issues.append(f"non-numeric values: {coerced[coerced > 0].to_dict()}")
    na = numeric.isna().sum()
    rep.missing_values = {k: int(v) for k, v in na.items() if v}
    inf = np.isinf(numeric.to_numpy(dtype=float)).sum(axis=0)
    rep.non_finite_values = {c: int(v) for c, v in zip(config.RAW_COLUMNS, inf) if v}
    rep.duplicate_rows = int(df.duplicated().sum())
    rep.duplicate_engine_cycles = int(df.duplicated(subset=config.ID_COLS).sum())
    rep.non_positive_cycles = int((numeric["cycle"] <= 0).sum())
    rep.n_engines = int(numeric["engine_id"].nunique())
    rep.was_sorted = bool(
        (numeric[config.ID_COLS].sort_values(config.ID_COLS).index == numeric.index).all()
    )
    gaps = []
    for eid, g in numeric.dropna(subset=config.ID_COLS).groupby("engine_id"):
        c = np.unique(g["cycle"].to_numpy())  # duplicates are reported separately
        if len(c) and (c[0] != 1 or np.any(np.diff(c) != 1)):
            gaps.append(int(eid))
    rep.engines_with_cycle_gaps = gaps
    if rep.missing_values:
        rep.issues.append(f"missing values: {rep.missing_values}")
    if rep.non_finite_values:
        rep.issues.append(f"non-finite values: {rep.non_finite_values}")
    if rep.duplicate_engine_cycles:
        rep.issues.append(f"{rep.duplicate_engine_cycles} duplicate (engine, cycle) rows")
    if rep.non_positive_cycles:
        rep.issues.append(f"{rep.non_positive_cycles} non-positive cycle values")
    if gaps:
        rep.issues.append(f"{len(gaps)} engines with cycle gaps")
    return rep


def clean_frame(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Repair a raw frame without looking into the future.

    * coerces to numeric, turns +/-inf into NaN
    * drops rows without an engine id or cycle, and exact/engine-cycle duplicates
    * sorts by engine and cycle
    * forward-fills missing sensor values within each engine (past values only);
      values still missing at the start of a trajectory are left NaN and counted
    """
    out = df[config.RAW_COLUMNS].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    stats = {"rows_in": len(out)}
    out = out.dropna(subset=config.ID_COLS)
    out = out.drop_duplicates().drop_duplicates(subset=config.ID_COLS, keep="first")
    out["engine_id"] = out["engine_id"].astype(int)
    out["cycle"] = out["cycle"].astype(int)
    out = out[out["cycle"] > 0]
    out = out.sort_values(config.ID_COLS).reset_index(drop=True)
    value_cols = config.SETTING_COLS + config.SENSOR_COLS
    stats["values_imputed"] = int(out[value_cols].isna().sum().sum())
    out[value_cols] = out.groupby("engine_id")[value_cols].ffill()
    stats["values_still_missing"] = int(out[value_cols].isna().sum().sum())
    stats["rows_out"] = len(out)
    return out, stats


def read_rul(path: Path) -> pd.DataFrame:
    rul = pd.read_csv(path, sep=r"\s+", header=None, engine="python").dropna(axis=1, how="all")
    if rul.shape[1] != 1:
        raise SchemaError(f"{Path(path).name}: expected 1 column of RUL values, found {rul.shape[1]}")
    rul.columns = ["true_rul"]
    rul["engine_id"] = np.arange(1, len(rul) + 1)
    return rul[["engine_id", "true_rul"]]
