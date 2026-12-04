"""Data pipeline: schema validation, missing/invalid values, causal features, RUL labels."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core import config
from pipelines import features, validate
from tests.conftest import needs_data


def _synthetic(n_engines=3, n_cycles=40, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for e in range(1, n_engines + 1):
        for c in range(1, n_cycles + 1):
            rows.append([e, c, 0.0, 0.0, 100.0] + list(500 + rng.normal(0, 1, 21) + 0.05 * c))
    df = pd.DataFrame(rows, columns=config.RAW_COLUMNS)
    df["s1"] = 518.67  # a constant sensor, as in FD001
    return df


# ------------------------------------------------------------------ schema
def test_read_rejects_wrong_column_count(tmp_path):
    bad = tmp_path / "bad.txt"
    bad.write_text("1 1 0.1 0.2\n1 2 0.1 0.2\n")
    with pytest.raises(validate.SchemaError):
        validate.read_cmapss(bad)


def test_read_accepts_26_columns_with_trailing_spaces(tmp_path):
    f = tmp_path / "ok.txt"
    f.write_text("\n".join(" ".join(str(v) for v in [1, i] + [0.5] * 24) + "  " for i in (1, 2)))
    df = validate.read_cmapss(f)
    assert list(df.columns) == config.RAW_COLUMNS and len(df) == 2


@needs_data
def test_real_fd001_files_pass_validation():
    for part, n_engines in (("train", 100), ("test", 100)):
        df = validate.read_cmapss(config.RAW_DIR / f"{part}_{config.DATASET_ID}.txt")
        rep = validate.validate_frame(df, part)
        assert rep.schema_ok and rep.ok, rep.issues
        assert rep.n_engines == n_engines and rep.n_columns == 26


def test_validation_detects_missing_columns():
    rep = validate.validate_frame(_synthetic().drop(columns=["s21"]), "x")
    assert not rep.ok and any("missing columns" in i for i in rep.issues)


# ------------------------------------------------------------------ missing / invalid values
def test_validation_detects_missing_nonnumeric_inf_duplicates_and_gaps():
    df = _synthetic().astype(object)
    df.loc[3, "s2"] = np.nan
    df.loc[4, "s3"] = "bad"
    df.loc[5, "s4"] = np.inf
    df = pd.concat([df, df.iloc[[10]]])               # exact duplicate
    df = df[~((df["engine_id"] == 2) & (df["cycle"] == 7))]  # cycle gap
    rep = validate.validate_frame(df.reset_index(drop=True), "x")
    text = " ".join(rep.issues)
    assert "non-numeric" in text and "missing values" in text and "non-finite" in text
    assert rep.duplicate_rows == 1 and rep.duplicate_engine_cycles == 1
    assert rep.engines_with_cycle_gaps == [2]
    assert not rep.ok


def test_clean_frame_repairs_without_future_values():
    df = _synthetic()
    df.loc[(df.engine_id == 1) & (df.cycle == 10), "s2"] = np.nan
    df.loc[(df.engine_id == 1) & (df.cycle == 1), "s3"] = np.nan  # nothing in the past to fill from
    df = pd.concat([df, df.iloc[[0]]]).sample(frac=1, random_state=1)  # duplicate + shuffled
    clean, stats = validate.clean_frame(df)
    e1 = clean[clean.engine_id == 1].set_index("cycle")
    assert e1.loc[10, "s2"] == e1.loc[9, "s2"]            # forward-filled from the past
    assert np.isnan(e1.loc[1, "s3"])                       # not back-filled from the future
    assert stats["values_still_missing"] == 1
    assert clean.duplicated(subset=config.ID_COLS).sum() == 0
    assert clean.equals(clean.sort_values(config.ID_COLS).reset_index(drop=True))


# ------------------------------------------------------------------ features
def test_constant_features_detected():
    df = _synthetic()
    df["op_setting_3"] = 100.0
    const = features.find_constant_features(df)
    assert "s1" in const and "op_setting_3" in const and "s2" not in const


def test_features_have_no_future_leakage():
    """Features at cycle t must be identical whether or not later cycles exist."""
    df = _synthetic(n_engines=2, n_cycles=60)
    sensors = ["s2", "s3", "s4"]
    full = features.compute_features(df, sensors)
    for t in (1, 4, 15, 33):
        trunc = features.compute_features(df[df.cycle <= t], sensors)
        a = full[full.cycle == t].reset_index(drop=True)
        b = trunc[trunc.cycle == t].reset_index(drop=True)
        pd.testing.assert_frame_equal(a[features.feature_columns(sensors)], b[features.feature_columns(sensors)])


def test_features_do_not_mix_engines():
    df = _synthetic(n_engines=2, n_cycles=20)
    df.loc[df.engine_id == 1, "s2"] = 1e6  # engine 1 extreme; must not influence engine 2
    out = features.compute_features(df, ["s2"])
    assert out.loc[out.engine_id == 2, "s2_mean15"].max() < 1000


@needs_data
def test_train_rul_labels():
    df = validate.read_cmapss(config.RAW_DIR / f"train_{config.DATASET_ID}.txt")
    lab = features.add_train_rul(df)
    last = lab.sort_values("cycle").groupby("engine_id").tail(1)
    assert (last["rul"] == 0).all()
    assert lab["rul_capped"].max() == config.RUL_CAP
    one = lab[lab.engine_id == 1]
    assert (np.diff(one["rul"].to_numpy()) == -1).all()


def test_database_tables_and_provenance(built_db):
    from database import db

    for t in ("raw_train", "raw_test", "features_train", "features_test", "aircraft", "engines",
              "engine_scores", "alerts", "engine_status", "pipeline_runs", "sensor_catalog"):
        assert db.table_exists(t), t
    runs = db.query("SELECT * FROM pipeline_runs")
    assert len(runs) >= 1
    assert (config.RAW_DIR / "provenance.json").exists()
