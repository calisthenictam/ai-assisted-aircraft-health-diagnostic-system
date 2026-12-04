"""End-to-end data pipeline: raw files -> validated, cleaned, featurised tables in DuckDB."""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone

import pandas as pd

from core import config
from database import db
from pipelines import acquire, features, fleet, validate
from pipelines.logging_utils import get_logger

log = get_logger(__name__)


def run(local_zip=None) -> dict:
    run_id = uuid.uuid4().hex[:12]
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    provenance = acquire.acquire(local_zip=local_zip)

    raw_train = validate.read_cmapss(config.RAW_DIR / f"train_{config.DATASET_ID}.txt")
    raw_test = validate.read_cmapss(config.RAW_DIR / f"test_{config.DATASET_ID}.txt")
    truth = validate.read_rul(config.RAW_DIR / f"RUL_{config.DATASET_ID}.txt")

    reports = {
        "train": validate.validate_frame(raw_train, "train").as_dict(),
        "test": validate.validate_frame(raw_test, "test").as_dict(),
    }
    for k, r in reports.items():
        log.info("%s: rows=%s engines=%s schema_ok=%s issues=%s", k, r["n_rows"], r["n_engines"], r["schema_ok"], r["issues"])
        if not r["schema_ok"]:
            raise validate.SchemaError(f"{k} failed schema validation")
    if len(truth) != reports["test"]["n_engines"]:
        raise validate.SchemaError("RUL truth rows do not match number of test engines")

    train, train_clean = validate.clean_frame(raw_train)
    test, test_clean = validate.clean_frame(raw_test)

    constant = features.find_constant_features(train)
    sensors = features.informative_sensors(train)
    log.info("Constant features removed from modelling: %s", constant)

    train_f = features.add_train_rul(features.compute_features(train, sensors))
    test_f = features.add_test_rul(features.compute_features(test, sensors), truth)
    train_f["split"] = "train"
    test_f["split"] = "test"

    aircraft, engines = fleet.build_fleet(sorted(test["engine_id"].unique()))

    db.write_table("raw_train", train)
    db.write_table("raw_test", test)
    db.write_table("test_rul_truth", truth)
    db.write_table("features_train", train_f)
    db.write_table("features_test", test_f)
    db.write_table("aircraft", aircraft)
    db.write_table("engines", engines)
    db.write_table(
        "sensor_catalog",
        pd.DataFrame(
            [
                {
                    "sensor": s,
                    "symbol": v[0],
                    "description": v[1],
                    "unit": v[2],
                    "informative": s in sensors,
                }
                for s, v in config.SENSOR_INFO.items()
            ]
        ),
    )

    spec = {"informative_sensors": sensors, "constant_features": constant,
            "feature_columns": features.feature_columns(sensors)}
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    (config.PROCESSED_DIR / "feature_spec.json").write_text(json.dumps(spec, indent=2))

    summary = {
        "run_id": run_id,
        "stage": "data_pipeline",
        "started_utc": started,
        "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": provenance.get("source"),
        "archive_sha256": provenance.get("archive_sha256"),
        "details": json.dumps({"validation": reports, "cleaning": {"train": train_clean, "test": test_clean}, **spec}),
    }
    db.append_rows("pipeline_runs", pd.DataFrame([summary]))
    log.info("Data pipeline complete (run %s): train=%d rows, test=%d rows, sensors=%d",
             run_id, len(train_f), len(test_f), len(sensors))
    return {"spec": spec, "validation": reports, "run_id": run_id}


def load_feature_spec() -> dict:
    return json.loads((config.PROCESSED_DIR / "feature_spec.json").read_text())
