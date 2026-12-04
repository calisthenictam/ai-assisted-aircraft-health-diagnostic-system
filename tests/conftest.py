"""Shared test fixtures.

Tests never touch the application's own database or report folder: before any
project module is imported, the database path and report folder are pointed at
a temporary directory, and any LLM credentials are removed so every test runs
in deterministic mode. The session fixture ``built_db`` rebuilds the database
from the raw NASA files in ``data/raw`` using the committed model artifacts.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

_TMP = Path(tempfile.mkdtemp(prefix="ahai_test_"))
os.environ["AHAI_DB_PATH"] = str(_TMP / "test.duckdb")
os.environ["AHAI_REPORT_DIR"] = str(_TMP / "reports")
os.environ.setdefault("AHAI_RETRIEVER", "tfidf")  # fast and dependency-light; FAISS has its own test
for var in ("ANTHROPIC_API_KEY", "LLM_PROVIDER", "LLM_MODEL"):
    os.environ.pop(var, None)

from core import config  # noqa: E402

RAW_AVAILABLE = all((config.RAW_DIR / f"{p}_{config.DATASET_ID}.txt").exists() for p in ("train", "test", "RUL"))
ARTIFACTS_AVAILABLE = (config.ARTIFACT_DIR / "rul_model.joblib").exists()
KB_AVAILABLE = (config.KB_INDEX_DIR / "chunks.jsonl").exists()

needs_data = pytest.mark.skipif(not (RAW_AVAILABLE and ARTIFACTS_AVAILABLE),
                                reason="raw FD001 files or model artifacts missing - run scripts/build_all.py")
needs_kb = pytest.mark.skipif(not KB_AVAILABLE, reason="knowledge-base index missing - run knowledge_base/build.py")


@pytest.fixture(scope="session")
def tmp_root() -> Path:
    return _TMP


@pytest.fixture(scope="session")
def built_db():
    if not (RAW_AVAILABLE and ARTIFACTS_AVAILABLE):
        pytest.skip("raw data or artifacts missing")
    from pipelines import process, scoring

    process.run()
    scoring.run()
    return config.DB_PATH


@pytest.fixture(scope="session")
def ctx(built_db):
    from agents.context import AgentContext

    c = AgentContext()
    c.use_llm = False
    return c


@pytest.fixture(scope="session")
def demo_engine(built_db) -> int:
    """The test-set unit behind B787-23 engine 2 (held out from all training)."""
    from database import db

    df = db.query("SELECT engine_id FROM engines WHERE aircraft_id = ? AND position = 2", [config.DEMO_AIRCRAFT])
    return int(df["engine_id"].iloc[0])
