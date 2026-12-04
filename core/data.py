"""Cached data and model access for the Streamlit pages, plus first-run bootstrap."""
from __future__ import annotations

import json
import os

import pandas as pd
import streamlit as st

from core import config
from database import db

SECRET_KEYS = ("LLM_API_KEY", "ANTHROPIC_API_KEY", "LLM_PROVIDER", "LLM_MODEL", "AHAI_RETRIEVER")


def _load_secrets() -> None:
    """Expose deployment secrets (Streamlit Cloud) as environment variables."""
    try:
        for k in SECRET_KEYS:
            if k in st.secrets and not os.environ.get(k):
                os.environ[k] = str(st.secrets[k])
    except Exception:  # no secrets file locally
        pass
    try:
        from dotenv import load_dotenv

        load_dotenv(config.ROOT / ".env")
    except Exception:
        pass


def _fleet_is_current() -> bool:
    """False when the database was built with an older fleet naming scheme, so it gets rebuilt."""
    try:
        return not db.query("SELECT 1 FROM aircraft WHERE aircraft_id = ?", [config.DEMO_AIRCRAFT]).empty
    except Exception:
        return False


@st.cache_resource(show_spinner="Preparing data (first run downloads NASA C-MAPSS FD001)...")
def bootstrap() -> dict:
    """Build the DuckDB database on first start using the committed model artifacts."""
    _load_secrets()
    status = {"built": False}
    if not (db.table_exists("engine_status") and db.table_exists("features_test") and _fleet_is_current()):
        from pipelines import process, scoring

        process.run()
        if not (config.ARTIFACT_DIR / "rul_model.joblib").exists():
            from models.training import train_all

            train_all()
        scoring.run()
        status["built"] = True
    return status


def ready() -> None:
    try:
        bootstrap()
    except Exception as exc:
        st.error(f"Data could not be prepared: {exc}. Run `python scripts/build_all.py` locally, or import a "
                 "downloaded archive with `--zip`.")
        st.stop()


@st.cache_data(ttl=60)
def q(sql: str, params: tuple = ()) -> pd.DataFrame:
    return db.query(sql, list(params))


@st.cache_data
def metrics() -> dict:
    return json.loads((config.ARTIFACT_DIR / "metrics.json").read_text())


@st.cache_data
def feature_spec() -> dict:
    return json.loads((config.PROCESSED_DIR / "feature_spec.json").read_text())


@st.cache_resource(show_spinner="Loading models...")
def models():
    from models.training import load_models

    return load_models()


@st.cache_resource(show_spinner="Loading agents and knowledge base...")
def agent_context():
    from agents.context import AgentContext

    ctx = AgentContext()
    _ = ctx.models, ctx.retriever, ctx.degradation_signature, ctx.train_ranges
    return ctx


def engine_status() -> pd.DataFrame:
    return q("SELECT * FROM engine_status ORDER BY aircraft_id, position")


def engine_label(row) -> str:
    number = int(str(row["aircraft_id"]).split("-")[-1])
    return f"{row['aircraft_id']} ({config.aircraft_type_name(number)}) · engine {row['position']}"
