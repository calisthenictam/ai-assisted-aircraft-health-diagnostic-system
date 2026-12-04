"""DuckDB access layer.

One process-wide connection; each call takes its own cursor so Streamlit threads
can query concurrently. Writes are serialised with a lock.
"""
from __future__ import annotations

import threading
from pathlib import Path

import duckdb
import pandas as pd

from core import config

_lock = threading.RLock()
_conns: dict[str, duckdb.DuckDBPyConnection] = {}


def connection(path: Path | str | None = None) -> duckdb.DuckDBPyConnection:
    key = str(path or config.DB_PATH)
    with _lock:
        if key not in _conns:
            Path(key).parent.mkdir(parents=True, exist_ok=True)
            _conns[key] = duckdb.connect(key)
        return _conns[key]


def close_all() -> None:
    with _lock:
        for c in _conns.values():
            c.close()
        _conns.clear()


def query(sql: str, params: list | tuple | None = None, path: Path | str | None = None) -> pd.DataFrame:
    cur = connection(path).cursor()
    try:
        return cur.execute(sql, params or []).df()
    finally:
        cur.close()


def execute(sql: str, params: list | tuple | None = None, path: Path | str | None = None) -> None:
    with _lock:
        cur = connection(path).cursor()
        try:
            cur.execute(sql, params or [])
        finally:
            cur.close()


def write_table(name: str, df: pd.DataFrame, path: Path | str | None = None) -> None:
    """Create or replace ``name`` from a DataFrame."""
    if not name.replace("_", "").isalnum():
        raise ValueError(f"invalid table name: {name}")
    with _lock:
        cur = connection(path).cursor()
        try:
            cur.register("_tmp_df", df)
            cur.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM _tmp_df")
            cur.unregister("_tmp_df")
        finally:
            cur.close()


def append_rows(name: str, df: pd.DataFrame, path: Path | str | None = None) -> None:
    with _lock:
        cur = connection(path).cursor()
        try:
            cur.register("_tmp_df", df)
            exists = cur.execute(
                "SELECT count(*) FROM information_schema.tables WHERE table_name = ?", [name]
            ).fetchone()[0]
            if exists:
                cur.execute(f"INSERT INTO {name} BY NAME SELECT * FROM _tmp_df")
            else:
                cur.execute(f"CREATE TABLE {name} AS SELECT * FROM _tmp_df")
            cur.unregister("_tmp_df")
        finally:
            cur.close()


def table_exists(name: str, path: Path | str | None = None) -> bool:
    df = query("SELECT count(*) AS n FROM information_schema.tables WHERE table_name = ?", [name], path)
    return bool(df["n"].iloc[0])
