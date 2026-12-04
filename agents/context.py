"""Shared resources for agents: models, retriever, data access, LLM client."""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
import pandas as pd

from agents.llm import LLMClient
from core import config
from database import db
from models.training import load_models
from pipelines.process import load_feature_spec


@dataclass
class AgentContext:
    use_llm: bool = True

    @cached_property
    def models(self):
        return load_models()

    @property
    def detector(self):
        return self.models[0]

    @property
    def rul_model(self):
        return self.models[1]

    @cached_property
    def spec(self) -> dict:
        return load_feature_spec()

    @property
    def sensors(self) -> list[str]:
        return self.spec["informative_sensors"]

    @cached_property
    def retriever(self):
        from knowledge_base.retriever import Retriever

        return Retriever()

    @cached_property
    def llm(self) -> LLMClient:
        return LLMClient()

    @cached_property
    def degradation_signature(self) -> dict:
        """Direction each sensor moves as TRAINING engines approach failure (data-driven).

        Spearman-like sign of correlation between the 5-cycle smoothed sensor value and
        -RUL over training rows with RUL <= 125. Learned from training engines only.
        """
        cols = ", ".join(f"{s}_mean5" for s in self.sensors)
        tr = db.query(f"SELECT rul, {cols} FROM features_train WHERE rul <= {config.RUL_CAP}")
        sig = {}
        for s in self.sensors:
            r = np.corrcoef(tr[f"{s}_mean5"].rank(), (-tr["rul"]).rank())[0, 1]
            sig[s] = {"direction": "up" if r > 0 else "down", "strength": float(abs(r))}
        return sig

    @cached_property
    def train_ranges(self) -> dict:
        cols = config.SETTING_COLS + self.sensors
        tr = db.query("SELECT " + ", ".join(f"min({c}) AS {c}_min, max({c}) AS {c}_max, stddev_pop({c}) AS {c}_sd" for c in cols) + " FROM raw_train")
        return {c: (float(tr[f"{c}_min"][0]), float(tr[f"{c}_max"][0]), float(tr[f"{c}_sd"][0])) for c in cols}

    # ------------------------------------------------------------- data access
    def engine_info(self, engine_id: int) -> dict:
        df = db.query("SELECT * FROM engines WHERE engine_id = ?", [int(engine_id)])
        if df.empty:
            raise KeyError(f"engine {engine_id} is not part of the simulated fleet")
        return df.iloc[0].to_dict()

    def raw_history(self, engine_id: int, upto_cycle: int | None = None) -> pd.DataFrame:
        sql = "SELECT * FROM raw_test WHERE engine_id = ?"
        params = [int(engine_id)]
        if upto_cycle is not None:
            sql += " AND cycle <= ?"
            params.append(int(upto_cycle))
        return db.query(sql + " ORDER BY cycle", params)

    def feature_history(self, engine_id: int, upto_cycle: int | None = None) -> pd.DataFrame:
        # features are trailing-window, so truncating at upto_cycle leaves them unchanged
        sql = "SELECT * EXCLUDE (rul, rul_capped) FROM features_test WHERE engine_id = ?"
        params = [int(engine_id)]
        if upto_cycle is not None:
            sql += " AND cycle <= ?"
            params.append(int(upto_cycle))
        return db.query(sql + " ORDER BY cycle", params)
