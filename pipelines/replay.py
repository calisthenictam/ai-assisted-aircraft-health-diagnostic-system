"""SIMULATED telemetry replay.

Replays recorded NASA C-MAPSS observations one operating cycle at a time, as if
they were arriving from an aircraft. There is no live aircraft connectivity.

For each new cycle the replay keeps only past observations, recomputes the
trailing features, invokes both models and feeds the alert engine — the same
code paths as the batch pipeline, so results match the stored history.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from core import config
from models.alerts import AlertEngine, AlertSettings
from pipelines import features

HISTORY_ROWS = max(max(config.ROLL_WINDOWS), config.TREND_WINDOW)


@dataclass
class TelemetryReplay:
    raw: pd.DataFrame                 # raw observations for the selected engine(s)
    sensors: list[str]
    detector: object
    rul_model: object
    settings: AlertSettings = field(default_factory=AlertSettings)
    z_threshold: float = config.Z_THRESHOLD
    position: dict = field(default_factory=dict)      # engine_id -> number of cycles replayed
    observations: list = field(default_factory=list)
    alerts: list = field(default_factory=list)

    def __post_init__(self):
        self.raw = self.raw.sort_values(config.ID_COLS).reset_index(drop=True)
        self._by_engine = {int(e): g.reset_index(drop=True) for e, g in self.raw.groupby("engine_id")}
        self.position = {e: 0 for e in self._by_engine}
        self.alert_engine = AlertEngine(self.settings)

    @property
    def engine_ids(self) -> list[int]:
        return sorted(self._by_engine)

    def finished(self, engine_id: int | None = None) -> bool:
        ids = [engine_id] if engine_id is not None else self.engine_ids
        return all(self.position[e] >= len(self._by_engine[e]) for e in ids)

    def total_cycles(self, engine_id: int) -> int:
        return len(self._by_engine[engine_id])

    def step(self, n: int = 1) -> list[dict]:
        """Advance every selected engine by ``n`` cycles. Returns new observations."""
        new_obs = []
        for _ in range(n):
            for eid, traj in self._by_engine.items():
                pos = self.position[eid]
                if pos >= len(traj):
                    continue
                # only observations up to and including the current cycle are visible
                history = traj.iloc[max(0, pos + 1 - HISTORY_ROWS): pos + 1]
                feat = features.compute_features(history, self.sensors).iloc[[-1]]
                sc = self.detector.score(feat, z_threshold=self.z_threshold)
                pi = self.rul_model.predict_with_interval(feat)
                obs = sc.iloc[0].to_dict()
                obs.update({k: float(pi.iloc[0][k]) for k in pi.columns})
                obs.update({s: float(feat.iloc[0][s]) for s in self.sensors})
                obs["engine_id"], obs["cycle"] = int(obs["engine_id"]), int(obs["cycle"])
                fired = self.alert_engine.update(obs)
                obs["alerts_fired"] = len(fired)
                self.alerts.extend(fired)
                self.observations.append(obs)
                new_obs.append(obs)
                self.position[eid] = pos + 1
        return new_obs

    def run_until_alert(self, max_cycles: int = 10_000, alert_type: str | None = "ANOMALY") -> dict | None:
        for _ in range(max_cycles):
            if self.finished():
                return None
            before = len(self.alerts)
            self.step(1)
            for a in self.alerts[before:]:
                if alert_type is None or a["alert_type"] == alert_type:
                    return a
        return None

    def observations_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.observations)
