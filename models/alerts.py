"""Alert rules shared by batch scoring and the telemetry replay.

A streaming state machine per engine, so the replay and the stored history apply
exactly the same logic.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from core import config


@dataclass
class AlertSettings:
    persistence_cycles: int = config.PERSISTENCE_CYCLES
    rul_review_threshold: float = config.RUL_REVIEW_THRESHOLD
    score_margin: float = 0.0  # extra margin over the calibrated IF threshold


@dataclass
class EngineAlertState:
    run_length: int = 0
    anomaly_open: bool = False
    rul_open: bool = False
    opened_cycle: int | None = None
    peak_score: float = 0.0


@dataclass
class AlertEngine:
    settings: AlertSettings = field(default_factory=AlertSettings)
    states: dict = field(default_factory=dict)

    def update(self, obs: dict) -> list[dict]:
        """Feed one scored observation; returns alerts opened at this cycle."""
        eid = int(obs["engine_id"])
        st = self.states.setdefault(eid, EngineAlertState())
        new = []
        flagged = bool(obs.get("stat_flag")) or obs["anomaly_score"] > obs["anomaly_threshold"] + self.settings.score_margin
        st.run_length = st.run_length + 1 if flagged else 0
        if flagged:
            st.peak_score = max(st.peak_score, float(obs["anomaly_score"]))
        if st.run_length >= self.settings.persistence_cycles and not st.anomaly_open:
            st.anomaly_open = True
            st.opened_cycle = int(obs["cycle"])
            n = int(obs.get("n_abnormal_sensors", 0))
            severity = "HIGH" if n >= 4 or obs.get("predicted_rul", 999) < self.settings.rul_review_threshold else "MEDIUM"
            new.append({
                "engine_id": eid, "cycle": int(obs["cycle"]), "alert_type": "ANOMALY",
                "severity": severity, "anomaly_score": float(obs["anomaly_score"]),
                "n_abnormal_sensors": n, "abnormal_sensors": obs.get("abnormal_sensors", ""),
                "predicted_rul": float(obs.get("predicted_rul", float("nan"))),
                "message": f"Anomalous behaviour persisted {st.run_length} cycles "
                           f"({n} sensors beyond baseline)",
            })
        elif st.anomaly_open and st.run_length == 0:
            st.anomaly_open = False  # episode closed; a new persistent run re-opens
        p = obs.get("predicted_rul")
        if p is not None and p < self.settings.rul_review_threshold and not st.rul_open:
            st.rul_open = True
            new.append({
                "engine_id": eid, "cycle": int(obs["cycle"]), "alert_type": "RUL_LOW",
                "severity": "HIGH" if p < self.settings.rul_review_threshold / 2 else "MEDIUM",
                "anomaly_score": float(obs["anomaly_score"]),
                "n_abnormal_sensors": int(obs.get("n_abnormal_sensors", 0)),
                "abnormal_sensors": obs.get("abnormal_sensors", ""),
                "predicted_rul": float(p),
                "message": f"Predicted RUL {p:.0f} cycles is below planning review threshold "
                           f"({self.settings.rul_review_threshold:.0f})",
            })
        return new
