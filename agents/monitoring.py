"""Agent 1 - Monitoring Agent.

Receives processed sensor observations (up to the investigated cycle only), invokes
the anomaly-detection and RUL models, replays the alert rules over the history and
emits a structured investigation event.
"""
from __future__ import annotations

import hashlib

from agents.context import AgentContext
from core import config
from models.alerts import AlertEngine


def priority(event: dict) -> str:
    rul = event["predicted_rul"]
    persistent = event["persistent_anomaly"]
    if persistent and rul < config.RUL_REVIEW_THRESHOLD / 2:
        return "P1 - High"
    if persistent or rul < config.RUL_REVIEW_THRESHOLD or event["open_alerts"]:
        return "P2 - Elevated"
    if event["recent_anomaly_rate"] > 0:
        return "P3 - Watch"
    return "P4 - Routine"


def _open_alerts(alerts: list[dict], st) -> list[dict]:
    """RUL alerts stay open; an anomaly alert is open while its episode continues."""
    out = [a for a in alerts if a["alert_type"] == "RUL_LOW"]
    anomaly = [a for a in alerts if a["alert_type"] == "ANOMALY"]
    if anomaly and st is not None and st.anomaly_open:
        out.append(anomaly[-1])
    return out


def run(state: dict, ctx: AgentContext) -> dict:
    engine_id = int(state["engine_id"])
    feats = ctx.feature_history(engine_id, state.get("cycle"))
    if feats.empty:
        raise ValueError(f"no observations for engine {engine_id} up to cycle {state.get('cycle')}")
    scored = ctx.detector.score(feats)
    pi = ctx.rul_model.predict_with_interval(feats)
    for c in pi.columns:
        scored[c] = pi[c].to_numpy()

    alert_engine = AlertEngine()
    alerts = []
    for rec in scored.to_dict("records"):
        alerts.extend(alert_engine.update(rec))

    last = scored.iloc[-1]
    feat_last = feats.iloc[-1]
    deviations = ctx.detector.explain({**feat_last.to_dict(), **last.to_dict()}, top=len(ctx.sensors))
    recent = scored.tail(10)
    info = ctx.engine_info(engine_id)
    cycle = int(last["cycle"])
    event = {
        "event_id": "EVT-" + hashlib.sha1(f"{engine_id}-{cycle}".encode()).hexdigest()[:8].upper(),
        "engine_id": engine_id,
        "aircraft_id": info["aircraft_id"],
        "engine_position": int(info["position"]),
        "engine_serial": info["engine_serial"],
        "measurement_source": info["measurement_source"],
        "cycle": cycle,
        "cycles_observed": int(len(scored)),
        "anomaly_score": float(last["anomaly_score"]),
        "anomaly_threshold": float(last["anomaly_threshold"]),
        "if_flag": bool(last["if_flag"]),
        "stat_flag": bool(last["stat_flag"]),
        "anomaly_flag": bool(last["anomaly_flag"]),
        "persistent_anomaly": bool(scored.tail(config.PERSISTENCE_CYCLES)["anomaly_flag"].all()),
        "recent_anomaly_rate": float(recent["anomaly_flag"].mean()),
        "first_anomaly_cycle": int(scored.loc[scored["anomaly_flag"], "cycle"].min()) if scored["anomaly_flag"].any() else None,
        "n_abnormal_sensors": int(last["n_abnormal_sensors"]),
        "abnormal_sensors": [s for s in str(last["abnormal_sensors"]).split(",") if s],
        "sensor_deviations": deviations,
        "predicted_rul": float(last["predicted_rul"]),
        "rul_lower": float(last["rul_lower"]),
        "rul_upper": float(last["rul_upper"]),
        "rul_model": ctx.rul_model.name,
        "alerts": alerts,
        "open_alerts": _open_alerts(alerts, alert_engine.states.get(engine_id)),
        "score_history": scored[["cycle", "anomaly_score", "anomaly_flag", "predicted_rul", "rul_lower", "rul_upper"]].to_dict("list"),
    }
    event["priority"] = priority(event)
    trace = state.get("trace", []) + [{"agent": "Monitoring Agent", "summary":
        f"Scored {len(scored)} cycles; anomaly score {event['anomaly_score']:.3f} (threshold "
        f"{event['anomaly_threshold']:.3f}); predicted RUL {event['predicted_rul']:.0f} cycles; "
        f"{len(alerts)} alerts; priority {event['priority']}"}]
    return {"event": event, "trace": trace}
