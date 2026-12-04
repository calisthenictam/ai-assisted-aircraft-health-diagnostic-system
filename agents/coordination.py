"""Agent 5 - Department Coordination Agent.

Suggests SIMULATED organisational ownership. These routings are illustrative for
this educational project and are not official manufacturer, airline or regulatory
procedures.
"""
from __future__ import annotations

from agents.context import AgentContext
from core import config
from database import db

DEPARTMENTS = {
    "Maintenance Control Centre": "Event coordination",
    "Powerplant Engineering": "Engine degradation investigation",
    "Reliability Engineering": "Recurring trends and fleet-level analysis",
    "Maintenance Planning": "Planning and scheduling review",
    "Data Engineering": "Sensor data quality problems",
}

ILLUSTRATIVE_NOTE = ("These team suggestions are illustrative examples for a made-up organisation, not official airline or "
                     "regulatory procedures. A person should confirm who actually reviews the case.")


def route(event: dict, diagnosis: dict, verification: dict, fleet_similar: int) -> list[dict]:
    hyps = {h["id"]: h for h in diagnosis["hypotheses"]}
    claims = {c["hypothesis"]: c["status"] for c in verification["claim_status"]}
    out = []

    def add(dept, role, reason, primary=False):
        out.append({"department": dept, "responsibility": DEPARTMENTS[dept], "role": role,
                    "reason": reason, "primary": primary})

    if event["anomaly_flag"] or event["open_alerts"] or event["priority"].startswith(("P1", "P2")):
        add("Maintenance Control Centre", "Coordinate event", f"{event['priority']} investigation event with "
            f"{len(event['open_alerts'])} open alert(s) requires coordination", primary=True)
    if claims.get("H1") in {"supported", "partially supported"}:
        add("Powerplant Engineering", "Lead technical investigation",
            f"Degradation hypothesis H1 is {claims['H1']} by verified multi-sensor trends", primary=True)
    if event["predicted_rul"] < config.RUL_REVIEW_THRESHOLD:
        add("Maintenance Planning", "Review planning options",
            f"Predicted RUL {event['predicted_rul']:.0f} cycles (80% interval {event['rul_lower']:.0f}-"
            f"{event['rul_upper']:.0f}) is below the {config.RUL_REVIEW_THRESHOLD}-cycle planning threshold")
    if diagnosis["data_quality"]["issues"] or hyps["H2"]["strength"] >= 0.5 or hyps["H5"]["strength"] >= 0.5:
        add("Data Engineering", "Check sensor data quality",
            "Data-quality or sensor-specific alternative explanation could not be excluded")
    if fleet_similar >= 5:
        add("Reliability Engineering", "Assess fleet-level trend",
            f"{fleet_similar} other monitored engines currently show the same anomaly pattern")
    if not out:
        add("Maintenance Control Centre", "Log for awareness", "No active alert; routine monitoring only")
    return out


def run(state: dict, ctx: AgentContext) -> dict:
    event = state["event"]
    try:
        fleet_similar = int(db.query(
            "SELECT count(*) AS n FROM engine_status WHERE active_anomaly AND engine_id <> ?",
            [event["engine_id"]])["n"].iloc[0])
    except Exception:
        fleet_similar = 0
    routing = {
        "assignments": route(event, state["diagnosis"], state["verification"], fleet_similar),
        "fleet_engines_with_active_anomaly": fleet_similar,
        "note": ILLUSTRATIVE_NOTE,
    }
    names = ", ".join(a["department"] for a in routing["assignments"])
    trace = state.get("trace", []) + [{"agent": "Department Coordination Agent", "summary": f"Suggested reviewers: {names}"}]
    return {"routing": routing, "trace": trace}
