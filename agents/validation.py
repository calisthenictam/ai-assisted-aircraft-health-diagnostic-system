"""Output contracts for each agent. A violation stops the graph instead of passing bad state on."""
from __future__ import annotations

import math

PROHIBITED_PHRASES = ("approved for dispatch", "return to service authorised", "return to service authorized",
                      "is airworthy", "cleared to fly", "replace the ", "repair the ")


class AgentOutputError(ValueError):
    pass


def _require(d: dict, keys: list[str], where: str):
    missing = [k for k in keys if k not in d]
    if missing:
        raise AgentOutputError(f"{where}: missing {missing}")


def _finite(x, where):
    if x is None or not math.isfinite(float(x)):
        raise AgentOutputError(f"{where}: non-finite value {x}")


def validate_node_output(node: str, out: dict) -> None:
    if node == "monitoring":
        e = out["event"]
        _require(e, ["event_id", "engine_id", "aircraft_id", "cycle", "anomaly_score", "anomaly_threshold",
                     "predicted_rul", "rul_lower", "rul_upper", "priority", "sensor_deviations"], "monitoring")
        for k in ("anomaly_score", "predicted_rul", "rul_lower", "rul_upper"):
            _finite(e[k], f"monitoring.{k}")
        if not (e["rul_lower"] <= e["predicted_rul"] <= e["rul_upper"]):
            raise AgentOutputError("monitoring: RUL outside its own interval")
    elif node == "diagnostic":
        d = out["diagnosis"]
        _require(d, ["observations", "hypotheses", "leading_hypothesis", "data_quality"], "diagnostic")
        if not any(h["kind"] == "alternative" for h in d["hypotheses"]):
            raise AgentOutputError("diagnostic: no alternative explanations considered")
        for h in d["hypotheses"]:
            _require(h, ["id", "title", "supporting_evidence", "contradicting_evidence", "strength"], "diagnostic.hypothesis")
            if not 0 <= h["strength"] <= 1:
                raise AgentOutputError(f"diagnostic: strength out of range for {h['id']}")
    elif node == "knowledge":
        k = out["knowledge"]
        _require(k, ["queries", "insufficient_evidence", "limitations"], "knowledge")
        for q in k["queries"]:
            for p in q["passages"]:
                _require(p, ["title", "url", "section", "citation"], "knowledge.passage")
    elif node == "verification":
        v = out["verification"]
        _require(v, ["checks", "claim_status", "evidence_confidence"], "verification")
        if v["evidence_confidence"] not in {"low", "moderate", "high"}:
            raise AgentOutputError("verification: invalid confidence level")
    elif node == "coordination":
        r = out["routing"]
        if not r["assignments"]:
            raise AgentOutputError("coordination: no department suggested")
    elif node == "reporting":
        rep = out["report"]
        _require(rep, ["report_id", "generated_utc", "aircraft_id", "engine_id", "priority",
                       "observed_abnormal_behaviour", "historical_trends", "ml_predictions",
                       "degradation_hypotheses", "alternative_explanations", "references",
                       "reviewing_departments", "further_investigation", "limitations", "human_review"], "reporting")
        text = (rep.get("summary") or "").lower()
        bad = [p for p in PROHIBITED_PHRASES if p in text]
        if bad:
            raise AgentOutputError(f"reporting: prohibited content {bad}")
        if rep["human_review"]["status"] != "PENDING HUMAN REVIEW":
            raise AgentOutputError("reporting: new reports must start pending human review")
