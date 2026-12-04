"""Agent 6 - Reporting Agent.

Assembles a structured diagnostic investigation report from VERIFIED evidence only.
An optional LLM may write a short narrative summary from the same verified facts;
without an API key the summary is generated deterministically.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone

from agents.context import AgentContext
from agents.llm import GUARDRAIL_SYSTEM
from agents.validation import PROHIBITED_PHRASES
from core import config
from knowledge_base.safety import wrap_untrusted

PROHIBITED = ("This report does not contain, and must not be read as, an airworthiness decision, "
              "dispatch approval, repair instruction or return-to-service authorisation.")


def deterministic_summary(event, diagnosis, verification, routing) -> str:
    lead = diagnosis["hypotheses"][0]
    status = {c["hypothesis"]: c["status"] for c in verification["claim_status"]}
    depts = ", ".join(a["department"] for a in routing["assignments"])
    return (
        f"Simulated aircraft {event['aircraft_id']}, engine position {event['engine_position']} "
        f"({event['engine_serial']}) was investigated at operating cycle {event['cycle']}. The anomaly score "
        f"was {event['anomaly_score']:.3f} against a calibrated threshold of {event['anomaly_threshold']:.3f}, "
        f"with {event['n_abnormal_sensors']} sensors beyond {config.Z_THRESHOLD:.0f} baseline standard deviations. "
        f"The {event['rul_model'].replace('_', ' ')} model estimates {event['predicted_rul']:.0f} remaining "
        f"cycles (80% interval {event['rul_lower']:.0f}-{event['rul_upper']:.0f}). The leading hypothesis "
        f"({lead['id']}) is: {lead['title'].lower()}; verification status: {status.get(lead['id'], 'n/a')}. "
        f"Evidence confidence is {verification['evidence_confidence']}. Suggested reviewers: {depts}. "
        f"All findings require human review."
    )


def llm_summary(ctx: AgentContext, facts: dict, passages: list[dict]) -> str | None:
    if not ctx.use_llm or not ctx.llm.available:
        return None
    prompt = (
        "<facts>\n" + json.dumps(facts, indent=1, default=str) + "\n</facts>\n"
        + wrap_untrusted(passages[:4]) + "\n\n"
        "Write a 120-180 word executive summary of this simulated engine investigation for an "
        "engineering review board. Use only the facts. Name the leading hypothesis as a hypothesis, "
        "mention at least one alternative explanation, state the evidence confidence and that human "
        "review is required. No recommendations to repair, dispatch or return to service."
    )
    text = ctx.llm.generate(GUARDRAIL_SYSTEM, prompt, max_tokens=1200)
    if text and any(w in text.lower() for w in PROHIBITED_PHRASES + ("airworthy", "cleared for dispatch")):
        return None  # reject outputs that drift into prohibited territory
    return text


def run(state: dict, ctx: AgentContext) -> dict:
    event, diag = state["event"], state["diagnosis"]
    know, ver, routing = state["knowledge"], state["verification"], state["routing"]
    now = datetime.now(timezone.utc)
    report_id = "AHR-{}-{}-E{}-C{}".format(now.strftime("%Y%m%d%H%M%S"), event["aircraft_id"], event["engine_position"], event["cycle"])
    claim_status = {c["hypothesis"]: c for c in ver["claim_status"]}
    excluded = set(ver["excluded_passages"])
    references = []
    for q in know["queries"]:
        if not q["sufficient"]:
            continue
        for p in q["passages"]:
            if p["chunk_id"] in excluded:
                continue
            references.append({"purpose": q["purpose"], "citation": p["citation"], "score": p["score"],
                               "excerpt": p["text"][:400] + ("..." if len(p["text"]) > 400 else "")})

    degradation = [h for h in diag["hypotheses"] if h["kind"] == "degradation"]
    alternatives = [h for h in diag["hypotheses"] if h["kind"] == "alternative"]
    further = []
    for c in ver["claim_status"]:
        if c["status"] in {"partially supported", "weak - not excluded", "unsupported"}:
            further.append(f"{c['hypothesis']}: {c['status']} - " + "; ".join(c["reasons"]))
    further += [f"{chk['check']}: {chk['detail']}" for chk in ver["checks"] if chk["status"] != "pass"]
    further += know["insufficient_evidence"] and [f"Knowledge gap: {g}" for g in know["insufficient_evidence"]] or []

    facts = {
        "aircraft": event["aircraft_id"], "engine_position": event["engine_position"], "cycle": event["cycle"],
        "priority": event["priority"], "anomaly_score": round(event["anomaly_score"], 3),
        "threshold": round(event["anomaly_threshold"], 3), "predicted_rul": round(event["predicted_rul"]),
        "rul_interval_80": [round(event["rul_lower"]), round(event["rul_upper"])],
        "observations": diag["observations"][:6],
        "hypotheses": [{"id": h["id"], "title": h["title"], "status": claim_status[h["id"]]["status"]} for h in diag["hypotheses"]],
        "evidence_confidence": ver["evidence_confidence"],
        "departments": [a["department"] for a in routing["assignments"]],
    }
    passages = [p for q in know["queries"] if q["sufficient"] for p in q["passages"] if p["chunk_id"] not in excluded]
    summary = llm_summary(ctx, facts, passages)
    summary_source = "llm" if summary else "deterministic"
    if not summary:
        summary = deterministic_summary(event, diag, ver, routing)

    report = {
        "report_id": report_id,
        "generated_utc": now.isoformat(timespec="seconds"),
        "title": f"Diagnostic Investigation Report - {event['aircraft_id']} engine {event['engine_position']}",
        "aircraft_id": event["aircraft_id"],
        "engine_id": event["engine_id"],
        "engine_position": event["engine_position"],
        "engine_serial": event["engine_serial"],
        "measurement_source": event["measurement_source"],
        "cycle": event["cycle"],
        "event_id": event["event_id"],
        "priority": event["priority"],
        "summary": summary,
        "summary_source": summary_source,
        "observed_abnormal_behaviour": diag["observations"],
        "sensor_deviations": [
            {k: d[k] for k in ("label", "smoothed_value", "baseline_mean", "z")} for d in event["sensor_deviations"][:8]
        ],
        "historical_trends": [
            {"sensor": t["label"], "change_since_early_life": round(t["change_since_early_life"], 4),
             "change_in_baseline_sd": round(t["change_in_baseline_sd"], 2),
             "slope_per_cycle": round(t["slope_per_cycle"], 5), "trend_t": round(t["trend_t"], 1),
             "matches_learned_signature": t["matches_signature"]}
            for t in diag["sensor_trends"] if t["significant_change"]
        ],
        "ml_predictions": {
            "anomaly_model": "Isolation Forest + statistical baseline (fitted on early-life training cycles)",
            "anomaly_score": event["anomaly_score"], "anomaly_threshold": event["anomaly_threshold"],
            "anomaly_flag": event["anomaly_flag"], "persistent_anomaly": event["persistent_anomaly"],
            "first_anomalous_cycle": event["first_anomaly_cycle"],
            "rul_model": event["rul_model"], "predicted_rul": event["predicted_rul"],
            "rul_interval_80": [event["rul_lower"], event["rul_upper"]],
            "alerts": [{k: a[k] for k in ("cycle", "alert_type", "severity", "message")} for a in event["alerts"]],
        },
        "degradation_hypotheses": [{**h, "verification": claim_status[h["id"]]} for h in degradation],
        "alternative_explanations": [{**h, "verification": claim_status[h["id"]]} for h in alternatives],
        "verification": ver,
        "references": references,
        "reviewing_departments": routing["assignments"],
        "routing_note": routing["note"],
        "further_investigation": further or ["No outstanding evidence gaps identified by automated checks."],
        "limitations": [
            "Sensor data are simulated (NASA C-MAPSS FD001); aircraft and engine identifiers are fictional.",
            "FD001 contains one operating condition and one simulated fault mode (HPC degradation); behaviour outside these conditions is untested.",
            "Anomaly detection reports deviation from a healthy baseline; it does not identify a specific mechanical failure.",
            f"RUL target capped at {config.RUL_CAP} cycles during training; predictions above the cap are not meaningful.",
            "The 80% RUL interval is empirical (out-of-fold residuals); measured coverage on the test set is shown on the Predictive Maintenance page.",
            *know["limitations"],
        ],
        "human_review": {"status": "PENDING HUMAN REVIEW", "reviewer": None, "notes": None},
        "disclaimer": config.DISCLAIMER,
        "prohibited_use": PROHIBITED,
        "agent_trace": state.get("trace", []),
    }
    report["content_hash"] = hashlib.sha256(json.dumps(report, default=str, sort_keys=True).encode()).hexdigest()[:16]
    trace = state.get("trace", []) + [{"agent": "Reporting Agent", "summary": f"Report {report_id} generated ({summary_source} summary)"}]
    report["agent_trace"] = trace
    return {"report": report, "trace": trace}
