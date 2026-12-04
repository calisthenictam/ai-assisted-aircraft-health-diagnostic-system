"""Agent 4 - Verification Agent.

Cross-checks the investigation against independently re-derived evidence:
original sensor measurements (re-read from the raw table), machine-learning outputs
(re-scored), longer-horizon historical trends and the retrieved references.

Agreement between agents is NOT treated as evidence: every check here goes back to
source data, and consensus among agents adds nothing to a claim's status.
"""
from __future__ import annotations

import numpy as np

from agents.context import AgentContext
from agents.diagnostic import ols_trend
from core import config


def _check(name: str, status: str, detail: str) -> dict:
    return {"check": name, "status": status, "detail": detail}


def run(state: dict, ctx: AgentContext) -> dict:
    event, diag, know = state["event"], state["diagnosis"], state["knowledge"]
    raw = ctx.raw_history(event["engine_id"], event["cycle"])
    checks = []

    # 1. raw measurements: does the raw (unsmoothed, unprocessed) data show the claimed change?
    verified_sensors, failed_sensors = [], []
    for t in [t for t in diag["sensor_trends"] if t["significant_change"]]:
        s = t["sensor"]
        vals = raw[s].to_numpy(float)
        early, late = vals[:20].mean(), vals[-10:].mean()
        same_dir = np.sign(late - early) == (1 if t["direction"] == "up" else -1)
        (verified_sensors if same_dir else failed_sensors).append(s)
    checks.append(_check(
        "Raw sensor measurements", "pass" if not failed_sensors else "fail",
        f"{len(verified_sensors)} claimed sensor changes reproduced from raw values"
        + (f"; not reproduced: {', '.join(failed_sensors)}" if failed_sensors else "")))

    # 2. ML outputs: re-score the last observation independently
    feats = ctx.feature_history(event["engine_id"], event["cycle"]).tail(1)
    rescored = ctx.detector.score(feats).iloc[0]
    rul = float(ctx.rul_model.predict(feats)[0])
    ml_ok = abs(rescored["anomaly_score"] - event["anomaly_score"]) < 1e-9 and abs(rul - event["predicted_rul"]) < 1e-6
    checks.append(_check("Machine-learning outputs", "pass" if ml_ok else "fail",
                         f"Re-scored anomaly {rescored['anomaly_score']:.3f}, RUL {rul:.1f} (event: "
                         f"{event['anomaly_score']:.3f}, {event['predicted_rul']:.1f})"))

    # 3. model agreement (reported as consistency, not as proof)
    anomalous = event["anomaly_flag"]
    low_rul = event["predicted_rul"] < 2 * config.RUL_REVIEW_THRESHOLD
    if anomalous == low_rul:
        checks.append(_check("Consistency between anomaly and RUL models", "pass",
                             "Both models point the same way (they share input data, so this is consistency, not independent confirmation)"))
    else:
        checks.append(_check("Consistency between anomaly and RUL models", "warn",
                             f"Contradictory signals: anomaly flag={anomalous}, predicted RUL={event['predicted_rul']:.0f} cycles"))

    # 4. historical trend over a longer horizon (60 cycles) must agree with the short-window trend
    long = raw.tail(60)
    disagree = []
    for t in [t for t in diag["sensor_trends"] if t["significant_change"]]:
        slope, tstat = ols_trend(long["cycle"].to_numpy(float), long[t["sensor"]].to_numpy(float))
        if abs(tstat) >= 2 and np.sign(slope) != np.sign(t["slope_per_cycle"]) and abs(t["trend_t"]) >= 2:
            disagree.append(t["sensor"])
    checks.append(_check("Historical trend (60-cycle horizon)", "pass" if not disagree else "warn",
                         "Long-horizon trends agree with recent trends" if not disagree else
                         f"Long- and short-horizon trends disagree for {', '.join(disagree)}"))

    # 5. references: relevance, injection screening and lexical support
    passages = [p for q in know["queries"] for p in q["passages"]]
    flagged = [p for p in passages if p["injection_flags"]]
    usable = [p for p in passages if not p["injection_flags"]]
    sufficient_q = [q for q in know["queries"] if q["sufficient"]]
    checks.append(_check("Retrieved references", "pass" if sufficient_q and not flagged else ("warn" if sufficient_q else "fail"),
                         f"{len(usable)} usable passages; {len(know['queries']) - len(sufficient_q)} queries below relevance "
                         f"threshold; {len(flagged)} passages contained instruction-like text and were excluded"))

    # claim-level status
    claim_status = []
    for h in diag["hypotheses"]:
        reasons = []
        if h["kind"] == "degradation":
            ok_sensors = [s for s in h["sensors"] if s in verified_sensors]
            ref_support = [p for p in usable if any(k in p["text"].lower() for k in ("hpc", "compressor", "degradation", "efficiency"))]
            if len(ok_sensors) >= 4 and ml_ok and event["anomaly_flag"]:
                status = "supported" if ref_support else "partially supported"
            elif len(ok_sensors) >= 2:
                status = "partially supported"
            else:
                status = "unsupported"
            reasons.append(f"{len(ok_sensors)} signature sensors verified against raw data")
            reasons.append(f"{len(ref_support)} reference passages discuss compressor degradation/efficiency"
                           if ref_support else "no retrieved reference discusses the mechanism")
            if not event["anomaly_flag"]:
                reasons.append("anomaly model does not currently flag this engine")
        else:
            status = "supported" if h["strength"] >= 0.5 and h["supporting_evidence"] else (
                "weak - not excluded" if h["strength"] >= 0.2 else "not supported by current data")
            reasons.append(f"evidence strength {h['strength']:.2f}")
        claim_status.append({"hypothesis": h["id"], "title": h["title"], "status": status, "reasons": reasons})

    unsupported = [c for c in claim_status if c["status"] == "unsupported"]
    fails = [c for c in checks if c["status"] == "fail"]
    warns = [c for c in checks if c["status"] == "warn"]
    confidence = "low" if fails else ("moderate" if warns or not sufficient_q else "high")
    verification = {
        "checks": checks,
        "claim_status": claim_status,
        "unsupported_conclusions": [c["hypothesis"] for c in unsupported],
        "contradictions": [c["detail"] for c in warns],
        "excluded_passages": [p["chunk_id"] for p in flagged],
        "evidence_confidence": confidence,
        "principle": "Agreement between agents is not independent proof; every check above re-derives evidence from source data.",
    }
    trace = state.get("trace", []) + [{"agent": "Verification Agent", "summary":
        f"{len(checks)} checks: {len(checks) - len(fails) - len(warns)} pass, {len(warns)} warn, {len(fails)} fail; "
        f"evidence confidence {confidence}"}]
    return {"verification": verification, "trace": trace}
