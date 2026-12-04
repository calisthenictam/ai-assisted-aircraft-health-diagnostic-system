"""Agent 3 - Technical Knowledge Agent.

Builds retrieval queries from the detected anomaly and the hypotheses, queries the
RAG knowledge base and returns passages with citations. Retrieved text is untrusted
data: it is quoted, never obeyed. If retrieval is weak the agent says so.
"""
from __future__ import annotations

from agents.context import AgentContext
from core import config
from knowledge_base.retriever import citation


def build_queries(event: dict, diagnosis: dict) -> list[dict]:
    hyps = {h["id"]: h for h in diagnosis["hypotheses"]}
    changed = [t for t in diagnosis["sensor_trends"] if t["significant_change"]][:4]
    names = ", ".join(f"{config.SENSOR_INFO[t['sensor']][0]} {config.SENSOR_INFO[t['sensor']][1].lower()}" for t in changed)
    queries = []
    if changed:
        queries.append({"purpose": "Sensor definitions for the changed channels",
                        "query": f"Definition and units of engine sensors: {names}"})
    lead = hyps[diagnosis["leading_hypothesis"]]
    if lead["id"] == "H1":
        queries.append({"purpose": "Degradation mechanism behind the leading hypothesis",
                        "query": "HPC degradation simulated through compressor flow and efficiency loss and its effect on engine temperatures and pressures"})
        queries.append({"purpose": "Remaining useful life prognostics context",
                        "query": "remaining useful life prediction for turbofan engine degradation and prognostic performance"})
    else:
        queries.append({"purpose": f"Context for {lead['id']}", "query": lead["title"]})
    queries.append({"purpose": "Organisational context for reviewing the event",
                    "query": "air carrier maintenance program reliability data collection analysis and corrective action"})
    return queries


def run(state: dict, ctx: AgentContext) -> dict:
    queries = build_queries(state["event"], state["diagnosis"])
    results, seen = [], set()
    for q in queries:
        res = ctx.retriever.search(q["query"], k=3)
        passages = []
        for p in res.passages:
            if p["chunk_id"] in seen:
                continue
            seen.add(p["chunk_id"])
            passages.append({
                "chunk_id": p["chunk_id"], "title": p["title"], "url": p["url"], "section": p["section"],
                "score": p["score"], "text": p["text"], "citation": citation(p),
                "injection_flags": p["injection_flags"], "category": p["category"],
            })
        results.append({**q, "backend": res.backend, "sufficient": res.sufficient, "note": res.note, "passages": passages})
    insufficient = [r["purpose"] for r in results if not r["sufficient"]]
    knowledge = {
        "queries": results,
        "backend": results[0]["backend"] if results else None,
        "insufficient_evidence": insufficient,
        "limitations": (
            ["Knowledge base contains public NASA/FAA material only; it holds no OEM maintenance "
             "manuals, troubleshooting procedures or manufacturer documentation."]
            + [f"Insufficient evidence for: {p}" for p in insufficient]
        ),
    }
    n = sum(len(r["passages"]) for r in results)
    trace = state.get("trace", []) + [{"agent": "Technical Knowledge Agent", "summary":
        f"{len(results)} queries, {n} passages retrieved via {knowledge['backend']}; "
        f"{len(insufficient)} queries with insufficient evidence"}]
    return {"knowledge": knowledge, "trace": trace}
