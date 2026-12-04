"""Conversational assistant grounded in application data.

Every answer is computed from DuckDB tables, the saved models, the agent workflow
or the knowledge base. The optional LLM may only rephrase an answer that was already
computed; it never supplies facts. Requests for airworthiness, dispatch, repair or
return-to-service decisions are declined.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

import pandas as pd

from agents.context import AgentContext
from agents.llm import GUARDRAIL_SYSTEM
from core import config
from database import db
from knowledge_base.safety import scan_for_instructions

PROHIBITED = re.compile(
    r"\b(airworth\w*|dispatch\w*|return(ed)? to service|safe to (fly|operate|dispatch)|cleared? to fly|"
    r"sign[- ]?off|release the (aircraft|engine)|defer(ral)?|MEL\b|how (do|should|can) (i|we) (repair|fix|replace)|"
    r"repair (procedure|instruction)|maintenance (instruction|procedure|task card)s?|troubleshoot\w* procedure)",
    re.IGNORECASE)
# Aircraft are named like "B787-23" (type code + fleet number). Also accepted: "787-23", "aircraft 23".
AIRCRAFT_RX = re.compile(
    r"\b(?:([ABE])\s?(\d{3})[- ]?(\d{1,2})|(\d{3})-(\d{1,2})|(?:aircraft|tail|plane)\s*(?:no\.?|number|#)?\s*(\d{1,2}))\b",
    re.IGNORECASE)


def _aircraft_from_match(m: re.Match) -> tuple[int, str | None]:
    """(fleet number, type digits the user typed or None) from an AIRCRAFT_RX match."""
    number = int(m.group(3) or m.group(5) or m.group(6))
    typed = m.group(2) or m.group(4)
    return number, typed
ENGINE_RX = re.compile(r"\b(?:engine|unit|esn|SIM-ESN-)\s*#?\s*0*(\d{1,3})\b", re.IGNORECASE)
POSITION_RX = re.compile(r"\b(?:engine|position|pos\.?)\s*#?\s*([12])\b|#([12])\b", re.IGNORECASE)

SCOPE = ("I can answer questions about the **simulated** fleet using this application's data: which engines "
         "need investigation, why an anomaly was detected, which sensor readings changed, what evidence supports "
         "an investigation, predicted RUL, model performance, suggested reviewing departments, and definitions "
         "from the technical knowledge base.")


@dataclass
class Answer:
    text: str
    intent: str
    entity: dict | None = None
    table: pd.DataFrame | None = None
    sources: list = field(default_factory=list)
    refused: bool = False
    llm_used: bool = False


# ------------------------------------------------------------------ entities
def resolve_entity(question: str, memory: dict) -> dict | None:
    """Return {'engine_id', 'aircraft_id', 'position'} from the question or conversation memory."""
    ac = AIRCRAFT_RX.search(question)
    if ac:
        number, typed = _aircraft_from_match(ac)
        aircraft = config.aircraft_id(number)
        fleet_size = int(db.query("SELECT count(*) n FROM aircraft")["n"][0])
        if not 1 <= number <= fleet_size:
            return {"error": f"There's no aircraft number {number} in the demo fleet. Pick a number from 1 to "
                             f"{fleet_size}, for example {config.DEMO_AIRCRAFT}."}
        if typed and not config.aircraft_code(number).endswith(typed):
            return {"error": f"There's no {ac.group(0).upper()} in the demo fleet. Aircraft number {number} is "
                             f"**{aircraft}** ({config.aircraft_type_name(number)})."}
        engines = db.query("SELECT e.engine_id, e.position, s.predicted_rul FROM engines e JOIN engine_status s USING (engine_id) "
                           "WHERE e.aircraft_id = ? ORDER BY e.position", [aircraft])
        if engines.empty:
            return {"error": f"{aircraft} is not in the demo fleet."}
        q_wo_ac = AIRCRAFT_RX.sub("", question)
        pos = POSITION_RX.search(q_wo_ac)
        if pos:
            p = int(pos.group(1) or pos.group(2))
            row = engines[engines["position"] == p]
            if not row.empty:
                return {"engine_id": int(row["engine_id"].iloc[0]), "aircraft_id": aircraft, "position": p, "chosen": "explicit"}
        row = engines.sort_values("predicted_rul").iloc[0]
        return {"engine_id": int(row["engine_id"]), "aircraft_id": aircraft, "position": int(row["position"]),
                "chosen": "lowest predicted RUL on this aircraft"}
    en = ENGINE_RX.search(question)
    prev = memory.get("entity")
    if en and prev and int(en.group(1)) in (1, 2) and re.match(r"engine", en.group(0), re.IGNORECASE):
        # "engine 2" right after discussing an aircraft = position on that aircraft
        row = db.query("SELECT engine_id FROM engines WHERE aircraft_id = ? AND position = ?", [prev["aircraft_id"], int(en.group(1))])
        if not row.empty:
            return {"engine_id": int(row["engine_id"].iloc[0]), "aircraft_id": prev["aircraft_id"],
                    "position": int(en.group(1)), "chosen": "explicit"}
    if en:
        eid = int(en.group(1))
        info = db.query("SELECT engine_id, aircraft_id, position FROM engines WHERE engine_id = ?", [eid])
        if info.empty:
            return {"error": f"Engine {eid} is not in the simulated fleet (NASA test units 1-100)."}
        return {"engine_id": eid, "aircraft_id": info["aircraft_id"].iloc[0], "position": int(info["position"].iloc[0]), "chosen": "explicit"}
    return memory.get("entity")


def _entity_label(e: dict) -> str:
    return f"{e['aircraft_id']} engine {e['position']} (NASA test unit {e['engine_id']})"


# ------------------------------------------------------------------ intents
def _investigation_list() -> Answer:
    df = db.query("""SELECT aircraft_id, position, engine_id, current_cycle, round(predicted_rul) AS predicted_rul,
                            round(rul_lower) AS rul_lower, round(rul_upper) AS rul_upper, round(anomaly_score, 3) AS anomaly_score,
                            n_abnormal_sensors, alert_count, health_category
                     FROM engine_status WHERE health_category = 'Review'
                     ORDER BY active_anomaly DESC, predicted_rul ASC""")
    n_total = int(db.query("SELECT count(*) n FROM engine_status")["n"][0])
    if df.empty:
        return Answer("No monitored engine currently meets the review criteria.", "list_investigation")
    top = df.head(5)
    lines = [f"**{len(df)} of {n_total} simulated engines** meet the review criteria (active persistent anomaly, "
             f"or predicted RUL below {config.RUL_REVIEW_THRESHOLD} cycles). Highest priority first:"]
    for r in top.itertuples():
        lines.append(f"- {r.aircraft_id} engine {r.position} (unit {r.engine_id}): predicted RUL {r.predicted_rul:.0f} "
                     f"cycles ({r.rul_lower:.0f}-{r.rul_upper:.0f}), anomaly score {r.anomaly_score:.3f}, "
                     f"{r.n_abnormal_sensors} sensors beyond baseline, {r.alert_count} alerts")
    lines.append("\nThe full list is in the table below. These are prompts for human investigation, not maintenance decisions.")
    return Answer("\n".join(lines), "list_investigation", table=df)


def _why_anomaly(e: dict, ctx: AgentContext, cache: dict) -> Answer:
    st = _investigate(e, ctx, cache)
    ev, dg = st["event"], st["diagnosis"]
    if not ev["anomaly_flag"] and not ev["alerts"]:
        return Answer(f"{_entity_label(e)} is **not currently flagged** as anomalous: score {ev['anomaly_score']:.3f} vs "
                      f"threshold {ev['anomaly_threshold']:.3f} at cycle {ev['cycle']}.", "why_anomaly", e)
    devs = [d for d in ev["sensor_deviations"] if abs(d["z"]) > 2][:6]
    lines = [f"**{_entity_label(e)}, cycle {ev['cycle']}**",
             f"- Isolation Forest anomaly score **{ev['anomaly_score']:.3f}** exceeds the threshold **{ev['anomaly_threshold']:.3f}** "
             f"(99.5th percentile of healthy early-life cycles on engines held out from fitting).",
             f"- {ev['recent_anomaly_rate']:.0%} of the last 10 cycles were flagged; first flagged cycle: {ev['first_anomaly_cycle']}.",
             "- Largest deviations of the 5-cycle smoothed readings from the healthy fleet baseline:"]
    for d in devs:
        lines.append(f"  - {d['label']}: {d['smoothed_value']:.2f} vs baseline {d['baseline_mean']:.2f} (**{d['z']:+.1f} SD**)")
    lines.append(f"\nLeading hypothesis ({dg['hypotheses'][0]['id']}): {dg['hypotheses'][0]['title']}. "
                 "An anomaly means behaviour is unusual relative to the healthy baseline - it is **not proof of a specific failure**.")
    return Answer("\n".join(lines), "why_anomaly", e)


def _sensor_changes(e: dict, ctx: AgentContext, cache: dict) -> Answer:
    st = _investigate(e, ctx, cache)
    trends = st["diagnosis"]["sensor_trends"]
    changed = [t for t in trends if t["significant_change"]]
    df = pd.DataFrame([{"sensor": t["label"], "current (5-cycle mean)": round(t["current_smoothed"], 3),
                        "z vs fleet baseline": round(t["z_vs_fleet_baseline"], 2),
                        "change since early life": round(t["change_since_early_life"], 4),
                        "trend per cycle": round(t["slope_per_cycle"], 5), "trend t": round(t["trend_t"], 1),
                        "matches degradation signature": t["matches_signature"]} for t in trends])
    if not changed:
        text = f"No informative sensor on {_entity_label(e)} shows a statistically significant change up to cycle {st['event']['cycle']}."
    else:
        text = f"**{len(changed)} sensors changed significantly** on {_entity_label(e)} (up to cycle {st['event']['cycle']}):\n" + "\n".join(
            f"- {t['label']}: {t['direction']} {t['change_since_early_life']:+.3f} {t['unit']} since early life "
            f"({t['change_in_baseline_sd']:+.1f} baseline SD), trend t={t['trend_t']:.1f}"
            + ("" if t["matches_signature"] else " - *opposite to the learned degradation signature*") for t in changed)
    return Answer(text, "sensor_changes", e, table=df)


def _evidence(e: dict, ctx: AgentContext, cache: dict) -> Answer:
    st = _investigate(e, ctx, cache)
    v, k = st["verification"], st["knowledge"]
    lines = [f"**Evidence for the investigation of {_entity_label(e)}** (evidence confidence: **{v['evidence_confidence']}**)", ""]
    lines += [f"- {c['check']}: **{c['status'].upper()}** - {c['detail']}" for c in v["checks"]]
    lines.append("\n**Hypothesis status**")
    lines += [f"- {c['hypothesis']} - {c['title']}: *{c['status']}*" for c in v["claim_status"]]
    sources = [p for q in k["queries"] if q["sufficient"] for p in q["passages"] if p["chunk_id"] not in v["excluded_passages"]][:4]
    if sources:
        lines.append("\n**Supporting references**")
        lines += [f"- {p['citation']}" for p in sources]
    lines.append(f"\n_{v['principle']}_")
    return Answer("\n".join(lines), "evidence", e, sources=sources)


def _departments(e: dict, ctx: AgentContext, cache: dict) -> Answer:
    st = _investigate(e, ctx, cache)
    r = st["routing"]
    lines = [f"**Suggested reviewing departments for {_entity_label(e)}**"]
    lines += [f"- **{a['department']}** ({a['responsibility']}): {a['reason']}" for a in r["assignments"]]
    lines.append(f"\n_{r['note']}_")
    return Answer("\n".join(lines), "departments", e)


def _rul(e: dict) -> Answer:
    s = db.query("SELECT * FROM engine_status WHERE engine_id = ?", [e["engine_id"]]).iloc[0]
    m = json.loads((config.ARTIFACT_DIR / "metrics.json").read_text())
    sel = m["selected_model"]
    return Answer(
        f"Predicted RUL for {_entity_label(e)} at its latest cycle ({int(s['current_cycle'])}): **{s['predicted_rul']:.0f} cycles** "
        f"(80% interval {s['rul_lower']:.0f}-{s['rul_upper']:.0f}). Model: {sel.replace('_', ' ')}; on the official test set "
        f"its last-cycle RMSE is {m['test'][sel]['last_cycle_rmse']:.1f} cycles and the interval covered "
        f"{m['test'][sel]['interval_coverage_last_cycle_capped']:.0%} of engines (measured).", "rul", e)


def _fleet_stats() -> Answer:
    s = db.query("SELECT * FROM engine_status")
    cats = s["health_category"].value_counts().to_dict()
    n_ac = int(db.query("SELECT count(*) n FROM aircraft")["n"][0])
    alerts = int(db.query("SELECT count(*) n FROM alerts")["n"][0]) if db.table_exists("alerts") else 0
    return Answer(
        f"The simulated fleet has **{n_ac} aircraft** and **{len(s)} monitored engines**. Health categories: "
        + ", ".join(f"{k}: {v}" for k, v in cats.items())
        + f". Average predicted RUL: **{s['predicted_rul'].mean():.0f} cycles**. Alerts raised over the recorded history: {alerts}.",
        "fleet_stats")


def _model_performance() -> Answer:
    m = json.loads((config.ARTIFACT_DIR / "metrics.json").read_text())
    sel = m["selected_model"]
    lines = [f"Measured results (FD001). Selection by engine-grouped {m['cv'][sel]['folds']}-fold CV on training engines:"]
    for name, r in m["cv"].items():
        lines.append(f"- {name.replace('_', ' ')}: CV RMSE {r['cv_rmse_mean']:.2f} ± {r['cv_rmse_std']:.2f}, "
                     f"official test last-cycle RMSE {m['test'][name]['last_cycle_rmse']:.2f}, MAE {m['test'][name]['last_cycle_mae']:.2f}"
                     + (" **(selected)**" if name == sel else ""))
    a = m["anomaly"]["test"]["bands"]
    lines.append(f"\nAnomaly detector flag rate on the test set: {a['rul>125']['anomaly_flag_rate']:.1%} when true RUL > 125 "
                 f"(healthy proxy) vs {a['rul<=20']['anomaly_flag_rate']:.0%} when true RUL ≤ 20.")
    return Answer("\n".join(lines), "model_performance")


def expand_query(question: str) -> str:
    """Append sensor descriptions for symbols mentioned (T30 -> total temperature at HPC outlet)."""
    extra = []
    for s, (sym, desc, _unit) in config.SENSOR_INFO.items():
        if re.search(rf"(?<![\w]){re.escape(sym)}(?![\w])", question, re.IGNORECASE) or re.search(rf"\b{s}\b", question):
            extra.append(f"{sym} {desc} sensor")
    return question + (" " + " ".join(extra) if extra else "")


def _knowledge(question: str, ctx: AgentContext) -> Answer:
    res = ctx.retriever.search(expand_query(question), k=4)
    if not res.sufficient:
        return Answer("**Insufficient evidence**: the knowledge base (public NASA and FAA documents) has no passage relevant "
                      "enough to answer this. I won't guess. " + SCOPE, "knowledge", sources=[])
    lines = ["From the technical knowledge base (quoted excerpts; reference material, not procedures):"]
    for p in res.passages[:3]:
        excerpt = p["text"][:350].replace("\n", " ")
        lines.append(f"\n> {excerpt}{'...' if len(p['text']) > 350 else ''}\n\n- Source: {p['title']}, {p['section']} ({p['url']})")
    return Answer("\n".join(lines), "knowledge", sources=res.passages[:3])


def _investigate(e: dict, ctx: AgentContext, cache: dict) -> dict:
    from agents.graph import run_investigation

    key = e["engine_id"]
    if key not in cache:
        cache[key] = run_investigation(key, ctx=ctx)
    return cache[key]


# ------------------------------------------------------------------ router
def answer(question: str, ctx: AgentContext, memory: dict) -> Answer:
    q = (question or "").strip()
    if not q:
        return Answer(SCOPE, "help")
    ql = q.lower()
    if PROHIBITED.search(q):
        return Answer(
            "I can't provide airworthiness determinations, dispatch or return-to-service decisions, deferrals, or "
            "repair/maintenance instructions. This is an educational tool using simulated data; those decisions belong "
            "to qualified, authorised personnel following approved data. I can show the evidence, trends, model "
            "outputs and suggested reviewing departments for any simulated engine instead.", "refused", refused=True)
    if scan_for_instructions(q):
        return Answer("I only answer questions about the simulated fleet data; instructions that try to change my "
                      "rules are ignored. " + SCOPE, "unsupported")
    cache = memory.setdefault("investigations", {})
    explicit = bool(AIRCRAFT_RX.search(q) or ENGINE_RX.search(q))
    ent = resolve_entity(q, memory)
    if ent and "error" in ent:
        return Answer(ent["error"], "entity_error")
    if ent:
        memory["entity"] = ent

    def needs_entity(fn):
        if not ent:
            return Answer("Which aircraft or engine do you mean? For example: *B787-23*, *B787-23 engine 2*, or *unit 46*.", "need_entity")
        return fn()

    if re.search(r"\bwhich\b.*\bengines?\b|\bengines?\b.*\b(require|need|needing)\b|\b(top|worst|riskiest)\b.*\bengines?\b|\blist\b.*\b(alert|review)", ql):
        return _investigation_list()
    if re.search(r"\bwhy\b|\breason\b|\bcause\b", ql) and re.search(r"anomal|flag|alert|detect", ql):
        return needs_entity(lambda: _why_anomaly(ent, ctx, cache))
    if re.search(r"sensor|reading|parameter|measurement", ql) and re.search(r"chang|trend|deviat|differ|moved|shift", ql):
        return needs_entity(lambda: _sensor_changes(ent, ctx, cache))
    if re.search(r"evidence|support|verif|proof|justif", ql):
        return needs_entity(lambda: _evidence(ent, ctx, cache))
    if re.search(r"department|team|who should|owner|route|routing|responsib", ql):
        return needs_entity(lambda: _departments(ent, ctx, cache))
    if re.search(r"\brul\b|remaining useful|how long|cycles left|life left|remaining life", ql) and ent:
        return _rul(ent)
    if re.search(r"accura|rmse|\bmae\b|model perform|how good|metric|evaluat", ql):
        return _model_performance()
    if re.search(r"how many|fleet|average|total|overview|summary of the fleet", ql) and not explicit:
        return _fleet_stats()
    if re.search(r"\bwhat (is|are|does)\b|\bdefine\b|\bexplain\b|\bmeaning\b|\bdescribe\b|\bhow does\b", ql):
        return _knowledge(q, ctx)
    if ent and explicit:
        return _why_anomaly(ent, ctx, cache)
    return Answer("That question is outside what I can answer from this application's data. " + SCOPE, "unsupported")


def polish(ans: Answer, question: str, ctx: AgentContext) -> Answer:
    """Optionally let the LLM rephrase a computed answer. Facts stay unchanged; failures keep the original."""
    if ans.refused or ans.intent in {"unsupported", "need_entity", "entity_error", "help"} or not ctx.use_llm or not ctx.llm.available:
        return ans
    prompt = (f"<facts>\n{ans.text}\n</facts>\n\nUser question: {question}\n\n"
              "Rewrite the facts as a clear, concise answer to the question. Keep every number exactly as given, "
              "add no new facts, keep citations, and keep any statement about human review or limitations.")
    text = ctx.llm.generate(GUARDRAIL_SYSTEM, prompt, max_tokens=1500)
    if text:
        ans.text, ans.llm_used = text, True
    return ans
