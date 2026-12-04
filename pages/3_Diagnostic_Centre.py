"""Page 3 - Diagnostic Centre: run and inspect the six-step investigation."""
from __future__ import annotations

import html

import pandas as pd
import streamlit as st

from core import charts, config, data, ui

ui.setup("Diagnostic Centre", "AI-assisted engine investigation")
data.ready()

status = data.engine_status()
status["label"] = status.apply(data.engine_label, axis=1)
labels = status.sort_values(["health_category", "predicted_rul"]).set_index("engine_id")["label"]

# ------------------------------------------------------------------ 1. choose what to investigate
req = st.session_state.pop("investigate", None)
demo_eid = int(status[(status["aircraft_id"] == config.DEMO_AIRCRAFT) & (status["position"] == 2)]["engine_id"].iloc[0])
default_eid = req["engine_id"] if req else st.session_state.get("diag_engine", demo_eid)
ids = list(labels.index)

ui.section("1. Choose an engine")
with st.container(border=True):
    c1, c2, c3 = st.columns([2.2, 1.6, 1])
    eid = c1.selectbox("Engine", ids, index=ids.index(default_eid), format_func=lambda i: labels[i],
                       help="Engines needing review are listed first.")
    max_cycle = int(status.loc[status["engine_id"] == eid, "current_cycle"].iloc[0])
    default_cycle = (req or {}).get("cycle") or max_cycle
    cycle = c2.slider("Investigate as of flight number", 10, max_cycle, min(default_cycle, max_cycle),
                      help="The investigation only uses data up to this flight, as if it were happening now.")
    c3.write("")
    run = c3.button("Run investigation", type="primary", use_container_width=True)
    row = status.loc[status["engine_id"] == eid].iloc[0]
    st.markdown(
        f"Current status: {ui.pill(row['health_category'], ui.STATUS[row['health_category']])} &nbsp; "
        f"**{row['predicted_rul']:.0f}** flights left &nbsp;·&nbsp; warning score **{row['anomaly_score']:.3f}**",
        unsafe_allow_html=True)
st.session_state["diag_engine"] = eid

with st.expander("All warnings across the fleet", expanded=False):
    alerts = data.q("SELECT * FROM alerts ORDER BY engine_id, cycle")
    st.dataframe(alerts[["aircraft_id", "engine_id", "cycle", "alert_type", "severity", "anomaly_score",
                         "abnormal_sensors", "predicted_rul", "message"]],
                 hide_index=True, use_container_width=True, height=260,
                 column_config={"aircraft_id": "Aircraft", "engine_id": "NASA engine no.", "cycle": "Flight",
                                "alert_type": "Warning", "severity": "Severity",
                                "anomaly_score": st.column_config.NumberColumn("Warning score", format="%.3f"),
                                "abnormal_sensors": "Unusual sensors",
                                "predicted_rul": st.column_config.NumberColumn("Flights left", format="%.0f"),
                                "message": "What happened"})

# ------------------------------------------------------------------ 2. the six agents
key = (eid, cycle)
if run or req:
    ctx = data.agent_context()
    from agents.graph import run_investigation

    with st.status("Investigating...", expanded=False) as s:
        result = run_investigation(eid, cycle, ctx=ctx)
        for t in result["trace"]:
            s.write(f"**{t['agent']}** - {t['summary']}")
        s.update(label="Investigation complete", state="complete")
    st.session_state["diag_result"] = {"key": key, "state": result}

res = st.session_state.get("diag_result")
done = bool(res and res["key"] == key)
ui.section("2. Investigation steps" + (" (finished)" if done else ""))
ui.agent_pipeline(res["state"]["trace"] if done else None)
if not done:
    st.info("Press **Run investigation** to start.")
    st.stop()

state = res["state"]
ev, dg, kn, ver, rt, rep = (state[k] for k in ("event", "diagnosis", "knowledge", "verification", "routing", "report"))

# ------------------------------------------------------------------ 3. result
from reports.generator import _bottom_line, save_report, to_pdf  # noqa: E402

ui.section("3. What they found")
ui.verdict(ev["priority"], _bottom_line(rep))

c = st.columns(5)
with c[0]:
    p_code, _, p_word = str(ev["priority"]).partition(" - ")
    ui.card("Priority", p_code, f"{p_word or 'priority'} · how urgent")
with c[1]:
    ui.card("Warning score", f"{ev['anomaly_score']:.3f}", f"warning line {ev['anomaly_threshold']:.3f}")
with c[2]:
    ui.card("Unusual sensors", ev["n_abnormal_sensors"], "well outside the healthy range")
with c[3]:
    ui.card("Flights left", f"{ev['predicted_rul']:.0f}", f"likely {ev['rul_lower']:.0f} to {ev['rul_upper']:.0f}")
with c[4]:
    ui.card("Confidence", str(ver["evidence_confidence"]).upper(), "after double-checking")
st.write("")

claim = {c["hypothesis"]: c for c in ver["claim_status"]}
n_pass = sum(c["status"] == "pass" for c in ver["checks"])
tabs = st.tabs(["Evidence", "Possible explanations", f"Double-checks ({n_pass}/{len(ver['checks'])} passed)",
                "References", "Who should review", "Report"])

with tabs[0]:
    left, right = st.columns([1, 1.2])
    with left:
        st.markdown("**Sensor deviation from healthy (SD)**")
        st.plotly_chart(charts.deviation_bars(ev["sensor_deviations"]), use_container_width=True)
    with right:
        st.markdown("**Observations**")
        for o in dg["observations"]:
            st.markdown(f"- {o}")
    changed = [t["sensor"] for t in dg["sensor_trends"] if t["significant_change"]]
    if changed:
        st.markdown("**Sensor trends**")
        pick = st.multiselect("Sensors to plot", changed, default=changed[:4], format_func=config.sensor_label)
        if pick:
            raw = data.q("SELECT * FROM raw_test WHERE engine_id = ? AND cycle <= ? ORDER BY cycle", (eid, cycle))
            det, _ = data.models()
            st.plotly_chart(charts.sensor_history(raw, pick, det, height=170), use_container_width=True)
    with st.expander("All sensor trends as a table"):
        trend_df = pd.DataFrame(dg["sensor_trends"])
        trend_df["matches"] = trend_df["direction"] == trend_df["signature_direction"]
        st.dataframe(trend_df[["label", "change_in_baseline_sd", "direction", "signature_direction", "matches",
                               "trend_t", "significant_change"]], hide_index=True, use_container_width=True,
                     column_config={"label": "Sensor",
                                    "change_in_baseline_sd": st.column_config.NumberColumn("Change (SD)", format="%+.2f"),
                                    "direction": "Moved", "signature_direction": "Worn engines move",
                                    "matches": "Matches wear pattern",
                                    "trend_t": st.column_config.NumberColumn("Trend strength", format="%.1f"),
                                    "significant_change": "Real change"})

with tabs[1]:
    st.caption(dg["note"])
    st.plotly_chart(charts.hypothesis_bars(dg["hypotheses"], {k: v["status"] for k, v in claim.items()}),
                    use_container_width=True)
    for h in dg["hypotheses"]:
        stt = claim[h["id"]]["status"]
        color = {"supported": ui.NAVY_2, "partially supported": ui.STATUS["Watch"]}.get(stt, ui.SLATE)
        with st.expander(f"{h['id']} · {h['title']}", expanded=h["id"] == dg["leading_hypothesis"]):
            st.markdown(ui.pill("Wear / degradation" if h["kind"] == "degradation" else "Alternative explanation",
                                ui.NAVY if h["kind"] == "degradation" else ui.SLATE) + " "
                        + ui.pill(stt, color) + " " + ui.pill(f"strength {h['strength']:.2f}", ui.ACCENT),
                        unsafe_allow_html=True)
            st.markdown(f"*{h['rationale']}*")
            ca, cb = st.columns(2)
            with ca:
                st.markdown("**Evidence for**")
                st.markdown("\n".join(f"- {e}" for e in h["supporting_evidence"]) or "_None found._")
            with cb:
                st.markdown("**Evidence against**")
                st.markdown("\n".join(f"- {e}" for e in h["contradicting_evidence"]) or "_None found._")
            st.caption("Double-check: " + "; ".join(claim[h["id"]]["reasons"]))

with tabs[2]:
    st.markdown(f"Evidence confidence: **{str(ver['evidence_confidence']).upper()}**")
    ui.checklist(ver["checks"])

with tabs[3]:
    for q in kn["queries"]:
        st.markdown(f"**{q['purpose']}** " + ("" if q["sufficient"] else ui.pill("not enough evidence", ui.STATUS["Watch"])),
                    unsafe_allow_html=True)
        if not q["sufficient"]:
            st.caption(q["note"])
            continue
        for p in q["passages"]:
            with st.expander(f"{p['title'][:90]} · {p['section'][:40]} · relevance {p['score']:.2f}"):
                if p["injection_flags"]:
                    st.warning(f"Instruction-like text detected ({', '.join(p['injection_flags'])}); excluded from evidence.")
                st.markdown(f"> {html.escape(' '.join(p['text'][:900].split()))}")
                st.markdown(f"[Open the source document]({p['url']}) · {p['section']}")

with tabs[4]:
    teams = rt["assignments"]
    cols = st.columns(min(len(teams), 3) or 1)
    for i, d in enumerate(teams):
        with cols[i % len(cols)]:
            ui.team_card(d["department"], d["role"], d["reason"], d["primary"])
            st.write("")
    st.caption(rt["note"])

with tabs[5]:
    st.markdown(rep["summary"])
    st.caption(f"{rep['prohibited_use']}")
    b1, b2, _ = st.columns([1, 1, 2])
    if b1.button("Save this report", type="primary", use_container_width=True):
        save_report(rep)
        st.success(f"Saved {rep['report_id']}")
    b2.download_button("Download PDF", to_pdf(rep), file_name=f"{rep['report_id']}.pdf", mime="application/pdf",
                       use_container_width=True)
    with st.expander("What each step found"):
        for t in state["trace"]:
            st.markdown(f"- **{t['agent']}**: {t['summary']}")
