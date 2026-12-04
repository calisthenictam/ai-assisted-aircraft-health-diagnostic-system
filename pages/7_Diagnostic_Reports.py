"""Page 6 - Diagnostic Reports: generate, review and export."""
from __future__ import annotations

import re

import streamlit as st

from core import config, data, ui
from reports.generator import REVIEW_STATES, list_reports, load_report, save_report, to_markdown, to_pdf, update_review

ui.setup("Diagnostic Reports", "Investigation reports and sign-off")
data.ready()

status = data.engine_status()
status["label"] = status.apply(data.engine_label, axis=1)

with st.expander("Create a new report", expanded=list_reports().empty):
    c1, c2, c3 = st.columns([2.2, 1.6, 1])
    ids = status.sort_values(["health_category", "predicted_rul"])["engine_id"].tolist()
    demo = int(status[(status["aircraft_id"] == config.DEMO_AIRCRAFT) & (status["position"] == 2)]["engine_id"].iloc[0])
    eid = c1.selectbox("Engine", ids, index=ids.index(demo), format_func=lambda i: status.set_index("engine_id")["label"][i])
    max_c = int(status.loc[status["engine_id"] == eid, "current_cycle"].iloc[0])
    cyc = c2.number_input("As of flight number", 10, max_c, max_c)
    if c3.button("Create report", type="primary", use_container_width=True):
        from agents.graph import run_investigation

        with st.spinner("Investigating..."):
            st_ = run_investigation(eid, int(cyc), ctx=data.agent_context())
            save_report(st_["report"])
        st.session_state["report_sel"] = st_["report"]["report_id"]
        st.success(f"Report {st_['report']['report_id']} is ready")

reps = list_reports()
if reps.empty:
    st.info("No reports yet.")
    st.stop()

ui.section("All reports")
f1, f2 = st.columns(2)
ac_f = f1.multiselect("Aircraft", sorted(reps["aircraft_id"].unique()))
st_f = f2.multiselect("Review status", REVIEW_STATES)
view = reps
if ac_f:
    view = view[view["aircraft_id"].isin(ac_f)]
if st_f:
    view = view[view["review_status"].isin(st_f)]
st.dataframe(view[["report_id", "generated_utc", "aircraft_id", "engine_position", "cycle", "priority",
                   "evidence_confidence", "review_status", "reviewer", "reviewed_utc"]], hide_index=True, use_container_width=True,
             column_config={"report_id": "Report", "generated_utc": "Created (UTC)", "aircraft_id": "Aircraft",
                            "engine_position": "Engine", "cycle": "Flight", "priority": "Priority",
                            "evidence_confidence": "Confidence", "review_status": "Review status",
                            "reviewer": "Reviewer", "reviewed_utc": "Reviewed (UTC)"})

ids = view["report_id"].tolist()
if not ids:
    st.stop()
default = st.session_state.get("report_sel")
rid = st.selectbox("Open report", ids, index=ids.index(default) if default in ids else 0)
rep = load_report(rid)
md = to_markdown(rep)

d1, d2, d3 = st.columns([1, 1, 3])
d1.download_button("Download Markdown", md, file_name=f"{rid}.md", mime="text/markdown", use_container_width=True)
d2.download_button("Download PDF", to_pdf(rep), file_name=f"{rid}.pdf", mime="application/pdf", use_container_width=True)

left, right = st.columns([2.2, 1])
with left:
    with st.container(border=True, height=720):
        # show the report's headings two levels smaller so they fit inside the page
        st.markdown(re.sub(r"^(#{1,4}) ", lambda h: "#" * min(len(h.group(1)) + 2, 6) + " ", md, flags=re.MULTILINE))
with right:
    ui.section("Sign-off")
    hr = rep["human_review"]
    st.markdown(f"Current status: **{hr['status']}**")
    with st.form("review"):
        new_status = st.selectbox("Status", REVIEW_STATES, index=REVIEW_STATES.index(hr["status"]) if hr["status"] in REVIEW_STATES else 0)
        reviewer = st.text_input("Your name or initials", value=hr.get("reviewer") or "")
        notes = st.text_area("Review notes", value=hr.get("notes") or "", height=160)
        if st.form_submit_button("Save review", type="primary"):
            if not reviewer.strip():
                st.error("Please add your name or initials.")
            else:
                update_review(rid, new_status, reviewer, notes)
                st.success("Review recorded.")
                st.rerun()
