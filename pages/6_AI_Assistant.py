"""Page 5 - AI Assistant grounded in application data."""
from __future__ import annotations

import streamlit as st

from core import data, ui

ui.setup("AI Assistant", "Questions about the fleet, answered from app data")
data.ready()
ctx = data.agent_context()

with st.sidebar:
    st.markdown("### Assistant settings")
    use_llm = st.toggle("Let an LLM word the answers", value=ctx.llm.available, disabled=not ctx.llm.available,
                        help="Optional. The facts always come from the app; the LLM only rewrites them in plain language.")
    ctx.use_llm = use_llm
    st.caption(ctx.llm.status())
    if ctx.llm.last_error:
        st.caption(f"Last AI issue: {ctx.llm.last_error}")
    if st.button("Clear conversation"):
        st.session_state.pop("chat", None)
        st.session_state.pop("chat_memory", None)

from agents.assistant import answer, polish  # noqa: E402

chat = st.session_state.setdefault("chat", [])
memory = st.session_state.setdefault("chat_memory", {})

SUGGESTIONS = ["Which engines need attention?", "Why was B787-23 flagged?",
               "Which sensor readings have changed?", "What evidence supports this?",
               "Who should review this case?", "What is T30?", "How accurate are the predictions?"]
cols = st.columns(4)
clicked = None
for i, s in enumerate(SUGGESTIONS):
    if cols[i % 4].button(s, use_container_width=True, key=f"sugg{i}"):
        clicked = s

for msg in chat:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("table") is not None:
            st.dataframe(msg["table"], hide_index=True, use_container_width=True)
        if msg.get("meta"):
            st.caption(msg["meta"])

prompt = st.chat_input("Ask a question, e.g. \"How many flights does B787-23 engine 2 have left?\"") or clicked
if prompt:
    chat.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        with st.spinner("Looking it up..."):
            ans = polish(answer(prompt, ctx, memory), prompt, ctx)
        st.markdown(ans.text)
        if ans.table is not None:
            st.dataframe(ans.table, hide_index=True, use_container_width=True)
        meta = f"intent: {ans.intent}" + (f" · entity: {ans.entity['aircraft_id']} engine {ans.entity['position']}" if ans.entity else "") \
            + (" · phrased by LLM from computed facts" if ans.llm_used else " · deterministic answer")
        st.caption(meta)
    chat.append({"role": "assistant", "content": ans.text, "table": ans.table, "meta": meta})
