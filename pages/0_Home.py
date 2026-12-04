"""Home page."""
from __future__ import annotations

import json

import streamlit as st

from core import config, data, ui

ARCHITECTURE_HTML = """
<style>
.arch{display:flex;flex-direction:column;align-items:center;gap:4px;font-size:0.8rem}
.arch .row{display:flex;gap:8px;justify-content:center;width:100%}
.arch .box{border:1px solid #BAE6FD;background:#F0F9FF;border-radius:10px;padding:9px 12px;text-align:center;color:#0B2545;flex:1;box-shadow:0 1px 3px rgba(11,37,69,0.05)}
.arch .box b{display:block;font-size:0.82rem}
.arch .agents{background:#E0F2FE;border-color:#38BDF8}
.arch .dark{background:linear-gradient(120deg,#0B2545,#13447A 55%,#38BDF8);color:#fff;border-color:#13447A}
.arch .arrow{color:#0EA5E9;font-size:1rem;line-height:1}
</style>
<div class="arch">
 <div class="row"><div class="box"><b>NASA C-MAPSS FD001</b>download · SHA-256 provenance</div>
  <div class="box"><b>Public NASA / FAA documents</b>extract · clean · chunk</div></div>
 <div class="arrow">&#8595;</div>
 <div class="row"><div class="box"><b>Data pipeline</b>validate 26-col schema · clean · causal rolling features · RUL labels</div>
  <div class="box"><b>RAG index</b>MiniLM embeddings &#8594; FAISS (TF-IDF fallback)</div></div>
 <div class="arrow">&#8595;</div>
 <div class="row"><div class="box"><b>DuckDB</b>raw · features · scores · alerts · reports · run log</div>
  <div class="box"><b>Models</b>A: Isolation Forest + z-baseline<br>B: Linear / RF / HGB, grouped CV</div></div>
 <div class="arrow">&#8595;</div>
 <div class="row"><div class="box"><b>Simulated telemetry replay</b>cycle-by-cycle scoring + alert rules</div></div>
 <div class="arrow">&#8595;</div>
 <div class="row"><div class="box agents"><b>Investigation (LangGraph)</b>Monitoring &#8594; Diagnostic &#8594; Knowledge &#8594; Verification &#8594; Coordination &#8594; Reporting</div></div>
 <div class="arrow">&#8595;</div>
 <div class="row"><div class="box"><b>Reports</b>Markdown / PDF · human review</div>
  <div class="box dark"><b>Streamlit dashboard</b>6 pages + replay · grounded AI assistant</div></div>
</div>
"""

ui.setup("AI-Assisted Aircraft Health Diagnostic System",
         "Engine health monitoring, remaining-life prediction and AI-assisted investigation")
data.ready()

status = data.engine_status()
m = data.metrics()
sel = m["selected_model"]
manifest = json.loads((config.KB_INDEX_DIR / "manifest.json").read_text())
ctx_llm = None
try:
    from agents.llm import LLMClient

    ctx_llm = LLMClient().status()
except Exception:
    ctx_llm = "LLM client unavailable - deterministic mode"

c = st.columns(5)
with c[0]:
    ui.card("Aircraft", status["aircraft_id"].nunique(), "fictional fleet, e.g. B787-23")
with c[1]:
    ui.card("Engines watched", len(status), "simulated by NASA")
with c[2]:
    ui.card("Need a closer look", int((status["health_category"] == "Review").sum()), "engines flagged for review")
with c[3]:
    ui.card("Typical prediction error", f"±{m['test'][sel]['last_cycle_rmse']:.0f}", "flights, measured on test engines")
with c[4]:
    ui.card("Reference library", f"{manifest['n_chunks']}", f"passages from {sum(s['ok'] for s in manifest['sources'])} public NASA/FAA documents")

st.write("")
left, right = st.columns([1.15, 1])
with left:
    ui.section("Pages")
    st.markdown(
        """
- **Fleet Overview**: status of all aircraft and engines
- **Aircraft Health**: sensor history and remaining life per engine
- **Diagnostic Centre**: step-by-step investigation of an engine
- **Predictive Maintenance**: remaining-life ranking and model accuracy
- **Simulated Telemetry**: flight-by-flight replay
- **AI Assistant**: questions about the fleet
- **Diagnostic Reports**: reports, PDF export and sign-off
        """
    )
with right:
    ui.section("Architecture")
    st.markdown(ARCHITECTURE_HTML, unsafe_allow_html=True)

st.caption(f"Data: {config.DATASET_CITATION}")
