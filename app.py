"""AI-Assisted Aircraft Health Diagnostic System - Streamlit entry point.

Run with:  streamlit run app.py
"""
from __future__ import annotations

import streamlit as st

PAGES = [
    st.Page("pages/0_Home.py", title="Home", icon=":material/flight:", default=True),
    st.Page("pages/1_Fleet_Overview.py", title="Fleet Overview", icon=":material/dashboard:"),
    st.Page("pages/2_Aircraft_Health.py", title="Aircraft Health", icon=":material/monitor_heart:"),
    st.Page("pages/3_Diagnostic_Centre.py", title="Diagnostic Centre", icon=":material/troubleshoot:"),
    st.Page("pages/4_Predictive_Maintenance.py", title="Predictive Maintenance", icon=":material/timeline:"),
    st.Page("pages/5_Simulated_Telemetry.py", title="Simulated Telemetry", icon=":material/sensors:"),
    st.Page("pages/6_AI_Assistant.py", title="AI Assistant", icon=":material/forum:"),
    st.Page("pages/7_Diagnostic_Reports.py", title="Diagnostic Reports", icon=":material/description:"),
]

st.navigation(PAGES).run()
