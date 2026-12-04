"""Shared Streamlit look and feel: clean deep-blue to sky-blue aviation theme."""
from __future__ import annotations

import html

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

from core import config

APP_NAME = "AI-Assisted Aircraft Health Diagnostic System"
REPO_URL = "https://github.com/calisthenictam/ai-assisted-aircraft-health-diagnostic-system"

# Palette: deep blue -> sky blue. Names kept for backwards compatibility with pages/charts.
NAVY = "#0B2545"         # deep blue (text, headings)
NAVY_2 = "#13447A"       # mid blue
SKY = "#38BDF8"          # sky blue
SKY_LIGHT = "#E0F2FE"    # sky tint
SLATE = "#5A6B85"        # secondary text
SLATE_LIGHT = "#E3EAF3"  # borders / grid
WHITE = "#FFFFFF"
ACCENT = "#0EA5E9"       # interactive accent
GRADIENT = f"linear-gradient(120deg, {NAVY} 0%, {NAVY_2} 45%, #1E7FC4 75%, {SKY} 100%)"
STATUS = {"Normal": "#16A34A", "Watch": "#D97706", "Review": "#DC2626"}
SEVERITY = {"HIGH": "#DC2626", "MEDIUM": "#D97706", "LOW": "#16A34A"}

_CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stMarkdown, .stText, button, input, textarea {{
  font-family: 'Inter', 'Segoe UI', Helvetica, Arial, sans-serif; }}
.stApp {{ background: linear-gradient(180deg, #F5FAFF 0%, #FFFFFF 320px); }}
.block-container {{ padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1320px; }}
h1, h2, h3, h4 {{ color: {NAVY}; letter-spacing: -0.015em; font-weight: 700; }}
p, li {{ color: #1F2F46; }}

/* Sidebar: deep blue fading to sky */
[data-testid="stSidebar"] {{ background: linear-gradient(180deg, {NAVY} 0%, {NAVY_2} 60%, #1E6FB0 100%); }}
[data-testid="stSidebar"] * {{ color: #EAF4FF !important; }}
[data-testid="stSidebarNav"] a {{ border-radius: 8px; margin: 2px 6px; padding: 6px 10px; transition: background .15s; }}
[data-testid="stSidebarNav"] a:hover {{ background: rgba(56,189,248,0.18) !important; }}
[data-testid="stSidebarNav"] a[aria-current="page"] {{ background: rgba(56,189,248,0.28) !important;
  box-shadow: inset 3px 0 0 {SKY}; }}
[data-testid="stSidebar"] button, [data-testid="stSidebar"] [data-baseweb="select"] > div,
[data-testid="stSidebar"] input, [data-testid="stSidebar"] textarea {{
  background: rgba(255,255,255,0.08) !important; border-color: rgba(125,211,252,0.35) !important; }}
.ahai-side {{ background: rgba(255,255,255,0.07); border: 1px solid rgba(125,211,252,0.25); border-radius: 10px;
  padding: 10px 12px; font-size: 0.8rem; line-height: 1.45; margin-top: 8px; }}
.ahai-side b {{ color: #FFFFFF !important; }}
.ahai-side a {{ color: #7DD3FC !important; text-decoration: none; font-weight: 600; }}

/* Header banner */
.ahai-banner {{ background: {GRADIENT}; color: white; padding: 22px 26px; border-radius: 14px; margin-bottom: 12px;
  box-shadow: 0 8px 24px rgba(11,37,69,0.18); position: relative; overflow: hidden; }}
.ahai-banner::after {{ content: "✈"; position: absolute; right: 26px; top: 50%; transform: translateY(-50%) rotate(-12deg);
  font-size: 4.2rem; opacity: 0.14; }}
.ahai-banner h1 {{ color: white; margin: 0; font-size: 1.7rem; line-height: 1.2; }}
.ahai-banner p {{ color: #D6ECFF; margin: 6px 0 0 0; font-size: 0.95rem; max-width: 820px; }}

/* Disclaimer: present but quiet */
.ahai-disclaimer {{ background: {SKY_LIGHT}; border: 1px solid #BAE6FD; color: #0C4A6E; padding: 8px 14px;
  font-size: 0.78rem; border-radius: 10px; margin-bottom: 18px; }}

/* KPI cards */
.ahai-card {{ background: white; border: 1px solid {SLATE_LIGHT}; border-top: 3px solid {ACCENT}; border-radius: 12px;
  padding: 14px 16px; box-shadow: 0 2px 8px rgba(11,37,69,0.05); height: 100%; transition: box-shadow .15s, transform .15s; }}
.ahai-card:hover {{ box-shadow: 0 6px 18px rgba(14,165,233,0.15); transform: translateY(-1px); }}
.ahai-card .label {{ color: {SLATE}; font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.07em; font-weight: 600; }}
.ahai-card .value {{ color: {NAVY}; font-size: 1.85rem; font-weight: 700; line-height: 1.25; margin-top: 2px; }}
.ahai-card .sub {{ color: {SLATE}; font-size: 0.78rem; }}

.ahai-pill {{ display:inline-block; padding: 3px 11px; border-radius: 999px; font-size: 0.74rem; font-weight: 600; color: white;
  letter-spacing: 0.02em; }}
.ahai-sim {{ display:inline-block; background:#FFF7E6; color:#8A5300; border:1px solid #F7C873; padding:3px 11px;
  border-radius: 999px; font-size: 0.75rem; font-weight: 600; }}
.ahai-section {{ color: {NAVY}; font-weight: 700; font-size: 1.08rem; margin: 18px 0 8px 0; padding-left: 10px;
  border-left: 4px solid {SKY}; }}

/* Widgets */
/* Buttons: always high-contrast, readable text */
.stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] > button,
.stLinkButton > a {{
  border-radius: 9px; font-weight: 600; min-height: 2.6rem; padding: 0.4rem 0.6rem; width: 100%; height: auto;
  background: #FFFFFF; color: {NAVY} !important; border: 1.5px solid #0284C7; transition: all .15s; }}
.stButton > button *, .stDownloadButton > button *, [data-testid="stFormSubmitButton"] > button *,
.stLinkButton > a * {{ color: inherit !important; font-weight: 600; font-size: 0.92rem;
  white-space: normal !important; overflow: visible !important; text-overflow: clip !important; line-height: 1.25; }}
.stButton > button:hover, .stDownloadButton > button:hover, [data-testid="stFormSubmitButton"] > button:hover,
.stLinkButton > a:hover {{
  background: {SKY_LIGHT}; color: {NAVY} !important; border-color: {NAVY_2}; box-shadow: 0 4px 12px rgba(2,132,199,0.20); }}
/* Primary buttons: white text on a deep blue gradient (contrast > 4.5:1 end to end) */
button[kind="primary"], button[data-testid="stBaseButton-primary"],
[data-testid="stFormSubmitButton"] > button[kind="primaryFormSubmit"] {{
  background: linear-gradient(90deg, {NAVY} 0%, {NAVY_2} 55%, #0369A1 100%) !important;
  color: #FFFFFF !important; border: none !important; text-shadow: 0 1px 1px rgba(0,0,0,0.25); }}
button[kind="primary"] *, button[data-testid="stBaseButton-primary"] *,
[data-testid="stFormSubmitButton"] > button[kind="primaryFormSubmit"] * {{ color: #FFFFFF !important; }}
button[kind="primary"]:hover, button[data-testid="stBaseButton-primary"]:hover {{
  background: linear-gradient(90deg, {NAVY_2} 0%, #0369A1 100%) !important; box-shadow: 0 6px 16px rgba(11,37,69,0.28); }}
button:disabled, button:disabled * {{ opacity: 0.55; cursor: not-allowed; }}
button:focus-visible {{ outline: 3px solid {SKY} !important; outline-offset: 2px; }}
/* Buttons inside the dark sidebar: light text on translucent blue */
[data-testid="stSidebar"] .stButton > button, [data-testid="stSidebar"] .stDownloadButton > button,
[data-testid="stSidebar"] [data-testid="stFormSubmitButton"] > button {{
  background: rgba(255,255,255,0.12) !important; color: #FFFFFF !important; border: 1.5px solid rgba(125,211,252,0.7) !important; }}
[data-testid="stSidebar"] .stButton > button *, [data-testid="stSidebar"] .stDownloadButton > button *,
[data-testid="stSidebar"] [data-testid="stFormSubmitButton"] > button * {{ color: #FFFFFF !important; }}
[data-testid="stSidebar"] .stButton > button:hover {{ background: rgba(56,189,248,0.30) !important; }}
[data-testid="stTabs"] button[aria-selected="true"] {{ color: {NAVY_2}; }}
[data-testid="stTabs"] [data-baseweb="tab-highlight"] {{ background: {ACCENT}; }}
[data-testid="stDataFrame"], [data-testid="stPlotlyChart"] {{ border: 1px solid {SLATE_LIGHT}; border-radius: 12px;
  padding: 4px; background: white; }}
[data-testid="stExpander"] {{ border: 1px solid {SLATE_LIGHT}; border-radius: 12px; background: white; }}
[data-testid="stMetric"] {{ background: white; border: 1px solid {SLATE_LIGHT}; border-radius: 12px; padding: 10px 14px; }}
[data-testid="stChatMessage"] {{ border-radius: 12px; }}
footer {{ visibility: hidden; }}
</style>
"""

def setup(title: str, subtitle: str = "", icon: str = "✈") -> None:
    page_title = APP_NAME if title == APP_NAME else f"{title} | {APP_NAME}"
    st.set_page_config(page_title=page_title, page_icon=icon, layout="wide")
    st.markdown(_CSS, unsafe_allow_html=True)
    st.markdown(
        f'<div class="ahai-banner"><h1>{html.escape(title)}</h1>'
        f'<p>{html.escape(subtitle)}</p></div>'
        f'<div class="ahai-disclaimer"><b>Disclaimer.</b> {html.escape(config.DISCLAIMER)}</div>',
        unsafe_allow_html=True,
    )
    _register_template()


def card(label: str, value, sub: str = "") -> None:
    st.markdown(
        f'<div class="ahai-card"><div class="label">{html.escape(label)}</div>'
        f'<div class="value">{html.escape(str(value))}</div><div class="sub">{html.escape(sub)}</div></div>',
        unsafe_allow_html=True,
    )


def pill(text: str, color: str) -> str:
    return f'<span class="ahai-pill" style="background:{color}">{html.escape(text)}</span>'


def section(text: str) -> None:
    st.markdown(f'<div class="ahai-section">{html.escape(text)}</div>', unsafe_allow_html=True)


def simulated_badge(text: str = "Replay of recorded NASA test data. No real aircraft is connected.") -> None:
    st.markdown(f'<span class="ahai-sim">{html.escape(text)}</span>', unsafe_allow_html=True)


def _register_template() -> None:
    if "ahai" in pio.templates:
        pio.templates.default = "plotly_white+ahai"
        return
    pio.templates["ahai"] = go.layout.Template(layout=go.Layout(
        font=dict(family="Inter, Segoe UI, Helvetica, Arial, sans-serif", color=NAVY, size=12),
        colorway=[NAVY_2, ACCENT, "#7DD3FC", "#1E3A8A", "#DC2626", "#16A34A", "#D97706"],
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="white",
        margin=dict(l=40, r=20, t=44, b=40),
        title=dict(font=dict(size=14, color=NAVY)),
        hoverlabel=dict(bgcolor="white", bordercolor=ACCENT, font=dict(color=NAVY)),
        xaxis=dict(gridcolor="#EEF3F9", zerolinecolor=SLATE_LIGHT, linecolor=SLATE_LIGHT),
        yaxis=dict(gridcolor="#EEF3F9", zerolinecolor=SLATE_LIGHT, linecolor=SLATE_LIGHT),
        legend=dict(orientation="h", y=-0.2),
    ))
    pio.templates.default = "plotly_white+ahai"


# ---------------------------------------------------------------- aircraft engine picker
# The aircraft is drawn as an SVG picture inside a Plotly chart. Each engine has an invisible clickable marker on
# top, and Streamlit's chart selection events (on_select="rerun") switch engines instantly without reloading the page.
ENGINE_XY = {1: (178, 168), 2: (422, 168)}  # engine 1 = left wing, engine 2 = right wing (seen from the cockpit)


def _blades(cx: float, cy: float, r: float) -> str:
    """Six fan blades around (cx, cy)."""
    return "".join(
        f'<ellipse cx="{cx}" cy="{cy - r * 0.55}" rx="{r * 0.18}" ry="{r * 0.45}" '
        f'transform="rotate({k * 60} {cx} {cy})" fill="white" opacity="0.9"/>' for k in range(6))


def _plane_svg(aircraft_id: str, type_name: str, engines, selected: int) -> str:
    parts = []
    for _, e in engines.iterrows():
        p = int(e["position"])
        if p not in ENGINE_XY:
            continue
        x, y = ENGINE_XY[p]
        color = STATUS.get(e["health_category"], SLATE)
        sel = p == int(selected)
        label_bg, label_fg = (color, "white") if sel else ("white", NAVY)
        ring = (f'<circle cx="{x}" cy="{y}" r="34" fill="none" stroke="{color}" stroke-width="3" class="pulse"/>'
                if sel else "")
        fan = "fan spin" if sel else "fan"
        parts.append(
            f'<g>{ring}<rect x="{x - 19}" y="{y - 30}" width="38" height="66" rx="17" fill="{color}" '
            f'stroke="{"white" if sel else NAVY_2}" stroke-width="{3 if sel else 1.5}"/>'
            f'<g class="{fan}" style="transform-origin:{x}px {y - 8}px">'
            f'<circle cx="{x}" cy="{y - 8}" r="15" fill="{NAVY}" opacity="0.85"/>{_blades(x, y - 8, 15)}'
            f'<circle cx="{x}" cy="{y - 8}" r="3.5" fill="{NAVY}"/></g>'
            f'<rect x="{x - 62}" y="{y + 46}" width="124" height="46" rx="10" fill="{label_bg}" stroke="{color}" stroke-width="2"/>'
            f'<text x="{x}" y="{y + 65}" text-anchor="middle" font-size="14" font-weight="700" fill="{label_fg}">Engine {p}</text>'
            f'<text x="{x}" y="{y + 83}" text-anchor="middle" font-size="11.5" fill="{label_fg}">'
            f'{html.escape(str(e["health_category"]))} · {e["predicted_rul"]:.0f} flights left</text></g>')
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 600 330" width="600" height="330"
 font-family="Inter, Segoe UI, Helvetica, Arial, sans-serif">
<style>
.fan.spin {{ animation: spin 0.9s linear infinite; }}
@keyframes spin {{ from {{ transform: rotate(0deg); }} to {{ transform: rotate(360deg); }} }}
.pulse {{ animation: pulse 1.6s ease-out infinite; transform-box: fill-box; transform-origin: center; }}
@keyframes pulse {{ 0% {{ opacity: .9; transform: scale(.85); }} 100% {{ opacity: 0; transform: scale(1.45); }} }}
</style>
<defs>
<linearGradient id="sky" x1="0" x2="0" y1="0" y2="1"><stop offset="0" stop-color="{SKY_LIGHT}"/><stop offset="1" stop-color="#FFFFFF"/></linearGradient>
<linearGradient id="body" x1="0" x2="1"><stop offset="0" stop-color="#DCEBFA"/><stop offset=".5" stop-color="#FFFFFF"/><stop offset="1" stop-color="#DCEBFA"/></linearGradient>
<linearGradient id="wing" x1="0" x2="0" y1="0" y2="1"><stop offset="0" stop-color="#C7DDF2"/><stop offset="1" stop-color="#9DBFE0"/></linearGradient>
</defs>
<rect x="0" y="0" width="600" height="330" rx="14" fill="url(#sky)"/>
<text x="300" y="22" text-anchor="middle" font-size="15" font-weight="700" fill="{NAVY}">{html.escape(aircraft_id)}</text>
<text x="300" y="39" text-anchor="middle" font-size="11.5" fill="{SLATE}">{html.escape(type_name)} · seen from above, nose up</text>
<path d="M286 150 L40 214 L44 232 L286 196 Z" fill="url(#wing)" stroke="{NAVY_2}" stroke-width="1.2"/>
<path d="M314 150 L560 214 L556 232 L314 196 Z" fill="url(#wing)" stroke="{NAVY_2}" stroke-width="1.2"/>
<path d="M290 282 L222 312 L224 322 L292 306 Z" fill="url(#wing)" stroke="{NAVY_2}" stroke-width="1.2"/>
<path d="M310 282 L378 312 L376 322 L308 306 Z" fill="url(#wing)" stroke="{NAVY_2}" stroke-width="1.2"/>
<path d="M300 52 C318 52 322 80 322 110 L322 292 C322 312 310 326 300 326 C290 326 278 312 278 292 L278 110 C278 80 282 52 300 52 Z" fill="url(#body)" stroke="{NAVY_2}" stroke-width="1.5"/>
<path d="M290 74 Q300 64 310 74 L308 82 Q300 76 292 82 Z" fill="{NAVY}"/>
<line x1="300" y1="96" x2="300" y2="300" stroke="{SKY}" stroke-width="2" stroke-dasharray="3 6" opacity=".6"/>
<text x="42" y="252" font-size="11" fill="{SLATE}">left wing</text>
<text x="558" y="252" text-anchor="end" font-size="11" fill="{SLATE}">right wing</text>
{"".join(parts)}
</svg>'''


def engine_choice_key(page: str, aircraft_id: str, default: int) -> str:
    """Session-state key holding the chosen engine for this page and aircraft.

    Call this BEFORE drawing the engine radio button: if the user clicked an engine on the aircraft chart in the
    previous run, the click is copied into this key so the radio button and the drawing stay in sync."""
    key = f"{page}_engine_{aircraft_id}"
    chart_key, seen_key = f"{page}_plane_{aircraft_id}", f"{page}_plane_seen_{aircraft_id}"
    if key not in st.session_state:
        st.session_state[key] = default
    event = st.session_state.get(chart_key)
    points = (event or {}).get("selection", {}).get("points", []) if hasattr(event, "get") else []
    clicked = None
    if points:
        cd = points[0].get("customdata")
        clicked = int(cd[0] if isinstance(cd, (list, tuple)) else cd) if cd is not None else None
    if clicked is not None and clicked != st.session_state.get(seen_key):
        st.session_state[key] = clicked
    st.session_state[seen_key] = clicked
    return key


def aircraft_chart(page: str, aircraft_id: str, type_name: str, engines, selected: int) -> None:
    """Clickable top-down drawing of the aircraft; clicking an engine selects it (no page reload)."""
    import base64

    svg = _plane_svg(aircraft_id, type_name, engines, selected)
    src = "data:image/svg+xml;base64," + base64.b64encode(svg.encode("utf-8")).decode("ascii")
    rows = [(int(e["position"]), e) for _, e in engines.iterrows() if int(e["position"]) in ENGINE_XY]
    fig = go.Figure(go.Scatter(
        x=[ENGINE_XY[p][0] for p, _ in rows], y=[ENGINE_XY[p][1] + 20 for p, _ in rows],
        customdata=[[p] for p, _ in rows], mode="markers",
        marker=dict(size=95, color="rgba(56,189,248,0.01)", line=dict(width=0)),
        hovertext=[f"Engine {p}: {e['health_category']}, about {e['predicted_rul']:.0f} flights left. Click to inspect."
                   for p, e in rows],
        hoverinfo="text", showlegend=False))
    fig.add_layout_image(dict(source=src, xref="x", yref="y", x=0, y=0, sizex=600, sizey=330,
                              sizing="stretch", layer="below"))
    fig.update_xaxes(range=[0, 600], visible=False, fixedrange=True)
    fig.update_yaxes(range=[330, 0], visible=False, fixedrange=True, scaleanchor="x")
    fig.update_layout(height=380, margin=dict(l=0, r=0, t=0, b=0), plot_bgcolor="rgba(0,0,0,0)",
                      paper_bgcolor="rgba(0,0,0,0)", dragmode=False, clickmode="event+select",
                      hoverlabel=dict(bgcolor="white", font=dict(color=NAVY)))
    st.plotly_chart(fig, key=f"{page}_plane_{aircraft_id}", on_select="rerun", selection_mode="points",
                    use_container_width=True, config={"displayModeBar": False})
    st.caption("Click an engine to select it · green normal, amber watch, red review")


# ---------------------------------------------------------------- investigation building blocks
AGENT_STEPS = [
    ("Monitoring", "Opens the case and sets a priority"),
    ("Diagnostic", "Finds what changed and lists possible causes"),
    ("Knowledge", "Looks up NASA and FAA reference material"),
    ("Verification", "Double-checks every claim against raw data"),
    ("Coordination", "Suggests which teams should review it"),
    ("Reporting", "Writes the report for a person to sign off"),
]

_PIPE_CSS = f"""
<style>
.ahai-pipe {{ display: grid; grid-template-columns: repeat(6, 1fr); gap: 10px; margin: 6px 0 14px 0; }}
@media (max-width: 900px) {{ .ahai-pipe {{ grid-template-columns: repeat(2, 1fr); }} }}
.ahai-step {{ background: white; border: 1px solid {SLATE_LIGHT}; border-radius: 12px; padding: 10px 12px; position: relative; }}
.ahai-step .n {{ display: inline-flex; width: 24px; height: 24px; border-radius: 50%; align-items: center; justify-content: center;
  font-size: 0.78rem; font-weight: 700; background: {SLATE_LIGHT}; color: {SLATE}; margin-right: 6px; }}
.ahai-step .t {{ font-weight: 700; color: {NAVY}; font-size: 0.9rem; }}
.ahai-step .d {{ color: {SLATE}; font-size: 0.76rem; margin-top: 4px; line-height: 1.35; }}
.ahai-step .r {{ color: #14532D; font-size: 0.74rem; margin-top: 6px; line-height: 1.35; border-top: 1px dashed #BBF7D0; padding-top: 5px; }}
.ahai-step.done {{ border-color: #86EFAC; background: linear-gradient(180deg, #F0FDF4 0%, #FFFFFF 70%); }}
.ahai-step.done .n {{ background: #16A34A; color: white; }}
.ahai-verdict {{ border-radius: 14px; padding: 14px 18px; margin: 4px 0 14px 0; color: {NAVY}; border: 1px solid; }}
.ahai-verdict .h {{ font-weight: 700; font-size: 0.8rem; letter-spacing: .06em; text-transform: uppercase; margin-bottom: 4px; }}
.ahai-verdict .b {{ font-size: 0.98rem; line-height: 1.55; }}
.ahai-check {{ display: flex; gap: 10px; align-items: flex-start; background: white; border: 1px solid {SLATE_LIGHT};
  border-radius: 10px; padding: 9px 12px; margin-bottom: 8px; }}
.ahai-check .i {{ flex: 0 0 26px; height: 26px; border-radius: 50%; display: flex; align-items: center; justify-content: center;
  color: white; font-weight: 700; font-size: 0.85rem; }}
.ahai-check .t {{ font-weight: 600; color: {NAVY}; font-size: 0.9rem; }}
.ahai-check .d {{ color: {SLATE}; font-size: 0.8rem; }}
.ahai-team {{ background: white; border: 1px solid {SLATE_LIGHT}; border-top: 3px solid {ACCENT}; border-radius: 12px;
  padding: 10px 12px; height: 100%; }}
.ahai-team.lead {{ border-top-color: {NAVY}; }}
.ahai-team .t {{ font-weight: 700; color: {NAVY}; }}
.ahai-team .r {{ color: {ACCENT}; font-size: 0.78rem; font-weight: 600; text-transform: uppercase; letter-spacing: .04em; }}
.ahai-team .d {{ color: {SLATE}; font-size: 0.82rem; margin-top: 4px; }}
</style>"""


def _one_line(html_text: str) -> str:
    return " ".join(line.strip() for line in html_text.splitlines() if line.strip())


def agent_pipeline(trace: list[dict] | None = None) -> None:
    """Six-step picture of the investigation. With a trace, each step shows a tick and what that agent found."""
    found = {}
    for t in trace or []:
        for name, _ in AGENT_STEPS:
            if t["agent"].lower().startswith(name.lower()) or name.lower() in t["agent"].lower():
                found[name] = t["summary"]
    cards = []
    for i, (name, desc) in enumerate(AGENT_STEPS, start=1):
        done = name in found
        result = html.escape(found[name][:140] + ("..." if len(found[name]) > 140 else "")) if done else ""
        cards.append(f'<div class="ahai-step{" done" if done else ""}"><span class="n">{"✓" if done else i}</span>'
                     f'<span class="t">{name}</span><div class="d">{desc}</div>'
                     + (f'<div class="r">{result}</div>' if done else "") + "</div>")
    st.markdown(_one_line(_PIPE_CSS) + f'<div class="ahai-pipe">{"".join(cards)}</div>', unsafe_allow_html=True)


def verdict(priority: str, text_md: str) -> None:
    """Coloured 'bottom line' banner; colour follows the priority (P1/P2 red, P3 amber, P4 green)."""
    import re as _re

    p = (priority or "")[:2]
    color = {"P1": STATUS["Review"], "P2": STATUS["Review"], "P3": STATUS["Watch"]}.get(p, STATUS["Normal"])
    bg = {"P1": "#FEF2F2", "P2": "#FEF2F2", "P3": "#FFFBEB"}.get(p, "#F0FDF4")
    body = _re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", html.escape(text_md))
    st.markdown(_one_line(_PIPE_CSS) + f'<div class="ahai-verdict" style="background:{bg};border-color:{color};'
                f'border-left:6px solid {color}"><div class="h" style="color:{color}">Bottom line · {html.escape(priority)}</div>'
                f'<div class="b">{body}</div></div>', unsafe_allow_html=True)


def checklist(checks: list[dict]) -> None:
    icons = {"pass": ("✓", STATUS["Normal"]), "warn": ("!", STATUS["Watch"]), "fail": ("✕", STATUS["Review"])}
    rows = []
    for c in checks:
        sym, col = icons.get(c["status"], ("?", SLATE))
        rows.append(f'<div class="ahai-check"><div class="i" style="background:{col}">{sym}</div><div>'
                    f'<div class="t">{html.escape(c["check"])}</div><div class="d">{html.escape(c["detail"])}</div></div></div>')
    st.markdown(_one_line(_PIPE_CSS) + "".join(rows), unsafe_allow_html=True)


def team_card(department: str, role: str, reason: str, lead: bool) -> None:
    st.markdown(_one_line(_PIPE_CSS) + f'<div class="ahai-team{" lead" if lead else ""}">'
                f'<div class="r">{"Lead · " if lead else ""}{html.escape(role)}</div>'
                f'<div class="t">{html.escape(department)}</div><div class="d">{html.escape(reason)}</div></div>',
                unsafe_allow_html=True)
