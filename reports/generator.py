"""Render, store and export diagnostic investigation reports (Markdown and PDF)."""
from __future__ import annotations

import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from fpdf import FPDF

from core import config
from database import db


def _fmt(x, nd=2):
    return f"{x:.{nd}f}" if isinstance(x, (int, float)) else str(x)


def _strength(s: float) -> str:
    """Plain-language label for a 0-1 evidence strength."""
    return "Strong" if s >= 0.6 else "Moderate" if s >= 0.3 else "Weak"


def _type_name(aircraft_id: str) -> str:
    try:
        return config.aircraft_type_name(int(str(aircraft_id).split("-")[-1]))
    except (ValueError, IndexError):
        return "twin-engine airliner"


def _bottom_line(r: dict) -> str:
    m = r["ml_predictions"]
    lo, hi = m["rul_interval_80"]
    above = m["anomaly_score"] > m["anomaly_threshold"]
    lead = (r["degradation_hypotheses"] or [{}])[0]
    lead_txt = (f" The most likely explanation is **{lead['title'][0].lower() + lead['title'][1:]}** "
                f"({_strength(lead['strength']).lower()} evidence, {lead['verification']['status']} after double-checking)."
                if lead else "")
    return (f"Engine {r['engine_position']} on {r['aircraft_id']} is behaving "
            f"{'differently from a healthy engine' if above else 'like a healthy engine'} "
            f"(warning score {m['anomaly_score']:.3f}, warning line {m['anomaly_threshold']:.3f}). "
            f"It has an estimated **{m['predicted_rul']:.0f} flights left** (most likely between {lo:.0f} and {hi:.0f})."
            f"{lead_txt} Priority: **{r['priority']}**. Confidence in the evidence: **{r['verification']['evidence_confidence']}**. "
            "Nothing in this report is a decision; a qualified person must review it first.")


def to_markdown(r: dict) -> str:
    L = []
    a = L.append
    m = r["ml_predictions"]
    lo, hi = m["rul_interval_80"]
    a(f"# {r['title']}\n")
    a(f"> **{r['disclaimer']}**\n>\n> {r['prohibited_use']}\n")

    a("## At a glance\n")
    a("| Item | Value |\n|---|---|")
    for k, v in [
        ("Aircraft", f"{r['aircraft_id']} ({_type_name(r['aircraft_id'])}, fictional fleet)"),
        ("Engine", f"Engine {r['engine_position']} · serial {r['engine_serial']}"),
        ("Flight number", f"{r['cycle']} (only data up to this flight was used)"),
        ("Priority", r["priority"]),
        ("Flights left (estimate)", f"{m['predicted_rul']:.0f} (most likely {lo:.0f} to {hi:.0f})"),
        ("Warning score", f"{m['anomaly_score']:.3f} (warning line {m['anomaly_threshold']:.3f}; "
                          f"{'above the line' if m['anomaly_score'] > m['anomaly_threshold'] else 'below the line'})"),
        ("Confidence in the evidence", str(r["verification"]["evidence_confidence"]).upper()),
        ("Review status", r["human_review"]["status"]),
        ("Report ID", r["report_id"]),
        ("Created (UTC)", r["generated_utc"]),
    ]:
        a(f"| {k} | {v} |")
    a("")

    a("## 1. Summary\n")
    a(f"**Bottom line.** {_bottom_line(r)}\n")
    a(f"{r['summary']}\n")
    a(f"_Written by: {'an LLM (from the computed facts)' if r['summary_source'] != 'deterministic' else 'the app, from the computed facts'}._\n")

    a("## 2. What the sensors show\n")
    a("Measured facts only. A sensor counts as unusual when its recent average is more than 3 standard deviations "
      "away from a healthy engine.\n")
    for o in r["observed_abnormal_behaviour"]:
        a(f"- {o}")
    a("\n| Sensor | Recent average | Healthy average | Distance from healthy (SD) | Unusual? |\n|---|---|---|---|---|")
    for d in r["sensor_deviations"]:
        a(f"| {d['label']} | {_fmt(d['smoothed_value'])} | {_fmt(d['baseline_mean'])} | {d['z']:+.2f} | "
          f"{'Yes' if abs(d['z']) > config.Z_THRESHOLD else 'No'} |")

    a("\n## 3. How the engine changed over time\n")
    if r["historical_trends"]:
        a("Compared with the engine's own early flights. \"Matches wear pattern\" means the sensor moved the same way "
          "as engines that later wore out.\n")
        a("| Sensor | Direction | Change (SD) | Trend strength (t) | Matches wear pattern |\n|---|---|---|---|---|")
        for t in r["historical_trends"]:
            direction = "Rising" if t["change_since_early_life"] > 0 else "Falling"
            a(f"| {t['sensor']} | {direction} | {t['change_in_baseline_sd']:+.2f} | {t['trend_t']:.1f} | "
              f"{'Yes' if t['matches_learned_signature'] else 'No'} |")
    else:
        a("No sensor changed enough over time to count as a real trend.")

    a("\n## 4. Model results\n")
    a(f"- **Warning model** ({m['anomaly_model']}): score {m['anomaly_score']:.3f} against a warning line of "
      f"{m['anomaly_threshold']:.3f}. Unusual now: {'yes' if m['anomaly_flag'] else 'no'}. "
      f"Unusual for several flights in a row: {'yes' if m['persistent_anomaly'] else 'no'}. "
      f"First unusual flight: {m['first_anomalous_cycle'] if m['first_anomalous_cycle'] is not None else 'none'}.")
    a(f"- **Remaining-life model** ({str(m['rul_model']).replace('_', ' ')}): {m['predicted_rul']:.0f} flights left, "
      f"most likely between {lo:.0f} and {hi:.0f} (80% range).")
    if m["alerts"]:
        a("\n| Flight | Warning | Severity | What happened |\n|---|---|---|---|")
        for al in m["alerts"]:
            a(f"| {al['cycle']} | {al['alert_type'].replace('_', ' ').title()} | {al['severity'].title()} | {al['message']} |")

    a("\n## 5. Most likely explanation\n")
    for h in r["degradation_hypotheses"]:
        _hyp_md(a, h)
    a("## 6. Other possible explanations\n")
    a("The app always checks the ordinary explanations too, such as a faulty sensor or a data problem.\n")
    for h in r["alternative_explanations"]:
        _hyp_md(a, h)

    a("## 7. Double-check results\n")
    a(f"Confidence in the evidence: **{str(r['verification']['evidence_confidence']).upper()}**. "
      f"{r['verification']['principle']}\n")
    a("| Check | Result | Detail |\n|---|---|---|")
    for c in r["verification"]["checks"]:
        a(f"| {c['check']} | {'Passed' if c['status'] == 'pass' else c['status'].title()} | {c['detail']} |")

    a("\n## 8. Supporting references\n")
    if r["references"]:
        for i, ref in enumerate(r["references"], 1):
            excerpt = " ".join(str(ref["excerpt"]).replace("|", "/").split())
            excerpt = excerpt if len(excerpt) <= 260 else excerpt[:257].rsplit(" ", 1)[0] + "..."
            a(f"{i}. {ref['citation']} (used for: {ref['purpose'].lower()}; relevance {ref['score']:.2f})\n\n"
              f"   *Excerpt:* \"{excerpt}\"\n")
    else:
        a("Not enough evidence: no reference passage was relevant enough to cite.")

    a("\n## 9. Who should review this\n")
    for d in r["reviewing_departments"]:
        a(f"- **{d['department']}**{' (lead)' if d.get('primary') else ''}: {d['role'].lower()}. {d['reason']}.")
    a(f"\n_{r['routing_note']}_\n")

    a("## 10. Open questions\n")
    for f in r["further_investigation"]:
        a(f"- {f}")
    a("\n## 11. Limitations\n")
    for lim in r["limitations"]:
        a(f"- {lim}")

    hr = r["human_review"]
    a("\n## 12. Sign-off\n")
    a("| Item | Value |\n|---|---|")
    a(f"| Status | {hr['status']} |")
    a(f"| Reviewer | {hr.get('reviewer') or '-'} |")
    a(f"| Notes | {hr.get('notes') or '-'} |")

    a("\n## Appendix: what each agent did\n")
    for t in r["agent_trace"]:
        a(f"- **{t['agent']}**: {t['summary']}")
    a(f"\n---\nEvent ID {r['event_id']} · measurements: {r['measurement_source']} · content hash `{r['content_hash']}`")
    return "\n".join(L) + "\n"


def _hyp_md(a, h):
    a(f"### {h['id']}: {h['title']}\n")
    a(f"- **Evidence: {_strength(h['strength'])}** (score {h['strength']:.2f}). After double-checking: "
      f"**{h['verification']['status']}**. {'; '.join(h['verification']['reasons'])}.")
    a(f"- Why it's considered: {h['rationale']}")
    for e in h["supporting_evidence"]:
        a(f"- For: {e}")
    for e in h["contradicting_evidence"]:
        a(f"- Against: {e}")
    a("")


# ------------------------------------------------------------------ PDF
_REPL = {"–": "-", "—": "-", "‘": "'", "’": "'", "“": '"', "”": '"',
         "°": " deg", "≥": ">=", "≤": "<=", "±": "+/-", "…": "...", "σ": "SD", "·": "-"}

NAVY_RGB, MID_RGB, SKY_RGB, TINT_RGB, TEXT_RGB, MUTED_RGB = (
    (11, 37, 69), (19, 68, 122), (56, 189, 248), (224, 242, 254), (25, 32, 45), (90, 107, 133))


def _latin(s: str) -> str:
    s = str(s)
    for k, v in _REPL.items():
        s = s.replace(k, v)
    return s.encode("latin-1", "replace").decode("latin-1")


class _PDF(FPDF):
    def header(self):
        # deep blue band with a sky-blue accent strip
        self.set_fill_color(*NAVY_RGB)
        self.rect(0, 0, 210, 16, "F")
        self.set_fill_color(*SKY_RGB)
        self.rect(0, 16, 210, 1.2, "F")
        self.set_text_color(255, 255, 255)
        self.set_font("Helvetica", "B", 10)
        self.set_xy(10, 4.5)
        self.cell(130, 7, "AI-Assisted Aircraft Health Diagnostic System")
        self.set_font("Helvetica", "", 8)
        self.cell(0, 7, "Diagnostic investigation report", align="R")
        self.set_text_color(*TEXT_RGB)
        self.set_y(22)

    def footer(self):
        self.set_y(-12)
        self.set_draw_color(*TINT_RGB)
        self.line(10, self.get_y() - 1, 200, self.get_y() - 1)
        self.set_font("Helvetica", "", 7)
        self.set_text_color(*MUTED_RGB)
        self.cell(0, 5, _latin("Simulated data. Educational project. Not for operational maintenance or safety decisions."),
                  align="L")
        self.cell(0, 5, f"Page {self.page_no()}", align="R")


def _pdf_table(pdf: FPDF, rows: list[list[str]], w: float) -> None:
    """Table with a shaded header row and zebra striping. Two-column tables get a narrow label column."""
    if not rows:
        return
    n = max(len(r) for r in rows)
    widths = [w * 0.32, w * 0.68] if n == 2 else [w / n] * n
    for ri, cells in enumerate(rows):
        cells = cells + [""] * (n - len(cells))
        header = ri == 0
        pdf.set_font("Helvetica", "B" if header else "", 8 if n <= 3 else 7.5)
        lines = max(len(pdf.multi_cell(widths[i], 4.2, c, dry_run=True, output="LINES")) for i, c in enumerate(cells))
        row_h = 4.2 * lines + 2
        if pdf.get_y() + row_h > pdf.page_break_trigger:
            pdf.add_page()
        y0 = pdf.get_y()
        if header:
            pdf.set_fill_color(*MID_RGB)
            pdf.rect(pdf.l_margin, y0, w, row_h, "F")
            pdf.set_text_color(255, 255, 255)
        else:
            if ri % 2 == 0:
                pdf.set_fill_color(240, 248, 255)
                pdf.rect(pdf.l_margin, y0, w, row_h, "F")
            pdf.set_text_color(*TEXT_RGB)
        x = pdf.l_margin
        for i, c in enumerate(cells):
            pdf.set_font("Helvetica", "B" if header or (n == 2 and i == 0) else "", 8 if n <= 3 else 7.5)
            pdf.set_xy(x + 1, y0 + 1)
            pdf.multi_cell(widths[i] - 2, 4.2, c)
            x += widths[i]
        pdf.set_y(y0 + row_h)
        pdf.set_draw_color(215, 225, 238)
        pdf.line(pdf.l_margin, pdf.get_y(), pdf.l_margin + w, pdf.get_y())
    pdf.set_text_color(*TEXT_RGB)
    pdf.ln(2)


def to_pdf(r: dict) -> bytes:
    """Render the report as a clean A4 PDF: title block, shaded tables, section accents."""
    md = to_markdown(r)
    pdf = _PDF(format="A4")
    pdf.set_auto_page_break(True, margin=16)
    pdf.add_page()
    w = pdf.w - pdf.l_margin - pdf.r_margin
    table: list[list[str]] = []
    quote: list[str] = []

    def flush():
        nonlocal table, quote
        if table:
            _pdf_table(pdf, table, w)
            table = []
        if quote:
            text = " ".join(q for q in quote if q)
            pdf.set_font("Helvetica", "I", 8)
            h = 4.4 * len(pdf.multi_cell(w - 8, 4.4, text, dry_run=True, output="LINES")) + 4
            if pdf.get_y() + h > pdf.page_break_trigger:
                pdf.add_page()
            y0 = pdf.get_y()
            pdf.set_fill_color(*TINT_RGB)
            pdf.rect(pdf.l_margin, y0, w, h, "F")
            pdf.set_fill_color(*SKY_RGB)
            pdf.rect(pdf.l_margin, y0, 1.4, h, "F")
            pdf.set_text_color(12, 74, 110)
            pdf.set_xy(pdf.l_margin + 5, y0 + 2)
            pdf.multi_cell(w - 8, 4.4, text)
            pdf.set_text_color(*TEXT_RGB)
            pdf.set_y(y0 + h + 2)
            quote = []

    for raw in md.splitlines():
        line = _latin(raw.replace("**", "").replace("`", ""))
        if line.startswith("_") and line.rstrip().endswith("_"):
            line = line.strip().strip("_")
        if line.startswith("|"):
            if quote:
                flush()
            if set(line.replace("|", "").strip()) <= set("-: "):
                continue
            table.append([c.strip() for c in line.strip().strip("|").split("|")])
            continue
        if line.startswith(">"):
            if table:
                flush()
            quote.append(line.lstrip(">").strip())
            continue
        flush()
        pdf.set_x(pdf.l_margin)
        if line.startswith("# "):
            pdf.set_font("Helvetica", "B", 17)
            pdf.set_text_color(*NAVY_RGB)
            pdf.multi_cell(w, 8, line[2:])
            pdf.ln(1)
            pdf.set_text_color(*TEXT_RGB)
        elif line.startswith("## "):
            if pdf.get_y() + 18 > pdf.page_break_trigger:
                pdf.add_page()
            pdf.ln(3)
            y0 = pdf.get_y()
            pdf.set_fill_color(*SKY_RGB)
            pdf.rect(pdf.l_margin, y0 + 0.8, 1.6, 5.4, "F")
            pdf.set_xy(pdf.l_margin + 4, y0)
            pdf.set_font("Helvetica", "B", 12.5)
            pdf.set_text_color(*NAVY_RGB)
            pdf.multi_cell(w - 4, 7, line[3:])
            pdf.set_text_color(*TEXT_RGB)
            pdf.ln(0.5)
        elif line.startswith("### "):
            pdf.ln(1)
            pdf.set_font("Helvetica", "B", 9.5)
            pdf.set_text_color(*MID_RGB)
            pdf.multi_cell(w, 5.2, line[4:])
            pdf.set_text_color(*TEXT_RGB)
        elif line.strip() == "---":
            pdf.ln(2)
            pdf.set_draw_color(*TINT_RGB)
            pdf.line(pdf.l_margin, pdf.get_y(), pdf.l_margin + w, pdf.get_y())
            pdf.ln(2)
        elif line.strip().startswith("*Excerpt:*"):
            pdf.set_font("Helvetica", "I", 7.8)
            pdf.set_text_color(*MUTED_RGB)
            pdf.set_x(pdf.l_margin + 6)
            pdf.multi_cell(w - 6, 4.2, line.strip().replace("*Excerpt:*", "Excerpt:"))
            pdf.set_text_color(*TEXT_RGB)
            pdf.ln(1)
        elif line.lstrip().startswith(("- ", "1.", "2.", "3.", "4.", "5.", "6.", "7.", "8.", "9.")) and line.strip():
            text = line.strip()
            bullet = "-" if text.startswith("- ") else text.split(" ", 1)[0]
            body = text[2:] if text.startswith("- ") else text.split(" ", 1)[1] if " " in text else ""
            pdf.set_font("Helvetica", "", 9)
            if pdf.get_y() + 10 > pdf.page_break_trigger:
                pdf.add_page()
            pdf.set_text_color(*MID_RGB)
            if bullet == "-":
                pdf.set_fill_color(*SKY_RGB)
                pdf.ellipse(pdf.get_x() + 1.2, pdf.get_y() + 1.8, 1.6, 1.6, "F")
                pdf.cell(6, 5, "")
            else:
                pdf.cell(6, 5, bullet)
            pdf.set_text_color(*TEXT_RGB)
            pdf.multi_cell(w - 6, 5, body)
        elif line.strip():
            muted = line.startswith(("Written by", "These team suggestions", "Event ID"))
            pdf.set_font("Helvetica", "I" if muted else "", 8 if muted else 9.5)
            pdf.set_text_color(*(MUTED_RGB if muted else TEXT_RGB))
            pdf.multi_cell(w, 5.2, line)
            pdf.set_text_color(*TEXT_RGB)
        else:
            pdf.ln(1.5)
    flush()
    return bytes(pdf.output())


# ------------------------------------------------------------------ persistence
def save_report(r: dict) -> dict:
    """Persist to DuckDB and write Markdown/PDF/JSON files. Returns file paths."""
    md = to_markdown(r)
    paths = {}
    pdf_bytes = to_pdf(r)
    # primary folder, then a short temp path (Windows MAX_PATH / read-only hosting)
    for folder in (config.REPORT_DIR, Path(tempfile.gettempdir()) / "ahai_reports"):
        try:
            folder.mkdir(parents=True, exist_ok=True)
            base = folder / r["report_id"]
            Path(f"{base}.md").write_text(md, encoding="utf-8")
            Path(f"{base}.pdf").write_bytes(pdf_bytes)
            Path(f"{base}.json").write_text(json.dumps(r, indent=2, default=str), encoding="utf-8")
            paths = {k: f"{base}{k}" for k in (".md", ".pdf", ".json")}
            break
        except OSError:
            continue  # reports always remain available from the database
    if db.table_exists("reports"):  # saving the same report twice keeps one row
        db.execute("DELETE FROM reports WHERE report_id = ?", [r["report_id"]])
    db.append_rows("reports", pd.DataFrame([{
        "report_id": r["report_id"], "generated_utc": r["generated_utc"], "aircraft_id": r["aircraft_id"],
        "engine_id": int(r["engine_id"]), "engine_position": int(r["engine_position"]), "cycle": int(r["cycle"]),
        "priority": r["priority"], "evidence_confidence": r["verification"]["evidence_confidence"],
        "review_status": r["human_review"]["status"], "reviewer": "", "review_notes": "",
        "reviewed_utc": "", "report_json": json.dumps(r, default=str),
    }]))
    return paths


def list_reports() -> pd.DataFrame:
    if not db.table_exists("reports"):
        return pd.DataFrame()
    return db.query("SELECT * EXCLUDE (report_json) FROM reports ORDER BY generated_utc DESC")


def load_report(report_id: str) -> dict | None:
    df = db.query("SELECT report_json, review_status, reviewer, review_notes FROM reports WHERE report_id = ?", [report_id])
    if df.empty:
        return None
    r = json.loads(df["report_json"].iloc[0])
    r["human_review"] = {"status": df["review_status"].iloc[0], "reviewer": df["reviewer"].iloc[0] or None,
                         "notes": df["review_notes"].iloc[0] or None}
    return r


REVIEW_STATES = ["PENDING HUMAN REVIEW", "UNDER REVIEW", "REVIEWED - FURTHER INVESTIGATION", "REVIEWED - CLOSED (NO ACTION)"]


def update_review(report_id: str, status: str, reviewer: str, notes: str) -> None:
    if status not in REVIEW_STATES:
        raise ValueError(f"invalid review status {status}")
    db.execute("UPDATE reports SET review_status = ?, reviewer = ?, review_notes = ?, reviewed_utc = ? WHERE report_id = ?",
               [status, reviewer.strip()[:80], notes.strip()[:2000], datetime.now(timezone.utc).isoformat(timespec="seconds"), report_id])
