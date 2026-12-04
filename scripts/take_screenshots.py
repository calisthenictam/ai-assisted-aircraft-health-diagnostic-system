"""Take the README screenshots and the demo GIF from a running copy of the app.

    streamlit run app.py --server.port 8599 &
    python scripts/take_screenshots.py            # BASE_URL defaults to http://localhost:8599

Writes docs/screenshots/*.jpg and docs/demo.gif. Needs playwright, pillow and ffmpeg.
The GitHub workflow .github/workflows/screenshots.yml runs this on every push to main.
"""
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

BASE = os.environ.get("BASE_URL", "http://localhost:8599").rstrip("/")
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "screenshots"
OUT.mkdir(parents=True, exist_ok=True)
VIEW = {"width": 1440, "height": 900}


def ready(pg):
    pg.wait_for_load_state("networkidle", timeout=240000)
    pg.locator(".ahai-banner").first.wait_for(timeout=240000)
    for _ in range(240):
        if pg.locator('[data-testid="stStatusWidget"]').count() == 0:
            break
        time.sleep(0.5)
    time.sleep(2.5)


def save(pg, name):
    png = OUT / f"{name}.png"
    pg.screenshot(path=str(png))
    Image.open(png).convert("RGB").save(OUT / f"{name}.jpg", quality=86, optimize=True)
    png.unlink()
    print(name, (OUT / f"{name}.jpg").stat().st_size // 1024, "KB")


def to_top(pg, locator):
    locator.first.evaluate("e => e.scrollIntoView({block: 'start'})")
    time.sleep(1.5)


def engine_points(pg):
    """Engine markers on the clickable aircraft drawing (Plotly scatter points)."""
    return pg.locator(".js-plotly-plot .scatterlayer .point")


def screenshots(b):
    pg = b.new_page(viewport=VIEW)
    pg.goto(BASE + "/"); ready(pg); save(pg, "01_home")
    pg.goto(BASE + "/Fleet_Overview"); ready(pg); save(pg, "02_fleet_overview")

    pg.goto(BASE + "/Diagnostic_Centre"); ready(pg)
    pg.get_by_role("button", name="Run investigation").click()
    pg.get_by_text("Investigation complete").first.wait_for(timeout=240000); time.sleep(4)
    to_top(pg, pg.get_by_text("2. Investigation steps"))
    save(pg, "03_diagnostic_centre")
    pg.get_by_role("tab", name="Possible explanations").click(); time.sleep(2)
    to_top(pg, pg.locator('[data-testid="stTabs"]'))
    save(pg, "04_hypotheses")

    pg.goto(BASE + "/Predictive_Maintenance"); ready(pg); save(pg, "05_predictive_maintenance")

    pg.goto(BASE + "/Simulated_Telemetry"); ready(pg)
    pg.get_by_role("button", name="Run to first alert").click(); time.sleep(8); ready(pg)
    to_top(pg, pg.locator('[data-testid="stExpander"]'))
    save(pg, "06_simulated_telemetry")

    pg.goto(BASE + "/AI_Assistant"); ready(pg)
    box = pg.locator('[data-testid="stChatInputTextArea"], textarea').last
    box.fill("Why was B787-23 flagged?"); box.press("Enter"); time.sleep(8); ready(pg)
    save(pg, "07_ai_assistant")

    pg.goto(BASE + "/Diagnostic_Reports"); ready(pg)
    btn = pg.get_by_role("button", name="Create report")
    if btn.count() and btn.first.is_visible():
        btn.first.click(); time.sleep(10); ready(pg)
    to_top(pg, pg.get_by_text("All reports"))
    save(pg, "08_diagnostic_reports")

    pg.goto(BASE + "/Aircraft_Health"); ready(pg)
    to_top(pg, pg.get_by_text("Pick an engine"))
    save(pg, "09_aircraft_health")
    pg.close()


def demo(b):
    """Short screen recording: pick engines on the plane, then run an investigation."""
    tmp = Path(tempfile.mkdtemp())
    ctx = b.new_context(viewport=VIEW, record_video_dir=str(tmp), record_video_size=VIEW)
    pg = ctx.new_page()
    t0 = time.monotonic()
    pg.goto(BASE + "/Aircraft_Health"); ready(pg)
    to_top(pg, pg.get_by_text("Pick an engine"))
    skip = max(0.0, time.monotonic() - t0 - 0.3)  # cut the page-load frames
    time.sleep(1)
    pts = engine_points(pg)
    for i in [0, 1, 0, 1]:
        if pts.count() > i:
            pts.nth(i).click(force=True); time.sleep(2.2)
    pg.mouse.wheel(0, 650); time.sleep(2.5)

    pg.goto(BASE + "/Diagnostic_Centre"); ready(pg); time.sleep(1)
    pg.get_by_role("button", name="Run investigation").click()
    pg.get_by_text("Investigation complete").first.wait_for(timeout=240000); time.sleep(1)
    to_top(pg, pg.get_by_text("2. Investigation steps")); time.sleep(2.5)
    pg.mouse.wheel(0, 500); time.sleep(2)
    for tab in ["Possible explanations", "Double-checks", "Who should review"]:
        pg.get_by_role("tab", name=tab).click(); time.sleep(2.2)
    video = Path(pg.video.path())
    ctx.close()

    gif = ROOT / "docs" / "demo.gif"
    pal = tmp / "pal.png"
    vf = "fps=7,scale=900:-1:flags=lanczos"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{skip:.2f}", "-i", str(video),
                    "-vf", vf + ",palettegen=max_colors=128:stats_mode=diff", str(pal)], check=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{skip:.2f}", "-i", str(video), "-i", str(pal),
                    "-lavfi", vf + " [x]; [x][1:v] paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle",
                    str(gif)], check=True)
    shutil.rmtree(tmp, ignore_errors=True)
    print("demo.gif", gif.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    import sys
    with sync_playwright() as p:
        browser = p.chromium.launch()
        if "--gif-only" not in sys.argv:
            screenshots(browser)
        demo(browser)
        browser.close()
