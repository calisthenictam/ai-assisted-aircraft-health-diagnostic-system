"""Central configuration: paths, dataset schema and tunable thresholds.

Every module imports paths and constants from here so the pipeline, the models,
the agents and the dashboard all agree on one definition.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
DB_PATH = Path(os.environ.get("AHAI_DB_PATH", ROOT / "database" / "aircraft_health.duckdb"))
ARTIFACT_DIR = ROOT / "models" / "artifacts"
KB_DIR = ROOT / "knowledge_base"
# downloaded source documents are a cache (not committed); short path avoids Windows MAX_PATH
KB_RAW_DIR = Path(os.environ.get("AHAI_KB_CACHE", Path(tempfile.gettempdir()) / "ahai_kb_raw"))
KB_INDEX_DIR = KB_DIR / "index"
REPORT_DIR = Path(os.environ.get("AHAI_REPORT_DIR", ROOT / "reports" / "generated"))
LOG_DIR = ROOT / "data" / "logs"

# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
DATASET_ID = "FD001"
NASA_DATASET_PAGE = "https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data"
NASA_ZIP_URL = "https://data.nasa.gov/docs/legacy/CMAPSSData.zip"
DATASET_CITATION = (
    "A. Saxena, K. Goebel, D. Simon, and N. Eklund, 'Damage Propagation Modeling for "
    "Aircraft Engine Run-to-Failure Simulation', Proceedings of the 1st International "
    "Conference on Prognostics and Health Management (PHM08), Denver CO, Oct 2008."
)

ID_COLS = ["engine_id", "cycle"]
SETTING_COLS = ["op_setting_1", "op_setting_2", "op_setting_3"]
SENSOR_COLS = [f"s{i}" for i in range(1, 22)]
RAW_COLUMNS = ID_COLS + SETTING_COLS + SENSOR_COLS  # 26 columns

# Sensor names follow Table 2 of Saxena et al. (2008), the dataset reference paper.
SENSOR_INFO: dict[str, tuple[str, str, str]] = {
    "s1": ("T2", "Total temperature at fan inlet", "°R"),
    "s2": ("T24", "Total temperature at LPC outlet", "°R"),
    "s3": ("T30", "Total temperature at HPC outlet", "°R"),
    "s4": ("T50", "Total temperature at LPT outlet", "°R"),
    "s5": ("P2", "Pressure at fan inlet", "psia"),
    "s6": ("P15", "Total pressure in bypass-duct", "psia"),
    "s7": ("P30", "Total pressure at HPC outlet", "psia"),
    "s8": ("Nf", "Physical fan speed", "rpm"),
    "s9": ("Nc", "Physical core speed", "rpm"),
    "s10": ("epr", "Engine pressure ratio (P50/P2)", "-"),
    "s11": ("Ps30", "Static pressure at HPC outlet", "psia"),
    "s12": ("phi", "Ratio of fuel flow to Ps30", "pps/psi"),
    "s13": ("NRf", "Corrected fan speed", "rpm"),
    "s14": ("NRc", "Corrected core speed", "rpm"),
    "s15": ("BPR", "Bypass ratio", "-"),
    "s16": ("farB", "Burner fuel-air ratio", "-"),
    "s17": ("htBleed", "Bleed enthalpy", "-"),
    "s18": ("Nf_dmd", "Demanded fan speed", "rpm"),
    "s19": ("PCNfR_dmd", "Demanded corrected fan speed", "rpm"),
    "s20": ("W31", "HPT coolant bleed", "lbm/s"),
    "s21": ("W32", "LPT coolant bleed", "lbm/s"),
}


def sensor_label(col: str) -> str:
    if col in SENSOR_INFO:
        short, desc, unit = SENSOR_INFO[col]
        return f"{col} {short} ({desc})"
    return col


# ---------------------------------------------------------------------------
# Feature engineering / modelling
# ---------------------------------------------------------------------------
ROLL_WINDOWS = (5, 15)
TREND_WINDOW = 20
CONSTANT_STD_THRESHOLD = 1e-5       # relative std below which a feature is treated as constant
RUL_CAP = 125                       # piecewise-linear RUL target cap (common C-MAPSS practice)
BASELINE_CYCLES = 50                # early-life window treated as the healthy baseline
RANDOM_STATE = 42
N_SPLITS = 5

# ---------------------------------------------------------------------------
# Monitoring / alerting (defaults; replay UI lets users change them)
# ---------------------------------------------------------------------------
Z_THRESHOLD = 3.0                   # |z| vs healthy baseline that marks a sensor abnormal
MIN_ABNORMAL_SENSORS = 2            # sensors that must be abnormal at once for an alert
PERSISTENCE_CYCLES = 3              # consecutive anomalous cycles before an alert opens
RUL_REVIEW_THRESHOLD = 50           # predicted RUL (cycles) that triggers planning review

# ---------------------------------------------------------------------------
# Fleet metadata (fictional)
# ---------------------------------------------------------------------------
# Each fictional aircraft gets a real twin-engine airliner type as a label, cycling through this list,
# plus its fleet number: aircraft 23 -> "B787-23". Types are labels only; the fleet, tails and airline are made up.
AIRCRAFT_TYPES = [
    ("A320", "Airbus A320neo"),
    ("B737", "Boeing 737-800"),
    ("B787", "Boeing 787-9"),
    ("A350", "Airbus A350-900"),
    ("E195", "Embraer E195-E2"),
    ("B777", "Boeing 777-300ER"),
    ("A321", "Airbus A321neo"),
    ("A330", "Airbus A330-300"),
    ("B757", "Boeing 757-200"),
    ("A220", "Airbus A220-300"),
]
ENGINES_PER_AIRCRAFT = 2
FLEET_SEED = 2024


def aircraft_code(number: int) -> str:
    """Type code for fleet number 1..N."""
    return AIRCRAFT_TYPES[(number - 1) % len(AIRCRAFT_TYPES)][0]


def aircraft_type_name(number: int) -> str:
    return AIRCRAFT_TYPES[(number - 1) % len(AIRCRAFT_TYPES)][1]


def aircraft_id(number: int) -> str:
    """Display ID for fleet number 1..N, e.g. 23 -> 'B787-23'."""
    return f"{aircraft_code(number)}-{number:02d}"


DEMO_AIRCRAFT = aircraft_id(23)  # B787-23: engine 2 is NASA test unit 46, the walkthrough engine

# ---------------------------------------------------------------------------
# LLM (optional)
# ---------------------------------------------------------------------------
DEFAULT_LLM_MODEL = "claude-opus-5-5"

DISCLAIMER = (
    "Independent educational portfolio project inspired by aviation health-monitoring "
    "concepts. Uses simulated engine data. Not "
    "intended for operational aircraft maintenance or safety decisions."
)
