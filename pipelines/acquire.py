"""Dataset acquisition: download (or import) NASA C-MAPSS and record provenance."""
from __future__ import annotations

import hashlib
import json
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import requests

from core import config
from pipelines.logging_utils import get_logger

log = get_logger(__name__)

FD_FILES = [f"train_{config.DATASET_ID}.txt", f"test_{config.DATASET_ID}.txt", f"RUL_{config.DATASET_ID}.txt"]
EXTRA_FILES = ["readme.txt", "Damage Propagation Modeling.pdf"]
PROVENANCE_FILE = config.RAW_DIR / "provenance.json"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def raw_files_present(raw_dir: Path = config.RAW_DIR) -> bool:
    return all((raw_dir / f).exists() for f in FD_FILES)


def _extract(zip_path: Path, raw_dir: Path) -> None:
    with zipfile.ZipFile(zip_path) as zf:
        names = {Path(n).name: n for n in zf.namelist()}
        for wanted in FD_FILES + EXTRA_FILES:
            if wanted not in names:
                if wanted in FD_FILES:
                    raise FileNotFoundError(f"{wanted} missing from archive {zip_path}")
                continue
            # Write by basename only; never trust archive paths.
            with zf.open(names[wanted]) as src, open(raw_dir / wanted, "wb") as dst:
                shutil.copyfileobj(src, dst)


def acquire(local_zip: Path | None = None, force: bool = False, raw_dir: Path = config.RAW_DIR) -> dict:
    """Make the FD001 files available in ``data/raw`` and write provenance.

    ``local_zip`` lets users import a manually downloaded archive (e.g. a Kaggle mirror)
    when the NASA portal is unreachable.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    if raw_files_present(raw_dir) and not force and (raw_dir / "provenance.json").exists():
        log.info("Raw FD001 files already present; skipping download")
        return json.loads((raw_dir / "provenance.json").read_text())

    zip_path = raw_dir / "CMAPSSData.zip"
    source = config.NASA_ZIP_URL
    if local_zip is not None:
        shutil.copyfile(local_zip, zip_path)
        source = f"local import: {Path(local_zip).name}"
    else:
        log.info("Downloading %s", config.NASA_ZIP_URL)
        resp = requests.get(config.NASA_ZIP_URL, timeout=120, headers={"User-Agent": "aircraft-health-ai-assistant/1.0"})
        resp.raise_for_status()
        zip_path.write_bytes(resp.content)

    _extract(zip_path, raw_dir)
    provenance = {
        "dataset": "NASA C-MAPSS Turbofan Engine Degradation Simulation",
        "subset": config.DATASET_ID,
        "landing_page": config.NASA_DATASET_PAGE,
        "source": source,
        "retrieved_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "archive_sha256": _sha256(zip_path),
        "files": {f: _sha256(raw_dir / f) for f in FD_FILES},
        "license_note": (
            "The NASA Open Data Portal lists the licence as 'not specified'. Data produced by "
            "NASA is generally a U.S. Government work. Raw files are not committed to this "
            "repository; they are downloaded from NASA at build time. Cite the reference below."
        ),
        "citation": config.DATASET_CITATION,
    }
    (raw_dir / "provenance.json").write_text(json.dumps(provenance, indent=2))
    zip_path.unlink(missing_ok=True)
    log.info("FD001 acquired from %s", source)
    return provenance
