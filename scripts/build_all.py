"""Rebuild everything: data pipeline -> model training -> fleet scoring (-> knowledge base).

Usage:
    python scripts/build_all.py              # data + models + scoring
    python scripts/build_all.py --kb         # also (re)build the RAG knowledge base
    python scripts/build_all.py --no-train   # reuse committed model artifacts
    python scripts/build_all.py --zip path   # import a manually downloaded CMAPSSData.zip
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipelines import process, scoring  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kb", action="store_true", help="rebuild the knowledge base index")
    ap.add_argument("--no-train", action="store_true", help="reuse saved model artifacts")
    ap.add_argument("--zip", type=Path, default=None, help="local CMAPSSData.zip to import")
    args = ap.parse_args()
    process.run(local_zip=args.zip)
    if not args.no_train:
        from models.training import train_all
        m = train_all()
        print("selected model:", m["selected_model"], "test RMSE:", round(m["test"][m["selected_model"]]["last_cycle_rmse"], 2))
    print(scoring.run())
    if args.kb:
        from knowledge_base.build import build
        print(build())


if __name__ == "__main__":
    main()
