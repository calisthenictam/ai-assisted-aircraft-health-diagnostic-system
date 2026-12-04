"""Fictional fleet metadata.

Every aircraft and engine identifier below is GENERATED for this demo. Only the
sensor measurements come from NASA C-MAPSS; each engine row records which NASA
test trajectory supplies its measurements. Aircraft types (A320, B787, ...) are
used as familiar labels only; the fleet, tail numbers and airline are made up.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from core import config

BASES = ["North hub (fictional)", "South hub (fictional)", "East hub (fictional)"]


def build_fleet(test_engine_ids: list[int]) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(config.FLEET_SEED)
    ids = sorted(int(e) for e in test_engine_ids)
    n_aircraft = int(np.ceil(len(ids) / config.ENGINES_PER_AIRCRAFT))
    aircraft_rows, engine_rows = [], []
    for k in range(n_aircraft):
        tail = config.aircraft_id(k + 1)
        aircraft_rows.append({
            "aircraft_id": tail,
            "aircraft_type": config.aircraft_type_name(k + 1),
            "operator": "Demo Airline (fictional)",
            "home_base": BASES[int(rng.integers(len(BASES)))],
            "metadata_origin": "generated",
        })
        for pos in range(config.ENGINES_PER_AIRCRAFT):
            idx = k * config.ENGINES_PER_AIRCRAFT + pos
            if idx >= len(ids):
                break
            eid = ids[idx]
            engine_rows.append({
                "engine_id": eid,
                "aircraft_id": tail,
                "position": pos + 1,
                "engine_serial": f"SIM-ESN-{eid:04d}",
                "metadata_origin": "generated",
                "measurement_source": f"NASA C-MAPSS {config.DATASET_ID} test unit {eid}",
            })
    return pd.DataFrame(aircraft_rows), pd.DataFrame(engine_rows)
