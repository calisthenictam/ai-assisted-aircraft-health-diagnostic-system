"""Agent 2 - Diagnostic Investigation Agent.

Examines sensor trends, anomaly scores and the engine's own history. Produces
OBSERVATIONS (measured facts with numbers) separately from HYPOTHESES (possible
explanations with supporting and contradicting evidence). Hypotheses are never
stated as diagnoses.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from agents.context import AgentContext
from core import config
from models.anomaly import smooth_col

TREND_CYCLES = 30
EARLY_CYCLES = 20


def ols_trend(cycles: np.ndarray, values: np.ndarray) -> tuple[float, float]:
    """Least-squares slope per cycle and its t-statistic."""
    n = len(values)
    if n < 5:
        return 0.0, 0.0
    x = cycles - cycles.mean()
    sxx = float((x * x).sum())
    if sxx == 0:
        return 0.0, 0.0
    slope = float((x * (values - values.mean())).sum() / sxx)
    resid = values - values.mean() - slope * x
    se = float(np.sqrt((resid ** 2).sum() / max(n - 2, 1) / sxx))
    return slope, (slope / se if se > 0 else 0.0)


def sensor_trends(raw: pd.DataFrame, ctx: AgentContext) -> list[dict]:
    det = ctx.detector
    out = []
    tail = raw.tail(TREND_CYCLES)
    for s in ctx.sensors:
        c = smooth_col(s)
        sd = det.baseline_std[c]
        slope, t = ols_trend(tail["cycle"].to_numpy(float), tail[s].to_numpy(float))
        early = raw[s].head(EARLY_CYCLES).mean()
        late = raw[s].tail(10).mean()
        cur_smooth = raw[s].tail(config.ROLL_WINDOWS[0]).mean()
        z = (cur_smooth - det.baseline_mean[c]) / sd
        early_z = (raw[s].head(EARLY_CYCLES).rolling(config.ROLL_WINDOWS[0], min_periods=1).mean().iloc[-1] - det.baseline_mean[c]) / sd
        change_sd = (late - early) / sd
        sig = ctx.degradation_signature[s]
        moving = abs(t) >= 2.5 and abs(change_sd) >= 1.0
        direction = "up" if (late - early) > 0 else "down"
        out.append({
            "sensor": s, "label": config.sensor_label(s), "unit": "" if config.SENSOR_INFO[s][2] == "-" else config.SENSOR_INFO[s][2],
            "current_smoothed": float(cur_smooth), "baseline_mean": float(det.baseline_mean[c]),
            "z_vs_fleet_baseline": float(z), "early_life_z": float(early_z),
            "slope_per_cycle": slope, "trend_t": t, "change_since_early_life": float(late - early),
            "change_in_baseline_sd": float(change_sd), "significant_change": bool(moving or abs(z) > config.Z_THRESHOLD),
            "direction": direction, "signature_direction": sig["direction"],
            "signature_strength": sig["strength"],
            "matches_signature": direction == sig["direction"],
        })
    return sorted(out, key=lambda d: -abs(d["z_vs_fleet_baseline"]))


def data_quality(raw: pd.DataFrame, ctx: AgentContext) -> dict:
    cols = config.SETTING_COLS + ctx.sensors
    missing = int(raw[cols].isna().sum().sum())
    cyc = raw["cycle"].to_numpy()
    gaps = int(np.sum(np.diff(cyc) != 1)) if len(cyc) > 1 else 0
    out_of_range = {}
    for c in cols:
        lo, hi, sd = ctx.train_ranges[c]
        margin = 3 * sd if sd > 0 else 1e-9
        n = int(((raw[c] < lo - margin) | (raw[c] > hi + margin)).sum())
        if n:
            out_of_range[c] = n
    ops_outside = {c: v for c, v in out_of_range.items() if c in config.SETTING_COLS}
    return {"missing_values": missing, "cycle_gaps": gaps, "out_of_training_range": out_of_range,
            "operating_settings_outside_training_range": ops_outside,
            "issues": bool(missing or gaps or out_of_range)}


def build_hypotheses(event: dict, trends: list[dict], dq: dict) -> list[dict]:
    sig_sensors = [t for t in trends if t["signature_strength"] >= 0.3]
    changed = [t for t in sig_sensors if t["significant_change"]]
    matches = [t for t in changed if t["matches_signature"]]
    against = [t for t in changed if not t["matches_signature"]]
    abnormal = [t for t in trends if abs(t["z_vs_fleet_baseline"]) > config.Z_THRESHOLD]
    hyps = []

    # H1 - progressive degradation matching the learned run-to-failure signature
    coverage = len(matches) / max(len(sig_sensors), 1)          # how much of the signature is present
    consistency = len(matches) / max(len(changed), 1)           # how many changes agree with it
    strength = (0.5 * coverage + 0.5 * consistency) * (1.0 if event["anomaly_flag"] else 0.6) if matches else 0.0
    hyps.append({
        "id": "H1", "kind": "degradation",
        "title": "Progressive engine performance deterioration consistent with the HPC-degradation "
                 "signature learned from training run-to-failure trajectories",
        "rationale": "FD001 simulates a single fault mode (HPC degradation, per the dataset readme). "
                     "The signature is the direction each sensor moved as TRAINING engines approached failure.",
        "supporting_evidence": [f"{t['label']} moved {t['direction']} ({t['change_in_baseline_sd']:+.1f} baseline SD since early life, trend t={t['trend_t']:.1f}), matching the signature" for t in matches[:8]],
        "contradicting_evidence": [f"{t['label']} moved {t['direction']}, opposite to the learned signature ({t['signature_direction']})" for t in against],
        "strength": round(float(strength), 2),
        "sensors": [t["sensor"] for t in matches],
    })

    # H2 - sensor-specific measurement issue (drift, bias, noise)
    isolated = [t for t in abnormal if not t["matches_signature"]] or (abnormal if len(abnormal) <= 2 and len(matches) < 3 else [])
    s2 = 0.6 if isolated and len(matches) < 3 else (0.3 if isolated else 0.05)
    hyps.append({
        "id": "H2", "kind": "alternative",
        "title": "Sensor-specific measurement issue (drift, bias or noise) rather than engine change",
        "rationale": "A single channel deviating without correlated movement in physically related channels points to the measurement chain.",
        "supporting_evidence": [f"{t['label']} deviates ({t['z_vs_fleet_baseline']:+.1f} SD) without matching the multi-sensor signature" for t in isolated],
        "contradicting_evidence": ([f"{len(matches)} sensors changed together in the expected directions, which a single faulty sensor would not explain"] if len(matches) >= 3 else []),
        "strength": s2, "sensors": [t["sensor"] for t in isolated],
    })

    # H3 - operating-condition effect
    ops = dq["operating_settings_outside_training_range"]
    hyps.append({
        "id": "H3", "kind": "alternative",
        "title": "Change in operating conditions rather than engine condition",
        "rationale": "Operating settings strongly affect sensor readings; FD001 contains one operating condition.",
        "supporting_evidence": [f"{c} outside training range on {n} cycles" for c, n in ops.items()],
        "contradicting_evidence": [] if ops else ["All operational settings remain within the training range"],
        "strength": 0.6 if ops else 0.05, "sensors": [],
    })

    # H4 - unit-to-unit variation / initial wear
    early_offset = [t for t in trends if abs(t["early_life_z"]) > 2]
    low_trend = sum(abs(t["trend_t"]) < 2 for t in trends) >= len(trends) * 0.7
    hyps.append({
        "id": "H4", "kind": "alternative",
        "title": "Normal unit-to-unit variation or initial wear (offset present from early life, not progressing)",
        "rationale": "The dataset documentation states engines start with different, normal degrees of initial wear and manufacturing variation.",
        "supporting_evidence": [f"{t['label']} already offset in early life ({t['early_life_z']:+.1f} SD)" for t in early_offset[:5]],
        "contradicting_evidence": [] if low_trend else ["Most informative sensors show statistically significant trends over recent cycles"],
        "strength": 0.5 if early_offset and low_trend else (0.2 if early_offset else 0.05),
        "sensors": [t["sensor"] for t in early_offset],
    })

    # H5 - data quality problem
    hyps.append({
        "id": "H5", "kind": "alternative",
        "title": "Sensor data quality problem (missing, discontinuous or out-of-range values)",
        "rationale": "Pipeline and validation artefacts can masquerade as engine behaviour.",
        "supporting_evidence": ([f"{dq['missing_values']} missing values"] if dq["missing_values"] else []) +
                               ([f"{dq['cycle_gaps']} cycle gaps"] if dq["cycle_gaps"] else []) +
                               [f"{c}: {n} values beyond training range" for c, n in dq["out_of_training_range"].items()],
        "contradicting_evidence": [] if dq["issues"] else ["No missing values, cycle gaps or out-of-range readings in this trajectory"],
        "strength": 0.6 if dq["issues"] else 0.02, "sensors": list(dq["out_of_training_range"]),
    })
    return sorted(hyps, key=lambda h: -h["strength"])


def run(state: dict, ctx: AgentContext) -> dict:
    event = state["event"]
    raw = ctx.raw_history(event["engine_id"], event["cycle"])
    trends = sensor_trends(raw, ctx)
    dq = data_quality(raw, ctx)
    observations = []
    for t in trends:
        if t["significant_change"]:
            observations.append(
                f"{t['label']}: smoothed value {t['current_smoothed']:.2f} {t['unit']}, "
                f"{t['z_vs_fleet_baseline']:+.1f} SD vs healthy fleet baseline; changed "
                f"{t['change_since_early_life']:+.2f} {t['unit']} since this engine's early life; "
                f"recent trend {t['slope_per_cycle']:+.4f} per cycle (t={t['trend_t']:.1f})."
            )
    observations.insert(0, f"Anomaly score {event['anomaly_score']:.3f} vs calibrated threshold "
                           f"{event['anomaly_threshold']:.3f} at cycle {event['cycle']}; "
                           f"{event['recent_anomaly_rate']:.0%} of the last 10 cycles flagged.")
    observations.insert(1, f"Predicted RUL {event['predicted_rul']:.0f} cycles "
                           f"(80% interval {event['rul_lower']:.0f}-{event['rul_upper']:.0f}) from {event['rul_model']}.")
    if not any(t["significant_change"] for t in trends):
        observations.append("No informative sensor shows a statistically significant change from baseline.")
    hyps = build_hypotheses(event, trends, dq)
    diagnosis = {
        "observations": observations,
        "sensor_trends": trends,
        "data_quality": dq,
        "hypotheses": hyps,
        "leading_hypothesis": hyps[0]["id"],
        "note": "Hypotheses are possible explanations ranked by evidence strength; none is a confirmed diagnosis.",
    }
    trace = state.get("trace", []) + [{"agent": "Diagnostic Investigation Agent", "summary":
        f"{sum(t['significant_change'] for t in trends)} sensors with significant change; leading hypothesis "
        f"{hyps[0]['id']} (strength {hyps[0]['strength']:.2f}); {len(hyps) - 1} alternatives evaluated"}]
    return {"diagnosis": diagnosis, "trace": trace}
