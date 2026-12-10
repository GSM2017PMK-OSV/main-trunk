"""Tidal harmonic synthesis and validation utilities.

A useful coastal prediction requires locally calibrated harmonic constants.
This module predicts from supplied amplitudes/phases; it does not invent them.
"""
from datetime import datetime, timezone
import numpy as np
from .constants import CONSTITUENT_SPEEDS

def parse_utc(value):
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        raise ValueError("Datetime must include timezone, preferably UTC (Z).")
    return dt.astimezone(timezone.utc)

def hours_since_epoch(times, epoch="2000-01-01T00:00:00Z"):
    epoch_dt = parse_utc(epoch)
    return np.array([(parse_utc(t) - epoch_dt).total_seconds()/3600 for t in times])

def predict_tide(times, constituents, epoch="2000-01-01T00:00:00Z",
                 mean_level=0.0):
    """Synthesize water level from station harmonic constants.

    constituents format:
      {"M2": {"amplitude_m": 1.2, "phase_deg": 35.0}, ...}

    Convention: eta = mean_level + sum(H*cos(speed*t - phase)).
    Phase values must use this package's convention and the same epoch.
    """
    t = hours_since_epoch(times, epoch)
    result = np.full(t.shape, float(mean_level))
    unknown = set(constituents) - set(CONSTITUENT_SPEEDS)
    if unknown:
        raise ValueError(f"Unsupported constituents: {sorted(unknown)}")
    for name, item in constituents.items():
        h = float(item["amplitude_m"])
        phase = np.deg2rad(float(item["phase_deg"]))
        speed = np.deg2rad(CONSTITUENT_SPEEDS[name])
        result += h * np.cos(speed*t - phase)
    return result

def prediction_metrics(observed, predicted):
    """Return bias, MAE, RMSE and correlation; inputs must share units."""
    obs = np.asarray(observed, dtype=float)
    pred = np.asarray(predicted, dtype=float)
    if obs.shape != pred.shape or obs.size == 0:
        raise ValueError("Observed and predicted arrays must have same non-empty shape.")
    residual = pred - obs
    corr = float(np.corrcoef(obs, pred)[0, 1]) if obs.size > 1 else float("nan")
    return {
        "bias_m": float(np.mean(residual)),
        "mae_m": float(np.mean(np.abs(residual))),
        "rmse_m": float(np.sqrt(np.mean(residual**2))),
        "correlation": corr,
    }
