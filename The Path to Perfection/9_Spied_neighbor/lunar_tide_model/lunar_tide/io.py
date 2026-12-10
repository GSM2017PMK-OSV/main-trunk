"""CSV input/output helpers."""
import csv
from pathlib import Path
from .harmonics import predict_tide, prediction_metrics

def load_constituents_json(path):
    import json
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if "constituents" not in data:
        raise ValueError("JSON must contain a 'constituents' object.")
    return data

def predict_csv(input_csv, output_csv, config_json):
    import json
    with open(config_json, encoding="utf-8") as f:
        cfg = json.load(f)
    rows = []
    with open(input_csv, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if not {"time_utc"}.issubset(reader.fieldnames or []):
            raise ValueError("Input CSV must contain time_utc column.")
        rows = list(reader)
    times = [r["time_utc"] for r in rows]
    pred = predict_tide(times, cfg["constituents"], cfg.get("epoch", "2000-01-01T00:00:00Z"),
                        cfg.get("mean_level_m", 0.0))
    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["time_utc", "predicted_level_m"])
        w.writerows(zip(times, pred))
    if rows and "observed_level_m" in rows[0]:
        obs = [float(r["observed_level_m"]) for r in rows]
        return prediction_metrics(obs, pred)
    return None
