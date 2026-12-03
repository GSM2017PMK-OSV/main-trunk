import json
import os
import numpy as np


def save_report(model, x, path="reports/report.json"):
    os.makedirs("reports", exist_ok=True)
    report = {
        "x": {"lambda": float(x[0]), "mu": float(x[1]), "S": float(x[2])},
        "alphas": model.alphas,
        "thresholds": model.thresholds.__dict__,
        "widths": model.widths.__dict__,
        "consistency": {str(k): bool(v) for k, v in model.consistency_report(x).items()},
        "is_consistent": bool(model.is_consistent(x)),
        "full_set_consistent": bool(model.full_set_consistent()),
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    return path
