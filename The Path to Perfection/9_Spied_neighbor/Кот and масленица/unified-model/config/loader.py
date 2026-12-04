import yaml
from model.core import Thresholds, UnifiedModel, Widths


def load_model(path: str = "config/default.yaml") -> UnifiedModel:
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    model = UnifiedModel(
        thresholds=Thresholds(**cfg["thresholds"]),
        widths=Widths(**cfg["widths"]),
        alphas={int(k): int(v) for k, v in cfg["alphas"].items()},
    )
    return model
