def health_score(metrics: dict[str, float], weights: dict[str, float]) -> float:
    if not metrics or set(metrics) != set(weights):
        raise ValueError("metrics and weights must have identical non-empty keys")
    if any(not 0 <= v <= 1 for v in metrics.values()):
        raise ValueError("metrics must be normalized to [0, 1]")
    if any(w < 0 for w in weights.values()):
        raise ValueError("weights must be non-negative")
    total = sum(weights.values())
    if total <= 0:
        raise ValueError("sum of weights must be positive")
    return sum(metrics[k] * weights[k] for k in metrics) / total
