def health_score(metrics: dict[str, float], weights: dict[str, float] | None = None) -> float:
    """Weighted average of normalized technical metrics in [0,1]."""
    if not metrics:
        raise ValueError("metrics cannot be empty")
    weights = weights or {key: 1.0 for key in metrics}
    if set(metrics) - set(weights):
        raise ValueError("every metric needs a weight")
    if any(not 0 <= v <= 1 for v in metrics.values()):
        raise ValueError("metrics must be normalized to [0,1]")
    if any(weights[k] < 0 for k in metrics):
        raise ValueError("weights must be non-negative")
    total = sum(weights[k] for k in metrics)
    if total <= 0:
        raise ValueError("sum of weights must be positive")
    return sum(metrics[k] * weights[k] for k in metrics) / total

def hard_safety_check(*, disk_free_gb: float, min_disk_gb: float,
                      error_rate: float, max_error_rate: float,
                      auth_valid: bool, audit_available: bool) -> tuple[bool, list[str]]:
    failures = []
    if disk_free_gb <= min_disk_gb:
        failures.append("disk_space_below_minimum")
    if error_rate >= max_error_rate:
        failures.append("error_rate_above_limit")
    if not auth_valid:
        failures.append("authentication_invalid")
    if not audit_available:
        failures.append("audit_unavailable")
    return not failures, failures
