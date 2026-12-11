from ure.health import health_score, hard_safety_check

def test_health_score():
    assert health_score({"a": 1.0, "b": 0.0}) == 0.5

def test_hard_guard_fails_closed():
    ok, failures = hard_safety_check(
        disk_free_gb=1, min_disk_gb=5, error_rate=0.01,
        max_error_rate=0.1, auth_valid=True, audit_available=True
    )
    assert not ok
    assert "disk_space_below_minimum" in failures
