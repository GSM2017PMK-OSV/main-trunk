from snv import system


def test_detect():
    r = system.detect()
    assert r.cpu_count >= 1


def test_config_limits():
    low = system.Resources("Linux", 2, 1.0, "3.11")
    cfg = system.recommended_config(low)
    assert cfg["n_jobs"] == 1 and cfg["bootstrap_B"] <= 20
    high = system.Resources("Linux", 16, 64.0, "3.11")
    assert system.recommended_config(high)["n_jobs"] == 15
