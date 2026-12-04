from universal_model.agent.daughter_hw import DaughterHardware


def test_report_fields():
    hw = DaughterHardware()
    r = hw.report()
    assert "os" in r
    assert "requirements" in r
    assert r["requirements"]["min_cpu"] == 16


def test_check_returns_bools():
    hw = DaughterHardware()
    c = hw.check()
    for v in c.values():
        assert isinstance(v, bool)
