from src.construction.mixing import ConcreteMixer


def test_dry_mix_steps():
    m = ConcreteMixer()
    assert len(m.dry_mix_steps()) >= 3


def test_wet_mix_steps():
    m = ConcreteMixer()
    assert len(m.wet_mix_steps()) >= 4


def test_timing():
    t = ConcreteMixer("вручную").timing()
    assert t["total_min"] == 10


def test_full_process():
    p = ConcreteMixer().full_process()
    assert {"dry", "wet", "timing", "readiness"} <= set(p)
