from src.construction.leveling import Leveling


def test_tools():
    l = Leveling()
    assert any("Правило" in t for t in l.tools())


def test_steps():
    l = Leveling()
    assert len(l.steps()) >= 5


def test_tolerance_in_criteria():
    l = Leveling(2.0)
    assert any("2.0" in c for c in l.quality_criteria())
