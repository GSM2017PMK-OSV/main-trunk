from src.construction.compaction import Compaction


def test_tools_vibrator():
    c = Compaction("вибратор")
    assert "Глубинный вибратор" in c.tools()


def test_steps():
    c = Compaction()
    assert len(c.steps()) >= 5


def test_warnings():
    c = Compaction()
    assert any("расслоение" in w for w in c.warnings())


def test_unknown_method_fallback():
    c = Compaction("неизвестно")
    assert c.tools() == ["Трамбовка"]
