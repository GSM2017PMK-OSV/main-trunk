from src.construction.curing import Curing


def test_first_hours():
    c = Curing()
    assert len(c.first_hours()) >= 3


def test_watering():
    c = Curing()
    assert len(c.watering_schedule()) >= 4


def test_strength_schedule():
    c = Curing()
    assert c.strength_at(7) == 65
    assert c.strength_at(28) == 100
    assert c.strength_at(100) == 100  # после 28 дней — 100%


def test_cold_warning():
    c = Curing(ambient_temp_c=2)
    assert any("ХОЛОД" in w for w in c.warnings())


def test_hot_warning():
    c = Curing(ambient_temp_c=35)
    assert any("ЖАРА" in w for w in c.warnings())


def test_normal_ok():
    c = Curing(ambient_temp_c=20)
    assert any("нормальные" in w for w in c.warnings())


def test_formwork():
    f = Curing().formwork_removal()
    assert f["полная_прочность"] == "28 дней"
