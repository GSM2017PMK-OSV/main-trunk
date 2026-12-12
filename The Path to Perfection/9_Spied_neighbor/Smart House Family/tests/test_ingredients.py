from src.construction.ingredients import build_kit, Cement, Sand, Gravel, Water


def test_kit_build():
    kit = build_kit(10, "M300")
    assert kit.cement.quantity == 3500.0
    assert kit.sand.quantity == 7000.0
    assert kit.gravel.quantity == 14000.0
    assert kit.water.quantity == 1750.0


def test_kit_total_weight():
    kit = build_kit(1, "M200")
    assert kit.total_weight_kg() > 0


def test_kit_checklist():
    kit = build_kit(1, "M300")
    assert len(kit.checklist()) >= 4


def test_plasticizer_present():
    kit = build_kit(5, "M300")
    assert kit.plasticizer is not None
