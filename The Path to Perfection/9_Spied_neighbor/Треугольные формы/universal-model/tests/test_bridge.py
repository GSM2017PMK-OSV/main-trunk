import pytest

from universal_model.bridge import BRIDGES, apply_bridge


def test_all_bridges_verify():
    for name, bridge in BRIDGES.items():
        assert bridge.check is not None


def test_triangular_bridge():
    b = apply_bridge("triangular", 5)
    assert "T_k" in b.math


def test_inversion_bridge_ok():
    b = apply_bridge("inversion", (-1, 1))
    assert b is not None


def test_inversion_bridge_fail():
    with pytest.raises(ValueError):
        apply_bridge("inversion", (-1, -1))


def test_unknown_bridge():
    with pytest.raises(KeyError):
        apply_bridge("unknown", 0)
