from src.model import PARAMS, resource_after


def test_resource_decay():
    assert resource_after(0) == PARAMS["R_max"]
    assert resource_after(1000) < 1e-3


def test_resource_positive():
    assert resource_after(35) > 0
