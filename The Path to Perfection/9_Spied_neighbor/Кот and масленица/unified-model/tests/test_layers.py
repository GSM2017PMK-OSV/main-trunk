import numpy as np
import pytest

from model.layers import Layer1, Layer2, Layer3, Layer4, Layer5


def test_layer1_sigma_disc():
    assert Layer1.sigma_disc(0) == pytest.approx(0.0)
    assert Layer1.sigma_disc(7) == pytest.approx(0.95)
    assert Layer1.sigma_disc(8.28) == pytest.approx(0.5)
    assert Layer1.sigma_disc(10) == pytest.approx(0.2 * np.exp(-0.1 * 1.72))


def test_layer1_E_c():
    assert Layer1.E_c(1.05) == pytest.approx(1.344)


def test_layer1_check():
    layer = Layer1(8.28, 0.166)
    assert layer.check(8.28, 0, 0)
    assert layer.check(8.4, 0, 0)
    assert not layer.check(7.0, 0, 0)


def test_layer2_check():
    layer = Layer2(0.1, 0.5)
    assert layer.check(0, 0.3, 0)
    assert not layer.check(0, 0.6, 0)
    assert layer.check_curvature(0.2)
    assert not layer.check_curvature(0.05)


def test_layer3_check():
    layer = Layer3(0.05)
    assert layer.check(0, 0, 0.1)
    assert not layer.check(0, 0, -0.1)


def test_layer4_check():
    layer = Layer4(1.0, 0.05)
    assert layer.check(0.5, 0, 0)
    assert not layer.check(1.5, 0, 0)


def test_layer5_check():
    layer = Layer5(1.0, 0.05)
    assert layer.check(0, 1.5, 0)
    assert not layer.check(0, 0.5, 0)
