import numpy as np

from kiss_model.quality import quality_functional


def test_quality_zero_for_perfect():
    z = np.zeros(100)
    q = quality_functional(z, z, z)
    assert q == 0.0


def test_quality_positive():
    x = np.ones(100)
    q = quality_functional(x, x, x)
    assert q > 0
