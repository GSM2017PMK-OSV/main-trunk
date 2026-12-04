import numpy as np
from model.functions import (Cr_hypothesis, S_hypothesis, d2S_dlam2,
                             detC_hypothesis)


def test_S_hypothesis_monotonic():
    vals = [S_hypothesis(l) for l in np.linspace(0, 15, 50)]
    assert all(vals[i] <= vals[i + 1] + 1e-9 for i in range(len(vals) - 1))


def test_d2S_finite():
    assert np.isfinite(d2S_dlam2(8.28))


def test_detC_linear():
    assert detC_hypothesis(0.5) == 0.5


def test_Cr_identity():
    assert Cr_hypothesis(0.3) == 0.3
