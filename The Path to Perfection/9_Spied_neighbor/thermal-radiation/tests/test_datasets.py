import numpy as np
import pytest

from thermal_radiation import datasets


def test_generate_synthetic_sun():
    lam, B = datasets.generate_synthetic_sun()
    assert len(lam) == len(B)
    assert np.all(B > 0)


def test_compare_with_planck_self():
    lam, B = datasets.generate_synthetic_sun()
    err = datasets.compare_with_planck(lam, B, T=5778.0)
    assert np.max(err) < 1e-12  # идеальное совпадение с собой


def test_load_missing_file():
    with pytest.raises(FileNotFoundError):
        datasets._load_csv("nonexistent.csv")
