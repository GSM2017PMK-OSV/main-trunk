import numpy as np
import pytest

from model.core import UnifiedModel


def test_full_set_inconsistent():
    model = UnifiedModel()
    assert not model.full_set_consistent()


def test_submodel_A_consistent():
    model = UnifiedModel()
    model.alphas = {1: 1, 2: 1, 3: 0, 4: 0, 5: 0}
    x = np.array([8.28, 0.05, 0.5])
    assert model.is_consistent(x)


def test_submodel_B_consistent():
    model = UnifiedModel()
    model.alphas = {1: 0, 2: 0, 3: 1, 4: 1, 5: 0}
    x = np.array([0.5, 0.0, 0.5])
    assert model.is_consistent(x)


def test_submodel_C_consistent():
    model = UnifiedModel()
    model.alphas = {1: 0, 2: 1, 3: 1, 4: 0, 5: 1}
    x = np.array([1.0, 0.05, 0.5])
    assert model.is_consistent(x)


def test_consistency_report():
    model = UnifiedModel()
    model.alphas = {1: 1, 2: 1, 3: 0, 4: 0, 5: 0}
    report = model.consistency_report(np.array([8.28, 0.05, 0.5]))
    assert report[1] is True
    assert report[2] is True
