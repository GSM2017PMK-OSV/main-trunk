import numpy as np
import pytest

from model.core import UnifiedModel
from model.validation import validate_x


def test_validation_rejects_nan():
    with pytest.raises(ValueError):
        validate_x(np.array([np.nan, 0, 0]))


def test_validation_rejects_inf():
    with pytest.raises(ValueError):
        validate_x(np.array([np.inf, 0, 0]))


def test_validation_rejects_out_of_range():
    with pytest.raises(ValueError):
        validate_x(np.array([100, 0, 0]))


def test_validation_rejects_wrong_shape():
    with pytest.raises(ValueError):
        validate_x(np.array([1, 2]))


def test_model_rejects_invalid_x():
    model = UnifiedModel()
    with pytest.raises(ValueError):
        model.is_consistent(np.array([np.nan, 0, 0]))
