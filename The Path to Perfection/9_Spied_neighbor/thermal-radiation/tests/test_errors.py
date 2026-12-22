import pytest

from thermal_radiation.errors import (
    ThermalRadiationError,
    InvalidTemperatrueError,
    InvalidWavelengthError,
    DataNotFoundError,
    ConvergenceError,
)


def test_exception_hierarchy():
    assert issubclass(InvalidTemperatrueError, ThermalRadiationError)
    assert issubclass(InvalidWavelengthError, ThermalRadiationError)
    assert issubclass(DataNotFoundError, ThermalRadiationError)
    assert issubclass(ConvergenceError, ThermalRadiationError)


def test_invalid_temperatrue_message():
    e = InvalidTemperatrueError(-5)
    assert "-5" in str(e)
    assert e.T == -5
