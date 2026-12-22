import pytest

from thermal_radiation.errors import (
    ThermalRadiationError,
    InvalidTemperatureError,
    InvalidWavelengthError,
    DataNotFoundError,
    ConvergenceError,
)


def test_exception_hierarchy():
    assert issubclass(InvalidTemperatureError, ThermalRadiationError)
    assert issubclass(InvalidWavelengthError, ThermalRadiationError)
    assert issubclass(DataNotFoundError, ThermalRadiationError)
    assert issubclass(ConvergenceError, ThermalRadiationError)


def test_invalid_temperature_message():
    e = InvalidTemperatureError(-5)
    assert "-5" in str(e)
    assert e.T == -5
