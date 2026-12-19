import numpy as np
import pytest

xr = pytest.importorskip("xarray")

from thermal_radiation import xarray_utils, planck


def test_planck_dataset_shape():
    T = [3000, 4000, 5000]
    lam = np.linspace(1e-7, 2e-6, 50)
    ds = xarray_utils.planck_dataset(T, lam)
    assert ds.B_lambda.shape == (3, 50)
    assert "T" in ds.dims and "lambda" in ds.dims


def test_peak_wavelength_curve():
    T = [3000, 4000, 5000]
    da = xarray_utils.peak_wavelength_curve(T)
    expected = planck.peak_wavelength(np.array(T))
    assert np.allclose(da.values, expected)


def test_band_integral_positive():
    T = [3000]
    lam = np.linspace(1e-7, 2e-6, 200)
    ds = xarray_utils.planck_dataset(T, lam)
    val = xarray_utils.band_integral(ds, 4e-7, 7e-7)
    assert float(val.values[0]) > 0
