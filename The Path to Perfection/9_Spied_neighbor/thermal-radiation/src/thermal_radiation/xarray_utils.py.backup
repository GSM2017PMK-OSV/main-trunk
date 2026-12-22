"""Многомерные спектры через xarray (опционально)."""

from __future__ import annotations

import numpy as np

try:
    import xarray as xr
    _HAS_XARRAY = True
except ImportError:  # pragma: no cover
    _HAS_XARRAY = False

from . import planck


def _require_xarray():
    if not _HAS_XARRAY:
        raise ImportError("Установите xarray: pip install xarray")


def planck_dataset(T_values, lam_values):
    """Создаёт xarray.Dataset с B_λ(T, λ).

    Dimensions: T, lambda.
    """
    _require_xarray()
    T_arr = np.asarray(T_values, dtype=float)
    lam_arr = np.asarray(lam_values, dtype=float)

    # broadcasting: (T, λ)
    T_grid, lam_grid = np.meshgrid(T_arr, lam_arr, indexing="ij")
    B = planck.B_lambda(lam_grid, T_grid)

    return xr.Dataset(
        data_vars={"B_lambda": (("T", "lambda"), B)},
        coords={"T": T_arr, "lambda": lam_arr},
        attrs={"units": "W·sr⁻¹·m⁻²·m⁻¹"},
    )


def peak_wavelength_curve(T_values):
    """xarray.DataArray с λ_max(T)."""
    _require_xarray()
    T_arr = np.asarray(T_values, dtype=float)
    lam = planck.peak_wavelength(T_arr)
    return xr.DataArray(lam, dims=["T"], coords={"T": T_arr},
                        name="lambda_max", attrs={"units": "m"})


def band_integral(ds, lam_min, lam_max):
    """Интегрирует B_λ по диапазону длин волн для каждой T.

    Возвращает xarray.DataArray с dims=["T"].
    """
    _require_xarray()
    mask = (ds.lambda_ >= lam_min) & (ds.lambda_ <= lam_max)
    sub = ds.B_lambda.where(mask)
    return sub.integrate("lambda")
