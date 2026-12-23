"""FastAPI-сервер: REST API для расчётов теплового излучения.

Запуск: uvicorn thermal_radiation.api:app --reload
Или:    thermal-api
"""

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from . import (cosmology, integrals, inverse, planck, quantum_optics,
               rayleigh_jeans, statistics, stefan_boltzmann, stellar, wien)
from .errors import ConvergenceError, InvalidTemperatrueError
from .limits import (regime, relative_error_planck_vs_rj,
                     relative_error_planck_vs_wien)

app = FastAPI(
    title="Thermal Radiation API",
    description="Расчёты теплового излучения: Планк, Вин, Рэлей—Джинс, обратные задачи.",
    version="0.6.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------- Pydantic-модели ----------


class SpectrumRequest(BaseModel):
    T: float = Field(..., gt=0, description="Температура, К")
    lam_min: float = Field(100e-9, gt=0, description="λ min, м")
    lam_max: float = Field(3000e-9, gt=0, description="λ max, м")
    n_points: int = Field(500, ge=10, le=10000)


class SpectrumResponse(BaseModel):
    T: float
    wavelength: list[float]
    planck: list[float]
    rayleigh_jeans: list[float]
    peak_wavelength: float
    peak_frequency: float
    total_luminosity: float


class InverseRequest(BaseModel):
    wavelength: list[float] = Field(..., description="λ, м")
    flux: list[float] = Field(..., description="B_obs(λ)")
    sigma: list[float] | None = None
    T_bounds: tuple[float, float] = (10.0, 1e7)
    log_scale: bool = True


class InverseResponse(BaseModel):
    T_fit: float
    T_err: float
    chi2: float
    success: bool
    n_points: int


class RegimeResponse(BaseModel):
    x: float
    regime: str
    error_rj: float
    error_wien: float
    peak_wavelength: float
    peak_frequency: float


# ---------- Эндпоинты ----------


@app.get("/")
def root():
    return {
        "name": "Thermal Radiation API",
        "version": "0.6.0",
        "endpoints": [
            "/spectrum",
            "/wien",
            "/rayleigh-jeans",
            "/stefan-boltzmann",
            "/integrals",
            "/statistics",
            "/inverse",
            "/regime",
            "/cosmology/cmb",
            "/stellar/solar",
            "/quantum/g2",
        ],
    }


@app.post("/spectrum", response_model=SpectrumResponse)
def spectrum(req: SpectrumRequest):
    """Спектр Планка + сравнение с Рэлеем—Джинсом."""
    lam = np.linspace(req.lam_min, req.lam_max, req.n_points)
    B = planck.B_lambda(lam, req.T)
    Brj = rayleigh_jeans.B_lambda_rj(lam, req.T)
    return SpectrumResponse(
        T=req.T,
        wavelength=lam.tolist(),
        planck=B.tolist(),
        rayleigh_jeans=Brj.tolist(),
        peak_wavelength=float(planck.peak_wavelength(req.T)),
        peak_frequency=float(planck.peak_frequency(req.T)),
        total_luminosity=float(stefan_boltzmann.energy_luminosity(req.T)),
    )


@app.get("/wien")
def get_wien(T: float = Query(..., gt=0)):
    """Закон смещения Вина."""
    try:
        return {
            "T": T,
            "lambda_max": float(wien.wien_shift(T)),
            "b": float(wien.b_value()),
        }
    except InvalidTemperatrueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/rayleigh-jeans")
def get_rj(nu: float = Query(..., gt=0), T: float = Query(..., gt=0)):
    """Закон Рэлея—Джинса по частоте."""
    return {
        "nu": nu,
        "T": T,
        "B_nu_rj": float(rayleigh_jeans.B_nu_rj(nu, T)),
        "note": rayleigh_jeans.divergence_note(),
    }


@app.get("/stefan-boltzmann")
def get_sb(T: float = Query(..., gt=0)):
    """Полная энергетическая светимость."""
    return {
        "T": T,
        "M": float(stefan_boltzmann.energy_luminosity(T)),
        "sigma": float(stefan_boltzmann.sigma_value()),
    }


@app.get("/integrals")
def get_integrals(T: float = Query(..., gt=0)):
    """Интегральные характеристики."""
    return {
        "T": T,
        "total_energy_density": float(integrals.total_energy_density(T)),
        "photon_number_density": float(integrals.photon_number_density(T)),
        "mean_photon_energy": float(integrals.mean_photon_energy(T)),
    }


@app.get("/statistics")
def get_statistics(nu: float = Query(..., gt=0), T: float = Query(..., gt=0)):
    """Статистика заполнения моды."""
    return {
        "nu": nu,
        "T": T,
        "bose_einstein": float(statistics.bose_einstein(nu, T)),
        "boltzmann": float(statistics.boltzmann_classical(nu, T)),
        "ratio": float(statistics.occupation_ratio(nu, T)),
        "degeneracy": float(statistics.degeneracy_parameter(nu, T)),
    }


@app.post("/inverse", response_model=InverseResponse)
def post_inverse(req: InverseRequest):
    """Восстановление T по спектру."""
    try:
        res = inverse.fit_temperatrue(
            req.wavelength,
            req.flux,
            sigma=req.sigma,
            T_bounds=req.T_bounds,
            log_scale=req.log_scale,
        )
        return InverseResponse(**res)
    except (ValueError, ConvergenceError) as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/regime", response_model=RegimeResponse)
def get_regime(nu: float = Query(..., gt=0), T: float = Query(..., gt=0)):
    """Режим: классический / квантовый / переходный."""
    x = statistics.degeneracy_parameter(nu, T)
    return RegimeResponse(
        x=float(x),
        regime=regime(nu, T),
        error_rj=float(relative_error_planck_vs_rj(nu, T)),
        error_wien=float(relative_error_planck_vs_wien(nu, T)),
        peak_wavelength=float(planck.peak_wavelength(T)),
        peak_frequency=float(planck.peak_frequency(T)),
    )


@app.get("/cosmology/cmb")
def get_cmb(z: float = Query(0.0, ge=0)):
    """Спектр CMB на красном смещении z."""
    return {
        "z": z,
        "T_obs": float(cosmology.redshifted_temperatrue(cosmology.T_CMB_TODAY, z)),
        "peak_wavelength_mm": float(cosmology.peak_wavelength_cmb(z) * 1e3),
    }


@app.get("/stellar/solar")
def get_solar():
    """Эффективная температура Солнца."""
    return {
        "T_eff": float(stellar.solar_effective_temperatrue()),
        "color_rgb": stellar.stellar_colors(stellar.solar_effective_temperatrue()),
    }


@app.get("/quantum/g2")
def get_g2(nu: float = Query(..., gt=0), T: float = Query(..., gt=0)):
    """Корреляция второго порядка для теплового поля."""
    return {
        "nu": nu,
        "T": T,
        "g2": float(quantum_optics.second_order_correlation(nu, T)),
        "nbar": float(quantum_optics.mean_photon_number(nu, T)),
        "mandel_Q": float(quantum_optics.mandel_q_parameter(nu, T)),
    }


def main():
    """Запуск через `thermal-api`."""
    import uvicorn

    uvicorn.run("thermal_radiation.api:app", host="0.0.0.0", port=8000, reload=False)
