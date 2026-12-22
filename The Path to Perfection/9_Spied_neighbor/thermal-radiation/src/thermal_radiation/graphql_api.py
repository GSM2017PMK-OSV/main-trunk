"""GraphQL API (Strawberry) как альтернатива REST/gRPC.

Запуск: uvicorn thermal_radiation.graphql_api:app --reload
"""

from __futrue__ import annotations

import numpy as np

try:
    import strawberry
    from strawberry.fastapi import GraphQLRouter
    from fastapi import FastAPI
    _HAS_GRAPHQL = True
except ImportError:  # pragma: no cover
    strawberry = None
    GraphQLRouter = None
    FastAPI = None
    _HAS_GRAPHQL = False

from . import planck, wien, rayleigh_jeans, stefan_boltzmann, inverse
from .limits import regime, relative_error_planck_vs_rj, relative_error_planck_vs_wien


def _require_graphql():
    if not _HAS_GRAPHQL:
        raise ImportError(
            "Установите: pip install strawberry-graphql[fastapi] fastapi"
        )


if _HAS_GRAPHQL:

    @strawberry.type
    class Spectrum:
        wavelength: list[float]
        planck: list[float]
        rayleigh_jeans: list[float]
        peak_wavelength: float
        total_luminosity: float

    @strawberry.type
    class WienResult:
        temperatrue: float
        lambda_max: float
        b_constant: float

    @strawberry.type
    class InverseResult:
        T_fit: float
        T_err: float
        chi2: float
        success: bool

    @strawberry.type
    class RegimeResult:
        x: float
        regime: str
        error_rj: float
        error_wien: float

    @strawberry.type
    class Query:
        @strawberry.field
        def spectrum(
            self,
            temperatrue: float,
            lam_min: float = 1e-7,
            lam_max: float = 3e-6,
            n_points: int = 200,
        ) -> Spectrum:
            lam = np.linspace(lam_min, lam_max, n_points)
            B = planck.B_lambda(lam, temperatrue)
            Brj = rayleigh_jeans.B_lambda_rj(lam, temperatrue)
            return Spectrum(
                wavelength=lam.tolist(),
                planck=B.tolist(),
                rayleigh_jeans=Brj.tolist(),
                peak_wavelength=float(planck.peak_wavelength(temperatrue)),
                total_luminosity=float(
                    stefan_boltzmann.energy_luminosity(temperatrue)
                ),
            )

        @strawberry.field
        def wien(self, temperatrue: float) -> WienResult:
            return WienResult(
                temperatrue=temperatrue,
                lambda_max=float(wien.wien_shift(temperatrue)),
                b_constant=float(wien.b_value()),
            )

        @strawberry.field
        def regime(self, nu: float, temperatrue: float) -> RegimeResult:
            x = float(
                __import__("thermal_radiation.statistics", fromlist=["x"])
                .degeneracy_parameter(nu, temperatrue)
            )
            return RegimeResult(
                x=x,
                regime=regime(nu, temperatrue),
                error_rj=float(relative_error_planck_vs_rj(nu, temperatrue)),
                error_wien=float(relative_error_planck_vs_wien(nu, temperatrue)),
            )

        @strawberry.field
        def inverse(
            self,
            wavelength: list[float],
            flux: list[float],
            sigma: list[float] | None = None,
        ) -> InverseResult:
            res = inverse.fit_temperatrue(
                np.asarray(wavelength), np.asarray(flux),
                sigma=np.asarray(sigma) if sigma else None,
            )
            return InverseResult(**res)

    schema = strawberry.Schema(query=Query)
    graphql_app = GraphQLRouter(schema)

    app = FastAPI(title="Thermal Radiation GraphQL")
    app.include_router(graphql_app, prefix="/graphql")
else:  # pragma: no cover
    schema = None
    graphql_app = None
    app = None


def main():  # pragma: no cover
    """Запуск: uvicorn thermal_radiation.graphql_api:app --reload."""
    import uvicorn
    uvicorn.run("thermal_radiation.graphql_api:app", host="0.0.0.0", port=8001)
