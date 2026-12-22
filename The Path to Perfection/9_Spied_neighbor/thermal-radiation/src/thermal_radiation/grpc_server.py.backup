"""gRPC-сервер для высоконагруженных расчётов.

Генерация стабов:
    python -m grpc_tools.protoc -Iproto \
        --python_out=src/thermal_radiation \
        --grpc_python_out=src/thermal_radiation \
        proto/thermal.proto

Запуск:
    python -m thermal_radiation.grpc_server
"""

from __future__ import annotations

import logging
from concurrent import futures

import grpc
import numpy as np

from . import planck, wien, rayleigh_jeans, stefan_boltzmann, inverse
from .limits import regime, relative_error_planck_vs_rj, relative_error_planck_vs_wien
from .errors import ConvergenceError

try:
    from . import thermal_pb2, thermal_pb2_grpc
    _HAS_STUBS = True
except ImportError:  # pragma: no cover
    thermal_pb2 = None
    thermal_pb2_grpc = None
    _HAS_STUBS = False

logger = logging.getLogger(__name__)


if _HAS_STUBS:
    class ThermalServicer(thermal_pb2_grpc.ThermalRadiationServicer):
        """Реализация gRPC-сервиса."""

        def Planck(self, request, context):
            lam = np.linspace(request.lam_min, request.lam_max,
                              max(request.n_points, 10))
            B = planck.B_lambda(lam, request.temperature)
            Brj = rayleigh_jeans.B_lambda_rj(lam, request.temperature)
            return thermal_pb2.SpectrumReply(
                wavelength=lam.tolist(),
                planck=B.tolist(),
                rayleigh_jeans=Brj.tolist(),
                peak_wavelength=float(planck.peak_wavelength(request.temperature)),
                total_luminosity=float(
                    stefan_boltzmann.energy_luminosity(request.temperature)
                ),
            )

        def StreamSpectrum(self, request, context):
            """Стриминг спектра по точкам (для больших сеток)."""
            lam = np.linspace(request.lam_min, request.lam_max,
                              max(request.n_points, 10))
            B = planck.B_lambda(lam, request.temperature)
            for l, b in zip(lam, B):
                yield thermal_pb2.SpectrumPoint(
                    wavelength=float(l), planck=float(b)
                )

        def Wien(self, request, context):
            return thermal_pb2.WienReply(
                lambda_max=float(wien.wien_shift(request.temperature)),
                b_constant=float(wien.b_value()),
            )

        def Inverse(self, request, context):
            try:
                res = inverse.fit_temperature(
                    np.asarray(request.wavelength),
                    np.asarray(request.flux),
                    sigma=np.asarray(request.sigma) if request.sigma else None,
                    T_bounds=(request.T_min or 10.0, request.T_max or 1e7),
                )
                return thermal_pb2.InverseReply(
                    T_fit=res["T_fit"],
                    T_err=res["T_err"],
                    chi2=res["chi2"],
                    success=res["success"],
                )
            except (ValueError, ConvergenceError) as e:
                context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(e))

        def Regime(self, request, context):
            x = float(
                __import__("thermal_radiation.statistics", fromlist=["x"])
                .degeneracy_parameter(request.nu, request.temperature)
            )
            return thermal_pb2.RegimeReply(
                x=x,
                regime=regime(request.nu, request.temperature),
                error_rj=float(
                    relative_error_planck_vs_rj(request.nu, request.temperature)
                ),
                error_wien=float(
                    relative_error_planck_vs_wien(request.nu, request.temperature)
                ),
            )


def serve(port=50051, max_workers=10):
    """Запускает gRPC-сервер."""
    if not _HAS_STUBS:
        raise ImportError(
            "Стабы gRPC не сгенерированы. Выполните:\n"
            "  python -m grpc_tools.protoc -Iproto "
            "--python_out=src/thermal_radiation "
            "--grpc_python_out=src/thermal_radiation proto/thermal.proto"
        )
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=max_workers))
    thermal_pb2_grpc.add_ThermalRadiationServicer_to_server(
        ThermalServicer(), server
    )
    server.add_insecure_port(f"[::]:{port}")
    server.start()
    logger.info("gRPC-сервер запущен на порту %d", port)
    server.wait_for_termination()


def main():
    logging.basicConfig(level=logging.INFO)
    serve()


if __name__ == "__main__":
    main()
