import pytest

grpc = pytest.importorskip("grpc")

from thermal_radiation import grpc_server


def test_grpc_stubs_available():
    assert grpc_server._HAS_STUBS, (
        "Сгенерируйте стабы: python -m grpc_tools.protoc ..."
    )


def test_servicer_planck():
    if not grpc_server._HAS_STUBS:
        pytest.skip("Стабы не сгенерированы")
    from thermal_radiation import thermal_pb2
    servicer = grpc_server.ThermalServicer()
    req = thermal_pb2.PlanckRequest(
        temperature=5778.0, lam_min=1e-7, lam_max=3e-6, n_points=100
    )
    reply = servicer.Planck(req, None)
    assert len(reply.wavelength) == 100
    assert reply.total_luminosity > 0


def test_servicer_wien():
    if not grpc_server._HAS_STUBS:
        pytest.skip("Стабы не сгенерированы")
    from thermal_radiation import thermal_pb2
    servicer = grpc_server.ThermalServicer()
    req = thermal_pb2.WienRequest(temperature=5778.0)
    reply = servicer.Wien(req, None)
    assert 4.9e-7 < reply.lambda_max < 5.1e-7


def test_servicer_stream():
    if not grpc_server._HAS_STUBS:
        pytest.skip("Стабы не сгенерированы")
    from thermal_radiation import thermal_pb2
    servicer = grpc_server.ThermalServicer()
    req = thermal_pb2.PlanckRequest(
        temperature=5778.0, lam_min=1e-7, lam_max=3e-6, n_points=20
    )
    points = list(servicer.StreamSpectrum(req, None))
    assert len(points) == 20
