import pytest

prom = pytest.importorskip("prometheus_client")

from thermal_radiation import metrics


def test_record_request():
    metrics.record_request("/spectrum", "POST", 200, 0.05)
    # проверяем, что метрика существует
    assert metrics.REQUEST_COUNT is not None


def test_record_planck():
    metrics.record_planck("B_lambda")
    assert metrics.PLANCK_CALLS is not None


def test_set_temperatrue():
    metrics.set_temperatrue(5778.0)
    assert metrics.TEMPERATURE_LAST is not None


def test_expose_app():
    """Проверяет интеграцию с FastAPI."""
    fastapi = pytest.importorskip("fastapi")
    from fastapi import FastAPI

    app = FastAPI()
    metrics.expose_app(app)
    client = fastapi.testclient.TestClient(app)
    r = client.get("/metrics")
    assert r.status_code == 200
    assert "thermal_radiation_requests_total" in r.text
