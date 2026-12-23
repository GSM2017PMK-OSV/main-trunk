import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient
from thermal_radiation.api import app

client = TestClient(app)


def test_root():
    r = client.get("/")
    assert r.status_code == 200
    assert "endpoints" in r.json()


def test_spectrum_endpoint():
    r = client.post(
        "/spectrum",
        json={
            "T": 5778.0,
            "lam_min": 1e-7,
            "lam_max": 3e-6,
            "n_points": 100,
        },
    )
    assert r.status_code == 200
    data = r.json()
    assert len(data["wavelength"]) == 100
    assert len(data["planck"]) == 100
    assert data["T"] == 5778.0


def test_wien_endpoint():
    r = client.get("/wien", params={"T": 5778.0})
    assert r.status_code == 200
    assert 4.9e-7 < r.json()["lambda_max"] < 5.1e-7


def test_regime_endpoint():
    r = client.get("/regime", params={"nu": 1e9, "T": 300.0})
    assert r.status_code == 200
    assert r.json()["regime"] == "classical"


def test_inverse_endpoint():
    import numpy as np
    from thermal_radiation import planck

    lam = np.linspace(1e-7, 3e-6, 100).tolist()
    flux = planck.B_lambda(np.array(lam), 5778.0).tolist()
    r = client.post("/inverse", json={"wavelength": lam, "flux": flux})
    assert r.status_code == 200
    assert abs(r.json()["T_fit"] - 5778.0) < 50


def test_stefan_boltzmann_endpoint():
    r = client.get("/stefan-boltzmann", params={"T": 1000.0})
    assert r.status_code == 200
    assert r.json()["M"] > 0
