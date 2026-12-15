import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient
from web.app import app


client = TestClient(app)


def test_index():
    r = client.get("/")
    assert r.status_code == 200
    assert "Wolfram Ruliad" in r.text


def test_api_rule110():
    r = client.get("/api/rule110?width=20&steps=10")
    assert r.status_code == 200
    data = r.json()
    assert len(data["grid"]) == 10
    assert data["width"] == 20


def test_api_hypergraph():
    r = client.get("/api/hypergraph")
    assert r.status_code == 200
    data = r.json()
    assert "vertices" in data
    assert "edges" in data


def test_api_multiway():
    r = client.get("/api/multiway?depth=2")
    assert r.status_code == 200
    data = r.json()
    assert "nodes" in data
    assert "links" in data


def test_api_entropy():
    r = client.get("/api/entropy?budget=500")
    assert r.status_code == 200
    data = r.json()
    assert "curve" in data
    assert len(data["curve"]) > 0


def test_api_benchmark():
    r = client.get("/api/benchmark?sizes=3,4")
    assert r.status_code == 200
    data = r.json()
    assert len(data["results"]) >= 4


def test_api_quantum():
    r = client.get("/api/quantum?sizes=3,4")
    assert r.status_code == 200
    data = r.json()
    assert "3" in data or 3 in data


def test_api_irreducibility():
    r = client.get("/api/irreducibility?width=40&n=15")
    assert r.status_code == 200
    data = r.json()
    assert "ratio" in data
