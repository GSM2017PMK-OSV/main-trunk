from death_star.api.app import app
from fastapi.testclient import TestClient

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_run_dj():
    r = client.post("/run", json={"n": 3, "eps": 0, "shots": 3, "seed": 1})
    assert r.status_code == 200
    assert len(r.json()["outcomes"]) == 3


def test_recommend():
    r = client.post("/recommend", json={"cfg": {"n": 6}, "g": 5})
    assert r.status_code == 200
    assert "strategy" in r.json()


def test_agents_offline():
    r = client.post("/agents", json={"n": 4, "q": 1e-3, "strong": True})
    assert r.status_code == 200
    body = r.json()
    assert "scout" in body and "commander" in body


def test_selflearn_api():
    r = client.post("/selflearn", json={"epochs": 2, "batch": 4})
    assert r.status_code == 200
    assert "final_acc" in r.json()


def test_decide():
    r = client.post("/decide", json={"n": 8, "p_theta": 0.99})
    assert r.status_code == 200
