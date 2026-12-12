"""Тесты FastAPI через TestClient"""
import pytest
from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
    assert "NeuralMama" in r.json()["family"]


def test_root_redirects_to_docs():
    r = client.get("/", follow_redirects=False)
    assert r.status_code in (307, 302)
    assert "/docs" in r.headers["location"]


def test_family_list():
    r = client.get("/family/")
    assert r.status_code == 200
    assert len(r.json()["members"]) == 4


def test_recipes():
    r = client.get("/concrete/recipes")
    assert r.status_code == 200
    assert "M300" in r.json()


def test_calculate_ok():
    r = client.post("/concrete/calculate", json={"volume_m3": 10, "grade": "M300"})
    assert r.status_code == 200
    body = r.json()
    assert body["recipe"]["cement_kg"] == 3500.0


def test_calculate_invalid_grade():
    r = client.post("/concrete/calculate", json={"volume_m3": 10, "grade": "M999"})
    assert r.status_code == 422  # pydantic pattern


def test_full_cycle():
    r = client.post("/concrete/full-cycle", json={"volume_m3": 5, "grade": "M200"})
    assert r.status_code == 200
    body = r.json()
    for key in ["prepare", "ingredients", "mixing", "pour",
                "compaction", "leveling", "curing"]:
        assert key in body


def test_build_house_no_viz():
    r = client.post("/house/build",
                    json={"floors": 2, "area_m2": 100, "grade": "M300",
                          "ambient_temp_c": 20, "visualize": False})
    assert r.status_code == 200
    assert r.json()["summary"]["concrete_m3"] > 0


def test_build_house_with_viz(tmp_path, monkeypatch):
    import api.routes.house as house_mod
    monkeypatch.setattr(house_mod, "OUTPUT_DIR", tmp_path)
    r = client.post("/house/build",
                    json={"floors": 1, "area_m2": 50, "grade": "M200",
                          "ambient_temp_c": 20, "visualize": True})
    assert r.status_code == 200
    body = r.json()
    assert "visualizations" in body
    assert len(list(tmp_path.glob("*.html"))) == 2
