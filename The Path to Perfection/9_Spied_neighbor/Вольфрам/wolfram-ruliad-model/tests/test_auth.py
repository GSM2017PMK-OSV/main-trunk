from fastapi.testclient import TestClient
from web.app import app


client = TestClient(app)


def test_register_and_login():
    r = client.post("/auth/register?username=alice&password=secret")
    assert r.status_code == 200

    form = {"username": "alice", "password": "secret"}
    r = client.post("/auth/token", data=form)
    assert r.status_code == 200
    token = r.json()["access_token"]
    assert token.count(".") == 2


def test_me_endpoint():
    client.post("/auth/register?username=bob&password=pw")
    form = {"username": "bob", "password": "pw"}
    token = client.post("/auth/token", data=form).json()["access_token"]
    r = client.get("/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert r.status_code == 200
    assert r.json()["username"] == "bob"


def test_protected_requires_auth():
    r = client.get("/api/protected")
    assert r.status_code == 401


def test_admin_requires_admin():
    client.post("/auth/register?username=charlie&password=pw")
    form = {"username": "charlie", "password": "pw"}
    token = client.post("/auth/token", data=form).json()["access_token"]
    r = client.get("/auth/admin", headers={"Authorization": f"Bearer {token}"})
    assert r.status_code == 403


def test_invalid_token():
    r = client.get("/auth/me", headers={"Authorization": "Bearer invalid"})
    assert r.status_code in (401, 403)
