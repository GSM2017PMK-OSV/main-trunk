import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient
from web.app import app


def test_ws_rule110():
    client = TestClient(app)
    with client.websocket_connect("/ws/rule110") as ws:
        ws.send_json({"width": 20, "delay": 0.01})
        data = ws.receive_json()
        assert data["type"] == "frame"
        assert len(data["state"]) == 20
        # получим ещё пару кадров
        for _ in range(2):
            data = ws.receive_json()
            assert data["type"] == "frame"
