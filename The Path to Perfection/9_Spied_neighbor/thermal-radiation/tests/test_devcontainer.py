import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_devcontainer_json():
    path = ROOT / ".devcontainer/devcontainer.json"
    assert path.exists()
    data = json.loads(path.read_text())
    assert data["name"] == "thermal-radiation"
    assert "build" in data
    assert "postCreateCommand" in data


def test_devcontainer_dockerfile():
    assert (ROOT / ".devcontainer/Dockerfile").exists()


def test_devcontainer_post_create():
    path = ROOT / ".devcontainer/postCreateCommand.sh"
    assert path.exists()
    text = path.read_text()
    assert "pip install" in text
    assert "pytest" in text


def test_devcontainer_ports():
    data = json.loads((ROOT / ".devcontainer/devcontainer.json").read_text())
    ports = data.get("forwardPorts", [])
    assert 8000 in ports
    assert 8501 in ports
    assert 50051 in ports
