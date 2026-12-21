import pytest

yaml = pytest.importorskip("yaml")

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_thanos_ruler_exists():
    assert (ROOT / "observability/thanos-ruler/docker-compose.yml").exists()


def test_thanos_ruler_compose_valid():
    data = yaml.safe_load(
        (ROOT / "observability/thanos-ruler/docker-compose.yml").read_text()
    )
    assert "services" in data
    assert "thanos-ruler" in data["services"]


def test_thanos_ruler_rules():
    data = yaml.safe_load(
        (ROOT / "observability/thanos-ruler/rules/thermal-radiation.yaml").read_text()
    )
    assert "groups" in data
    rules = data["groups"][0]["rules"]
    assert len(rules) >= 5
    for rule in rules:
        assert "alert" in rule
        assert "expr" in rule


def test_thanos_ruler_setup_script():
    assert (ROOT / "scripts/setup_thanos_ruler.py").exists()
