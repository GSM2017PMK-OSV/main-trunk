import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_dashboards_exist():
    dashboards_dir = ROOT / "observability/grafana/dashboards"
    files = list(dashboards_dir.glob("*.json"))
    assert len(files) >= 2


def test_dashboards_valid_json():
    for f in (ROOT / "observability/grafana/dashboards").glob("*.json"):
        json.loads(f.read_text())


def test_dashboard_panels():
    for f in (ROOT / "observability/grafana/dashboards").glob("*.json"):
        data = json.loads(f.read_text())
        assert "panels" in data
        assert len(data["panels"]) >= 1
        for p in data["panels"]:
            assert "type" in p
            assert "title" in p


def test_datasources_valid():
    import yaml
    data = yaml.safe_load(
        (ROOT / "observability/grafana/provisioning/datasources.yml").read_text()
    )
    assert "datasources" in data
    assert any(d["type"] == "prometheus" for d in data["datasources"])
