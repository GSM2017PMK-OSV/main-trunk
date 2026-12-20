from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_alloy_config_exists():
    assert (ROOT / "observability/alloy/config.alloy").exists()


def test_alloy_config_has_loki():
    text = (ROOT / "observability/alloy/config.alloy").read_text()
    assert "loki.write" in text
    assert "loki.source.file" in text


def test_alloy_config_has_prometheus():
    text = (ROOT / "observability/alloy/config.alloy").read_text()
    assert "prometheus.scrape" in text


def test_migrate_script_exists():
    assert (ROOT / "scripts/migrate_promtail_to_alloy.py").exists()
