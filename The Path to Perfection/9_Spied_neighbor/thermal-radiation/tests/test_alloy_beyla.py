from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_alloy_beyla_config_exists():
    assert (ROOT / "observability/alloy-beyla/config.alloy").exists()


def test_alloy_beyla_has_beyla():
    text = (ROOT / "observability/alloy-beyla/config.alloy").read_text()
    assert "beyla.ebpf" in text


def test_alloy_beyla_has_loki():
    text = (ROOT / "observability/alloy-beyla/config.alloy").read_text()
    assert "loki.write" in text


def test_alloy_beyla_has_prometheus():
    text = (ROOT / "observability/alloy-beyla/config.alloy").read_text()
    assert "prometheus.remote_write" in text


def test_alloy_beyla_setup_script():
    assert (ROOT / "scripts/setup_alloy_beyla.py").exists()
