from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_pixie_deploy_exists():
    assert (ROOT / "observability/pixie/deploy.sh").exists()


def test_pixie_deploy_has_px_deploy():
    text = (ROOT / "observability/pixie/deploy.sh").read_text()
    assert "px deploy" in text


def test_pixie_setup_script():
    assert (ROOT / "scripts/setup_pixie.py").exists()
