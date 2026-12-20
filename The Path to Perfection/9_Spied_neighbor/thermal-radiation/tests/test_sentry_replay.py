import pytest

yaml = pytest.importorskip("yaml")

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_sentry_replay_config_exists():
    assert (ROOT / "observability/sentry-replay/config.yaml").exists()


def test_sentry_replay_valid():
    data = yaml.safe_load(
        (ROOT / "observability/sentry-replay/config.yaml").read_text()
    )
    sentry = data["sentry"]
    assert "replays_session_sample_rate" in sentry
    assert "replays_on_error_sample_rate" in sentry


def test_sentry_replay_privacy():
    data = yaml.safe_load(
        (ROOT / "observability/sentry-replay/config.yaml").read_text()
    )
    sentry = data["sentry"]
    assert sentry["mask_all_text"] is True
    assert sentry["mask_all_inputs"] is True


def test_sentry_replay_setup_script():
    assert (ROOT / "scripts/setup_sentry_replay.py").exists()
