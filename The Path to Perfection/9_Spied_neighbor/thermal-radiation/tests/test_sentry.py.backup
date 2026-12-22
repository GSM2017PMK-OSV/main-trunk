from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_sentry_script_exists():
    assert (ROOT / "observability/sentry/init.py").exists()


def test_sentry_imports():
    import sys
    sys.path.insert(0, str(ROOT / "observability/sentry"))
    import init as sentry_init
    assert hasattr(sentry_init, "init_sentry")
    assert hasattr(sentry_init, "capture_exception")
