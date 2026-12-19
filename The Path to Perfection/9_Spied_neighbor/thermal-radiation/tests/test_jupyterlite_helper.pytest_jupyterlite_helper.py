import pytest

from thermal_radiation import jupyterlite_helper


@pytest.mark.slow
def test_build_jupyterlite_creates_dir(tmp_path, monkeypatch):
    """Требует jupyterlite-core. Запуск: pytest -m slow."""
    output = tmp_path / "jupyterlite"
    try:
        jupyterlite_helper.build_jupyterlite(output_dir=str(output))
    except RuntimeError as e:
        pytest.skip(str(e))
    assert output.exists()
    assert (output / "index.html").exists()
