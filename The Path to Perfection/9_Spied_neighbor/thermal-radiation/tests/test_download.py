import pytest

from thermal_radiation import download
from thermal_radiation.errors import DataNotFoundError


@pytest.mark.network
def test_download_cobe_firas_live():
    """Требует сети. Запуск: pytest -m network."""
    try:
        data = download.download_cobe_firas(save=False)
        assert len(data["frequency_ghz"]) > 10
    except DataNotFoundError:
        pytest.skip("Нет сети или URL изменился")


def test_load_cmb_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(download, "DATA_DIR", tmp_path)
    with pytest.raises(DataNotFoundError):
        download.load_cmb()
