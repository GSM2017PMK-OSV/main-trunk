import json
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_update_doi_json(tmp_path, monkeypatch):
    """Проверяет, что update_doi обновляет JSON."""
    # копируем карточку во временную директорию
    card = json.loads((ROOT / "model-card.json").read_text())
    card_path = tmp_path / "model-card.json"
    card_path.write_text(json.dumps(card, ensure_ascii=False, indent=2))

    # импортируем и вызываем функцию напрямую
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    import update_doi as upd

    monkeypatch.setattr(upd, "ROOT", tmp_path)
    old = upd.update_json("10.5281/zenodo.9999999")
    new_card = json.loads(card_path.read_text())
    assert new_card["citation"]["doi"] == "10.5281/zenodo.9999999"
    assert old != new_card["citation"]["doi"]
