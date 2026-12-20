import json
from pathlib import Path

import pytest

jsonschema = pytest.importorskip("jsonschema")

ROOT = Path(__file__).resolve().parents[1]


def test_model_card_valid():
    """model-card.json валиден по JSON Schema."""
    schema = json.loads((ROOT / "schemas/model-card.schema.json").read_text())
    card = json.loads((ROOT / "model-card.json").read_text())
    jsonschema.validate(instance=card, schema=schema)


def test_constants_match_codata():
    """Константы в карточке совпадают с CODATA."""
    card = json.loads((ROOT / "model-card.json").read_text())
    c = card["physics"]["constants"]
    assert c["h"] == 6.62607015e-34
    assert c["k"] == 1.380649e-23
    assert c["c"] == 299792458.0
    assert c["sigma"] == 5.670374419e-8
    assert c["b_wien"] == 2.897771955e-3
    assert c["x_max"] == 4.965114231744276


def test_version_matches_package():
    """Версия карточки = версия пакета."""
    import thermal_radiation
    card = json.loads((ROOT / "model-card.json").read_text())
    assert card["version"] == thermal_radiation.__version__


def test_required_formulas_present():
    """Все обязательные формулы на месте."""
    card = json.loads((ROOT / "model-card.json").read_text())
    formulas = card["physics"]["formulas"]
    for key in ["planck_nu", "planck_lambda", "wien_shift",
                "rayleigh_jeans", "stefan_boltzmann"]:
        assert key in formulas
        assert len(formulas[key]) > 10


def test_links_are_urls():
    """Ссылки — корректные URL."""
    card = json.loads((ROOT / "model-card.json").read_text())
    for key, url in card["links"].items():
        assert url.startswith("http"), f"{key}: {url}"


def test_readiness_booleans():
    """Readiness — только булевы значения."""
    card = json.loads((ROOT / "model-card.json").read_text())
    for key, val in card["readiness"].items():
        assert isinstance(val, bool), f"{key}: {val}"
