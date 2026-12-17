import csv
import os
import pytest
from hydrogen import wavelength_nm

DATA = os.path.join(os.path.dirname(__file__), "..", "src", "hydrogen",
                    "data", "nist_lines.csv")


def _load():
    with open(DATA, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_model_matches_nist():
    """Сверка модели с эталонными линиями NIST ASD."""
    tol_nm = 1.0  # допуск, нм
    for row in _load():
        k = int(row["k"]); n = int(row["n"])
        lam_nist = float(row["wavelength_nm"])
        lam_model = wavelength_nm(k, n)
        assert abs(lam_model - lam_nist) < tol_nm, \
            f"{row['name']}: model={lam_model:.2f}, NIST={lam_nist:.2f}"


def test_named_lines_present():
    rows = _load()
    names = {r["name"] for r in rows}
    for must in ("H-alpha", "Ly-alpha", "Pa-alpha"):
        assert must in names
