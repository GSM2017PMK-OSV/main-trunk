import pytest
from hydrogen import R_H, all_series, series_lines, wavelength_nm, wavenumber


def test_balmer_halpha():
    # Hα 3→2 ≈ 656.3 нм
    assert wavelength_nm(2, 3) == pytest.approx(656.3, abs=0.5)


def test_lyman_alpha():
    # Lyα 2→1 ≈ 121.6 нм
    assert wavelength_nm(1, 2) == pytest.approx(121.6, abs=0.5)


def test_paschen_alpha():
    # 4→3 ≈ 1875 нм
    assert wavelength_nm(3, 4) == pytest.approx(1875.0, abs=5.0)


def test_wavenumber_formula():
    assert wavenumber(2, 3) == pytest.approx(R_H * (1 / 4 - 1 / 9), rel=1e-12)


def test_limit_convergence():
    l1 = wavelength_nm(2, 100)
    l2 = wavelength_nm(2, 200)
    assert l1 < l2 < 364.7
    assert l2 == pytest.approx(364.6, abs=0.5)


def test_series_monotonic():
    lines = series_lines(2, 10)
    lams = [l["wavelength_nm"] for l in lines]
    assert lams == sorted(lams, reverse=True)


def test_all_series_present():
    s = all_series()
    for name in ("Lyman", "Balmer", "Paschen", "Brackett", "Pfund", "Humphreys"):
        assert name in s
