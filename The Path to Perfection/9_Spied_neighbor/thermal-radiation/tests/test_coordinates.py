import pytest

astropy = pytest.importorskip("astropy")

from thermal_radiation import coordinates


def test_airmass_zenith():
    X = coordinates.airmass_from_altitude(90.0)
    assert abs(X - 1.0) < 1e-6


def test_airmass_horizon():
    X = coordinates.airmass_from_altitude(0.0)
    assert X is None


def test_atmospheric_transmission():
    T = coordinates.atmospheric_transmission(90.0, tau0=0.1)
    assert 0.85 < T < 1.0


def test_altaz_observation():
    res = coordinates.altaz_at_observation(
        ra_deg=83.633,
        dec_deg=22.014,
        lat_deg=51.477,
        lon_deg=0.0,
        height_m=0.0,
        time_iso="2025-01-01T00:00:00",
    )
    assert -90 <= res["alt_deg"] <= 90
    assert 0 <= res["az_deg"] <= 360
