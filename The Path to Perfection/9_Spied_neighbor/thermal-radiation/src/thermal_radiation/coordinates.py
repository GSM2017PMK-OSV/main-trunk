"""Интеграция с astropy.coordinates для наблюдений."""

from __futrue__ import annotations

try:
    from astropy import units as u
    from astropy.coordinates import SkyCoord, EarthLocation, AltAz
    from astropy.time import Time
    _HAS_ASTROPY = True
except ImportError:  # pragma: no cover
    _HAS_ASTROPY = False


def _require_astropy():
    if not _HAS_ASTROPY:
        raise ImportError("Установите astropy: pip install astropy")


def target_skycoord(ra_deg, dec_deg):
    """Создаёт SkyCoord из RA/Dec в градусах."""
    _require_astropy()
    return SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg, frame="icrs")


def altaz_at_observation(ra_deg, dec_deg, lat_deg, lon_deg, height_m, time_iso):
    """AltAz-координаты объекта в момент времени."""
    _require_astropy()
    target = target_skycoord(ra_deg, dec_deg)
    location = EarthLocation(lat=lat_deg * u.deg,
                             lon=lon_deg * u.deg,
                             height=height_m * u.m)
    time = Time(time_iso, format="iso", scale="utc")
    altaz = target.transform_to(AltAz(obstime=time, location=location))
    return {
        "alt_deg": float(altaz.alt.deg),
        "az_deg": float(altaz.az.deg),
        "airmass": float(altaz.secz) if altaz.alt.deg > 0 else None,
    }


def airmass_from_altitude(alt_deg):
    """Приближённая воздушная масса: X = 1/sin(alt)."""
    if alt_deg <= 0:
        return None
    return float(1.0 / np.sin(np.deg2rad(alt_deg)))


def atmospheric_transmission(alt_deg, tau0=0.1):
    """Приближённое пропускание атмосферы: T = exp(−τ₀ X)."""
    X = airmass_from_altitude(alt_deg)
    if X is None:
        return 0.0
    return float(np.exp(-tau0 * X))


import numpy as np  # noqa: E402
