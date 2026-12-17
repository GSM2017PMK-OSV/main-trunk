"""Эфемериды GNSS-созвездий (упрощённо, круговые орбиты)."""
import numpy as np
from .orbit import kepler_to_rv, MU_EARTH

# Высоты и наклонения реальных созвездий
CONSTELLATIONS = {
    "GPS":     dict(alt=20200e3, inc=np.deg2rad(55.0), n_sats=24),
    "GLONASS": dict(alt=19100e3, inc=np.deg2rad(64.8), n_sats=24),
    "Galileo": dict(alt=23222e3, inc=np.deg2rad(56.0), n_sats=24),
    "BeiDou":  dict(alt=21528e3, inc=np.deg2rad(55.0), n_sats=24),
}

def constellation_positions(name: str, t: float) -> np.ndarray:
    """Позиции спутников в ECI (n_sats, 3) на момент t (с)."""
    c = CONSTELLATIONS[name]
    r_orb = 6378137.0 + c["alt"]
    a = r_orb
    n = np.sqrt(MU_EARTH / a**3)
    sats = []
    for k in range(c["n_sats"]):
        raan = 2 * np.pi * k / c["n_sats"]
        nu = n * t + raan
        r, _ = kepler_to_rv(a, 0.0, c["inc"], raan, 0.0, nu)
        sats.append(r)
    return np.array(sats)
