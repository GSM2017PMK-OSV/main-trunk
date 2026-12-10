"""Newtonian degree-2 tide-generating potentials."""
import numpy as np
from .constants import (
    G, M_MOON, M_SUN, R_EARTH, MEAN_MOON_DISTANCE, AU,
)

def p2(x):
    x = np.asarray(x, dtype=float)
    return 0.5 * (3.0 * x*x - 1.0)

def body_tide_potential(cos_zenith, mass, distance):
    """Degree-2 tide-generating potential in m²/s²."""
    return G * mass * R_EARTH**2 / distance**3 * p2(cos_zenith)

def equilibrium_potential(latitude_rad, hour_angle_rad, declination_rad,
                          mass, distance):
    """Potential at geographic latitude, hour angle and body declination."""
    cosz = (
        np.sin(latitude_rad) * np.sin(declination_rad)
        + np.cos(latitude_rad) * np.cos(declination_rad)
        * np.cos(hour_angle_rad)
    )
    return body_tide_potential(np.clip(cosz, -1.0, 1.0), mass, distance)

def moon_sun_equilibrium_height(latitude_deg, moon_hour_angle_deg,
                                moon_declination_deg=0.0,
                                sun_hour_angle_deg=0.0,
                                sun_declination_deg=0.0,
                                gravity=9.80665,
                                moon_distance=MEAN_MOON_DISTANCE,
                                sun_distance=AU):
    """Combined equilibrium height (m), not a coastal tide prediction."""
    lat = np.deg2rad(latitude_deg)
    um = equilibrium_potential(
        lat, np.deg2rad(moon_hour_angle_deg),
        np.deg2rad(moon_declination_deg), M_MOON, moon_distance
    )
    us = equilibrium_potential(
        lat, np.deg2rad(sun_hour_angle_deg),
        np.deg2rad(sun_declination_deg), M_SUN, sun_distance
    )
    return (um + us) / gravity
