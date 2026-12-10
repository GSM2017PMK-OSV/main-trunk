"""Physical constants and standard tidal constituent speeds."""
import numpy as np

G = 6.67430e-11
M_EARTH = 5.9722e24
M_MOON = 7.342e22
M_SUN = 1.98847e30
R_EARTH = 6_371_000.0
AU = 149_597_870_700.0
MEAN_MOON_DISTANCE = 384_400_000.0
EARTH_ROTATION_RATE = 7.2921150e-5
STANDARD_GRAVITY = 9.80665

# Conventional mean angular speeds, degrees per mean solar hour.
# Constituent phase convention in this package:
# eta(t) = H*cos(speed*(t-t0) - phase_lag).
CONSTITUENT_SPEEDS = {
    "Q1": 13.3986609,
    "O1": 13.9430356,
    "P1": 14.9589314,
    "K1": 15.0410686,
    "N2": 28.4397295,
    "M2": 28.9841042,
    "S2": 30.0000000,
    "K2": 30.0821373,
}
