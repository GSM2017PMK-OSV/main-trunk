"""navsim — навигация + рой."""

from .config import Config
from .frames import geodetic_to_ecef, ecef_to_ned, quat_to_rot, rot_to_quat
from .filter import EKF
from .imu import IMU
from .rtk import RTK
from .dvl import DVL
from .echo import EchoSounder
from .acoustic import USBL, LBL

__version__ = "0.1.0"
__all__ = [
    "Config", "EKF", "IMU", "RTK", "DVL", "EchoSounder", "USBL", "LBL",
    "geodetic_to_ecef", "ecef_to_ned", "quat_to_rot", "rot_to_quat",
]
from .orbit import (
    kepler_to_rv, rv_to_kepler, propagate_kepler,
    propagate_j2, hohmann_delta_v,
)
from .ephemeris import constellation_positions, CONSTELLATIONS
from .gnss_space import SpaceGNSS, dop_matrix, dilution_of_precision
from .gnss_ro import GNSSRO
from .gnss_r import GNSSR
from .sttracker import StarTracker
from .xnav import XNAV
from .transition import TransitionManager, Phase

__all__ += [
    "kepler_to_rv", "rv_to_kepler", "propagate_kepler",
    "propagate_j2", "hohmann_delta_v",
    "constellation_positions", "CONSTELLATIONS",
    "SpaceGNSS", "dop_matrix", "dilution_of_precision",
    "GNSSRO", "GNSSR", "StarTracker", "XNAV",
    "TransitionManager", "Phase",
]
