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
from .relativity import (
    gravitational_time_dilation, kinematic_time_dilation,
    sagnac_correction, clock_bias_from_relativity,
)
from .gating import GatedEKF, mahalanobis_distance
from .health import HealthMonitor, SensorHealth
from .registry import sensors_for_phase, SENSOR_PHASE_MAP
from .simulator import Simulator, SimulatorState
from .aero import AscentModel, atmospheric_density, drag_force, heat_flux
from .radiation import RadiationModel
from .ambiguity import AmbiguityResolver, PhaseObservable
from .imu_calib import IMUCalibration, allan_variance

__all__ += [
    "gravitational_time_dilation", "kinematic_time_dilation",
    "sagnac_correction", "clock_bias_from_relativity",
    "GatedEKF", "mahalanobis_distance",
    "HealthMonitor", "SensorHealth",
    "sensors_for_phase", "SENSOR_PHASE_MAP",
    "Simulator", "SimulatorState",
    "AscentModel", "atmospheric_density", "drag_force", "heat_flux",
    "RadiationModel",
    "AmbiguityResolver", "PhaseObservable",
    "IMUCalibration", "allan_variance",
]
