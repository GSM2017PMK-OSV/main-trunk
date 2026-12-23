"""navsim — навигация + рой."""

from .acoustic import LBL, USBL
from .config import Config
from .dvl import DVL
from .echo import EchoSounder
from .filter import EKF
from .frames import ecef_to_ned, geodetic_to_ecef, quat_to_rot, rot_to_quat
from .imu import IMU
from .rtk import RTK

__version__ = "0.1.0"
__all__ = [
    "Config",
    "EKF",
    "IMU",
    "RTK",
    "DVL",
    "EchoSounder",
    "USBL",
    "LBL",
    "geodetic_to_ecef",
    "ecef_to_ned",
    "quat_to_rot",
    "rot_to_quat",
]
from .ephemeris import CONSTELLATIONS, constellation_positions
from .gnss_r import GNSSR
from .gnss_ro import GNSSRO
from .gnss_space import SpaceGNSS, dilution_of_precision, dop_matrix
from .orbit import (hohmann_delta_v, kepler_to_rv, propagate_j2,
                    propagate_kepler, rv_to_kepler)
from .sttracker import StarTracker
from .transition import Phase, TransitionManager
from .xnav import XNAV

__all__ += [
    "kepler_to_rv",
    "rv_to_kepler",
    "propagate_kepler",
    "propagate_j2",
    "hohmann_delta_v",
    "constellation_positions",
    "CONSTELLATIONS",
    "SpaceGNSS",
    "dop_matrix",
    "dilution_of_precision",
    "GNSSRO",
    "GNSSR",
    "StarTracker",
    "XNAV",
    "TransitionManager",
    "Phase",
]
from .aero import AscentModel, atmospheric_density, drag_force, heat_flux
from .ambiguity import AmbiguityResolver, PhaseObservable
from .gating import GatedEKF, mahalanobis_distance
from .health import HealthMonitor, SensorHealth
from .imu_calib import IMUCalibration, allan_variance
from .radiation import RadiationModel
from .registry import SENSOR_PHASE_MAP, sensors_for_phase
from .relativity import (clock_bias_from_relativity,
                         gravitational_time_dilation, kinematic_time_dilation,
                         sagnac_correction)
from .simulator import Simulator, SimulatorState

__all__ += [
    "gravitational_time_dilation",
    "kinematic_time_dilation",
    "sagnac_correction",
    "clock_bias_from_relativity",
    "GatedEKF",
    "mahalanobis_distance",
    "HealthMonitor",
    "SensorHealth",
    "sensors_for_phase",
    "SENSOR_PHASE_MAP",
    "Simulator",
    "SimulatorState",
    "AscentModel",
    "atmospheric_density",
    "drag_force",
    "heat_flux",
    "RadiationModel",
    "AmbiguityResolver",
    "PhaseObservable",
    "IMUCalibration",
    "allan_variance",
]
