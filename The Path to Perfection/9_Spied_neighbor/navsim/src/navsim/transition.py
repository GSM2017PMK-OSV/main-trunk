"""Логика перехода: вода → поверхность → орбита."""
import numpy as np
from enum import Enum

class Phase(Enum):
    UNDERWATER = "underwater"
    SURFACE    = "surface"
    ASCENT     = "ascent"
    ORBIT      = "orbit"

class TransitionManager:
    """Управляет доступностью сенсоров по фазам."""
    def __init__(self):
        self.phase = Phase.UNDERWATER
        self.time_in_phase = 0.0

    def update(self, altitude_m: float, dt: float):
        """Автоматическое переключение фаз по высоте (NED)."""
        self.time_in_phase += dt
        if altitude_m < -1.0:
            new_phase = Phase.UNDERWATER
        elif altitude_m < 100.0:
            new_phase = Phase.SURFACE
        elif altitude_m < 100000.0:
            new_phase = Phase.ASCENT
        else:
            new_phase = Phase.ORBIT
        if new_phase != self.phase:
            self.phase = new_phase
            self.time_in_phase = 0.0

    def available_sensors(self) -> list[str]:
        return {
            Phase.UNDERWATER: ["imu", "dvl", "echo", "lbl", "usbl"],
            Phase.SURFACE:    ["imu", "rtk", "dvl", "echo", "usbl"],
            Phase.ASCENT:     ["imu", "gnss", "sttracker", "gnss_ro"],
            Phase.ORBIT:      ["imu", "gnss", "sttracker", "gnss_ro",
                               "gnss_r", "xnav"],
        }[self.phase]

    def sensor_confidence(self, sensor: str) -> float:
        """0..1 — уверенность в сенсоре в текущей фазе."""
        conf = {
            "rtk":       {Phase.UNDERWATER: 0.0, Phase.SURFACE: 1.0,
                          Phase.ASCENT: 0.3, Phase.ORBIT: 0.1},
            "dvl":       {Phase.UNDERWATER: 1.0, Phase.SURFACE: 0.8,
                          Phase.ASCENT: 0.0, Phase.ORBIT: 0.0},
            "lbl":       {Phase.UNDERWATER: 1.0, Phase.SURFACE: 0.5,
                          Phase.ASCENT: 0.0, Phase.ORBIT: 0.0},
            "usbl":      {Phase.UNDERWATER: 1.0, Phase.SURFACE: 1.0,
                          Phase.ASCENT: 0.0, Phase.ORBIT: 0.0},
            "gnss":      {Phase.UNDERWATER: 0.0, Phase.SURFACE: 0.7,
                          Phase.ASCENT: 1.0, Phase.ORBIT: 1.0},
            "sttracker": {Phase.UNDERWATER: 0.0, Phase.SURFACE: 0.1,
                          Phase.ASCENT: 1.0, Phase.ORBIT: 1.0},
            "gnss_ro":   {Phase.UNDERWATER: 0.0, Phase.SURFACE: 0.0,
                          Phase.ASCENT: 0.5, Phase.ORBIT: 1.0},
            "gnss_r":    {Phase.UNDERWATER: 0.0, Phase.SURFACE: 0.0,
                          Phase.ASCENT: 0.2, Phase.ORBIT: 1.0},
            "xnav":      {Phase.UNDERWATER: 0.0, Phase.SURFACE: 0.0,
                          Phase.ASCENT: 0.2, Phase.ORBIT: 1.0},
        }
        return conf.get(sensor, {}).get(self.phase, 0.0)
