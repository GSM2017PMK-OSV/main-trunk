"""Реестр сенсоров: доступность по фазам."""
from .transition import Phase

SENSOR_PHASE_MAP = {
    "imu":       {Phase.UNDERWATER, Phase.SURFACE, Phase.ASCENT, Phase.ORBIT},
    "dvl":       {Phase.UNDERWATER, Phase.SURFACE},
    "echo":      {Phase.UNDERWATER, Phase.SURFACE},
    "lbl":       {Phase.UNDERWATER, Phase.SURFACE},
    "usbl":      {Phase.UNDERWATER, Phase.SURFACE},
    "rtk":       {Phase.SURFACE},
    "gnss":      {Phase.SURFACE, Phase.ASCENT, Phase.ORBIT},
    "gnss_ro":   {Phase.ASCENT, Phase.ORBIT},
    "gnss_r":    {Phase.ASCENT, Phase.ORBIT},
    "sttracker": {Phase.ASCENT, Phase.ORBIT},
    "xnav":      {Phase.ORBIT},
}

def sensors_for_phase(phase: Phase) -> list[str]:
    return [s for s, phases in SENSOR_PHASE_MAP.items() if phase in phases]

def phase_for_sensor(sensor: str) -> set[Phase]:
    return SENSOR_PHASE_MAP.get(sensor, set())
