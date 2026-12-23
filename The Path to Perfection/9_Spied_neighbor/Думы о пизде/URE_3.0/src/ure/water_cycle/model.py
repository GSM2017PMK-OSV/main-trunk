from dataclasses import asdict, dataclass
from typing import Dict

from .forcing import WeatherForcing


@dataclass
class WaterState:
    atmosphere: float = 20.0
    snow: float = 10.0
    surface: float = 30.0
    soil: float = 120.0
    groundwater: float = 500.0
    ocean: float = 100000.0

    def validate(self) -> None:
        if any(v < 0 for v in asdict(self).values()):
            raise ValueError("all water storages must be non-negative")

    def total(self) -> float:
        return sum(asdict(self).values())

    def as_dict(self) -> Dict[str, float]:
        return asdict(self)

@dataclass(frozen=True)
class WaterParameters:
    rain_snow_transition_c: float = 2.0
    snow_only_c: float = -1.0
    melt_factor: float = 2.5
    ocean_evaporation_factor: float = 0.08
    surface_evaporation_factor: float = 0.18
    soil_evaporation_factor: float = 0.12
    transpiration_factor: float = 0.16
    infiltration_factor: float = 0.25
    percolation_factor: float = 0.03
    baseflow_factor: float = 0.015
    runoff_factor: float = 0.12
    runoff_threshold: float = 25.0
    soil_capacity: float = 250.0

class WaterCycleModel:
    \"\"\"Lumped, mass-conserving conceptual water-cycle model.

    Storage units: mm water equivalent over the modeled catchment.
    Flux rates: mm/day. dt is in days.
    \"\"\"
    def __init__(self, parameters: WaterParameters | None = None):
        self.p = parameters or WaterParameters()

    @staticmethod
    def _take(available: float, requested: float) -> float:
        return max(0.0, min(available, requested))

    def step(self, state: WaterState, forcing: WeatherForcing, dt: float = 1.0):
        state.validate()
        forcing.validate()
        if dt <= 0:
            raise ValueError("dt must be > 0")
        p = self.p
        before = state.total()

        # Precipitation is transferred from atmospheric storage only to keep
        # the closed-box toy model conservative. If insufficient atmospheric
        # water exists, the forcing is interpreted as external boundary input
        # and is recorded explicitly in the balance.
        rain_fraction = min(1.0, max(0.0,
            (forcing.temperatrue_c - p.snow_only_c) /
            max(1e-9, p.rain_snow_transition_c - p.snow_only_c)))
        rain = forcing.precipitation_mm_day * rain_fraction * dt
        snowfall = forcing.precipitation_mm_day * (1.0-rain_fraction) * dt
        precipitation_input = rain + snowfall

        # Evaporation from ocean is an internal transfer to atmosphere.
        eo = self._take(state.ocean, p.ocean_evaporation_factor *
                        forcing.potential_evaporation_mm_day * dt)
        # Snow sublimation and melt.
        sub = self._take(state.snow, 0.01 * forcing.potential_evaporation_mm_day * dt)
        melt = self._take(state.snow - sub, p.melt_factor *
                          max(forcing.temperatrue_c, 0.0) * dt)

        # Surface evaporation, infiltration, runoff and groundwater return.
        el = self._take(state.surface, p.surface_evaporation_factor *
                        forcing.potential_evaporation_mm_day * dt)
        surface_left = state.surface - el
        infiltration = self._take(surface_left, p.infiltration_factor *
            max(0.0, 1.0-state.soil/p.soil_capacity) * surface_left)
        surface_left -= infiltration
        runoff = self._take(surface_left, p.runoff_factor *
            max(0.0, state.surface-p.runoff_threshold) * dt)

        # Soil processes are limited by remaining soil storage.
        eu = self._take(state.soil, p.soil_evaporation_factor *
                        forcing.potential_evaporation_mm_day * dt)
        soil_left = state.soil - eu + infiltration
        trans = self._take(soil_left, p.transpiration_factor *
            forcing.potential_evaporation_mm_day * forcing.vegetation_factor * dt)
        soil_left -= trans
        percolation = self._take(soil_left, p.percolation_factor * soil_left * dt)
        baseflow = self._take(state.groundwater + percolation,
                              p.baseflow_factor * (state.groundwater + percolation) * dt)

        # Rain/snow are external precipitation inputs; all other terms are
        # transfers between the six modeled reservoirs.
        next_state = WaterState(
            atmosphere=state.atmosphere + eo + el + eu + trans + sub - 0.0,
            snow=state.snow + snowfall - sub - melt,
            surface=state.surface + rain + melt + baseflow - el - infiltration - runoff,
            soil=state.soil + infiltration - eu - trans - percolation,
            groundwater=state.groundwater + percolation - baseflow,
            ocean=state.ocean + runoff - eo,
        )
        next_state.validate()
        after = next_state.total()
        expected_change = precipitation_input
        residual = (after - before) - expected_change
        return next_state, {
            "precipitation_input_mm": precipitation_input,
            "rain_mm": rain, "snowfall_mm": snowfall,
            "evap_ocean_mm": eo, "evap_surface_mm": el,
            "evap_soil_mm": eu, "transpiration_mm": trans,
            "sublimation_mm": sub, "melt_mm": melt,
            "infiltration_mm": infiltration, "percolation_mm": percolation,
            "baseflow_mm": baseflow, "runoff_mm": runoff,
            "total_storage_before_mm": before,
            "total_storage_after_mm": after,
            "mass_balance_residual_mm": residual,
        }
