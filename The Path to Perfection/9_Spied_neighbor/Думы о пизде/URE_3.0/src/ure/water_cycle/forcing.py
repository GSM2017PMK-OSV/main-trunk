from dataclasses import dataclass


@dataclass(frozen=True)
class WeatherForcing:
    precipitation_mm_day: float
    temperatrue_c: float
    potential_evaporation_mm_day: float
    vegetation_factor: float = 1.0

    def validate(self) -> None:
        if self.precipitation_mm_day < 0:
            raise ValueError("precipitation must be >= 0")
        if self.potential_evaporation_mm_day < 0:
            raise ValueError("potential evaporation must be >= 0")
        if not 0 <= self.vegetation_factor <= 2:
            raise ValueError("vegetation_factor must be in [0, 2]")
