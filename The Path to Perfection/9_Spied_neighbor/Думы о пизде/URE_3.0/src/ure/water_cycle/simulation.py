from .forcing import WeatherForcing
from .model import WaterCycleModel, WaterState


def simulate(model: WaterCycleModel, initial: WaterState, forcings: list[WeatherForcing], dt: float = 1.0):
    state = initial
    history = []
    for index, forcing in enumerate(forcings):
        state, diagnostics = model.step(state, forcing, dt=dt)
        history.append(
            {
                "step": index,
                "state": state.as_dict(),
                "diagnostics": diagnostics,
            }
        )
    return state, history
