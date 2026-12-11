from .models import SystemState

def _clip01(value: float) -> float:
    return max(0.0, min(1.0, value))

def step_state(state: SystemState, target: SystemState,
               learning_rate: float = 0.1,
               disturbance: float = 0.0) -> SystemState:
    """Illustrative bounded first-order model; not a universal physical law."""
    if not 0.0 <= learning_rate <= 1.0:
        raise ValueError("learning_rate must be in [0, 1]")
    current = state.vector()
    desired = target.vector()
    result = []
    for i, (x, goal) in enumerate(zip(current, desired)):
        noise = disturbance if i != 5 else abs(disturbance)
        result.append(_clip01(x + learning_rate * (goal - x) + noise))
    return SystemState(*result)
