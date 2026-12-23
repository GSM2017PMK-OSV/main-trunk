from .dynamics import step_state
from .health import health_score
from .models import SystemState


def run_demo(steps: int = 20) -> list[dict[str, float]]:
    state = SystemState(memory=0.25, agent=0.3, hardware=0.8, coordination=0.2, environment=0.7, risk=0.1)
    target = SystemState(memory=0.8, agent=0.8, hardware=0.8, coordination=0.85, environment=0.7, risk=0.05)
    history = []
    for t in range(steps):
        state = step_state(state, target, learning_rate=0.12)
        vals = state.vector()
        history.append(
            {
                "step": float(t),
                "memory": vals[0],
                "agent": vals[1],
                "hardware": vals[2],
                "coordination": vals[3],
                "environment": vals[4],
                "risk": vals[5],
                "health": health_score(
                    {
                        "memory": vals[0],
                        "agent": vals[1],
                        "hardware": vals[2],
                        "coordination": vals[3],
                        "risk_inverse": 1.0 - vals[5],
                    }
                ),
            }
        )
    return history
