"""Protocol for interacting with AI/AGI agents."""
from __future__ import annotations
from dataclasses import dataclass, asdict
import numpy as np
from .potential import Params, potential
from .analysis import equilibrium, health_conditions, lyapunov_trace
from .model import State, simulate, const_control


@dataclass
class AgentAction:
    A: float
    L: float
    Ad: float
    Ar: float
    horizon: float = 10.0
    dt: float = 0.05


@dataclass
class Observation:
    state: dict
    equilibrium: dict
    health: dict
    lyapunov: dict
    potential: float

    def to_dict(self) -> dict:
        return {
            "state": self.state,
            "equilibrium": self.equilibrium,
            "health": self.health,
            "lyapunov": self.lyapunov,
            "potential": self.potential,
        }


class CMEClient:
    def __init__(self, params: Params, state: State):
        self.p = params
        self.s = state
        self.history: list[dict] = []

    def observe(self, A: float, L: float, Ad: float, Ar: float
                ) -> Observation:
        eq = equilibrium(A, L, Ad, Ar, self.p)
        hc = health_conditions(A, L, Ad, Ar, self.p)
        pot = potential(self.s.as_array(), A, L, Ad, Ar, self.p)
        obs = Observation(
            state=asdict(self.s),
            equilibrium=eq,
            health=hc,
            lyapunov={"current_potential": pot},
            potential=pot,
        )
        self.history.append({"event": "observe", **obs.to_dict()})
        return obs

    def apply(self, action: AgentAction) -> Observation:
        ctrl = const_control(action.A, action.L, action.Ad, action.Ar)
        times, states, pots = simulate(
            self.s.as_array(), action.horizon, action.dt, ctrl, self.p)
        self.s = State.from_array(states[-1], times[-1])
        eq = equilibrium(action.A, action.L, action.Ad, action.Ar, self.p)
        hc = health_conditions(action.A, action.L, action.Ad, action.Ar,
                               self.p)
        ly = lyapunov_trace(times, pots)
        obs = Observation(
            state=asdict(self.s),
            equilibrium=eq,
            health=hc,
            lyapunov=ly,
            potential=float(pots[-1]),
        )
        self.history.append({"event": "apply", "action": asdict(action),
                             **obs.to_dict()})
        return obs

    def goal_reached(self, A: float, L: float, Ad: float, Ar: float,
                     tol: float = 1e-2) -> bool:
        eq = equilibrium(A, L, Ad, Ar, self.p)
        d = self.s.as_array() - np.array([eq["F"], eq["U"], eq["V"],
                                         eq["H"], eq["S"]])
        return float(np.linalg.norm(d)) < tol
