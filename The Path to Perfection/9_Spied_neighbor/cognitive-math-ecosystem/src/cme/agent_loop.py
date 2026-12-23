"""Цикл взаимодействия AGI-агента с моделью CME."""

import json
import logging
from dataclasses import asdict, dataclass, field
from typing import Callable

from .agents import AgentAction, CMEClient, Observation
from .analysis import health_conditions
from .model import State
from .optimizer import OptimizerConfig
from .optimizer import solve as solve_control

log = logging.getLogger("cme.agent_loop")


@dataclass
class LoopConfig:
    max_steps: int = 20
    tol: float = 2e-2
    horizon: float = 10.0
    dt: float = 0.05
    rollback_on_violation: bool = True
    log_path: str | None = None
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)


@dataclass
class LoopResult:
    steps: int
    converged: bool
    final_state: dict
    final_control: tuple[float, float, float, float]
    final_health: dict
    history: list[dict]


def _invariants_ok(obs: Observation) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    if not all(obs.health.values()):
        bad = [k for k, v in obs.health.items() if not v]
        reasons.append(f"health violated: {bad}")
    ly = obs.lyapunov
    if "monotone" in ly and not ly["monotone"]:
        reasons.append(f"Lyapunov not monotone: max_increase={ly.get('max_increase')}")
    if "max_increase" in ly and ly["max_increase"] > 1e-6:
        reasons.append(f"Lyapunov increased by {ly['max_increase']}")
    return (len(reasons) == 0), reasons


def _log(log_path: str | None, record: dict) -> None:
    if log_path is None:
        return
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False, default=float) + "\n")


def run(
    client: CMEClient,
    cfg: LoopConfig | None = None,
    external_agent: Callable[[Observation, CMEClient], tuple[float, float, float, float] | None] | None = None,
) -> LoopResult:
    cfg = cfg or LoopConfig()
    history: list[dict] = []
    u = (0.5, 1.0, 0.4, 0.1)
    converged = False
    prev_state: State | None = None

    for step in range(cfg.max_steps):
        obs = client.observe(*u)
        record = {"step": step, "u": list(u), "obs": obs.to_dict()}
        _log(cfg.log_path, record)
        history.append(record)

        if client.goal_reached(*u, tol=cfg.tol):
            converged = True
            log.info("goal reached at step %d", step)
            break

        u_proposed = None
        if external_agent is not None:
            u_proposed = external_agent(obs, client)
        if u_proposed is None:
            res = solve_control(client.s.as_array(), client.p, cfg.optimizer, u0=u)
            u_proposed = (res["A"], res["L"], res["Ad"], res["Ar"])
            if not res["health_ok"]:
                log.warning("optimizer returned unhealthy u: %s", res["health"])

        prev_state = client.s
        new_obs = client.apply(
            AgentAction(
                A=u_proposed[0],
                L=u_proposed[1],
                Ad=u_proposed[2],
                Ar=u_proposed[3],
                horizon=cfg.horizon,
                dt=cfg.dt,
            )
        )

        ok, reasons = _invariants_ok(new_obs)
        record2 = {
            "step": step,
            "u_proposed": list(u_proposed),
            "invariants_ok": ok,
            "reasons": reasons,
            "obs_after": new_obs.to_dict(),
        }
        _log(cfg.log_path, record2)
        history.append(record2)

        if not ok and cfg.rollback_on_violation and prev_state is not None:
            log.warning("invariant violation at step %d: %s -> rollback", step, reasons)
            client.s = prev_state
            A, L, Ad, Ar = u
            u = (max(A * 0.5, 0.05), min(1.0, L * 1.2), Ad, Ar)
            continue
        u = u_proposed

    return LoopResult(
        steps=len(history),
        converged=converged,
        final_state=asdict(client.s),
        final_control=u,
        final_health=health_conditions(*u, client.p),
        history=history,
    )
