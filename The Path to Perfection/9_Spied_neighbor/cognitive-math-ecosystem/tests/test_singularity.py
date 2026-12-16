import os
import numpy as np
from cme.potential import Params, lnK
from cme.model import State
from cme.agents import CMEClient
from cme.singularity import SingularityConfig, run_singularity
from cme.optimizer import OptimizerConfig


def _client(p):
    return CMEClient(p, State(F=2.0, U=0.5, V=0.2,
                              H=0.3 * lnK(p), S=0.2))


def test_singularity_runs_and_returns_history():
    p = Params()
    c = _client(p)
    cfg = SingularityConfig(
        generations=3, population=4,
        optimizer=OptimizerConfig(horizon=5.0, dt=0.05, max_iter=15),
        seed=42,
    )
    res = run_singularity(c, cfg)
    assert res.generations >= 1
    assert len(res.history) == res.generations
    assert res.best_J >= 0.0
    assert len(res.best_u) == 4
    assert isinstance(res.best_health, dict)


def test_singularity_logs_to_file(tmp_path):
    p = Params()
    c = _client(p)
    log_path = tmp_path / "sing.jsonl"
    cfg = SingularityConfig(
        generations=2, population=3,
        optimizer=OptimizerConfig(horizon=5.0, dt=0.05, max_iter=10),
        log_path=str(log_path), seed=1,
    )
    run_singularity(c, cfg)
    assert log_path.exists()
    lines = log_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) >= 2


def test_singularity_capacity_grows():
    p = Params()
    c = _client(p)
    cfg = SingularityConfig(
        generations=3, population=4,
        optimizer=OptimizerConfig(horizon=5.0, dt=0.05, max_iter=10),
        seed=7,
    )
    res = run_singularity(c, cfg)
    assert res.best_capacity > 1.0


def test_singularity_health_preserved():
    p = Params()
    c = _client(p)
    cfg = SingularityConfig(
        generations=4, population=5,
        optimizer=OptimizerConfig(horizon=5.0, dt=0.05, max_iter=15),
        seed=3,
    )
    res = run_singularity(c, cfg)
    assert all(res.best_health.values()) or res.best_health["alpha>gamma"]
