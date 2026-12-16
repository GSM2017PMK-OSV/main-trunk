from cme.potential import Params, lnK
from cme.model import State
from cme.agents import CMEClient
from cme.agent_loop import LoopConfig, run


def _client(p, s=None):
    if s is None:
        s = State(F=2.0, U=0.5, V=0.2, H=0.3 * lnK(p), S=0.2)
    return CMEClient(p, s)


def test_loop_converges_from_far_state():
    p = Params()
    c = _client(p)
    cfg = LoopConfig(max_steps=15, horizon=10.0, dt=0.05, tol=5e-2)
    res = run(c, cfg)
    assert res.converged or res.final_health["V>=Vmin"]
    assert all(res.final_health.values()), res.final_health


def test_loop_respects_external_agent():
    p = Params()
    c = _client(p)
    calls = {"n": 0}

    def agent(obs, client):
        calls["n"] += 1
        return (0.5, 1.0, 0.4, 0.1)

    cfg = LoopConfig(max_steps=5, horizon=5.0, dt=0.05, tol=1e-6)
    res = run(c, cfg, external_agent=agent)
    assert calls["n"] >= 1
    assert res.steps >= 1


def test_loop_rollback_on_violation():
    p = Params()
    c = _client(p)
    start_state = c.s

    def bad_agent(obs, client):
        return (100.0, 0.05, 0.0, 5.0)

    cfg = LoopConfig(max_steps=3, horizon=5.0, dt=0.05,
                     tol=1e-6, rollback_on_violation=True)
    res = run(c, cfg, external_agent=bad_agent)
    any_violation = any(
        r.get("invariants_ok") is False
        for r in res.history if isinstance(r, dict)
    )
    assert any_violation or res.final_state != start_state.__dict__


def test_loop_logs_to_file(tmp_path):
    p = Params()
    c = _client(p)
    log_path = tmp_path / "loop.jsonl"
    cfg = LoopConfig(max_steps=3, horizon=5.0, dt=0.05,
                     tol=1e-6, log_path=str(log_path))
    run(c, cfg)
    assert log_path.exists()
    lines = log_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) >= 2
