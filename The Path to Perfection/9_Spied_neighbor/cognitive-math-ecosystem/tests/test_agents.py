from cme.potential import Params
from cme.model import State
from cme.agents import CMEClient, AgentAction


def test_client_apply_reduces_potential():
    p = Params()
    s = State(F=2.0, U=0.5, V=0.2, H=0.5, S=0.2)
    c = CMEClient(p, s)
    obs0 = c.observe(A=0.5, L=1.0, Ad=0.4, Ar=0.1)
    obs1 = c.apply(AgentAction(A=0.5, L=1.0, Ad=0.4, Ar=0.1,
                               horizon=20.0, dt=0.02))
    assert obs1.potential <= obs0.potential + 1e-9


def test_client_goal_reached():
    p = Params()
    s = State(F=2.0, U=0.5, V=0.2, H=0.5, S=0.2)
    c = CMEClient(p, s)
    c.apply(AgentAction(A=0.5, L=1.0, Ad=0.4, Ar=0.1,
                        horizon=80.0, dt=0.02))
    assert c.goal_reached(A=0.5, L=1.0, Ad=0.4, Ar=0.1, tol=2e-2)
