import numpy as np
from river_house.config import default_config
from river_house.state import State
from river_house.core import derivatives


def test_derivatives_shape():
    cfg = default_config()
    state = State.zeros(list(cfg.agents.keys()))
    dn, de, dp = derivatives(cfg, state)
    assert dn.shape == de.shape == dp.shape == (len(cfg.agents),)


def test_growth_positive_when_small():
    cfg = default_config()
    state = State.zeros(list(cfg.agents.keys()))
    state.n[:] = 0.1
    dn, _, _ = derivatives(cfg, state)
    assert np.all(dn > 0)


def test_predation_reduces_prey():
    cfg = default_config()
    names = list(cfg.agents.keys())
    state = State.zeros(names)
    state.n[:] = 50
    i_u = names.index("ukleika")
    i_s = names.index("shchuka")
    state.h[:] = 3
    dn, _, _ = derivatives(cfg, state)
    assert dn[i_u] < dn[i_s]
