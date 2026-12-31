import numpy as np
from river_house.config import default_config
from river_house.state import State
from river_house.stochastic import stochastic_step


def test_noise_zero_for_som():
    cfg = default_config()
    state = State.zeros(list(cfg.agents.keys()))
    rng = np.random.default_rng(0)
    noise = stochastic_step(cfg, state, rng, 0.01)
    i_som = list(cfg.agents.keys()).index("som")
    assert noise[i_som] == 0.0


def test_noise_nonzero_for_ukleika():
    cfg = default_config()
    state = State.zeros(list(cfg.agents.keys()))
    rng = np.random.default_rng(0)
    noise = stochastic_step(cfg, state, rng, 0.01)
    i_u = list(cfg.agents.keys()).index("ukleika")
    assert noise[i_u] != 0.0 
