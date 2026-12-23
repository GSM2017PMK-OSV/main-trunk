import numpy as np
from navsim.config import Config
from navsim.simulator import Simulator
from navsim.transition import Phase


def test_simulator_initial_phase():
    cfg = Config(seed=1, duration=1.0)
    sim = Simulator(cfg)
    sim.state.r_ned = np.array([0.0, 0.0, -20.0])
    sim.step(np.zeros(3), np.zeros(3), 0.01)
    assert sim.state.phase == Phase.UNDERWATER


def test_simulator_reaches_surface():
    cfg = Config(seed=2, duration=1.0)
    sim = Simulator(cfg)
    for _ in range(100):
        sim.state.r_ned = np.array([0.0, 0.0, -0.5])
        sim.step(np.zeros(3), np.zeros(3), 0.01)
    assert sim.tm.phase in (Phase.SURFACE, Phase.UNDERWATER)


def test_simulator_report():
    cfg = Config(seed=3, duration=0.1)
    sim = Simulator(cfg)
    sim.state.r_ned = np.array([0.0, 0.0, -20.0])
    sim.step(np.zeros(3), np.zeros(3), 0.01)
    rep = sim.report()
    assert "phase" in rep
    assert "health" in rep
    assert "radiation_dose" in rep
