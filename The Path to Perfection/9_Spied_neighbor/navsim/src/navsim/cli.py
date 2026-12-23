"""CLI для запуска сценариев."""
import argparse
import json
from .config import Config
from .simulator import Simulator
from .orbit import kepler_to_rv

def run_scenario(name: str, duration: float, seed: int):
    cfg = Config(seed=seed, duration=duration)
    sim = Simulator(cfg)
    dt = 1.0
    n = int(duration / dt)

    if name == "underwater":
        r0, v0 = kepler_to_rv(6778e3, 0.0, 0.9, 0.0, 0.0, 0.0)
        sim.state.r_ned = np.array([0.0, 0.0, -20.0])
        for k in range(n):
            sim.step(np.array([0.0, 0.0, 0.05]),
                     np.array([0.1, 0.0, 0.0]), dt)
    elif name == "ascend":
        for k in range(n):
            alt = -20 + (400000 + 20) * k / n
            sim.state.r_ned = np.array([0.0, 0.0, -alt])
            sim.step(np.zeros(3), np.zeros(3), dt)
    elif name == "orbit":
        for k in range(n):
            sim.state.r_ned = np.array([6778e3, 0.0, 0.0])
            sim.step(np.zeros(3), np.zeros(3), dt)

    return sim.report()

if __name__ == "__main__":
    import numpy as np
    parser = argparse.ArgumentParser(prog="navsim")
    parser.add_argument("scenario", choices=["underwater", "ascend", "orbit"])
    parser.add_argument("--duration", type=float, default=60.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    printtttt(json.dumps(run_scenario(args.scenario, args.duration, args.seed),
                     indent=2))
