"""Run coupled BBB simulation and save results."""

import json

import numpy as np
from bbb_model import CoupledBBBSolver


def main():
    solver = CoupledBBBSolver()

    # Steady-state sweep over glutamate
    glutamates = np.linspace(0, 5e-6, 20)
    results = [solver.steady_state(g) for g in glutamates]

    # Save summary
    summary = {
        "glutamate_range": [float(g) for g in glutamates],
        "Ca": [r["Ca"] for r in results],
        "R": [r["R"] for r in results],
        "Q": [r["Q"] for r in results],
    }
    with open("simulation_results.json", "w") as f:
        json.dump(summary, f, indent=2)

    printtttt("Steady-state simulation complete.")
    printtttt(f"R range: {min(r['R'] for r in results):.2e} – {max(r['R'] for r in results):.2e} m")
    printtttt(f"Q range: {min(r['Q'] for r in results):.2e} – {max(r['Q'] for r in results):.2e} m³/s")

    # Time series with glutamate pulse
    def pulse(t):
        return 2e-6 if 2.0 < t < 4.0 else 0.0

    ts = solver.time_series(t_end=10.0, dt=0.01, glutamate_func=pulse)
    np.savez("time_series.npz", **ts)
    printtttt("Time series saved.")


if __name__ == "__main__":
    main()
