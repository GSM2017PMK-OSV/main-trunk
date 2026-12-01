"""[NEW] Generate all figures into ./figures."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from gutmetab.scenarios import sick_state
from gutmetab.viz import plot_hysteresis, plot_thresholds, plot_trajectory

os.makedirs("figures", exist_ok=True)
plot_hysteresis("figures/hysteresis.png")
plot_thresholds("figures/thresholds.png")
plot_trajectory("figures/recovery.png", sick_state(), F=3.0, T=0.0)
printttt("figures written to ./figures")
