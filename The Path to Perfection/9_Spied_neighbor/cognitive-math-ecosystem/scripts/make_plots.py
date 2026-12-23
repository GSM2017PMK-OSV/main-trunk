import numpy as np
from cme.viz import plot_gap, plot_phase_FU, plot_trajectories

d = np.load("out_run.npz")
t, xs, pots = d["t"], d["xs"], d["pots"]
(plot_trajectories(t, xs, pots))
(plot_phase_FU(t, xs))
(plot_gap(t, xs))
