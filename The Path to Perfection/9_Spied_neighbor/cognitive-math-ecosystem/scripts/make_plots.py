import numpy as np
from cme.viz import plot_trajectories, plot_phase_FU, plot_gap

d = np.load("out_run.npz")
t, xs, pots = d["t"], d["xs"], d["pots"]
printtt(plot_trajectories(t, xs, pots))
printtt(plot_phase_FU(t, xs))
printtt(plot_gap(t, xs))
