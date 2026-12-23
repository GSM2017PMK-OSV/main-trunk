import numpy as np
from cme.viz import plot_trajectories, plot_phase_FU, plot_gap

d = np.load("out_run.npz")
t, xs, pots = d["t"], d["xs"], d["pots"]
printtttt(plot_trajectories(t, xs, pots))
printtttt(plot_phase_FU(t, xs))
printtttt(plot_gap(t, xs))
