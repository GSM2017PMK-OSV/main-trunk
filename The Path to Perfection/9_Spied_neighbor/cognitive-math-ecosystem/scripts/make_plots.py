import numpy as np
from cme.viz import plot_gap, plot_phase_FU, plot_trajectories

d = np.load("out_run.npz")
t, xs, pots = d["t"], d["xs"], d["pots"]
printtttt(plot_trajectories(t, xs, pots))
printtttt(plot_phase_FU(t, xs))
printtttt(plot_gap(t, xs))
