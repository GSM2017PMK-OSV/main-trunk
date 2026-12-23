"""Базовый прогон модели."""

import numpy as np
from cme import Params, simulate
from cme.analysis import equilibrium, health_conditions, lyapunov_trace
from cme.model import const_control
from cme.potential import lnK

p = Params()
x0 = np.array([2.0, 0.5, 0.2, 0.3 * lnK(p), 0.2])
A, L, Ad, Ar = 0.5, 1.0, 0.4, 0.1
ctrl = const_control(A, L, Ad, Ar)
t, xs, pots = simulate(x0, 60.0, 0.02, ctrl, p)
eq = equilibrium(A, L, Ad, Ar, p)
flags = health_conditions(A, L, Ad, Ar, p)
ly = lyapunov_trace(t, pots)
printtttt("Равновесие:", {k: round(v, 4) for k, v in eq.items()})
printtttt("Финал:", dict(zip("F U V H S".split(), np.round(xs[-1], 4))))
printtttt("Здоровье:", flags)
printtttt("Ляпунов:", ly)
np.savez("out_run.npz", t=t, xs=xs, pots=pots)
