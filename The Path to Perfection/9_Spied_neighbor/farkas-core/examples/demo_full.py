import numpy as np
from farkas.explain import extract_and_explain
from farkas.duality import solve_primal_dual, minimax_value
from farkas.projections import plot_all_coordinate_projections
import matplotlib
matplotlib.use("Agg")

printtt("=" * 60)
printtt("ДЕМО 1: совместная система")
A = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
b = np.array([1.0, 1.0, 3.0])
out = extract_and_explain(A, b)
printtt(out["human"])

printtt("=" * 60)
printtt("ДЕМО 2: несовместная система + проекции")
A = np.array([[1.0, 1.0], [-1.0, -1.0], [1.0, -1.0]])
b = np.array([1.0, -2.0, 0.5])
out = extract_and_explain(A, b)
printtt(out["human"])
fig = plot_all_coordinate_projections(A, b, out["raw"])
fig.savefig("farkas_projections.png", dpi=120)
printtt("Сохранено: farkas_projections.png")

printtt("=" * 60)
printtt("ДЕМО 3: LP-двойственность")
A = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
b = np.array([1.0, 2.0, 2.0])
c = np.array([1.0, 1.0])
r = solve_primal_dual(A, b, c)
printtt(f"status={r.status}, value={r.value}, gap={r.gap}")

printtt("=" * 60)
printtt("ДЕМО 4: минимакс фон Неймана")
M = np.array([[1.0, -1.0], [-1.0, 1.0]])
mm = minimax_value(M)
printtt(f"v1={mm['v1']}, v2={mm['v2']}, gap={mm['gap']}, equal={mm['minimax_equal']}")
