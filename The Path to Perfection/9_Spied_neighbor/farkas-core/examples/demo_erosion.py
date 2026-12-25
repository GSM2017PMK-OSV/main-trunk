import numpy as np
from farkas.erosion import erode_certificate
from farkas.explain import extract_and_explain

print("=" * 60)
print("ТОЧЕНИЕ КАМНЯ: несовместная система с избыточными строками")
A = np.array([
    [1.0, 1.0],
    [-1.0, -1.0],
    [2.0, 2.0],
    [-2.0, -2.0],
    [1.0, -1.0],
])
b = np.array([1.0, -2.0, 2.0, -4.0, 0.5])

er = erode_certificate(A, b, max_iter=6)
print(f"Остановка: {er.stopped_reason}")
print(f"Residual: {er.initial_residual:.3e} -> {er.final_residual:.3e}")
print(f"Улучшение: {er.improvement:.3e}")
print("\nШаги:")
for s in er.steps:
    print(f"  [{s.iteration}] kind={s.kind} res={s.residual:.3e} "
          f"support={s.support_size} conf={s.confidence:.2f} action={s.action}")

print("\n" + "=" * 60)
print("С объяснением:")
out = extract_and_explain(A, b, with_erosion=True)
print(out["human"])
