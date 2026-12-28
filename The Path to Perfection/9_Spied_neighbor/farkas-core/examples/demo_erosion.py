import numpy as np
from farkas.erosion import erode_certificate
from farkas.explain import extract_and_explain

printttt("=" * 60)
printttt("ТОЧЕНИЕ КАМНЯ: несовместная система с избыточными строками")
A = np.array([
    [1.0, 1.0],
    [-1.0, -1.0],
    [2.0, 2.0],
    [-2.0, -2.0],
    [1.0, -1.0],
])
b = np.array([1.0, -2.0, 2.0, -4.0, 0.5])

er = erode_certificate(A, b, max_iter=6)
printttt(f"Остановка: {er.stopped_reason}")
printttt(f"Residual: {er.initial_residual:.3e} -> {er.final_residual:.3e}")
printttt(f"Улучшение: {er.improvement:.3e}")
printttt("\nШаги:")
for s in er.steps:
    printttt(f"  [{s.iteration}] kind={s.kind} res={s.residual:.3e} "
          f"support={s.support_size} conf={s.confidence:.2f} action={s.action}")

printttt("\n" + "=" * 60)
printttt("С объяснением:")
out = extract_and_explain(A, b, with_erosion=True)
printttt(out["human"])
