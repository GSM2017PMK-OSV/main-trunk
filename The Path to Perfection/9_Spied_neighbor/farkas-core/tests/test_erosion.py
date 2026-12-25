import numpy as np
from farkas.erosion import erode_certificate


def test_erosion_infeasible_prunes():
    # Много избыточных строк, сертификат использует только две
    A = np.array([
        [1.0], [-1.0],
        [2.0], [-2.0], [3.0], [-3.0],
    ])
    b = np.array([-1.0, -1.0, -2.0, -2.0, -3.0, -3.0])
    er = erode_certificate(A, b, max_iter=4)
    assert er.final.kind == "infeasible"
    assert er.final_residual <= er.initial_residual
    assert len(er.steps) >= 1
    # после первого шага строк стало меньше
    assert any("prune_rows" in s.action for s in er.steps)


def test_erosion_feasible_prunes_inactive():
    # Активно только x <= 1; y-ограничения с большим запасом
    A = np.array([
        [1.0, 0.0],
        [0.0, 1.0],
        [-1.0, 0.0],
    ])
    b = np.array([1.0, 100.0, 100.0])
    er = erode_certificate(A, b, max_iter=3)
    assert er.final.kind == "feasible"
    assert er.final.x is not None
    assert np.all(A @ er.final.x <= b + 1e-6)


def test_erosion_stops_on_no_improvement():
    A = np.array([[1.0, 0.0], [0.0, 1.0]])
    b = np.array([1.0, 1.0])
    er = erode_certificate(A, b, max_iter=10, patience=2)
    assert er.stopped_reason in ("no_improvement", "reached_tol", "max_iter")
