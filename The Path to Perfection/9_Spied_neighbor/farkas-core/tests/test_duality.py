import numpy as np
from farkas.duality import solve_primal_dual, minimax_value


def test_lp_duality_gap_zero():
    # max x + y s.t. x <= 1, y <= 2, x + y <= 2
    A = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    b = np.array([1.0, 2.0, 2.0])
    c = np.array([1.0, 1.0])
    r = solve_primal_dual(A, b, c)
    assert r.status == "optimal"
    assert r.gap is not None and r.gap < 1e-6
    assert abs(r.value - 2.0) < 1e-6


def test_minimax_matching_penny():
    # Матрица игры "подбрасывание": игрок 1 угадывает
    M = np.array([[1.0, -1.0], [-1.0, 1.0]])
    r = minimax_value(M)
    assert r["status"] == "ok"
    assert r["minimax_equal"]
    assert abs(r["v1"]) < 1e-6 and abs(r["v2"]) < 1e-6
    assert np.allclose(r["p"], [0.5, 0.5], atol=1e-6)
    assert np.allclose(r["q"], [0.5, 0.5], atol=1e-6)


def test_minimax_pure_saddle():
    # Есть седловая точка: (2,2) значение 3
    M = np.array([[1.0, 2.0], [0.0, 3.0]])
    r = minimax_value(M)
    assert r["status"] == "ok"
    assert r["minimax_equal"]
    assert abs(r["v1"] - 3.0) < 1e-6
