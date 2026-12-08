from death_star.core.noise import g_max, p_success, p_total, t_required


def test_p_success_decreases():
    p1 = p_success(0.4, 8, 10, 1e-3)
    p2 = p_success(0.4, 8, 20, 1e-3)
    assert p2 < p1


def test_p_total_monotone():
    assert p_total(0.4, 5) > p_total(0.4, 1)


def test_t_required():
    T = t_required(0.4, 0.999)
    assert T > 1


def test_g_max():
    assert g_max(1.0, 1e-3, 8, 1e-3) > 0
