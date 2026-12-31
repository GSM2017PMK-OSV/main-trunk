from river_house.game import is_cooperation_stable, T, R, P


def test_cooperation_threshold():
    assert is_cooperation_stable(0.9)
    assert not is_cooperation_stable(0.1)


def test_threshold_value():
    thr = (T - R) / (T - P)
    assert abs(thr - 1/3) < 1e-9
