import numpy as np
from model.lean import LeanAnalyzer


def test_losses_has_eight_items():
    la = LeanAnalyzer(
        path_xy=np.array([[0, 0], [1, 0], [2, 0]]),
        optimal_len=2.0,
        optimal_tension=5.0,
        rope_len=10.0,
        rope_opt=10.0,
        n_defects=0,
        quiet_used=1,
        quiet_total=2,
        hand_speed=0.5,
        transport=0.2,
    )
    assert len(la.losses()) == 8


def test_path_length_straight():
    la = LeanAnalyzer(
        path_xy=np.array([[0, 0], [1, 0], [2, 0]]),
        optimal_len=2.0,
        optimal_tension=5.0,
        rope_len=10.0,
        rope_opt=10.0,
        n_defects=0,
        quiet_used=1,
        quiet_total=2,
        hand_speed=0.5,
        transport=0.2,
    )
    assert abs(la.path_length() - 2.0) < 1e-9
