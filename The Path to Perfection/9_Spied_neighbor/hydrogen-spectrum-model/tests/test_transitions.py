from hydrogen import allowed_transition, einstein_A


def test_selection_rule():
    assert allowed_transition(0, 1)
    assert allowed_transition(1, 0)
    assert not allowed_transition(0, 0)
    assert not allowed_transition(0, 2)


def test_einstein_forbidden_zero():
    assert einstein_A(2, 3, l_k=0, l_n=0) == 0.0


def test_einstein_allowed_positive():
    assert einstein_A(2, 3, l_k=0, l_n=1) > 0
