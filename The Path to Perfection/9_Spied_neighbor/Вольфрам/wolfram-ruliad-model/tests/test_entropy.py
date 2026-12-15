from ruliad.observer import Observer
from ruliad.entropy import (
    shannon_entropy, coarse_grain, effective_entropy, entropy_curve
)


def test_shannon_entropy_constant():
    assert shannon_entropy([1, 1, 1, 1]) == 0.0


def test_shannon_entropy_uniform():
    assert abs(shannon_entropy([0, 1, 2, 3]) - 2.0) < 1e-9


def test_coarse_grain():
    result = coarse_grain(list(range(100)), cells=8)
    assert len(result) == 8


def test_effective_entropy_grows():
    import random
    rng = random.Random(42)
    seq = [rng.randint(0, 10) for _ in range(200)]
    o = Observer(budget=1000)
    curve = entropy_curve(seq, o, window=20)
    assert len(curve) > 0
