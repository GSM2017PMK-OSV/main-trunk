from ruliad.irreducibility import (is_irreducible, kolmogorov_estimate,
                                   rule110_step)


def test_kolmogorov_empty():
    assert kolmogorov_estimate(b"") == 0


def test_kolmogorov_compressible():
    seq = b"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
    assert kolmogorov_estimate(seq) < len(seq)


def test_rule110_grows():
    state = [0] * 50
    state[25] = 1
    result = is_irreducible(rule110_step, state, n=20)
    assert result["n"] == 20
    assert result["growth"] > 0
