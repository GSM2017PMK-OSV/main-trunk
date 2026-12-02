from src.hinkali.recipe import HinkaliRecipe


def test_invariants():
    r = HinkaliRecipe()
    inv = r.check_invariants()
    assert abs(inv["lambda1"] - 2.0) < 1e-6
    assert abs(inv["lambda2"] - 3.0) < 1e-6
    assert abs(inv["lambda3"] - 1.0) < 1e-6
