from odysseus.category import (
    basis_category,
    interpretation_category,
    odysseus_functor,
    verify_functor_bijection,
)


def test_basis_category():
    c = basis_category()
    assert len(c.objects) == 7
    assert len(c.morphisms) == 7  # only identities


def test_interpretation_category():
    c = interpretation_category()
    assert len(c.objects) == 7


def test_functor_bijection():
    assert verify_functor_bijection()


def test_functor_maps_each_axiom():
    f = odysseus_functor()
    assert set(f.keys()) == {"R", "L", "F", "M", "S", "C", "U"}
