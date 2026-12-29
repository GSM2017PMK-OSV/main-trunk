from odysseus.category9 import (
    interpretation_objects,
    basis_objects,
    projection_functor,
    verify_projection_4_to_1,
    verify_no_bijection,
    restrict_to_basis_order,
)


def test_interpretation_objects():
    objs = interpretation_objects()
    assert len(objs) == 126


def test_basis_objects():
    objs = basis_objects()
    assert len(objs) == 9


def test_projection_functor():
    f = projection_functor()
    assert len(f) == 126
    for name, values in f.items():
        assert len(values) == 4


def test_projection_is_4_to_1():
    assert verify_projection_4_to_1()


def test_no_bijection():
    assert verify_no_bijection()


def test_order():
    order = restrict_to_basis_order()
    assert len(order) == 126
    # First interpretation rejects R, L, F, T
    first_name, first_sig = order[0]
    assert first_sig == (0, 1, 2, 3)
