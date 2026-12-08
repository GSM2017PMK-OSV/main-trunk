import pytest
from universal_model.id_generator import (M, delta_k, generate_id,
                                          triangular_number)


def test_triangular_numbers():
    assert [triangular_number(k) for k in range(5)] == [0, 1, 3, 6, 10]


def test_triangular_negative():
    with pytest.raises(ValueError):
        triangular_number(-1)


def test_delta_k():
    assert delta_k(0) == 0
    assert delta_k(1) == triangular_number(2) - 1
    assert delta_k(10) == triangular_number(20) - 10


def test_id_range():
    for N in range(0, 50):
        assert 0 <= generate_id(N) < M


def test_id_deterministic():
    assert generate_id(42) == generate_id(42)


def test_id_unique_small():
    ids = [generate_id(N) for N in range(0, 30)]
    assert len(set(ids)) == len(ids)


def test_inversion_flag():
    # Для малых N: T_k < N, значит Δk < 0 (перевёрнутый треугольник)
    for N in range(0, 3):
        assert delta_k(N) < 0 or N == 0
