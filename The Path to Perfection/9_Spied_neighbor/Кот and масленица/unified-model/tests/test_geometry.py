import pytest
from model.geometry import (all_pairwise_areas, all_triple_volumes,
                            compute_diagonal, compute_intersection_area,
                            compute_intersection_volume)


def test_intersection_volume():
    assert compute_intersection_volume([0.1, 0.2, 0.3]) == pytest.approx(8 * 0.1 * 0.2 * 0.3)


def test_intersection_area():
    assert compute_intersection_area(0.1, 0.2) == pytest.approx(4 * 0.1 * 0.2)


def test_diagonal():
    assert compute_diagonal([0.1, 0.2, 0.3]) == pytest.approx((0.04 + 0.16 + 0.36) ** 0.5)


def test_all_pairwise_areas():
    widths = {1: 0.1, 2: 0.2, 3: 0.3}
    result = all_pairwise_areas(widths)
    assert (1, 2) in result
    assert result[(1, 2)] == pytest.approx(0.08)


def test_all_triple_volumes():
    widths = {1: 0.1, 2: 0.2, 3: 0.3}
    result = all_triple_volumes(widths)
    assert (1, 2, 3) in result
    assert result[(1, 2, 3)] == pytest.approx(8 * 0.1 * 0.2 * 0.3)
