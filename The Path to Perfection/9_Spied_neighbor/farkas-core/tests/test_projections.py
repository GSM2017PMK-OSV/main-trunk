import numpy as np
import matplotlib
matplotlib.use("Agg")
from farkas.core import farkas_certificate
from farkas.projections import (
    random_orthonormal_basis, coordinate_basis,
    plot_projection, plot_all_coordinate_projections,
)


def test_basis_shapes():
    B = random_orthonormal_basis(4)
    assert B.shape == (2, 4)
    assert np.allclose(B @ B.T, np.eye(2), atol=1e-8)

    C = coordinate_basis(4, 1, 3)
    assert C.shape == (2, 4)
    assert C[0, 1] == 1.0 and C[1, 3] == 1.0


def test_plot_projection_runs():
    A = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    b = np.array([1.0, 1.0, 3.0])
    res = farkas_certificate(A, b)
    B = coordinate_basis(3, 0, 1)
    ax = plot_projection(A, b, res, B)
    assert ax is not None


def test_plot_all_runs():
    A = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    b = np.array([1.0, 1.0, 3.0])
    res = farkas_certificate(A, b)
    fig = plot_all_coordinate_projections(A, b, res)
    assert fig is not None
