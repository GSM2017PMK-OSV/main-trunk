import numpy as np
import matplotlib
matplotlib.use("Agg")
from farkas.core import farkas_certificate
from farkas.geometry import plot_farkas_2d


def test_plot_runs():
    A = np.array([[1.0, 0.0], [0.0, 1.0]])
    b = np.array([1.0, 1.0])
    res = farkas_certificate(A, b)
    ax = plot_farkas_2d(A, b, res)
    assert ax is not None
