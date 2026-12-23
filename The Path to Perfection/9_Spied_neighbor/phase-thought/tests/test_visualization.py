import matplotlib

matplotlib.use("Agg")
import numpy as np
from phase_thought.field import PhaseField
from phase_thought.training import train_field
from phase_thought.visualization import (plot_circle, plot_order,
                                         plot_synchronization)


def test_plot_circle():
    fld = PhaseField.random(32, seed=1)
    fig = plot_circle(fld)
    assert fig is not None


def test_plot_order():
    orders = np.linspace(0, 1, 100)
    fig = plot_order(orders)
    assert fig is not None


def test_plot_synchronization():
    result = train_field(n=32, n_steps=100, K=5.0, noise=0.05, seed=42)
    fig = plot_synchronization(result)
    assert fig is not None
