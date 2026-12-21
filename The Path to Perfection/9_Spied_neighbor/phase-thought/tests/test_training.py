import numpy as np
from phase_thought.training import train_field, schedule_K, evaluate_field


def test_train_field_returns_keys():
    result = train_field(n=32, n_steps=100, K=5.0, noise=0.05, seed=42)
    assert "history" in result
    assert "final_order" in result
    assert "field" in result


def test_train_field_synchronizes():
    result = train_field(n=64, n_steps=500, K=5.0, noise=0.01,
                         omega_mean=0.0, omega_std=0.01, seed=42)
    assert result["final_order"] > 0.8


def test_train_field_collapses():
    result = train_field(n=64, n_steps=500, K=0.0, noise=0.01,
                         omega_mean=0.0, omega_std=1.0, seed=42)
    assert result["final_order"] < 0.3


def test_schedule_K():
    result = schedule_K(n=64, n_steps=200, K_start=0.1, K_end=5.0,
                        noise=0.05, seed=42)
    assert "orders" in result
    assert result["orders"][-1] > result["orders"][0]


def test_evaluate_field():
    result = train_field(n=32, n_steps=100, K=5.0, noise=0.05, seed=42)
    metrics = evaluate_field(result)
    assert "final_order" in metrics
    assert "collapsed" in metrics
    assert "synchronized" in metrics
