"""
Тесты для топологии АПП.
"""
import pytest
from src.topology import APP_Topology

def test_anomaly_computation():
    """Проверка вычисления аномальности."""
    topo = APP_Topology()
    epsilon = topo.compute_anomaly(anomaly_count=10, total_count=100)
    assert epsilon == 0.1

def test_kuhn_operator_trigger():
    """Проверка срабатывания Кун-оператора."""
    topo = APP_Topology(epsilon_crit=0.15)
    assert topo.apply_kuhn_operator(0.2) == True
    assert topo.apply_kuhn_operator(0.1) == False

def test_topological_breakthrough():
    """Проверка топологического прорыва."""
    topo = APP_Topology()
    psi_seq = [1, 2, 3, 4, 5]
    assert topo.check_topological_breakthrough(psi_seq, threshold=1.0) == True
