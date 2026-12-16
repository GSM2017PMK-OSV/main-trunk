import numpy as np

def steady_drift(E_field, q, m_star, tau):
    """v_d = q E τ / m*."""
    return q * E_field * tau / m_star

def joule_heating(v_d, m_star, tau):
    """qE·v_d = m* v_d² / τ."""
    return m_star * v_d**2 / tau

def kinetic_energy(v_d, m_star):
    return 0.5 * m_star * v_d**2
