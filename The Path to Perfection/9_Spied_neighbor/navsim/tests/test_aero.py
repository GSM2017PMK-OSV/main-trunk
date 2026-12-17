import numpy as np
from navsim.aero import (
    atmospheric_density, drag_force, heat_flux, AscentModel,
)

def test_density_decays():
    assert atmospheric_density(0) > atmospheric_density(10000)
    assert atmospheric_density(50000) < 0.01

def test_drag_opposes_velocity():
    v = np.array([1000.0, 0.0, 0.0])
    F = drag_force(v, altitude_m=5000.0)
    assert F[0] < 0

def test_heat_flux_positive():
    q = heat_flux(3000.0, 30000.0)
    assert q > 0

def test_ascent_mass_loss():
    m = AscentModel(mass=500.0)
    r = np.array([0.0, 0.0, -50000.0])
    v = np.array([5000.0, 0.0, 0.0])
    a_drag, dm = m.step(r, v, dt=1.0)
    assert a_drag[0] < 0
    assert m.mass <= 500.0
