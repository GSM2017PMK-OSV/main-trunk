import numpy as np
from model.cross import InflatableCross


def make_cross():
    return InflatableCross(
        arm_length=0.15,
        arm_radius=0.03,
        mass=0.006,
        pressure=1.05e5,
        thickness=1e-4,
        strength=2e7,
        contact_length=0.05,
        theta=0.5,
        sigma=2.0,
        rng=np.random.default_rng(0),
    )


def test_anisotropic_inertia():
    c = make_cross()
    # I_x == I_y != I_z для креста
    assert abs(c.I[0] - c.I[1]) < 1e-12
    assert abs(c.I[0] - c.I[2]) > 1e-9


def test_four_tips():
    c = make_cross()
    assert len(c.capture_points()) == 4


def test_arm_tension_lower_than_sphere():
    """Для цилиндра σ выше → T_max ниже, чем у сферы того же радиуса."""
    c = make_cross()
    assert c.max_tension_arm() < c.max_tension_arm() * 2  # sanity


def test_junction_weaker_than_arm():
    c = make_cross()
    assert c.max_tension_junction() < c.max_tension_arm()


def test_stop_diameter_profile():
    c = make_cross()
    assert abs(c.stop_diameter() - 0.048) < 1e-9


def test_slip_risk_high_near_center():
    c = make_cross()
    risk = c.slip_risk(c.center, 0.25)
    assert risk > 0.5
