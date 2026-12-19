import numpy as np

from thermal_radiation import stokes_transfer as st


def test_rayleigh_matrix_unpolarized():
    S = st.stokes_vector(I=1.0)
    M = st.rayleigh_scattering_matrix(np.pi / 2)
    S_new = M @ S
    assert S_new[0] > 0
    # после рассеяния на 90° появляется линейная поляризация
    assert S_new[1] > 0


def test_degree_of_polarization_unpolarized():
    S = st.stokes_vector(I=1.0)
    assert st.degree_of_polarization(S) == 0.0


def test_degree_of_polarization_fully():
    S = st.stokes_vector(I=1.0, Q=1.0)
    assert np.isclose(st.degree_of_polarization(S), 1.0)


def test_rotate_stokes_90deg():
    S = st.stokes_vector(I=1.0, Q=1.0, U=0.0)
    S_rot = st.rotate_stokes(S, np.pi / 4)
    assert np.isclose(S_rot[2], 1.0, atol=1e-6)


def test_run_polarized_transfer():
    res = st.run_polarized_transfer(n_photons=200, n_steps=50)
    assert res["n_escaped"] + res["n_absorbed"] <= 200
    pol = st.mean_polarization(res)
    assert 0.0 <= pol["P"] <= 1.0
