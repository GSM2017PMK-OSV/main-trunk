import numpy as np

from src.layers import AAP, CDC, LSF, PMEA, RGD, iQGS


def test_lsf():
    state = np.array([1.0, 0.0])
    assert LSF.check(state) == True
    assert LSF.check(np.array([2.0, 0.0])) == False


def test_rgd():
    assert RGD.check(5, max_depth=10) == True
    assert RGD.check(15, max_depth=10) == False


def test_cdc():
    assert CDC.check(1.0, 1.0) == True
    assert CDC.check(1.0, 0.5) == False


def test_aap():
    I = np.eye(2)
    assert AAP.check(I) == True
    # Неунитарная матрица
    assert AAP.check(np.array([[1, 1], [0, 1]])) == False


def test_iqgs():
    H = np.diag([1, -1])
    state = np.array([1.0, 0.0])
    assert iQGS.check(H, state) == True


def test_pmea():
    rho = np.array([[1.0, 0.0], [0.0, 0.0]])
    entropy = PMEA.entropy(rho)
    assert np.isclose(entropy, 0.0)  # Чистое состояние
