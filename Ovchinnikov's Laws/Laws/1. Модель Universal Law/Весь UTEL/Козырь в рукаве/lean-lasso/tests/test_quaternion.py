import numpy as np
from model.quaternion import Quaternion


def test_normalize():
    q = Quaternion(2, 0, 0, 0)
    assert abs(np.linalg.norm(q.q) - 1.0) < 1e-9


def test_identity_rotation():
    q = Quaternion(1, 0, 0, 0)
    v = np.array([1.0, 2.0, 3.0])
    assert np.allclose(q.rotate(v), v)


def test_rotation_90_degrees():
    # Поворот вокруг z на 90°: (1,0,0) -> (0,1,0)
    s = np.sqrt(2) / 2
    q = Quaternion(s, 0, 0, s)
    v = q.rotate(np.array([1.0, 0.0, 0.0]))
    assert np.allclose(v, [0.0, 1.0, 0.0], atol=1e-9)
