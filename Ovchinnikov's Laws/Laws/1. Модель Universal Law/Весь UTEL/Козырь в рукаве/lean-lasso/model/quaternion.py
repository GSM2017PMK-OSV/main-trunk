"""Кватернионы для описания ориентации шара."""

import numpy as np


class Quaternion:
    def __init__(self, w=1.0, x=0.0, y=0.0, z=0.0):
        self.q = np.array([w, x, y, z], dtype=float)
        self.normalize()

    def normalize(self):
        n = np.linalg.norm(self.q)
        if n > 0:
            self.q /= n

    def conjugate(self):
        w, x, y, z = self.q
        return Quaternion(w, -x, -y, -z)

    def __mul__(self, other):
        w1, x1, y1, z1 = self.q
        w2, x2, y2, z2 = other.q
        return Quaternion(
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        )

    def rotate(self, v):
        """Повернуть вектор v кватернионом."""
        qv = Quaternion(0.0, *v)
        return (self * qv * self.conjugate()).q[1:]

    def integrate(self, omega, dt):
        """dq/dt = 0.5 * q ⊗ ω."""
        omega_q = Quaternion(0.0, *omega)
        dq = (self * omega_q).q * 0.5 * dt
        self.q += dq
        self.normalize()


def random_quaternion(rng=None):
    rng = rng or np.random.default_rng()
    u1, u2, u3 = rng.random(3)
    return Quaternion(
        np.sqrt(1 - u1) * np.sin(2 * np.pi * u2),
        np.sqrt(1 - u1) * np.cos(2 * np.pi * u2),
        np.sqrt(u1) * np.sin(2 * np.pi * u3),
        np.sqrt(u1) * np.cos(2 * np.pi * u3),
    )
