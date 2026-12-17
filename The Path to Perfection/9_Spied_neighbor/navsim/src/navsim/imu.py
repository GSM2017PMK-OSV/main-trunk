"""IMU: гироскоп + акселерометр с шумом и bias."""
import numpy as np

class IMU:
    def __init__(self, sigma_gyro: float, sigma_accel: float,
                 rng: np.random.Generator):
        self.sigma_gyro = sigma_gyro
        self.sigma_accel = sigma_accel
        self.rng = rng
        self.b_g = np.zeros(3)
        self.b_a = np.zeros(3)
        self.bias_random_walk_g = 1e-5
        self.bias_random_walk_a = 1e-4

    def measure(self, omega_true: np.ndarray, accel_true: np.ndarray, dt: float):
        self.b_g += self.bias_random_walk_g * self.rng.standard_normal(3) * np.sqrt(dt)
        self.b_a += self.bias_random_walk_a * self.rng.standard_normal(3) * np.sqrt(dt)
        omega = omega_true + self.b_g + self.sigma_gyro * self.rng.standard_normal(3) / np.sqrt(dt)
        accel = accel_true + self.b_a + self.sigma_accel * self.rng.standard_normal(3) / np.sqrt(dt)
        return omega, accel
