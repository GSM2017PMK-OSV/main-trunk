"""Калибровка IMU: Allan variance, температурный дрейф."""
import numpy as np

def allan_variance(data: np.ndarray, dt: float,
                   tau_list: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Allan variance: σ²(τ) — оценка шумов IMU."""
    n = len(data)
    if tau_list is None:
        tau_list = np.logspace(0, np.log10(n // 2), 20) * dt
    avar = np.zeros(len(tau_list))
    for i, tau in enumerate(tau_list):
        m = int(tau / dt)
        if m < 1 or m >= n:
            continue
        # кластеризация
        n_clusters = n // m
        means = data[:n_clusters * m].reshape(n_clusters, m).mean(axis=1)
        avar[i] = 0.5 * np.mean(np.diff(means)**2)
    return tau_list, np.sqrt(avar)

def estimate_bias_instability(av: np.ndarray, tau: np.ndarray) -> float:
    """Bias instability: минимум Allan deviation."""
    return float(np.min(av))

class IMUCalibration:
    """Модель температурного дрейфа и масштабных коэффициентов."""
    def __init__(self, temp_coef_gyro: float = 1e-4,
                 temp_coef_accel: float = 1e-4,
                 scale_gyro: np.ndarray | None = None,
                 scale_accel: np.ndarray | None = None):
        self.temp_coef_gyro = temp_coef_gyro
        self.temp_coef_accel = temp_coef_accel
        self.scale_gyro = scale_gyro if scale_gyro is not None else np.ones(3)
        self.scale_accel = scale_accel if scale_accel is not None else np.ones(3)
        self.T_ref = 25.0

    def correct(self, omega: np.ndarray, accel: np.ndarray,
                temperature: float) -> tuple[np.ndarray, np.ndarray]:
        dT = temperature - self.T_ref
        omega_c = omega * self.scale_gyro - self.temp_coef_gyro * dT
        accel_c = accel * self.scale_accel - self.temp_coef_accel * dT
        return omega_c, accel_c
