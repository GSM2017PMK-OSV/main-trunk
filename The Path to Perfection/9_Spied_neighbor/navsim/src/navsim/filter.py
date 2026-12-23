"""EKF 18 состояний: [r, v, θ, b_a, b_g, b_DVL]."""

import numpy as np

from .frames import euler_to_rot


def skew(v: np.ndarray) -> np.ndarray:
    return np.array(
        [
            [0, -v[2], v[1]],
            [v[2], 0, -v[0]],
            [-v[1], v[0], 0],
        ]
    )


class EKF:
    N = 18

    def __init__(
        self,
        x0: np.ndarray,
        P0: np.ndarray,
        sigma_gyro: float,
        sigma_accel: float,
        sigma_bias_g: float,
        sigma_bias_a: float,
    ):
        self.x = x0.copy()
        self.P = P0.copy()
        self.sigma_gyro = sigma_gyro
        self.sigma_accel = sigma_accel
        self.sigma_bias_g = sigma_bias_g
        self.sigma_bias_a = sigma_bias_a

    def predict(self, omega: np.ndarray, accel: np.ndarray, dt: float):
        r = self.x[0:3]
        v = self.x[3:6]
        theta = self.x[6:9]
        b_a = self.x[9:12]
        b_g = self.x[12:15]
        b_dvl = self.x[15:18]

        R = euler_to_rot(*theta)
        omega_c = omega - b_g
        accel_c = accel - b_a
        g_ned = np.array([0.0, 0.0, 9.80665])

        r_new = r + v * dt
        v_new = v + (R @ accel_c + g_ned) * dt
        theta_new = theta + omega_c * dt

        self.x = np.concatenate([r_new, v_new, theta_new, b_a, b_g, b_dvl])

        F = np.eye(self.N)
        F[0:3, 3:6] = np.eye(3) * dt
        F[3:6, 6:9] = -R @ skew(accel_c) * dt
        F[3:6, 9:12] = -R * dt
        F[6:9, 12:15] = -np.eye(3) * dt

        Q = np.zeros((self.N, self.N))
        Q[3:6, 3:6] = np.eye(3) * (self.sigma_accel**2) * dt
        Q[6:9, 6:9] = np.eye(3) * (self.sigma_gyro**2) * dt
        Q[9:12, 9:12] = np.eye(3) * (self.sigma_bias_a**2) * dt
        Q[12:15, 12:15] = np.eye(3) * (self.sigma_bias_g**2) * dt

        self.P = F @ self.P @ F.T + Q

    def update(self, z: np.ndarray, H: np.ndarray, R: np.ndarray):
        y = z - H @ self.x
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        I = np.eye(self.N)
        self.P = (I - K @ H) @ self.P

    def update_position(self, r_ned: np.ndarray, R: np.ndarray):
        H = np.zeros((3, self.N))
        H[0:3, 0:3] = np.eye(3)
        self.update(r_ned, H, R)

    def update_velocity(self, v_body: np.ndarray, R_body: np.ndarray, R_cov: np.ndarray):
        H = np.zeros((3, self.N))
        theta = self.x[6:9]
        R_bn = euler_to_rot(*theta)
        H[0:3, 3:6] = R_body.T @ R_bn.T
        v_ned = R_bn @ v_body
        self.update(v_ned, H, R_cov)

    def update_depth(self, depth: float, R_cov: np.ndarray, seafloor_z: float):
        H = np.zeros((1, self.N))
        H[0, 2] = -1.0
        z = np.array([seafloor_z - depth])
        self.update(z, H, R_cov)

    @property
    def state_dict(self):
        return {
            "r": self.x[0:3],
            "v": self.x[3:6],
            "theta": self.x[6:9],
            "b_a": self.x[9:12],
            "b_g": self.x[12:15],
            "b_dvl": self.x[15:18],
        }
