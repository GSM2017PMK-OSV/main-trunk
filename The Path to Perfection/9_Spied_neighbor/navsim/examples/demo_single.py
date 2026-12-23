"""Демо одиночного аппарата: IMU + RTK + DVL + эхолот + акустика."""

import matplotlib.pyplot as plt
import numpy as np
from navsim import DVL, EKF, IMU, LBL, RTK, Config, EchoSounder
from navsim.frames import euler_to_rot
from navsim.viz import plot_errors, plot_trajectory

cfg = Config()
rng = np.random.default_rng(cfg.seed)

# Инициализация
x0 = np.zeros(18)
P0 = np.eye(18) * 1.0
ekf = EKF(x0, P0, cfg.sigma_gyro, cfg.sigma_accel, 1e-5, 1e-4)

imu = IMU(cfg.sigma_gyro, cfg.sigma_accel, rng)
rtk = RTK(cfg.sigma_rtk, rng)
dvl = DVL(cfg.sigma_dvl, rng)
echo = EchoSounder(cfg.sigma_echo, cfg.depth_seafloor, rng)

beacons = np.array(
    [
        [100, 100, -50],
        [200, 100, -50],
        [100, 200, -50],
        [200, 200, -50],
    ],
    dtype=float,
)
lbl = LBL(beacons, cfg.sigma_lbl_range, rng)

# Истинная траектория: круг в NED
t = np.arange(0, cfg.duration, cfg.dt)
r_true = np.stack(
    [
        50 * np.cos(0.1 * t),
        50 * np.sin(0.1 * t),
        -20 - 5 * np.sin(0.05 * t),
    ],
    axis=1,
)

omega_true = np.tile(np.array([0.0, 0.0, 0.1]), (len(t), 1))
accel_true = np.zeros((len(t), 3))

hist_true, hist_est = [], []

for k in range(len(t)):
    omega_m, accel_m = imu.measure(omega_true[k], accel_true[k], cfg.dt)
    ekf.predict(omega_m, accel_m, cfg.dt)

    # RTK только на поверхности (z > -5)
    if r_true[k, 2] > -5 and k % 100 == 0:
        z, R = rtk.measure(r_true[k])
        ekf.update_position(z, R)

    # DVL каждые 50 шагов
    if k % 50 == 0:
        R_bn = euler_to_rot(*ekf.x[6:9])
        v_body = R_bn.T @ np.array([-5 * np.sin(0.1 * t[k]), 5 * np.cos(0.1 * t[k]), 0.0])
        z, R = dvl.measure(v_body)
        ekf.update_velocity(z, R_bn, R)

    # Эхолот
    if k % 20 == 0:
        z, R = echo.measure(r_true[k])
        ekf.update_depth(z[0], R, cfg.depth_seafloor)

    # LBL
    if k % 100 == 0:
        z, R = lbl.measure(r_true[k])
        r_est = lbl.trilaterate(z, init=ekf.x[0:3], iters=5)
        ekf.update_position(r_est, R.sum() * 10 * np.eye(3))

    hist_true.append(r_true[k].copy())
    hist_est.append(ekf.x[0:3].copy())

hist_true = np.array(hist_true)
hist_est = np.array(hist_est)

fig1 = plot_trajectory(hist_true, hist_est, "Single agent")
fig2 = plot_errors(hist_true, hist_est, t, "Position error")
plt.show()
