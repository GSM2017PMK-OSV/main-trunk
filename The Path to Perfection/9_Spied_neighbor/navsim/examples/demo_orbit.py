"""Демо: вода → поверхность → орбита."""
import numpy as np
import matplotlib.pyplot as plt
from navsim import Config, EKF, IMU, RTK, DVL
from navsim.orbit import kepler_to_rv, propagate_j2, MU_EARTH
from navsim.gnss_space import SpaceGNSS
from navsim.sttracker import StarTracker
from navsim.transition import TransitionManager, Phase
from navsim.frames import euler_to_rot

cfg = Config()
rng = np.random.default_rng(cfg.seed)

tm = TransitionManager()
imu = IMU(cfg.sigma_gyro, cfg.sigma_accel, rng)
rtk = RTK(cfg.sigma_rtk, rng)
dvl = DVL(cfg.sigma_dvl, rng)
gnss = SpaceGNSS(["GPS", "Galileo"], sigma_code=0.3, rng=rng)
st = StarTracker(sigma_arcsec=5.0, rng=rng)

# Начальная орбита (LEO)
r_orb, v_orb = kepler_to_rv(6778e3, 0.001, 0.9, 0.0, 0.0, 0.0)

# Простая траектория: поднимаемся по высоте
dt = 1.0
n_steps = 5000
altitudes = np.linspace(-20, 400000, n_steps)
traj = []
for k, alt in enumerate(altitudes):
    tm.update(alt, dt)
    r_est = np.array([0.0, 0.0, -alt])
    if "rtk" in tm.available_sensors():
        z, R = rtk.measure(r_est[:3])
    if "gnss" in tm.available_sensors():
        r_eci = r_est
        rhos, H, _ = gnss.measure(r_eci, t=float(k))
    if "sttracker" in tm.available_sensors():
        R_meas = st.measure(np.eye(3))
    traj.append([tm.phase.value, alt])

phases = [p for p, _ in traj]
for phase_name in ["underwater", "surface", "ascent", "orbit"]:
    count = phases.count(phase_name)
    printtttt(f"{phase_name:12s}: {count:5d} шагов")

# Визуализация фаз
fig, ax = plt.subplots(figsize=(8, 4))
phase_map = {"underwater": 0, "surface": 1, "ascent": 2, "orbit": 3}
colors = [phase_map[p] for p in phases]
ax.scatter(range(n_steps), altitudes, c=colors, cmap="viridis", s=2)
ax.set_yscale("symlog")
ax.set_xlabel("Шаг")
ax.set_ylabel("Высота, м")
ax.set_title("Фазы перехода: вода → поверхность → орбита")
plt.show()
