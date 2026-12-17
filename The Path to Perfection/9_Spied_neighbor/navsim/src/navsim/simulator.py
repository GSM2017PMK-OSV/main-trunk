"""Единый Simulator: связывает все фазы, сенсоры, фильтр, рой."""
import numpy as np
from dataclasses import dataclass, field
from .config import Config
from .filter import EKF
from .imu import IMU
from .rtk import RTK
from .dvl import DVL
from .echo import EchoSounder
from .acoustic import USBL, LBL
from .gnss_space import SpaceGNSS
from .gnss_ro import GNSSRO
from .gnss_r import GNSSR
from .sttracker import StarTracker
from .xnav import XNAV
from .transition import TransitionManager, Phase
from .registry import sensors_for_phase
from .gating import GatedEKF
from .health import HealthMonitor
from .aero import AscentModel
from .radiation import RadiationModel
from .orbit import propagate_j2, MU_EARTH
from .frames import euler_to_rot

@dataclass
class SimulatorState:
    r_ned: np.ndarray = field(default_factory=lambda: np.zeros(3))
    v_ned: np.ndarray = field(default_factory=lambda: np.zeros(3))
    theta: np.ndarray = field(default_factory=lambda: np.zeros(3))
    phase: Phase = Phase.UNDERWATER

class Simulator:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        self.state = SimulatorState()
        x0 = np.zeros(18)
        P0 = np.eye(18) * 1.0
        self.ekf = EKF(x0, P0, cfg.sigma_gyro, cfg.sigma_accel, 1e-5, 1e-4)
        self.gated = GatedEKF(self.ekf)
        self.tm = TransitionManager()
        self.health = HealthMonitor()
        self.aero = AscentModel()
        self.radiation = RadiationModel()

        # Сенсоры
        self.imu = IMU(cfg.sigma_gyro, cfg.sigma_accel, self.rng)
        self.rtk = RTK(cfg.sigma_rtk, self.rng)
        self.dvl = DVL(cfg.sigma_dvl, self.rng)
        self.echo = EchoSounder(cfg.sigma_echo, cfg.depth_seafloor, self.rng)
        self.usbl = USBL(np.zeros(3), np.eye(3), 0.1, 0.01, self.rng)
        self.lbl = LBL(np.array([[100.,100,-50],[200,100,-50],
                                  [100,200,-50],[200,200,-50]]),
                       cfg.sigma_lbl_range, self.rng)
        self.gnss = SpaceGNSS(["GPS", "Galileo"], sigma_code=0.3, rng=self.rng)
        self.ro = GNSSRO(rng=self.rng)
        self.r = GNSSR(rng=self.rng)
        self.st = StarTracker(rng=self.rng)
        self.xnav = XNAV(rng=self.rng)

        for s in ["imu","rtk","dvl","echo","usbl","lbl","gnss","sttracker"]:
            self.health.register(s)

    def step(self, omega_cmd: np.ndarray, accel_cmd: np.ndarray, dt: float):
        # 1. Интеграция истинного состояния
        R_bn = euler_to_rot(*self.state.theta)
        g = np.array([0.0, 0.0, 9.80665])
        v_new = self.state.v_ned + (R_bn @ accel_cmd + g) * dt
        r_new = self.state.r_ned + v_new * dt
        theta_new = self.state.theta + omega_cmd * dt

        # Аэродинамика при ascent
        if self.tm.phase == Phase.ASCENT:
            a_drag, _ = self.aero.step(r_new, v_new, dt)
            v_new += a_drag * dt

        # Радиация
        alt_km = max(-r_new[2], 0.0) / 1000.0
        lat_deg = 0.0
        seu = self.radiation.step(alt_km, lat_deg, dt)
        if seu:
            # SEU: случайный сбой в IMU
            accel_cmd = accel_cmd + 10 * self.rng.standard_normal(3)

        self.state.r_ned = r_new
        self.state.v_ned = v_new
        self.state.theta = theta_new
        self.tm.update(-r_new[2], dt)
        self.state.phase = self.tm.phase

        # 2. IMU → EKF
        omega_m, accel_m = self.imu.measure(omega_cmd, accel_cmd, dt)
        self.ekf.predict(omega_m, accel_m, dt)

        # 3. Сенсоры по фазе
        avail = sensors_for_phase(self.state.phase)

        if "rtk" in avail:
            z, R = self.rtk.measure(self.state.r_ned)
            ok = self.gated.update_safe(z, self._H_pos(), R)
            self.health.record("rtk", float(np.linalg.norm(z - self.state.r_ned)))

        if "dvl" in avail:
            z, R = self.dvl.measure(self.state.v_ned)
            self.ekf.update_velocity(z, R_bn, R)
            self.health.record("dvl", float(np.linalg.norm(z - self.state.v_ned)))

        if "echo" in avail:
            z, R = self.echo.measure(self.state.r_ned)
            self.ekf.update_depth(z[0], R, self.cfg.depth_seafloor)
            self.health.record("echo", float(abs(z[0] - (self.cfg.depth_seafloor - self.state.r_ned[2]))))

        if "lbl" in avail:
            z, R = self.lbl.measure(self.state.r_ned)
            r_est = self.lbl.trilaterate(z, init=self.ekf.x[0:3], iters=5)
            self.gated.update_safe(r_est, self._H_pos(), R.sum() * 10 * np.eye(3))

        if "gnss" in avail:
            rhos, H, sats = self.gnss.measure(self.state.r_ned, t=0.0)
            # упрощённое обновление позиции
            r_est = self.gnss.solve_position(rhos, H, self.state.r_ned)
            self.gated.update_safe(r_est, self._H_pos(), np.eye(3) * 1.0)
            self.health.record("gnss", float(np.linalg.norm(r_est - self.state.r_ned)))

        if "sttracker" in avail:
            R_meas = self.st.measure(R_bn)
            # ошибка ориентации
            dR = R_meas @ R_bn.T
            theta_err = np.array([dR[2,1]-dR[1,2], dR[0,2]-dR[2,0], dR[1,0]-dR[0,1]]) / 2
            H_th = np.zeros((3, 18))
            H_th[0:3, 6:9] = np.eye(3)
            self.gated.update_safe(self.state.theta + theta_err, H_th,
                                   np.eye(3) * np.deg2rad(5/3600)**2)

        return self.state

    def _H_pos(self) -> np.ndarray:
        H = np.zeros((3, 18))
        H[0:3, 0:3] = np.eye(3)
        return H

    def report(self) -> dict:
        return dict(
            phase=self.state.phase.value,
            r=self.state.r_ned.tolist(),
            v=self.state.v_ned.tolist(),
            health=self.health.report(),
            radiation_dose=self.radiation.total_dose_rad,
            seu_count=self.radiation.seu_count,
            gating_rejection=self.gated.rejection_rate,
        )
