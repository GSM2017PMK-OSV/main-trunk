"""Агент роя."""

import numpy as np

from ..filter import EKF


class Agent:
    def __init__(self, agent_id: int, ekf: EKF, position_offset: np.ndarray):
        self.id = agent_id
        self.ekf = ekf
        self.desired_offset = position_offset
        self.neighbors = []

    @property
    def r(self):
        return self.ekf.x[0:3]

    @property
    def v(self):
        return self.ekf.x[3:6]

    @property
    def P(self):
        return self.ekf.P

    def step_predict(self, omega, accel, dt):
        self.ekf.predict(omega, accel, dt)

    def step_update_position(self, r_meas, R_cov):
        self.ekf.update_position(r_meas, R_cov)

    def step_update_velocity(self, v_body, R_body, R_cov):
        self.ekf.update_velocity(v_body, R_body, R_cov)
