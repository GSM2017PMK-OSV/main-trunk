"""
Earth–Moon–Sun global equilibrium + dynamical tide demonstrator
==============================================================

This is a research/teaching prototype, not an operational tide forecast.

Physics:
- Newtonian lunar and solar degree-2 tidal-generating potentials
- Approximate circular-orbit ephemerides for Moon and Sun
- Linearized shallow-water equations on a rotating sphere
- Periodic longitude, closed meridional boundaries
- Constant-depth ocean shell (no continents, shelves, straits or realistic bathymetry)
- RK2 time integration and linear bottom-drag damping

Install:
    python -m pip install numpy matplotlib

Run:
    python lunar_tide_model.py
Optional:
    python lunar_tide_model.py --hours 48 --dt 60 --step-deg 2 --depth 4000

Outputs:
    tide_snapshot.png
    tide_timeseries.png
    tide_summary.csv

For quantitative coastal prediction, replace the idealized ocean geometry and
approximate ephemerides with validated bathymetry, coastlines and astronomical
ephemerides, then validate against tide-gauge observations or a model such as
FES / TPXO.
"""

from __future__ import annotations
import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

# SI constants
G = 6.67430e-11
M_EARTH = 5.9722e24
M_MOON = 7.342e22
M_SUN = 1.98847e30
R_EARTH = 6_371_000.0
AU = 149_597_870_700.0
D_MOON = 384_400_000.0
OMEGA_EARTH = 7.2921150e-5
OMEGA_MOON_ORBIT = 2.0 * np.pi / (27.321661 * 86400.0)
OMEGA_SUN_ORBIT = 2.0 * np.pi / (365.256363 * 86400.0)
OBLIQUITY = np.deg2rad(23.43928)
g = 9.80665


@dataclass
class Config:
    hours: float = 48.0
    dt: float = 60.0
    step_deg: float = 2.0
    depth: float = 4000.0
    drag: float = 1.0 / (5.0 * 86400.0)
    output_dir: str = "."


def unit_vector(lon, lat):
    c = np.cos(lat)
    return np.stack((c * np.cos(lon), c * np.sin(lon), np.sin(lat)), axis=-1)


def approximate_body_directions(t):
    """
    Approximate geocentric directions in an Earth-fixed frame.
    Circular-orbit approximation; adequate for demonstrating forcing,
    not for precision astronomical prediction.
    """
    # Moon: sidereal orbital period and 5.145-degree inclination to ecliptic.
    inc_m = np.deg2rad(5.145)
    Lm = OMEGA_MOON_ORBIT * t + np.deg2rad(218.0)
    moon_ecl = np.array([
        np.cos(Lm),
        np.sin(Lm) * np.cos(inc_m),
        np.sin(Lm) * np.sin(inc_m)
    ])
    # Rotate ecliptic coordinates into equatorial coordinates.
    rot = np.array([
        [1.0, 0.0, 0.0],
        [0.0, np.cos(OBLIQUITY), -np.sin(OBLIQUITY)],
        [0.0, np.sin(OBLIQUITY),  np.cos(OBLIQUITY)]
    ])
    moon_eq = rot @ moon_ecl

    # Sun's geocentric direction: one-year apparent orbit in ecliptic plane.
    Ls = OMEGA_SUN_ORBIT * t + np.deg2rad(280.0)
    sun_ecl = np.array([np.cos(Ls), np.sin(Ls), 0.0])
    sun_eq = rot @ sun_ecl

    # Earth-fixed frame rotates eastward relative to inertial space.
    earth_angle = OMEGA_EARTH * t
    rot_z = np.array([
        [np.cos(earth_angle), np.sin(earth_angle), 0.0],
        [-np.sin(earth_angle), np.cos(earth_angle), 0.0],
        [0.0, 0.0, 1.0]
    ])
    return rot_z @ moon_eq, rot_z @ sun_eq


class GlobalTideModel:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        d = np.deg2rad(cfg.step_deg)
        # Avoid polar singularities; this is a latitude-bounded ocean shell.
        self.lat = np.arange(-75.0, 75.0 + cfg.step_deg * 0.5, cfg.step_deg)
        self.lon = np.arange(0.0, 360.0, cfg.step_deg)
        self.phi = np.deg2rad(self.lat)
        self.lam = np.deg2rad(self.lon)
        self.PHI, self.LAM = np.meshgrid(self.phi, self.lam, indexing="ij")
        self.cosphi = np.cos(self.PHI)
        self.sinphi = np.sin(self.PHI)
        self.east = np.stack(
            (-np.sin(self.LAM), np.cos(self.LAM), np.zeros_like(self.LAM)),
            axis=-1
        )
        self.north = np.stack(
            (-self.sinphi * np.cos(self.LAM),
             -self.sinphi * np.sin(self.LAM),
             self.cosphi),
            axis=-1
        )
        self.radial = unit_vector(self.LAM, self.PHI)
        self.H = np.full(self.PHI.shape, cfg.depth, dtype=float)
        self.f = 2.0 * OMEGA_EARTH * self.sinphi
        self.eta = np.zeros_like(self.PHI)
        self.u = np.zeros_like(self.PHI)
        self.v = np.zeros_like(self.PHI)
        self.time = 0.0
        self.history_t = []
        self.history_mean = []
        self.history_min = []
        self.history_max = []

    def forcing_potential(self, t):
        moon_dir, sun_dir = approximate_body_directions(t)
        moon_cos = np.clip(np.sum(self.radial * moon_dir, axis=-1), -1.0, 1.0)
        sun_cos = np.clip(np.sum(self.radial * sun_dir, axis=-1), -1.0, 1.0)

        # Degree-2 tide-generating potential, m^2/s^2.
        moon_U = (G * M_MOON * R_EARTH**2 / D_MOON**3) * 0.5 * (3*moon_cos**2 - 1)
        sun_U = (G * M_SUN * R_EARTH**2 / AU**3) * 0.5 * (3*sun_cos**2 - 1)
        return moon_U + sun_U

    def derivatives(self, field):
        """Longitude periodic; latitude one-sided at closed boundaries."""
        dlam = 2.0 * np.pi / len(self.lon)
        dphi = np.deg2rad(self.cfg.step_deg)
        d_lon = (np.roll(field, -1, axis=1) -
                 np.roll(field, 1, axis=1)) / (2.0 * dlam)
        d_lat = np.gradient(field, dphi, axis=0, edge_order=2)
        return d_lon, d_lat

    def rhs(self, eta, u, v, t):
        U = self.forcing_potential(t)
        U_lon, U_lat = self.derivatives(U)
        eta_lon, eta_lat = self.derivatives(eta)

        # Linearized spherical shallow-water momentum equations.
        du = (
            self.f * v
            - (g / (R_EARTH * self.cosphi)) * (eta_lon + U_lon / g)
            - self.cfg.drag * u
        )
        dv = (
            -self.f * u
            - (g / R_EARTH) * (eta_lat + U_lat / g)
            - self.cfg.drag * v
        )

        # Linearized mass conservation:
        # eta_t + div(H * velocity) = 0 on a sphere.
        flux_e = self.H * u
        flux_n = self.H * v * self.cosphi
        flux_e_lon, _ = self.derivatives(flux_e)
        _, flux_n_lat = self.derivatives(flux_n)
        deta = -(
            flux_e_lon / (R_EARTH * self.cosphi)
            + flux_n_lat / (R_EARTH * self.cosphi)
        )

        # Closed north/south boundaries: no normal flow.
        dv[0, :] = 0.0
        dv[-1, :] = 0.0
        deta[0, :] = 0.0
        deta[-1, :] = 0.0
        return deta, du, dv

    def step(self, dt):
        # Explicit midpoint RK2.
        k1 = self.rhs(self.eta, self.u, self.v, self.time)
        e_mid = self.eta + 0.5 * dt * k1[0]
        u_mid = self.u + 0.5 * dt * k1[1]
        v_mid = self.v + 0.5 * dt * k1[2]
        k2 = self.rhs(e_mid, u_mid, v_mid, self.time + 0.5 * dt)

        self.eta += dt * k2[0]
        self.u += dt * k2[1]
        self.v += dt * k2[2]
        self.time += dt

        # Keep polar-wall normal velocity exactly zero.
        self.v[0, :] = 0.0
        self.v[-1, :] = 0.0

    def run(self):
        # Conservative CFL estimate based on smallest zonal grid spacing.
        dx_min = R_EARTH * np.cos(np.deg2rad(75.0)) * np.deg2rad(self.cfg.step_deg)
        wave_speed = np.sqrt(g * self.cfg.depth)
        cfl = wave_speed * self.cfg.dt / dx_min
        if cfl > 0.65:
            raise ValueError(
                f"Time step may be unstable (estimated CFL={cfl:.2f}). "
                f"Reduce --dt to at most about {0.65*dx_min/wave_speed:.0f} s."
            )

        nsteps = int(self.cfg.hours * 3600 / self.cfg.dt)
        save_every = max(1, int(1800 / self.cfg.dt))  # every ~30 min
        for n in range(nsteps + 1):
            if n % save_every == 0:
                self.history_t.append(self.time / 3600.0)
                self.history_mean.append(float(np.mean(self.eta)))
                self.history_min.append(float(np.min(self.eta)))
                self.history_max.append(float(np.max(self.eta)))
            if n < nsteps:
                self.step(self.cfg.dt)
            if not np.all(np.isfinite(self.eta)):
                raise FloatingPointError("Numerical solution diverged; reduce time step.")

    def save_outputs(self):
        out = Path(self.cfg.output_dir)
        out.mkdir(parents=True, exist_ok=True)

        # Map at final time
        fig, ax = plt.subplots(figsize=(13, 5.5))
        mesh = ax.pcolormesh(
            self.lon, self.lat, self.eta, shading="auto", cmap="RdBu_r"
        )
        fig.colorbar(mesh, ax=ax, label="Model sea-level anomaly (m)")
        ax.set_xlabel("Longitude (degrees east)")
        ax.set_ylabel("Latitude (degrees)")
        ax.set_title(f"Linear shallow-water lunar + solar tide, t={self.time/3600:.1f} h")
        fig.tight_layout()
        fig.savefig(out / "tide_snapshot.png", dpi=160)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(10, 4.5))
        ax.plot(self.history_t, self.history_min, label="Global minimum")
        ax.plot(self.history_t, self.history_max, label="Global maximum")
        ax.plot(self.history_t, self.history_mean, label="Global mean")
        ax.set_xlabel("Time (hours)")
        ax.set_ylabel("Sea-level anomaly (m)")
        ax.set_title("Global model diagnostics")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / "tide_timeseries.png", dpi=160)
        plt.close(fig)

        with (out / "tide_summary.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["time_hours", "global_mean_m", "global_min_m", "global_max_m"])
            writer.writerows(zip(
                self.history_t, self.history_mean,
                self.history_min, self.history_max
            ))

        print(f"Saved outputs in: {out.resolve()}")
        print(f"Final anomaly range: {self.eta.min():.4f} to {self.eta.max():.4f} m")
        print(f"Grid: {len(self.lat)} x {len(self.lon)}")
        print(f"Depth: {self.cfg.depth:.0f} m; time step: {self.cfg.dt:.1f} s")


def main():
    parser = argparse.ArgumentParser(description="Idealized global lunar-solar tide model")
    parser.add_argument("--hours", type=float, default=48.0)
    parser.add_argument("--dt", type=float, default=60.0)
    parser.add_argument("--step-deg", type=float, default=2.0)
    parser.add_argument("--depth", type=float, default=4000.0)
    parser.add_argument("--output-dir", default=".")
    args = parser.parse_args()

    cfg = Config(
        hours=args.hours, dt=args.dt,
        step_deg=args.step_deg, depth=args.depth,
        output_dir=args.output_dir
    )
    model = GlobalTideModel(cfg)
    model.run()
    model.save_outputs()


if __name__ == "__main__":
    main()
