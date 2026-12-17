"""Аэродинамика при ascent: drag, heat, абляция."""
import numpy as np

RHO_0 = 1.225        # кг/м³ на уровне моря
H_SCALE = 7200.0     # м, шкала высоты
C_D = 0.5            # коэффициент сопротивления
SIGMA_SB = 5.670374419e-8  # Стефана-Больцмана
C_HEAT = 1.83e-4     # коэффициент теплового потока (Sutton-Graves)

def atmospheric_density(altitude_m: float) -> float:
    """Экспоненциальная атмосфера: ρ = ρ₀·exp(-h/H)."""
    return RHO_0 * np.exp(-max(altitude_m, 0.0) / H_SCALE)

def drag_force(v: np.ndarray, altitude_m: float,
               area: float = 1.0, cd: float = C_D) -> np.ndarray:
    """F_drag = -½·ρ·C_d·A·|v|·v."""
    rho = atmospheric_density(altitude_m)
    speed = np.linalg.norm(v)
    return -0.5 * rho * cd * area * speed * v

def heat_flux(v: float, altitude_m: float, r_nose: float = 0.1) -> float:
    """Sutton-Graves: q̇ = C·√(ρ/R_n)·v³."""
    rho = atmospheric_density(altitude_m)
    return C_HEAT * np.sqrt(rho / r_nose) * v**3

def ablation_rate(q_dot: float, heat_ablation: float = 5e6) -> float:
    """Скорость абляции: dm/dt = q̇ / H_abl."""
    return q_dot / heat_ablation

class AscentModel:
    """Модель ascent: drag + heat + mass loss."""
    def __init__(self, mass: float = 500.0, area: float = 1.0,
                 cd: float = 0.5, r_nose: float = 0.1):
        self.mass = mass
        self.area = area
        self.cd = cd
        self.r_nose = r_nose
        self.heat_load = 0.0

    def step(self, r: np.ndarray, v: np.ndarray, dt: float) -> tuple[np.ndarray, float]:
        """Возвращает (a_drag, mass_loss)."""
        alt = max(-r[2], 0.0)  # NED: z вниз
        F = drag_force(v, alt, self.area, self.cd)
        a_drag = F / self.mass
        q = heat_flux(np.linalg.norm(v), alt, self.r_nose)
        dm = ablation_rate(q) * dt
        self.mass = max(self.mass - dm, 1.0)
        self.heat_load += q * dt
        return a_drag, dm
