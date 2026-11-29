"""Параметры модели.

Структура параметров и физический смысл — ДУБЛИКАТ (сессия): модель из ответа
«Единая модель» (m1, m2, k_s, c_s, k_t, kappa, a(t), k_theta, r_w, k_pf).
Числовые значения по умолчанию — НОВОЕ, условные заготовки.
"""
from dataclasses import dataclass, replace
import math


@dataclass(frozen=True)
class Params:
    # тело
    body_mass: float = 70.0        # кг
    foot_mass_frac: float = 0.08   # доля эффективной ударной массы m1
    v0: float = 1.5                # м/с, вертикальная скорость в момент касания
    g: float = 9.81
    # подошва (+ пяточная подушка)
    k_s: float = 2.0e5             # Н/м
    k_s3: float = 1.0e9            # Н/м^3, упрочнение
    zeta_s: float = 0.25           # коэффициент демпфирования подошвы
    k_s_ref: float = 2.0e5         # опорная жёсткость для настройки мышц
    # нога
    k_t: float = 6000.0            # Н/м, пассивная жёсткость
    kappa: float = 8000.0          # Н/м на единицу активации
    c_t: float = 300.0             # Н·с/м
    # мышечная настройка (гипотеза muscle tuning, спорная)
    a0: float = 0.5
    beta: float = 0.15             # 0 = настройка выключена
    tau_a: float = 0.02            # с, постоянная времени активации
    # стопа (МТР)
    k_theta: float = 40.0          # Н·м/рад, жёсткость подошвы на изгиб
    k_pf: float = 3.0e5            # Н/м, жёсткость фасции
    r_w: float = 0.012             # м, радиус «барабана» лебёдки
    k_mtp: float = 80.0            # Н·м/рад на единицу активации
    foot_len: float = 0.26         # м
    mtp_frac: float = 0.72         # положение МТР от пятки, доля длины стопы
    # численное
    dt: float = 2e-5
    t_max: float = 0.6

    @property
    def m1(self) -> float:
        return self.body_mass * self.foot_mass_frac

    @property
    def m2(self) -> float:
        return self.body_mass - self.m1

    @property
    def c_s(self) -> float:
        return 2.0 * self.zeta_s * math.sqrt(self.k_s * self.m1)

    def with_(self, **kw) -> "Params":
        return replace(self, **kw)

    def validate(self) -> None:
        for name in ("body_mass", "k_s", "k_t", "dt", "t_max", "v0", "k_pf", "r_w"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be > 0")
        if not 0 < self.foot_mass_frac < 0.5:
            raise ValueError("foot_mass_frac must be in (0, 0.5)")
        if self.zeta_s < 0 or self.c_t < 0:
            raise ValueError("damping must be >= 0")
        if not 0 <= self.a0 <= 1:
            raise ValueError("a0 must be in [0, 1]")


def series_stiffness(k1: float, k2: float) -> float:
    """1/k = 1/k1 + 1/k2 — ДУБЛИКАТ (сессия): последовательное соединение."""
    return k1 * k2 / (k1 + k2)


# Пресеты — НОВОЕ (условные)
PRESETS = {
    "baseline": Params(),
    "soft_cushioned": Params(k_s=1.2e5, zeta_s=0.30, k_theta=25.0),
    "firm": Params(k_s=3.5e5, zeta_s=0.20, k_theta=60.0),
    "plate": Params(k_s=2.0e5, zeta_s=0.12, k_theta=150.0),
    "minimal": Params(k_s=5.0e5, zeta_s=0.15, k_theta=10.0),
}
