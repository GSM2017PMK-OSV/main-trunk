"""Параметры модели. Все значения — порядковые"""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ModelParameters:
    # Доза яда в укусе, мг
    dose_mg: float = 20.8

    # Коэффициенты перевода дозы в начальные концентрации (условные)
    alpha_T: float = 1.0   # нейротоксин
    alpha_E: float = 1.0   # пркоагулянт
    alpha_H: float = 1.0   # PLA2

    # Скорости выведения, 1/мин
    lambda_T: float = 0.05
    lambda_E: float = 0.03
    lambda_H: float = 0.04

    # Нейротоксический блок
    A0: float = 1.0        # начальный ACh, усл. ед.
    K_A: float = 0.5       # константа диссоциации ACh
    K_T: float = 0.05      # константа диссоциации токсина
    k_V: float = 0.02      # скорость истощения везикул, 1/(конц*мин)
    theta_crit: float = 0.10

    # Коагулопатический блок
    P0: float = 100.0      # протромбин, мкМ
    K_m: float = 10.0      # константа Михаэлиса, мкМ
    k_cat: float = 0.5     # каталитическая константа, 1/мин
    F0: float = 10.0       # фибриноген, мкМ
    k_F: float = 0.01      # расход фибриногена, 1/(мкМ*мин)
    F_crit: float = 1.0    # порог фибриногена, мкМ

    # Тканевой блок
    k_M: float = 0.01      # скорость разрушения мембран
    k_L: float = 0.008     # скорость разрушения коллагена
    M_crit: float = 0.30   # порог мембран
    L_crit: float = 0.30   # порог коллагена

    # Смертельная доза для человека (учебная), мг
    lethal_dose_human_mg: float = 0.5
    human_mass_kg: float = 70.0

    # Горизонт симуляции, мин
    t_max: float = 240.0
    dt: float = 0.01

    # Таймаут «противоядия» (математический, не медицинский)
    antidote_enabled: bool = False
    antidote_time_min: float = 30.0
    antidote_clearance: float = 0.10


def default_parameters() -> ModelParameters:
    return ModelParameters()
