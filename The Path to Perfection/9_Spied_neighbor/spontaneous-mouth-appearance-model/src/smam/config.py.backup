"""Конфигурация модели (Pydantic)."""
from __future__ import annotations

from pydantic import BaseModel, Field


class ModelConfig(BaseModel):
    """Все параметры модели в одном месте."""

    # Геометрия
    radius: float = Field(0.04, gt=0, description="Радиус полости, м")
    genus: int = Field(1, ge=1, description="Топологический род области")

    # Квантовое рождение
    mass: float = Field(1e-6, gt=0, description="Масса объекта, кг")
    field_strength: float = Field(1.0, gt=0, description="Эффективное поле E, Дж")
    hbar: float = 1.054571817e-34

    # Стохастика
    gamma: float = Field(0.1, gt=0, description="Коэффициент сопротивления")
    temperature: float = Field(310.0, gt=0, description="Температура среды, К")
    k_B: float = 1.380649e-23

    # Акустика
    c_sound: float = Field(343.0, gt=0, description="Скорость звука, м/с")
    rho_air: float = Field(1.2, gt=0, description="Плотность среды, кг/м³")
    volume_born: float = Field(1e-6, gt=0, description="Объём появившегося, м³")

    # Термо
    heat_capacity: float = Field(4186.0, gt=0)
    kappa: float = Field(0.6, gt=0)

    # Нейро
    tau_neuro: float = Field(0.1, gt=0, description="Время нейронного отклика, с")
    tau_motor: float = Field(0.2, gt=0, description="Время моторной реакции, с")

    # Информация
    bits_created: float = Field(100.0, ge=0, description="Создано битов информации")

    # Игра
    payoff_matrix: list[list[float]] = Field(
        default_factory=lambda: [[1.0, -1.0], [-1.0, 0.5]]
    )

    # Эпидемия
    beta: float = Field(0.3, gt=0, description="Скорость размножения")
    delta: float = Field(0.1, gt=0, description="Скорость гибели")
    eta: float = Field(0.01, ge=0, description="Иммиграция")

    # Наблюдение
    noise_sigma: float = Field(0.01, ge=0)
    reg_lambda: float = Field(0.01, gt=0)
