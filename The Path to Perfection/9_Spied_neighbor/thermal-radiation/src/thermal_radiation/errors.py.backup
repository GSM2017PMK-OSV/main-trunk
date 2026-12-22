"""Кастомные исключения пакета."""

from __future__ import annotations


class ThermalRadiationError(Exception):
    """Базовое исключение пакета."""


class InvalidTemperatureError(ThermalRadiationError):
    """Температура должна быть > 0 К."""

    def __init__(self, T):
        super().__init__(f"Температура должна быть > 0 К, получено: {T}")
        self.T = T


class InvalidWavelengthError(ThermalRadiationError):
    """Длина волны должна быть > 0 м."""

    def __init__(self, lam):
        super().__init__(f"Длина волны должна быть > 0 м, получено: {lam}")
        self.lam = lam


class DataNotFoundError(ThermalRadiationError):
    """Файл данных не найден и не может быть загружен."""


class ConvergenceError(ThermalRadiationError):
    """Численный метод не сошёлся."""
