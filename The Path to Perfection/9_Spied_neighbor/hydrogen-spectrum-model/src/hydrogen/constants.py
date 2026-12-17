"""Fundamental physical constants (SI, CODATA 2018)."""
import math

# CODATA 2018
H_PLANCK = 6.62607015e-34      # Дж·с
HBAR     = H_PLANCK / (2 * math.pi)
C_LIGHT  = 299792458.0         # м/с
E_CHARGE = 1.602176634e-19     # Кл
EPS0     = 8.8541878128e-12    # Ф/м
M_E      = 9.1093837015e-31    # кг
M_P      = 1.67262192369e-27   # кг

# Приведённая масса (протон + электрон)
MU = M_E * M_P / (M_E + M_P)

# Постоянная тонкой структуры
ALPHA = E_CHARGE**2 / (4 * math.pi * EPS0 * HBAR * C_LIGHT)

# Постоянная Ридберга для бесконечной массы и для водорода
R_INF = M_E * E_CHARGE**4 / (8 * EPS0**2 * H_PLANCK**3 * C_LIGHT)
R_H   = R_INF * (MU / M_E)             # ~1.0967758e7 м^-1

# Энергия ионизации водорода (приведённая масса)
E_I_J  = MU * E_CHARGE**4 / (2 * (4 * math.pi * EPS0)**2 * HBAR**2)
E_I_EV = E_I_J / E_CHARGE              # ~13.5983 эВ

# Боровский радиус (с приведённой массой)
A0 = 4 * math.pi * EPS0 * HBAR**2 / (MU * E_CHARGE**2)
