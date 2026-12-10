"""Параметры модели Lean Lasso"""

# Шар
BALLOON_MASS = 0.005          # кг
BALLOON_RADIUS = 0.15         # м (диаметр 30 см)
BALLOON_PRESSURE = 1.05e5     # Па (чуть выше атмосферного)
FILM_THICKNESS = 1e-4         # м (0.1 мм)
FILM_STRENGTH = 2.0e7         # Па (предел прочности латекса)
CONTACT_LENGTH = 0.05         # м (длина контакта петли с оболочкой)

# Хаотическое вращение (Орнштейна–Уленбека)
THETA = 0.5                   # память вращения
SIGMA = 2.0                   # интенсивность случайных толчков

# Всадник и лассо
HORSE_SPEED = 5.0             # м/с
THROW_SPEED = 8.0             # м/с
LASSO_RADIUS = 0.25           # м (радиус петли)
LASSO_MASS = 0.3              # кг
WIND_SPEED = 1.0              # м/с

# Прочностные ограничения
STOP_DIAMETER_RATIO = 0.8     # d_stop = 0.8 * D

# Моделирование
DT = 0.01                     # шаг времени, с
T_END = 3.0                   # длительность, с
N_TRIALS = 200                # число испытаний Монте-Карло
SEED = 42

# Lean
OPTIMAL_PATH_LENGTH = 10.0    # м (идеальный маршрут)
OPTIMAL_TENSION = 5.0         # Н
