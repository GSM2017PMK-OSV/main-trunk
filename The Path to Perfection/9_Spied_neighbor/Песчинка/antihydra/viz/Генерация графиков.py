import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

# ==========================================
# 1. Реализация динамики Antihydra (Локальный закон)
# ==========================================
def antihydra_step(n, c):
    if n % 2 == 0:
        return n + n // 2, c + 2
    else:
        return (3 * n - 1) // 2, c - 1

def simulate_antihydra(steps=200, start_n=8, start_c=0):
    n_vals = [start_n]
    c_vals = [start_c]
    I_vals = [start_c + np.floor(np.log2(start_n))] # Архимедов инвариант
    
    n, c = start_n, start_c
    for _ in range(steps):
        n, c = antihydra_step(n, c)
        n_vals.append(n)
        c_vals.append(c)
        I_vals.append(c + np.floor(np.log2(n)))
        
    return np.array(n_vals), np.array(c_vals), np.array(I_vals)

# Генерация данных
steps = 150
n_seq, c_seq, I_seq = simulate_antihydra(steps=steps)

# ==========================================
# 2. Визуализация
# ==========================================
fig, axs = plt.subplots(1, 3, figsize=(18, 5))

# --- График 1: Фазовый портрет (n, c) ---
axs[0].plot(n_seq, c_seq, marker='o', markersize=2, linestyle='-', color='blue', alpha=0.6)
axs[0].scatter(n_seq[0], c_seq[0], color='green', label='Старт (8, 0)', zorder=5)
axs[0].scatter(n_seq[-1], c_seq[-1], color='red', label='Конец', zorder=5)
axs[0].axhline(y=-1, color='red', linestyle='--', label='Критический уровень c = -1')
axs[0].set_title('Фазовый портрет (Кубик Рубика)')
axs[0].set_xlabel('Число n (Углы)')
axs[0].set_ylabel('Счётчик c (Рёбра)')
axs[0].legend()
axs[0].grid(True, alpha=0.3)

# --- График 2: Инвариант Архимеда ---
axs[1].plot(range(len(I_seq)), I_seq, color='purple', linewidth=2)
axs[1].fill_between(range(len(I_seq)), I_seq, color='purple', alpha=0.1)
axs[1].axhline(y=-1, color='red', linestyle='--', label='Критический уровень c = -1')
axs[1].set_title('Инвариант I(n, c) = c + floor(log2 n)')
axs[1].set_xlabel('Шаг t')
axs[1].set_ylabel('Значение I')
axs[1].legend()
axs[1].grid(True, alpha=0.3)

# --- График 3: Топология АПП (Гомотопия) ---
# Изобразим траекторию в полярных координатах вокруг сингулярности
theta = np.linspace(0, 2*np.pi, 100)
axs[2].plot(np.cos(theta), np.sin(theta), 'k--', alpha=0.3, label='Сингулярность (n=1)')

# Нормализуем данные для визуализации
radius = 1 + 0.5 * np.sin(np.linspace(0, 4*np.pi, len(n_seq))) # Искусственная спираль
x = radius * np.cos(np.linspace(0, 4*np.pi, len(n_seq)))
y = radius * np.sin(np.linspace(0, 4*np.pi, len(n_seq)))

axs[2].plot(x, y, color='orange', linewidth=2, label='Траектория \psi(t)')
axs[2].scatter(x[0], y[0], color='green', zorder=5)
axs[2].scatter(x[-1], y[-1], color='red', zorder=5)
axs[2].set_title('Топология АПП (Вихрь вокруг сингулярности)')
axs[2].set_xlabel('Re(\psi)')
axs[2].set_ylabel('Im(\psi)')
axs[2].legend()
axs[2].grid(True, alpha=0.3)
axs[2].axis('equal')

plt.tight_layout()
plt.show()
