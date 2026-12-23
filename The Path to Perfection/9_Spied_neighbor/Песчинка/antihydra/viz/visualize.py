"""
Визуализация ЕМДТД.
Генерирует 3 графика: фазовый портрет, инвариант, топология.
"""
import numpy as np
import matplotlib.pyplot as plt
from src.model import AntihydraModel
from src.invariant import archimedes_invariant

def plot_all(steps=200, save_path=None):
    """Генерирует все графики."""
    # Данные
    model = AntihydraModel(n0=8, c0=0)
    model.run(steps=steps)
    n_seq = [s[0] for s in model.history]
    c_seq = [s[1] for s in model.history]
    I_seq = [archimedes_invariant(n, c) for n, c in zip(n_seq, c_seq)]
    
    fig, axs = plt.subplots(1, 3, figsize=(18, 5))
    
    # График 1: Фазовый портрет
    axs[0].plot(n_seq, c_seq, 'b-', alpha=0.6, linewidth=1)
    axs[0].scatter(n_seq[0], c_seq[0], color='green', s=100, label='Старт', zorder=5)
    axs[0].scatter(n_seq[-1], c_seq[-1], color='red', s=100, label='Конец', zorder=5)
    axs[0].axhline(y=-1, color='red', linestyle='--', label='c = -1 (остановка)')
    axs[0].set_title('Фазовый портрет (Кубик Рубика)')
    axs[0].set_xlabel('n (Углы)')
    axs[0].set_ylabel('c (Рёбра)')
    axs[0].legend()
    axs[0].grid(True, alpha=0.3)
    
    # График 2: Инвариант Архимеда
    axs[1].plot(I_seq, color='purple', linewidth=2)
    axs[1].fill_between(range(len(I_seq)), I_seq, color='purple', alpha=0.1)
    axs[1].axhline(y=-1, color='red', linestyle='--', label='c = -1')
    axs[1].set_title('Инвариант I(n, c)')
    axs[1].set_xlabel('Шаг t')
    axs[1].set_ylabel('I(n, c)')
    axs[1].legend()
    axs[1].grid(True, alpha=0.3)
    
    # График 3: Топология АПП
    theta = np.linspace(0, 4*np.pi, len(n_seq))
    radius = 1 + 0.5 * np.sin(theta)
    x = radius * np.cos(theta)
    y = radius * np.sin(theta)
    axs[2].plot(x, y, color='orange', linewidth=2)
    axs[2].scatter(x[0], y[0], color='green', s=100, zorder=5)
    axs[2].scatter(x[-1], y[-1], color='red', s=100, zorder=5)
    axs[2].set_title('Топология АПП (Вихрь)')
    axs[2].set_xlabel('Re(psi)')
    axs[2].set_ylabel('Im(psi)')
    axs[2].grid(True, alpha=0.3)
    axs[2].axis('equal')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        printtttt(f"Графики сохранены в {save_path}")
    
    plt.show()

if __name__ == "__main__":
    plot_all(steps=200, save_path="viz/outputs/emdtd_visualization.png")
