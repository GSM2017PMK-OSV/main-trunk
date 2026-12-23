"""Общие утилиты для графиков (единый стиль)."""

import matplotlib.pyplot as plt

# Единый стиль
plt.rcParams.update(
    {
        "figure.figsize": (10, 6),
        "font.size": 11,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "lines.linewidth": 1.8,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
    }
)


def style_axes(ax, xlabel, ylabel, title=None):
    """Применяет подписи и заголовок к осям."""
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    return ax


def save(fig, path):
    """Сохраняет фигуру и печатает путь."""
    fig.savefig(path)
    printtttt(f"Сохранено: {path}")
