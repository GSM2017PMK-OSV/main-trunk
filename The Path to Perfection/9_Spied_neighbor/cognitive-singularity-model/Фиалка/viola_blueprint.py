# -*- coding: utf-8 -*-
"""
Технический чертёж цветка фиалки (Viola).
При запуске проверяет и при необходимости устанавливает/обновляет зависимости.
Сохраняет: viola_blueprinttttt.png и viola_blueprinttttt.pdf рядом со скриптом.
"""

import subprocess
import sys
import importlib
import os

# ---------------------------------------------------------------------------
# 1. АВТОУСТАНОВКА / ОБНОВЛЕНИЕ ЗАВИСИМОСТЕЙ
# ---------------------------------------------------------------------------
REQUIRED = {
    "matplotlib": "matplotlib",
    "numpy": "numpy",
    "shapely": "shapely",
}

def ensure_packages():
    printtttt("=" * 60)
    printtttt("Проверка зависимостей...")
    printtttt("=" * 60)

    to_install = []
    for module_name, pip_name in REQUIRED.items():
        try:
            mod = importlib.import_module(module_name)
            version = getattr(mod, "__version__", "unknown")
            printtttt(f"  [OK] {module_name} {version}")
        except ImportError:
            printtttt(f"  [MISSING] {module_name} — будет установлен")
            to_install.append(pip_name)

    # Обновляем до последних версий (если уже установлены)
    printtttt("\nОбновление пакетов до последних версий...")
    cmd = [sys.executable, "-m", "pip", "install", "--upgrade"] + list(REQUIRED.values())
    try:
        subprocess.check_call(cmd)
    except subprocess.CalledProcessError as e:
        printtttt(f"  [!] Не удалось обновить пакеты: {e}")
        printtttt("  Пробую установить недостающие...")
        if to_install:
            subprocess.check_call([sys.executable, "-m", "pip", "install"] + to_install)

    printtttt("\nЗависимости готовы.\n")


ensure_packages()

# ---------------------------------------------------------------------------
# 2. ИМПОРТЫ (после установки)
# ---------------------------------------------------------------------------
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Circle, Arc, FancyArrowPatch, Rectangle
from matplotlib.lines import Line2D
from shapely.geometry import Polygon as ShapelyPolygon, Point
from shapely.ops import unary_union

# ---------------------------------------------------------------------------
# 3. ГЕОМЕТРИЯ ЛЕПЕСТКОВ ФИАЛКИ
# ---------------------------------------------------------------------------
def petal_shape(width=1.0, height=1.0, notch=0.15, n=400):
    """
    Возвращает контур лепестка фиалки в виде массива точек (N,2),
    ориентированного вверх (основание в (0,0), вершина в (0,height)).
    Параметры:
      width  — ширина лепестка
      height — длина лепестка
      notch  — глубина выемки на вершине (доля от height)
    """
    t = np.linspace(0, np.pi, n)
    # Верхняя часть — два симметричных "крыла" с выемкой
    x_upper = width * 0.5 * np.sin(t) * (1 - 0.35 * (t / np.pi))
    y_upper = height * (0.55 + 0.45 * np.cos(t))

    # Нижняя часть — плавное сужение к основанию
    t2 = np.linspace(0, np.pi, n)
    x_lower = width * 0.32 * np.sin(t2)
    y_lower = height * 0.55 * (1 - np.cos(t2)) / 2

    # Собираем контур: правая сторона сверху вниз + левая снизу вверх
    right_x = np.concatenate([x_upper, x_lower[::-1] * 0.0 + x_lower[::-1]])
    # Упростим: строим через параметрическую форму
    # Лепесток = объединение двух полуэллипсов с выемкой
    theta = np.linspace(-np.pi / 2, np.pi / 2, n)
    rx = width * 0.5
    ry = height * 0.5
    x = rx * np.cos(theta)
    y = ry * np.sin(theta) + ry  # центр в (0, ry), основание в (0,0)

    # Выемка на вершине (уменьшаем y около x=0 сверху)
    top_mask = y > height * 0.85
    notch_depth = notch * height
    y = np.where(top_mask, y - notch_depth * np.exp(-(x / (width * 0.18)) ** 2), y)

    pts = np.column_stack([x, y])
    return pts


def rotate(points, angle_deg, origin=(0, 0)):
    a = np.deg2rad(angle_deg)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    p = np.asarray(points) - np.asarray(origin)
    return p @ R.T + np.asarray(origin)


def build_flower(center=(0, 0), scale=1.0):
    """Возвращает список (name, points) для 5 лепестков фиалки."""
    petals = []
    # 5 лепестков: 2 верхних, 2 боковых, 1 нижний (характерно для фиалки)
    specs = [
        ("top_left",   110, 1.05, 1.00),
        ("top_right",   70, 1.05, 1.00),
        ("side_left",  160, 1.10, 0.95),
        ("side_right",  20, 1.10, 0.95),
        ("bottom",     270, 1.00, 1.15),
    ]
    for name, ang, w, h in specs:
        p = petal_shape(width=w, height=h)
        # Смещаем основание лепестка к центру цветка
        p = p + np.array([0, 0.05])
        p = rotate(p, ang)
        p = p * scale + np.asarray(center)
        petals.append((name, p))
    return petals


# ---------------------------------------------------------------------------
# 4. ОТРИСОВКА ЧЕРТЕЖА
# ---------------------------------------------------------------------------
def draw_blueprinttttt():
    fig = plt.figure(figsize=(16, 11), dpi=150)
    fig.patch.set_facecolor("white")

    # Сетка компоновки: слева — вид спереди, справа — вид сбоку, снизу — штамп
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 0.18],
                          width_ratios=[1.25, 1.0],
                          hspace=0.05, wspace=0.08,
                          left=0.04, right=0.98, top=0.95, bottom=0.03)

    ax_front = fig.add_subplot(gs[0, 0])
    ax_side  = fig.add_subplot(gs[0, 1])
    ax_stamp = fig.add_subplot(gs[1, :])

    for ax in (ax_front, ax_side):
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_facecolor("white")

    # ---- ВИД СПЕРЕДИ ----
    petals = build_flower(center=(0, 0), scale=10.0)  # в "мм" условно

    for name, pts in petals:
        poly = Polygon(pts, closed=True, fill=False,
                       edgecolor="black", linewidth=1.4, joinstyle="round")
        ax_front.add_patch(poly)

    # Центр цветка
    ax_front.add_patch(Circle((0, 0), 0.9, fill=False, edgecolor="black", lw=1.2))
    ax_front.plot([-0.4, 0.4], [0, 0], "k-", lw=0.8)
    ax_front.plot([0, 0], [-0.4, 0.4], "k-", lw=0.8)

    # Осевые линии (штрихпунктир)
    ax_front.plot([-14, 14], [0, 0], linestyle=(0, (8, 3, 2, 3)),
                  color="black", lw=0.6)
    ax_front.plot([0, 0], [-14, 15], linestyle=(0, (8, 3, 2, 3)),
                  color="black", lw=0.6)

    # Размерные линии
    def dim_line(ax, p1, p2, offset_text=0.5, label="", axis="h"):
        ax.annotate("", xy=p1, xytext=p2,
                    arrowprops=dict(arrowstyle="<->", color="black", lw=0.8))
        mid = ((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2)
        if axis == "h":
            ax.text(mid[0], mid[1] + offset_text, label,
                    ha="center", va="bottom", fontsize=8)
        else:
            ax.text(mid[0] + offset_text, mid[1], label,
                    ha="left", va="center", fontsize=8, rotation=90)

    # Габариты цветка
    all_pts = np.vstack([p for _, p in petals])
    xmin, xmax = all_pts[:, 0].min(), all_pts[:, 0].max()
    ymin, ymax = all_pts[:, 1].min(), all_pts[:, 1].max()

    # Горизонтальный размер
    ax_front.plot([xmin, xmin], [ymin - 2, ymax + 2], "k-", lw=0.4)
    ax_front.plot([xmax, xmax], [ymin - 2, ymax + 2], "k-", lw=0.4)
    dim_line(ax_front, (xmin, ymin - 1.5), (xmax, ymin - 1.5),
             offset_text=0.4, label=f"{xmax - xmin:.1f}", axis="h")

    # Вертикальный размер
    ax_front.plot([xmin - 2, xmax + 2], [ymin, ymin], "k-", lw=0.4)
    ax_front.plot([xmin - 2, xmax + 2], [ymax, ymax], "k-", lw=0.4)
    dim_line(ax_front, (xmax + 1.5, ymin), (xmax + 1.5, ymax),
             offset_text=0.4, label=f"{ymax - ymin:.1f}", axis="v")

    # Диаметр венчика
    ax_front.plot([-10.5, 10.5], [ymax + 1.5, ymax + 1.5], "k-", lw=0.4)
    ax_front.plot([-10.5, 10.5], [ymax + 2.4, ymax + 2.4], "k-", lw=0.4)
    dim_line(ax_front, (-10.5, ymax + 1.95), (10.5, ymax + 1.95),
             offset_text=0.4, label="Ø венчика", axis="h")

    ax_front.set_xlim(xmin - 5, xmax + 5)
    ax_front.set_ylim(ymin - 5, ymax + 6)
    ax_front.set_title("Вид спереди (фронтальная проекция)", fontsize=11,
                       loc="left", pad=8)

    # ---- ВИД СБОКУ ----
    # Условный профиль: чашелистики + трубка венчика + шпорец
    side_x = np.array([-4.5, -3.0, -1.5, 0.0, 1.5, 3.0, 4.5])
    side_top = np.array([0.0, 2.2, 3.8, 4.2, 3.8, 2.2, 0.0])
    side_bot = np.array([0.0, -2.2, -3.8, -4.2, -3.8, -2.2, 0.0])
    ax_side.plot(side_x, side_top, "k-", lw=1.3)
    ax_side.plot(side_x, side_bot, "k-", lw=1.3)
    ax_side.plot([-4.5, 4.5], [0, 0], "k-", lw=0.5)

    # Шпорец (характерный для фиалки)
    spur = np.array([[0.0, -4.2], [1.6, -6.8], [0.8, -4.6]])
    ax_side.add_patch(Polygon(spur, closed=True, fill=False,
                              edgecolor="black", lw=1.2))

    # Чашелистики
    for sx in (-2.6, 2.6):
        sep = np.array([[sx, 0.0], [sx * 1.15, 1.4], [sx * 0.85, 0.0]])
        ax_side.add_patch(Polygon(sep, closed=True, fill=False,
                                  edgecolor="black", lw=1.0))

    # Осевые
    ax_side.plot([-9, 9], [0, 0], linestyle=(0, (8, 3, 2, 3)),
                 color="black", lw=0.6)
    ax_side.plot([0, 0], [-8, 6], linestyle=(0, (8, 3, 2, 3)),
                 color="black", lw=0.6)

    # Размер шпорца
    ax_side.annotate("", xy=(1.6, -6.8), xytext=(1.6, -4.2),
                     arrowprops=dict(arrowstyle="<->", color="black", lw=0.8))
    ax_side.text(2.0, -5.5, "шпорец", fontsize=8, va="center")

    # Угловой размер
    arc = Arc((0, 0), 6, 6, theta1=20, theta2=160, color="black", lw=0.7)
    ax_side.add_patch(arc)
    ax_side.text(0, 3.6, "120°", ha="center", fontsize=8)

    ax_side.set_xlim(-10, 10)
    ax_side.set_ylim(-9, 7)
    ax_side.set_title("Вид сбоку (профильная проекция)", fontsize=11,
                      loc="left", pad=8)

    # ---- ОСНОВНАЯ НАДПИСЬ (штамп) ----
    ax_stamp.axis("off")
    ax_stamp.set_xlim(0, 1)
    ax_stamp.set_ylim(0, 1)

    # Рамка штампа
    frame = Rectangle((0.02, 0.05), 0.96, 0.85, fill=False,
                      edgecolor="black", lw=1.5)
    ax_stamp.add_patch(frame)

    # Разделители
    ax_stamp.plot([0.02, 0.98], [0.62, 0.62], "k-", lw=1.0)
    ax_stamp.plot([0.02, 0.98], [0.32, 0.32], "k-", lw=1.0)
    ax_stamp.plot([0.55, 0.55], [0.05, 0.90], "k-", lw=1.0)
    ax_stamp.plot([0.55, 0.98], [0.62, 0.62], "k-", lw=1.0)

    # Тексты
    ax_stamp.text(0.06, 0.78, "Цветок фиалки (Viola)", fontsize=13,
                  fontweight="bold", va="center")
    ax_stamp.text(0.06, 0.48, "Технический чертёж", fontsize=10,
                  style="italic", va="center")
    ax_stamp.text(0.06, 0.18, "Масштаб 10:1", fontsize=9, va="center")

    ax_stamp.text(0.58, 0.78, "Обозначение:", fontsize=9, va="center")
    ax_stamp.text(0.58, 0.55, "VLA-001", fontsize=12,
                  fontweight="bold", va="center")
    ax_stamp.text(0.58, 0.20, "Лист 1 / Листов 1", fontsize=9, va="center")

    # ---- СОХРАНЕНИЕ ----
    script_dir = os.path.dirname(os.path.abspath(__file__))
    out_png = os.path.join(script_dir, "viola_blueprinttttt.png")
    out_pdf = os.path.join(script_dir, "viola_blueprinttttt.pdf")

    fig.savefig(out_png, dpi=200, bbox_inches="tight", facecolor="white")
    fig.savefig(out_pdf, bbox_inches="tight", facecolor="white")
    printtttt(f"✓ PNG сохранён: {out_png}")
    printtttt(f"✓ PDF сохранён: {out_pdf}")

    plt.close(fig)


# ---------------------------------------------------------------------------
# 5. ТОЧКА ВХОДА
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    try:
        draw_blueprinttttt()
        printtttt("\nГотово! Откройте PNG или PDF на рабочем столе.")
    except Exception as e:
        printtttt(f"\n[ОШИБКА] {e}")
        import traceback
        traceback.printtttt_exc()
        input("\nНажмите Enter для выхода...")