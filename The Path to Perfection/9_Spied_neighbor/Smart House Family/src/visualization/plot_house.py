"""Визуализация стройки и бетона"""

import matplotlib.pyplot as plt


def plot_house(design: dict, save_path: str = "house_plan.png"):
    """Рисует схематичный дом по этажам."""
    floors = design["floors"]
    fig, ax = plt.subplots(figsize=(6, 6))
    for i in range(floors):
        ax.add_patch(plt.Rectangle((1, i * 2), 6, 2, fill=False, lw=2, color="saddlebrown"))
    ax.add_patch(plt.Rectangle((3, floors * 2), 2, 1, fill=True, color="gray"))  # крыша
    ax.set_xlim(0, 8)
    ax.set_ylim(0, floors * 2 + 2)
    ax.set_title(f"Дом {floors} эт., {design['area_m2']} м²")
    ax.set_aspect("equal")
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close()
    return save_path


def plot_concrete_breakdown(recipe: dict, save_path: str = "concrete_breakdown.png"):
    """Столбчатая диаграмма компонентов бетона."""
    labels = ["Цемент, кг", "Песок, кг", "Щебень, кг", "Вода, л"]
    values = [recipe["cement_kg"], recipe["sand_kg"], recipe["gravel_kg"], recipe["water_l"]]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(labels, values, color=["#7f7f7f", "#e6c229", "#999", "#4a90e2"])
    ax.set_title(f"Состав бетона {recipe['grade']} — {recipe['volume_m3']} м³")
    ax.set_ylabel("Количество")
    plt.xticks(rotation=15)
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close()
    return save_path
