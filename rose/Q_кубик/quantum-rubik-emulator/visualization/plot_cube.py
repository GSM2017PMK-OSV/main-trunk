import matplotlib.pyplot as plt


def plot_faces(layers_results):
    """Визуализация 6 слоев как граней кубика"""
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    axes = axes.flatten()

    names = list(layers_results.keys())
    values = list(layers_results.values())

    for i, (name, val) in enumerate(zip(names, values)):
        ax = axes[i]
        # Если значение булево - красим в зелёный/красный
        if isinstance(val, bool):
            color = "green" if val else "red"
            ax.text(
                0.5,
                0.5,
                f"{name}\n{'OK' if val else 'FAIL'}",
                ha="center",
                va="center",
                fontsize=12,
                color="white",
                bbox=dict(facecolor=color, alpha=0.8, boxstyle="round"),
            )
        else:
            ax.text(0.5, 0.5, f"{name}\n{val:.2f}", ha="center", va="center", fontsize=12)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(name, fontsize=10)

    plt.tight_layout()
    plt.show()
