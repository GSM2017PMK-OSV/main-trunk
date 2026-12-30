"""Демонстрация: запустить «медитацию» и визуализировать результат."""

from samadhi.trainer import train
from viz.visualize import plot_trajectory


def main() -> None:
    model, report = train(steps=400, lr=0.1, seed=42)
    print("=== Отчёт о тренировке ===")
    print(f"Шагов: {report.steps}")
    print(f"Финальный уровень: {report.final_level.value}")
    print(f"Самадхи достигнуто: {report.reached}")
    print(f"Концентрация: {report.final_concentration:.4f}")
    print(f"«Я» (subject_self): {report.final_subject_self:.4f}")

    plot_trajectory(
        model=model, report=report, save_path="samadhi_trajectory.png"
    )


if __name__ == "__main__":
    main()
