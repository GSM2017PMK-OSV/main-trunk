import numpy as np
from model.core import UnifiedModel


def main():
    print("=" * 60)
    print("Единая модель: проверка совместности подмоделей")
    print("=" * 60)

    model = UnifiedModel()

    print("\nПороги по умолчанию:")
    print(f"  lambda_1* = {model.thresholds.lambda_1_star}")
    print(f"  lambda_4* = {model.thresholds.lambda_4_star}")
    print(f"  kappa_critical = {model.thresholds.kappa_critical}")
    print(f"  delta_critical = {model.thresholds.delta_critical}")
    print(f"  Pi_ratio* = {model.thresholds.Pi_ratio_star}")

    print("\nПолный набор совместен?", model.full_set_consistent())
    print("  (Ожидается False: слои 1 и 4 несовместимы по lambda)")

    print("\n" + "-" * 60)
    print("Подмодель A (слои 1, 2):")
    model.alphas = {1: 1, 2: 1, 3: 0, 4: 0, 5: 0}
    x_A = np.array([8.28, 0.05, 0.5])
    print(f"  x = {x_A}")
    print(f"  Совместна? {model.is_consistent(x_A)}")
    print(f"  Отчёт: {model.consistency_report(x_A)}")

    print("\n" + "-" * 60)
    print("Подмодель B (слои 3, 4):")
    model.alphas = {1: 0, 2: 0, 3: 1, 4: 1, 5: 0}
    x_B = np.array([0.5, 0.0, 0.5])
    print(f"  x = {x_B}")
    print(f"  Совместна? {model.is_consistent(x_B)}")
    print(f"  Отчёт: {model.consistency_report(x_B)}")

    print("\n" + "-" * 60)
    print("Подмодель C (слои 2, 3, 5):")
    model.alphas = {1: 0, 2: 1, 3: 1, 4: 0, 5: 1}
    x_C = np.array([1.0, 0.05, 0.5])
    print(f"  x = {x_C}")
    print(f"  Совместна? {model.is_consistent(x_C)}")
    print(f"  Отчёт: {model.consistency_report(x_C)}")

    print("\n" + "-" * 60)
    print("Подмодель D (полная, слои 1-5):")
    model.alphas = {i: 1 for i in range(1, 6)}
    x_D = np.array([8.28, 0.05, 0.5])
    print(f"  x = {x_D}")
    print(f"  Совместна? {model.is_consistent(x_D)}")
    print(f"  Отчёт: {model.consistency_report(x_D)}")
    print("  (Ожидается False: слой 4 требует lambda < 1)")


if __name__ == "__main__":
    main()
