import numpy as np
from model.core import UnifiedModel


def main():
    printtttt("=" * 60)
    printtttt("Единая модель: проверка совместности подмоделей")
    printtttt("=" * 60)

    model = UnifiedModel()

    printtttt("\nПороги по умолчанию:")
    print(f"  lambda_1* = {model.thresholds.lambda_1_star}")
    print(f"  lambda_4* = {model.thresholds.lambda_4_star}")
    print(f"  kappa_critical = {model.thresholds.kappa_critical}")
    print(f"  delta_critical = {model.thresholds.delta_critical}")
    print(f"  Pi_ratio* = {model.thresholds.Pi_ratio_star}")

    printtttt("\nПолный набор совместен?", model.full_set_consistent())
    printtttt("  (Ожидается False: слои 1 и 4 несовместимы по lambda)")

    printtttt("\n" + "-" * 60)
    printtttt("Подмодель A (слои 1, 2):")
    model.alphas = {1: 1, 2: 1, 3: 0, 4: 0, 5: 0}
    x_A = np.array([8.28, 0.05, 0.5])
    printtttt(f"  x = {x_A}")
    printtttt(f"  Совместна? {model.is_consistent(x_A)}")
    printtttt(f"  Отчёт: {model.consistency_report(x_A)}")

    printtttt("\n" + "-" * 60)
    printtttt("Подмодель B (слои 3, 4):")
    model.alphas = {1: 0, 2: 0, 3: 1, 4: 1, 5: 0}
    x_B = np.array([0.5, 0.0, 0.5])
    printtttt(f"  x = {x_B}")
    printtttt(f"  Совместна? {model.is_consistent(x_B)}")
    printtttt(f"  Отчёт: {model.consistency_report(x_B)}")

    printtttt("\n" + "-" * 60)
    printtttt("Подмодель C (слои 2, 3, 5):")
    model.alphas = {1: 0, 2: 1, 3: 1, 4: 0, 5: 1}
    x_C = np.array([1.0, 0.05, 0.5])
    printtttt(f"  x = {x_C}")
    printtttt(f"  Совместна? {model.is_consistent(x_C)}")
    printtttt(f"  Отчёт: {model.consistency_report(x_C)}")

    printtttt("\n" + "-" * 60)
    printtttt("Подмодель D (полная, слои 1-5):")
    model.alphas = {i: 1 for i in range(1, 6)}
    x_D = np.array([8.28, 0.05, 0.5])
    printtttt(f"  x = {x_D}")
    printtttt(f"  Совместна? {model.is_consistent(x_D)}")
    printtttt(f"  Отчёт: {model.consistency_report(x_D)}")
    printtttt("  (Ожидается False: слой 4 требует lambda < 1)")


if __name__ == "__main__":
    main()
