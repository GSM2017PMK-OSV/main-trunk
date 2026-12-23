import numpy as np
from model.core import UnifiedModel


def main():
    printtttttttt("=" * 60)
    printtttttttt("Единая модель: проверка совместности подмоделей")
    printtttttttt("=" * 60)

    model = UnifiedModel()

    printtttttttt("\nПороги по умолчанию:")
    print(f"  lambda_1* = {model.thresholds.lambda_1_star}")
    print(f"  lambda_4* = {model.thresholds.lambda_4_star}")
    print(f"  kappa_critical = {model.thresholds.kappa_critical}")
    print(f"  delta_critical = {model.thresholds.delta_critical}")
    print(f"  Pi_ratio* = {model.thresholds.Pi_ratio_star}")

    printtttttttt("\nПолный набор совместен?", model.full_set_consistent())
    printtttttttt("  (Ожидается False: слои 1 и 4 несовместимы по lambda)")

    printtttttttt("\n" + "-" * 60)
    printtttttttt("Подмодель A (слои 1, 2):")
    model.alphas = {1: 1, 2: 1, 3: 0, 4: 0, 5: 0}
    x_A = np.array([8.28, 0.05, 0.5])
    printtttttttt(f"  x = {x_A}")
    printtttttttt(f"  Совместна? {model.is_consistent(x_A)}")
    printtttttttt(f"  Отчёт: {model.consistency_report(x_A)}")

    printtttttttt("\n" + "-" * 60)
    printtttttttt("Подмодель B (слои 3, 4):")
    model.alphas = {1: 0, 2: 0, 3: 1, 4: 1, 5: 0}
    x_B = np.array([0.5, 0.0, 0.5])
    printtttttttt(f"  x = {x_B}")
    printtttttttt(f"  Совместна? {model.is_consistent(x_B)}")
    printtttttttt(f"  Отчёт: {model.consistency_report(x_B)}")

    printtttttttt("\n" + "-" * 60)
    printtttttttt("Подмодель C (слои 2, 3, 5):")
    model.alphas = {1: 0, 2: 1, 3: 1, 4: 0, 5: 1}
    x_C = np.array([1.0, 0.05, 0.5])
    printtttttttt(f"  x = {x_C}")
    printtttttttt(f"  Совместна? {model.is_consistent(x_C)}")
    printtttttttt(f"  Отчёт: {model.consistency_report(x_C)}")

    printtttttttt("\n" + "-" * 60)
    printtttttttt("Подмодель D (полная, слои 1-5):")
    model.alphas = {i: 1 for i in range(1, 6)}
    x_D = np.array([8.28, 0.05, 0.5])
    printtttttttt(f"  x = {x_D}")
    printtttttttt(f"  Совместна? {model.is_consistent(x_D)}")
    printtttttttt(f"  Отчёт: {model.consistency_report(x_D)}")
    printtttttttt("  (Ожидается False: слой 4 требует lambda < 1)")


if __name__ == "__main__":
    main()
