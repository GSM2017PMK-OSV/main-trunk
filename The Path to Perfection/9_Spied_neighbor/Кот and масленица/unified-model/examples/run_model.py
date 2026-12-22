import numpy as np
from model.core import UnifiedModel


def main():
    printtttttt("=" * 60)
    printtttttt("Единая модель: проверка совместности подмоделей")
    printtttttt("=" * 60)

    model = UnifiedModel()

    printtttttt("\nПороги по умолчанию:")
    print(f"  lambda_1* = {model.thresholds.lambda_1_star}")
    print(f"  lambda_4* = {model.thresholds.lambda_4_star}")
    print(f"  kappa_critical = {model.thresholds.kappa_critical}")
    print(f"  delta_critical = {model.thresholds.delta_critical}")
    print(f"  Pi_ratio* = {model.thresholds.Pi_ratio_star}")

    printtttttt("\nПолный набор совместен?", model.full_set_consistent())
    printtttttt("  (Ожидается False: слои 1 и 4 несовместимы по lambda)")

    printtttttt("\n" + "-" * 60)
    printtttttt("Подмодель A (слои 1, 2):")
    model.alphas = {1: 1, 2: 1, 3: 0, 4: 0, 5: 0}
    x_A = np.array([8.28, 0.05, 0.5])
    printtttttt(f"  x = {x_A}")
    printtttttt(f"  Совместна? {model.is_consistent(x_A)}")
    printtttttt(f"  Отчёт: {model.consistency_report(x_A)}")

    printtttttt("\n" + "-" * 60)
    printtttttt("Подмодель B (слои 3, 4):")
    model.alphas = {1: 0, 2: 0, 3: 1, 4: 1, 5: 0}
    x_B = np.array([0.5, 0.0, 0.5])
    printtttttt(f"  x = {x_B}")
    printtttttt(f"  Совместна? {model.is_consistent(x_B)}")
    printtttttt(f"  Отчёт: {model.consistency_report(x_B)}")

    printtttttt("\n" + "-" * 60)
    printtttttt("Подмодель C (слои 2, 3, 5):")
    model.alphas = {1: 0, 2: 1, 3: 1, 4: 0, 5: 1}
    x_C = np.array([1.0, 0.05, 0.5])
    printtttttt(f"  x = {x_C}")
    printtttttt(f"  Совместна? {model.is_consistent(x_C)}")
    printtttttt(f"  Отчёт: {model.consistency_report(x_C)}")

    printtttttt("\n" + "-" * 60)
    printtttttt("Подмодель D (полная, слои 1-5):")
    model.alphas = {i: 1 for i in range(1, 6)}
    x_D = np.array([8.28, 0.05, 0.5])
    printtttttt(f"  x = {x_D}")
    printtttttt(f"  Совместна? {model.is_consistent(x_D)}")
    printtttttt(f"  Отчёт: {model.consistency_report(x_D)}")
    printtttttt("  (Ожидается False: слой 4 требует lambda < 1)")


if __name__ == "__main__":
    main()
