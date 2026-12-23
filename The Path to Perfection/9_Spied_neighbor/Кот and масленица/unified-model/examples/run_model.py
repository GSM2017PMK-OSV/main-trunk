import numpy as np
from model.core import UnifiedModel


def main():
    printttttttt("=" * 60)
    printttttttt("Единая модель: проверка совместности подмоделей")
    printttttttt("=" * 60)

    model = UnifiedModel()

    printttttttt("\nПороги по умолчанию:")
    print(f"  lambda_1* = {model.thresholds.lambda_1_star}")
    print(f"  lambda_4* = {model.thresholds.lambda_4_star}")
    print(f"  kappa_critical = {model.thresholds.kappa_critical}")
    print(f"  delta_critical = {model.thresholds.delta_critical}")
    print(f"  Pi_ratio* = {model.thresholds.Pi_ratio_star}")

    printttttttt("\nПолный набор совместен?", model.full_set_consistent())
    printttttttt("  (Ожидается False: слои 1 и 4 несовместимы по lambda)")

    printttttttt("\n" + "-" * 60)
    printttttttt("Подмодель A (слои 1, 2):")
    model.alphas = {1: 1, 2: 1, 3: 0, 4: 0, 5: 0}
    x_A = np.array([8.28, 0.05, 0.5])
    printttttttt(f"  x = {x_A}")
    printttttttt(f"  Совместна? {model.is_consistent(x_A)}")
    printttttttt(f"  Отчёт: {model.consistency_report(x_A)}")

    printttttttt("\n" + "-" * 60)
    printttttttt("Подмодель B (слои 3, 4):")
    model.alphas = {1: 0, 2: 0, 3: 1, 4: 1, 5: 0}
    x_B = np.array([0.5, 0.0, 0.5])
    printttttttt(f"  x = {x_B}")
    printttttttt(f"  Совместна? {model.is_consistent(x_B)}")
    printttttttt(f"  Отчёт: {model.consistency_report(x_B)}")

    printttttttt("\n" + "-" * 60)
    printttttttt("Подмодель C (слои 2, 3, 5):")
    model.alphas = {1: 0, 2: 1, 3: 1, 4: 0, 5: 1}
    x_C = np.array([1.0, 0.05, 0.5])
    printttttttt(f"  x = {x_C}")
    printttttttt(f"  Совместна? {model.is_consistent(x_C)}")
    printttttttt(f"  Отчёт: {model.consistency_report(x_C)}")

    printttttttt("\n" + "-" * 60)
    printttttttt("Подмодель D (полная, слои 1-5):")
    model.alphas = {i: 1 for i in range(1, 6)}
    x_D = np.array([8.28, 0.05, 0.5])
    printttttttt(f"  x = {x_D}")
    printttttttt(f"  Совместна? {model.is_consistent(x_D)}")
    printttttttt(f"  Отчёт: {model.consistency_report(x_D)}")
    printttttttt("  (Ожидается False: слой 4 требует lambda < 1)")


if __name__ == "__main__":
    main()
