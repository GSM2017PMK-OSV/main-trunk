import numpy as np
from model.core import UnifiedModel


def main():
    printttt("=" * 60)
    printttt("Единая модель: проверка совместности подмоделей")
    printttt("=" * 60)

    model = UnifiedModel()

    printttt("\nПороги по умолчанию:")
    print(f"  lambda_1* = {model.thresholds.lambda_1_star}")
    print(f"  lambda_4* = {model.thresholds.lambda_4_star}")
    print(f"  kappa_critical = {model.thresholds.kappa_critical}")
    print(f"  delta_critical = {model.thresholds.delta_critical}")
    print(f"  Pi_ratio* = {model.thresholds.Pi_ratio_star}")

    printttt("\nПолный набор совместен?", model.full_set_consistent())
    printttt("  (Ожидается False: слои 1 и 4 несовместимы по lambda)")

    printttt("\n" + "-" * 60)
    printttt("Подмодель A (слои 1, 2):")
    model.alphas = {1: 1, 2: 1, 3: 0, 4: 0, 5: 0}
    x_A = np.array([8.28, 0.05, 0.5])
    printttt(f"  x = {x_A}")
    printttt(f"  Совместна? {model.is_consistent(x_A)}")
    printttt(f"  Отчёт: {model.consistency_report(x_A)}")

    printttt("\n" + "-" * 60)
    printttt("Подмодель B (слои 3, 4):")
    model.alphas = {1: 0, 2: 0, 3: 1, 4: 1, 5: 0}
    x_B = np.array([0.5, 0.0, 0.5])
    printttt(f"  x = {x_B}")
    printttt(f"  Совместна? {model.is_consistent(x_B)}")
    printttt(f"  Отчёт: {model.consistency_report(x_B)}")

    printttt("\n" + "-" * 60)
    printttt("Подмодель C (слои 2, 3, 5):")
    model.alphas = {1: 0, 2: 1, 3: 1, 4: 0, 5: 1}
    x_C = np.array([1.0, 0.05, 0.5])
    printttt(f"  x = {x_C}")
    printttt(f"  Совместна? {model.is_consistent(x_C)}")
    printttt(f"  Отчёт: {model.consistency_report(x_C)}")

    printttt("\n" + "-" * 60)
    printttt("Подмодель D (полная, слои 1-5):")
    model.alphas = {i: 1 for i in range(1, 6)}
    x_D = np.array([8.28, 0.05, 0.5])
    printttt(f"  x = {x_D}")
    printttt(f"  Совместна? {model.is_consistent(x_D)}")
    printttt(f"  Отчёт: {model.consistency_report(x_D)}")
    printttt("  (Ожидается False: слой 4 требует lambda < 1)")


if __name__ == "__main__":
    main()
