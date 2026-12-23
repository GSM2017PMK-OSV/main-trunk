import numpy as np
from model.core import UnifiedModel


def main():
    ("=" * 60)
    ("Единая модель: проверка совместности подмоделей")
    ("=" * 60)

    model = UnifiedModel()

    ("\nПороги по умолчанию:")
    (f"  lambda_1* = {model.thresholds.lambda_1_star}")
    (f"  lambda_4* = {model.thresholds.lambda_4_star}")
    (f"  kappa_critical = {model.thresholds.kappa_critical}")
    (f"  delta_critical = {model.thresholds.delta_critical}")
    (f"  Pi_ratio* = {model.thresholds.Pi_ratio_star}")

    ("\nПолный набор совместен?", model.full_set_consistent())
    ("  (Ожидается False: слои 1 и 4 несовместимы по lambda)")

    ("\n" + "-" * 60)
    ("Подмодель A (слои 1, 2):")
    model.alphas = {1: 1, 2: 1, 3: 0, 4: 0, 5: 0}
    x_A = np.array([8.28, 0.05, 0.5])
    (f"  x = {x_A}")
    (f"  Совместна? {model.is_consistent(x_A)}")
    (f"  Отчёт: {model.consistency_report(x_A)}")

    ("\n" + "-" * 60)
    ("Подмодель B (слои 3, 4):")
    model.alphas = {1: 0, 2: 0, 3: 1, 4: 1, 5: 0}
    x_B = np.array([0.5, 0.0, 0.5])
    (f"  x = {x_B}")
    (f"  Совместна? {model.is_consistent(x_B)}")
    (f"  Отчёт: {model.consistency_report(x_B)}")

    ("\n" + "-" * 60)
    ("Подмодель C (слои 2, 3, 5):")
    model.alphas = {1: 0, 2: 1, 3: 1, 4: 0, 5: 1}
    x_C = np.array([1.0, 0.05, 0.5])
    (f"  x = {x_C}")
    (f"  Совместна? {model.is_consistent(x_C)}")
    (f"  Отчёт: {model.consistency_report(x_C)}")

    ("\n" + "-" * 60)
    ("Подмодель D (полная, слои 1-5):")
    model.alphas = {i: 1 for i in range(1, 6)}
    x_D = np.array([8.28, 0.05, 0.5])
    (f"  x = {x_D}")
    (f"  Совместна? {model.is_consistent(x_D)}")
    (f"  Отчёт: {model.consistency_report(x_D)}")
    ("  (Ожидается False: слой 4 требует lambda < 1)")


if __name__ == "__main__":
    main()
