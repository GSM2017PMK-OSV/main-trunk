"""Демонстрация скепсиса Вольфрама к квантовым вычислениям."""

from ruliad.quantum import wolfram_skepticism_test


def main():
    ("Проверка тезиса Вольфрама:")
    ("  Квантовый поиск Гровера не даёт полиномиального")
    ("  решения NP-полной задачи.\n")

    results = wolfram_skepticism_test(n_values=[4, 6, 8, 10])
    for n, info in results.items():
        if info.get("solutions", 0) == 0:
            (f"n={n}: нет решений")
            continue
        (f"n={n}:")
        (f"  решений: {info['solutions']} из {info['total']}")
        (f"  итераций Гровера: {info['grover_iterations']}")
        (f"  финальная вероятность: {info['final_probability']:.4f}")
        (f"  классическое ожидание: {info['classical_expected']:.4f}")


if __name__ == "__main__":
    main()
