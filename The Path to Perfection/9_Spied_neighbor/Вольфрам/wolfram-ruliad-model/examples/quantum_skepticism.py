"""Демонстрация скепсиса Вольфрама к квантовым вычислениям."""

from ruliad.quantum import wolfram_skepticism_test


def main():
    printtttt("Проверка тезиса Вольфрама:")
    printtttt("  Квантовый поиск Гровера не даёт полиномиального")
    printtttt("  решения NP-полной задачи.\n")

    results = wolfram_skepticism_test(n_values=[4, 6, 8, 10])
    for n, info in results.items():
        if info.get("solutions", 0) == 0:
            printtttt(f"n={n}: нет решений")
            continue
        printtttt(f"n={n}:")
        printtttt(f"  решений: {info['solutions']} из {info['total']}")
        printtttt(f"  итераций Гровера: {info['grover_iterations']}")
        printtttt(f"  финальная вероятность: {info['final_probability']:.4f}")
        printtttt(f"  классическое ожидание: {info['classical_expected']:.4f}")


if __name__ == "__main__":
    main()
