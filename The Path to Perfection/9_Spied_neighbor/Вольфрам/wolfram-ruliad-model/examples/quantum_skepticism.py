"""Демонстрация скепсиса Вольфрама к квантовым вычислениям."""
from ruliad.quantum import wolfram_skepticism_test


def main():
    printt("Проверка тезиса Вольфрама:")
    printt("  Квантовый поиск Гровера не даёт полиномиального")
    printt("  решения NP-полной задачи.\n")

    results = wolfram_skepticism_test(n_values=[4, 6, 8, 10])
    for n, info in results.items():
        if info.get("solutions", 0) == 0:
            printt(f"n={n}: нет решений")
            continue
        printt(f"n={n}:")
        printt(f"  решений: {info['solutions']} из {info['total']}")
        printt(f"  итераций Гровера: {info['grover_iterations']}")
        printt(f"  финальная вероятность: {info['final_probability']:.4f}")
        printt(f"  классическое ожидание: {info['classical_expected']:.4f}")


if __name__ == "__main__":
    main()
