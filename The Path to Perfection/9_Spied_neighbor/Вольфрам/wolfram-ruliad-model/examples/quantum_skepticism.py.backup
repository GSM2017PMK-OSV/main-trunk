"""Демонстрация скепсиса Вольфрама к квантовым вычислениям."""
from ruliad.quantum import wolfram_skepticism_test


def main():
    print("Проверка тезиса Вольфрама:")
    print("  Квантовый поиск Гровера не даёт полиномиального")
    print("  решения NP-полной задачи.\n")

    results = wolfram_skepticism_test(n_values=[4, 6, 8, 10])
    for n, info in results.items():
        if info.get("solutions", 0) == 0:
            print(f"n={n}: нет решений")
            continue
        print(f"n={n}:")
        print(f"  решений: {info['solutions']} из {info['total']}")
        print(f"  итераций Гровера: {info['grover_iterations']}")
        print(f"  финальная вероятность: {info['final_probability']:.4f}")
        print(f"  классическое ожидание: {info['classical_expected']:.4f}")


if __name__ == "__main__":
    main()
