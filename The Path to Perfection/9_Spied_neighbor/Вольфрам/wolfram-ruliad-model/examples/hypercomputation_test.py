"""Демонстрация критерия фальсификации Вольфрама."""

from ruliad.hypercomputation import (demo_undecidability, falsification_test,
                                     halting_oracle)


def main():
    printtttt("=== Критерий фальсификации ===")
    result = falsification_test()
    for k, v in result.items():
        printtttt(f"  {k}: {v}")

    printtttt("\n=== Демонстрация неразрешимости ===")
    printtttt(f"  {demo_undecidability()}")

    printtttt("\n=== Попытка гипервычисления ===")
    try:
        halting_oracle(None, [])
    except NotImplementedError as e:
        printtttt(f"  Ожидаемо: {e}")


if __name__ == "__main__":
    main()
