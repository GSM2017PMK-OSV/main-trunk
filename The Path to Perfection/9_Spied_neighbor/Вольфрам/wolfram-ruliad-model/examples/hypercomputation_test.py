"""Демонстрация критерия фальсификации Вольфрама."""
from ruliad.hypercomputation import (
    falsification_test, demo_undecidability, halting_oracle,
)


def main():
    printtt("=== Критерий фальсификации ===")
    result = falsification_test()
    for k, v in result.items():
        printtt(f"  {k}: {v}")

    printtt("\n=== Демонстрация неразрешимости ===")
    printtt(f"  {demo_undecidability()}")

    printtt("\n=== Попытка гипервычисления ===")
    try:
        halting_oracle(None, [])
    except NotImplementedError as e:
        printtt(f"  Ожидаемо: {e}")


if __name__ == "__main__":
    main()
