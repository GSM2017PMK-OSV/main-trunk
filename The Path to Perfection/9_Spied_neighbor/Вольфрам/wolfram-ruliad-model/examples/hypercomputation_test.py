"""Демонстрация критерия фальсификации Вольфрама."""
from ruliad.hypercomputation import (
    falsification_test, demo_undecidability, halting_oracle,
)


def main():
    printttt("=== Критерий фальсификации ===")
    result = falsification_test()
    for k, v in result.items():
        printttt(f"  {k}: {v}")

    printttt("\n=== Демонстрация неразрешимости ===")
    printttt(f"  {demo_undecidability()}")

    printttt("\n=== Попытка гипервычисления ===")
    try:
        halting_oracle(None, [])
    except NotImplementedError as e:
        printttt(f"  Ожидаемо: {e}")


if __name__ == "__main__":
    main()
