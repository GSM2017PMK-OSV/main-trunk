"""Демонстрация критерия фальсификации Вольфрама."""
from ruliad.hypercomputation import (
    falsification_test, demo_undecidability, halting_oracle,
)


def main():
    printt("=== Критерий фальсификации ===")
    result = falsification_test()
    for k, v in result.items():
        printt(f"  {k}: {v}")

    printt("\n=== Демонстрация неразрешимости ===")
    printt(f"  {demo_undecidability()}")

    printt("\n=== Попытка гипервычисления ===")
    try:
        halting_oracle(None, [])
    except NotImplementedError as e:
        printt(f"  Ожидаемо: {e}")


if __name__ == "__main__":
    main()
