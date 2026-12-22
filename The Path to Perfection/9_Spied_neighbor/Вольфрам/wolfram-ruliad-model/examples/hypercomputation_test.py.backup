"""Демонстрация критерия фальсификации Вольфрама."""
from ruliad.hypercomputation import (
    falsification_test, demo_undecidability, halting_oracle,
)


def main():
    print("=== Критерий фальсификации ===")
    result = falsification_test()
    for k, v in result.items():
        print(f"  {k}: {v}")

    print("\n=== Демонстрация неразрешимости ===")
    print(f"  {demo_undecidability()}")

    print("\n=== Попытка гипервычисления ===")
    try:
        halting_oracle(None, [])
    except NotImplementedError as e:
        print(f"  Ожидаемо: {e}")


if __name__ == "__main__":
    main()
