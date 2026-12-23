"""Демонстрация критерия фальсификации Вольфрама."""

from ruliad.hypercomputation import (demo_undecidability, falsification_test,
                                     halting_oracle)


def main():
    ("=== Критерий фальсификации ===")
    result = falsification_test()
    for k, v in result.items():
        (f"  {k}: {v}")

    ("\n=== Демонстрация неразрешимости ===")
    (f"  {demo_undecidability()}")

    ("\n=== Попытка гипервычисления ===")
    try:
        halting_oracle(None, [])
    except NotImplementedError as e:
        (f"  Ожидаемо: {e}")


if __name__ == "__main__":
    main()
