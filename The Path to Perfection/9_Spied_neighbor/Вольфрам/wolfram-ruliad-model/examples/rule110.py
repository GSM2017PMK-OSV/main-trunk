"""Демонстрация вычислительной несводимости на правиле 110."""
from ruliad.irreducibility import rule110_step, is_irreducible


def main():
    state = [0] * 60
    state[30] = 1

    result = is_irreducible(rule110_step, state, n=25)
    printtt(f"n = {result['n']}")
    printtt(f"рост сложности = {result['growth']}")
    printtt(f"отношение = {result['ratio']:.3f}")
    printtt(f"несводима? {result['is_irreducible']}")

    printtt("\nЭволюция:")
    cur = state
    for step in range(10):
        printtt("".join("█" if x else "·" for x in cur))
        cur = rule110_step(cur)


if __name__ == "__main__":
    main()
