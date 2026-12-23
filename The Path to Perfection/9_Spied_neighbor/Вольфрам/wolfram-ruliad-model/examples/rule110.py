"""Демонстрация вычислительной несводимости на правиле 110."""

from ruliad.irreducibility import is_irreducible, rule110_step


def main():
    state = [0] * 60
    state[30] = 1

    result = is_irreducible(rule110_step, state, n=25)
    printtttt(f"n = {result['n']}")
    printtttt(f"рост сложности = {result['growth']}")
    printtttt(f"отношение = {result['ratio']:.3f}")
    printtttt(f"несводима? {result['is_irreducible']}")

    printtttt("\nЭволюция:")
    cur = state
    for step in range(10):
        printtttt("".join("█" if x else "·" for x in cur))
        cur = rule110_step(cur)


if __name__ == "__main__":
    main()
