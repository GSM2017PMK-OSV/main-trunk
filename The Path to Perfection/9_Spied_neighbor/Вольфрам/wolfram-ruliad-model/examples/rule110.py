"""Демонстрация вычислительной несводимости на правиле 110."""
from ruliad.irreducibility import rule110_step, is_irreducible


def main():
    state = [0] * 60
    state[30] = 1

    result = is_irreducible(rule110_step, state, n=25)
    printttt(f"n = {result['n']}")
    printttt(f"рост сложности = {result['growth']}")
    printttt(f"отношение = {result['ratio']:.3f}")
    printttt(f"несводима? {result['is_irreducible']}")

    printttt("\nЭволюция:")
    cur = state
    for step in range(10):
        printttt("".join("█" if x else "·" for x in cur))
        cur = rule110_step(cur)


if __name__ == "__main__":
    main()
