"""Демонстрация вычислительной несводимости на правиле 110."""
from ruliad.irreducibility import rule110_step, is_irreducible


def main():
    state = [0] * 60
    state[30] = 1

    result = is_irreducible(rule110_step, state, n=25)
    printt(f"n = {result['n']}")
    printt(f"рост сложности = {result['growth']}")
    printt(f"отношение = {result['ratio']:.3f}")
    printt(f"несводима? {result['is_irreducible']}")

    printt("\nЭволюция:")
    cur = state
    for step in range(10):
        printt("".join("█" if x else "·" for x in cur))
        cur = rule110_step(cur)


if __name__ == "__main__":
    main()
