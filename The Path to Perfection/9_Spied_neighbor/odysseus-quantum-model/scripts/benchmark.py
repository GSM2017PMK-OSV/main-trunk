"""Benchmark: verify model invariants over random candidate sets."""

import itertools
import random
from odysseus.model import OdysseusModel
from odysseus.basis import Axiom, BASIS


def main():
    m = OdysseusModel()
    n_iter = 10_000
    rng = random.Random(42)

    ok_count = 0
    for _ in range(n_iter):
        k = rng.randint(0, 7)
        cands = rng.sample(list(BASIS), k)
        r = m.select(cands)
        if r.is_minimal == (k <= 1):
            ok_count += 1

    print(f"Invariant checked on {n_iter} random cases: "
          f"{ok_count}/{n_iter} passed")

    # Bijection check
    bijection = {i.rejected for i in m.interpretations}
    assert bijection == set(BASIS)
    print("Bijection basis <-> interpretations: OK")


if __name__ == "__main__":
    main()
