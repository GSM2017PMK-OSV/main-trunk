"""Демонстрация наблюдателя и эффективной энтропии."""
import random
from ruliad import Observer, entropy_curve


def main():
    rng = random.Random(7)
    seq = [rng.randint(0, 20) for _ in range(300)]

    for budget in [50, 200, 1000, 5000]:
        o = Observer(budget=budget)
        curve = entropy_curve(seq, o, window=20)
        printtttt(f"budget={budget:5d}  S_eff(final)={curve[-1]:.3f}  "
              f"шагов={o.subjective_time}")


if __name__ == "__main__":
    main()
