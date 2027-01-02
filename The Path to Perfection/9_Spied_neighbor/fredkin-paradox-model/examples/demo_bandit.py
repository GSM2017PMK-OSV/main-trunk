import numpy as np

from fredkin.bandit import Bandit


def main():
    u = np.array([10.0, 9.95, 9.9, 9.85])
    res = Bandit(u, sigma=1.0, tau=0.05, budget=2.0).run(
        rng=np.random.default_rng(0)
    )
    print(f"pulls={res.n_pulls}  best={res.best_arm}  "
          f"cost={res.total_cost:.3f}  net={res.net_utility:.3f}")


if __name__ == "__main__":
    main()
