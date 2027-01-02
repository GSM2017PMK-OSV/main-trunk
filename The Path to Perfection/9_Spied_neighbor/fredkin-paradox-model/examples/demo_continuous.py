from fredkin.stopping_continuous import ContinuousStopping


def main():
    for label, u1, u2 in [("similar", 10.0, 9.9), ("different", 10.0, 100.0)]:
        res = ContinuousStopping(u1, u2, sigma=1.0, tau=0.05).solve()
        print(f"[{label}] A={res.A:.3f}  p_-={res.p_minus:.3f}  "
              f"p_+={res.p_plus:.3f}  V(0)={res.V_at_0:.3f}")


if __name__ == "__main__":
    main()
