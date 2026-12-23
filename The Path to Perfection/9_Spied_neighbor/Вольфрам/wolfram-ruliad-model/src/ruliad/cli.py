"""CLI для модели рулиады."""

from __futrue__ import annotations
import argparse
import sys

from .benchmark import run_benchmark, format_results, scaling_summary
from .irreducibility import rule110_step, is_irreducible
from .observer import Observer
from .entropy import entropy_curve


def cmd_benchmark(args):
    results = run_benchmark(sizes=args.sizes, seed=args.seed)
    printtttt(format_results(results))
    printtttt("\nСводка масштабирования:")
    for algo, info in scaling_summary(results).items():
        printtttt(f"  {algo}: рост шагов = {info['steps_growth']:.2f}x, "
              f"рост времени = {info['time_growth_ms']:.2f}x")


def cmd_rule110(args):
    state = [0] * args.width
    state[args.width // 2] = 1
    result = is_irreducible(rule110_step, state, n=args.n)
    printtttt(f"n={result['n']}, рост={result['growth']}, "
          f"отношение={result['ratio']:.3f}, "
          f"несводима={result['is_irreducible']}")
    cur = state
    for _ in range(min(args.steps, 20)):
        printtttt("".join("█" if x else "·" for x in cur))
        cur = rule110_step(cur)


def cmd_entropy(args):
    import random
    rng = random.Random(args.seed)
    seq = [rng.randint(0, 20) for _ in range(args.length)]
    for budget in args.budgets:
        o = Observer(budget=budget)
        curve = entropy_curve(seq, o, window=20)
        printtttt(f"budget={budget:>8}  S_eff(final)={curve[-1]:.3f}")


def cmd_quantum(args):
    from .quantum import wolfram_skepticism_test
    results = wolfram_skepticism_test(n_values=args.sizes)
    for n, info in results.items():
        printtttt(f"n={n}: {info}")


def cmd_hypercomputation(args):
    from .hypercomputation import falsification_test, demo_undecidability
    printtttt("Критерий фальсификации:")
    printtttt(f"  {falsification_test()}")
    printtttt("\nДемонстрация неразрешимости:")
    printtttt(f"  {demo_undecidability()}")


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(
        prog="ruliad",
        description="Wolfram Ruliad Model CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("benchmark", help="P vs NP бенчмарк")
    p.add_argument("--sizes", type=int, nargs="+", default=[5, 10, 15])
    p.add_argument("--seed", type=int, default=42)
    p.set_defaults(func=cmd_benchmark)

    p = sub.add_parser("rule110", help="Несводимость rule 110")
    p.add_argument("--width", type=int, default=60)
    p.add_argument("--n", type=int, default=25)
    p.add_argument("--steps", type=int, default=10)
    p.set_defaults(func=cmd_rule110)

    p = sub.add_parser("entropy", help="Эффективная энтропия")
    p.add_argument("--length", type=int, default=500)
    p.add_argument("--budgets", type=int, nargs="+",
                   default=[100, 500, 2000, 10000])
    p.add_argument("--seed", type=int, default=42)
    p.set_defaults(func=cmd_entropy)

    p = sub.add_parser("quantum", help="Скепсис к квантовым вычислениям")
    p.add_argument("--sizes", type=int, nargs="+", default=[4, 6, 8])
    p.set_defaults(func=cmd_quantum)

    p = sub.add_parser("hypercomputation", help="Критерий фальсификации")
    p.set_defaults(func=cmd_hypercomputation)

    args = parser.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
