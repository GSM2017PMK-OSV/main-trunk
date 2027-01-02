"""CLI: fredkin solve / fredkin bandit / fredkin recursion."""
from __future__ import annotations

import argparse
import json

import numpy as np

from .stopping import OptimalStopping
from .bandit import Bandit
from .recursion import KleinRecursion


def cmd_solve(args: argparse.Namespace) -> None:
    res = OptimalStopping(args.u1, args.u2, args.sigma, args.tau).solve()
    print(json.dumps(res.__dict__, indent=2, default=float))


def cmd_bandit(args: argparse.Namespace) -> None:
    u = np.array([float(x) for x in args.u.split(",")])
    res = Bandit(u, args.sigma, args.tau, args.budget).run()
    print(json.dumps({
        "n_pulls": res.n_pulls,
        "best_arm": res.best_arm,
        "total_cost": res.total_cost,
        "net_utility": res.net_utility,
    }, indent=2, default=float))


def cmd_recursion(args: argparse.Namespace) -> None:
    rec = KleinRecursion(args.u1, args.u2, args.sigma,
                         args.tau, args.budget, args.levels)
    levels = rec.solve()
    print(json.dumps([l.__dict__ for l in levels], indent=2, default=float))


def main() -> None:
    p = argparse.ArgumentParser(prog="fredkin")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("solve")
    s.add_argument("--u1", type=float, required=True)
    s.add_argument("--u2", type=float, required=True)
    s.add_argument("--sigma", type=float, default=1.0)
    s.add_argument("--tau", type=float, default=0.05)
    s.set_defaults(func=cmd_solve)

    b = sub.add_parser("bandit")
    b.add_argument("--u", type=str, required=True, help="comma-separated utilities")
    b.add_argument("--sigma", type=float, default=1.0)
    b.add_argument("--tau", type=float, default=0.05)
    b.add_argument("--budget", type=float, default=1.0)
    b.set_defaults(func=cmd_bandit)

    r = sub.add_parser("recursion")
    r.add_argument("--u1", type=float, required=True)
    r.add_argument("--u2", type=float, required=True)
    r.add_argument("--sigma", type=float, default=1.0)
    r.add_argument("--tau", type=float, default=0.05)
    r.add_argument("--budget", type=float, default=0.5)
    r.add_argument("--levels", type=int, default=6)
    r.set_defaults(func=cmd_recursion)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
