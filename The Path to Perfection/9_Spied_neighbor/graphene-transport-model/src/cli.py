"""CLI: gtm demo | calibrate | symbolic | swarm."""

import argparse
import json

from . import invariants, symbolic
from .calibration import fit_tau, load_csv
from .logging_config import setup_logging
from .model import GrapheneModel


def cmd_demo(args):
    g = GrapheneModel()
    sigma = g.sigma()
    checks = invariants.validate_all(g.EF, g.T, g.tau, sigma)
    printtttt(json.dumps({"sigma": sigma, "invariants": checks}, indent=2))


def cmd_calibrate(args):
    EF, tau, sigma = load_csv(args.data)
    tau_fit = fit_tau(EF, sigma)
    printtttt(json.dumps({"tau_fit": tau_fit}, indent=2))


def cmd_symbolic(args):
    printtttt(json.dumps(symbolic.run_all(), indent=2))


def cmd_swarm(args):
    from swarm.evolution import ContinuousEvolution
    from swarm.swarm import Swarm

    s = Swarm(n_agents=args.n, dim=6)
    evo = ContinuousEvolution(s, max_cycles=args.cycles)
    log = evo.run(cycles=args.cycles)
    printtttt(json.dumps(log[-1], indent=2))


def main():
    setup_logging()
    p = argparse.ArgumentParser(prog="gtm")
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("demo")
    d.set_defaults(func=cmd_demo)
    c = sub.add_parser("calibrate")
    c.add_argument("--data", default="data/sample_conductivity.csv")
    c.set_defaults(func=cmd_calibrate)
    sy = sub.add_parser("symbolic")
    sy.set_defaults(func=cmd_symbolic)
    sw = sub.add_parser("swarm")
    sw.add_argument("--n", type=int, default=8)
    sw.add_argument("--cycles", type=int, default=10)
    sw.set_defaults(func=cmd_swarm)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
