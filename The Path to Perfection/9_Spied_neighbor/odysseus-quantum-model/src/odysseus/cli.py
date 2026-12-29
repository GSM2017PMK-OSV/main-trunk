"""CLI for Odysseus models: 6/7, 5/9, 4/11, general k/n."""

import argparse
import json
import sys

from .basis import Axiom, AXIOM_DESCRIPTIONS
from .order import ODYSSEUS_ORDER, rank
from .interpretations import ALL_INTERPRETATIONS
from .model import OdysseusModel
from .model9 import OdysseusModel9
from .model11 import OdysseusModel11
from .theorems import verify_all_theorems
from .compare import compare_as_dicts


def cmd_list(args):
    if args.model == "7":
        for i, a in enumerate(ODYSSEUS_ORDER):
            info = AXIOM_DESCRIPTIONS[a]
            print(f"{i+1}. {a.value} | {info.name} | {info.empirical_status}")
    else:
        from .basis9 import ODYSSEUS_ORDER9, AXIOM9_DESCRIPTIONS
        from .basis11 import ODYSSEUS_ORDER11, AXIOM11_DESCRIPTIONS
        if args.model == "9":
            order, desc = ODYSSEUS_ORDER9, AXIOM9_DESCRIPTIONS
        else:
            order, desc = ODYSSEUS_ORDER11, AXIOM11_DESCRIPTIONS
        for i, a in enumerate(order):
            name, d, status = desc[a]
            print(f"{i+1}. {a.value} | {name} | {status}")


def cmd_select(args):
    if args.model == "7":
        from .basis import Axiom
        m = OdysseusModel()
        r = m.select([Axiom(c.upper()) for c in args.reject] if args.reject else [])
        print(json.dumps({
            "model": "6 of 7",
            "interpretation": r.interpretation.name,
            "rejected": r.interpretation.rejected.value,
            "automatic": r.is_automatic,
        }, indent=2))
    elif args.model == "9":
        from .basis9 import Axiom9
        m = OdysseusModel9()
        r = m.select([Axiom9(c.upper()) for c in args.reject] if args.reject else [])
        print(json.dumps({
            "model": "5 of 9",
            "rejected": sorted(a.value for a in r.rejected),
            "accepted": sorted(a.value for a in r.accepted),
            "class": r.class_label,
        }, indent=2))
    else:
        from .basis11 import Axiom11
        m = OdysseusModel11()
        r = m.select([Axiom11(c.upper()) for c in args.reject] if args.reject else [])
        print(json.dumps({
            "model": "4 of 11",
            "rejected": sorted(a.value for a in r.rejected),
            "accepted": sorted(a.value for a in r.accepted),
            "class": r.class_label,
        }, indent=2))


def cmd_compare(args):
    print(json.dumps(compare_as_dicts(), indent=2, ensure_ascii=False))


def cmd_theorems(args):
    reports = verify_all_theorems()
    for r in reports:
        mark = "✓" if r.passed else "✗"
        print(f"{mark} {r.name}: {r.detail}")
    sys.exit(0 if all(r.passed for r in reports) else 1)


def main():
    p = argparse.ArgumentParser(prog="odysseus")
    sub = p.add_subparsers(dest="cmd", required=True)

    pl = sub.add_parser("list")
    pl.add_argument("--model", choices=["7", "9", "11"], default="7")
    pl.set_defaults(func=cmd_list)

    ps = sub.add_parser("select")
    ps.add_argument("--model", choices=["7", "9", "11"], default="7")
    ps.add_argument("--reject", "-r", nargs="*", default=[])
    ps.set_defaults(func=cmd_select)

    pc = sub.add_parser("compare")
    pc.set_defaults(func=cmd_compare)

    pt = sub.add_parser("theorems")
    pt.set_defaults(func=cmd_theorems)

    args = p.parse_args()
    args.func(args)
