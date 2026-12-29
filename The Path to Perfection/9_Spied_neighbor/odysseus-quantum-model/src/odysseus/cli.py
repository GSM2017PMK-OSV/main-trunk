"""CLI for the Odysseus Quantum Model."""

import argparse
import json
import sys

from .basis import Axiom, BASIS, AXIOM_DESCRIPTIONS
from .order import ODYSSEUS_ORDER, rank
from .interpretations import ALL_INTERPRETATIONS
from .model import OdysseusModel
from .theorems import verify_all_theorems


def cmd_list(args):
    print("Axioms (Odysseus order):")
    for i, a in enumerate(ODYSSEUS_ORDER):
        info = AXIOM_DESCRIPTIONS[a]
        print(f"  {i+1}. {a.value:1s} | {info.name:20s} | {info.empirical_status}")
    print("\nInterpretations:")
    for interp in ALL_INTERPRETATIONS:
        print(f"  - {interp.name:25s} rejects {interp.rejected.value} "
              f"| {interp.physical_status}")


def cmd_select(args):
    m = OdysseusModel()
    candidates = [Axiom(c.upper()) for c in args.reject] if args.reject else []
    result = m.select(candidates)
    out = {
        "interpretation": result.interpretation.name,
        "rejected": result.interpretation.rejected.value,
        "rank": result.rank,
        "automatic": result.is_automatic,
        "minimal": result.is_minimal,
        "reason": result.reason,
    }
    print(json.dumps(out, indent=2, ensure_ascii=False))


def cmd_two(args):
    m = OdysseusModel()
    a, b = Axiom(args.a.upper()), Axiom(args.b.upper())
    result = m.select_two(a, b)
    out = {
        "forbidden": result.forbidden,
        "reason": result.reason,
    }
    print(json.dumps(out, indent=2, ensure_ascii=False))
    sys.exit(0 if result.forbidden else 1)


def cmd_theorems(args):
    reports = verify_all_theorems()
    for r in reports:
        mark = "✓" if r.passed else "✗"
        print(f"{mark} {r.name}: {r.detail}")
    sys.exit(0 if all(r.passed for r in reports) else 1)


def cmd_info(args):
    info = AXIOM_DESCRIPTIONS[Axiom(args.axiom.upper())]
    print(json.dumps({
        "axiom": info.axiom.value,
        "name": info.name,
        "description": info.description,
        "empirical_status": info.empirical_status,
        "rank": rank(info.axiom),
    }, indent=2, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(
        prog="odysseus",
        description="Odysseus Quantum Model CLI (6 of 7)",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_list = sub.add_parser("list", help="List axioms and interpretations")
    p_list.set_defaults(func=cmd_list)

    p_sel = sub.add_parser("select", help="Select interpretation")
    p_sel.add_argument("--reject", "-r", nargs="*", default=[],
                       help="Candidate axioms to reject (e.g. R U)")
    p_sel.set_defaults(func=cmd_select)

    p_two = sub.add_parser("two", help="Check two-rejection forbiddance")
    p_two.add_argument("a", help="First axiom")
    p_two.add_argument("b", help="Second axiom")
    p_two.set_defaults(func=cmd_two)

    p_th = sub.add_parser("theorems", help="Verify all theorems")
    p_th.set_defaults(func=cmd_theorems)

    p_info = sub.add_parser("info", help="Show axiom info")
    p_info.add_argument("axiom", help="Axiom letter (R,L,F,M,S,C,U)")
    p_info.set_defaults(func=cmd_info)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
