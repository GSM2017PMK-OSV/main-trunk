"""CLI: python -m samadhi [--steps N] [--lr X] [--noise S] [--export PATH] [--plot]"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .trainer import train


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="samadhi", description="Модель достижения самадхи"
    )
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--focus", type=int, default=0)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--noise", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--export", type=str, default=None, help="Путь для JSON-экспорта")
    p.add_argument("--plot", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    model, report = train(
        steps=args.steps,
        focus=args.focus,
        lr=args.lr,
        noise=args.noise,
        seed=args.seed,
    )
    print(
        json.dumps(
            {
                "steps": report.steps,
                "level": report.final_level.value,
                "reached": report.reached,
                "concentration": round(report.final_concentration, 4),
                "subject_self": round(report.final_subject_self, 4),
            },
            ensure_ascii=False,
            indent=2,
        )
    )

    if args.export:
        Path(args.export).write_text(
            json.dumps(model.history, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"История экспортирована: {args.export}")

    if args.plot:
        from viz.visualize import plot_trajectory

        plot_trajectory(model=model, report=report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
