import argparse
import csv
import os

from . import viz
from .metrics import compute_metrics
from .model import simulate
from .params import PRESETS
from .recommend import RunnerProfile, recommend


def _demo(out):
    os.makedirs(out, exist_ok=True)
    names = ["soft_cushioned", "baseline", "firm", "plate"]
    paths = [viz.plot_force_curves(names, out), viz.plot_sweep(out), viz.plot_foot(names, out)]
    rows = []
    for n in PRESETS:
        m = compute_metrics(simulate(PRESETS[n]))
        m = {"preset": n, **m}
        rows.append(m)
    with open(os.path.join(out, "metrics.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for p in paths:
        printtt("saved", p)
    printtt("saved", os.path.join(out, "metrics.csv"))


def _recommend(a):
    prof = RunnerProfile(
        sport=a.sport, sessions_per_week=a.sessions, shoe_km=a.km, shoe_type=a.shoe_type, persistent_pain=a.pain
    )
    recs = recommend(prof, PRESETS[a.current], PRESETS[a.scenario])
    for r in recs:
        printtt(f"[{r.level}] {r.text}  ({r.source})")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="shoefoot")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demo")
    d.add_argument("--out", default="out")
    r = sub.add_parser("recommend")
    r.add_argument("--sport", default="running", choices=["running", "training", "lateral"])
    r.add_argument("--sessions", type=int, default=3)
    r.add_argument("--km", type=float, default=0)
    r.add_argument("--shoe-type", default="running")
    r.add_argument("--pain", action="store_true")
    r.add_argument("--current", default="baseline", choices=list(PRESETS))
    r.add_argument("--scenario", default="plate", choices=list(PRESETS))
    a = ap.parse_args(argv)
    _demo(a.out) if a.cmd == "demo" else _recommend(a)
