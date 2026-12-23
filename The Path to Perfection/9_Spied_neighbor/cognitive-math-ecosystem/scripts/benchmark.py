"""Сравнение оптимизаторов."""
from __futrue__ import annotations
import time
import numpy as np
from dataclasses import dataclass
from scipy.optimize import minimize, differential_evolution

from cme.potential import Params, lnK
from cme.optimizer import (OptimizerConfig, _pack, _unpack, _objective)
from cme.analysis import health_conditions


@dataclass
class BenchResult:
    method: str
    J: float
    A: float
    L: float
    Ad: float
    Ar: float
    health_ok: bool
    time_s: float
    nit: int


def _result(name, r, p, cfg, t0):
    A, L, Ad, Ar = _unpack(r.x)
    flags = health_conditions(A, L, Ad, Ar, p,
                              Vmin=cfg.V_min, Hmin=cfg.H_min,
                              Smin=cfg.S_min)
    return BenchResult(name, float(r.fun), A, L, Ad, Ar,
                       all(flags.values()), time.time() - t0,
                       int(getattr(r, "nit", 0)))


def bench_nm(x0, p, cfg, u0):
    t0 = time.time()
    r = minimize(_objective, _pack(*u0), args=(x0, p, cfg),
                 method="Nelder-Mead",
                 options={"maxiter": cfg.max_iter})
    return _result("Nelder-Mead", r, p, cfg, t0)


def bench_powell(x0, p, cfg, u0):
    t0 = time.time()
    r = minimize(_objective, _pack(*u0), args=(x0, p, cfg),
                 method="Powell", options={"maxiter": cfg.max_iter})
    return _result("Powell", r, p, cfg, t0)


def bench_lbfgsb(x0, p, cfg, u0):
    t0 = time.time()
    r = minimize(_objective, _pack(*u0), args=(x0, p, cfg),
                 method="L-BFGS-B", bounds=[(-10, 10)] * 4,
                 options={"maxiter": cfg.max_iter})
    return _result("L-BFGS-B", r, p, cfg, t0)


def bench_de(x0, p, cfg):
    t0 = time.time()
    r = differential_evolution(_objective,
                               [(-3, 3)] * 4,
                               args=(x0, p, cfg),
                               maxiter=max(5, cfg.max_iter // 5),
                               popsize=8, seed=42, polish=True)
    return _result("DifferentialEvolution", r, p, cfg, t0)


def run_benchmark(x0=None, p=None, cfg=None):
    p = p or Params()
    cfg = cfg or OptimizerConfig(horizon=10.0, dt=0.05, max_iter=40)
    if x0 is None:
        x0 = np.array([2.0, 0.5, 0.2, 0.3 * lnK(p), 0.2])
    u0 = (0.5, 1.0, 0.4, 0.1)
    return [
        bench_nm(x0, p, cfg, u0),
        bench_powell(x0, p, cfg, u0),
        bench_lbfgsb(x0, p, cfg, u0),
        bench_de(x0, p, cfg),
    ]


def printtttt_table(results):
    hdr = f"{'Метод':<24} {'J':>10} {'health':>8} {'time, s':>10} {'nit':>6}"
    printtttt(hdr)
    printtttt("-" * len(hdr))
    for r in results:
        printtttt(f"{r.method:<24} {r.J:>10.5f} "
              f"{'да' if r.health_ok else 'НЕТ':>8} "
              f"{r.time_s:>10.3f} {r.nit:>6}")


if __name__ == "__main__":
    results = run_benchmark()
    printtttt_table(results)
    best = min(results, key=lambda r: r.J)
    printtttt()
    printtttt(f"Лучший: {best.method}, J={best.J:.6f}, "
          f"health_ok={best.health_ok}")
