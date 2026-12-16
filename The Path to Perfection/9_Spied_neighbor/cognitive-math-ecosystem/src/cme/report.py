"""Генерация Markdown-отчёта по результатам цикла AGI-агента."""
from __future__ import annotations
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .potential import Params, lnK
from .model import simulate, const_control
from .analysis import equilibrium, health_conditions, lyapunov_trace
from .optimizer import OptimizerConfig


def _ensure(dirpath: str) -> None:
    os.makedirs(dirpath, exist_ok=True)


def _breakdown_J(x0: np.ndarray, u: tuple[float, float, float, float],
                 p: Params, cfg: OptimizerConfig) -> dict[str, float]:
    A, L, Ad, Ar = u
    ctrl = const_control(A, L, Ad, Ar)
    t, xs, pots = simulate(x0, cfg.horizon, cfg.dt, ctrl, p)
    x_end = xs[-1]
    eq = equilibrium(A, L, Ad, Ar, p)
    target = np.array([eq["F"], eq["U"], eq["V"], eq["H"], eq["S"]])
    Hmin = cfg.H_min if cfg.H_min is not None else 0.5 * lnK(p)
    return {
        "state_error": float(np.sum((x_end - target) ** 2)),
        "penalty_V": float(cfg.w_V * max(0.0, cfg.V_min - eq["V"]) ** 2),
        "penalty_H": float(cfg.w_H * max(0.0, Hmin - eq["H"]) ** 2),
        "penalty_S": float(cfg.w_S * max(0.0, cfg.S_min - eq["S"]) ** 2),
        "penalty_A": float(cfg.w_A * A ** 2),
        "penalty_L": float(cfg.w_L * (1.0 - L) ** 2),
    }


def _plot_report_figures(x0: np.ndarray, u: tuple[float, float, float, float],
                         p: Params, cfg: OptimizerConfig,
                         outdir: str) -> dict[str, str]:
    A, L, Ad, Ar = u
    ctrl = const_control(A, L, Ad, Ar)
    t, xs, pots = simulate(x0, cfg.horizon, cfg.dt, ctrl, p)
    paths: dict[str, str] = {}

    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    for j, lab in enumerate(["F", "U", "V", "H", "S"]):
        axes[0].plot(t, xs[:, j], label=lab)
    axes[0].legend(loc="best", fontsize=8)
    axes[0].grid(alpha=0.3)
    axes[0].set_ylabel("состояние")
    axes[0].set_title("Траектории градиентного потока")
    axes[1].plot(t, pots, color="black")
    axes[1].set_xlabel("t")
    axes[1].set_ylabel("V(X)")
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    p1 = os.path.join(outdir, "report_trajectories.png")
    fig.savefig(p1, dpi=140)
    plt.close(fig)
    paths["trajectories"] = p1

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(xs[:, 0], xs[:, 1], lw=2)
    ax.scatter(xs[0, 0], xs[0, 1], color="green", label="старт")
    ax.scatter(xs[-1, 0], xs[-1, 1], color="red", label="финиш")
    ax.set_xlabel("F")
    ax.set_ylabel("U")
    ax.legend()
    ax.grid(alpha=0.3)
    ax.set_title("Фазовый портрет (F, U)")
    fig.tight_layout()
    p2 = os.path.join(outdir, "report_phase.png")
    fig.savefig(p2, dpi=140)
    plt.close(fig)
    paths["phase"] = p2

    D = xs[:, 0] - xs[:, 1]
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(t, D, color="purple")
    ax.set_xlabel("t")
    ax.set_ylabel("D = F - U")
    ax.set_title("Разрыв фронтир–понимание")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    p3 = os.path.join(outdir, "report_gap.png")
    fig.savefig(p3, dpi=140)
    plt.close(fig)
    paths["gap"] = p3

    return paths


def generate_report(x0: np.ndarray, u: tuple[float, float, float, float],
                    p: Params, cfg: OptimizerConfig,
                    history: list[dict] | None = None,
                    outdir: str = "out/report") -> str:
    _ensure(outdir)
    A, L, Ad, Ar = u
    ctrl = const_control(A, L, Ad, Ar)
    t, xs, pots = simulate(x0, cfg.horizon, cfg.dt, ctrl, p)
    eq = equilibrium(A, L, Ad, Ar, p)
    flags = health_conditions(A, L, Ad, Ar, p,
                              Vmin=cfg.V_min, Hmin=cfg.H_min, Smin=cfg.S_min)
    ly = lyapunov_trace(t, pots)
    breakdown = _breakdown_J(x0, u, p, cfg)
    figs = _plot_report_figures(x0, u, p, cfg, outdir)

    lines: list[str] = []
    lines.append("# Отчёт CME\n")
    lines.append("## Управление\n")
    lines.append(f"- A = {A:.4f}")
    lines.append(f"- L = {L:.4f}")
    lines.append(f"- Ad = {Ad:.4f}")
    lines.append(f"- Ar = {Ar:.4f}\n")

    lines.append("## Равновесие X*(u)\n")
    lines.append("| Переменная | Значение |")
    lines.append("|---|---|")
    for k, v in eq.items():
        lines.append(f"| {k} | {v:.4f} |")
    lines.append("")

    lines.append("## Флаги здоровья\n")
    lines.append("| Флаг | Значение |")
    lines.append("|---|---|")
    for k, v in flags.items():
        lines.append(f"| {k} | {'да' if v else 'НЕТ'} |")
    lines.append("")

    lines.append("## Ляпунов\n")
    lines.append(f"- V(0) = {ly['V_start']:.4f}")
    lines.append(f"- V(T) = {ly['V_end']:.4f}")
    lines.append(f"- Падение = {ly['V_drop']:.4f}")
    lines.append(f"- Макс. рост = {ly['max_increase']:.3e}")
    lines.append(f"- Монотонно = {ly['monotone']}\n")

    lines.append("## Разложение J(u)\n")
    lines.append("| Компонента | Значение |")
    lines.append("|---|---|")
    for k, v in breakdown.items():
        lines.append(f"| {k} | {v:.6f} |")
    lines.append(f"| **Итого** | **{sum(breakdown.values()):.6f}** |\n")

    lines.append("## Графики\n")
    lines.append(f"![Траектории]({os.path.relpath(figs['trajectories'], outdir)})")
    lines.append(f"![Фазовый портрет]({os.path.relpath(figs['phase'], outdir)})")
    lines.append(f"![Разрыв]({os.path.relpath(figs['gap'], outdir)})\n")

    if history:
        lines.append("## История шагов\n")
        lines.append(f"Всего записей: {len(history)}\n")
        lines.append("| # | Событие | u | health_ok |")
        lines.append("|---|---|---|---|")
        for i, rec in enumerate(history):
            ev = rec.get("event", rec.get("step", "?"))
            uu = rec.get("u") or rec.get("u_proposed") or "-"
            hok = rec.get("invariants_ok")
            if hok is None and "obs" in rec:
                hok = all(rec["obs"].get("health", {}).values())
            if hok is None and "obs_after" in rec:
                hok = all(rec["obs_after"].get("health", {}).values())
            lines.append(f"| {i} | {ev} | {uu} | {hok} |")
        lines.append("")

    md_path = os.path.join(outdir, "report.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return md_path


def generate_report_from_loop(result, p: Params,
                              cfg: OptimizerConfig | None = None,
                              outdir: str = "out/report") -> str:
    cfg = cfg or OptimizerConfig()
    st = result.final_state
    x0 = np.array([st["F"], st["U"], st["V"], st["H"], st["S"]])
    u = tuple(result.final_control)
    history = result.history if hasattr(result, "history") else None
    return generate_report(x0, u, p, cfg, history=history, outdir=outdir)
