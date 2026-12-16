"""PDF-отчёт через matplotlib PdfPages."""
from __future__ import annotations
import os
from datetime import datetime
from typing import Any
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.table import Table

from .potential import Params
from .model import simulate, const_control
from .analysis import equilibrium, health_conditions, lyapunov_trace
from .optimizer import OptimizerConfig
from .report import _breakdown_J


def _text_page(pdf: PdfPages, title: str, lines: list[str]) -> None:
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.text(0.08, 0.96, title, fontsize=16, weight="bold")
    y = 0.92
    for ln in lines:
        fig.text(0.08, y, ln, fontsize=10, family="monospace")
        y -= 0.022
        if y < 0.05:
            break
    pdf.savefig(fig)
    plt.close(fig)


def _table_page(pdf: PdfPages, title: str,
                rows: list[tuple[str, str]]) -> None:
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.text(0.08, 0.96, title, fontsize=14, weight="bold")
    ax = fig.add_axes([0.08, 0.55, 0.84, 0.35])
    ax.axis("off")
    tbl = Table(ax, bbox=[0, 0, 1, 1])
    h = 1 / (len(rows) + 1)
    tbl.add_cell(0, 0, 0.5, h, text="Параметр", loc="center",
                 facecolor="#eaeaea")
    tbl.add_cell(0, 1, 0.5, h, text="Значение", loc="center",
                 facecolor="#eaeaea")
    for i, (k, v) in enumerate(rows, start=1):
        tbl.add_cell(i, 0, 0.5, h, text=str(k), loc="left")
        tbl.add_cell(i, 1, 0.5, h, text=str(v), loc="left")
    ax.add_table(tbl)
    pdf.savefig(fig)
    plt.close(fig)


def generate_pdf_report(x0: np.ndarray,
                        u: tuple[float, float, float, float],
                        p: Params, cfg: OptimizerConfig,
                        history: list[dict] | None = None,
                        outdir: str = "out/report",
                        filename: str = "report.pdf") -> str:
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, filename)

    A, L, Ad, Ar = u
    ctrl = const_control(A, L, Ad, Ar)
    t, xs, pots = simulate(x0, cfg.horizon, cfg.dt, ctrl, p)
    eq = equilibrium(A, L, Ad, Ar, p)
    flags = health_conditions(A, L, Ad, Ar, p,
                              Vmin=cfg.V_min, Hmin=cfg.H_min, Smin=cfg.S_min)
    ly = lyapunov_trace(t, pots)
    breakdown = _breakdown_J(x0, u, p, cfg)

    with PdfPages(path) as pdf:
        _text_page(pdf, "Отчёт CME", [
            f"Дата: {datetime.now():%Y-%m-%d %H:%M:%S}",
            "",
            "Управление:",
            f"  A  = {A:.4f}",
            f"  L  = {L:.4f}",
            f"  Ad = {Ad:.4f}",
            f"  Ar = {Ar:.4f}",
            "",
            "Равновесие:",
            *[f"  {k} = {v:.4f}" for k, v in eq.items()],
        ])
        _table_page(pdf, "Флаги здоровья",
                    [(k, "да" if v else "НЕТ") for k, v in flags.items()])
        _table_page(pdf, "Ляпунов", [
            ("V(0)", f"{ly['V_start']:.4f}"),
            ("V(T)", f"{ly['V_end']:.4f}"),
            ("Падение", f"{ly['V_drop']:.4f}"),
            ("Макс. рост", f"{ly['max_increase']:.3e}"),
            ("Монотонно", "да" if ly["monotone"] else "НЕТ"),
        ])
        total = sum(breakdown.values())
        rows = [(k, f"{v:.6f}") for k, v in breakdown.items()]
        rows.append(("Итого", f"{total:.6f}"))
        _table_page(pdf, "Разложение J(u)", rows)

        fig, axes = plt.subplots(2, 2, figsize=(11.69, 8.27))
        for j, lab in enumerate(["F", "U", "V", "H", "S"]):
            axes[0, 0].plot(t, xs[:, j], label=lab)
        axes[0, 0].legend(fontsize=7)
        axes[0, 0].grid(alpha=0.3)
        axes[0, 0].set_title("Траектории")
        axes[0, 1].plot(xs[:, 0], xs[:, 1])
        axes[0, 1].scatter(xs[0, 0], xs[0, 1], color="green")
        axes[0, 1].scatter(xs[-1, 0], xs[-1, 1], color="red")
        axes[0, 1].set_xlabel("F")
        axes[0, 1].set_ylabel("U")
        axes[0, 1].set_title("Фаза (F, U)")
        axes[0, 1].grid(alpha=0.3)
        axes[1, 0].plot(t, xs[:, 0] - xs[:, 1], color="purple")
        axes[1, 0].set_title("Разрыв F - U")
        axes[1, 0].grid(alpha=0.3)
        axes[1, 1].plot(t, pots, color="black")
        axes[1, 1].set_title("Потенциал V(X)")
        axes[1, 1].grid(alpha=0.3)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        if history:
            lines = [f"Всего записей: {len(history)}", ""]
            for i, rec in enumerate(history[:60]):
                ev = rec.get("event", rec.get("step", "?"))
                uu = rec.get("u") or rec.get("u_proposed") or "-"
                hok = rec.get("invariants_ok")
                if hok is None and "obs" in rec:
                    hok = all(rec["obs"].get("health", {}).values())
                if hok is None and "obs_after" in rec:
                    hok = all(rec["obs_after"].get("health", {}).values())
                lines.append(f"{i:3d} | {str(ev):8s} | {str(uu):20s} | {hok}")
            _text_page(pdf, "История шагов", lines)

    return path


def generate_pdf_from_loop(result: Any, p: Params,
                           cfg: OptimizerConfig | None = None,
                           outdir: str = "out/report",
                           filename: str = "report.pdf") -> str:
    cfg = cfg or OptimizerConfig()
    st = result.final_state
    x0 = np.array([st["F"], st["U"], st["V"], st["H"], st["S"]])
    u = tuple(result.final_control)
    history = result.history if hasattr(result, "history") else None
    return generate_pdf_report(x0, u, p, cfg, history=history,
                               outdir=outdir, filename=filename)
