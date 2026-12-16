"""Автономный HTML-отчёт: всё в одном файле, картинки base64."""
from __future__ import annotations
import base64
import os
from datetime import datetime
from typing import Any
import numpy as np

from .potential import Params, lnK
from .model import simulate, const_control
from .analysis import equilibrium, health_conditions, lyapunov_trace
from .optimizer import OptimizerConfig
from .report import _breakdown_J, _plot_report_figures

_CSS = """
body { font-family: -apple-system, Segoe UI, Roboto, sans-serif;
       max-width: 980px; margin: 2em auto; padding: 0 1em; color: #222; }
h1 { border-bottom: 2px solid #444; padding-bottom: .3em; }
h2 { margin-top: 1.6em; color: #333; }
table { border-collapse: collapse; width: 100%; margin: .8em 0; }
th, td { border: 1px solid #ccc; padding: .4em .7em; text-align: left; }
th { background: #f4f4f4; }
.ok { color: #1a7f37; font-weight: 600; }
.bad { color: #c62828; font-weight: 600; }
img { max-width: 100%; border: 1px solid #ddd; margin: .5em 0; }
code { background: #f4f4f4; padding: .1em .3em; border-radius: 3px; }
.meta { color: #666; font-size: .9em; }
"""


def _b64(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("ascii")


def _img_tag(path: str, alt: str) -> str:
    return f'<img src="data:image/png;base64,{_b64(path)}" alt="{alt}">'


def _table(rows: list[tuple[str, Any]], header: tuple[str, str]) -> str:
    h = f"<tr><th>{header[0]}</th><th>{header[1]}</th></tr>"
    body = "".join(f"<tr><td>{k}</td><td>{v}</td></tr>" for k, v in rows)
    return f"<table>{h}{body}</table>"


def generate_html_report(x0: np.ndarray,
                         u: tuple[float, float, float, float],
                         p: Params, cfg: OptimizerConfig,
                         history: list[dict] | None = None,
                         outdir: str = "out/report",
                         filename: str = "report.html") -> str:
    os.makedirs(outdir, exist_ok=True)
    A, L, Ad, Ar = u
    ctrl = const_control(A, L, Ad, Ar)
    t, xs, pots = simulate(x0, cfg.horizon, cfg.dt, ctrl, p)
    eq = equilibrium(A, L, Ad, Ar, p)
    flags = health_conditions(A, L, Ad, Ar, p,
                              Vmin=cfg.V_min, Hmin=cfg.H_min, Smin=cfg.S_min)
    ly = lyapunov_trace(t, pots)
    breakdown = _breakdown_J(x0, u, p, cfg)
    figs = _plot_report_figures(x0, u, p, cfg, outdir)

    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    parts: list[str] = []
    parts.append("<!DOCTYPE html><html lang='ru'><head>")
    parts.append("<meta charset='utf-8'>")
    parts.append("<title>Отчёт CME</title>")
    parts.append(f"<style>{_CSS}</style></head><body>")
    parts.append("<h1>Отчёт CME</h1>")
    parts.append(f"<p class='meta'>Сгенерировано: {now}</p>")

    parts.append("<h2>Управление</h2>")
    parts.append(_table([
        ("A (мощность AI)", f"{A:.4f}"),
        ("L (охват формализацией)", f"{L:.4f}"),
        ("Ad (диалоговый AI)", f"{Ad:.4f}"),
        ("Ar (рутинный AI)", f"{Ar:.4f}"),
    ], ("Параметр", "Значение")))

    parts.append("<h2>Равновесие X*(u)</h2>")
    parts.append(_table([(k, f"{v:.4f}") for k, v in eq.items()],
                        ("Переменная", "Значение")))

    parts.append("<h2>Флаги здоровья</h2>")
    rows = []
    for k, v in flags.items():
        span = "ok" if v else "bad"
        txt = "да" if v else "НЕТ"
        rows.append((k, f"<span class='{span}'>{txt}</span>"))
    parts.append(_table(rows, ("Флаг", "Значение")))

    parts.append("<h2>Ляпунов</h2>")
    parts.append(_table([
        ("V(0)", f"{ly['V_start']:.4f}"),
        ("V(T)", f"{ly['V_end']:.4f}"),
        ("Падение", f"{ly['V_drop']:.4f}"),
        ("Макс. рост", f"{ly['max_increase']:.3e}"),
        ("Монотонно", "<span class='ok'>да</span>" if ly["monotone"]
                      else "<span class='bad'>НЕТ</span>"),
    ], ("Метрика", "Значение")))

    parts.append("<h2>Разложение J(u)</h2>")
    total = sum(breakdown.values())
    rows = [(k, f"{v:.6f}") for k, v in breakdown.items()]
    rows.append(("<b>Итого</b>", f"<b>{total:.6f}</b>"))
    parts.append(_table(rows, ("Компонента", "Значение")))

    parts.append("<h2>Графики</h2>")
    parts.append(_img_tag(figs["trajectories"], "Траектории"))
    parts.append(_img_tag(figs["phase"], "Фазовый портрет"))
    parts.append(_img_tag(figs["gap"], "Разрыв"))

    if history:
        parts.append("<h2>История шагов</h2>")
        parts.append(f"<p class='meta'>Всего записей: {len(history)}</p>")
        rows2 = []
        for i, rec in enumerate(history):
            ev = rec.get("event", rec.get("step", "?"))
            uu = rec.get("u") or rec.get("u_proposed") or "-"
            hok = rec.get("invariants_ok")
            if hok is None and "obs" in rec:
                hok = all(rec["obs"].get("health", {}).values())
            if hok is None and "obs_after" in rec:
                hok = all(rec["obs_after"].get("health", {}).values())
            hok_html = ("<span class='ok'>да</span>" if hok
                        else "<span class='bad'>НЕТ</span>"
                        if hok is False else "-")
            rows2.append((str(i), f"{ev}", str(uu), hok_html))
        header = ("<tr><th>#</th><th>Событие</th><th>u</th>"
                  "<th>health_ok</th></tr>")
        body = "".join(
            f"<tr><td>{a}</td><td>{b}</td><td>{c}</td><td>{d}</td></tr>"
            for a, b, c, d in rows2
        )
        parts.append(f"<table>{header}{body}</table>")

    parts.append("</body></html>")
    path = os.path.join(outdir, filename)
    with open(path, "w", encoding="utf-8") as f:
        f.write("".join(parts))
    return path


def generate_html_from_loop(result: Any, p: Params,
                            cfg: OptimizerConfig | None = None,
                            outdir: str = "out/report",
                            filename: str = "report.html") -> str:
    cfg = cfg or OptimizerConfig()
    st = result.final_state
    x0 = np.array([st["F"], st["U"], st["V"], st["H"], st["S"]])
    u = tuple(result.final_control)
    history = result.history if hasattr(result, "history") else None
    return generate_html_report(x0, u, p, cfg, history=history,
                                outdir=outdir, filename=filename)
