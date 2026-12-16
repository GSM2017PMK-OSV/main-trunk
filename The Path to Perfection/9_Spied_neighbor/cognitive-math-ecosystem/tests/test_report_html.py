import os
import numpy as np
from cme.potential import Params, lnK
from cme.model import State
from cme.agents import CMEClient
from cme.agent_loop import LoopConfig, run
from cme.optimizer import OptimizerConfig
from cme.report_html import generate_html_report, generate_html_from_loop


def _x0(p):
    return np.array([2.0, 0.5, 0.2, 0.3 * lnK(p), 0.2])


def test_html_report_self_contained(tmp_path):
    p = Params()
    cfg = OptimizerConfig(horizon=5.0, dt=0.05)
    path = generate_html_report(_x0(p), (0.5, 1.0, 0.4, 0.1), p, cfg,
                                outdir=str(tmp_path))
    html = open(path, encoding="utf-8").read()
    assert "<!DOCTYPE html>" in html
    assert "data:image/png;base64," in html
    assert "Отчёт CME" in html
    assert "Флаги здоровья" in html


def test_html_report_from_loop(tmp_path):
    p = Params()
    client = CMEClient(p, State(F=2.0, U=0.5, V=0.2,
                                 H=0.3 * lnK(p), S=0.2))
    cfg = LoopConfig(max_steps=3, horizon=5.0, dt=0.05, tol=1e-6)
    res = run(client, cfg)
    path = generate_html_from_loop(res, p,
                                   OptimizerConfig(horizon=5.0, dt=0.05),
                                   outdir=str(tmp_path))
    html = open(path, encoding="utf-8").read()
    assert "История шагов" in html
    assert "data:image/png;base64," in html
