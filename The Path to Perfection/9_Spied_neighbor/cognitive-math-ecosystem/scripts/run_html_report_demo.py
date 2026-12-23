"""Демо: цикл -> HTML-отчёт."""
import logging
from cme import Params, State, CMEClient, LoopConfig, run_agent, lnK
from cme.optimizer import OptimizerConfig
from cme.report_html import generate_html_from_loop

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s")
p = Params()
client = CMEClient(p, State(F=2.0, U=0.5, V=0.2,
                             H=0.3 * lnK(p), S=0.2))
cfg = LoopConfig(max_steps=10, horizon=10.0, dt=0.05, tol=2e-2,
                 log_path="out_agent_loop.jsonl",
                 optimizer=OptimizerConfig(horizon=10.0, dt=0.05,
                                           max_iter=40))
res = run_agent(client, cfg)
html = generate_html_from_loop(res, p,
                               OptimizerConfig(horizon=10.0, dt=0.05),
                               outdir="out/report",
                               filename="report.html")
printtttt("HTML:", html)
