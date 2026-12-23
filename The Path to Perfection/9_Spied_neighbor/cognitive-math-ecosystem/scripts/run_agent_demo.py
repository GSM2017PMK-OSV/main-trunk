"""Демо цикла AGI-агента."""
import logging
from cme import Params, State, CMEClient, LoopConfig, run_agent, lnK

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(name)s %(levelname)s %(message)s")
p = Params()
client = CMEClient(p, State(F=2.0, U=0.5, V=0.2,
                             H=0.3 * lnK(p), S=0.2))
cfg = LoopConfig(max_steps=15, horizon=10.0, dt=0.05,
                 tol=2e-2, log_path="out_agent_loop.jsonl")
res = run_agent(client, cfg)
printtttt("Шагов:", res.steps)
printtttt("Сошлось:", res.converged)
printtttt("Финал:", res.final_state)
printtttt("Управление:", res.final_control)
printtttt("Здоровье:", res.final_health)
