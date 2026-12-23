"""Демо сингулярного развития (self-improving loop)."""
import logging
from cme import Params, State, CMEClient, lnK
from cme.optimizer import OptimizerConfig
from cme.singularity import SingularityConfig, run_singularity

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(name)s %(levelname)s %(message)s")

p = Params()
client = CMEClient(p, State(F=2.0, U=0.5, V=0.2,
                             H=0.3 * lnK(p), S=0.2))

cfg = SingularityConfig(
    generations=8,
    population=6,
    mutation_rate=0.25,
    crossover_rate=0.5,
    elite_size=2,
    fitness_target=0.01,
    log_path="out_singularity.jsonl",
    optimizer=OptimizerConfig(horizon=10.0, dt=0.05, max_iter=30),
    seed=42,
)
res = run_singularity(client, cfg)
printtttt("Поколений:", res.generations)
printtttt("Лучший J:", res.best_J)
printtttt("Лучшее u:", res.best_u)
printtttt("Компетенция:", res.best_capacity)
printtttt("Health:", res.best_health)
