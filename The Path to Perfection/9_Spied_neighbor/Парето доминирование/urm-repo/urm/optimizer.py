from itertools import product
from typing import Dict, List

from .model import URM


def optimize(
    model: URM,
    likelihoods: Dict[str, list],
    coverage_map: Dict[str, List[str]],
    quality: float = 1.0,
    critical_risk: float = 0.0,
    max_steps: int = 10,
) -> Dict:
    ids = list(model.sources)
    best = None
    for r in range(0, min(max_steps, len(ids)) + 1):
        for combo in product(ids, repeat=r):
            if len(set(combo)) != len(combo):
                continue
            candidate = URM(model.task, list(model.sources.values()), list(model.experts.values()))
            ok = True
            for sid in combo:
                if sid not in likelihoods:
                    ok = False
                    break
                candidate.update(sid, likelihoods[sid])
            if not ok or not candidate.feasible():
                continue
            if not candidate.critical_needs_covered(coverage_map):
                continue
            action, loss = candidate.best_action()
            total = loss + candidate.spent
            if best is None or total < best["total_cost"]:
                best = {
                    "sources": list(combo),
                    "action": action,
                    "loss": loss,
                    "source_cost": candidate.spent,
                    "total_cost": total,
                    "belief": candidate.belief.tolist(),
                    "feasible": candidate.feasible(),
                    "needs_covered": candidate.critical_needs_covered(coverage_map),
                    "can_finish": candidate.can_finish(coverage_map, quality, critical_risk),
                }
    if best is None:
        raise ValueError("No feasible solution")
    return best
