"""Ядро: оператор блицкрига B = M ∘ Q^ε ∘ U_f ∘ H^⊗n."""
import numpy as np
from ..config import ModelConfig, DEFAULT_CONFIG
from .operators import hadamard, qft, oracle, measure
from .noise import p_success, p_total, t_required

class BlitzkriegModel:
    def __init__(self, cfg: ModelConfig = DEFAULT_CONFIG):
        self.cfg = cfg

    def run(self, f, n: int | None = None, eps: int = 0,
            shots: int = 1, seed: int | None = None) -> dict:
        """Полный проход B."""
        cfg = self.cfg
        n = n or cfg.n
        if seed is not None:
            np.random.seed(seed)

        # 1. разведка
        psi = np.zeros(2**n, dtype=complex); psi[0] = 1.0
        psi = hadamard(n) @ psi
        # 2. удар (оракул на доп. регистре — упрощённо фаза)
        phases = np.array([(-1) ** f(x) for x in range(2**n)])
        psi = phases * psi
        # 3. прицел
        if eps == 1:
            psi = qft(n) @ psi
        # 4. кулак
        outcomes = measure(psi, shots=shots)
        return {"state": psi, "outcomes": outcomes, "eps": eps, "n": n}

    def success_probability(self, p0: float, g: int) -> float:
        p = p_success(p0, self.cfg.n, g, self.cfg.q, self.cfg.gamma)
        T = t_required(p, self.cfg.eta)
        return p_total(p, T)

    def cost(self, eps: int, T: int = 1) -> float:
        return self.cfg.cost_shor(T) if eps == 1 else self.cfg.cost_dj()
