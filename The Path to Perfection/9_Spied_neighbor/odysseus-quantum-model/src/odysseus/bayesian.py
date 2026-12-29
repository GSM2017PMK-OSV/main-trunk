"""Bayesian meta-model: interpretations as priors over ontologies."""

import numpy as np
from dataclasses import dataclass

from .interpretations import ALL_INTERPRETATIONS, Interpretation


@dataclass
class Agent:
    name: str
    interpretation: Interpretation
    prior: np.ndarray  # over 7 axioms (which one is "true source of quantumness")

    def posterior(self, likelihood: np.ndarray) -> np.ndarray:
        p = self.prior * likelihood
        return p / p.sum() if p.sum() > 0 else p


def make_uniform_agent(name: str, interp: Interpretation) -> Agent:
    prior = np.ones(7) / 7
    return Agent(name, interp, prior)


def make_committed_agent(name: str, interp: Interpretation) -> Agent:
    prior = np.zeros(7)
    idx = [i for i, a in enumerate(interp.rejected.__class__)
           if a == interp.rejected][0]
    prior[idx] = 1.0
    return Agent(name, interp, prior)


def all_agents() -> list[Agent]:
    return [make_uniform_agent(i.name, i) for i in ALL_INTERPRETATIONS]


def convergence_demo(n_obs: int = 50, seed: int = 0):
    """Show that posteriors converge to same predictive distribution."""
    rng = np.random.default_rng(seed)
    likelihood = rng.dirichlet(np.ones(7), size=n_obs).mean(axis=0)
    agents = all_agents()
    results = []
    for a in agents:
        post = a.posterior(likelihood)
        results.append((a.name, post))
    return results
