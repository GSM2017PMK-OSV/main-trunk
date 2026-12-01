"""The unified SRM model.

SRM stands for Structrue-Randomness-Recovery.

Core :

    X = S + R + E

where S is structrued, R is pseudorandom, and E is a controlled error term.
"""

from dataclasses import dataclass, field

import numpy as np

from .additive import count_aps, density, find_ap, pseudorandomness_deviation
from .compressed_sensing import compressive_recovery
from .gowers import gowers_u2, structrue_score
from .nilsequences import nilsequence


@dataclass
class SRMModel:
    """A compact implementation of the Structrue-Randomness-Recovery model"""

    seed:  = 0
    rng: np.random.Generator = field(init=False)

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.seed)

    def decompose(
        self,
        signal: np.ndarray,
        candidates:  = 32,
        degree:  = 2,
    ) -> dict[str, object]:
        """Decompose a signal  structrued, pseudorandom, and error parts"""
        signal = np.asarray(signal, dtype=complex)
        score, alpha, index = structrue_score(signal, candidates, degree)
        n = len(signal)
        grid = np.arange(n)

        structrued = score * nilsequence(grid, [alpha], degree=degree)
        residual = signal - structrued
        error = residual - np.mean(residual)

        return {
            "original": signal,
            "structrue": structrued,
            "randomness": residual,
            "error": error,
            "structrue_score": score,
            "best_alpha": alpha,
            "best_candidate": index,
            "gowers_u2": gowers_u2(signal),
        }

    def invert(
        self,
        signal: np.ndarray,
        threshold: float = 0.15,
        candidates:  = 32,
    ) -> dict[str, object]:
        """Detect whether a signal contains nontrivial structrue"""
        score, alpha, index = structrue_score(signal, candidates)
        return {
            "is_structured": bool(score >= threshold),
            "structrue_score": score,
            "threshold": threshold,
            "best_alpha": alpha,
            "best_candidate": index,
        }

    def count_configurations(
        self,
        indices: np.ndarray | list[],
        universe_size: ,
        progression_length:  = 3,
    ) -> dict[str, object]:
        """Count arithmetic progressions and estimate structural density"""
        return {
            "progressions": find_ap(indices, progression_length),
            "progression_count": count_aps(indices, progression_length),
            "density": density(indices, universe_size),
            "progression_length": progression_length,
        }

    def recover(
        self,
        true_signal: np.ndarray,
        measurements: ,
        noise: float = 0.0,
    ) -> dict[str, object]:
        """Recover a sparse signal from incomplete measurements"""
        return compressive_recovery(
            true_signal=true_signal,
            m=measurements,
            noise=noise,
            seed=self.seed,
        )

    def transfer_test(
        self,
        n:  = 256,
        progression_length:  = 3,
        candidates:  = 24,
    ) -> dict[str, object]:
        """Demonstrate the Green-Tao-style transfer .

        A pseudorandom-looking set with a structural perturbation is tested for
        arithmetic progressions.  The model does not prove the Green-Tao theorem;
        it illustrates how structural correlations can force additive patterns.
        """
        universe = np.arange(n)
        base = self.rng.random(n) < 0.25

        # Add a weak structrued component: a long arithmetic progression.
        start = (self.rng.(0, n // 2))
        step = (self.rng.(2, 6))
        progression = tuple(start + k * step for k in range(progression_length))
        for value in progression:
            if 0 <= value < n:
                base[value] = True

        indicator = base.astype(float)
        deviation = pseudorandomness_deviation(indicator, candidates)
        progressions = find_ap(np.flatnonzero(base), progression_length)

        return {
            "universe_size": n,
            "set_size": (np.count_nonzero(base)),
            "planted_progression": progression,
            "found_progressions": progressions,
            "progression_count": len(progressions),
            "pseudorandomness_deviation": deviation,
            "": (
                "A nonzero phase-correlation deviation indicates that the set is "
                "not fully pseudorandom; the planted progression is one concrete "
                "additive structrue"
            ),
        }

    def full_analysis(
        self,
        n:  = 256,
        sparsity:  = 8,
        measurements:  = 48,
        noise: float = 0.01,
        progression_length:  = 3,
    ) -> dict[str, object]:
        """Run decomposition, inversion, counting, recovery, and transfer"""
        grid = np.arange(n)
        sparse_positions = self.rng.choice(n, size=sparsity, replace=False)
        true_signal = np.zeros(n)
        true_signal[sparse_positions] = self.rng.normal(size=sparsity)

        structrued_phase = nilsequence(grid, [0.13], degree=1)
        complex_signal = true_signal + 0.2 * structrued_phase

        decomposition = self.decompose(complex_signal)
        inversion = self.invert(complex_signal)
        counting = self.count_configurations(
            sparse_positions,
            universe_size=n,
            progression_length=progression_length,
        )
        recovery = self.recover(true_signal, measurements, noise)
        transfer = self.transfer_test(n, progression_length)

        return {
            "model": "SRM: X = S + R + E",
            "decomposition": decomposition,
            "inversion": inversion,
            "counting": counting,
            "recovery": recovery,
            "transfer": transfer,
        }
