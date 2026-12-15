"""Wolfram Ruliad Model — executable formalization."""

from .hypergraph import Hypergraph
from .rewrite import RewriteRule, MultiwaySystem
from .irreducibility import kolmogorov_estimate, is_irreducible
from .observer import Observer
from .entropy import effective_entropy, entropy_curve
from .rulia import Ruliad
from .np_model import empirical_p_vs_np
from .quantum import (
    QuantumState, uniform_superposition, grover_iteration,
    grover_search, wolfram_skepticism_test,
)
from .hypercomputation import (
    TuringMachine, halting_oracle, falsification_test,
)
from .benchmark import (
    BenchmarkResult, deterministic_sat, nondeterministic_sat,
    grover_sat, run_benchmark, format_results, scaling_summary,
)
from .constants import (
    PLANCK_LENGTH, PLANCK_TIME, C,
    DEFAULT_BUDGET, SMALL_BUDGET, LARGE_BUDGET,
    IRREDUCIBILITY_THRESHOLD, MAX_MULTIWAY_STATES,
)
from .accelerated import (
    rule110_numpy, run_rule110_batch, is_irreducible_numpy,
    benchmark_speed, CYTHON_AVAILABLE,
)
from .verification import (
    verify_causal_invariance_z3, verify_hypergraph_invariants,
    verify_observer_consistency, verify_entropy_monotonic,
    verify_sympy_p_vs_np_demo, verify_all,
    Z3_AVAILABLE, SYMPY_AVAILABLE,
)
from .gpu_bench import (
    GPU_AVAILABLE, benchmark_gpu_vs_cpu, gpu_info,
)

__all__ = [
    "Hypergraph", "RewriteRule", "MultiwaySystem",
    "kolmogorov_estimate", "is_irreducible",
    "Observer", "effective_entropy", "entropy_curve",
    "Ruliad", "empirical_p_vs_np",
    "QuantumState", "uniform_superposition", "grover_iteration",
    "grover_search", "wolfram_skepticism_test",
    "TuringMachine", "halting_oracle", "falsification_test",
    "BenchmarkResult", "deterministic_sat", "nondeterministic_sat",
    "grover_sat", "run_benchmark", "format_results", "scaling_summary",
    "PLANCK_LENGTH", "PLANCK_TIME", "C",
    "DEFAULT_BUDGET", "SMALL_BUDGET", "LARGE_BUDGET",
    "IRREDUCIBILITY_THRESHOLD", "MAX_MULTIWAY_STATES",
    "rule110_numpy", "run_rule110_batch", "is_irreducible_numpy",
    "benchmark_speed", "CYTHON_AVAILABLE",
    "verify_causal_invariance_z3", "verify_hypergraph_invariants",
    "verify_observer_consistency", "verify_entropy_monotonic",
    "verify_sympy_p_vs_np_demo", "verify_all",
    "Z3_AVAILABLE", "SYMPY_AVAILABLE",
    "GPU_AVAILABLE", "benchmark_gpu_vs_cpu", "gpu_info",
]
