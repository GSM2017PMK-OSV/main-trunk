"""Wolfram Ruliad Model — executable formalization."""

from .accelerated import (CYTHON_AVAILABLE, benchmark_speed,
                          is_irreducible_numpy, rule110_numpy,
                          run_rule110_batch)
from .benchmark import (BenchmarkResult, deterministic_sat, format_results,
                        grover_sat, nondeterministic_sat, run_benchmark,
                        scaling_summary)
from .constants import (DEFAULT_BUDGET, IRREDUCIBILITY_THRESHOLD, LARGE_BUDGET,
                        MAX_MULTIWAY_STATES, PLANCK_LENGTH, PLANCK_TIME,
                        SMALL_BUDGET, C)
from .entropy import effective_entropy, entropy_curve
from .gpu_bench import GPU_AVAILABLE, benchmark_gpu_vs_cpu, gpu_info
from .hypercomputation import TuringMachine, falsification_test, halting_oracle
from .hypergraph import Hypergraph
from .irreducibility import is_irreducible, kolmogorov_estimate
from .np_model import empirical_p_vs_np
from .observer import Observer
from .quantum import (QuantumState, grover_iteration, grover_search,
                      uniform_superposition, wolfram_skepticism_test)
from .rewrite import MultiwaySystem, RewriteRule
from .rulia import Ruliad
from .verification import (SYMPY_AVAILABLE, Z3_AVAILABLE, verify_all,
                           verify_causal_invariance_z3,
                           verify_entropy_monotonic,
                           verify_hypergraph_invariants,
                           verify_observer_consistency,
                           verify_sympy_p_vs_np_demo)

__all__ = [
    "Hypergraph",
    "RewriteRule",
    "MultiwaySystem",
    "kolmogorov_estimate",
    "is_irreducible",
    "Observer",
    "effective_entropy",
    "entropy_curve",
    "Ruliad",
    "empirical_p_vs_np",
    "QuantumState",
    "uniform_superposition",
    "grover_iteration",
    "grover_search",
    "wolfram_skepticism_test",
    "TuringMachine",
    "halting_oracle",
    "falsification_test",
    "BenchmarkResult",
    "deterministic_sat",
    "nondeterministic_sat",
    "grover_sat",
    "run_benchmark",
    "format_results",
    "scaling_summary",
    "PLANCK_LENGTH",
    "PLANCK_TIME",
    "C",
    "DEFAULT_BUDGET",
    "SMALL_BUDGET",
    "LARGE_BUDGET",
    "IRREDUCIBILITY_THRESHOLD",
    "MAX_MULTIWAY_STATES",
    "rule110_numpy",
    "run_rule110_batch",
    "is_irreducible_numpy",
    "benchmark_speed",
    "CYTHON_AVAILABLE",
    "verify_causal_invariance_z3",
    "verify_hypergraph_invariants",
    "verify_observer_consistency",
    "verify_entropy_monotonic",
    "verify_sympy_p_vs_np_demo",
    "verify_all",
    "Z3_AVAILABLE",
    "SYMPY_AVAILABLE",
    "GPU_AVAILABLE",
    "benchmark_gpu_vs_cpu",
    "gpu_info",
]
