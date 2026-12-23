"""End-to-end example: build swarm, run,  metrics."""

import numpy as np
from swarm.model import Swarm, SwarmConfig
from swarm.quorum import bft_quorum, chernoff_bound, compromise_probability
from swarm.singularity import SingularityTracker, emergence_probability
from swarm.thermodynamics import energy_per_token, jitter_ratio
from swarm.topo import diameter_estimate, hierarchical_small_world


def main() -> None:
    cfg = SwarmConfig(n_nodes=1000, tokens_per_sec_max=166.0)
    swarm = Swarm.create(cfg)
    rng = np.random.default_rng(42)

    ("=" * 60)
    ("BARE-METAL SWARM ORGANISM")
    ("=" * 60)

    # Topology
    g = hierarchical_small_world(cfg.n_nodes, cfg.cluster_size, cfg.long_link_prob, seed=7)
    (f"\n[Topology]")
    (f"  nodes: {g.number_of_nodes()}")
    (f"  edges: {g.number_of_edges()}")
    (f"  diameter (est): {diameter_estimate(cfg.n_nodes, 8, cfg.long_link_prob):.2f} hops")

    # Quorum
    q = bft_quorum(cfg.n_nodes)
    p_comp = compromise_probability(cfg.n_nodes, 0.01)
    p_chernoff = chernoff_bound(cfg.n_nodes, 0.01)
    (f"\n[Quorum]")
    (f"  BFT quorum: {q}")
    (f"  P(compromise): {p_comp:.3e}")
    (f"  Chernoff bound: {p_chernoff:.3e}")

    # Run simulation
    (f"\n[Simulation]")
    for _ in range(100):
        swarm.step(rng=rng)
    total = swarm.total_throughput()
    (f"  generations: {swarm.generation}")
    (f"  total throughput: {total:.1f} tok/s")
    (f"  per-node avg: {total / cfg.n_nodes:.1f} tok/s")

    # Thermodynamics
    e_tok = energy_per_token(cfg.gpu_power_w, cfg.tokens_per_sec_max)
    j = jitter_ratio()
    (f"\n[Thermodynamics]")
    (f"  energy per token: {e_tok:.2f} J")
    (f"  bare/OS jitter ratio: {j:.0f}x")

    # Singularity
    p_em = emergence_probability(cfg.n_nodes)
    tracker = SingularityTracker(t0=0.0, k=1.0, tc=100.0)
    t_thresh = tracker.reaches_threshold(threshold=1.0)
    (f"\n[Singularity]")
    (f"  emergence probability: {p_em:.4f}")
    (f"  reaches C=1 at t = {t_thresh}")

    ("\nBare metal. No Linux. No OS. No CUDA. Just math.")
    ("=" * 60)


if __name__ == "__main__":
    main()
