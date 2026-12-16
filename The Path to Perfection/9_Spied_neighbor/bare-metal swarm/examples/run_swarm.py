"""End-to-end example: build swarm, run, print metrics."""

from __future__ import annotations

import numpy as np

from swarm.model import Swarm, SwarmConfig
from swarm.quorum import bft_quorum, compromise_probability, chernoff_bound
from swarm.topo import hierarchical_small_world, diameter_estimate
from swarm.thermodynamics import energy_per_token, jitter_ratio
from swarm.singularity import emergence_probability, SingularityTracker


def main() -> None:
    cfg = SwarmConfig(n_nodes=1000, tokens_per_sec_max=166.0)
    swarm = Swarm.create(cfg)
    rng = np.random.default_rng(42)

    print("=" * 60)
    print("BARE-METAL SWARM ORGANISM")
    print("=" * 60)

    # Topology
    g = hierarchical_small_world(cfg.n_nodes, cfg.cluster_size, cfg.long_link_prob, seed=7)
    print(f"\n[Topology]")
    print(f"  nodes: {g.number_of_nodes()}")
    print(f"  edges: {g.number_of_edges()}")
    print(f"  diameter (est): {diameter_estimate(cfg.n_nodes, 8, cfg.long_link_prob):.2f} hops")

    # Quorum
    q = bft_quorum(cfg.n_nodes)
    p_comp = compromise_probability(cfg.n_nodes, 0.01)
    p_chernoff = chernoff_bound(cfg.n_nodes, 0.01)
    print(f"\n[Quorum]")
    print(f"  BFT quorum: {q}")
    print(f"  P(compromise): {p_comp:.3e}")
    print(f"  Chernoff bound: {p_chernoff:.3e}")

    # Run simulation
    print(f"\n[Simulation]")
    for _ in range(100):
        swarm.step(rng=rng)
    total = swarm.total_throughput()
    print(f"  generations: {swarm.generation}")
    print(f"  total throughput: {total:.1f} tok/s")
    print(f"  per-node avg: {total / cfg.n_nodes:.1f} tok/s")

    # Thermodynamics
    e_tok = energy_per_token(cfg.gpu_power_w, cfg.tokens_per_sec_max)
    j = jitter_ratio()
    print(f"\n[Thermodynamics]")
    print(f"  energy per token: {e_tok:.2f} J")
    print(f"  bare/OS jitter ratio: {j:.0f}x")

    # Singularity
    p_em = emergence_probability(cfg.n_nodes)
    tracker = SingularityTracker(t0=0.0, k=1.0, tc=100.0)
    t_thresh = tracker.reaches_threshold(threshold=1.0)
    print(f"\n[Singularity]")
    print(f"  emergence probability: {p_em:.4f}")
    print(f"  reaches C=1 at t = {t_thresh}")

    print("\nBare metal. No Linux. No OS. No CUDA. Just math.")
    print("=" * 60)


if __name__ == "__main__":
    main()
