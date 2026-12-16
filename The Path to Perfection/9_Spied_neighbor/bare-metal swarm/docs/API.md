# API Reference

## `swarm.model`

### `SwarmConfig`
Конфигурация организма. Поля: `n_nodes`, `cluster_size`, `long_link_prob`,
`tokens_per_sec_max`, `gpu_power_w`, `mem_bandwidth_gbps`, `active_params`,
`bytes_per_param`, `byzantine_fraction`, `alpha`, `beta`, `gamma`, `delta`,
`evict_threshold`, `evict_window`, `temp_crit_c`.

### `Node`
Узел роя. Поля: `id`, `tokens_per_sec`, `temp_c`, `errors`, `reputation`,
`alive`, `bank` ("A"|"B"), `fitness_history`.

Методы:
- `memory_bound_tps(cfg) -> float` — теоретический предел по памяти.

### `Swarm`
Организм. Методы:
- `Swarm.create(cfg) -> Swarm` — фабрика.
- `alive_nodes() -> list[Node]`.
- `total_throughput() -> float`.
- `step(dt=1.0, rng=None) -> None` — один такт симуляции.

## `swarm.topo`

- `hierarchical_small_world(n_nodes, cluster_size=16, long_link_prob=0.01, seed=0) -> nx.Graph`
- `diameter_estimate(n_nodes, avg_degree, long_link_prob) -> float`

## `swarm.quorum`

- `bft_quorum(n_nodes) -> int` — `⌊2N/3⌋ + 1`.
- `compromise_probability(n_nodes, p) -> float` — биномиальный хвост.
- `chernoff_bound(n_nodes, p) -> float` — экспоненциальная верхняя граница.

## `swarm.fitness`

- `fitness(node, cfg) -> float`
- `eviction_mask(nodes, cfg) -> list[bool]`
- `auction(bids, reserve_price=0.0) -> (winner_id | None, price)`

## `swarm.genome`

- `Patch(id, code, parents=())` — запись патча.
- `Genome(patches)` — локальный CRDT-набор.
- `merge_genomes(a, b) -> Genome` — полурешёточное слияние.
- `verify_dag(genome) -> bool` — проверка Merkle-DAG.

## `swarm.safety`

- `Invariant(name, predicate)` — инвариант.
- `safety_game_check(swarm, invariants, adversary_actions) -> (safe, violations)`
- `invariant_nonempty`, `invariant_quorum`, `invariant_throughput`

## `swarm.thermodynamics`

- `energy_per_token(gpu_power_w, tokens_per_sec) -> float`
- `jitter_ratio(jitter_bare_ns=50, jitter_os_ns=1e6) -> float`
- `heat_balance(p_total_w, h_area, t_ambient_c=25) -> float`

## `swarm.singularity`

- `CapabilityCurve(n_nodes)` — кривая способности.
- `SingularityTracker(t0, k, tc)` — гиперболический рост `C(t)=k/(tc−t)`.
- `emergence_probability(n_nodes, capability_per_node, synergy) -> float`

## `swarm.verify`

- `verify_patch(old_code, new_code, inputs, expected) -> VerifyResult`
- `VerifyResult(ok, passed, total, failures)`
