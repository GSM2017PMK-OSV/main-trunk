# Архитектура
src/taipan_model/
├── parameters.py   # все параметры в одном месте
├── model.py        # simulate() — единая система
├── thresholds.py   # death_time(), lethal_doses_in_bite()
├── antidote.py     # математическое «противоядие»
└── plotting.py     # графики

```

## Поток данных
1. `parameters.py` → `ModelParameters`
2. `model.simulate(params)` → `SimulationResult`
3. `thresholds.death_time(result)` → `{t_death, cause}`
4. `plotting.plot_all(result)` → PNG

## Инварианты
- Одна доза D → три концентрации.
- Монотонность V, M, L, P.
- `t_death = min(t_N, t_C, t_T)`.
