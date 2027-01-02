markdown
# API Reference

## `fredkin.stopping.OptimalStopping`
- `OptimalStopping(u1, u2, sigma, tau, p_grid=401, x_grid=41, tol=1e-10)`
- `.solve(n_iter=5000) -> StoppingResult`
- `.analytic_thresholds() -> (p_minus, p_plus)`

## `fredkin.stopping_continuous.ContinuousStopping`
- `ContinuousStopping(u1, u2, sigma, tau)`
- `.solve(A_min=0.05, A_max=5.0, n_scan=60) -> ContinuousResult`

## `fredkin.bandit.Bandit`
- `Bandit(true_u, sigma, tau, budget, ucb_c=1.0)`
- `.run(rng=None, stop_gap=0.01) -> BanditResult`

## `fredkin.recursion.KleinRecursion`
- `KleinRecursion(u1, u2, sigma, tau, budget, max_levels=8)`
- `.solve() -> list[RecursionLevel]`

## `fredkin.recursion.BudgetRecursion`
- `BudgetRecursion(budget, tau)`
- `.max_levels() -> int`
- `.value_with_budget(u_best, u_alt) -> float`

## CLI
```

fredkin solve --u1 10 --u2 9.9 --sigma 1 --tau 0.05
fredkin bandit --u 10,9.9,9.8 --sigma 1 --tau 0.05 --budget 2
fredkin recursion --u1 10 --u2 9.9 --tau 0.05 --budget 0.5 --levels 6
