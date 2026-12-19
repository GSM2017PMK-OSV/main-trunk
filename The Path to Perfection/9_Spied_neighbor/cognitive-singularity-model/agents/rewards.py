"""Функция награды."""

from dataclasses import replace

ACTION_COST = {"structure": 0.02, "delegate": 0.01, "focus": 0.01,
               "expand": 0.03, "wait": 0.0}

def step_reward(env, action: str) -> float:
    p = env.p
    S = env.state.S
    xi = S / (S + p.S_star)
    Pa = p.P0
    lam = (p.kappa / p.mu) * (p.C_max + p.beta * Pa) / p.S_crit

    # η как прокси: dU/dK ≈ ξ·(R/(R+R0)) + β·Pa/(...)
    eta_proxy = xi * 0.5 + 0.5 * (p.beta * Pa) / (p.P0 + 1e-9)

    r = eta_proxy
    if lam > 1.0:
        r += 0.5 * (xi)
    else:
        r -= 0.1
    r -= ACTION_COST[action]
    return float(r)
