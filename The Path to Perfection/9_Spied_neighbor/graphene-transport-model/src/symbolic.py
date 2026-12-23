"""Символьная проверка ключевых соотношений (SymPy)."""

import sympy as sp


def check_ohm_consistency():
    sigma, E, L = sp.symbols("sigma E L", positive=True)
    J = sigma * E
    P = J * E
    assert sp.simplify(P - sigma * E**2) == 0
    return True


def check_hall_limit():
    sigma0, mu, B = sp.symbols("sigma0 mu B", real=True)
    denom = 1 + (mu * B) ** 2
    sxx = sigma0 / denom
    limit = sp.limit(sxx, B, 0)
    assert sp.simplify(limit - sigma0) == 0
    return True


def check_energy_balance():
    q, E, m, v, tau = sp.symbols("q E m v tau", positive=True)
    lhs = q * E * v
    rhs = m * v**2 / tau
    sol = sp.solve(sp.Eq(lhs, rhs), v)
    assert any(sp.simplify(s - q * E * tau / m) == 0 for s in sol)
    return True


def run_all() -> dict:
    return {
        "ohm": check_ohm_consistency(),
        "hall": check_hall_limit(),
        "energy": check_energy_balance(),
    }
