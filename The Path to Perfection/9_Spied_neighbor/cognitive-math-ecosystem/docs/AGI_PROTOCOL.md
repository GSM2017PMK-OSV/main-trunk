# Протокол AGI-агента

## Задача
min_u J(u), u = (A, L, Ad, Ar) in U_adm = {A>=0, L in [0,1], Ad, Ar >= 0}.
J(u) = ||X(T; u) - X*(u)||^2_W + штрафы за нарушение health
     + w_A A^2 + w_L (1-L)^2.

## Ограничения
I1. V(X(t)) не возрастает.
I2. health(u) = True на каждом шаге.
I3. u in U_adm.
I4. При H < H_min: увеличить L или уменьшить A.

## Наблюдения
state, equilibrium, health, lyapunov, potential.

## Действия
AgentAction(A, L, Ad, Ar, horizon, dt).

## Цикл
observe -> optimize -> apply -> check invariants -> (rollback | continue).

## Гарантия
При I1–I4 и условиях (16): X(t) -> X*(u*) (Ла-Салль).
