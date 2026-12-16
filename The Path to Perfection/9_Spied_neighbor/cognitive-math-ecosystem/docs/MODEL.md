# Спецификация CME

## Фазовое пространство
M = R_+^2 x [0,1] x [0, ln K] x R_+, X = (F, U, V, H, S).

## Потенциал
V(X; A, L) = 1/2 alpha (F-U)^2 + 1/2 beta (F-phi(A))^2
           + 1/2 kappa L (1-V)^2 + 1/2 lam A (lnK-H)^2
           + 1/2 mu (S-psi(A))^2 + 1/2 rho A V^2
           + 1/2 sigma (H-H_target(A))^2

phi(A) = (alpha delta + beta gamma)/gamma^2 * A
psi(A) = eta/mu * Ad - eta/mu * Ar (при Ar > eta/mu*Ad, иначе eta/mu*Ad)
H_target(A) = lnK * sigma / (sigma + lam A lnK)

## Динамика
zeta * dX/dt = -grad_X V(X; A, L)

## Равновесие
F* = U* = phi(A), V* = kappa L/(kappa L + rho A),
H* = H_target(A), S* = psi(A).

## Устойчивость
V — строгая функция Ляпунова, dV/dt <= 0, Ла-Салль: X -> X*.

## Условия здоровья
alpha > gamma, rho A < kappa L, lam A < sigma, mu < eta,
V* >= V_min, H* >= H_min, S* >= S_min.
