# Вывод условий устойчивости CME

## 1. Система
z * dX/dt = -grad V(X), X = (F, U, V, H, S).

## 2. Равновесие
dV/dF = a(F-U)+b(F-phi)=0; dV/dU = -a(F-U)=0 -> F=U=phi(A).
dV/dV = -kL(1-V)+rho A V=0 -> V* = kL/(kL+rho A).
dV/dH = -lam A(lnK-H)+s(H-Ht)=0 -> H* = Ht(A).
dV/dS = m(S-psi)=0 -> S* = psi(A).

## 3. Гессиан
Блок (F,U): [[a+b, -a],[-a, a]], спектр {a, a+2b} > 0.
Блок V: kL+rho A > 0.
Блок H: lam A+s > 0.
Блок S: m > 0.
Гессиан строго положительно определён => глобальный минимум.

## 4. Устойчивость
Линеаризация: z d(delta)/dt = -H_V delta.
Спектр: mu_i = -lambda_i(H_V)/z < 0 => асимптотическая устойчивость.

## 5. Глобально (Ляпунов + Ла-Салль)
V >= 0, V(X*) = 0, dV/dt = -(1/z)||grad V||^2 <= 0.
{dV/dt = 0} = {X*}. По Ла-Саллю X(t) -> X*.

## 6. Условия здоровья
V* >= V_min  <=> kL >= rho A V_min/(1-V_min).
H* >= H_min  <=> s >= lam A lnK H_min/(lnK-H_min).
S* >= S_min  <=> psi(A) >= S_min.
Монотонность: alpha>gamma, rho A<kL, lam A<s, mu<eta.

## 7. Разрыв D = F - U
dD/dt = -(b/z)(F-phi(A)). При F<phi(A): разрыв растёт.

## 8. Гомогенизация
H* = lnK s/(s+lam A lnK); dH*/dA = -lnK^2 s lam/(s+lam A lnK)^2 < 0.
