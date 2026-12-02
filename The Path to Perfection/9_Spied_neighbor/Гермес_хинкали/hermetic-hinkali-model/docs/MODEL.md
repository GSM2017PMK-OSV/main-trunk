# Модель

## Состояние
S = (psi, x, lambda, omega, p, Phi, m)

## 7 принципов
1. Ментализм: Q1 = <psi|Q|psi>
2. Соответствие: lambda_i(s*x) = lambda_i(x)
3. Вибрация: omega = alpha/r * sqrt(sigma/(rho*h))
4. Полярность: p = tanh(beta*(w-w0))
5. Ритм: x'' + 2*zeta*omega0*x' + omega0^2*x = F(t)
6. Причина-следствие: x(t+dt) = Phi_dt(x(t))
7. Пол: ||x_t|| ~ ||x_f||

## Карма
theta_{n+1} = theta_n - eta * grad L
V(s) = E[sum gamma^t r_t]

## Оптимизация
x* = argmax Q(x), Q = sum w_i Q_i
