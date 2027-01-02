# Математическая модель (полная)

## 1. Дискретное время
- `X_i(t) = u_i + sigma*eps_i(t)`, `eps ~ N(0,1)`.
- `p_t = P(H1 | F_t)`, байесовское обновление через log-L.
- Уравнение Беллмана: `V(p) = max{ p*u1+(1-p)*u2, -tau + E[V(p')|p] }`.
- Решение: пороги `p_-`, `p_+`, smooth fit.
- Квадратура: Гаусс-Эрмит по `x`.

## 2. Непрерывное время
- `dY_t = mu dt + dW_t`, `Y = log L`, `mu = (u1-u2)^2/(2 sigma^2)`.
- BVP: `(1/2)V'' + mu V' - tau = 0` на `(-A, A)`.
- BC: `V(±A) = g(A)`, `V'(±A) = 0` (smooth fit).
- Порог `A*` — максимум `V(0)` по `A`.

## 3. N-альтернативный bandit
- UCB1: `score_i = mean_i + c*sigma*sqrt(2 log t / n_i)`.
- Остановка: `gap = score_(1) - score_(2) < stop_gap` или бюджет.
- Net utility: `u_best - tau * n_pulls`.

## 4. Регресс Кляйна
- `V_0 = max_{s0}{ E[u] - tau E[T] - V_1 }`, ..., `V_K = 0`.
- Сходимость: только при внешнем бюджете `B` (обратная индукция).

## 5. Парадокс
- `G(delta) = delta * P(correct)`, `C(delta) = tau * E[T*(delta)]`.
- `E[T*] ~ (sigma/delta)^2 * log(1/tau)`.
- `G/C ~ delta^3 / (tau sigma^2 log(1/tau)) -> 0` при `delta -> 0`.
