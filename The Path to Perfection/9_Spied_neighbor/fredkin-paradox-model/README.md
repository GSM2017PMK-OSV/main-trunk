markdown
# Fredkin Paradox — Formal Model v0.2

Полная математическая модель парадокса Фредкина:
- дискретная optimal stopping (уравнение Беллмана + пороги),
- непрерывное время (диффузия + free-boundary BVP),
- N-альтернативный UCB bandit,
- регресс Кляйна с внешним бюджетом,
- CLI, визуализация, тесты, CI, бенчмарки.

## Идея
- Полезности `u(a_i)`, наблюдения `X_i(t) = u(a_i) + sigma*eps`.
- Цена времени `tau > 0` (полезность / ед. времени).
- Критерий: `J(s) = E[u(a_hat)] - tau*E[T_s]`.
- Решение: два порога `p_-`, `p_+` (smooth fit).
- Парадокс: `G(delta)/C(delta) -> 0` при `delta -> 0`.
- Регресс Кляйна: иерархия `V_0 ⊃ V_1 ⊃ ...` сходится только с бюджетом `B`.

## Установка
```bash
make install
```

Команды

```bash
make test      # pytest
make lint      # ruff
make type      # mypy
make demo      # все демо
make bench     # бенчмарки
```

CLI

```bash
fredkin solve --u1 10 --u2 9.9 --tau 0.05
fredkin bandit --u 10,9.9,9.8 --tau 0.05 --budget 2
fredkin recursion --u1 10 --u2 9.9 --tau 0.05 --budget 0.5
```

Документация

· docs/MATH.md — математика.
· docs/API.md — API.
· docs/AI_AGENTS.md — для ИИ-агентов.
· docs/FAQ.md — частые вопросы.
· AGENTS.md — для кодовых агентов.
