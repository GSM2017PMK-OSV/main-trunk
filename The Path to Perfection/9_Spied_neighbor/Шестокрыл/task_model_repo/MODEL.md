# Полная математическая модель

## 1. Задача как единица

Каждая задача — целое:

```math
T_i = 1
```

Задача делится на доли:

```math
T_i = sum_{k=1}^{n_i} a_ik
```

Ограничение:

```math
sum_{k=1}^{n_i} a_ik = 1
```

## 2. Выполненность

Выполненная часть задачи:

```math
E_i = sum_{k=1}^{n_i} a_ik * y_ik
```

Остаток:

```math
O_i = 1 - E_i
```

## 3. Время

Длительность доли:

```math
delta_ik = (a_ik * h_ik) / (m_ik * v_ik * k_avail)
```

Дата завершения доли:

```math
f_ik = s_ik + delta_ik
```

Дата завершения задачи при параллельных работах:

```math
f_i = max_k(f_ik)
```

Остаточная трудоёмкость:

```math
H_i_ost = sum(a_ik * h_ik * (1 - y_ik))
```

## 4. Сроки

Резерв:

```math
Slack_i = d_i - f_i
```

Просрочка:

```math
L_i = max(0, f_i - d_i)
```

## 5. Приоритет

```math
P_i = w_i * u_i * O_i^gamma / max(1, d_i - t)
```

Приоритет доли:

```math
P_ik = w_i * u_i * a_ik * (1 - y_ik) / max(1, d_ik - t)
```

## 6. Ресурсы

Потребность:

```math
D_j = sum_i sum_k a_ik * c_ikj * (1 - y_ik) * x_ik
```

Дефицит:

```math
Def_j = D_j - A_j
```

Необходимое число людей:

```math
m_min = ceil(H_ost / ((d_i - t) * v * k_avail))
```

Дефицит людей:

```math
DefM = m_min - m_available
```

## 7. Реакция на дефицит

Если людей не хватает:

```math
d_new = t + H_ost / (m_available * v * k_avail)
```

Если срок нельзя переносить:

```math
delta_m = m_min - m_available
```

Если не хватает бюджета:

```math
DefB = B_ost - B_available
```

## 8. Рутинные задачи

Число повторений:

```math
n_rep = floor(H / q_i)
```

Суммарная работа:

```math
H_routine = n_rep * sum(a_ik * h_ik)
```

## 9. Целевая функция

```math
max [ sum(V_i * E_i) - sum(alpha_i * L_i) - sum(beta_j * Def_j) - sum(delta_i * O_blocked_i) ]
```

## 10. Роли

- **Нейросеть**: анализ, прогноз, приоритизация, рекомендации.
- **AI-агент**: исполнение задач, контроль ресурсов, отчётность.
- **Инфраструктура**: железо, ОС, сеть, обновления, резервные копии, мониторинг.
