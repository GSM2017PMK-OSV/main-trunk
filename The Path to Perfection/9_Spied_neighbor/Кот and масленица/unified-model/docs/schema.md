# Схема данных

## Вектор состояния
x = [lambda, mu, S]
- lambda: float, диапазон [0, 20]
- mu: float, диапазон [-10, 10]
- S: float, диапазон [-10, 10]

## Индикаторы
alphas: dict {1..5: 0|1}

## Отчёт
{
  "x": {"lambda": float, "mu": float, "S": float},
  "alphas": {1..5: int},
  "thresholds": {...},
  "widths": {...},
  "consistency": {"1": bool, ...},
  "is_consistent": bool,
  "full_set_consistent": bool
}

## Слои
1. Молекулярная диссоциация: |lambda - lambda_1*| <= eps_1
2. 9D-USTE: |d2S/dlambda2| > kappa_critical AND det(C) < delta_critical
3. Kintsugi: C_r > 0
4. Orch OR: lambda < lambda_4*
5. Диссоциация: Pi_ratio > Pi_ratio*

## Функции-гипотезы
S(λ), det(C(μ)), C_r(ρ_S) — ГИПОТЕЗЫ, не данные из источников.
