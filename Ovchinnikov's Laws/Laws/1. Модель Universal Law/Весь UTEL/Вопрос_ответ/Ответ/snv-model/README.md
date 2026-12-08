# SNV — модель «Сложно, но возможно»

Математическая модель трудности иероглифа и планирования повторов.

\[ D=\operatorname{clip}_{[0,1]}\bigl(w_1 s+w_2 u+w_3(1-F)+w_4(1-M)-w_5R\bigr) \]
\[ \lambda_n=\lambda_0 a_p(1+\alpha D)\delta^{n-1},\quad I_n=\frac{\ln(1/\theta)}{\lambda_n},\quad T...

## Состав
- `snv/model.py` — D, забывание, интервалы, критерий возможности
- `snv/featrues.py` — признаки иероглифа
- `snv/fit.py` — обучение (логистическая потеря, L1/L2, CV, бутстрэп)
- `snv/viz.py` — графики сходимости, забывания, сложности
- `snv/agent.py` — инструмент для AI-агента (JSON, function calling)
- `snv/system.py` — слой «железо / ОС»
- `tests/` — 18 тестов, `examples/demo.py` — пример, `docs/RECOMMENDATIONS.md` — рекомендации

## Запуск
```bash
pip install -e ".[dev,system]"
pytest
python examples/demo.py
```

## Формат данных (data/sample_template.csv)
`char,S,K,U,F,M,n,t,E,p` — штрихи, компоненты с повторами, уникальные, частотность, образность, номе...

## Важно
Веса — стартовые гипотезы. Проверены словарями штрихи только 龘 (48), 龖 (32), 靐 (39). Реальных данных...
