# Сингулярное развитие (self-improving loop)

## Идея
Контур симулирует «сингулярное» самоулучшение популяции AI/AGI-агентов.
Каждый агент — это:

- `theta` — управление u = (A, L, Ad, Ar) в лог-координатах;
- `capacity` — накопленная компетенция (растёт по поколениям);
- `J` — значение целевой функции при этом управлении;
- `fitness` — приспособленность = 1/(1+J) * health_bonus.

## Генетический оператор

1. Оценка `fitness` для каждого индивидуума через `_eval`:
   - J(u) из `optimizer._objective`;
   - health-флаги из `analysis.health_conditions`;
   - fitness = 1/(1+J) * (1 если здоров, иначе 0.25).
2. Сортировка по fitness.
3. Элиты (elite_size) копируются и «растут»: capacity += 0.1.
4. Потомки: crossover + mutation с масштабом, пропорциональным
   capacity родителя.
5. Замена популяции.
6. Остановка: fitness >= 1 - fitness_target или generations.

## Рост компетенции

capacity передаётся в `_mutate` как множитель шума:
    noise ~ N(0, scale * capacity)
Чем выше capacity, тем шире исследование пространства управления —
это формализует «сингулярный» рост: агент с большей компетенцией
пробует более смелые мутации.

## Гарантии

- Элитизм сохраняет лучшего агента (по fitness).
- Штраф за нарушение health (0.25) отсекает опасные режимы.
- Логирование в JSONL: generation, best_J, best_fitness, best_u,
  best_health_ok, mean_J, mean_fitness, best_capacity.

## Пример

```python
from cme import Params, State, CMEClient, lnK
from cme.singularity import SingularityConfig, run_singularity

p = Params()
client = CMEClient(p, State(F=2.0, U=0.5, V=0.2, H=0.3*lnK(p), S=0.2))
cfg = SingularityConfig(generations=8, population=6, log_path="sing.jsonl")
res = run_singularity(client, cfg)
