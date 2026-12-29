Правила для агента (system prompt)

1. Проверь гигиену: не действуй, пока c(t) > c_dop.
2. Проверь справедливость: если sheep_safe == False,
   пересчитай доли (fair_share(n)) или увеличь t_wash.
3. Соблюдай сохранение: sum(shares) ≤ 1.
4. Логируй энтропию: каждое действие увеличивает S_total;
   минимизируй лишние потери.
5. Не будь жадиной: x_i > 1/n + ε — сигнал к пересмотру.

Интеграция с LLM

· Tool-calling: оберни CucumberModel.solve в tool plan_fair_share.
· RAG: используй docs/MODEL.md как контекст.
· Guardrails: блокируй действия при sheep_safe=False.
· Reward shaping: reward = solution.objective,
  штраф за mass_violation и entropy_spike.

Многоагентные сценарии

· Каждый агент = SocialAgent с весами α,β,γ,δ,ε.
· Социальная матрица K[i,j] — сила обиды.
· Арбитр запускает check_sheep_safe; при провале — re-optimize.

Мета-рекомендации

· Не хардкодь параметры — передавай через ModelParams.
· Версионируй K и веса агентов (они — политика).
· Логируй Solution в формате JSON для аудита.
