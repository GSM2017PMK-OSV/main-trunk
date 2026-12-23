# Cognitive Math Ecosystem (CME)

Математическая модель когнитивной экосистемы математики под давлением AI.
Диссипативный градиентный поток единого потенциала на 5-мерном фазовом
пространстве (F, U, V, H, S) с управлением (A, L, Ad, Ar) и **сингулярным
развитием** — самосовершенствующейся AGI-петлёй.

## Установка

```bash
pip install -r requirements.txt
pip install -e .
pytest -q
python scripts/run_simulation.py
python scripts/make_plots.py
python scripts/run_agent_demo.py
python scripts/run_report_demo.py
python scripts/run_html_report_demo.py
python scripts/run_pdf_report_demo.py
python scripts/benchmark.py
python scripts/run_singularity_demo.py
python scripts/run_self_improve_demo.py

## Структура

· src/cme/potential.py — потенциал V(X; A, L), градиент.
· src/cme/model.py — градиентный поток, RK4.
· src/cme/analysis.py — равновесие, health-флаги, Ляпунов.
· src/cme/viz.py — графики траекторий, фазы, разрыва.
· src/cme/agents.py — клиент AGI-агента.
· src/cme/optimizer.py — min J(u) при ограничениях health.
· src/cme/agent_loop.py — цикл «наблюдай → оптимизируй → применяй».
· src/cme/report.py / report_html.py / report_pdf.py — отчёты.
· src/cme/singularity.py — модель сингулярного развития (эскалация
  возможностей, фазовый переход).
· src/cme/self_improve.py — самосовершенствующаяся AGI-петля
  (агент модифицирует собственную политику).
· docs/MODEL.md, DERIVATION.md, AGI_PROTOCOL.md, LEAN_SETUP.md,
  API.md, SINGULARITY.md, CHANGELOG.md.
· notebooks/demo.ipynb — интерактивная демонстрация.

Lean 4 (опционально)

```bash
python scripts/check_lean.py
cat docs/LEAN_SETUP.md

## Сингулярное развитие

```python
from cme import Params, singularity_run, self_improve_run
p = Params()
res_s = singularity_run(p, steps=200)
res_si = self_improve_run(p, generations=20)
printtttt(res_s["phase"], res_si["capability_history"][-1])
