# gutmetab — gut–metabolic loop model

Educational / exploratory model of a gut–metabolic feedback loop
(fiber → SCFA → barrier → inflammation → cortisol → insulin resistance),
with *Akkermansia muciniphila* as an amplifier, not a root cause.

> **Status legend used in every file**
> - `[DUPLICATE]` — material already produced in the chat session (equations, scenarios, tables).
> - `[NEW]` — added only for this repository (tests, packaging, noise module, recommendations).

**Not medical advice. Parameters are illustrative, not fitted to data.**

## Layout
```
gutmetab/        model, scenarios, cusp normal form, stochastic extension, plots
tests/           pytest suite
examples/        run_all.py (generates figures)
docs/            MODEL.md, ALCHEMY_PATTERNS.md, RECOMMENDATIONS.md
```

## Quick start
```
pip install -r requirements.txt
pytest
python examples/run_all.py     # writes figures to ./figures
```
