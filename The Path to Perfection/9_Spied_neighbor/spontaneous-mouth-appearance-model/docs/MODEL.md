# Модель SMAM

## Архитектура
birth ──► transport ──► stochastic ──► acoustics ──► neuro
│          │              │              │             │
▼          ▼              ▼              ▼             ▼
quantum   geometry       thermal       information     game
│                                                │
└──────────────► integrate ◄────────── epidemiology
▲
│
observation

## Уровни и уравнения

См. [EQUATIONS.md](EQUATIONS.md).

## Масштабы времени

τ_тунн ~ 1e-40 с ≪ τ_D ~ 1e-20 с ≪ τ_акуст ~ 1e-4 с ≪ τ_терм ~ 1e-1 с ≪ τ_нейр ~ 1e-1 с ≪ τ_мотор ~ 2e-1 с

Ключевое неравенство: `τ_нейр + τ_мотор > τ_акуст` — «не успели».
