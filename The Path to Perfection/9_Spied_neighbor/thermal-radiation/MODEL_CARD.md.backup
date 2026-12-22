# Model Card: thermal-radiation

> Человекочитаемая версия машиночитаемой карточки (`model-card.json` / `model-card.yaml`).

## 🪪 Паспорт

| Параметр | Значение |
|---|---|
| Название | `thermal-radiation` |
| Версия | 0.8.0 |
| Лицензия | MIT |
| Язык | Python ≥ 3.10 (+ Rust, Julia, JS, WGSL) |
| Назначение | Тепловое излучение абсолютно чёрного тела |
| Репозиторий | `github.com/your-org/thermal-radiation` |
| DOI | `10.5281/zenodo.REPLACE` |

## 🎯 Миссия

Дать воспроизводимую, тестируемую и расширяемую реализацию теплового
излучения — от классических пределов до квантовой оптики, космологии
и переноса излучения — с единым API, визуализациями, приложениями
и инфраструктурой для AI-агентов.

## 🧱 Архитектура

8 слоёв: core-physics → extensions → data → acceleration → api →
visualization → applications → infrastructure.

(Полная карта модулей — в `model-card.json`, раздел `architecture`.)

## 📊 Ключевые формулы

| Закон | Формула |
|---|---|
| Планк (ν) | B(ν,T) = (2hν³/c²)/(e^{hν/kT} − 1) |
| Планк (λ) | B(λ,T) = (2hc²/λ⁵)/(e^{hc/λkT} − 1) |
| Вин (смещение) | λ_max·T = b ≈ 2.8978×10⁻³ м·К |
| Рэлей—Джинс | B ≈ 2ν²kT/c² |
| Стефан—Больцман | M = σT⁴ |
| Соответствие | hν ≪ kT → RJ; hν ≫ kT → Вин |

## 🧪 Качество

- Тесты: pytest, 35+ файлов, ~120 тестов
- Покрытие: ≥ 85%
- Символьные проверки: SymPy (σ, x_max, пределы)
- Численные проверки: Планк↔RJ, Планк↔Вин
- CI: 11 workflows
- Линт: ruff + pre-commit

## 🌐 API

- REST (FastAPI, 12 эндпоинтов, `/docs`)
- gRPC (стриминг)
- GraphQL (Strawberry, `/graphql`)
- CLI: `thermal-radiation`, `thermal-fetch`, `thermal-api`

## 🖥️ Приложения

Streamlit · Gradio · Pyodide · Telegram · JupyterLite · Web3D · WebGPU

## ⚡ Ускорение

NumPy (default) · JAX (GPU/TPU) · Rust (PyO3) · WASM (browser) ·
Julia (juliacall) · WebGPU (WGSL)

## 📚 Документация

26+ документов: теория, API, инфраструктура, процесс, AI-правила.

## 🤖 AI-агенты

Правила: `docs/AI_AGENTS.md`. Чек-листы, антипаттерны, метрики качества.

## 🗺️ Roadmap

v0.1 → v0.8 (реализовано), v0.9+ (GraphQL subscriptions, OpenAPI
clients, CLASS, E/B modes, plik_lite).

## ⚠️ Ограничения

CAMB/CLASS, TFP, Julia, Rust — опциональны. CMB-likelihood — только
монополь. Перенос — изотропное рассеяние. Stokes — упрощённая модель.

## 🔑 Ценности

Физическая корректность · воспроизводимость · открытость ·
образовательность · расширяемость · AI-friendly.

## 📞 Ссылки

Репозиторий · документация · PyPI · conda-forge · crates.io ·
Streamlit-демо · Pyodide-демо.
