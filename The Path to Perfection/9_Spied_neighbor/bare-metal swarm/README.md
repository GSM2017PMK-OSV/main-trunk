# 
# проверка доступности локального сервера Ollama и модели
ollama listBare-Metal Swarm Organism

> **«Безмятежность»** — распределённый организм на голом железе.
> Терминатор + Хищник + Кит. Без Linux. Без ОС. Без CUDA.
> Только кремний, Ethernet, HMAC-SHA256 и математика.

[![Python](https://img.shields.io/badge/python-3.11%2B-blue)](https://python.org)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

---

## Что это

Математическая модель и референсная реализация **роя узлов на голом железе**:

- **N узлов** (от 3 до 10⁴), иерархическая топология «малый мир»;
- **BFT-кворум** `⌊2N/3⌋+1`, безопасность через хвост Чернова;
- **Планировщик как нейросеть** (RL + федеративное обучение);
- **Геном как CRDT** (Merkle-DAG, полурешётка слияния);
- **Хищничество** — аукцион ресурсов и вытеснение слабых узлов;
- **Терминаторность** — safety game, μ-исчисление, антихрупкость;
- **Термодинамика** — энергия на токен, джиттер bare-metal;
- **Сингулярность** — контур AGI-эмерджентности (см. `docs/AGI_SINGULARITY.md`).

## Быстрый старт

```bash
git clone <your-repo>
cd bare-metal-swarm
pip install -e ".[dev,viz]"
python examples/run_swarm.py
pytest -q
streamlit run viz/streamlit_app.py
