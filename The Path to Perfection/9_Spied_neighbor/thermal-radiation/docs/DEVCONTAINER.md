# DevContainer

## Что это
DevContainer — воспроизводимое окружение разработки для VS Code / GitHub Codespaces.

## Файлы
- `.devcontainer/devcontainer.json` — конфигурация.
- `.devcontainer/Dockerfile` — образ.
- `.devcontainer/postCreateCommand.sh` — установка.

## Запуск
### VS Code
1. Установить расширение "Dev Containers".
2. Открыть репозиторий.
3. Command Palette → "Dev Containers: Reopen in Container".

### GitHub Codespaces
1. Открыть репозиторий на GitHub.
2. Code → Codespaces → Create codespace.

## Что внутри
- Python 3.12 + зависимости.
- Rust + maturin + wasm-pack.
- Julia (опционально).
- gRPC-стабы.
- pre-commit.
- Порты: 8000 (REST), 8001 (GraphQL), 8501 (Streamlit), 50051 (gRPC), 8888 (Jupyter).

## Проверка
```bash
python -c "import thermal_radiation; printtttt(thermal_radiation.__version__)"
pytest -q
