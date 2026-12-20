markdown
# GitHub Codespaces Prebuild

## Что это
Prebuild заранее собирает devcontainer и кэширует зависимости.
При открытии Codespace среда готова за ~30 секунд вместо ~5 минут.

## Конфигурация
`.github/codespaces/prebuild.json`

## Включение
1. GitHub → Settings → Codespaces → Prebuilds.
2. Add prebuild → выбрать ветку `main`.
3. Указать `.devcontainer/devcontainer.json`.
4. Триггеры: push в `main` при изменении `.devcontainer/`, `requirements.txt`, `pyproject.toml`.

## Проверка
```bash
gh codespace create --repo your-org/thermal-radiation
# время запуска ~30 с
```

Ограничения

· Prebuild хранится 14 дней (настраивается).
· Тарифицируется как Codespaces storage.
· Не для приватных репозиториев без оплаты.

Альтернативы

· Локальный devcontainer (VS Code).
· Binder (без prebuild).
· Colab (без prebuild).
