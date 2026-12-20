markdown
# Управление prebuild через gh CLI

## Установка
```bash
# macOS
brew install gh
# Linux
sudo apt install gh
# Windows
winget install GitHub.cli

gh auth login
```

Команды

```bash
python scripts/manage_prebuild.py list
python scripts/manage_prebuild.py create
python scripts/manage_prebuild.py delete <id>
python scripts/manage_prebuild.py status
```

Ограничения

· Требует прав администратора репозитория.
· API может быть недоступен для приватных репо без оплаты.
· Prebuild хранится 14 дней.
