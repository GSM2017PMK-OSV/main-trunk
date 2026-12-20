# DOI: получение и обновление

## 1. Первый релиз на Zenodo
1. Создать GitHub Release с тегом `v0.8.0`.
2. Zenodo автоматически архивирует репозиторий (настроить в Zenodo → GitHub).
3. Получить DOI вида `10.5281/zenodo.1234567`.

## 2. Обновить DOI в репозитории
```bash
python scripts/update_doi.py 10.5281/zenodo.1234567
