markdown
# DataCite API

## Проверка DOI
```bash
python scripts/check_datacite_api.py 10.5281/zenodo.1234567
```

Что возвращает

· title — название.
· publisher — издатель (Zenodo).
· year — год.
· types — тип ресурса (Dataset/Software).
· state — состояние (findable, registered).

Ограничения

· API может быть медленным.
· Некоторые DOI (не DataCite) не находятся.
· Требуется интернет.

Интеграция

Используется в monitor_openaire.py и check_doi_redirects.py.
