# conda-forge

## Рецепт
`conda/meta.yaml` — шаблон для conda-forge.

## Публикация
1. Fork `conda-forge/staged-recipes`.
2. Скопировать `conda/meta.yaml` в `recipes/thermal-radiation/`.
3. Заполнить `sha256` (из PyPI).
4. PR → ревью → мерж → пакет на conda-forge.

## Установка после публикации
```bash
conda install -c conda-forge thermal-radiation
Обновление

При новом релизе на PyPI — PR в conda-forge/thermal-radiation-feedstock.
