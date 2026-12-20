# Kaggle Datasets

## Установка
```bash
pip install kaggle
mkdir -p ~/.kaggle
# положить kaggle.json (из Account → API)
chmod 600 ~/.kaggle/kaggle.json

Загрузка

```bash
python kaggle/upload.py
```

Обновление

```bash
kaggle datasets version -p kaggle/_staging -m "update"
```

Авто-обновление в CI

.github/workflows/publish-kaggle.yml (секреты: KAGGLE_USERNAME, KAGGLE_KEY).
