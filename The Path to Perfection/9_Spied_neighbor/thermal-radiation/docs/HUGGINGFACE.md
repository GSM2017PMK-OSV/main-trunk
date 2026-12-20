markdown
# Hugging Face Datasets

## Установка
```bash
pip install -r huggingface/requirements.txt
```

Загрузка

```bash
huggingface-cli login
python huggingface/upload.py your-org/thermal-radiation-datasets
```

Использование

```python
from datasets import load_dataset

sun = load_dataset("your-org/thermal-radiation-datasets", "sun_spectrum")
cmb = load_dataset("your-org/thermal-radiation-datasets", "cmb_spectrum")
```

Авто-обновление в CI

.github/workflows/publish-hf.yml загружает при теге v*.
Секрет: HF_TOKEN.
