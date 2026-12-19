# Deployment

## Streamlit Cloud
1. Push на GitHub.
2. Streamlit Cloud → New app → выбрать `app/streamlit_app.py`.
3. Добавить `requirements.txt` (уже есть).

## Hugging Face Spaces
1. Создать Space (тип: Streamlit или Gradio).
2. Скопировать `app/` и `src/`.
3. HF установит зависимости автоматически.

## GitHub Pages (документация)
- CI workflow `deploy-pages.yml` собирает Sphinx и публикует на Pages.
- Включить Pages в настройках репозитория (branch: gh-pages).

## Docker
```bash
docker build -t thermal-radiation .
docker run -p 8501:8501 thermal-radiation streamlit run app/streamlit_app.py
