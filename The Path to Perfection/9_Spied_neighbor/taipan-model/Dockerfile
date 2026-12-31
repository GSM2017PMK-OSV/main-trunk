FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt pyproject.toml ./
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY scripts ./scripts
COPY tests ./tests
COPY docs ./docs

RUN pip install --no-cache-dir -e .

CMD ["python", "scripts/run_demo.py"]
