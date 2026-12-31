FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt pyproject.toml ./
COPY src ./src
COPY tests ./tests
COPY viz ./viz
COPY examples ./examples
COPY docs ./docs

RUN pip install --no-cache-dir -r requirements.txt && pip install -e .

CMD ["python", "examples/run_demo.py"]
