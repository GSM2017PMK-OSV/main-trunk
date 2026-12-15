FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc g++ \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt requirements-web.txt ./
RUN pip install --no-cache-dir -r requirements.txt -r requirements-web.txt

COPY . .
RUN pip install --no-cache-dir -e ".[dev,viz]"

ENV MPLBACKEND=Agg
ENV PYTHONUNBUFFERED=1

EXPOSE 8000 8888

CMD ["pytest", "tests/", "-v"]
