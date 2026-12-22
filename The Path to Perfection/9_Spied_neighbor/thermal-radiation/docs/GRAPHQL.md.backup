markdown
# GraphQL API

## Запуск
```bash
pip install "strawberry-graphql[fastapi]" fastapi uvicorn
uvicorn thermal_radiation.graphql_api:app --reload
# открыть http://localhost:8000/graphql
```

Пример запроса

```graphql
query {
  spectrum(temperature: 5778.0, nPoints: 100) {
    wavelength
    planck
    peakWavelength
    totalLuminosity
  }
}
```

Преимущества

· Один эндпоинт для всех запросов.
· Клиент выбирает поля.
· Автодокументация через GraphiQL.
