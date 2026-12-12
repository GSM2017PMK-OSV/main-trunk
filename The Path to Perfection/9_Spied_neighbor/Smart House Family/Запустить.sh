# 1. Локально
make install
make test
make demo
make api          # → http://localhost:8000/docs

# 2. Docker
make docker-up    # API в контейнере

# 3. Сгенерировать 3D-дом и дашборд через API
curl -X POST http://localhost:8000/house/build \
  -H "Content-Type: application/json" \
  -d '{"floors":2,"area_m2":120,"grade":"M300","ambient_temp_c":20,"visualize":true}'

# Открыть:
# http://localhost:8000/dashboard       — интерактивный дашборд
# http://localhost:8000/outputs/house3d_2x120.html — 3D с анимацией
