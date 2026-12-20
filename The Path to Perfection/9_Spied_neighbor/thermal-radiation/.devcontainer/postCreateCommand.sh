#!/bin/bash
set -e

echo "==> Установка Python-зависимостей"
pip install --upgrade pip
pip install -r requirements.txt
pip install -e ".[all]"

echo "==> Установка pre-commit"
pre-commit install

echo "==> Установка gRPC-стабов"
python -m grpc_tools.protoc -Iproto \
    --python_out=src/thermal_radiation \
    --grpc_python_out=src/thermal_radiation \
    proto/thermal.proto || true

echo "==> Сборка Rust-расширения (release)"
cd rust && maturin develop --release && cd .. || true

echo "==> Сборка WASM (опционально)"
cd rust-wasm && wasm-pack build --target web --out-dir pkg && cd .. || true

echo "==> Проверка"
python -c "import thermal_radiation; print('v' + thermal_radiation.__version__)"
pytest -q -m "not network and not slow" || true

echo "==> Готово. Откройте README.md для быстрого старта."
