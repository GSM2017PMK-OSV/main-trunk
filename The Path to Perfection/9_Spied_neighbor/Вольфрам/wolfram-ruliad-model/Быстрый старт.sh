# Установка всего
pip install -e ".[all]"

# Rust (опционально)
make install-rust

# JAX (опционально)
make install-jax

# Тесты
make test

# Web + GraphQL + Auth + WS
make web
# → http://localhost:8000
# → http://localhost:8000/3d
# → http://localhost:8000/graphql
# → http://localhost:8000/login

# Rust-бенчмарк
python -c "
from ruliad.rust_bridge import benchmark_rust_vs_python
print(benchmark_rust_vs_python())
"

# JAX-бенчмарк
python -c "
from jax_bench.bench import benchmark_all_backends
print(benchmark_all_backends())
"

# Lean
make lean-build

# Документация
make docs
# → http://localhost:8000

# Публикация
make publish-test  # TestPyPI
make publish       # PyPI
