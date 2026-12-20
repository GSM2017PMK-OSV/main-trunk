FROM mcr.microsoft.com/devcontainers/python:3.12-bookworm

# Базовые инструменты
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    git \
    libxml2-dev \
    libxslt1-dev \
    xmllint \
    && rm -rf /var/lib/apt/lists/*

# Rust (для PyO3 и WASM)
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
ENV PATH="/root/.cargo/bin:${PATH}"

# maturin + wasm-pack
RUN pip install --no-cache-dir maturin
RUN curl https://rustwasm.github.io/wasm-pack/installer/init.sh -sSf | sh

# Julia (опционально)
RUN curl -fsSL https://install.julialang.org | sh -s -- -y
ENV PATH="/root/.juliaup/bin:${PATH}"
