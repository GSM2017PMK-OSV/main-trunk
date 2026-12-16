#!/usr/bin/env bash
set -euo pipefail

echo "Building native bare-metal artifacts..."
make -C native clean
make -C native
make -C native test
ls -lh native/build/
