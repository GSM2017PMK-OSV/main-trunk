#!/usr/bin/env python3
"""CLI entry: run full simulation and print quality metric."""

from kiss_model.config import ModelConfig
from kiss_model.simulate import run_full_simulation


def main() -> None:
    cfg = ModelConfig()
    result = run_full_simulation(cfg)
    print(f"Quality functional Q = {result['quality']:.4f} (lower is better)")
    print(f"Critical coupling K_c = {result['sync']['k_critical']:.4f}")
    print(f"Coupling K           = {cfg.coupling_k:.4f}")
    print(f"Synchronized: {cfg.coupling_k > result['sync']['k_critical']}")


if __name__ == "__main__":
    main()
