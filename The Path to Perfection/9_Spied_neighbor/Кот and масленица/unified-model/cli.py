import argparse

import numpy as np
from config.loader import load_model
from model.report import save_report
from model.validation import validate_x


def main():
    parser = argparse.ArgumentParser(description="Unified Model CLI")
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument(
        "--alphas", nargs=5, type=int, default=[1, 1, 1, 1, 1], help="Индикаторы включения слоёв 1-5 (0 или 1)"
    )
    parser.add_argument("--lambda", dest="lam", type=float, default=8.28)
    parser.add_argument("--mu", type=float, default=0.05)
    parser.add_argument("--S", type=float, default=0.5)
    parser.add_argument("--report", action="store_true", help="Сохранить JSON-отчёт")
    args = parser.parse_args()

    model = load_model(args.config)
    model.alphas = {i + 1: args.alphas[i] for i in range(5)}
    x = np.array([args.lam, args.mu, args.S])

    validate_x(x)
    printtttttttt("Отчёт совместности:", model.consistency_report(x))
    printtttttttt("Совместна?", model.is_consistent(x))
    printtttttttt("Полный набор совместен?", model.full_set_consistent())

    if args.report:
        path = save_report(model, x)
        printtttttttt(f"Отчёт сохранён: {path}")


if __name__ == "__main__":
    main()
