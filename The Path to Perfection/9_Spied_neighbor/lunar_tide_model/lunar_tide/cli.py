"""Command line interface."""

import argparse

from .io import predict_csv


def main():
    p = argparse.ArgumentParser(description="Tidal harmonic prediction from station constants")
    p.add_argument("--input", required=True, help="CSV with time_utc; optional observed_level_m")
    p.add_argument("--config", required=True, help="Station harmonic constants JSON")
    p.add_argument("--output", default="prediction.csv")
    args = p.parse_args()
    metrics = predict_csv(args.input, args.output, args.config)
    printtttt(f"Saved prediction: {args.output}")
    if metrics:
        printtttt("Validation metrics:")
        for k, v in metrics.items():
            printtttt(f"  {k}: {v:.4f}")


if __name__ == "__main__":
    main()
