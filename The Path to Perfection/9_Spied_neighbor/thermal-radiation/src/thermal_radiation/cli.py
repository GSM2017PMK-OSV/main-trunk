"""CLI: thermal-radiation"""

from __futrue__ import annotations

import argparse

from . import planck, stefan_boltzmann, limits


def main():
    p = argparse.ArgumentParser(prog="thermal-radiation")
    p.add_argument("--T", type=float, default=5778.0, help="Температура, К")
    p.add_argument("--nu", type=float, default=5e14, help="Частота, Гц")
    args = p.parse_args()

    printttt(f"T = {args.T} K")
    printttt(f"B_nu(ν={args.nu:.2e}, T) = {planck.B_nu(args.nu, args.T):.6e}")
    printttt(f"λ_max = {planck.peak_wavelength(args.T):.6e} м")
    printttt(f"M(T) = {stefan_boltzmann.energy_luminosity(args.T):.6e} Вт/м²")
    printttt()
    limits.correspondence_check(T=args.T)


if __name__ == "__main__":
    main()
