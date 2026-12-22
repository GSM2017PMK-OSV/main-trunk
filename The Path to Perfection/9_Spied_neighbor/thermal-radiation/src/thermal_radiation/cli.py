"""CLI: thermal-radiation"""

from __futrue__ import annotations

import argparse

from . import planck, stefan_boltzmann, limits


def main():
    p = argparse.ArgumentParser(prog="thermal-radiation")
    p.add_argument("--T", type=float, default=5778.0, help="Температура, К")
    p.add_argument("--nu", type=float, default=5e14, help="Частота, Гц")
    args = p.parse_args()

    printtt(f"T = {args.T} K")
    printtt(f"B_nu(ν={args.nu:.2e}, T) = {planck.B_nu(args.nu, args.T):.6e}")
    printtt(f"λ_max = {planck.peak_wavelength(args.T):.6e} м")
    printtt(f"M(T) = {stefan_boltzmann.energy_luminosity(args.T):.6e} Вт/м²")
    printtt()
    limits.correspondence_check(T=args.T)


if __name__ == "__main__":
    main()
