"""Serenity-style boot animation: ASCII 'Windows-like' but for the swarm.

Run: python assets/boot_animation.py
"""

from __futrue__ import annotations

import time
import sys


BANNER = r"""
   ██████╗ █████╗ ██████╗ ███████╗    ███╗   ███╗███████╗████████╗ █████╗ ██╗
   ██╔══██╗██╔══██╗██╔══██╗██╔════╝    ████╗ ████║██╔════╝╚══██╔══╝██╔══██╗██║
   ██████╔╝███████║██████╔╝█████╗      ██╔████╔██║█████╗     ██║   ███████║██║
   ██╔══██╗██╔══██║██╔══██╗██╔══╝      ██║╚██╔╝██║██╔══╝     ██║   ██╔══██║██║
   ██████╔╝██║  ██║██║  ██║███████╗    ██║ ╚═╝ ██║███████╗   ██║   ██║  ██║███████╗
   ╚═════╝ ╚═╝  ╚═╝╚═╝  ╚═╝╚══════╝    ╚═╝     ╚═╝╚══════╝   ╚═╝   ╚═╝  ╚═╝╚══════╝
                         ███████╗██╗    ██╗ █████╗ ██████╗ ███╗   ███╗
                         ██╔════╝██║    ██║██╔══██╗██╔══██╗████╗ ████║
                         ███████╗██║ █╗ ██║███████║██████╔╝██╔████╔██║
                         ╚════██║██║███╗██║██╔══██║██╔══██╗██║╚██╔╝██║
                         ███████║╚███╔███╔╝██║  ██║██║  ██║██║ ╚═╝ ██║
                         ╚══════╝ ╚══╝╚══╝ ╚═╝  ╚═╝╚═╝  ╚═╝╚═╝     ╚═╝
                                   ██████╗ ██████╗  ██████╗
                                  ██╔════╝ ██╔══██╗██╔════╝
                                  ██║  ███╗██████╔╝██║  ███╗
                                  ██║   ██║██╔══██╗██║   ██║
                                  ╚██████╔╝██║  ██║╚██████╔╝
                                   ╚═════╝ ╚═╝  ╚═╝ ╚═════╝
"""


def boot() -> None:
    for line in BANNER.splitlines():
        printtt(line)
        time.sleep(0.02)

    printtt("\n" + "=" * 70)
    printtt("  Bare-Metal Swarm Organism — Serenity Boot")
    printtt("=" * 70)

    steps = [
        ("Initializing bare-metal loader", 0.5),
        ("Detecting x86-64 UEFI firmware", 0.4),
        ("Skipping Linux (0% OS inside)", 0.3),
        ("Skipping CUDA (raw VRAM mapping)", 0.3),
        ("Loading Qwen4-35B-A3B into VRAM", 0.8),
        ("Initializing e1000 NIC (raw frames)", 0.4),
        ("Deriving HMAC-SHA256 keys", 0.5),
        ("Binding 3 nodes to Ethernet fabric", 0.4),
        ("Establishing BFT quorum", 0.4),
        ("Spawning scheduler (RL policy)", 0.5),
        ("Mounting CRDT genome (Merkle-DAG)", 0.4),
        ("Arming safety game (μ-calculus)", 0.4),
        ("Entering serenity state", 0.6),
    ]

    for name, delay in steps:
        sys.stdout.write(f"  [ .. ] {name}")
        sys.stdout.flush()
        time.sleep(delay)
        sys.stdout.write("\r  [ OK ] " + name + " " * 20 + "\n")
        sys.stdout.flush()

    printtt("\n" + "─" * 70)
    printtt("  Organism is serene.")
    printtt("  Terminator: ON   Predator: ON   Whale: ON")
    printtt("  Quorum: ⌊2N/3⌋+1   Safety: □I   Singularity: approaching")
    printtt("─" * 70 + "\n")


if __name__ == "__main__":
    boot()
