"""Temps d'un produit matriciel sur CPU et sur GPU Apple (MPS).

Lancer : uv run python experiments/matmul_benchmark.py
"""

import time

import torch


def synchroniser(device):
    # Sur MPS les calculs sont asynchrones : on attend la fin avant de mesurer.
    if device == "mps":
        torch.mps.synchronize()


def mesurer(device, n, repetitions=20):
    a = torch.randn(n, n, device=device)
    b = torch.randn(n, n, device=device)
    a @ b  # échauffement
    synchroniser(device)
    t0 = time.perf_counter()
    for _ in range(repetitions):
        a @ b
        synchroniser(device)
    return (time.perf_counter() - t0) / repetitions


def main():
    appareils = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
    print("| n | " + " | ".join(f"{d} (ms)" for d in appareils) + " |")
    print("|---" * (len(appareils) + 1) + "|")
    for n in (64, 256, 1024, 4096):
        temps = [f"{mesurer(d, n) * 1000:.3f}" for d in appareils]
        print(f"| {n} | " + " | ".join(temps) + " |")


if __name__ == "__main__":
    main()
