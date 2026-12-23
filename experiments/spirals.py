"""Petit réseau de neurones qui sépare deux spirales entrelacées.

Lancer : uv run python experiments/spirals.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch import nn

SORTIE = Path(__file__).parent.parent / "results"


def spirales(n, bruit, graine):
    g = torch.Generator().manual_seed(graine)
    t = torch.sqrt(torch.rand(n, generator=g)) * 3 * torch.pi
    classe = torch.randint(0, 2, (n,), generator=g)
    angle = t + classe * torch.pi
    x = torch.stack((t * torch.cos(angle), t * torch.sin(angle)), dim=1) / (3 * torch.pi)
    return x + bruit * torch.randn(n, 2, generator=g), classe


def precision(modele, x, y):
    with torch.no_grad():
        return (modele(x).argmax(1) == y).float().mean().item()


def main():
    torch.manual_seed(0)
    x, y = spirales(1000, 0.02, graine=1)
    x_test, y_test = spirales(1000, 0.02, graine=2)
    modele = nn.Sequential(
        nn.Linear(2, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 2)
    )
    optimiseur = torch.optim.Adam(modele.parameters(), lr=0.01)
    pertes = []
    for _ in range(2000):
        perte = nn.functional.cross_entropy(modele(x), y)
        optimiseur.zero_grad()
        perte.backward()
        optimiseur.step()
        pertes.append(perte.item())
    score = precision(modele, x_test, y_test)
    print(f"précision train : {precision(modele, x, y):.3f}, test : {score:.3f}")

    SORTIE.mkdir(exist_ok=True)
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4))
    a.plot(pertes)
    a.set(title="Training loss", xlabel="iteration", yscale="log")
    axe = torch.linspace(-1.2, 1.2, 300)
    gx, gy = torch.meshgrid(axe, axe, indexing="xy")
    with torch.no_grad():
        zone = modele(torch.stack((gx.ravel(), gy.ravel()), 1)).argmax(1).reshape(gx.shape)
    b.contourf(gx, gy, zone, alpha=0.3, cmap="coolwarm")
    b.scatter(x_test[:, 0], x_test[:, 1], c=y_test, s=5, cmap="coolwarm")
    b.set(title=f"Test accuracy: {score:.1%}", aspect="equal")
    fig.tight_layout()
    fig.savefig(SORTIE / "spirals.png", dpi=130)


if __name__ == "__main__":
    main()
