#!/usr/bin/env python3
"""
Modélisation comparative : persistance d'une poche urbaine
Régime 'brasse' vs Régime 'ete_stagnant' (faible diffusion + couplage dissipatif)
Auteur : Xioranne Lessard
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


OUTPUT_DIR = Path("results")


def simuler_poche(
    regime: str,
    duree_s: float = 300.0,
    dt: float = 1.0,
    c_fond: float = 420.0,      # ppm CO2 de fond (ou base ionique)
    c_init: float = 480.0,      # pic initial de la poche
    flux_local: float = 0.25,   # injection continue (chaleur / trafic / UV)
) -> list[dict[str, float]]:
    if regime == "brasse":
        tau_melange = 35.0      # dispersion rapide (s)
        facteur_piege = 0.2     # faible maintien hors équilibre
    elif regime == "ete_stagnant":
        tau_melange = 180.0     # dispersion lente sous couvercle thermique (s)
        facteur_piege = 1.0     # maintien dissipatif plus fort
    else:
        raise ValueError("regime doit être 'brasse' ou 'ete_stagnant'.")

    n_steps = int(duree_s / dt)
    c = c_init
    c_eq = c_fond + flux_local * tau_melange * facteur_piege
    historique = []

    for i in range(n_steps + 1):
        t = i * dt
        # Solution analytique exacte : relaxation vers l'état stationnaire hors équilibre
        if i > 0:
            relax = 1.0 - math.exp(-dt / tau_melange)
            c += (c_eq - c) * relax

        historique.append({
            "time_s": t,
            "concentration": c,
            "ecart_fond": c - c_fond,
        })

    return historique


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    brasse = simuler_poche("brasse")
    stagnant = simuler_poche("ete_stagnant")

    # Export CSV
    csv_path = OUTPUT_DIR / "regime_stagnant_ete.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["time_s", "brasse_ppm", "ete_stagnant_ppm", "ecart_stagnant_vs_brasse"])
        for b, s in zip(brasse, stagnant):
            writer.writerow([
                f"{b['time_s']:.1f}",
                f"{b['concentration']:.3f}",
                f"{s['concentration']:.3f}",
                f"{s['concentration'] - b['concentration']:.3f}",
            ])

    # Export PNG
    t = [r["time_s"] for r in brasse]
    c_b = [r["concentration"] for r in brasse]
    c_s = [r["concentration"] for r in stagnant]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(t, c_b, label="Régime brassé (τ = 35 s)", linewidth=2, color="tab:blue")
    ax.plot(t, c_s, label="Régime été stagnant (τ = 180 s)", linewidth=2, color="tab:orange")
    ax.axhline(420.0, color="gray", linestyle=":", label="Fond atmosphérique (420 ppm)")

    ax.set_title("Persistance d'une poche urbaine : brassage vs régime stagnant estival")
    ax.set_xlabel("Temps (s)")
    ax.set_ylabel("Concentration (ppm)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()

    png_path = OUTPUT_DIR / "regime_stagnant_ete.png"
    fig.savefig(png_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

    print(f"Fin t=300 s | brassé = {c_b[-1]:.2f} ppm | été stagnant = {c_s[-1]:.2f} ppm")
    print(f"CSV exporté    : {csv_path}")
    print(f"Figure exportée : {png_path}")


if __name__ == "__main__":
    main()
