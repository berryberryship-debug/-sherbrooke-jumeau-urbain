from __future__ import annotations

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def generer_grille_sherbrooke(nx: int, ny: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    longueur_terrain = 3000.0
    x = np.linspace(-longueur_terrain / 2, longueur_terrain / 2, nx)
    y = np.linspace(-longueur_terrain / 2, longueur_terrain / 2, ny)
    X, Y = np.meshgrid(x, y, indexing="ij")

    # Canyon urbain est-ouest (Y=0) bordé de bâtiments (friction plus élevée)
    batiments = np.ones((nx, ny)) * 0.8
    rue_est_ouest = np.exp(-(Y**2) / (2 * 40**2))
    batiments -= rue_est_ouest * 0.7
    batiments = np.clip(batiments, 0.1, 1.0)
    return batiments, X, Y


def simuler_onde_pression(out_path: str = "results/sherbrooke_piston_urbain_v2.png") -> str:
    print("=" * 75)
    print("SIMULATION DU PISTON URBAIN : ONDE DE PRESSION ACOUSTIQUE 2D")
    print("=" * 75)

    nx, ny = 120, 120
    friction_bati, X, Y = generer_grille_sherbrooke(nx, ny)

    dx = float(X[1, 0] - X[0, 0])
    dt = 0.05
    c_son = 343.0
    cfl_lin = c_son * dt / dx
    cfl = cfl_lin**2
    print(f"dx = {dx:.2f} m | dt = {dt:.3f} s | CFL linéaire = {cfl_lin:.3f} (limite 2D = 0.707)")

    P = np.zeros((nx, ny))
    P_prev = np.zeros((nx, ny))

    # Couche absorbante aux bords pour éviter le retour périodique
    bord = np.ones((nx, ny))
    ep = 12
    rampe = np.linspace(0.0, 1.0, ep)
    bord[:ep, :] *= rampe[:, None]
    bord[-ep:, :] *= rampe[::-1, None]
    bord[:, :ep] *= rampe[None, :]
    bord[:, -ep:] *= rampe[None, ::-1]
    masque_absorbe = 0.92 + 0.08 * bord

    etapes = 150
    voiture_x_idx = int(nx * 0.1)
    voiture_y_idx = ny // 2
    vitesse_voiture_idx = 0.3
    vitesse_m_s = vitesse_voiture_idx * dx / dt
    print(f"Vitesse source (accélérée pour visibilité) : {vitesse_m_s:.1f} m/s (Mach {vitesse_m_s/c_son:.2f})")

    for etape in range(etapes):
        pos_x = int(voiture_x_idx + etape * vitesse_voiture_idx)
        if 1 <= pos_x < nx - 2:
            P[pos_x, voiture_y_idx] += 5.0

        laplacien = np.zeros_like(P)
        laplacien[1:-1, 1:-1] = (
            P[2:, 1:-1] + P[:-2, 1:-1] + P[1:-1, 2:] + P[1:-1, :-2] - 4.0 * P[1:-1, 1:-1]
        )

        P_next = 2.0 * P - P_prev + cfl * laplacien
        P_next *= (1.0 - 0.02 * friction_bati) * masque_absorbe

        P_prev, P = P, P_next

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(
        P.T,
        extent=[X.min(), X.max(), Y.min(), Y.max()],
        origin="lower",
        cmap="seismic",
        vmin=-2,
        vmax=2,
    )

    idx_fin = min(int(voiture_x_idx + (etapes - 1) * vitesse_voiture_idx), nx - 1)
    ax.plot(X[idx_fin, voiture_y_idx], Y[0, voiture_y_idx], "ko", markersize=8, label="Source (piston)")
    ax.axhline(0, color="white", linestyle="--", alpha=0.3, label="Axe de la rue")
    ax.set_title("Onde de pression devançant la source (bords absorbants)")
    ax.set_xlabel("Est-Ouest (m)")
    ax.set_ylabel("Nord-Sud (m)")
    ax.legend(loc="upper left")
    plt.colorbar(im, ax=ax, label="Pression relative")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)

    print(f"Figure exportée : {out_path}")
    return out_path


if __name__ == "__main__":
    simuler_onde_pression()
