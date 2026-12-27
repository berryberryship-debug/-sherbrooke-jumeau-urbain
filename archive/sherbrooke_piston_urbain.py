from __future__ import annotations

import matplotlib
matplotlib.use('Agg')
import numpy as np
import matplotlib.pyplot as plt
import os
import warnings

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ============================================================================
# MOTEUR ACOUSTIQUE ET CINÉTIQUE : L'EFFET PISTON URBAIN (SHERBROOKE)
# ============================================================================

def generer_grille_sherbrooke(nx: int, ny: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    longueur_terrain = 3000.0
    x = np.linspace(-longueur_terrain / 2, longueur_terrain / 2, nx)
    y = np.linspace(-longueur_terrain / 2, longueur_terrain / 2, ny)
    X, Y = np.meshgrid(x, y, indexing="ij")
    
    # Masque de densité urbaine (Le canyon de la rue)
    # On crée une "rue" est-ouest (axe Y=0) bordée de bâtiments
    batiments = np.ones((nx, ny)) * 0.8  # Friction de base
    rue_est_ouest = np.exp(-(Y**2) / (2 * 40**2))
    batiments -= rue_est_ouest * 0.7  # La rue offre moins de résistance
    batiments = np.clip(batiments, 0.1, 1.0)
    
    return batiments, X, Y

def simuler_onde_pression():
    print("=" * 75)
    print("SIMULATION DU PISTON URBAIN : ANTICIPATION CINÉTIQUE DU VENT")
    print("=" * 75)

    nx, ny = 120, 120
    friction_bati, X, Y = generer_grille_sherbrooke(nx, ny)
    
    dx = X[1, 0] - X[0, 0]
    dt = 0.05
    c_son = 343.0  # Vitesse de l'onde dans l'air (m/s)
    
    # Courant de Courant-Friedrichs-Lewy (Stabilité)
    cfl = (c_son * dt / dx)**2
    
    # Matrices de pression (P) pour l'équation d'onde : P_actuel, P_precedent, P_futur
    P = np.zeros((nx, ny))
    P_prev = np.zeros((nx, ny))
    
    etapes = 150
    # Position initiale du véhicule (Piston) se déplaçant d'ouest en est
    voiture_x_idx = int(nx * 0.1)
    voiture_y_idx = int(ny / 2)
    vitesse_voiture_idx = 0.3  # Vitesse de la source < vitesse de l'onde
    
    print(" -> Injection du véhicule dans le couloir urbain...")
    
    for etape in range(etapes):
        # Déplacement physique de la source (la voiture)
        pos_x = int(voiture_x_idx + etape * vitesse_voiture_idx)
        
        # Le véhicule compresse l'air devant lui (injection d'énergie)
        if pos_x < nx - 2:
            P[pos_x, voiture_y_idx] += 5.0
            
        # Calcul du Laplacien pour la propagation de l'onde de pression
        laplacien = (
            np.roll(P, 1, axis=0) + np.roll(P, -1, axis=0) +
            np.roll(P, 1, axis=1) + np.roll(P, -1, axis=1) - 4 * P
        )
        
        # Équation d'onde 2D amortie par la géométrie urbaine (friction des bâtiments)
        P_next = 2 * P - P_prev + cfl * laplacien
        P_next -= 0.02 * friction_bati * P_next  # Absorption par le béton et les obstacles
        
        # Mise à jour temporelle
        P_prev = P.copy()
        P = P_next.copy()
        
        if etape % 30 == 0:
            print(f"    Étape {etape:03d} | Propagation de l'onde en cours")

    # Exportation graphique
    download_dir = "/sdcard/Download"
    filepath = os.path.join(download_dir, "sherbrooke_piston_urbain.png")

    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Affichage du champ de pression
    im = ax.imshow(P.T, extent=[X.min(), X.max(), Y.min(), Y.max()], origin='lower', cmap='seismic', vmin=-2, vmax=2)
    
    # Marqueur de la voiture à l'étape finale
    pos_x_finale = X[int(voiture_x_idx + etapes * vitesse_voiture_idx), voiture_y_idx]
    pos_y_finale = Y[0, voiture_y_idx]
    
    ax.plot(pos_x_finale, pos_y_finale, 'ko', markersize=8, label="Véhicule (Source du mouvement)")
    ax.axhline(0, color='white', linestyle='--', alpha=0.3, label="Axe de la rue")
    
    ax.set_title("Onde de pression devançant le mouvement (Effet Piston)")
    ax.set_xlabel("Est-Ouest (m)")
    ax.set_ylabel("Nord-Sud (m)")
    ax.legend(loc="upper left")
    plt.colorbar(im, ax=ax, label="Gradient de pression (Direction induite du vent)")

    plt.tight_layout()
    plt.savefig(filepath, dpi=300)
    plt.close()
    print(f"\n✓ Matrice cinétique générée. Fichier : {filepath}")

if __name__ == "__main__":
    simuler_onde_pression()
