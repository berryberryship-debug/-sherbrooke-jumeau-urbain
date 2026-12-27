from __future__ import annotations

import matplotlib
matplotlib.use('Agg')
import numpy as np
import matplotlib.pyplot as plt
import os
import warnings

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ============================================================================
# MOTEUR MULTIPHYSIQUE SUPRÊME : PRESSION, POUSSIÈRE, IONS & INFRAROUGES (SOLEIL)
# ============================================================================

def simuler_thermodynamique_urbaine():
    print("=" * 75)
    print("SIMULATION : COUPLAGE THERMIQUE (IR SOLEIL) + PISTON + IONS")
    print("=" * 75)

    nx, ny = 150, 60
    X, Y = np.meshgrid(np.linspace(0, 300, nx), np.linspace(-30, 30, ny), indexing='ij')
    
    # Champs physiques
    P = np.zeros((nx, ny))            # Pression (Onde acoustique)
    P_prev = np.zeros((nx, ny))
    ions = np.ones((nx, ny)) * 100.0    # Densité ionique
    poussiere = np.zeros((nx, ny))      # Sillage de poussière
    
    # 1. CHAMP THERMIQUE (Infrarouges / Asphalte)
    # L'asphalte au centre de la rue absorbe les IR et crée un dôme thermique de basse-densité
    temperature = 20.0 + 15.0 * np.exp(-((Y)**2) / (2 * 15**2)) # Plus chaud au centre (sol)
    
    dt = 0.1
    cfl = 0.35
    voiture_x = 20.0
    vitesse = 0.8
    
    print(" -> Radiations infrarouges, ascendance thermique et flux actifs...")
    
    etapes = 100
    for etape in range(etapes):
        pos_x = int(voiture_x + etape * vitesse)
        pos_y = ny // 2
        
        if pos_x < nx - 3:
            # Piston mécanique du véhicule
            P[pos_x, pos_y] += 3.0
            poussiere[pos_x-3:pos_x, pos_y-2:pos_y+3] += 8.0
            
        # Résolution de l'onde de pression acoustique
        lap_P = (np.roll(P, 1, axis=0) + np.roll(P, -1, axis=0) +
                 np.roll(P, 1, axis=1) + np.roll(P, -1, axis=1) - 4 * P)
        P_next = 2 * P - P_prev + cfl * lap_P
        P_next -= 0.04 * P_next
        P_prev = P.copy()
        P = P_next.copy()
        
        # 2. FLUX THERMIQUE ET ARCHIMÈDE (Flottaison des gaz par les IR)
        # Gradient de température engendre un vent vertical (ascendance thermique)
        grad_T_y, grad_T_x = np.gradient(temperature)
        
        # Le vent total combine le gradient de pression horizontal (piston) et la flottaison thermique verticale
        grad_Px, grad_Py = np.gradient(P)
        u_x = -grad_Px * 2.5 - grad_T_x * 0.5
        u_y = -grad_Py * 2.5 - grad_T_y * 1.2  # Ascension de l'air chaud vers les bords/hauts
        
        # Transport ionique par advection (Vent + Thermique) + Diffusion + Scavenging
        grad_ion_x, grad_ion_y = np.gradient(ions)
        advection = -(u_x * grad_ion_x + u_y * grad_ion_y)
        
        lap_ions = (np.roll(ions, 1, axis=0) + np.roll(ions, -1, axis=0) +
                    np.roll(ions, 1, axis=1) + np.roll(ions, -1, axis=1) - 4 * ions)
        diffusion = 0.2 * lap_ions
        
        # Neutralisation par la poussière soulevée
        neutralisation = -0.015 * ions * poussiere
        
        ions += (advection + diffusion + neutralisation) * dt
        poussiere -= 0.02 * poussiere * dt
        poussiere = np.clip(poussiere, 0, None)
        
        if etape % 25 == 0:
            print(f"    Étape {etape:03d} / {etapes} | Dynamique thermo-ionique en cours")

    # Exportation graphique de la simulation complète
    download_dir = "/sdcard/Download"
    os.makedirs(download_dir, exist_ok=True)
    filepath = os.path.join(download_dir, "sherbrooke_thermo_ionique.png")

    fig, axes = plt.subplots(4, 1, figsize=(10, 14))
    
    # 1. Thermique (Infrarouges / Asphalte)
    im0 = axes[0].imshow(temperature.T, extent=[X.min(), X.max(), Y.min(), Y.max()], origin='lower', cmap='inferno')
    axes[0].set_title("1. Rayonnement Infrarouge & Chaleur de l'Asphalte")
    fig.colorbar(im0, ax=axes[0], label="Température (°C)")
    
    # 2. Pression (Piston)
    im1 = axes[1].imshow(P.T, extent=[X.min(), X.max(), Y.min(), Y.max()], origin='lower', cmap='seismic', vmin=-1.5, vmax=1.5)
    axes[1].set_title("2. Onde de Pression (Piston Urbain)")
    fig.colorbar(im1, ax=axes[1], label="Surpression")
    
    # 3. Poussière
    im2 = axes[2].imshow(poussiere.T, extent=[X.min(), X.max(), Y.min(), Y.max()], origin='lower', cmap='copper')
    axes[2].set_title("3. Sillage Particulaire (Poussière)")
    fig.colorbar(im2, ax=axes[2], label="Concentration")
    
    # 4. Ions (Impact global couplé)
    im3 = axes[3].imshow(ions.T, extent=[X.min(), X.max(), Y.min(), Y.max()], origin='lower', cmap='plasma')
    axes[3].set_title("4. Densité Ionique Finale (Thermique + Piston + Poussière)")
    fig.colorbar(im3, ax=axes[3], label="Densité d'ions")
    
    pos_finale_x = X[int(voiture_x + (etapes-1) * vitesse), ny // 2]
    for ax in axes:
        ax.plot(pos_finale_x, 0, 'wo', markeredgecolor='k', markersize=7, label="Véhicule")
        ax.set_ylabel("Largeur (m)")
        ax.legend(loc="upper left", fontsize=8)

    axes[3].set_xlabel("Longueur de la Rue (Est-Ouest en m)")
    
    plt.tight_layout()
    plt.savefig(filepath, dpi=300)
    plt.close()
    
    print(f"\n✓ Simulation thermo-ionique achevée. Fichier : {filepath}")

if __name__ == "__main__":
    simuler_thermodynamique_urbaine()
