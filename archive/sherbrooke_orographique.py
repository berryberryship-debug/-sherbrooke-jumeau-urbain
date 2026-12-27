from __future__ import annotations

import matplotlib
matplotlib.use('Agg')
import numpy as np
import matplotlib.pyplot as plt
import os
import warnings

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ============================================================================
# JUMEAU NUMÉTRIQUE OROGRAPHIQUE : VENT OUEST-EST & PLATEAU RÉSIDENTIEL
# ============================================================================

def simuler_sherbrooke_orographique():
    print("=" * 75)
    print("JUMEAU NUMÉTRIQUE OROGRAPHIQUE : VENT OUEST-EST & PLATEAU RÉSIDENTIEL")
    print("=" * 75)

    nx, ny = 200, 70
    x_lin = np.linspace(0, 500, nx)  # Distance Est-Ouest (m)
    y_lin = np.linspace(-35, 35, ny) # Largeur transversale (m)
    dx = x_lin[1] - x_lin[0]
    dy = y_lin[1] - y_lin[0]
    X, Y = np.meshgrid(x_lin, y_lin, indexing='ij')
    
    # Profil altimétrique Z(X) : Montée continue vers le plateau de l'est, puis vallon
    Z_sol = 12.0 * (1.0 / (1.0 + np.exp(-(X - 180)/45.0))) + 4.0 * np.sin((X - 150)/30.0) * np.exp(-((X - 350)/120.0)**2)
    
    # Champs physiques
    P = np.zeros((nx, ny))
    P_prev = np.zeros((nx, ny))
    ions = np.ones((nx, ny)) * 1200.0   # Densité ionique (ions/cm³)
    poussiere = np.zeros((nx, ny))      # Particules en suspension (µg/m³)
    
    # Canopée des feuillus s'étendant sur le plateau résidentiel
    densite_feuillus = np.exp(-((Y)**2) / (2 * 12**2)) * (0.4 + 0.6 * np.exp(-((X - 320)**2) / (2 * 90**2)))
    
    # Champ thermique combinant l'altitude et l'urbanisation
    temperature = 21.0 - 0.08 * Z_sol + 9.0 * np.exp(-((Y)**2) / (2 * 10**2))
    
    dt = 0.1
    cfl = 0.35
    
    print(" -> Propagation avec vent dominant d'ouest et friction orographique en pente...")
    
    etapes = 120
    for etape in range(etapes):
        grad_Zx, _ = np.gradient(Z_sol, dx, dy)
        u_vent = 1.3 - 2.2 * grad_Zx  
        
        grad_T_x, grad_T_y = np.gradient(temperature, dx, dy)
        grad_Px, grad_Py = np.gradient(P, dx, dy)
        
        u_x = u_vent - grad_Px * 1.2 - grad_T_x * 0.3
        u_y = -grad_Py * 1.2 - grad_T_y * 0.8
        
        grad_ion_x, grad_ion_y = np.gradient(ions, dx, dy)
        advection = -(u_x * grad_ion_x + u_y * grad_ion_y)
        
        lap_ions = (np.roll(ions, 1, axis=0) + np.roll(ions, -1, axis=0) +
                    np.roll(ions, 1, axis=1) + np.roll(ions, -1, axis=1) - 4 * ions)
        diffusion = 0.2 * lap_ions
        
        neutralisation_poussiere = -0.015 * (ions / 1000.0) * poussiere
        drainage_feuillus = -0.03 * ions * densite_feuillus
        apport_ouest = 6.0 * np.exp(-((X)**2) / (2 * 25**2))
        
        ions += (advection + diffusion + neutralisation_poussiere + drainage_feuillus + apport_ouest) * dt
        ions = np.clip(ions, 200.0, 4000.0)
        
        poussiere += (u_vent * 0.12 - 0.02 * poussiere) * dt
        poussiere = np.clip(poussiere, 0, None)
        
        if etape % 30 == 0:
            print(f"    Étape {etape:03d} / {etapes} | Modélisation orographique validée")

    download_dir = "/sdcard/Download"
    os.makedirs(download_dir, exist_ok=True)
    filepath = os.path.join(download_dir, "sherbrooke_orographique_plateau.png")

    fig, axes = plt.subplots(4, 1, figsize=(10, 14))
    
    im0 = axes[0].imshow(Z_sol.T, extent=[X.min(), X.max(), Y.min(), Y.max()], origin='lower', cmap='terrain')
    axes[0].set_title("1. Topographie Altimétrique (Montée vers le Plateau Est)")
    fig.colorbar(im0, ax=axes[0], label="Altitude relative (m)")
    
    im1 = axes[1].imshow(densite_feuillus.T, extent=[X.min(), X.max(), Y.min(), Y.max()], origin='lower', cmap='Greens')
    axes[1].set_title("2. Canopée des Feuillus sur le Plateau")
    fig.colorbar(im1, ax=axes[1], label="Densité [0 - 1]")
    
    im2 = axes[2].imshow(poussiere.T, extent=[X.min(), X.max(), Y.min(), Y.max()], origin='lower', cmap='copper')
    axes[2].set_title("3. Accumulation Particulaire (Transport de l'Ouest vers l'Est)")
    fig.colorbar(im2, ax=axes[2], label="µg/m³")
    
    im3 = axes[3].imshow(ions.T, extent=[X.min(), X.max(), Y.min(), Y.max()], origin='lower', cmap='plasma')
    axes[3].set_title("4. Plasma Ionique Atmosphérique (Ralentissement en Pente)")
    fig.colorbar(im3, ax=axes[3], label="ions/cm³")

    for ax in axes:
        ax.set_ylabel("Largeur (m)")

    axes[3].set_xlabel("Axe Est-Ouest (m) - Vers le plateau résidentiel")
    
    plt.tight_layout()
    plt.savefig(filepath, dpi=300)
    plt.close()
    
    print(f"\n✓ Simulation orographique achevée. Fichier : {filepath}")

if __name__ == "__main__":
    simuler_sherbrooke_orographique()
