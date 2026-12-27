from __future__ import annotations

import matplotlib
matplotlib.use('Agg')
import numpy as np
import matplotlib.pyplot as plt
import os
import warnings

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ============================================================================
# SHERBROOKE PHÉNOMÉNOLOGIQUE : GÉOGRAPHIE RÉELLE & BRUIT DE LANGEVIN
# ============================================================================

def generate_sherbrooke_dem(nx: int, ny: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Génère un Modèle Numérique de Terrain (MNT) ancré sur les marqueurs de Sherbrooke."""
    x = np.linspace(-3000, 3000, nx)
    y = np.linspace(-3000, 3000, ny)
    X, Y = np.meshgrid(x, y, indexing="ij")
    
    elevation = np.ones((nx, ny)) * 200.0
    
    # Gorges des rivières Magog et Saint-François (altitude ~140m)
    river_magog = np.exp(-((Y - X*0.3)**2) / (2 * 400**2)) * (X < 500)
    river_st_francois = np.exp(-((X + Y*0.2)**2) / (2 * 500**2))
    rivers = np.clip(river_magog + river_st_francois, 0, 1)
    elevation -= rivers * 60.0
    
    # Mont-Bellevue (Sud-Ouest, peak ~333m)
    mont_bellevue = np.exp(-((X + 800)**2 + (Y + 800)**2) / (2 * 600**2))
    elevation += mont_bellevue * 133.0 
    
    # Plateau Nord
    plateau_nord = np.exp(-((X - 1500)**2 + (Y - 1500)**2) / (2 * 1500**2))
    elevation += plateau_nord * 50.0
    
    # Bruit fractal géologique
    np.random.seed(130)
    noise = np.random.normal(0, 2, (nx, ny))
    from scipy.ndimage import gaussian_filter
    noise = gaussian_filter(noise, sigma=2)
    
    return elevation + noise, X, Y

def generate_urban_canopy(nx: int, ny: int, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Matrice de résistance architecturale et de densité (280k habitants)."""
    downtown = np.exp(-((X)**2 + (Y)**2) / (2 * 800**2))
    suburbs = np.exp(-((X)**2 + (Y)**2) / (2 * 2500**2)) * 0.5
    
    np.random.seed(42)
    street_noise = np.random.rand(nx, ny)
    from scipy.ndimage import gaussian_filter
    street_noise = gaussian_filter(street_noise, sigma=1)
    
    urban_density = np.clip(downtown + suburbs + street_noise*0.2 - 0.1, 0, 1)
    return urban_density

def execute_phenomenological_simulation() -> None:
    print("=" * 75)
    print("MOTEUR PHÉNOMÉNOLOGIQUE : TOPOGRAPHIE SHERBROOKE & CHAMP DE LANGEVIN")
    print("=" * 75)
    
    nx, ny = 100, 100
    elevation, X, Y = generate_sherbrooke_dem(nx, ny)
    urban_canopy = generate_urban_canopy(nx, ny, X, Y)
    
    rho = np.ones((nx, ny)) * 1e-12
    dt = 0.5
    steps = 40
    
    for step in range(steps):
        # Fluctuation entropique (Bruit de Langevin) générée par l'activité humaine
        thermal_noise = np.random.normal(0, 1e-13, (nx, ny)) * urban_canopy
        
        # Advection par la topographie
        grad_x, grad_y = np.gradient(elevation)
        wind_drift = -0.01 * grad_x * rho
        
        # Le bâti freine la dynamique des fluides continus
        diffusion_resistance = 1.0 - (0.8 * urban_canopy)
        
        d_rho = wind_drift + thermal_noise - (0.05 * rho * diffusion_resistance)
        rho += d_rho * dt
        rho = np.maximum(rho, 1e-15)
        
        if step % 10 == 0:
            print(f" -> Synchronisation quantique étape {step} | Bruit anthropique intégré")

    # Exportation graphique vers le stockage local
    download_dir = "/sdcard/Download"
    os.makedirs(download_dir, exist_ok=True)
    filepath = os.path.join(download_dir, "sherbrooke_phenomenologique.png")

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    im0 = axes[0].imshow(elevation.T, extent=[X.min(), X.max(), Y.min(), Y.max()], origin='lower', cmap='terrain')
    axes[0].set_title("1. MNT Sherbrooke (~140m à 333m)")
    plt.colorbar(im0, ax=axes[0], label="Altitude (m)")
    
    im1 = axes[1].imshow(urban_canopy.T, extent=[X.min(), X.max(), Y.min(), Y.max()], origin='lower', cmap='magma')
    axes[1].set_title("2. Empreinte Urbaine (280k hbts)")
    plt.colorbar(im1, ax=axes[1], label="Densité Architecturale")
    
    im2 = axes[2].imshow(rho.T, extent=[X.min(), X.max(), Y.min(), Y.max()], origin='lower', cmap='inferno')
    axes[2].set_title("3. Champ Ionique avec Bruit de Langevin")
    plt.colorbar(im2, ax=axes[2], label="Densité (Fluctuations)")
    
    for ax in axes:
        ax.set_xlabel("Est-Ouest (m)")
        ax.set_ylabel("Nord-Sud (m)")
        ax.plot(-800, -800, 'r^', markersize=8, label="Mont-Bellevue")
        ax.plot(0, 0, 'wo', markersize=5, label="Confluent (C-V)")
        ax.legend(loc="upper right", fontsize=8)

    plt.tight_layout()
    plt.savefig(filepath, dpi=300)
    plt.close()
    
    print(f"\n✓ Matrice phénoménologique stabilisée. Fichier : {filepath}")

if __name__ == "__main__":
    execute_phenomenological_simulation()
