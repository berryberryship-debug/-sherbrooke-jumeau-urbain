from __future__ import annotations

import matplotlib
matplotlib.use('Agg')
import numpy as np
import matplotlib.pyplot as plt
import os
from typing import Tuple, Dict, Any, Generator
import warnings

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ============================================================================
# MOTEUR INTÉGRÉ RDCEA-V4 : MNT SHERBROOKE + ÉLECTROSTATIQUE + LANGEVIN
# ============================================================================

LITERATURE_PARAMETERS = {
    "atmospheric_field_z": 120.0,
    "ion_mobility": 1.4e-4,
    "air_permittivity_r": 1.00059,
    "diffusion_coefficient": 1.0e-5,
}

class SlidingWindowBuffer:
    def __init__(self, max_len: int = 20) -> None:
        self.max_len = max_len
        self.buffer: list[np.ndarray] = []

    def push(self, data: np.ndarray) -> None:
        if len(self.buffer) >= self.max_len:
            self.buffer.pop(0)
        self.buffer.append(data.copy())

def charger_relief_sherbrooke(nx: int, ny: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    longueur_terrain = 6000.0
    x = np.linspace(-longueur_terrain / 2, longueur_terrain / 2, nx)
    y = np.linspace(-longueur_terrain / 2, longueur_terrain / 2, ny)
    X, Y = np.meshgrid(x, y, indexing="ij")
    
    elevation = np.ones((nx, ny)) * 200.0
    gorges_magog = np.exp(-((Y - X * 0.4)**2) / (2 * 350**2)) * (X < 800)
    gorges_st_francois = np.exp(-((X + Y * 0.3)**2) / (2 * 450**2))
    reseau_hydro = np.clip(gorges_magog + gorges_st_francois, 0, 1)
    elevation -= reseau_hydro * 75.0
    
    mont_bellevue = np.exp(-((X + 1000)**2 + (Y + 900)**2) / (2 * 500**2))
    elevation += mont_bellevue * 160.0
    
    return elevation, X, Y

def generate_urban_canopy(nx: int, ny: int, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    downtown = np.exp(-((X)**2 + (Y)**2) / (2 * 800**2))
    suburbs = np.exp(-((X)**2 + (Y)**2) / (2 * 2500**2)) * 0.5
    np.random.seed(42)
    street_noise = np.random.rand(nx, ny)
    from scipy.ndimage import gaussian_filter
    street_noise = gaussian_filter(street_noise, sigma=1)
    return np.clip(downtown + suburbs + street_noise*0.2 - 0.1, 0, 1)

class CoupledElectrostaticSolver:
    @staticmethod
    def compute_electric_field(
        rho: np.ndarray,
        dx: float,
        dy: float,
        epsilon_r: float = LITERATURE_PARAMETERS["air_permittivity_r"]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        epsilon_0 = 8.8541878128e-12
        eps = epsilon_0 * epsilon_r
        nx, ny = rho.shape
        E_bg = LITERATURE_PARAMETERS["atmospheric_field_z"]

        KX = 2.0 * np.pi * np.fft.fftfreq(nx, d=dx)
        KY = 2.0 * np.pi * np.fft.fftfreq(ny, d=dy)
        KX_grid, KY_grid = np.meshgrid(KX, KY, indexing="ij")
        K_sq = KX_grid**2 + KY_grid**2
        K_sq[0, 0] = 1.0

        rho_fft = np.fft.fft2(rho - np.mean(rho))
        phi_fft = rho_fft / (eps * K_sq)
        phi_fft[0, 0] = 0.0
        phi_perturbation = np.real(np.fft.ifft2(phi_fft))

        dphi_dx, dphi_dy = np.gradient(phi_perturbation, dx, dy, edge_order=2)
        Ex = -dphi_dx
        Ey = -dphi_dy
        Ez = E_bg * np.ones_like(Ex)
        E_magnitude = np.sqrt(Ex**2 + Ey**2 + Ez**2)
        return E_magnitude, Ex, Ey

def simulate_telemetric_sherbrooke() -> None:
    print("=" * 75)
    print("SIMULATION INTÉGRÉE : MNT SHERBROOKE + ÉLECTROSTATIQUE + LANGEVIN (280k)")
    print("=" * 75)
    
    nx, ny = 100, 100
    elevation, X, Y = charger_relief_sherbrooke(nx, ny)
    urban_canopy = generate_urban_canopy(nx, ny, X, Y)
    dx = float(X[1, 0] - X[0, 0])
    dy = float(Y[0, 1] - Y[0, 0])

    window_buffer = SlidingWindowBuffer(max_len=15)
    
    depth_factor = 1.0 - (elevation - np.min(elevation)) / (np.max(elevation) - np.min(elevation) + 1e-6)
    rho = 1.0e-12 + 4.0e-11 * (np.clip(depth_factor, 0.0, 1.0) ** 2)

    mu = LITERATURE_PARAMETERS["ion_mobility"]
    D = LITERATURE_PARAMETERS["diffusion_coefficient"]
    dt = 0.5
    steps = 40

    last_E_mag = None

    for step in range(steps):
        E_mag, Ex, Ey = CoupledElectrostaticSolver.compute_electric_field(rho, dx, dy)
        last_E_mag = E_mag

        thermal_noise = np.random.normal(0, 1e-13, (nx, ny)) * urban_canopy

        drho_dx, drho_dy = np.gradient(rho, dx, dy, edge_order=2)
        drift_term = -mu * (Ex * drho_dx + Ey * drho_dy)
        diffusion_term = D * (np.gradient(drho_dx, dx, axis=0) + np.gradient(drho_dy, dy, axis=1))
        
        diffusion_resistance = 1.0 - (0.7 * urban_canopy)

        d_rho_dt = drift_term + diffusion_term + thermal_noise - (0.03 * rho * diffusion_resistance)
        rho += d_rho_dt * dt
        rho = np.maximum(rho, 1.0e-15)

        window_buffer.push(rho)
        if step % 10 == 0:
            print(f" -> Étape {step:02d} | Densité moyenne : {float(np.mean(rho)):.6e}")

    download_dir = "/sdcard/Download"
    os.makedirs(download_dir, exist_ok=True)
    filepath = os.path.join(download_dir, "sherbrooke_telemetrie_complete.png")

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    im0 = axes[0].imshow(elevation.T, extent=[X.min(), X.max(), Y.min(), Y.max()], origin='lower', cmap='terrain')
    axes[0].set_title("1. MNT Télémétrique Sherbrooke")
    plt.colorbar(im0, ax=axes[0], label="Altitude (m)")
    
    im1 = axes[1].imshow(urban_canopy.T, extent=[X.min(), X.max(), Y.min(), Y.max()], origin='lower', cmap='magma')
    axes[1].set_title("2. Empreinte Urbaine & Bâti (280k)")
    plt.colorbar(im1, ax=axes[1], label="Densité")
    
    im2 = axes[2].imshow(last_E_mag.T, extent=[X.min(), X.max(), Y.min(), Y.max()], origin='lower', cmap='plasma')
    axes[2].set_title("3. Champ Électrique & Langevin Couplés")
    plt.colorbar(im2, ax=axes[2], label="V/m")

    for ax in axes:
        ax.set_xlabel("Est-Ouest (m)")
        ax.set_ylabel("Nord-Sud (m)")
        ax.plot(-1000, -900, 'r^', markersize=8, label="Mont-Bellevue")
        ax.plot(0, 0, 'wo', markersize=5, label="Confluent (C-V)")
        ax.legend(loc="upper right", fontsize=8)

    plt.tight_layout()
    plt.savefig(filepath, dpi=300)
    plt.close()
    print(f"\n✓ Simulation intégrée réussie. Fichier : {filepath}")

if __name__ == "__main__":
    simulate_telemetric_sherbrooke()
