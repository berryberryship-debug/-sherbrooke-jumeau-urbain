from __future__ import annotations

import matplotlib
matplotlib.use('Agg') # Force le mode sans interface graphique
import numpy as np
import matplotlib.pyplot as plt
import os
from typing import Dict, Tuple, Any, Generator
import warnings

warnings.filterwarnings("ignore", category=RuntimeWarning)

LITERATURE_PARAMETERS = {
    "atmospheric_field_z": 120.0,
    "ion_mobility": 1.4e-4,
    "air_permittivity_r": 1.00059,
    "diffusion_coefficient": 1.0e-5,
}

MODEL_ASSUMPTIONS = {
    "length_scale": 2000.0,
    "basin_min_altitude": 141.0,
    "plateau_max_altitude": 280.0,
    "internal_resistance": 2.83e11,
    "wind_velocity_base": 3.5,
}

class SlidingWindowBuffer:
    def __init__(self, max_len: int = 20) -> None:
        self.max_len = max_len
        self.buffer: list[np.ndarray] = []

    def push(self, data: np.ndarray) -> None:
        if len(self.buffer) >= self.max_len:
            self.buffer.pop(0)
        self.buffer.append(data.copy())

    def get_stream_matrix(self) -> np.ndarray:
        if not self.buffer:
            return np.array([])
        return np.stack(self.buffer, axis=0)

class DynamicInteractionMask:
    @staticmethod
    def compute_adaptive_sink(
        elevation: np.ndarray, 
        base_mask: np.ndarray, 
        gradient_factor: float
    ) -> np.ndarray:
        grad_x = np.gradient(elevation, axis=0)
        dynamic_mask = base_mask * (1.0 + gradient_factor * grad_x)
        return np.clip(dynamic_mask, 0.0, 1.0)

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

def simulate_streaming_rdcea(nx: int = 64, ny: int = 64, steps: int = 40) -> Generator[Dict[str, Any], None, None]:
    length_scale = MODEL_ASSUMPTIONS["length_scale"]
    x = np.linspace(-length_scale / 2.0, length_scale / 2.0, nx)
    y = np.linspace(-length_scale / 2.0, length_scale / 2.0, ny)
    dx, dy = float(x[1] - x[0]), float(y[1] - y[0])

    Xg, Yg = np.meshgrid(x, y, indexing="ij")
    r_norm = np.clip(np.sqrt(Xg**2 + Yg**2) / (length_scale / 2.0), 0.0, 1.0)
    elevation = MODEL_ASSUMPTIONS["basin_min_altitude"] + (
        MODEL_ASSUMPTIONS["plateau_max_altitude"] - MODEL_ASSUMPTIONS["basin_min_altitude"]
    ) * (r_norm ** 2)

    base_mask = np.zeros((nx, ny), dtype=float)
    base_mask[nx // 2 - 12 : nx // 2 + 12, ny // 2 - 12 : ny // 2 + 12] = 1.0

    window_buffer = SlidingWindowBuffer(max_len=15)
    
    depth_factor = 1.0 - (elevation - np.min(elevation)) / (np.max(elevation) - np.min(elevation) + 1e-6)
    rho = 1.0e-12 + 4.0e-11 * (np.clip(depth_factor, 0.0, 1.0) ** 2)

    mu = LITERATURE_PARAMETERS["ion_mobility"]
    D = LITERATURE_PARAMETERS["diffusion_coefficient"]
    v_wind = MODEL_ASSUMPTIONS["wind_velocity_base"]
    dt = 0.5

    last_E_mag = None

    for step in range(steps):
        grad_factor = 0.02 * np.sin(step * 0.15)
        adaptive_mask = DynamicInteractionMask.compute_adaptive_sink(elevation, base_mask, grad_factor)

        E_mag, Ex, Ey = CoupledElectrostaticSolver.compute_electric_field(rho, dx, dy)
        last_E_mag = E_mag

        drho_dx, drho_dy = np.gradient(rho, dx, dy, edge_order=2)
        drift_term = -mu * (Ex * drho_dx + Ey * drho_dy)
        diffusion_term = D * (np.gradient(drho_dx, dx, axis=0) + np.gradient(drho_dy, dy, axis=1))
        advection_term = -v_wind * drho_dx
        collector_sink = -0.40 * adaptive_mask * rho / dt

        d_rho_dt = drift_term + diffusion_term + advection_term + collector_sink
        rho += d_rho_dt * dt
        rho = np.maximum(rho, 1.0e-15)

        window_buffer.push(rho)

        yield {
            "step": step,
            "mean_rho": float(np.mean(rho)),
            "buffer_depth": len(window_buffer.buffer),
            "elevation": elevation,
            "E_mag": last_E_mag,
            "x": x,
            "y": y
        }

def execute_streaming_protocol() -> None:
    print("=" * 75)
    print("PROTOCOLE RDCEA-V4 — FLUX STREAMING, TAMPON & MASQUE DYNAMIQUE")
    print("=" * 75)

    final_state = None
    for metrics in simulate_streaming_rdcea(nx=64, ny=64, steps=30):
        print(f" -> Étape {metrics['step']:02d} | Densité ionique moyenne : {metrics['mean_rho']:.6e} | Tampon actif : {metrics['buffer_depth']}")
        final_state = metrics

    if final_state:
        download_dir = "/sdcard/Download"
        os.makedirs(download_dir, exist_ok=True)
        filepath = os.path.join(download_dir, "sherbrooke_rdcea_streaming.png")

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        im0 = axes[0].imshow(final_state["elevation"], extent=[final_state["x"][0], final_state["x"][-1], final_state["y"][0], final_state["y"][-1]], origin="lower", cmap="terrain", aspect="auto")
        axes[0].set_title("Topographie Vallée (Sherbrooke)")
        plt.colorbar(im0, ax=axes[0], label="Altitude (m)")

        im1 = axes[1].imshow(final_state["E_mag"], extent=[final_state["x"][0], final_state["x"][-1], final_state["y"][0], final_state["y"][-1]], origin="lower", cmap="plasma", aspect="auto")
        axes[1].set_title("Champ Électrique Dynamique (Stream Final)")
        plt.colorbar(im1, ax=axes[1], label="V/m")

        for ax in axes:
            ax.set_xlabel("Est-Ouest (m)")
            ax.set_ylabel("Nord-Sud (m)")

        plt.tight_layout()
        plt.savefig(filepath, dpi=300)
        plt.close()
        print(f"\n✓ Image de simulation par flux enregistrée dans : {filepath}")

if __name__ == "__main__":
    execute_streaming_protocol()
