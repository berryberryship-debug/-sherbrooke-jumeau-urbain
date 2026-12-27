from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
import os
from typing import Dict, Tuple, Any
import warnings

warnings.filterwarnings("ignore", category=RuntimeWarning)

LITERATURE_PARAMETERS = {
    "atmospheric_field_z": 120.0,
    "ion_mobility": 1.4e-4,
    "air_permittivity_r": 1.00059,
    "elementary_charge": 1.60217663e-19,
    "diffusion_coefficient": 1.0e-5,
}

MODEL_ASSUMPTIONS = {
    "length_scale": 2000.0,
    "basin_min_altitude": 141.0,
    "plateau_max_altitude": 280.0,
    "internal_resistance": 2.83e11,
    "wind_velocity_base": 3.5,
    "collector_sink_rate": 0.40,
}

class SherbrookeTopographyV4:
    def __init__(self, nx: int = 128, ny: int = 128) -> None:
        self.nx = nx
        self.ny = ny
        self.length_scale = MODEL_ASSUMPTIONS["length_scale"]
        self.x = np.linspace(-self.length_scale / 2.0, self.length_scale / 2.0, nx)
        self.y = np.linspace(-self.length_scale / 2.0, self.length_scale / 2.0, ny)
        self.dx = float(self.x[1] - self.x[0])
        self.dy = float(self.y[1] - self.y[0])

    def elevation_profile(self) -> np.ndarray:
        Xg, Yg = np.meshgrid(self.x, self.y, indexing="ij")
        r_norm = np.clip(np.sqrt(Xg**2 + Yg**2) / (self.length_scale / 2.0), 0.0, 1.0)
        return MODEL_ASSUMPTIONS["basin_min_altitude"] + (
            MODEL_ASSUMPTIONS["plateau_max_altitude"] - MODEL_ASSUMPTIONS["basin_min_altitude"]
        ) * (r_norm ** 2)

    def generate_collector_mask(self) -> np.ndarray:
        mask = np.zeros((self.nx, self.ny), dtype=float)
        cx, cy = self.nx // 2, self.ny // 2
        mask[cx - 12 : cx + 12, cy - 12 : cy + 12] = 1.0
        return mask

class CoupledElectrostaticSolver:
    @staticmethod
    def compute_electric_field(
        rho: np.ndarray,
        dx: float,
        dy: float,
        epsilon_r: float = LITERATURE_PARAMETERS["air_permittivity_r"]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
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
        return E_magnitude, Ex, Ey, phi_perturbation

class DynamicIonTransportSolver:
    @staticmethod
    def simulate_ion_dynamics(
        elevation: np.ndarray,
        collector_mask: np.ndarray,
        dx: float,
        dy: float,
        scenario: str = "A",
        steps: int = 40,
        dt: float = 0.5
    ) -> np.ndarray:
        nx, ny = elevation.shape
        depth_factor = 1.0 - (elevation - np.min(elevation)) / (np.max(elevation) - np.min(elevation) + 1e-6)
        rho = 1.0e-12 + 4.0e-11 * (np.clip(depth_factor, 0.0, 1.0) ** 2)
        mu = LITERATURE_PARAMETERS["ion_mobility"]
        D = LITERATURE_PARAMETERS["diffusion_coefficient"]
        v_wind = MODEL_ASSUMPTIONS["wind_velocity_base"]
        sink_rate = MODEL_ASSUMPTIONS["collector_sink_rate"] if scenario == "B" else 0.0

        for _ in range(steps):
            E_mag, Ex, Ey, _ = CoupledElectrostaticSolver.compute_electric_field(rho, dx, dy)
            drho_dx, drho_dy = np.gradient(rho, dx, dy, edge_order=2)
            drift_term = -mu * (Ex * drho_dx + Ey * drho_dy)
            diffusion_term = D * (np.gradient(drho_dx, dx, axis=0) + np.gradient(drho_dy, dy, axis=1))
            advection_term = -v_wind * drho_dx
            collector_sink = -sink_rate * collector_mask * rho / dt
            d_rho_dt = drift_term + diffusion_term + advection_term + collector_sink
            rho += d_rho_dt * dt
            rho = np.maximum(rho, 1.0e-15)
        return rho

class EnergyHarvestingEngineV4:
    @staticmethod
    def evaluate_transient_harvest(
        E_mag: np.ndarray,
        distance: float = 0.8,
        r_int: float = MODEL_ASSUMPTIONS["internal_resistance"],
        c_store: float = 1e-6,
        time_steps: int = 100,
        dt: float = 1.0
    ) -> Dict[str, Any]:
        V_th = E_mag * distance
        p_max = (V_th ** 2) / (4.0 * r_int)
        nx, ny = E_mag.shape
        V_capacitor = np.zeros((nx, ny), dtype=float)
        I_eq = V_th / r_int
        power_instantaneous_history = []

        for _ in range(time_steps):
            dV = (I_eq - (V_capacitor / r_int)) * (dt / c_store)
            V_capacitor += dV
            p_inst = (V_capacitor ** 2) / r_int
            power_instantaneous_history.append(float(np.sum(p_inst)))

        energy_stored = 0.5 * c_store * (V_capacitor ** 2)
        total_energy_joules = float(np.sum(energy_stored))
        return {
            "p_max_map": p_max,
            "p_max_total_mW": float(np.sum(p_max) * 1e3),
            "voltage_capacitor_mean": float(np.mean(V_capacitor)),
            "total_energy_stored_mJ": total_energy_joules * 1e3,
            "mean_power_stored_uW": (total_energy_joules / (time_steps * dt)) * 1e6,
            "power_history_mW": [p * 1e3 for p in power_instantaneous_history]
        }

class RDCEAVisualizerV4:
    @staticmethod
    def save_results_map(
        x: np.ndarray,
        y: np.ndarray,
        elevation: np.ndarray,
        E_mag_A: np.ndarray,
        E_mag_B: np.ndarray,
        p_max_map: np.ndarray,
        filename: str = "sherbrooke_rdcea_v4.png"
    ) -> None:
        download_dir = "/sdcard/Download"
        if not os.path.exists(download_dir):
            os.makedirs(download_dir, exist_ok=True)
        filepath = os.path.join(download_dir, filename)

        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        im0 = axes[0, 0].imshow(elevation, extent=[x[0], x[-1], y[0], y[-1]], origin="lower", cmap="terrain", aspect="auto")
        axes[0, 0].set_title("1. Topographie Vallée (Sherbrooke)")
        plt.colorbar(im0, ax=axes[0, 0], label="Altitude (m)")

        im1 = axes[0, 1].imshow(E_mag_A, extent=[x[0], x[-1], y[0], y[-1]], origin="lower", cmap="viridis", aspect="auto")
        axes[0, 1].set_title("2. Champ Électrique Scénario A (Ref)")
        plt.colorbar(im1, ax=axes[0, 1], label="V/m")

        im2 = axes[1, 0].imshow(E_mag_B, extent=[x[0], x[-1], y[0], y[-1]], origin="lower", cmap="plasma", aspect="auto")
        axes[1, 0].set_title("3. Champ Électrique Scénario B (RDCEA)")
        plt.colorbar(im2, ax=axes[1, 0], label="V/m")

        im3 = axes[1, 1].imshow(p_max_map * 1e6, extent=[x[0], x[-1], y[0], y[-1]], origin="lower", cmap="inferno", aspect="auto")
        axes[1, 1].set_title("4. Puissance Extractible P_max (µW/nœud)")
        plt.colorbar(im3, ax=axes[1, 1], label="µW")

        for ax in axes.flat:
            ax.set_xlabel("Est-Ouest (m)")
            ax.set_ylabel("Nord-Sud (m)")

        plt.tight_layout()
        plt.savefig(filepath, dpi=300)
        plt.close()

def execute_rdcea_v4_protocol() -> None:
    topo = SherbrookeTopographyV4(nx=64, ny=64)
    elevation = topo.elevation_profile()
    collector_mask = topo.generate_collector_mask()

    rho_A = DynamicIonTransportSolver.simulate_ion_dynamics(elevation, collector_mask, topo.dx, topo.dy, scenario="A")
    E_mag_A, _, _, _ = CoupledElectrostaticSolver.compute_electric_field(rho_A, topo.dx, topo.dy)

    rho_B = DynamicIonTransportSolver.simulate_ion_dynamics(elevation, collector_mask, topo.dx, topo.dy, scenario="B")
    E_mag_B, _, _, _ = CoupledElectrostaticSolver.compute_electric_field(rho_B, topo.dx, topo.dy)

    harvest_metrics = EnergyHarvestingEngineV4.evaluate_transient_harvest(E_mag_B)

    RDCEAVisualizerV4.save_results_map(
        x=topo.x,
        y=topo.y,
        elevation=elevation,
        E_mag_A=E_mag_A,
        E_mag_B=E_mag_B,
        p_max_map=harvest_metrics['p_max_map'],
        filename="sherbrooke_rdcea_v4.png"
    )
    print("Script exécuté et fichier image généré dans /sdcard/Download/")

if __name__ == "__main__":
    execute_rdcea_v4_protocol()
