from __future__ import annotations

import os
from typing import Any

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


# ============================================================
# AXIOMS BASE LABS
# SHERBROOKE — RDCEA V4
#
# Transport ionique et électrostatique 2D.
# Deux scénarios :
# A : transport sans collecteur actif.
# B : transport avec puits de collecte.
#
# Topographie synthétique.
# Conditions électrostatiques périodiques.
# Modèle de récupération énergétique exploratoire.
#
# Ce module ne représente pas encore :
# - le MNT réel de Sherbrooke ;
# - la dynamique atmosphérique 3D ;
# - la perturbation de pression devant un véhicule ;
# - une validation expérimentale de récupération énergétique.
# ============================================================


LITERATURE_PARAMETERS = {
    "elementary_charge": 1.602176634e-19,
    "epsilon_0": 8.8541878128e-12,
    "air_permittivity_r": 1.00059,
    "ion_mobility": 1.4e-4,
    "diffusion_coefficient": 1.0e-5,
    "atmospheric_field_z": 120.0,
}

MODEL_ASSUMPTIONS = {
    "length_scale": 2000.0,
    "basin_min_altitude": 141.0,
    "plateau_max_altitude": 280.0,
    "wind_velocity_x": 3.5,
    "wind_velocity_y": 0.0,
    "background_ion_concentration": 2.0e8,
    "collector_sink_rate": 0.40,
    "collector_half_width": 12,
    "internal_resistance": 2.83e11,
}


# ============================================================
# OPÉRATEURS DIFFÉRENTIELS
# ============================================================

class PeriodicGridOperators:

    @staticmethod
    def gradient(
        field: np.ndarray,
        dx: float,
        dy: float,
    ) -> tuple[np.ndarray, np.ndarray]:

        grad_x = (
            np.roll(field, -1, axis=0)
            - np.roll(field, 1, axis=0)
        ) / (2.0 * dx)

        grad_y = (
            np.roll(field, -1, axis=1)
            - np.roll(field, 1, axis=1)
        ) / (2.0 * dy)

        return grad_x, grad_y

    @staticmethod
    def divergence(
        flux_x: np.ndarray,
        flux_y: np.ndarray,
        dx: float,
        dy: float,
    ) -> np.ndarray:

        div_x = (
            np.roll(flux_x, -1, axis=0)
            - np.roll(flux_x, 1, axis=0)
        ) / (2.0 * dx)

        div_y = (
            np.roll(flux_y, -1, axis=1)
            - np.roll(flux_y, 1, axis=1)
        ) / (2.0 * dy)

        return div_x + div_y


# ============================================================
# TOPOGRAPHIE SYNTHÉTIQUE V4
# ============================================================

class SherbrookeTopographyV4:

    def __init__(
        self,
        nx: int = 128,
        ny: int = 128,
    ) -> None:

        if nx < 3 or ny < 3:
            raise ValueError("La grille doit avoir au moins 3 points par axe.")

        self.nx = nx
        self.ny = ny

        self.length_scale = MODEL_ASSUMPTIONS["length_scale"]

        self.x = np.linspace(
            -self.length_scale / 2.0,
            self.length_scale / 2.0,
            nx,
        )

        self.y = np.linspace(
            -self.length_scale / 2.0,
            self.length_scale / 2.0,
            ny,
        )

        self.dx = float(self.x[1] - self.x[0])
        self.dy = float(self.y[1] - self.y[0])

        self.X, self.Y = np.meshgrid(
            self.x,
            self.y,
            indexing="ij",
        )

    def elevation_profile(self) -> np.ndarray:

        radius = np.sqrt(
            self.X**2 + self.Y**2
        )

        radius_max = max(
            abs(self.x[0]),
            abs(self.x[-1]),
        )

        normalized_radius = np.clip(
            radius / radius_max,
            0.0,
            1.0,
        )

        minimum = MODEL_ASSUMPTIONS["basin_min_altitude"]
        maximum = MODEL_ASSUMPTIONS["plateau_max_altitude"]

        return minimum + (
            maximum - minimum
        ) * normalized_radius**2

    def generate_collector_mask(self) -> np.ndarray:

        mask = np.zeros(
            (self.nx, self.ny),
            dtype=float,
        )

        cx = self.nx // 2
        cy = self.ny // 2

        half = MODEL_ASSUMPTIONS["collector_half_width"]

        mask[
            max(0, cx - half):min(self.nx, cx + half),
            max(0, cy - half):min(self.ny, cy + half),
        ] = 1.0

        return mask


# ============================================================
# SOLVEUR ÉLECTROSTATIQUE
# ============================================================

class CoupledElectrostaticSolver:

    @staticmethod
    def compute_electric_field(
        charge_density: np.ndarray,
        dx: float,
        dy: float,
        epsilon_r: float = LITERATURE_PARAMETERS["air_permittivity_r"],
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]:

        if charge_density.ndim != 2:
            raise ValueError("La densité de charge doit être 2D.")

        epsilon = (
            LITERATURE_PARAMETERS["epsilon_0"]
            * epsilon_r
        )

        nx, ny = charge_density.shape

        kx = 2.0 * np.pi * np.fft.fftfreq(nx, d=dx)
        ky = 2.0 * np.pi * np.fft.fftfreq(ny, d=dy)

        KX, KY = np.meshgrid(
            kx,
            ky,
            indexing="ij",
        )

        k_squared = KX**2 + KY**2

        rho_fluctuation = (
            charge_density - np.mean(charge_density)
        )

        rho_fft = np.fft.fft2(rho_fluctuation)

        phi_fft = np.zeros_like(
            rho_fft,
            dtype=complex,
        )

        nonzero = k_squared > 0.0

        # Laplacien(phi) = -rho / epsilon

        phi_fft[nonzero] = (
            rho_fft[nonzero]
            / (epsilon * k_squared[nonzero])
        )

        phi = np.real(
            np.fft.ifft2(phi_fft)
        )

        dphi_dx, dphi_dy = PeriodicGridOperators.gradient(
            phi,
            dx,
            dy,
        )

        Ex = -dphi_dx
        Ey = -dphi_dy

        Ez = np.full_like(
            Ex,
            LITERATURE_PARAMETERS["atmospheric_field_z"],
        )

        E_magnitude = np.sqrt(
            Ex**2 + Ey**2 + Ez**2
        )

        return E_magnitude, Ex, Ey, phi


# ============================================================
# TRANSPORT DES ESPÈCES IONIQUES
# ============================================================

class DynamicIonTransportSolver:

    @staticmethod
    def initialize_ions(
        elevation: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:

        minimum = float(np.min(elevation))
        maximum = float(np.max(elevation))

        depth_factor = 1.0 - (
            (elevation - minimum)
            / (maximum - minimum + 1e-12)
        )

        initial_charge = (
            1.0e-12
            + 4.0e-11
            * np.clip(depth_factor, 0.0, 1.0)**2
        )

        q = LITERATURE_PARAMETERS["elementary_charge"]

        background = MODEL_ASSUMPTIONS[
            "background_ion_concentration"
        ]

        imbalance = initial_charge / (2.0 * q)

        n_positive = background + imbalance
        n_negative = background - imbalance

        if np.any(n_negative < 0.0):
            raise ValueError(
                "La concentration initiale négative est non physique."
            )

        return n_positive, n_negative

    @staticmethod
    def compute_species_flux(
        concentration: np.ndarray,
        charge_sign: float,
        Ex: np.ndarray,
        Ey: np.ndarray,
        wind_x: np.ndarray,
        wind_y: np.ndarray,
        dx: float,
        dy: float,
    ) -> tuple[np.ndarray, np.ndarray]:

        mu = LITERATURE_PARAMETERS["ion_mobility"]
        diffusion = LITERATURE_PARAMETERS["diffusion_coefficient"]

        grad_x, grad_y = PeriodicGridOperators.gradient(
            concentration,
            dx,
            dy,
        )

        # J = n U + s mu n E - D grad(n)

        flux_x = (
            concentration * wind_x
            + charge_sign * mu * concentration * Ex
            - diffusion * grad_x
        )

        flux_y = (
            concentration * wind_y
            + charge_sign * mu * concentration * Ey
            - diffusion * grad_y
        )

        return flux_x, flux_y

    @staticmethod
    def update_species(
        concentration: np.ndarray,
        flux_x: np.ndarray,
        flux_y: np.ndarray,
        collector_mask: np.ndarray,
        dx: float,
        dy: float,
        dt: float,
        sink_rate: float,
    ) -> np.ndarray:

        divergence = PeriodicGridOperators.divergence(
            flux_x,
            flux_y,
            dx,
            dy,
        )

        sink = (
            sink_rate
            * collector_mask
            * concentration
        )

        updated = concentration + dt * (
            -divergence - sink
        )

        return np.maximum(updated, 0.0)

    @staticmethod
    def simulate_ion_dynamics(
        elevation: np.ndarray,
        collector_mask: np.ndarray,
        dx: float,
        dy: float,
        scenario: str = "A",
        steps: int = 40,
        dt: float = 0.5,
    ) -> np.ndarray:

        if scenario not in ("A", "B"):
            raise ValueError("scenario doit être A ou B.")

        if steps < 1 or dt <= 0.0:
            raise ValueError("steps et dt doivent être positifs.")

        n_positive, n_negative = (
            DynamicIonTransportSolver.initialize_ions(
                elevation
            )
        )

        nx, ny = elevation.shape

        wind_x = np.full(
            (nx, ny),
            MODEL_ASSUMPTIONS["wind_velocity_x"],
        )

        wind_y = np.full(
            (nx, ny),
            MODEL_ASSUMPTIONS["wind_velocity_y"],
        )

        sink_rate = (
            MODEL_ASSUMPTIONS["collector_sink_rate"]
            if scenario == "B"
            else 0.0
        )

        q = LITERATURE_PARAMETERS["elementary_charge"]

        for _ in range(steps):

            charge_density = q * (
                n_positive - n_negative
            )

            _, Ex, Ey, _ = (
                CoupledElectrostaticSolver.compute_electric_field(
                    charge_density,
                    dx,
                    dy,
                )
            )

            Jpx, Jpy = (
                DynamicIonTransportSolver.compute_species_flux(
                    n_positive,
                    +1.0,
                    Ex,
                    Ey,
                    wind_x,
                    wind_y,
                    dx,
                    dy,
                )
            )

            Jnx, Jny = (
                DynamicIonTransportSolver.compute_species_flux(
                    n_negative,
                    -1.0,
                    Ex,
                    Ey,
                    wind_x,
                    wind_y,
                    dx,
                    dy,
                )
            )

            n_positive = (
                DynamicIonTransportSolver.update_species(
                    n_positive,
                    Jpx,
                    Jpy,
                    collector_mask,
                    dx,
                    dy,
                    dt,
                    sink_rate,
                )
            )

            n_negative = (
                DynamicIonTransportSolver.update_species(
                    n_negative,
                    Jnx,
                    Jny,
                    collector_mask,
                    dx,
                    dy,
                    dt,
                    sink_rate,
                )
            )

        return q * (
            n_positive - n_negative
        )


# ============================================================
# RÉCUPÉRATION ÉNERGÉTIQUE — MODÈLE ÉQUIVALENT
# ============================================================

class EnergyHarvestingEngineV4:

    @staticmethod
    def evaluate_transient_harvest(
        E_mag: np.ndarray,
        distance: float = 0.8,
        r_int: float = MODEL_ASSUMPTIONS["internal_resistance"],
        c_store: float = 1e-6,
        time_steps: int = 100,
        dt: float = 1.0,
    ) -> Dict[str, Any]:

        if distance <= 0.0 or r_int <= 0.0 or c_store <= 0.0:
            raise ValueError(
                "distance, résistance et capacité doivent être positives."
            )

        if time_steps < 1 or dt <= 0.0:
            raise ValueError(
                "time_steps et dt doivent être positifs."
            )

        # Tension de Thévenin hypothétique.
        V_th = E_mag * distance

        # Puissance maximale théorique adaptée à une charge
        # résistive égale à la résistance interne.
        p_max = V_th**2 / (4.0 * r_int)

        # Modèle RC : résistance interne en série
        # avec le condensateur de stockage.

        voltage = np.zeros_like(
            E_mag,
            dtype=float,
        )

        history = []

        for _ in range(time_steps):

            dV_dt = (
                V_th - voltage
            ) / (r_int * c_store)

            voltage += dV_dt * dt

            current = (
                V_th - voltage
            ) / r_int

            power_load = current * voltage

            history.append(
                float(np.sum(power_load))
            )

        energy_stored = (
            0.5 * c_store * voltage**2
        )

        total_energy = float(
            np.sum(energy_stored)
        )

        total_area_nodes = E_mag.size

        return {
            "p_max_map": p_max,
            "p_max_total_mW": float(
                np.sum(p_max) * 1e3
            ),
            "voltage_capacitor_mean": float(
                np.mean(voltage)
            ),
            "total_energy_stored_mJ": (
                total_energy * 1e3
            ),
            "mean_power_stored_uW": (
                total_energy
                / (time_steps * dt)
                * 1e6
            ),
            "power_history_mW": [
                value * 1e3
                for value in history
            ],
            "total_energy_stored_J": total_energy,
            "node_count": total_area_nodes,
            "assumption": (
                "Source de Thévenin idéale hypothétique ; "
                "aucune puissance atmosphérique mesurée."
            ),
        }


# ============================================================
# VISUALISATION
# ============================================================

class RDCEAVisualizerV4:

    @staticmethod
    def save_results_map(
        x: np.ndarray,
        y: np.ndarray,
        elevation: np.ndarray,
        E_mag_A: np.ndarray,
        E_mag_B: np.ndarray,
        p_max_map: np.ndarray,
        filename: str = "sherbrooke_rdcea_v4.png",
    ) -> str:

        download_dir = "/sdcard/Download"
        os.makedirs(download_dir, exist_ok=True)

        filepath = os.path.join(
            download_dir,
            filename,
        )

        extent = [
            x[0],
            x[-1],
            y[0],
            y[-1],
        ]

        fig, axes = plt.subplots(
            2,
            2,
            figsize=(12, 10),
        )

        im0 = axes[0, 0].imshow(
            elevation,
            extent=extent,
            origin="lower",
            cmap="terrain",
            aspect="auto",
        )

        axes[0, 0].set_title(
            "1. Topographie synthétique"
        )

        fig.colorbar(
            im0,
            ax=axes[0, 0],
            label="Altitude (m)",
        )

        im1 = axes[0, 1].imshow(
            E_mag_A,
            extent=extent,
            origin="lower",
            cmap="viridis",
            aspect="auto",
        )

        axes[0, 1].set_title(
            "2. Champ électrique — scénario A"
        )

        fig.colorbar(
            im1,
            ax=axes[0, 1],
            label="V/m",
        )

        im2 = axes[1, 0].imshow(
            E_mag_B,
            extent=extent,
            origin="lower",
            cmap="plasma",
            aspect="auto",
        )

        axes[1, 0].set_title(
            "3. Champ électrique — scénario B"
        )

        fig.colorbar(
            im2,
            ax=axes[1, 0],
            label="V/m",
        )

        im3 = axes[1, 1].imshow(
            p_max_map * 1e6,
            extent=extent,
            origin="lower",
            cmap="inferno",
            aspect="auto",
        )

        axes[1, 1].set_title(
            "4. Puissance théorique maximale"
        )

        fig.colorbar(
            im3,
            ax=axes[1, 1],
            label="µW par nœud",
        )

        for ax in axes.flat:
            ax.set_xlabel("Est-Ouest (m)")
            ax.set_ylabel("Nord-Sud (m)")

        fig.suptitle(
            "RDCEA V4 — Transport ionique et bilan énergétique hypothétique"
        )

        plt.tight_layout()
        plt.savefig(filepath, dpi=250)
        plt.close(fig)

        return filepath


# ============================================================
# PROTOCOLE V4
# ============================================================

def execute_rdcea_v4_protocol() -> Dict[str, Any]:

    print("=" * 75)
    print("AXIOMS BASE LABS — SHERBROOKE RDCEA V4")
    print("=" * 75)

    topo = SherbrookeTopographyV4(
        nx=64,
        ny=64,
    )

    elevation = topo.elevation_profile()
    collector_mask = topo.generate_collector_mask()

    rho_A = DynamicIonTransportSolver.simulate_ion_dynamics(
        elevation=elevation,
        collector_mask=collector_mask,
        dx=topo.dx,
        dy=topo.dy,
        scenario="A",
    )

    E_mag_A, _, _, _ = (
        CoupledElectrostaticSolver.compute_electric_field(
            rho_A,
            topo.dx,
            topo.dy,
        )
    )

    rho_B = DynamicIonTransportSolver.simulate_ion_dynamics(
        elevation=elevation,
        collector_mask=collector_mask,
        dx=topo.dx,
        dy=topo.dy,
        scenario="B",
    )

    E_mag_B, _, _, _ = (
        CoupledElectrostaticSolver.compute_electric_field(
            rho_B,
            topo.dx,
            topo.dy,
        )
    )

    harvest_metrics = (
        EnergyHarvestingEngineV4.evaluate_transient_harvest(
            E_mag_B,
        )
    )

    filepath = RDCEAVisualizerV4.save_results_map(
        x=topo.x,
        y=topo.y,
        elevation=elevation,
        E_mag_A=E_mag_A,
        E_mag_B=E_mag_B,
        p_max_map=harvest_metrics["p_max_map"],
        filename="sherbrooke_rdcea_v4.png",
    )

    print(
        "Scénario A — champ moyen : "
        f"{np.mean(E_mag_A):.6e} V/m"
    )

    print(
        "Scénario B — champ moyen : "
        f"{np.mean(E_mag_B):.6e} V/m"
    )

    print(
        "Énergie stockée simulée : "
        f"{harvest_metrics['total_energy_stored_mJ']:.6e} mJ"
    )

    print(
        "Puissance maximale théorique : "
        f"{harvest_metrics['p_max_total_mW']:.6e} mW"
    )

    print("Image enregistrée :", filepath)

    return {
        "rho_A": rho_A,
        "rho_B": rho_B,
        "E_mag_A": E_mag_A,
        "E_mag_B": E_mag_B,
        "harvest_metrics": harvest_metrics,
        "image_path": filepath,
    }


if __name__ == "__main__":
    execute_rdcea_v4_protocol()
