from __future__ import annotations

import os
import warnings
from typing import Any, Dict, Generator

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


warnings.filterwarnings("ignore", category=RuntimeWarning)


# ============================================================
# AXIOMS BASE LABS
# SHERBROOKE — RDCEA STREAMING
#
# Transport ionique 2D :
# - ions positifs et négatifs distincts
# - densité nette de charge
# - champ électrostatique spectral
# - advection vectorielle
# - diffusion conservative
# - dérive électrique conservative
# - puits de collecte
#
# ATTENTION :
# La topographie demeure synthétique.
# Le solveur électrostatique utilise des conditions périodiques.
# Ce module ne constitue pas un modèle CFD ni un modèle
# de perturbation précurseur d'un véhicule.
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
}


# ============================================================
# BUFFER STREAMING
# ============================================================

class SlidingWindowBuffer:

    def __init__(self, max_len: int = 20) -> None:
        if max_len < 1:
            raise ValueError("max_len doit être supérieur ou égal à 1.")

        self.max_len = max_len
        self.buffer: list[Dict[str, np.ndarray]] = []

    def push(
        self,
        n_positive: np.ndarray,
        n_negative: np.ndarray,
        charge_density: np.ndarray,
    ) -> None:

        state = {
            "n_positive": n_positive.copy(),
            "n_negative": n_negative.copy(),
            "charge_density": charge_density.copy(),
        }

        if len(self.buffer) >= self.max_len:
            self.buffer.pop(0)

        self.buffer.append(state)

    def get_stream_matrix(self) -> np.ndarray:

        if not self.buffer:
            return np.array([])

        return np.stack(
            [item["charge_density"] for item in self.buffer],
            axis=0,
        )

    def get_latest_state(self) -> Dict[str, np.ndarray] | None:

        if not self.buffer:
            return None

        return {
            key: value.copy()
            for key, value in self.buffer[-1].items()
        }


# ============================================================
# TOPOGRAPHIE SYNTHÉTIQUE
# ============================================================

class SherbrookeSyntheticTopography:

    def __init__(
        self,
        nx: int,
        ny: int,
        length_scale: float,
    ) -> None:

        if nx < 3 or ny < 3:
            raise ValueError("La grille doit comporter au moins 3 points par axe.")

        self.nx = nx
        self.ny = ny

        self.x = np.linspace(
            -length_scale / 2.0,
            length_scale / 2.0,
            nx,
        )

        self.y = np.linspace(
            -length_scale / 2.0,
            length_scale / 2.0,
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

        radius = np.sqrt(self.X**2 + self.Y**2)

        normalized_radius = np.clip(
            radius / (max(abs(self.x[0]), abs(self.x[-1]))),
            0.0,
            1.0,
        )

        minimum = MODEL_ASSUMPTIONS["basin_min_altitude"]
        maximum = MODEL_ASSUMPTIONS["plateau_max_altitude"]

        elevation = minimum + (
            maximum - minimum
        ) * normalized_radius**2

        return elevation

    def generate_collector_mask(self) -> np.ndarray:

        mask = np.zeros(
            (self.nx, self.ny),
            dtype=float,
        )

        half_width = MODEL_ASSUMPTIONS["collector_half_width"]

        cx = self.nx // 2
        cy = self.ny // 2

        x0 = max(0, cx - half_width)
        x1 = min(self.nx, cx + half_width)

        y0 = max(0, cy - half_width)
        y1 = min(self.ny, cy + half_width)

        mask[x0:x1, y0:y1] = 1.0

        return mask


# ============================================================
# OUTILS DIFFÉRENTIELS PÉRIODIQUES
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
            raise ValueError("La densité de charge doit être une matrice 2D.")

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

        charge_fluctuation = (
            charge_density - np.mean(charge_density)
        )

        charge_fft = np.fft.fft2(charge_fluctuation)

        potential_fft = np.zeros_like(
            charge_fft,
            dtype=complex,
        )

        nonzero = k_squared > 0.0

        # Équation de Poisson :
        # Laplacien(phi) = -rho_q / epsilon

        potential_fft[nonzero] = (
            charge_fft[nonzero]
            / (epsilon * k_squared[nonzero])
        )

        potential = np.real(
            np.fft.ifft2(potential_fft)
        )

        dphi_dx, dphi_dy = PeriodicGridOperators.gradient(
            potential,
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

        return E_magnitude, Ex, Ey, potential


# ============================================================
# TRANSPORT IONIQUE CONSERVATIF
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

        # Distribution initiale de charge nette.
        # Cette distribution est une hypothèse numérique,
        # pas une mesure atmosphérique.

        initial_charge = (
            1.0e-12
            + 4.0e-11 * np.clip(depth_factor, 0.0, 1.0)**2
        )

        q = LITERATURE_PARAMETERS["elementary_charge"]

        background = MODEL_ASSUMPTIONS[
            "background_ion_concentration"
        ]

        # rho_q = e(n+ - n-)
        #
        # On conserve une concentration positive pour
        # les deux populations.

        imbalance = initial_charge / (2.0 * q)

        n_positive = background + imbalance
        n_negative = background - imbalance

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
        diffusion = LITERATURE_PARAMETERS[
            "diffusion_coefficient"
        ]

        grad_x, grad_y = PeriodicGridOperators.gradient(
            concentration,
            dx,
            dy,
        )

        # Flux total :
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
    def simulate_step(
        n_positive: np.ndarray,
        n_negative: np.ndarray,
        Ex: np.ndarray,
        Ey: np.ndarray,
        collector_mask: np.ndarray,
        wind_x: np.ndarray,
        wind_y: np.ndarray,
        dx: float,
        dy: float,
        dt: float,
        sink_rate: float,
    ) -> tuple[np.ndarray, np.ndarray]:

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

        updated_positive = (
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

        updated_negative = (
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

        return updated_positive, updated_negative


# ============================================================
# MOTEUR STREAMING RDCEA
# ============================================================

def simulate_streaming_rdcea(
    nx: int = 64,
    ny: int = 64,
    steps: int = 40,
    dt: float = 0.5,
) -> Generator[Dict[str, Any], None, None]:

    if steps < 1:
        raise ValueError("steps doit être supérieur ou égal à 1.")

    if dt <= 0.0:
        raise ValueError("dt doit être strictement positif.")

    topo = SherbrookeSyntheticTopography(
        nx,
        ny,
        MODEL_ASSUMPTIONS["length_scale"],
    )

    elevation = topo.elevation_profile()
    collector_mask = topo.generate_collector_mask()

    dx = topo.dx
    dy = topo.dy

    n_positive, n_negative = (
        DynamicIonTransportSolver.initialize_ions(
            elevation
        )
    )

    wind_x = np.full(
        (nx, ny),
        MODEL_ASSUMPTIONS["wind_velocity_x"],
    )

    wind_y = np.full(
        (nx, ny),
        MODEL_ASSUMPTIONS["wind_velocity_y"],
    )

    sink_rate = MODEL_ASSUMPTIONS["collector_sink_rate"]

    buffer = SlidingWindowBuffer(max_len=15)

    q = LITERATURE_PARAMETERS["elementary_charge"]

    for step in range(steps):

        charge_density = q * (
            n_positive - n_negative
        )

        E_mag, Ex, Ey, potential = (
            CoupledElectrostaticSolver.compute_electric_field(
                charge_density,
                dx,
                dy,
            )
        )

        n_positive, n_negative = (
            DynamicIonTransportSolver.simulate_step(
                n_positive=n_positive,
                n_negative=n_negative,
                Ex=Ex,
                Ey=Ey,
                collector_mask=collector_mask,
                wind_x=wind_x,
                wind_y=wind_y,
                dx=dx,
                dy=dy,
                dt=dt,
                sink_rate=sink_rate,
            )
        )

        charge_density = q * (
            n_positive - n_negative
        )

        buffer.push(
            n_positive,
            n_negative,
            charge_density,
        )

        yield {
            "step": step,
            "mean_n_positive": float(np.mean(n_positive)),
            "mean_n_negative": float(np.mean(n_negative)),
            "mean_charge_density": float(np.mean(charge_density)),
            "mean_abs_charge_density": float(
                np.mean(np.abs(charge_density))
            ),
            "mean_E": float(np.mean(E_mag)),
            "max_E": float(np.max(E_mag)),
            "buffer_depth": len(buffer.buffer),
            "elevation": elevation,
            "E_mag": E_mag,
            "Ex": Ex,
            "Ey": Ey,
            "potential": potential,
            "charge_density": charge_density,
            "n_positive": n_positive,
            "n_negative": n_negative,
            "collector_mask": collector_mask,
            "x": topo.x,
            "y": topo.y,
        }


# ============================================================
# VISUALISATION
# ============================================================

def save_streaming_results(
    metrics: Dict[str, Any],
    filepath: str,
) -> None:

    x = metrics["x"]
    y = metrics["y"]

    extent = [
        x[0],
        x[-1],
        y[0],
        y[-1],
    ]

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(15, 9),
    )

    im0 = axes[0, 0].imshow(
        metrics["elevation"],
        extent=extent,
        origin="lower",
        cmap="terrain",
        aspect="auto",
    )

    axes[0, 0].set_title(
        "Topographie synthétique"
    )

    fig.colorbar(
        im0,
        ax=axes[0, 0],
        label="Altitude (m)",
    )

    im1 = axes[0, 1].imshow(
        metrics["n_positive"],
        extent=extent,
        origin="lower",
        cmap="viridis",
        aspect="auto",
    )

    axes[0, 1].set_title(
        "Ions positifs"
    )

    fig.colorbar(
        im1,
        ax=axes[0, 1],
        label="ions/m³",
    )

    im2 = axes[0, 2].imshow(
        metrics["n_negative"],
        extent=extent,
        origin="lower",
        cmap="plasma",
        aspect="auto",
    )

    axes[0, 2].set_title(
        "Ions négatifs"
    )

    fig.colorbar(
        im2,
        ax=axes[0, 2],
        label="ions/m³",
    )

    im3 = axes[1, 0].imshow(
        metrics["charge_density"],
        extent=extent,
        origin="lower",
        cmap="coolwarm",
        aspect="auto",
    )

    axes[1, 0].set_title(
        "Densité nette de charge"
    )

    fig.colorbar(
        im3,
        ax=axes[1, 0],
        label="C/m³",
    )

    im4 = axes[1, 1].imshow(
        metrics["E_mag"],
        extent=extent,
        origin="lower",
        cmap="inferno",
        aspect="auto",
    )

    axes[1, 1].set_title(
        "Magnitude du champ électrique"
    )

    fig.colorbar(
        im4,
        ax=axes[1, 1],
        label="V/m",
    )

    im5 = axes[1, 2].imshow(
        metrics["potential"],
        extent=extent,
        origin="lower",
        cmap="cividis",
        aspect="auto",
    )

    axes[1, 2].set_title(
        "Potentiel électrostatique"
    )

    fig.colorbar(
        im5,
        ax=axes[1, 2],
        label="V",
    )

    for ax in axes.flat:
        ax.set_xlabel("Est-Ouest (m)")
        ax.set_ylabel("Nord-Sud (m)")

    fig.suptitle(
        "RDCEA — Transport ionique et champ électrostatique",
        fontsize=13,
    )

    plt.tight_layout()
    plt.savefig(filepath, dpi=250)
    plt.close(fig)


# ============================================================
# EXÉCUTION
# ============================================================

def execute_streaming_protocol() -> None:

    print("=" * 75)
    print("AXIOMS BASE LABS — RDCEA STREAMING")
    print("TRANSPORT IONIQUE ET CHAMP ÉLECTROSTATIQUE")
    print("=" * 75)

    final_state = None

    for metrics in simulate_streaming_rdcea(
        nx=64,
        ny=64,
        steps=30,
        dt=0.5,
    ):

        print(
            f"Étape {metrics['step']:02d} | "
            f"n+ = {metrics['mean_n_positive']:.6e} ions/m³ | "
            f"n- = {metrics['mean_n_negative']:.6e} ions/m³ | "
            f"|rho| moyen = "
            f"{metrics['mean_abs_charge_density']:.6e} C/m³ | "
            f"E moyen = {metrics['mean_E']:.6e} V/m | "
            f"Tampon = {metrics['buffer_depth']}"
        )

        final_state = metrics

    if final_state is not None:

        download_dir = "/sdcard/Download"
        os.makedirs(download_dir, exist_ok=True)

        filepath = os.path.join(
            download_dir,
            "sherbrooke_rdcea_streaming.png",
        )

        save_streaming_results(
            final_state,
            filepath,
        )

        print()
        print("Image enregistrée :", filepath)


if __name__ == "__main__":
    execute_streaming_protocol()
