
from __future__ import annotations

import os
from typing import Tuple, Dict, Any

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


# ============================================================
# AXIOMS BASE LABS
# SHERBROOKE — TÉLÉMÉTRIE COMPLÈTE
#
# Géométrie synthétique + électrostatique + dynamique
# stochastique de charge.
#
# ATTENTION : le relief n'est pas un MNT LiDAR réel.
# Le modèle ne constitue pas un calcul CFD.
# ============================================================

LITERATURE_PARAMETERS = {
    "epsilon_0": 8.8541878128e-12,
    "air_permittivity_r": 1.00059,
    "elementary_charge": 1.602176634e-19,
    "ion_mobility": 1.4e-4,
    "diffusion_coefficient": 1.0e-5,
    "atmospheric_field_z": 120.0,
}

MODEL_ASSUMPTIONS = {
    "terrain_length": 6000.0,
    "basin_altitude": 141.0,
    "plateau_altitude": 280.0,
    "wind_x": 3.5,
    "wind_y": 0.0,
    "background_ion_density": 2.0e8,
    "initial_charge_scale": 1.0e-12,
    "langevin_amplitude": 1.0e-14,
    "sink_rate": 0.03,
    "seed": 130,
}


class SlidingWindowBuffer:
    def __init__(self, max_len: int = 20) -> None:
        if max_len < 1:
            raise ValueError("max_len doit être positif.")
        self.max_len = max_len
        self.buffer: list[np.ndarray] = []

    def push(self, data: np.ndarray) -> None:
        if len(self.buffer) >= self.max_len:
            self.buffer.pop(0)
        self.buffer.append(data.copy())

    def get_stream_matrix(self) -> np.ndarray:
        if not self.buffer:
            return np.empty((0,))
        return np.stack(self.buffer, axis=0)


def charger_relief_sherbrooke(
    nx: int,
    ny: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:

    if nx < 3 or ny < 3:
        raise ValueError("La grille doit avoir au moins 3 points par axe.")

    L = MODEL_ASSUMPTIONS["terrain_length"]

    x = np.linspace(-L / 2.0, L / 2.0, nx)
    y = np.linspace(-L / 2.0, L / 2.0, ny)

    X, Y = np.meshgrid(x, y, indexing="ij")

    # Géométrie illustrative uniquement.
    elevation = np.full((nx, ny), 200.0)

    gorge_magog = np.exp(
        -((Y - 0.4 * X) ** 2) / (2.0 * 350.0**2)
    ) * (X < 800.0)

    gorge_saint_francois = np.exp(
        -((X + 0.3 * Y) ** 2) / (2.0 * 450.0**2)
    )

    network = np.clip(
        gorge_magog + gorge_saint_francois,
        0.0,
        1.0,
    )

    elevation -= 75.0 * network

    mont_bellevue = np.exp(
        -(
            (X + 1000.0)**2
            + (Y + 900.0)**2
        ) / (2.0 * 500.0**2)
    )

    elevation += 160.0 * mont_bellevue

    return elevation, X, Y


def generate_urban_canopy(
    nx: int,
    ny: int,
    X: np.ndarray,
    Y: np.ndarray,
) -> np.ndarray:

    downtown = np.exp(
        -(X**2 + Y**2) / (2.0 * 800.0**2)
    )

    suburbs = 0.5 * np.exp(
        -(X**2 + Y**2) / (2.0 * 2500.0**2)
    )

    rng = np.random.default_rng(42)
    noise = rng.random((nx, ny))

    try:
        from scipy.ndimage import gaussian_filter
        noise = gaussian_filter(noise, sigma=1.0)
    except ImportError:
        pass

    return np.clip(
        downtown + suburbs + 0.2 * noise - 0.1,
        0.0,
        1.0,
    )


class CoupledElectrostaticSolver:

    @staticmethod
    def compute_electric_field(
        rho: np.ndarray,
        dx: float,
        dy: float,
        epsilon_r: float = LITERATURE_PARAMETERS["air_permittivity_r"],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:

        if rho.ndim != 2:
            raise ValueError("rho doit être une matrice 2D.")

        eps = (
            LITERATURE_PARAMETERS["epsilon_0"]
            * epsilon_r
        )

        nx, ny = rho.shape

        kx = 2.0 * np.pi * np.fft.fftfreq(nx, d=dx)
        ky = 2.0 * np.pi * np.fft.fftfreq(ny, d=dy)

        KX, KY = np.meshgrid(kx, ky, indexing="ij")
        k2 = KX**2 + KY**2

        rho_fft = np.fft.fft2(rho - np.mean(rho))

        phi_fft = np.zeros_like(rho_fft, dtype=complex)
        valid = k2 > 0.0

        # Laplacien(phi) = -rho / epsilon
        phi_fft[valid] = rho_fft[valid] / (eps * k2[valid])

        phi = np.real(np.fft.ifft2(phi_fft))

        dphi_dx = (
            np.roll(phi, -1, axis=0)
            - np.roll(phi, 1, axis=0)
        ) / (2.0 * dx)

        dphi_dy = (
            np.roll(phi, -1, axis=1)
            - np.roll(phi, 1, axis=1)
        ) / (2.0 * dy)

        Ex = -dphi_dx
        Ey = -dphi_dy

        Ez = np.full_like(
            Ex,
            LITERATURE_PARAMETERS["atmospheric_field_z"],
        )

        magnitude = np.sqrt(Ex**2 + Ey**2 + Ez**2)

        return magnitude, Ex, Ey, phi


def simulate_telemetric_sherbrooke(
    nx: int = 100,
    ny: int = 100,
    steps: int = 40,
    dt: float = 0.5,
    seed: int | None = None,
) -> Dict[str, Any]:

    if steps < 1 or dt <= 0.0:
        raise ValueError("steps et dt doivent être positifs.")

    elevation, X, Y = charger_relief_sherbrooke(nx, ny)
    canopy = generate_urban_canopy(nx, ny, X, Y)

    dx = float(X[1, 0] - X[0, 0])
    dy = float(Y[0, 1] - Y[0, 0])

    rng = np.random.default_rng(
        MODEL_ASSUMPTIONS["seed"] if seed is None else seed
    )

    buffer = SlidingWindowBuffer(max_len=15)

    # Densité nette de charge initiale.
    # La distribution est hypothétique.
    depth = 1.0 - (
        (elevation - elevation.min())
        / (elevation.max() - elevation.min() + 1e-12)
    )

    rho = (
        MODEL_ASSUMPTIONS["initial_charge_scale"]
        + 4.0e-11 * np.clip(depth, 0.0, 1.0)**2
    )

    mu = LITERATURE_PARAMETERS["ion_mobility"]
    D = LITERATURE_PARAMETERS["diffusion_coefficient"]

    wind_x = MODEL_ASSUMPTIONS["wind_x"]
    wind_y = MODEL_ASSUMPTIONS["wind_y"]

    sigma = MODEL_ASSUMPTIONS["langevin_amplitude"]
    sink_rate = MODEL_ASSUMPTIONS["sink_rate"]

    for step in range(steps):

        E_mag, Ex, Ey, phi = (
            CoupledElectrostaticSolver.compute_electric_field(
                rho, dx, dy
            )
        )

        grad_x = (
            np.roll(rho, -1, axis=0)
            - np.roll(rho, 1, axis=0)
        ) / (2.0 * dx)

        grad_y = (
            np.roll(rho, -1, axis=1)
            - np.roll(rho, 1, axis=1)
        ) / (2.0 * dy)

        laplacian = (
            (
                np.roll(rho, -1, axis=0)
                - 2.0 * rho
                + np.roll(rho, 1, axis=0)
            ) / dx**2
            +
            (
                np.roll(rho, -1, axis=1)
                - 2.0 * rho
                + np.roll(rho, 1, axis=1)
            ) / dy**2
        )

        # Approximation de transport de charge.
        # Elle ne remplace pas un modèle à deux espèces ioniques.
        drift = -mu * (Ex * grad_x + Ey * grad_y)

        advection = -(
            wind_x * grad_x
            + wind_y * grad_y
        )

        diffusion = D * laplacian

        # Bruit de Langevin discretisé avec sqrt(dt).
        # sigma est un paramètre de modèle, non une mesure.
        stochastic = (
            sigma
            * canopy
            * rng.normal(size=(nx, ny))
            / np.sqrt(dt)
        )

        sink = sink_rate * (
            1.0 - 0.7 * canopy
        ) * rho

        rho += dt * (
            drift
            + advection
            + diffusion
            - sink
        ) + stochastic * np.sqrt(dt)

        rho = np.maximum(rho, 1.0e-15)

        buffer.push(rho)

        if step % 10 == 0:
            print(
                f"Étape {step:02d} | "
                f"Charge moyenne : {np.mean(rho):.6e} C/m³"
            )

    E_mag, Ex, Ey, phi = (
        CoupledElectrostaticSolver.compute_electric_field(
            rho, dx, dy
        )
    )

    return {
        "elevation": elevation,
        "canopy": canopy,
        "rho": rho,
        "E_mag": E_mag,
        "Ex": Ex,
        "Ey": Ey,
        "potential": phi,
        "buffer": buffer.get_stream_matrix(),
        "X": X,
        "Y": Y,
        "dx": dx,
        "dy": dy,
    }


def save_telemetry_results(
    results: Dict[str, Any],
    filepath: str,
) -> None:

    X = results["X"]
    Y = results["Y"]

    fig, axes = plt.subplots(2, 2, figsize=(13, 10))

    fields = [
        (results["elevation"], "Relief synthétique", "Altitude (m)", "terrain"),
        (results["canopy"], "Indice de couverture urbaine synthétique", "Indice", "magma"),
        (results["rho"], "Densité nette de charge", "C/m³", "coolwarm"),
        (results["E_mag"], "Magnitude du champ électrique", "V/m", "plasma"),
    ]

    for ax, (field, title, label, cmap) in zip(axes.flat, fields):
        im = ax.imshow(
            field.T,
            extent=[X.min(), X.max(), Y.min(), Y.max()],
            origin="lower",
            cmap=cmap,
            aspect="equal",
        )
        ax.set_title(title)
        ax.set_xlabel("Est-Ouest (m)")
        ax.set_ylabel("Nord-Sud (m)")
        fig.colorbar(im, ax=ax, label=label)

    fig.suptitle(
        "Sherbrooke — télémétrie électrostatique exploratoire"
    )

    plt.tight_layout()
    plt.savefig(filepath, dpi=250)
    plt.close(fig)


def execute_protocol() -> None:

    print("=" * 72)
    print("SHERBROOKE — TÉLÉMÉTRIE ÉLECTROSTATIQUE")
    print("=" * 72)

    results = simulate_telemetric_sherbrooke()

    download_dir = "/sdcard/Download"
    os.makedirs(download_dir, exist_ok=True)

    filepath = os.path.join(
        download_dir,
        "sherbrooke_telemetrie_complete.png",
    )

    save_telemetry_results(results, filepath)

    print("Champ électrique moyen :", np.mean(results["E_mag"]), "V/m")
    print("Charge nette moyenne :", np.mean(results["rho"]), "C/m³")
    print("États conservés :", results["buffer"].shape[0])
    print("Image :", filepath)


if __name__ == "__main__":
    execute_protocol()
