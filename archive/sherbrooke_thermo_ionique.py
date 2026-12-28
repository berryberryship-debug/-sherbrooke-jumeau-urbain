
from __future__ import annotations

import os
from typing import Dict, Any

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


# ============================================================
# AXIOMS BASE LABS
# SHERBROOKE — THERMO-IONIQUE
#
# Modèle 2D exploratoire :
# - perturbation de pression émise par une source mobile ;
# - propagation de cette perturbation en avant ;
# - vitesse de fluide induite par le gradient de pression ;
# - champ thermique imposé ;
# - transport d'une concentration ionique passive.
#
# Ce modèle ne simule pas un véhicule réel ni une rue
# géométriquement relevée.
# ============================================================

PARAMETERS = {
    "air_density": 1.204,
    "air_gamma": 1.4,
    "air_gas_constant": 287.05,
    "temperature_reference": 293.15,
    "ion_diffusion": 1.0e-5,
    "ion_background": 100.0,
    "vehicle_speed": 0.8,
    "vehicle_source_amplitude": 3.0,
    "vehicle_source_width": 2.0,
    "thermal_diffusivity": 0.2,
    "thermal_amplitude": 15.0,
    "thermal_width": 15.0,
    "ion_sink_coefficient": 0.015,
}


class UrbanThermoIonModel:

    def __init__(
        self,
        nx: int = 150,
        ny: int = 60,
        length: float = 300.0,
        width: float = 60.0,
        dt: float = 0.01,
        steps: int = 1000,
    ) -> None:

        if nx < 5 or ny < 5:
            raise ValueError("Grille trop petite.")

        if dt <= 0.0 or steps < 1:
            raise ValueError("dt et steps doivent être positifs.")

        self.nx = nx
        self.ny = ny
        self.dt = dt
        self.steps = steps

        self.x = np.linspace(0.0, length, nx)
        self.y = np.linspace(-width / 2.0, width / 2.0, ny)

        self.dx = float(self.x[1] - self.x[0])
        self.dy = float(self.y[1] - self.y[0])

        self.X, self.Y = np.meshgrid(
            self.x,
            self.y,
            indexing="ij",
        )

        self.rho_air = PARAMETERS["air_density"]

        # Température ambiante imposée.
        # Elle représente un profil de scénario, pas une mesure IR.
        self.temperature = (
            PARAMETERS["temperature_reference"]
            + PARAMETERS["thermal_amplitude"]
            * np.exp(
                -(self.Y**2)
                / (2.0 * PARAMETERS["thermal_width"]**2)
            )
        )

        self.sound_speed = np.sqrt(
            PARAMETERS["air_gamma"]
            * PARAMETERS["air_gas_constant"]
            * self.temperature
        )

        self.pressure = np.zeros((nx, ny), dtype=float)
        self.pressure_previous = np.zeros_like(self.pressure)

        self.u = np.zeros_like(self.pressure)
        self.v = np.zeros_like(self.pressure)

        self.ions = np.full(
            (nx, ny),
            PARAMETERS["ion_background"],
            dtype=float,
        )

        self.particles = np.zeros_like(self.pressure)

        self.vehicle_x = 20.0
        self.vehicle_y = 0.0
        self.vehicle_speed = PARAMETERS["vehicle_speed"]

        self.time = 0.0

        self._check_cfl()

    def _check_cfl(self) -> None:

        c_max = float(np.max(self.sound_speed))

        courant = c_max * self.dt * np.sqrt(
            1.0 / self.dx**2
            + 1.0 / self.dy**2
        )

        if courant >= 1.0:
            raise ValueError(
                f"CFL instable : {courant:.4f}. "
                "Réduire dt ou augmenter la résolution spatiale."
            )

    def gradient(
        self,
        field: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:

        return np.gradient(
            field,
            self.dx,
            self.dy,
            edge_order=2,
        )

    def laplacian(
        self,
        field: np.ndarray,
    ) -> np.ndarray:

        d2x = (
            np.roll(field, -1, axis=0)
            - 2.0 * field
            + np.roll(field, 1, axis=0)
        ) / self.dx**2

        d2y = (
            np.roll(field, -1, axis=1)
            - 2.0 * field
            + np.roll(field, 1, axis=1)
        ) / self.dy**2

        return d2x + d2y

    def vehicle_source(self) -> np.ndarray:

        width = PARAMETERS["vehicle_source_width"]

        distance_squared = (
            (self.X - self.vehicle_x)**2
            + (self.Y - self.vehicle_y)**2
        )

        source = (
            PARAMETERS["vehicle_source_amplitude"]
            * np.exp(
                -distance_squared / (2.0 * width**2)
            )
        )

        return source

    def update_pressure(self) -> None:

        c2 = self.sound_speed**2

        source = self.vehicle_source()

        # Équation d'onde acoustique avec source mobile.
        #
        # La source est une représentation paramétrique de la
        # perturbation mécanique associée au véhicule.
        # Elle n'est pas une mesure de sa signature acoustique.

        lap = self.laplacian(self.pressure)

        pressure_next = (
            2.0 * self.pressure
            - self.pressure_previous
            + c2 * self.dt**2 * lap
            + source * self.dt**2
        )

        # Amortissement numérique faible.
        pressure_next *= 0.999

        self.pressure_previous = self.pressure.copy()
        self.pressure = pressure_next

    def update_air_velocity(self) -> None:

        grad_px, grad_py = self.gradient(self.pressure)

        # Équation de quantité de mouvement linéarisée :
        # rho * du/dt = -grad(p)
        self.u += (
            -grad_px / self.rho_air
        ) * self.dt

        self.v += (
            -grad_py / self.rho_air
        ) * self.dt

    def update_ions(self) -> None:

        grad_nx, grad_ny = self.gradient(self.ions)

        div_u_n = (
            np.gradient(
                self.u * self.ions,
                self.dx,
                axis=0,
                edge_order=2,
            )
            +
            np.gradient(
                self.v * self.ions,
                self.dy,
                axis=1,
                edge_order=2,
            )
        )

        diffusion = (
            PARAMETERS["ion_diffusion"]
            * self.laplacian(self.ions)
        )

        # Transport passif dans le champ de vitesse calculé.
        # Le modèle ne sépare pas encore n+ et n-.
        self.ions += self.dt * (
            -div_u_n + diffusion
        )

        self.ions = np.maximum(self.ions, 0.0)

    def update_particles(self) -> None:

        # Concentration illustrative de particules.
        # Pas de granulométrie ni de chimie détaillée.
        source = self.vehicle_source()

        self.particles += (
            0.02 * source * self.dt
        )

        self.particles *= np.exp(
            -0.02 * self.dt
        )

    def move_vehicle(self) -> None:

        self.vehicle_x += (
            self.vehicle_speed * self.dt
        )

    def step(self) -> Dict[str, Any]:

        self.update_pressure()
        self.update_air_velocity()
        self.update_ions()
        self.update_particles()

        self.move_vehicle()
        self.time += self.dt

        return {
            "time": self.time,
            "vehicle_x": self.vehicle_x,
            "pressure": self.pressure.copy(),
            "u": self.u.copy(),
            "v": self.v.copy(),
            "speed": np.sqrt(self.u**2 + self.v**2),
            "ions": self.ions.copy(),
            "particles": self.particles.copy(),
            "temperature": self.temperature.copy(),
        }

    def run(self) -> Dict[str, Any]:

        history = []

        for index in range(self.steps):

            state = self.step()

            if index % 100 == 0:
                print(
                    f"Étape {index:04d} | "
                    f"t = {state['time']:.3f} s | "
                    f"x véhicule = {state['vehicle_x']:.2f} m | "
                    f"pression max = "
                    f"{np.max(np.abs(state['pressure'])):.6e}"
                )

            history.append(state)

        return {
            "final": history[-1],
            "history": history,
            "x": self.x,
            "y": self.y,
        }


def save_results(
    model: UrbanThermoIonModel,
    results: Dict[str, Any],
    filepath: str,
) -> None:

    final = results["final"]

    extent = [
        model.x[0],
        model.x[-1],
        model.y[0],
        model.y[-1],
    ]

    fig, axes = plt.subplots(
        4,
        1,
        figsize=(12, 14),
    )

    plots = [
        (
            final["temperature"],
            "1. Profil thermique imposé",
            "Température (K)",
            "inferno",
        ),
        (
            final["pressure"],
            "2. Perturbation de pression",
            "Pression relative (unités du modèle)",
            "seismic",
        ),
        (
            final["speed"],
            "3. Vitesse induite de l'air",
            "m/s",
            "viridis",
        ),
        (
            final["ions"],
            "4. Concentration ionique passive",
            "Unités de concentration du modèle",
            "plasma",
        ),
    ]

    for ax, (field, title, label, cmap) in zip(axes, plots):

        im = ax.imshow(
            field.T,
            extent=extent,
            origin="lower",
            aspect="auto",
            cmap=cmap,
        )

        ax.set_title(title)
        ax.set_ylabel("Largeur de rue (m)")
        ax.set_xlabel("Longueur de rue (m)")

        fig.colorbar(
            im,
            ax=ax,
            label=label,
        )

        ax.axvline(
            final["vehicle_x"],
            color="white",
            linestyle="--",
            linewidth=1.0,
            label="Position du véhicule",
        )

        ax.legend(loc="upper right")

    fig.suptitle(
        "Sherbrooke — perturbation précurseur et transport thermo-ionique"
    )

    plt.tight_layout()
    plt.savefig(filepath, dpi=250)
    plt.close(fig)


def simuler_thermodynamique_urbaine() -> Dict[str, Any]:

    print("=" * 75)
    print("SHERBROOKE — PERTURBATION DE PRESSION ET TRANSPORT IONIQUE")
    print("=" * 75)

    model = UrbanThermoIonModel(
        nx=150,
        ny=60,
        dt=0.01,
        steps=1000,
    )

    results = model.run()

    download_dir = "/sdcard/Download"
    os.makedirs(download_dir, exist_ok=True)

    filepath = os.path.join(
        download_dir,
        "sherbrooke_thermo_ionique.png",
    )

    save_results(
        model,
        results,
        filepath,
    )

    print("Simulation terminée.")
    print("Image :", filepath)

    return results


if __name__ == "__main__":
    simuler_thermodynamique_urbaine()
