
from __future__ import annotations

import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


# ============================================================================
# SHERBROOKE — MOTEUR URBAIN PHÉNOMÉNOLOGIQUE 2D
#
# Objectifs :
# - perturbation acoustique mobile associée à un véhicule ;
# - réponse de pression et accélération locale ;
# - transport advectif et diffusif des ions ;
# - transport des particules ;
# - influence paramétrique de la canopée.
#
# Les profils initiaux et les coefficients de dépôt sont synthétiques.
# Ce module n'est pas un solveur CFD ni un modèle EHD complet.
# ============================================================================

RHO_AIR = 1.20             # kg/m³
SOUND_SPEED = 343.0        # m/s
ION_DIFFUSIVITY = 4.0e-6   # m²/s, valeur illustrative
DUST_DIFFUSIVITY = 1.0e-5  # m²/s, valeur illustrative

ION_DEPOSITION_RATE = 1.0e-4  # s⁻¹, hypothèse paramétrique
DUST_DEPOSITION_RATE = 2.0e-4  # s⁻¹, hypothèse paramétrique


def laplacian(field, dx, dy):
    """Laplacien 2D avec prolongement à gradient normal nul."""

    padded = np.pad(field, 1, mode="edge")

    center = padded[1:-1, 1:-1]

    d2x = (
        padded[2:, 1:-1]
        - 2.0 * center
        + padded[:-2, 1:-1]
    ) / dx**2

    d2y = (
        padded[1:-1, 2:]
        - 2.0 * center
        + padded[1:-1, :-2]
    ) / dy**2

    return d2x + d2y


def upwind_advection(field, ux, uy, dx, dy):
    """
    Terme -u.grad(field), avec différences amont.

    Les vitesses sont en m/s et les gradients en unité/m.
    """

    padded = np.pad(field, 1, mode="edge")

    center = padded[1:-1, 1:-1]

    left = padded[:-2, 1:-1]
    right = padded[2:, 1:-1]

    bottom = padded[1:-1, :-2]
    top = padded[1:-1, 2:]

    grad_x = np.where(
        ux >= 0.0,
        (center - left) / dx,
        (right - center) / dx,
    )

    grad_y = np.where(
        uy >= 0.0,
        (center - bottom) / dy,
        (top - center) / dy,
    )

    return -(ux * grad_x + uy * grad_y)


def build_environment(nx, ny):
    """Construit la géométrie et les champs initiaux synthétiques."""

    x = np.linspace(0.0, 300.0, nx)
    y = np.linspace(-30.0, 30.0, ny)

    dx = float(x[1] - x[0])
    dy = float(y[1] - y[0])

    X, Y = np.meshgrid(x, y, indexing="ij")

    canopy = np.exp(
        -((np.abs(Y) - 20.0) ** 2) / (2.0 * 8.0**2)
    )

    # Température prescrite, en degrés Celsius.
    # Elle n'est pas encore couplée à une équation thermique.
    temperature = (
        22.0
        + 20.0 * np.exp(-(Y**2) / (2.0 * 15.0**2))
    )

    # Concentrations initiales synthétiques.
    # Unités : ions/m³ et µg/m³.
    ions = np.full((nx, ny), 1.0e9, dtype=float)
    dust = np.zeros((nx, ny), dtype=float)

    return x, y, X, Y, dx, dy, canopy, temperature, ions, dust


def simulate_acoustic_vehicle(
    pressure,
    pressure_previous,
    vehicle_x,
    vehicle_y,
    dt,
    dx,
    dy,
):
    """
    Équation d'onde acoustique discrétisée :

    d²P/dt² = c² laplacien(P) + source

    La source est un profil gaussien mobile.
    Son amplitude est un paramètre synthétique.
    """

    lap_p = laplacian(pressure, dx, dy)

    # Source localisée autour du véhicule.
    # La largeur est exprimée en mètres.
    source_width = 2.5
    source_amplitude = 2.0e5  # Pa/s², paramètre synthétique

    source = source_amplitude * np.exp(
        -(
            (vehicle_x - X_GRID) ** 2
            + (vehicle_y - Y_GRID) ** 2
        ) / (2.0 * source_width**2)
    )

    pressure_next = (
        2.0 * pressure
        - pressure_previous
        + SOUND_SPEED**2 * dt**2 * lap_p
        + dt**2 * source
    )

    # Amortissement numérique léger.
    damping_rate = 0.15  # s⁻¹
    pressure_next -= (
        damping_rate * dt
        * (pressure - pressure_previous)
    )

    return pressure_next


# Grilles partagées par la source acoustique.
X_GRID = None
Y_GRID = None


def simuler_ecosysteme_urbain_opt():
    global X_GRID, Y_GRID

    print("=" * 75)
    print("SHERBROOKE — MOTEUR URBAIN PHÉNOMÉNOLOGIQUE 2D")
    print("=" * 75)

    nx, ny = 150, 60

    (
        x,
        y,
        X,
        Y,
        dx,
        dy,
        canopy,
        temperature,
        ions,
        dust,
    ) = build_environment(nx, ny)

    X_GRID = X
    Y_GRID = Y

    pressure = np.zeros((nx, ny), dtype=float)
    pressure_previous = np.zeros_like(pressure)

    ux = np.zeros((nx, ny), dtype=float)
    uy = np.zeros((nx, ny), dtype=float)

    # Temps de simulation et stabilité acoustique.
    dt = 0.002
    duration = 10.0
    steps = int(duration / dt)

    acoustic_courant = SOUND_SPEED * dt * np.sqrt(
        1.0 / dx**2 + 1.0 / dy**2
    )

    if acoustic_courant > 1.0:
        raise ValueError(
            "Pas temporel instable pour le solveur acoustique."
        )

    # Trajectoire du véhicule en coordonnées physiques.
    vehicle_initial_x = 20.0
    vehicle_speed = 0.8
    vehicle_y = 0.0

    print(f" -> Grille : {nx} x {ny}")
    print(f" -> dx : {dx:.4f} m | dy : {dy:.4f} m")
    print(f" -> dt : {dt:.4f} s")
    print(f" -> Courant acoustique : {acoustic_courant:.4f}")
    print(" -> Calcul de la perturbation mobile...")

    for step in range(steps):
        time_s = step * dt

        vehicle_x = (
            vehicle_initial_x + vehicle_speed * time_s
        )

        # 1. Propagation acoustique.
        pressure_next = simulate_acoustic_vehicle(
            pressure,
            pressure_previous,
            vehicle_x,
            vehicle_y,
            dt,
            dx,
            dy,
        )

        # 2. Accélération issue du gradient de pression.
        grad_px, grad_py = np.gradient(
            pressure_next,
            dx,
            dy,
            edge_order=2,
        )

        acceleration_x = -grad_px / RHO_AIR
        acceleration_y = -grad_py / RHO_AIR

        # Mise à jour de la vitesse avec une friction paramétrique.
        friction_rate = 0.8  # s⁻¹, hypothèse de fermeture

        ux += (
            acceleration_x - friction_rate * ux
        ) * dt

        uy += (
            acceleration_y - friction_rate * uy
        ) * dt

        # 3. Transport des ions.
        ion_advection = upwind_advection(
            ions, ux, uy, dx, dy
        )

        ion_diffusion = (
            ION_DIFFUSIVITY
            * laplacian(ions, dx, dy)
        )

        ion_deposition = (
            -ION_DEPOSITION_RATE
            * canopy
            * ions
        )

        ions += (
            ion_advection
            + ion_diffusion
            + ion_deposition
        ) * dt

        ions = np.maximum(ions, 0.0)

        # 4. Source particulaire localisée autour du véhicule.
        dust_source_width_x = 3.0
        dust_source_width_y = 2.0

        dust_source = (
            15.0
            * np.exp(
                -(
                    (X - vehicle_x)**2
                    / (2.0 * dust_source_width_x**2)
                    +
                    (Y - vehicle_y)**2
                    / (2.0 * dust_source_width_y**2)
                )
            )
        )

        dust_advection = upwind_advection(
            dust, ux, uy, dx, dy
        )

        dust_diffusion = (
            DUST_DIFFUSIVITY
            * laplacian(dust, dx, dy)
        )

        dust_deposition = (
            -DUST_DEPOSITION_RATE
            * canopy
            * dust
        )

        dust += (
            dust_advection
            + dust_diffusion
            + dust_source
            + dust_deposition
        ) * dt

        dust = np.maximum(dust, 0.0)

        # Rotation des états acoustiques.
        pressure_previous = pressure
        pressure = pressure_next

        if step % 1000 == 0:
            print(
                f"    t={time_s:6.2f} s | "
                f"x véhicule={vehicle_x:7.2f} m | "
                f"ion moyen={np.mean(ions):.3e} ions/m³"
            )

    # 5. Export graphique.
    output_dir = Path("/sdcard/Download")

    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        filepath = output_dir / "sherbrooke_quantitatif_opt.png"

        # Test d'accès au dossier.
        with open(filepath, "wb"):
            pass

    except OSError:
        filepath = Path("sherbrooke_quantitatif_opt.png")

    fig, axes = plt.subplots(
        5, 1,
        figsize=(10, 17),
        constrained_layout=True,
    )

    extent = [
        x.min(), x.max(),
        y.min(), y.max(),
    ]

    fields = [
        (canopy, "Canopée synthétique", "Greens", "Indice"),
        (temperature, "Température prescrite", "inferno", "°C"),
        (dust, "Concentration particulaire", "copper", "µg/m³"),
        (ions / 1.0e6, "Concentration ionique", "plasma", "ions/cm³"),
        (pressure, "Perturbation de pression", "coolwarm", "Pa"),
    ]

    for ax, (field, title, cmap, unit) in zip(axes, fields):
        image = ax.imshow(
            field.T,
            extent=extent,
            origin="lower",
            aspect="auto",
            cmap=cmap,
        )

        ax.set_title(title)
        ax.set_ylabel("Largeur (m)")
        fig.colorbar(image, ax=ax, label=unit)

        ax.plot(
            vehicle_x,
            vehicle_y,
            "wo",
            markeredgecolor="black",
            markersize=6,
        )

    axes[-1].set_xlabel("Longueur de la rue (m)")

    fig.savefig(filepath, dpi=200)
    plt.close(fig)

    print("\n[TRAITEMENT TERMINÉ]")
    print(f" -> Pression maximale : {np.max(np.abs(pressure)):.4e} Pa")
    print(f" -> Vitesse maximale : {np.max(np.sqrt(ux**2 + uy**2)):.4e} m/s")
    print(f" -> Ions moyens : {np.mean(ions):.4e} ions/m³")
    print(f" -> Particules moyennes : {np.mean(dust):.4e} µg/m³")
    print(f" -> Graphique : {filepath}")

    return {
        "x": x,
        "y": y,
        "pressure": pressure,
        "velocity_x": ux,
        "velocity_y": uy,
        "ions_m3": ions,
        "dust_ug_m3": dust,
        "canopy": canopy,
        "temperature_c": temperature,
        "figure_path": str(filepath),
    }


if __name__ == "__main__":
    simuler_ecosysteme_urbain_opt()
