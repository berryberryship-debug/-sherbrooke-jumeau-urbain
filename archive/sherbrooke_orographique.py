
#!/usr/bin/env python3
from __future__ import annotations

import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


# ============================================================================
# AXIOMS BASE LABS
# SHERBROOKE — JUMEAU NUMÉRIQUE OROGRAPHIQUE 2D
#
# Géométrie du plateau, vent d'ouest, canopée et transport atmosphérique.
#
# IMPORTANT :
# - Le relief est synthétique.
# - Le vent de fond est prescrit.
# - La réponse au relief est paramétrique.
# - Ce module n'est pas un solveur CFD tridimensionnel.
# - Les concentrations et sources sont des scénarios hypothétiques.
# ============================================================================


# ---------------------------------------------------------------------------
# PARAMÈTRES PHYSIQUES ET SCÉNARIO
# ---------------------------------------------------------------------------

BACKGROUND_WIND = 1.3          # m/s, vent d'ouest vers l'est
OROGRAPHIC_COEFFICIENT = 2.2   # m/s par unité de pente, non calibré

ION_DIFFUSIVITY = 4.0e-6       # m²/s, valeur illustrative
DUST_DIFFUSIVITY = 1.0e-5      # m²/s, valeur illustrative

ION_DEPOSITION_RATE = 1.0e-4   # s⁻¹, paramètre de scénario
DUST_DEPOSITION_RATE = 2.0e-4 # s⁻¹, paramètre de scénario

CANOPY_DRAG_COEFFICIENT = 0.35 # coefficient phénoménologique

INITIAL_ION_CONCENTRATION_CM3 = 1200.0
INITIAL_DUST_CONCENTRATION = 0.0

ION_SOURCE_RATE = 2.0e7        # ions/m³/s, source synthétique
DUST_SOURCE_RATE = 0.02        # µg/m³/s, source synthétique


# ---------------------------------------------------------------------------
# OPÉRATEURS NUMÉRIQUES
# ---------------------------------------------------------------------------

def validate_positive(name, value):
    value = float(value)

    if not np.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} doit être strictement positif.")

    return value


def laplacian_neumann(field, dx, dy):
    """
    Laplacien 2D avec conditions de Neumann homogènes
    approximées par prolongement de bord.

    Le champ est organisé selon indexing='ij' :
    axe 0 = x, axe 1 = y.
    """

    field = np.asarray(field, dtype=float)

    if field.ndim != 2:
        raise ValueError("Le champ doit être une matrice 2D.")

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


def conservative_advection(field, ux, uy, dx, dy):
    """
    Calcule -div(field * velocity) par volumes finis.

    Flux amont aux interfaces.
    Flux normal nul aux frontières du domaine.

    field : concentration ou quantité par volume.
    ux, uy : m/s.
    """

    if field.shape != ux.shape or field.shape != uy.shape:
        raise ValueError("Les champs doivent avoir la même forme.")

    nx, ny = field.shape

    # Flux aux interfaces selon x.
    flux_x = np.zeros((nx + 1, ny), dtype=float)

    velocity_x = 0.5 * (
        ux[:-1, :] + ux[1:, :]
    )

    upwind_x = np.where(
        velocity_x >= 0.0,
        field[:-1, :],
        field[1:, :],
    )

    flux_x[1:nx, :] = velocity_x * upwind_x

    # Flux aux interfaces selon y.
    flux_y = np.zeros((nx, ny + 1), dtype=float)

    velocity_y = 0.5 * (
        uy[:, :-1] + uy[:, 1:]
    )

    upwind_y = np.where(
        velocity_y >= 0.0,
        field[:, :-1],
        field[:, 1:],
    )

    flux_y[:, 1:ny] = velocity_y * upwind_y

    divergence = (
        (flux_x[1:, :] - flux_x[:-1, :]) / dx
        +
        (flux_y[:, 1:] - flux_y[:, :-1]) / dy
    )

    return -divergence


# ---------------------------------------------------------------------------
# GÉOMÉTRIE OROGRAPHIQUE
# ---------------------------------------------------------------------------

def build_topography(nx, ny):
    """
    Construit un profil altimétrique synthétique.

    L'altitude relative varie principalement selon x.
    Elle ne représente pas un relevé topographique réel.
    """

    x = np.linspace(0.0, 500.0, nx)
    y = np.linspace(-35.0, 35.0, ny)

    dx = float(x[1] - x[0])
    dy = float(y[1] - y[0])

    X, Y = np.meshgrid(x, y, indexing="ij")

    plateau_rise = (
        12.0
        / (1.0 + np.exp(-(X - 180.0) / 45.0))
    )

    local_relief = (
        4.0
        * np.sin((X - 150.0) / 30.0)
        * np.exp(-((X - 350.0) / 120.0) ** 2)
    )

    Z_sol = plateau_rise + local_relief

    grad_z_x, grad_z_y = np.gradient(
        Z_sol,
        dx,
        dy,
        edge_order=2,
    )

    slope_magnitude = np.sqrt(
        grad_z_x**2 + grad_z_y**2
    )

    return (
        x, y, X, Y,
        dx, dy,
        Z_sol,
        grad_z_x,
        grad_z_y,
        slope_magnitude,
    )


# ---------------------------------------------------------------------------
# ENVIRONNEMENT ATMOSPHÉRIQUE
# ---------------------------------------------------------------------------

def build_atmospheric_environment(X, Y, Z_sol):
    """
    Construit les champs initiaux.

    Les concentrations sont définies en unités SI :
    ions/m³ et µg/m³.
    """

    canopy = (
        np.exp(-(Y**2) / (2.0 * 12.0**2))
        *
        (
            0.4
            + 0.6
            * np.exp(-((X - 320.0) ** 2) / (2.0 * 90.0**2))
        )
    )

    temperature_c = (
        21.0
        - 0.08 * Z_sol
        + 9.0 * np.exp(-(Y**2) / (2.0 * 10.0**2))
    )

    ions = np.full(
        X.shape,
        INITIAL_ION_CONCENTRATION_CM3 * 1.0e6,
        dtype=float,
    )

    dust = np.full(
        X.shape,
        INITIAL_DUST_CONCENTRATION,
        dtype=float,
    )

    return canopy, temperature_c, ions, dust


# ---------------------------------------------------------------------------
# CHAMP DE VENT PARAMÉTRIQUE
# ---------------------------------------------------------------------------

def calculate_wind_field(
    grad_z_x,
    grad_z_y,
    canopy,
    background_wind=BACKGROUND_WIND,
    orographic_coefficient=OROGRAPHIC_COEFFICIENT,
):
    """
    Champ de vent paramétrique.

    u_x = U_background - beta * dZ/dx

    Une atténuation phénoménologique représente la traînée
    de la canopée.

    beta n'est pas calibré : il sert à explorer la sensibilité
    du modèle à la pente.

    Ce champ ne résout pas les équations de Navier-Stokes.
    """

    background_wind = float(background_wind)
    orographic_coefficient = float(orographic_coefficient)

    if not np.isfinite(background_wind):
        raise ValueError("Vent de fond non fini.")

    if not np.isfinite(orographic_coefficient):
        raise ValueError("Coefficient orographique non fini.")

    ux_unattenuated = (
        background_wind
        - orographic_coefficient * grad_z_x
    )

    uy_unattenuated = (
        -orographic_coefficient * grad_z_y
    )

    canopy_attenuation = (
        1.0 - CANOPY_DRAG_COEFFICIENT * canopy
    )

    ux = ux_unattenuated * canopy_attenuation
    uy = uy_unattenuated * canopy_attenuation

    return ux, uy


# ---------------------------------------------------------------------------
# SOURCES ATMOSPHÉRIQUES
# ---------------------------------------------------------------------------

def build_sources(X, Y):
    """
    Sources localisées synthétiques près de la frontière ouest.

    Les valeurs ne constituent pas des mesures d'émissions.
    """

    west_ion_source = (
        ION_SOURCE_RATE
        * np.exp(-(X**2) / (2.0 * 25.0**2))
    )

    west_dust_source = (
        DUST_SOURCE_RATE
        * np.exp(-(X**2) / (2.0 * 25.0**2))
        * np.exp(-(Y**2) / (2.0 * 18.0**2))
    )

    return west_ion_source, west_dust_source


# ---------------------------------------------------------------------------
# STABILITÉ NUMÉRIQUE
# ---------------------------------------------------------------------------

def calculate_time_step(dx, dy, ux, uy, duration, steps):
    """
    Vérifie la stabilité des termes d'advection et de diffusion.
    """

    dt = duration / steps

    max_ux = float(np.max(np.abs(ux)))
    max_uy = float(np.max(np.abs(uy)))

    advective_number = dt * (
        max_ux / dx + max_uy / dy
    )

    diffusion_number = dt * (
        2.0 * ION_DIFFUSIVITY
        * (1.0 / dx**2 + 1.0 / dy**2)
    )

    if advective_number > 0.8:
        raise ValueError(
            f"Pas temporel trop grand : CFL={advective_number:.3f}"
        )

    if diffusion_number > 0.5:
        raise ValueError(
            "Pas temporel trop grand pour la diffusion."
        )

    return dt, advective_number, diffusion_number


# ---------------------------------------------------------------------------
# SIMULATION PRINCIPALE
# ---------------------------------------------------------------------------

def simuler_sherbrooke_orographique(
    nx=200,
    ny=70,
    duration=60.0,
    steps=1200,
    background_wind=BACKGROUND_WIND,
    orographic_coefficient=OROGRAPHIC_COEFFICIENT,
    output_path=None,
):
    print("=" * 75)
    print("JUMEAU NUMÉRIQUE OROGRAPHIQUE — SHERBROOKE")
    print("=" * 75)

    if nx < 4 or ny < 4:
        raise ValueError("La grille doit contenir au moins 4 points par axe.")

    duration = validate_positive("duration", duration)

    if not isinstance(steps, int) or steps < 1:
        raise ValueError("steps doit être un entier positif.")

    (
        x, y, X, Y,
        dx, dy,
        Z_sol,
        grad_z_x,
        grad_z_y,
        slope,
    ) = build_topography(nx, ny)

    canopy, temperature_c, ions, dust = (
        build_atmospheric_environment(X, Y, Z_sol)
    )

    ux, uy = calculate_wind_field(
        grad_z_x,
        grad_z_y,
        canopy,
        background_wind,
        orographic_coefficient,
    )

    dt, advective_number, diffusion_number = (
        calculate_time_step(
            dx, dy, ux, uy, duration, steps
        )
    )

    ion_source, dust_source = build_sources(X, Y)

    print(f" -> Domaine : {x[-1]:.1f} m x {y[-1] - y[0]:.1f} m")
    print(f" -> Résolution : dx={dx:.3f} m ; dy={dy:.3f} m")
    print(f" -> Vent de fond : {background_wind:.3f} m/s")
    print(f" -> Coefficient orographique : {orographic_coefficient:.3f}")
    print(f" -> Pas temporel : {dt:.4f} s")
    print(f" -> Nombre advectif : {advective_number:.4f}")
    print(f" -> Nombre diffusif : {diffusion_number:.6e}")

    for step in range(steps):

        # 1. Transport ionique conservatif.
        ion_advection = conservative_advection(
            ions, ux, uy, dx, dy
        )

        ion_diffusion = (
            ION_DIFFUSIVITY
            * laplacian_neumann(ions, dx, dy)
        )

        ion_deposition = (
            -ION_DEPOSITION_RATE
            * canopy
            * ions
        )

        ions += dt * (
            ion_advection
            + ion_diffusion
            + ion_deposition
            + ion_source
        )

        ions = np.maximum(ions, 0.0)

        # 2. Transport particulaire conservatif.
        dust_advection = conservative_advection(
            dust, ux, uy, dx, dy
        )

        dust_diffusion = (
            DUST_DIFFUSIVITY
            * laplacian_neumann(dust, dx, dy)
        )

        dust_deposition = (
            -DUST_DEPOSITION_RATE
            * canopy
            * dust
        )

        dust += dt * (
            dust_advection
            + dust_diffusion
            + dust_deposition
            + dust_source
        )

        dust = np.maximum(dust, 0.0)

        if step % max(1, steps // 4) == 0:
            print(
                f"    Étape {step:04d}/{steps} | "
                f"t={step * dt:.2f} s | "
                f"ions moyens={np.mean(ions):.4e} ions/m³"
            )

    # -----------------------------------------------------------------------
    # EXPORT GRAPHIQUE
    # -----------------------------------------------------------------------

    if output_path is None:
        preferred = Path(
            "/sdcard/Download/sherbrooke_orographique_plateau.png"
        )

        try:
            preferred.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            with open(preferred, "wb"):
                pass

            filepath = preferred

        except OSError:
            filepath = Path(
                "sherbrooke_orographique_plateau.png"
            )

    else:
        filepath = Path(output_path)
        filepath.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

    extent = [
        x.min(), x.max(),
        y.min(), y.max(),
    ]

    fig, axes = plt.subplots(
        5, 1,
        figsize=(11, 18),
        constrained_layout=True,
    )

    fields = [
        (
            Z_sol,
            "1. Profil altimétrique synthétique",
            "terrain",
            "Altitude relative (m)",
        ),
        (
            slope,
            "2. Pente locale",
            "viridis",
            "Pente (m/m)",
        ),
        (
            canopy,
            "3. Distribution de la canopée",
            "Greens",
            "Indice relatif",
        ),
        (
            dust,
            "4. Concentration particulaire",
            "copper",
            "µg/m³",
        ),
        (
            ions / 1.0e6,
            "5. Concentration ionique",
            "plasma",
            "ions/cm³",
        ),
    ]

    for ax, (field, title, cmap, label) in zip(axes, fields):
        image = ax.imshow(
            field.T,
            extent=extent,
            origin="lower",
            aspect="auto",
            cmap=cmap,
        )

        ax.set_title(title)
        ax.set_ylabel("Largeur (m)")

        fig.colorbar(
            image,
            ax=ax,
            label=label,
        )

    axes[-1].set_xlabel(
        "Axe Est-Ouest (m) — vers le plateau"
    )

    fig.savefig(filepath, dpi=200)
    plt.close(fig)

    # -----------------------------------------------------------------------
    # DIAGNOSTICS
    # -----------------------------------------------------------------------

    wind_speed = np.sqrt(ux**2 + uy**2)

    print("\n[SIMULATION TERMINÉE]")

    print(
        f" -> Altitude relative maximale : "
        f"{np.max(Z_sol):.3f} m"
    )

    print(
        f" -> Pente maximale : "
        f"{np.max(slope):.5f} m/m"
    )

    print(
        f" -> Vitesse moyenne du vent : "
        f"{np.mean(wind_speed):.4f} m/s"
    )

    print(
        f" -> Vitesse maximale du vent : "
        f"{np.max(wind_speed):.4f} m/s"
    )

    print(
        f" -> Concentration ionique moyenne : "
        f"{np.mean(ions):.4e} ions/m³"
    )

    print(
        f" -> Concentration particulaire moyenne : "
        f"{np.mean(dust):.4e} µg/m³"
    )

    print(f" -> Image : {filepath}")

    return {
        "x": x,
        "y": y,
        "X": X,
        "Y": Y,
        "topography_m": Z_sol,
        "slope": slope,
        "canopy": canopy,
        "temperature_c": temperature_c,
        "wind_x": ux,
        "wind_y": uy,
        "wind_speed": wind_speed,
        "ions_m3": ions,
        "dust_ug_m3": dust,
        "dt": dt,
        "figure_path": str(filepath),
    }


if __name__ == "__main__":
    simuler_sherbrooke_orographique()
