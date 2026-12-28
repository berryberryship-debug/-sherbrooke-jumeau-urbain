
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AXIOMS BASE LABS
Moteur EHD avec advection — Orographie de Sherbrooke

Version : 2.0

Fonctions :
    - Profil topographique synthétique.
    - Champ électrique spatial.
    - Densités ioniques positives et négatives.
    - Calcul de la densité volumique de charge.
    - Force électrique volumique de Coulomb.
    - Évolution de la vitesse par advection et viscosité.
    - Contribution du gradient de pression.
    - Export CSV.

IMPORTANT :
    Les paramètres de démonstration sont synthétiques.
    Le profil topographique n'est pas une mesure LiDAR.
    Le modèle est unidimensionnel et ne représente pas
    une simulation CFD complète.

Unités SI :
    x              : m
    z              : m
    E              : V/m
    n              : particules/m³
    rho_charge     : C/m³
    force          : N/m³
    vitesse        : m/s
    pression       : Pa
    viscosité      : m²/s
"""

from pathlib import Path
import csv

import numpy as np


# ---------------------------------------------------------
# CONSTANTES PHYSIQUES
# ---------------------------------------------------------

ELEMENTARY_CHARGE = 1.602176634e-19  # C
AIR_DENSITY = 1.225                  # kg/m³
AIR_KINEMATIC_VISCOSITY = 1.5e-5     # m²/s
GRAVITY = 9.80665                    # m/s²


# ---------------------------------------------------------
# PROFIL TOPOGRAPHIQUE
# ---------------------------------------------------------

def build_topography(
    x: np.ndarray,
    amplitude: float = 15.0,
    center: float = 250.0,
    width: float = 40.0,
) -> tuple[np.ndarray, np.ndarray]:

    z = amplitude / (
        1.0 + np.exp(-(x - center) / width)
    )

    slope = np.gradient(z, x, edge_order=2)

    return z, slope


# ---------------------------------------------------------
# CHAMP ÉLECTRIQUE ET CHARGES IONIQUES
# ---------------------------------------------------------

def build_electrical_environment(
    x: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:

    # Champ électrique synthétique orienté selon x.
    electric_field = 1200.0 + 2500.0 / (
        1.0 + np.exp(-(x - 250.0) / 45.0)
    )

    # Concentrations synthétiques en ions/m³.
    # Équivalent illustratif à environ 1000 ions/cm³
    # pour les ions positifs et 900 ions/cm³ négatifs.
    n_positive = np.full(x.size, 1.0e9)
    n_negative = np.full(x.size, 0.9e9)

    # Densité nette de charge en C/m³.
    rho_charge = ELEMENTARY_CHARGE * (
        n_positive - n_negative
    )

    return electric_field, rho_charge, n_positive + n_negative


# ---------------------------------------------------------
# FORCE ÉLECTRIQUE VOLUMIQUE
# ---------------------------------------------------------

def calculate_electric_force(
    rho_charge: np.ndarray,
    electric_field: np.ndarray,
) -> np.ndarray:

    if rho_charge.shape != electric_field.shape:
        raise ValueError(
            "Les dimensions de rho_charge et electric_field "
            "doivent être identiques."
        )

    # f = rho_q * E
    # Unité : (C/m³) * (V/m) = N/m³
    return rho_charge * electric_field


# ---------------------------------------------------------
# OPÉRATEURS NUMÉRIQUES
# ---------------------------------------------------------

def upwind_advection(
    velocity: np.ndarray,
    x: np.ndarray,
) -> np.ndarray:

    gradient = np.empty_like(velocity)

    # Schéma amont selon le signe de la vitesse.
    for i in range(1, velocity.size - 1):

        if velocity[i] >= 0.0:
            gradient[i] = (
                velocity[i] - velocity[i - 1]
            ) / (x[i] - x[i - 1])

        else:
            gradient[i] = (
                velocity[i + 1] - velocity[i]
            ) / (x[i + 1] - x[i])

    gradient[0] = (
        velocity[1] - velocity[0]
    ) / (x[1] - x[0])

    gradient[-1] = (
        velocity[-1] - velocity[-2]
    ) / (x[-1] - x[-2])

    return gradient


def calculate_laplacian(
    velocity: np.ndarray,
    x: np.ndarray,
) -> np.ndarray:

    first_gradient = np.gradient(
        velocity,
        x,
        edge_order=2,
    )

    return np.gradient(
        first_gradient,
        x,
        edge_order=2,
    )


# ---------------------------------------------------------
# MOTEUR D'ADVECTION EHD
# ---------------------------------------------------------

def executer_modele_advection():

    print("=" * 75)
    print("MOTEUR EHD AVEC ADVECTION — SHERBROOKE")
    print("=" * 75)

    # Grille spatiale exacte.
    nx = 300
    dx = 2.0

    x = np.arange(nx, dtype=float) * dx

    # Topographie.
    z_sol, terrain_slope = build_topography(x)

    # Environnement électrique.
    electric_field, rho_charge, ion_density = (
        build_electrical_environment(x)
    )

    # Force électrique volumique.
    electric_force = calculate_electric_force(
        rho_charge,
        electric_field,
    )

    # Gradient de pression.
    # Zéro par défaut : aucune donnée de pression
    # n'est actuellement disponible dans ce module.
    pressure_gradient = np.zeros(nx)

    # Vitesse initiale.
    velocity = np.full(nx, 2.0)

    # Paramètres temporels.
    dt = 0.01
    n_steps = 500

    nu = AIR_KINEMATIC_VISCOSITY

    # Vérification de stabilité du schéma explicite.
    courant_number = (
        np.max(np.abs(velocity)) * dt / dx
    )

    diffusion_number = nu * dt / dx**2

    if courant_number > 1.0:
        raise ValueError(
            "Condition CFL non respectée pour l'advection."
        )

    if diffusion_number > 0.5:
        raise ValueError(
            "Condition de stabilité diffusive non respectée."
        )

    # Intégration temporelle.
    for step in range(n_steps):

        velocity_old = velocity.copy()

        # Transport advectif.
        du_dx = upwind_advection(
            velocity_old,
            x,
        )

        # Diffusion visqueuse.
        laplacian_u = calculate_laplacian(
            velocity_old,
            x,
        )

        # Accélération électrique.
        electric_acceleration = (
            electric_force / AIR_DENSITY
        )

        # Accélération due au gradient de pression.
        pressure_acceleration = (
            -pressure_gradient / AIR_DENSITY
        )

        # Équation de quantité de mouvement simplifiée :
        #
        # du/dt + u du/dx =
        # -1/rho * dp/dx
        # + f_e/rho
        # + nu * d²u/dx²

        acceleration = (
            -velocity_old * du_dx
            + pressure_acceleration
            + electric_acceleration
            + nu * laplacian_u
        )

        velocity = (
            velocity_old + dt * acceleration
        )

        # Conditions aux limites.
        velocity[0] = 1.5
        velocity[-1] = velocity[-2]

        if not np.all(np.isfinite(velocity)):
            raise FloatingPointError(
                f"Instabilité numérique à l'étape {step}."
            )

    # -----------------------------------------------------
    # EXPORTATION
    # -----------------------------------------------------

    output_dir = Path("/sdcard/Download")

    if not output_dir.exists():
        output_dir = Path.cwd()

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_csv = (
        output_dir / "sherbrooke_ehd_advection_results.csv"
    )

    with output_csv.open(
        mode="w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "position_x_m",
            "altitude_z_m",
            "pente_terrain",
            "champ_electrique_V_m",
            "densite_charge_C_m3",
            "densite_ions_m3",
            "force_electrique_N_m3",
            "vitesse_m_s",
        ])

        for values in zip(
            x,
            z_sol,
            terrain_slope,
            electric_field,
            rho_charge,
            ion_density,
            electric_force,
            velocity,
        ):
            writer.writerow(values)

    # -----------------------------------------------------
    # RAPPORT
    # -----------------------------------------------------

    print("\n[RÉSULTATS]")
    print(
        "Dénivellation du profil : "
        f"{np.ptp(z_sol):.3f} m"
    )
    print(
        "Champ électrique maximal : "
        f"{np.max(electric_field):.3e} V/m"
    )
    print(
        "Charge volumique moyenne : "
        f"{np.mean(rho_charge):.3e} C/m³"
    )
    print(
        "Force électrique moyenne : "
        f"{np.mean(np.abs(electric_force)):.3e} N/m³"
    )
    print(
        "Accélération électrique moyenne : "
        f"{np.mean(np.abs(electric_acceleration)):.3e} m/s²"
    )
    print(
        "Vitesse maximale : "
        f"{np.max(velocity):.6f} m/s"
    )
    print(
        "Nombre de Courant : "
        f"{courant_number:.5f}"
    )
    print(
        "Nombre diffusif : "
        f"{diffusion_number:.5e}"
    )
    print(f"\nExport : {output_csv}")

    return {
        "x": x,
        "z": z_sol,
        "electric_field": electric_field,
        "rho_charge": rho_charge,
        "electric_force": electric_force,
        "velocity": velocity,
        "output_csv": str(output_csv),
    }


if __name__ == "__main__":
    executer_modele_advection()
