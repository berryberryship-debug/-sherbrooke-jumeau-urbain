
#!/usr/bin/env python3
"""
AXIOMS BASE LABS
Sherbrooke EHD Master System — version 2.0

Moteur exploratoire intégré :
- profil orographique 1D ;
- champ électrique spatial ;
- densités ioniques positives et négatives ;
- force électrostatique volumique ;
- fluctuations spatiales de fond de type Ornstein-Uhlenbeck ;
- filtrage spatial diagnostique ;
- diagnostics énergétiques et informationnels.

IMPORTANT
Les profils sont synthétiques. Ils ne constituent pas des mesures
atmosphériques de Sherbrooke.

Le modèle ne prétend pas démontrer qu'un champ électrique entraîne
directement la masse d'air neutre. La force calculée concerne
la densité nette de charge représentée par les ions.
"""

from dataclasses import dataclass
from pathlib import Path
import csv

import numpy as np


# ---------------------------------------------------------------------
# CONSTANTES SI
# ---------------------------------------------------------------------

ELEMENTARY_CHARGE = 1.602176634e-19
AIR_DENSITY = 1.225
AIR_KINEMATIC_VISCOSITY = 1.5e-5


# ---------------------------------------------------------------------
# STRUCTURES DE RÉSULTATS
# ---------------------------------------------------------------------

@dataclass
class MasterResult:
    x: np.ndarray
    terrain: np.ndarray
    terrain_slope: np.ndarray
    electric_field: np.ndarray
    positive_ion_density: np.ndarray
    negative_ion_density: np.ndarray
    charge_density: np.ndarray
    electric_force: np.ndarray
    background_fluctuation: np.ndarray
    filtered_signal: np.ndarray
    energy_density_proxy: np.ndarray
    normalized_entropy: float


# ---------------------------------------------------------------------
# OROGRAPHIE
# ---------------------------------------------------------------------

def build_topography(
    x: np.ndarray,
    amplitude: float = 12.0,
    center: float = 180.0,
    width: float = 40.0,
):
    """
    Profil synthétique de montée vers un plateau.

    amplitude : mètres
    center    : mètres
    width     : mètres
    """

    if width <= 0:
        raise ValueError("La largeur orographique doit être positive.")

    terrain = amplitude / (
        1.0 + np.exp(-(x - center) / width)
    )

    slope = np.gradient(terrain, x)

    return terrain, slope


# ---------------------------------------------------------------------
# ENVIRONNEMENT ÉLECTRIQUE ET IONIQUE
# ---------------------------------------------------------------------

def build_electrical_environment(x: np.ndarray):
    """
    Construit un scénario électrique synthétique.

    Le champ est exprimé en V/m.
    Les densités ioniques sont exprimées en particules/m³.

    Les densités choisies sont des paramètres de démonstration,
    et non des observations locales.
    """

    transition = 1.0 / (
        1.0 + np.exp(-(x - 250.0) / 45.0)
    )

    electric_field = 1500.0 + 2000.0 * transition

    positive_density = np.full_like(x, 1.2e9)
    negative_density = np.full_like(x, 1.0e9)

    return (
        electric_field,
        positive_density,
        negative_density,
    )


def calculate_charge_density(
    positive_density: np.ndarray,
    negative_density: np.ndarray,
):
    """
    Densité nette de charge ionique.

    rho_q = e * (n_positive - n_negative)

    Résultat en C/m³.
    """

    if np.any(positive_density < 0):
        raise ValueError("Densité ionique positive invalide.")

    if np.any(negative_density < 0):
        raise ValueError("Densité ionique négative invalide.")

    return ELEMENTARY_CHARGE * (
        positive_density - negative_density
    )


def calculate_electric_force(
    charge_density: np.ndarray,
    electric_field: np.ndarray,
):
    """
    Force électrostatique volumique :

    f = rho_q * E

    Unités : N/m³

    Cette expression représente la contribution de Coulomb
    associée à la charge nette modélisée.
    """

    return charge_density * electric_field


# ---------------------------------------------------------------------
# FLUCTUATIONS SPATIALES DE FOND
# ---------------------------------------------------------------------

def generate_ou_spatial_process(
    x: np.ndarray,
    theta: float = 1.0 / 100.0,
    sigma: float = 1.5,
    seed: int = 42,
):
    """
    Processus spatial d'Ornstein-Uhlenbeck.

    theta : inverse d'une longueur caractéristique (m⁻¹)
    sigma : amplitude statistique du processus
    seed  : graine reproductible

    Ce processus est un fond stochastique synthétique.
    Il ne représente pas directement une mesure du vent.
    """

    if len(x) < 2:
        raise ValueError("Le domaine doit contenir au moins deux points.")

    dx_values = np.diff(x)

    if np.any(dx_values <= 0):
        raise ValueError("La grille spatiale doit être croissante.")

    if theta <= 0 or sigma < 0:
        raise ValueError("Paramètres OU invalides.")

    rng = np.random.default_rng(seed)

    process = np.zeros_like(x, dtype=float)

    stationary_std = sigma / np.sqrt(2.0 * theta)
    process[0] = rng.normal(0.0, stationary_std)

    for i, dx in enumerate(dx_values, start=1):
        a = np.exp(-theta * dx)

        variance = (
            sigma**2
            * (1.0 - np.exp(-2.0 * theta * dx))
            / (2.0 * theta)
        )

        process[i] = (
            a * process[i - 1]
            + rng.normal(0.0, np.sqrt(variance))
        )

    return process


# ---------------------------------------------------------------------
# FILTRAGE SPATIAL DIAGNOSTIQUE
# ---------------------------------------------------------------------

def spatial_low_pass(
    signal: np.ndarray,
    x: np.ndarray,
    length_scale: float = 5.0,
):
    """
    Filtrage spatial passe-bas dans l'espace de Fourier.

    length_scale : longueur de filtrage en mètres.

    Ce filtre est un outil numérique de lissage.
    Il n'est pas présenté comme un filtre Debye-Maxwell.
    """

    if length_scale <= 0:
        raise ValueError("La longueur de filtrage doit être positive.")

    dx = float(np.mean(np.diff(x)))

    if not np.allclose(np.diff(x), dx):
        raise ValueError("Le filtrage exige une grille régulière.")

    wave_numbers = 2.0 * np.pi * np.fft.fftfreq(
        len(signal),
        d=dx,
    )

    spectrum = np.fft.fft(signal)

    transfer = 1.0 / (
        1.0 + (wave_numbers * length_scale) ** 2
    )

    filtered = np.fft.ifft(
        spectrum * transfer
    ).real

    return filtered


# ---------------------------------------------------------------------
# DIAGNOSTICS INFORMATIONNELS
# ---------------------------------------------------------------------

def calculate_normalized_entropy(signal: np.ndarray):
    """
    Entropie de Shannon normalisée.

    La distribution est construite à partir de l'énergie relative
    du signal. Cette quantité est un diagnostic statistique,
    pas une mesure de conscience ni d'entropie thermodynamique.
    """

    energy = np.abs(signal) ** 2
    total = np.sum(energy)

    if total <= 0:
        return 0.0

    probabilities = energy / total
    probabilities = probabilities[probabilities > 0]

    entropy = -np.sum(
        probabilities * np.log2(probabilities)
    )

    maximum = np.log2(len(signal))

    if maximum <= 0:
        return 0.0

    return float(entropy / maximum)


# ---------------------------------------------------------------------
# MOTEUR INTÉGRÉ
# ---------------------------------------------------------------------

def executer_modele_integre(
    nx: int = 200,
    dx: float = 2.5,
    seed: int = 42,
    output_path=None,
):
    """
    Exécute le scénario intégré de Sherbrooke.

    Aucune donnée de terrain n'est supposée disponible.
    """

    if nx < 10:
        raise ValueError("nx doit être supérieur ou égal à 10.")

    if dx <= 0:
        raise ValueError("dx doit être positif.")

    print("=" * 75)
    print("SHERBROOKE — MOTEUR EHD INTÉGRÉ")
    print("=" * 75)

    # 1. Domaine spatial
    x = np.arange(nx, dtype=float) * dx

    # 2. Orograhie
    terrain, terrain_slope = build_topography(x)

    # 3. Environnement électrique
    (
        electric_field,
        positive_density,
        negative_density,
    ) = build_electrical_environment(x)

    # 4. Charge ionique nette
    charge_density = calculate_charge_density(
        positive_density,
        negative_density,
    )

    # 5. Force électrostatique volumique
    electric_force = calculate_electric_force(
        charge_density,
        electric_field,
    )

    # 6. Fluctuation spatiale de fond
    background = generate_ou_spatial_process(
        x,
        seed=seed,
    )

    # 7. Signal composite diagnostique
    #
    # La fluctuation et la force sont conservées séparément.
    # Le signal composite est un indicateur numérique, et non
    # une vitesse atmosphérique calculée.
    force_scale = max(
        float(np.max(np.abs(electric_force))),
        1e-30,
    )

    normalized_force = electric_force / force_scale

    composite_signal = (
        background + normalized_force
    )

    # 8. Filtrage spatial
    filtered_signal = spatial_low_pass(
        composite_signal,
        x,
        length_scale=5.0,
    )

    # 9. Diagnostic énergétique statistique
    energy_proxy = np.abs(filtered_signal) ** 2

    normalized_entropy = calculate_normalized_entropy(
        filtered_signal
    )

    result = MasterResult(
        x=x,
        terrain=terrain,
        terrain_slope=terrain_slope,
        electric_field=electric_field,
        positive_ion_density=positive_density,
        negative_ion_density=negative_density,
        charge_density=charge_density,
        electric_force=electric_force,
        background_fluctuation=background,
        filtered_signal=filtered_signal,
        energy_density_proxy=energy_proxy,
        normalized_entropy=normalized_entropy,
    )

    # 10. Exportation facultative
    if output_path is None:
        output_path = Path(
            "/sdcard/Download/sherbrooke_ehd_master_results.csv"
        )

    output_path = Path(output_path)

    try:
        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with output_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as file:

            writer = csv.writer(file)

            writer.writerow([
                "position_x_m",
                "altitude_terrain_m",
                "pente_terrain",
                "champ_electrique_V_m",
                "densite_ions_positifs_m3",
                "densite_ions_negatifs_m3",
                "charge_nette_C_m3",
                "force_electrostatique_N_m3",
                "fluctuation_fond",
                "signal_filtre",
                "energie_proxy",
            ])

            for i in range(nx):
                writer.writerow([
                    x[i],
                    terrain[i],
                    terrain_slope[i],
                    electric_field[i],
                    positive_density[i],
                    negative_density[i],
                    charge_density[i],
                    electric_force[i],
                    background[i],
                    filtered_signal[i],
                    energy_proxy[i],
                ])

        print(f"\nRésultats exportés : {output_path}")

    except OSError as error:
        print(
            "\nExportation impossible : "
            f"{error}"
        )
        print("Les résultats restent disponibles en mémoire.")

    # 11. Résumé
    print("\n--- DIAGNOSTICS ---")

    print(
        "Altitude maximale du profil : "
        f"{np.max(terrain):.4f} m"
    )

    print(
        "Champ électrique maximal : "
        f"{np.max(electric_field):.4f} V/m"
    )

    print(
        "Charge nette moyenne : "
        f"{np.mean(charge_density):.6e} C/m³"
    )

    print(
        "Force électrostatique moyenne : "
        f"{np.mean(electric_force):.6e} N/m³"
    )

    print(
        "Force électrostatique maximale : "
        f"{np.max(np.abs(electric_force)):.6e} N/m³"
    )

    print(
        "Entropie statistique normalisée : "
        f"{normalized_entropy:.6f}"
    )

    print("\nATTENTION : scénario synthétique, non calibré sur le terrain.")

    return result


if __name__ == "__main__":
    executer_modele_integre()
