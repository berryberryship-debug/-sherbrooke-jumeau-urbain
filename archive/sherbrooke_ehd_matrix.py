
#!/usr/bin/env python3
"""
AXIOMS BASE LABS — Sherbrooke EHD Matrix
Module : sherbrooke_ehd_matrix.py

Analyse diagnostique de la distribution spatiale des forces
électrostatiques et de leurs propriétés spectrales et matricielles.

IMPORTANT
---------
Le scénario fourni dans main() est synthétique.
Les concentrations ioniques ne sont pas des mesures de Sherbrooke.

Le filtre spectral est un opérateur spatial diagnostique.
Il ne constitue pas un modèle temporel complet de relaxation
de Maxwell ni une simulation EHD auto-cohérente.
"""

from dataclasses import dataclass
from pathlib import Path
import csv

import numpy as np
from numpy.fft import fft, ifft, fftfreq


# ============================================================
# CONSTANTES SI
# ============================================================

ELEMENTARY_CHARGE = 1.602176634e-19
VACUUM_PERMITTIVITY = 8.8541878128e-12
BOLTZMANN_CONSTANT = 1.380649e-23

AIR_TEMPERATURE_K = 288.15

# Permittivité relative approximative de l'air.
# Elle est considérée constante dans ce module.
AIR_RELATIVE_PERMITTIVITY = 1.0006


# ============================================================
# STRUCTURES DE DONNÉES
# ============================================================

@dataclass(frozen=True)
class MatrixResult:
    x: np.ndarray
    relative_humidity: np.ndarray
    electric_field: np.ndarray
    positive_ion_density: np.ndarray
    negative_ion_density: np.ndarray
    charge_density: np.ndarray
    electric_force: np.ndarray
    relaxed_force: np.ndarray
    debye_length_m: float
    debye_resolution_ratio: float
    first_moment_m: float
    second_moment_m: float
    covariance_eigenvalues: np.ndarray
    spectral_gap: float
    covariance_rank: int


# ============================================================
# VALIDATION
# ============================================================

def validate_vector(name, values, min_size=2):
    array = np.asarray(values, dtype=float)

    if array.ndim != 1:
        raise ValueError(f"{name} doit être un vecteur 1D.")

    if array.size < min_size:
        raise ValueError(f"{name} contient trop peu de valeurs.")

    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contient des valeurs non finies.")

    return array


def validate_positive(name, value):
    value = float(value)

    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} doit être strictement positif.")

    return value


# ============================================================
# ENVIRONNEMENT SPATIAL SYNTHÉTIQUE
# ============================================================

def build_environment(
    nx=256,
    dx=2.0,
    temperature_k=AIR_TEMPERATURE_K,
    positive_density_m3=1.5e9,
    negative_density_m3=1.4e9,
):
    """
    Construit un scénario spatial synthétique.

    Les densités ioniques sont exprimées en ions/m³.
    Elles sont indépendantes et non déduites de l'humidité.

    Le champ électrique est exprimé en V/m.
    """

    if not isinstance(nx, int) or nx < 16:
        raise ValueError("nx doit être un entier >= 16.")

    dx = validate_positive("dx", dx)
    temperature_k = validate_positive(
        "temperature_k", temperature_k
    )

    if positive_density_m3 < 0 or negative_density_m3 < 0:
        raise ValueError("Les concentrations ne peuvent pas être négatives.")

    if positive_density_m3 + negative_density_m3 <= 0:
        raise ValueError("La concentration ionique totale doit être positive.")

    # Grille périodique compatible avec la FFT.
    x = np.arange(nx, dtype=float) * dx

    # Humidité relative : profil synthétique, sans conversion
    # directe en permittivité.
    relative_humidity = (
        0.80
        - 0.30 / (1.0 + np.exp(-(x - 200.0) / 30.0))
    )

    # Champ électrique synthétique.
    electric_field = (
        2000.0
        + 3500.0 / (1.0 + np.exp(-(x - 250.0) / 40.0))
    )

    positive_density = np.full(
        nx, positive_density_m3, dtype=float
    )

    negative_density = np.full(
        nx, negative_density_m3, dtype=float
    )

    return (
        x,
        relative_humidity,
        electric_field,
        positive_density,
        negative_density,
        temperature_k,
        dx,
    )


# ============================================================
# DENSITÉ DE CHARGE ET FORCE DE COULOMB
# ============================================================

def calculate_charge_density(
    positive_density,
    negative_density,
):
    """
    Densité de charge volumique :

    rho_q = e * (n_positive - n_negative)

    Unité : C/m³.
    """

    positive_density = validate_vector(
        "positive_density", positive_density
    )

    negative_density = validate_vector(
        "negative_density", negative_density
    )

    if positive_density.shape != negative_density.shape:
        raise ValueError("Les concentrations doivent avoir la même forme.")

    if np.any(positive_density < 0) or np.any(negative_density < 0):
        raise ValueError("Les concentrations doivent être positives.")

    return ELEMENTARY_CHARGE * (
        positive_density - negative_density
    )


def calculate_electric_force(charge_density, electric_field):
    """
    Force volumique de Coulomb :

    f = rho_q * E

    Unité : N/m³.
    """

    charge_density = validate_vector(
        "charge_density", charge_density
    )

    electric_field = validate_vector(
        "electric_field", electric_field
    )

    if charge_density.shape != electric_field.shape:
        raise ValueError("Les vecteurs doivent avoir la même forme.")

    return charge_density * electric_field


# ============================================================
# LONGUEUR DE DEBYE
# ============================================================

def calculate_debye_length(
    positive_density,
    negative_density,
    temperature_k,
):
    """
    Longueur de Debye pour deux populations monovalentes
    à température commune, dans l'approximation de Debye.

    lambda_D² = eps * kB * T / (e² * somme(n_i))

    Unité : m.

    Cette approximation doit être validée avant toute
    interprétation physique dans l'air atmosphérique.
    """

    positive_density = validate_vector(
        "positive_density", positive_density
    )

    negative_density = validate_vector(
        "negative_density", negative_density
    )

    if positive_density.shape != negative_density.shape:
        raise ValueError("Les concentrations doivent avoir la même forme.")

    temperature_k = validate_positive(
        "temperature_k", temperature_k
    )

    total_density = positive_density + negative_density

    if np.any(total_density <= 0):
        raise ValueError("Densité ionique totale nulle ou négative.")

    permittivity = (
        VACUUM_PERMITTIVITY * AIR_RELATIVE_PERMITTIVITY
    )

    local_lambda = np.sqrt(
        permittivity
        * BOLTZMANN_CONSTANT
        * temperature_k
        / (ELEMENTARY_CHARGE**2 * total_density)
    )

    return float(np.mean(local_lambda))


# ============================================================
# FILTRE SPATIAL SPECTRAL
# ============================================================

def apply_spatial_screening_filter(
    signal,
    dx,
    debye_length_m,
):
    """
    Filtre spatial diagnostique :

    H(k) = 1 / (1 + (k * lambda_D)²)

    Il s'agit d'un passe-bas spectral périodique.

    Ce filtre ne modélise pas à lui seul :
    - la relaxation temporelle de Maxwell ;
    - le transport des ions ;
    - les collisions et recombinaisons ;
    - la dynamique du champ électrique.
    """

    signal = validate_vector("signal", signal)
    dx = validate_positive("dx", dx)
    debye_length_m = validate_positive(
        "debye_length_m", debye_length_m
    )

    nx = signal.size

    wave_numbers = 2.0 * np.pi * fftfreq(nx, d=dx)

    transfer = 1.0 / (
        1.0 + (wave_numbers * debye_length_m) ** 2
    )

    filtered = np.real(
        ifft(fft(signal) * transfer)
    )

    return filtered


# ============================================================
# MOMENTS SPATIAUX
# ============================================================

def calculate_spatial_moments(x, signal):
    """
    Moments spatiaux pondérés par la valeur absolue du signal.

    m1 : position du centre pondéré.
    m2 : écart-type spatial pondéré.

    Ces moments sont des diagnostics spatiaux,
    pas des invariants topologiques.
    """

    x = validate_vector("x", x)
    signal = validate_vector("signal", signal)

    if x.shape != signal.shape:
        raise ValueError("x et signal doivent avoir la même forme.")

    weights = np.abs(signal)
    total_weight = float(np.sum(weights))

    if total_weight <= np.finfo(float).eps:
        return 0.0, 0.0

    first_moment = float(
        np.sum(x * weights) / total_weight
    )

    variance = float(
        np.sum((x - first_moment) ** 2 * weights)
        / total_weight
    )

    second_moment = float(np.sqrt(max(variance, 0.0)))

    return first_moment, second_moment


# ============================================================
# MATRICE DE COVARIANCE À RETARDS SPATIAUX
# ============================================================

def calculate_lag_covariance_spectrum(
    signal,
    embedding_dimension=16,
):
    """
    Construit une matrice de covariance à partir de vecteurs
    retardés du signal spatial.

    Les colonnes de la matrice d'observations correspondent
    aux positions successives du profil spatial.

    Cette méthode fournit un diagnostic spectral du signal.
    Elle ne démontre pas une résonance physique.
    """

    signal = validate_vector("signal", signal)

    if not isinstance(embedding_dimension, int):
        raise ValueError("embedding_dimension doit être entier.")

    if embedding_dimension < 2:
        raise ValueError("embedding_dimension doit être >= 2.")

    if embedding_dimension >= signal.size:
        raise ValueError("Dimension d'encastrement trop grande.")

    centered = signal - np.mean(signal)

    observations = np.vstack([
        centered[i:signal.size - embedding_dimension + i + 1]
        for i in range(embedding_dimension)
    ])

    covariance = np.cov(
        observations,
        bias=True,
    )

    covariance = np.atleast_2d(covariance)

    # Symétrisation numérique.
    covariance = 0.5 * (covariance + covariance.T)

    eigenvalues = np.linalg.eigvalsh(covariance)
    eigenvalues = np.maximum(eigenvalues, 0.0)

    eigenvalues = np.sort(eigenvalues)

    tolerance = (
        np.finfo(float).eps
        * max(float(np.max(eigenvalues)), 1.0)
        * embedding_dimension
    )

    covariance_rank = int(
        np.sum(eigenvalues > tolerance)
    )

    spectral_gap = float(
        eigenvalues[-1] - eigenvalues[-2]
    )

    return eigenvalues, spectral_gap, covariance_rank


# ============================================================
# ANALYSEUR PRINCIPAL
# ============================================================

def analyseur_resonance_matricielle(
    nx=256,
    dx=2.0,
    positive_density_m3=1.5e9,
    negative_density_m3=1.4e9,
    temperature_k=AIR_TEMPERATURE_K,
    output_path=None,
):
    print("=" * 75)
    print(" ANALYSEUR DE RÉSONANCE SPATIALE — MATRICE EHD")
    print("=" * 75)

    (
        x,
        relative_humidity,
        electric_field,
        positive_density,
        negative_density,
        temperature_k,
        dx,
    ) = build_environment(
        nx=nx,
        dx=dx,
        temperature_k=temperature_k,
        positive_density_m3=positive_density_m3,
        negative_density_m3=negative_density_m3,
    )

    # 1. Charge volumique et force de Coulomb.
    charge_density = calculate_charge_density(
        positive_density,
        negative_density,
    )

    electric_force = calculate_electric_force(
        charge_density,
        electric_field,
    )

    # 2. Longueur de Debye et résolution spatiale.
    debye_length = calculate_debye_length(
        positive_density,
        negative_density,
        temperature_k,
    )

    debye_resolution_ratio = debye_length / dx

    # 3. Filtrage spectral diagnostique.
    relaxed_force = apply_spatial_screening_filter(
        electric_force,
        dx,
        debye_length,
    )

    # 4. Moments spatiaux.
    m1, m2 = calculate_spatial_moments(
        x,
        relaxed_force,
    )

    # 5. Analyse de covariance à retards spatiaux.
    eigenvalues, spectral_gap, covariance_rank = (
        calculate_lag_covariance_spectrum(
            relaxed_force,
            embedding_dimension=min(16, nx // 4),
        )
    )

    result = MatrixResult(
        x=x,
        relative_humidity=relative_humidity,
        electric_field=electric_field,
        positive_ion_density=positive_density,
        negative_ion_density=negative_density,
        charge_density=charge_density,
        electric_force=electric_force,
        relaxed_force=relaxed_force,
        debye_length_m=debye_length,
        debye_resolution_ratio=debye_resolution_ratio,
        first_moment_m=m1,
        second_moment_m=m2,
        covariance_eigenvalues=eigenvalues,
        spectral_gap=spectral_gap,
        covariance_rank=covariance_rank,
    )

    # 6. Export CSV.
    if output_path is None:
        preferred_path = Path(
            "/sdcard/Download/sherbrooke_ehd_matrix_results.csv"
        )

        fallback_path = Path(
            "sherbrooke_ehd_matrix_results.csv"
        )

        try:
            preferred_path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )
            destination = preferred_path
            _export_csv(result, destination)

        except OSError:
            destination = fallback_path
            _export_csv(result, destination)

    else:
        destination = Path(output_path)
        destination.parent.mkdir(
            parents=True,
            exist_ok=True,
        )
        _export_csv(result, destination)

    # 7. Résumé.
    print("\n[ANALYSE TERMINÉE]")

    print(
        f" -> Longueur de Debye : "
        f"{debye_length:.6e} m"
    )

    print(
        f" -> Rapport lambda_D / dx : "
        f"{debye_resolution_ratio:.6e}"
    )

    print(
        f" -> Densité de charge moyenne : "
        f"{np.mean(charge_density):.6e} C/m³"
    )

    print(
        f" -> Force volumique moyenne : "
        f"{np.mean(electric_force):.6e} N/m³"
    )

    print(
        f" -> Centre spatial pondéré : "
        f"{m1:.3f} m"
    )

    print(
        f" -> Dispersion spatiale : "
        f"{m2:.3f} m"
    )

    print(
        f" -> Rang de covariance : "
        f"{covariance_rank}"
    )

    print(
        f" -> Écart spectral : "
        f"{spectral_gap:.6e}"
    )

    print(
        f" -> Export : {destination}"
    )

    return result


# ============================================================
# EXPORT
# ============================================================

def _export_csv(result, destination):
    with open(
        destination,
        mode="w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "position_x_m",
            "humidite_relative",
            "champ_electrique_V_m",
            "densite_ions_positifs_m3",
            "densite_ions_negatifs_m3",
            "densite_charge_C_m3",
            "force_brute_N_m3",
            "force_fil treee_N_m3".replace(" ", ""),
        ])

        for values in zip(
            result.x,
            result.relative_humidity,
            result.electric_field,
            result.positive_ion_density,
            result.negative_ion_density,
            result.charge_density,
            result.electric_force,
            result.relaxed_force,
        ):
            writer.writerow(values)


if __name__ == "__main__":
    analyseur_resonance_matricielle()
