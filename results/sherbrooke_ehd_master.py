
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AXIOMS BASE LABS
SHERBROOKE EHD MASTER SYSTEM
Version 3.1 — Moteur intégré avec tableau de bord graphique

Fichier :
    results/sherbrooke_ehd_master.py

FUSION :
    1. sherbrooke_ehd_master.py — moteur physique exploratoire
    2. sherbrooke_ehd_matrix.py — analyse matricielle spatiale

ARCHITECTURE
------------
A. Environnement spatial et orographie
B. Champ électrique et populations ioniques
C. Charge volumique et force électrostatique
D. Échelles physiques :
   - longueur de Debye
   - conductivité ionique
   - relaxation de Maxwell
   - vitesses de dérive signées
   - Reynolds électrique
   - résolution de Debye
E. Fluctuations spatiales Ornstein-Uhlenbeck
F. Filtrage spectral de Debye diagnostique
G. Filtrage spatial indépendant
H. Moments spatiaux
I. Covariance à retards spatiaux
J. Analyse spectrale matricielle
K. Entropie statistique normalisée
L. Export des données spatiales CSV
M. Export du spectre matriciel CSV
N. Tableau de bord graphique PNG
O. Rapport synthétique

SORTIES
-------
results/sherbrooke_ehd_master_results.csv
results/sherbrooke_ehd_master_spectrum.csv
results/sherbrooke_ehd_master_dashboard.png

LIMITES
-------
Les paramètres ioniques et électriques sont synthétiques.
Le modèle n'est pas calibré sur des mesures atmosphériques
de Sherbrooke.

Le filtre de Debye est une approximation spectrale spatiale.
Il ne remplace pas une résolution auto-cohérente des équations
de Poisson, de transport ionique et de Navier-Stokes.

Le filtrage diagnostique indépendant ne représente pas
une relaxation physique de Maxwell.

Les indicateurs matriciels et statistiques sont descriptifs.
Ils ne constituent pas une preuve de résonance physique.
"""

from dataclasses import dataclass
from pathlib import Path
import csv

import numpy as np


# ============================================================
# CONSTANTES SI
# ============================================================

ELEMENTARY_CHARGE = 1.602176634e-19
VACUUM_PERMITTIVITY = 8.8541878128e-12
BOLTZMANN_CONSTANT = 1.380649e-23

AIR_RELATIVE_PERMITTIVITY = 1.0006
AIR_DENSITY = 1.225
AIR_KINEMATIC_VISCOSITY = 1.5e-5

STANDARD_TEMPERATURE = 288.15

ION_MOBILITY_POS = 1.4e-4
ION_MOBILITY_NEG = 1.6e-4


# ============================================================
# STRUCTURES DE DONNÉES
# ============================================================

@dataclass(frozen=True)
class PhysicalScales:
    debye_length_m: float
    conductivity_S_per_m: float
    maxwell_relaxation_time_s: float
    mean_drift_velocity_pos_m_s: float
    mean_drift_velocity_neg_m_s: float
    electric_reynolds_number: float
    debye_resolution_ratio: float


@dataclass(frozen=True)
class MatrixDiagnostics:
    first_moment_m: float
    second_moment_m: float
    covariance_eigenvalues: np.ndarray
    spectral_gap: float
    covariance_rank: int


@dataclass(frozen=True)
class MasterResult:
    x: np.ndarray
    terrain: np.ndarray
    terrain_slope: np.ndarray

    relative_humidity: np.ndarray
    electric_field: np.ndarray

    positive_ion_density: np.ndarray
    negative_ion_density: np.ndarray

    charge_density: np.ndarray
    electric_force: np.ndarray

    debye_filtered_force: np.ndarray

    scales: PhysicalScales
    matrix: MatrixDiagnostics

    background_fluctuation: np.ndarray
    composite_signal: np.ndarray
    diagnostic_filtered_signal: np.ndarray

    energy_density_proxy: np.ndarray
    normalized_entropy: float


# ============================================================
# VALIDATION ET IMMUTABILITÉ
# ============================================================

def validate_array(name, values, minimum_size=1):
    array = np.asarray(values, dtype=float)

    if array.ndim != 1:
        raise ValueError(
            f"{name} doit être un tableau unidimensionnel."
        )

    if array.size < minimum_size:
        raise ValueError(
            f"{name} contient trop peu de valeurs."
        )

    if not np.all(np.isfinite(array)):
        raise ValueError(
            f"{name} contient des valeurs non finies."
        )

    return array


def validate_positive(name, value):
    value = float(value)

    if not np.isfinite(value) or value <= 0:
        raise ValueError(
            f"{name} doit être strictement positif."
        )

    return value


def validate_nonnegative(name, value):
    value = float(value)

    if not np.isfinite(value) or value < 0:
        raise ValueError(
            f"{name} doit être positif ou nul."
        )

    return value


def immutable_array(values):
    """
    Crée un tableau NumPy adossé à un objet bytes immuable.
    """

    array = np.ascontiguousarray(
        values,
        dtype=float,
    )

    frozen = np.frombuffer(
        array.tobytes(),
        dtype=array.dtype,
    ).reshape(array.shape)

    return frozen


# ============================================================
# ENVIRONNEMENT SPATIAL
# ============================================================

def build_spatial_grid(nx=200, dx=2.5):
    if not isinstance(nx, int) or nx < 16:
        raise ValueError("nx doit être un entier >= 16.")

    dx = validate_positive("dx", dx)

    x = np.arange(nx, dtype=float) * dx

    # Convention de domaine périodique FFT : N * dx.
    domain_length = float(nx * dx)

    return x, domain_length


# ============================================================
# OROGRAPHIE
# ============================================================

def build_topography(
    x,
    amplitude=12.0,
    center=180.0,
    width=40.0,
):
    x = validate_array("x", x, minimum_size=2)

    amplitude = float(amplitude)
    center = float(center)

    if not np.isfinite(amplitude):
        raise ValueError("amplitude doit être finie.")

    if not np.isfinite(center):
        raise ValueError("center doit être fini.")

    width = validate_positive("width", width)

    terrain = amplitude / (
        1.0 + np.exp(-(x - center) / width)
    )

    terrain_slope = np.gradient(
        terrain,
        x,
    )

    return terrain, terrain_slope


# ============================================================
# ENVIRONNEMENT ÉLECTRIQUE SYNTHÉTIQUE
# ============================================================

def build_electrical_environment(
    x,
    positive_density_m3=1.2e9,
    negative_density_m3=1.0e9,
):
    x = validate_array("x", x)

    positive_density_m3 = validate_nonnegative(
        "positive_density_m3",
        positive_density_m3,
    )

    negative_density_m3 = validate_nonnegative(
        "negative_density_m3",
        negative_density_m3,
    )

    if positive_density_m3 + negative_density_m3 <= 0:
        raise ValueError(
            "La densité ionique totale doit être positive."
        )

    transition = 1.0 / (
        1.0 + np.exp(-(x - 250.0) / 45.0)
    )

    electric_field = (
        1500.0 + 2000.0 * transition
    )

    relative_humidity = (
        0.80
        - 0.30 / (
            1.0 + np.exp(-(x - 200.0) / 30.0)
        )
    )

    positive_density = np.full(
        x.size,
        positive_density_m3,
        dtype=float,
    )

    negative_density = np.full(
        x.size,
        negative_density_m3,
        dtype=float,
    )

    return (
        relative_humidity,
        electric_field,
        positive_density,
        negative_density,
    )


# ============================================================
# CHARGE VOLUMIQUE
# ============================================================

def calculate_charge_density(
    positive_density,
    negative_density,
):
    n_pos = validate_array(
        "positive_density",
        positive_density,
    )

    n_neg = validate_array(
        "negative_density",
        negative_density,
    )

    if n_pos.shape != n_neg.shape:
        raise ValueError(
            "Les densités ioniques doivent avoir la même forme."
        )

    if np.any(n_pos < 0) or np.any(n_neg < 0):
        raise ValueError(
            "Les densités ioniques ne peuvent pas être négatives."
        )

    return ELEMENTARY_CHARGE * (n_pos - n_neg)


# ============================================================
# FORCE ÉLECTROSTATIQUE VOLUMIQUE
# ============================================================

def calculate_electric_force(
    charge_density,
    electric_field,
):
    rho = validate_array(
        "charge_density",
        charge_density,
    )

    field = validate_array(
        "electric_field",
        electric_field,
    )

    if rho.shape != field.shape:
        raise ValueError(
            "Charge et champ électrique incompatibles."
        )

    return rho * field


# ============================================================
# ÉCHELLES PHYSIQUES
# ============================================================

def compute_physical_scales(
    positive_density,
    negative_density,
    electric_field,
    domain_length,
    dx,
    advection_velocity=10.0,
    temperature=STANDARD_TEMPERATURE,
    mu_pos=ION_MOBILITY_POS,
    mu_neg=ION_MOBILITY_NEG,
):
    n_pos = validate_array(
        "positive_density",
        positive_density,
    )

    n_neg = validate_array(
        "negative_density",
        negative_density,
    )

    field = validate_array(
        "electric_field",
        electric_field,
    )

    if not (
        n_pos.shape == n_neg.shape == field.shape
    ):
        raise ValueError(
            "Les tableaux physiques doivent avoir la même taille."
        )

    if np.any(n_pos < 0) or np.any(n_neg < 0):
        raise ValueError(
            "Les densités ioniques doivent être positives ou nulles."
        )

    temperature = validate_positive(
        "temperature",
        temperature,
    )

    domain_length = validate_positive(
        "domain_length",
        domain_length,
    )

    dx = validate_positive("dx", dx)

    advection_velocity = validate_nonnegative(
        "advection_velocity",
        advection_velocity,
    )

    mu_pos = validate_positive("mu_pos", mu_pos)
    mu_neg = validate_positive("mu_neg", mu_neg)

    n_pos_mean = float(np.mean(n_pos))
    n_neg_mean = float(np.mean(n_neg))
    e_mean = float(np.mean(np.abs(field)))

    total_density = n_pos_mean + n_neg_mean

    if total_density <= 0:
        raise ValueError(
            "Densité ionique totale nulle."
        )

    # 1. Longueur de Debye.
    permittivity = (
        VACUUM_PERMITTIVITY
        * AIR_RELATIVE_PERMITTIVITY
    )

    debye_length = np.sqrt(
        permittivity
        * BOLTZMANN_CONSTANT
        * temperature
        / (
            ELEMENTARY_CHARGE**2
            * total_density
        )
    )

    # 2. Conductivité ionique.
    conductivity = ELEMENTARY_CHARGE * (
        mu_pos * n_pos_mean
        + mu_neg * n_neg_mean
    )

    if conductivity <= 0:
        raise ValueError(
            "Conductivité ionique non positive."
        )

    # 3. Temps de relaxation de Maxwell.
    tau_maxwell = permittivity / conductivity

    # 4. Vitesses de dérive signées.
    drift_pos = mu_pos * e_mean
    drift_neg = -mu_neg * e_mean

    # 5. Reynolds électrique.
    reynolds_electric = (
        tau_maxwell
        * advection_velocity
        / domain_length
    )

    # 6. Résolution de Debye.
    debye_resolution = debye_length / dx

    return PhysicalScales(
        debye_length_m=float(debye_length),
        conductivity_S_per_m=float(conductivity),
        maxwell_relaxation_time_s=float(tau_maxwell),
        mean_drift_velocity_pos_m_s=float(drift_pos),
        mean_drift_velocity_neg_m_s=float(drift_neg),
        electric_reynolds_number=float(reynolds_electric),
        debye_resolution_ratio=float(debye_resolution),
    )


# ============================================================
# FILTRAGE SPECTRAL DE DEBYE
# ============================================================

def apply_spatial_screening_filter(
    signal,
    dx,
    debye_length_m,
):
    """
    Filtre spectral spatial :

        H(k) = 1 / (1 + (k * lambda_D)^2)

    Opérateur diagnostique inspiré de l'échelle de Debye.
    Ne résout pas les équations de transport ionique.
    """

    values = validate_array(
        "signal",
        signal,
        minimum_size=2,
    )

    dx = validate_positive("dx", dx)

    debye_length_m = validate_positive(
        "debye_length_m",
        debye_length_m,
    )

    wave_numbers = (
        2.0
        * np.pi
        * np.fft.fftfreq(
            values.size,
            d=dx,
        )
    )

    transfer = 1.0 / (
        1.0
        + (wave_numbers * debye_length_m) ** 2
    )

    return np.fft.ifft(
        np.fft.fft(values) * transfer
    ).real


# ============================================================
# FILTRAGE SPATIAL DIAGNOSTIQUE INDÉPENDANT
# ============================================================

def diagnostic_spatial_low_pass(
    signal,
    x,
    cutoff_length=10.0,
):
    """
    Passe-bas spatial spectral indépendant.

    Ce filtre n'est pas une représentation de la
    relaxation de Maxwell ou du filtrage de Debye.
    """

    values = validate_array(
        "signal",
        signal,
        minimum_size=2,
    )

    positions = validate_array(
        "x",
        x,
        minimum_size=2,
    )

    if values.shape != positions.shape:
        raise ValueError(
            "Signal et grille spatiale incompatibles."
        )

    cutoff_length = validate_positive(
        "cutoff_length",
        cutoff_length,
    )

    dx_values = np.diff(positions)

    if np.any(dx_values <= 0):
        raise ValueError(
            "La grille spatiale doit être croissante."
        )

    dx = float(np.mean(dx_values))

    if not np.allclose(
        dx_values,
        dx,
        rtol=1e-7,
        atol=1e-10,
    ):
        raise ValueError(
            "Le filtre exige une grille uniforme."
        )

    wave_numbers = (
        2.0
        * np.pi
        * np.fft.fftfreq(
            values.size,
            d=dx,
        )
    )

    transfer = 1.0 / (
        1.0
        + (wave_numbers * cutoff_length) ** 2
    )

    return np.fft.ifft(
        np.fft.fft(values) * transfer
    ).real


# ============================================================
# PROCESSUS ORNSTEIN-UHLENBECK SPATIAL
# ============================================================

def generate_ou_spatial_process(
    x,
    theta=1.0 / 100.0,
    sigma=1.5,
    seed=42,
):
    positions = validate_array(
        "x",
        x,
        minimum_size=2,
    )

    theta = validate_positive(
        "theta",
        theta,
    )

    sigma = validate_nonnegative(
        "sigma",
        sigma,
    )

    dx_values = np.diff(positions)

    if np.any(dx_values <= 0):
        raise ValueError(
            "La grille doit être strictement croissante."
        )

    rng = np.random.default_rng(seed)

    process = np.zeros_like(positions)

    stationary_std = (
        sigma / np.sqrt(2.0 * theta)
    )

    process[0] = rng.normal(
        0.0,
        stationary_std,
    )

    for i, local_dx in enumerate(
        dx_values,
        start=1,
    ):
        a = np.exp(-theta * local_dx)

        variance = (
            sigma**2
            * (1.0 - np.exp(-2.0 * theta * local_dx))
            / (2.0 * theta)
        )

        process[i] = (
            a * process[i - 1]
            + rng.normal(
                0.0,
                np.sqrt(max(variance, 0.0)),
            )
        )

    return process


# ============================================================
# MOMENTS SPATIAUX
# ============================================================

def calculate_spatial_moments(
    x,
    signal,
):
    positions = validate_array(
        "x",
        x,
        minimum_size=2,
    )

    values = validate_array(
        "signal",
        signal,
        minimum_size=2,
    )

    if positions.shape != values.shape:
        raise ValueError(
            "x et signal doivent avoir la même forme."
        )

    weights = np.abs(values)
    total_weight = float(np.sum(weights))

    if total_weight <= np.finfo(float).eps:
        return 0.0, 0.0

    first_moment = float(
        np.sum(positions * weights)
        / total_weight
    )

    variance = float(
        np.sum(
            (positions - first_moment) ** 2
            * weights
        )
        / total_weight
    )

    second_moment = float(
        np.sqrt(max(variance, 0.0))
    )

    return first_moment, second_moment


# ============================================================
# COVARIANCE À RETARDS SPATIAUX
# ============================================================

def calculate_lag_covariance_spectrum(
    signal,
    embedding_dimension=16,
):
    """
    Matrice de covariance construite à partir de vecteurs
    retardés du signal spatial.

    Le rang et le spectre décrivent la structure numérique
    de l'échantillon. Ils ne démontrent pas une résonance.
    """

    values = validate_array(
        "signal",
        signal,
        minimum_size=4,
    )

    if not isinstance(embedding_dimension, int):
        raise ValueError(
            "embedding_dimension doit être entier."
        )

    if embedding_dimension < 2:
        raise ValueError(
            "embedding_dimension doit être >= 2."
        )

    if embedding_dimension >= values.size:
        raise ValueError(
            "Dimension d'encastrement trop grande."
        )

    centered = values - np.mean(values)

    observations = np.vstack([
        centered[
            i:values.size - embedding_dimension + i + 1
        ]
        for i in range(embedding_dimension)
    ])

    covariance = np.cov(
        observations,
        bias=True,
    )

    covariance = np.atleast_2d(covariance)

    covariance = 0.5 * (
        covariance + covariance.T
    )

    eigenvalues = np.linalg.eigvalsh(
        covariance
    )

    eigenvalues = np.maximum(
        eigenvalues,
        0.0,
    )

    eigenvalues = np.sort(eigenvalues)

    maximum_eigenvalue = float(
        np.max(eigenvalues)
    )

    if maximum_eigenvalue > 0:
        tolerance = (
            np.finfo(float).eps
            * maximum_eigenvalue
            * embedding_dimension
        )
    else:
        tolerance = 0.0

    covariance_rank = int(
        np.sum(eigenvalues > tolerance)
    )

    spectral_gap = float(
        eigenvalues[-1] - eigenvalues[-2]
    )

    return (
        eigenvalues,
        spectral_gap,
        covariance_rank,
    )


# ============================================================
# ENTROPIE STATISTIQUE NORMALISÉE
# ============================================================

def calculate_normalized_entropy(signal):
    values = validate_array(
        "signal",
        signal,
    )

    energy = np.abs(values) ** 2
    total = float(np.sum(energy))

    if total <= 0:
        return 0.0

    probabilities = energy / total
    probabilities = probabilities[probabilities > 0]

    entropy = -np.sum(
        probabilities * np.log2(probabilities)
    )

    maximum = np.log2(values.size)

    if maximum <= 0:
        return 0.0

    return float(entropy / maximum)


# ============================================================
# EXPORT CSV — DONNÉES SPATIALES
# ============================================================

def export_master_csv(
    result,
    destination,
):
    destination = Path(destination)

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with destination.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "position_x_m",
            "terrain_m",
            "terrain_slope",
            "humidite_relative",
            "champ_electrique_V_m",
            "densite_ions_positifs_m3",
            "densite_ions_negatifs_m3",
            "densite_charge_C_m3",
            "force_electrostatique_N_m3",
            "force_filtree_debye_N_m3",
            "fluctuation_OU",
            "signal_composite",
            "signal_filtre_diagnostique",
            "proxy_energie",
        ])

        for values in zip(
            result.x,
            result.terrain,
            result.terrain_slope,
            result.relative_humidity,
            result.electric_field,
            result.positive_ion_density,
            result.negative_ion_density,
            result.charge_density,
            result.electric_force,
            result.debye_filtered_force,
            result.background_fluctuation,
            result.composite_signal,
            result.diagnostic_filtered_signal,
            result.energy_density_proxy,
        ):
            writer.writerow(values)

    return destination


# ============================================================
# EXPORT CSV — SPECTRE MATRICIEL
# ============================================================

def export_matrix_spectrum_csv(
    result,
    destination,
):
    """
    Exporte les valeurs propres de la covariance spatiale.

    Les valeurs propres sont présentées en ordre décroissant.
    Ce fichier contient le spectre, pas la matrice de covariance
    complète.
    """

    destination = Path(destination)

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    eigenvalues = np.asarray(
        result.matrix.covariance_eigenvalues,
        dtype=float,
    )

    if eigenvalues.ndim != 1:
        raise ValueError(
            "Le spectre doit être un tableau unidimensionnel."
        )

    if not np.all(np.isfinite(eigenvalues)):
        raise ValueError(
            "Le spectre contient des valeurs non finies."
        )

    if np.any(eigenvalues < 0.0):
        raise ValueError(
            "Une valeur propre négative a été détectée."
        )

    eigenvalues = eigenvalues[::-1].copy()

    total = float(np.sum(eigenvalues))

    if total > 0.0:
        normalized = eigenvalues / total
    else:
        normalized = np.zeros_like(eigenvalues)

    cumulative = np.cumsum(normalized)

    with destination.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "eigenvalue_rank",
            "covariance_eigenvalue",
            "normalized_eigenvalue",
            "cumulative_spectral_energy",
            "covariance_rank",
            "spectral_gap",
        ])

        for index, value in enumerate(eigenvalues, start=1):
            writer.writerow([
                index,
                float(value),
                float(normalized[index - 1]),
                float(cumulative[index - 1]),
                int(result.matrix.covariance_rank),
                float(result.matrix.spectral_gap),
            ])

    return destination


# ============================================================
# TABLEAU DE BORD GRAPHIQUE
# ============================================================

def generate_dashboard(
    result,
    destination="results/sherbrooke_ehd_master_dashboard.png",
    dpi=180,
):
    """
    Produit un tableau de bord de six graphiques :

    1. Orographie et pente.
    2. Champ électrique et humidité.
    3. Densités ioniques.
    4. Force électrostatique brute et filtrée.
    5. Fluctuations OU et signaux filtrés.
    6. Spectre des valeurs propres et énergie cumulée.

    Matplotlib est requis uniquement pour cette fonction.
    """

    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError(
            "Matplotlib est nécessaire pour générer le tableau "
            "de bord. Les calculs et exports CSV restent "
            "disponibles sans Matplotlib."
        ) from exc

    destination = Path(destination)
    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    x = result.x

    fig, axes = plt.subplots(
        3,
        2,
        figsize=(16, 13),
        constrained_layout=True,
    )

    fig.suptitle(
        "SHERBROOKE EHD MASTER SYSTEM — VERSION 3.1\n"
        "Simulation spatiale synthétique et diagnostics matriciels",
        fontsize=15,
        fontweight="bold",
    )

    # --------------------------------------------------------
    # 1. OROGRAPHIE ET PENTE
    # --------------------------------------------------------

    ax = axes[0, 0]

    line_terrain = ax.plot(
        x,
        result.terrain,
        label="Altitude du terrain",
        linewidth=2.0,
    )

    ax.set_title("1. Orographie et pente")
    ax.set_xlabel("Distance spatiale (m)")
    ax.set_ylabel("Altitude (m)")
    ax.grid(True, alpha=0.25)

    ax_slope = ax.twinx()

    line_slope = ax_slope.plot(
        x,
        result.terrain_slope,
        label="Pente",
        linestyle="--",
        linewidth=1.5,
    )

    ax_slope.set_ylabel("Pente (m/m)")

    lines = line_terrain + line_slope
    labels = [line.get_label() for line in lines]

    ax.legend(lines, labels, loc="best")

    # --------------------------------------------------------
    # 2. CHAMP ÉLECTRIQUE ET HUMIDITÉ
    # --------------------------------------------------------

    ax = axes[0, 1]

    line_field = ax.plot(
        x,
        result.electric_field,
        label="Champ électrique",
        linewidth=2.0,
    )

    ax.set_title("2. Environnement électrique")
    ax.set_xlabel("Distance spatiale (m)")
    ax.set_ylabel("Champ électrique (V/m)")
    ax.grid(True, alpha=0.25)

    ax_humidity = ax.twinx()

    line_humidity = ax_humidity.plot(
        x,
        result.relative_humidity * 100.0,
        label="Humidité relative",
        linestyle="--",
        linewidth=1.5,
    )

    ax_humidity.set_ylabel("Humidité relative (%)")

    lines = line_field + line_humidity
    labels = [line.get_label() for line in lines]

    ax.legend(lines, labels, loc="best")

    # --------------------------------------------------------
    # 3. DENSITÉS IONIQUES
    # --------------------------------------------------------

    ax = axes[1, 0]

    ax.plot(
        x,
        result.positive_ion_density,
        label="Ions positifs",
        linewidth=2.0,
    )

    ax.plot(
        x,
        result.negative_ion_density,
        label="Ions négatifs",
        linewidth=2.0,
        linestyle="--",
    )

    ax.set_title("3. Populations ioniques")
    ax.set_xlabel("Distance spatiale (m)")
    ax.set_ylabel("Densité ionique (m⁻³)")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")

    # --------------------------------------------------------
    # 4. FORCE ÉLECTROSTATIQUE
    # --------------------------------------------------------

    ax = axes[1, 1]

    ax.plot(
        x,
        result.electric_force,
        label="Force brute",
        linewidth=2.0,
    )

    ax.plot(
        x,
        result.debye_filtered_force,
        label="Force filtrée — Debye",
        linewidth=1.8,
        linestyle="--",
    )

    ax.set_title("4. Force électrostatique volumique")
    ax.set_xlabel("Distance spatiale (m)")
    ax.set_ylabel("Force volumique (N/m³)")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")

    # --------------------------------------------------------
    # 5. FLUCTUATIONS ET FILTRAGE
    # --------------------------------------------------------

    ax = axes[2, 0]

    ax.plot(
        x,
        result.background_fluctuation,
        label="Fluctuation OU",
        linewidth=1.1,
        alpha=0.75,
    )

    ax.plot(
        x,
        result.composite_signal,
        label="Signal composite",
        linewidth=1.3,
    )

    ax.plot(
        x,
        result.diagnostic_filtered_signal,
        label="Signal filtré diagnostique",
        linewidth=2.0,
        linestyle="--",
    )

    ax.set_title("5. Fluctuations et filtrage spatial")
    ax.set_xlabel("Distance spatiale (m)")
    ax.set_ylabel("Amplitude (unités du signal)")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")

    # --------------------------------------------------------
    # 6. SPECTRE MATRICIEL
    # --------------------------------------------------------

    ax = axes[2, 1]

    eigenvalues = np.asarray(
        result.matrix.covariance_eigenvalues,
        dtype=float,
    )[::-1]

    indices = np.arange(1, eigenvalues.size + 1)

    total = float(np.sum(eigenvalues))

    if total > 0:
        normalized = eigenvalues / total
    else:
        normalized = np.zeros_like(eigenvalues)

    cumulative = np.cumsum(normalized)

    ax.plot(
        indices,
        eigenvalues,
        marker="o",
        markersize=3,
        linewidth=1.5,
        label="Valeurs propres",
    )

    ax.set_title(
        "6. Spectre de covariance spatiale"
    )

    ax.set_xlabel("Rang spectral")
    ax.set_ylabel("Valeur propre")
    ax.grid(True, alpha=0.25)

    ax_cumulative = ax.twinx()

    ax_cumulative.plot(
        indices,
        cumulative,
        linestyle="--",
        linewidth=1.8,
        label="Énergie spectrale cumulée",
    )

    ax_cumulative.set_ylabel(
        "Énergie spectrale cumulée"
    )

    ax_cumulative.set_ylim(0.0, 1.05)

    lines_1, labels_1 = ax.get_legend_handles_labels()
    lines_2, labels_2 = ax_cumulative.get_legend_handles_labels()

    ax.legend(
        lines_1 + lines_2,
        labels_1 + labels_2,
        loc="best",
    )

    # --------------------------------------------------------
    # SAUVEGARDE
    # --------------------------------------------------------

    fig.savefig(
        destination,
        dpi=dpi,
        bbox_inches="tight",
    )

    plt.close(fig)

    return destination


# ============================================================
# MOTEUR PRINCIPAL INTÉGRÉ
# ============================================================

def executer_modele_integre(
    nx=200,
    dx=2.5,
    advection_velocity=10.0,
    temperature=STANDARD_TEMPERATURE,
    positive_density_m3=1.2e9,
    negative_density_m3=1.0e9,
    diagnostic_cutoff_length=10.0,
    ou_theta=1.0 / 100.0,
    ou_sigma=1.5,
    seed=42,
    embedding_dimension=16,
    output_path="results/sherbrooke_ehd_master_results.csv",
    spectrum_path="results/sherbrooke_ehd_master_spectrum.csv",
    plot_path="results/sherbrooke_ehd_master_dashboard.png",
):
    """
    Exécute le moteur EHD intégré.

    Les chemins d'export peuvent être définis à None
    pour désactiver individuellement une sortie.
    """

    # --------------------------------------------------------
    # 1. GRILLE
    # --------------------------------------------------------

    x, domain_length = build_spatial_grid(
        nx=nx,
        dx=dx,
    )

    # --------------------------------------------------------
    # 2. OROGRAPHIE
    # --------------------------------------------------------

    terrain, terrain_slope = build_topography(x)

    # --------------------------------------------------------
    # 3. ENVIRONNEMENT ÉLECTRIQUE
    # --------------------------------------------------------

    (
        relative_humidity,
        electric_field,
        positive_density,
        negative_density,
    ) = build_electrical_environment(
        x,
        positive_density_m3=positive_density_m3,
        negative_density_m3=negative_density_m3,
    )

    # --------------------------------------------------------
    # 4. CHARGE ET FORCE
    # --------------------------------------------------------

    charge_density = calculate_charge_density(
        positive_density,
        negative_density,
    )

    electric_force = calculate_electric_force(
        charge_density,
        electric_field,
    )

    # --------------------------------------------------------
    # 5. ÉCHELLES PHYSIQUES
    # --------------------------------------------------------

    scales = compute_physical_scales(
        positive_density=positive_density,
        negative_density=negative_density,
        electric_field=electric_field,
        domain_length=domain_length,
        dx=dx,
        advection_velocity=advection_velocity,
        temperature=temperature,
    )

    # --------------------------------------------------------
    # 6. FILTRAGE DE DEBYE
    # --------------------------------------------------------

    debye_filtered_force = apply_spatial_screening_filter(
        signal=electric_force,
        dx=dx,
        debye_length_m=scales.debye_length_m,
    )

    # --------------------------------------------------------
    # 7. FLUCTUATIONS OU
    # --------------------------------------------------------

    background = generate_ou_spatial_process(
        x,
        theta=ou_theta,
        sigma=ou_sigma,
        seed=seed,
    )

    # --------------------------------------------------------
    # 8. SIGNAL COMPOSITE
    # --------------------------------------------------------

    force_scale = max(
        float(np.max(np.abs(electric_force))),
        1e-30,
    )

    composite_signal = (
        background
        + electric_force / force_scale
    )

    # --------------------------------------------------------
    # 9. FILTRAGE DIAGNOSTIQUE INDÉPENDANT
    # --------------------------------------------------------

    filtered_signal = diagnostic_spatial_low_pass(
        signal=composite_signal,
        x=x,
        cutoff_length=diagnostic_cutoff_length,
    )

    # --------------------------------------------------------
    # 10. PROXY ÉNERGÉTIQUE ET ENTROPIE
    # --------------------------------------------------------

    energy_proxy = np.abs(filtered_signal) ** 2

    normalized_entropy = calculate_normalized_entropy(
        filtered_signal
    )

    # --------------------------------------------------------
    # 11. MOMENTS SPATIAUX
    # --------------------------------------------------------

    first_moment, second_moment = (
        calculate_spatial_moments(
            x,
            debye_filtered_force,
        )
    )

    # --------------------------------------------------------
    # 12. ANALYSE MATRICIELLE
    # --------------------------------------------------------

    if not isinstance(embedding_dimension, int):
        raise ValueError(
            "embedding_dimension doit être entier."
        )

    if embedding_dimension < 2:
        raise ValueError(
            "embedding_dimension doit être >= 2."
        )

    dimension = min(
        embedding_dimension,
        nx - 1,
    )

    (
        covariance_eigenvalues,
        spectral_gap,
        covariance_rank,
    ) = calculate_lag_covariance_spectrum(
        debye_filtered_force,
        embedding_dimension=dimension,
    )

    # --------------------------------------------------------
    # 13. IMMUTABILITÉ DES TABLEAUX
    # --------------------------------------------------------

    frozen = {
        "x": immutable_array(x),
        "terrain": immutable_array(terrain),
        "terrain_slope": immutable_array(terrain_slope),
        "relative_humidity": immutable_array(relative_humidity),
        "electric_field": immutable_array(electric_field),
        "positive_ion_density": immutable_array(positive_density),
        "negative_ion_density": immutable_array(negative_density),
        "charge_density": immutable_array(charge_density),
        "electric_force": immutable_array(electric_force),
        "debye_filtered_force": immutable_array(debye_filtered_force),
        "background_fluctuation": immutable_array(background),
        "composite_signal": immutable_array(composite_signal),
        "diagnostic_filtered_signal": immutable_array(filtered_signal),
        "energy_density_proxy": immutable_array(energy_proxy),
    }

    matrix = MatrixDiagnostics(
        first_moment_m=float(first_moment),
        second_moment_m=float(second_moment),
        covariance_eigenvalues=immutable_array(
            covariance_eigenvalues
        ),
        spectral_gap=float(spectral_gap),
        covariance_rank=int(covariance_rank),
    )

    result = MasterResult(
        x=frozen["x"],
        terrain=frozen["terrain"],
        terrain_slope=frozen["terrain_slope"],
        relative_humidity=frozen["relative_humidity"],
        electric_field=frozen["electric_field"],
        positive_ion_density=frozen["positive_ion_density"],
        negative_ion_density=frozen["negative_ion_density"],
        charge_density=frozen["charge_density"],
        electric_force=frozen["electric_force"],
        debye_filtered_force=frozen["debye_filtered_force"],
        scales=scales,
        matrix=matrix,
        background_fluctuation=frozen["background_fluctuation"],
        composite_signal=frozen["composite_signal"],
        diagnostic_filtered_signal=frozen["diagnostic_filtered_signal"],
        energy_density_proxy=frozen["energy_density_proxy"],
        normalized_entropy=float(normalized_entropy),
    )

    # --------------------------------------------------------
    # 14. EXPORT DES DEUX TABLEAUX
    # --------------------------------------------------------

    if output_path is not None:
        export_master_csv(
            result,
            output_path,
        )

    if spectrum_path is not None:
        export_matrix_spectrum_csv(
            result,
            spectrum_path,
        )

    # --------------------------------------------------------
    # 15. GÉNÉRATION DU TABLEAU DE BORD
    # --------------------------------------------------------

    if plot_path is not None:
        generate_dashboard(
            result,
            destination=plot_path,
        )

    return result


# ============================================================
# RAPPORT SYNTHÉTIQUE
# ============================================================

def afficher_rapport(result):
    scales = result.scales
    matrix = result.matrix

    print("=" * 76)
    print("AXIOMS BASE LABS")
    print("SHERBROOKE EHD MASTER SYSTEM — VERSION 3.1")
    print("=" * 76)

    print("\n1. DOMAINE SPATIAL")

    print(
        f"Nombre de points : {result.x.size}"
    )

    print(
        f"Longueur du domaine : "
        f"{result.x.size * (result.x[1] - result.x[0]):.3f} m"
    )

    print(
        f"Altitude orographique maximale : "
        f"{np.max(result.terrain):.6f} m"
    )

    print("\n2. ÉCHELLES PHYSIQUES")

    print(
        f"Longueur de Debye : "
        f"{scales.debye_length_m:.6e} m"
    )

    print(
        f"Conductivité ionique : "
        f"{scales.conductivity_S_per_m:.6e} S/m"
    )

    print(
        f"Temps de relaxation de Maxwell : "
        f"{scales.maxwell_relaxation_time_s:.6e} s"
    )

    print(
        f"Dérive des ions positifs : "
        f"{scales.mean_drift_velocity_pos_m_s:.6f} m/s"
    )

    print(
        f"Dérive des ions négatifs : "
        f"{scales.mean_drift_velocity_neg_m_s:.6f} m/s"
    )

    print(
        f"Reynolds électrique : "
        f"{scales.electric_reynolds_number:.6e}"
    )

    print(
        f"Rapport Debye / maillage : "
        f"{scales.debye_resolution_ratio:.6e}"
    )

    print("\n3. CHARGE ET FORCE")

    print(
        f"Charge volumique moyenne : "
        f"{np.mean(result.charge_density):.6e} C/m³"
    )

    print(
        f"Force volumique moyenne : "
        f"{np.mean(result.electric_force):.6e} N/m³"
    )

    print(
        f"Force volumique maximale : "
        f"{np.max(np.abs(result.electric_force)):.6e} N/m³"
    )

    print("\n4. ANALYSE SPATIALE MATRICIELLE")

    print(
        f"Centre spatial pondéré : "
        f"{matrix.first_moment_m:.6f} m"
    )

    print(
        f"Dispersion spatiale : "
        f"{matrix.second_moment_m:.6f} m"
    )

    print(
        f"Rang de covariance : "
        f"{matrix.covariance_rank}"
    )

    print(
        f"Écart spectral : "
        f"{matrix.spectral_gap:.6e}"
    )

    print("\n5. DIAGNOSTICS STATISTIQUES")

    print(
        f"Entropie spatiale normalisée : "
        f"{result.normalized_entropy:.6f}"
    )

    print(
        f"Amplitude OU maximale : "
        f"{np.max(np.abs(result.background_fluctuation)):.6f}"
    )

    print(
        f"Énergie proxy moyenne : "
        f"{np.mean(result.energy_density_proxy):.6e}"
    )

    print("\n6. STATUT")

    print("Scénario : SYNTHÉTIQUE")
    print("Calibration terrain : NON EFFECTUÉE")
    print("Validation EHD complète : NON EFFECTUÉE")

    print("=" * 76)


# ============================================================
# EXÉCUTION DIRECTE
# ============================================================

if __name__ == "__main__":

    result = executer_modele_integre(
        nx=200,
        dx=2.5,
        advection_velocity=10.0,
        diagnostic_cutoff_length=10.0,
        seed=42,
        embedding_dimension=16,
        output_path=(
            "results/sherbrooke_ehd_master_results.csv"
        ),
        spectrum_path=(
            "results/sherbrooke_ehd_master_spectrum.csv"
        ),
        plot_path=(
            "results/sherbrooke_ehd_master_dashboard.png"
        ),
    )

    afficher_rapport(result)

    print("\nFICHIERS PRODUITS")
    print(
        "CSV spatial : "
        "results/sherbrooke_ehd_master_results.csv"
    )
    print(
        "CSV spectral : "
        "results/sherbrooke_ehd_master_spectrum.csv"
    )
    print(
        "Tableau de bord : "
        "results/sherbrooke_ehd_master_dashboard.png"
    )
