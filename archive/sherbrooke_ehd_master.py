
#!/usr/bin/env python3
"""
AXIOMS BASE LABS
Sherbrooke EHD Master System — version 2.2 corrigée

Moteur exploratoire intégré :
- orographie 1D synthétique ;
- champ électrique spatial imposé ;
- densités ioniques positives et négatives ;
- charge volumique nette ;
- force électrostatique volumique ;
- longueur de Debye ;
- conductivité ionique ;
- temps de relaxation de Maxwell ;
- vitesses de dérive signées ;
- nombre de Reynolds électrique ;
- rapport de résolution de Debye ;
- fluctuations spatiales Ornstein-Uhlenbeck ;
- filtrage spectral diagnostique indépendant ;
- tableaux retournés non modifiables.

IMPORTANT :
Les paramètres électriques et ioniques sont synthétiques.
Les résultats ne constituent pas des mesures atmosphériques
de Sherbrooke ni une validation d'un modèle EHD complet.
"""

from dataclasses import dataclass
from pathlib import Path
import csv

import numpy as np


# ---------------------------------------------------------------------
# CONSTANTES SI
# ---------------------------------------------------------------------

ELEMENTARY_CHARGE = 1.602176634e-19
VACUUM_PERMITTIVITY = 8.8541878128e-12
BOLTZMANN_CONSTANT = 1.380649e-23

AIR_DENSITY = 1.225
AIR_KINEMATIC_VISCOSITY = 1.5e-5

STANDARD_TEMPERATURE = 288.15

ION_MOBILITY_POS = 1.4e-4
ION_MOBILITY_NEG = 1.6e-4


# ---------------------------------------------------------------------
# STRUCTURES
# ---------------------------------------------------------------------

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
class MasterResult:
    x: np.ndarray
    terrain: np.ndarray
    terrain_slope: np.ndarray
    electric_field: np.ndarray
    positive_ion_density: np.ndarray
    negative_ion_density: np.ndarray
    charge_density: np.ndarray
    electric_force: np.ndarray
    scales: PhysicalScales
    background_fluctuation: np.ndarray
    diagnostic_filtered_signal: np.ndarray
    energy_density_proxy: np.ndarray
    normalized_entropy: float


# ---------------------------------------------------------------------
# VALIDATION ET IMMUTABILITÉ
# ---------------------------------------------------------------------

def validate_array(name, values, minimum_size=1):
    array = np.asarray(values, dtype=float)

    if array.ndim != 1:
        raise ValueError(f"{name} doit être un tableau 1D.")

    if len(array) < minimum_size:
        raise ValueError(f"{name} contient trop peu de valeurs.")

    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contient des valeurs non finies.")

    return array


def immutable_array(values):
    """
    Produit un tableau NumPy adossé à un objet bytes immuable.
    Le tableau ne peut pas être rendu modifiable avec setflags().
    """
    array = np.ascontiguousarray(values, dtype=float)
    frozen = np.frombuffer(
        array.tobytes(),
        dtype=array.dtype
    ).reshape(array.shape)

    return frozen


# ---------------------------------------------------------------------
# ÉCHELLES PHYSIQUES
# ---------------------------------------------------------------------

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
    """
    Échelles moyennes du scénario.

    Le champ électrique est supposé orienté dans le sens positif
    de l'axe x.

    La vitesse de dérive des ions négatifs est donc signée négativement.
    """

    n_pos = validate_array("positive_density", positive_density)
    n_neg = validate_array("negative_density", negative_density)
    field = validate_array("electric_field", electric_field)

    if not (n_pos.shape == n_neg.shape == field.shape):
        raise ValueError("Les tableaux physiques doivent avoir la même taille.")

    if np.any(n_pos < 0) or np.any(n_neg < 0):
        raise ValueError("Les densités ioniques doivent être positives ou nulles.")

    if temperature <= 0:
        raise ValueError("La température doit être positive.")

    if domain_length <= 0 or dx <= 0:
        raise ValueError("Les dimensions spatiales doivent être positives.")

    if advection_velocity < 0:
        raise ValueError("La vitesse d'advection doit être positive ou nulle.")

    if mu_pos <= 0 or mu_neg <= 0:
        raise ValueError("Les mobilités ioniques doivent être positives.")

    n_pos_mean = float(np.mean(n_pos))
    n_neg_mean = float(np.mean(n_neg))
    e_mean = float(np.mean(np.abs(field)))

    total_density = n_pos_mean + n_neg_mean

    if total_density <= 0:
        raise ValueError("Densité ionique totale nulle.")

    # 1. Longueur de Debye
    debye_length = np.sqrt(
        VACUUM_PERMITTIVITY
        * BOLTZMANN_CONSTANT
        * temperature
        / (ELEMENTARY_CHARGE**2 * total_density)
    )

    # 2. Conductivité ionique
    conductivity = ELEMENTARY_CHARGE * (
        mu_pos * n_pos_mean + mu_neg * n_neg_mean
    )

    if conductivity <= 0:
        raise ValueError("Conductivité ionique non positive.")

    # 3. Relaxation de Maxwell
    tau_maxwell = VACUUM_PERMITTIVITY / conductivity

    # 4. Vitesses de dérive signées
    drift_pos = mu_pos * e_mean
    drift_neg = -mu_neg * e_mean

    # 5. Reynolds électrique
    #
    # Re_E = tau_M / tau_adv
    #      = tau_M * U / L
    #
    # Re_E > 1 : transport plus rapide que relaxation.
    reynolds_electric = (
        tau_maxwell * advection_velocity / domain_length
    )

    # 6. Résolution de la longueur de Debye
    #
    # Ratio << 1 : longueur de Debye sous le pas spatial.
    # Cela indique une échelle non résolue, pas une preuve
    # autonome de quasi-neutralité.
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


# ---------------------------------------------------------------------
# OROGRAPHIE
# ---------------------------------------------------------------------

def build_topography(
    x,
    amplitude=12.0,
    center=180.0,
    width=40.0,
):
    if width <= 0:
        raise ValueError("La largeur orographique doit être positive.")

    terrain = amplitude / (
        1.0 + np.exp(-(x - center) / width)
    )

    slope = np.gradient(terrain, x)

    return terrain, slope


# ---------------------------------------------------------------------
# ENVIRONNEMENT ÉLECTRIQUE SYNTHÉTIQUE
# ---------------------------------------------------------------------

def build_electrical_environment(x):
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
    positive_density,
    negative_density,
):
    n_pos = validate_array("positive_density", positive_density)
    n_neg = validate_array("negative_density", negative_density)

    if n_pos.shape != n_neg.shape:
        raise ValueError("Les densités ioniques doivent être compatibles.")

    if np.any(n_pos < 0) or np.any(n_neg < 0):
        raise ValueError("Densités ioniques négatives interdites.")

    return ELEMENTARY_CHARGE * (n_pos - n_neg)


def calculate_electric_force(charge_density, electric_field):
    rho = validate_array("charge_density", charge_density)
    field = validate_array("electric_field", electric_field)

    if rho.shape != field.shape:
        raise ValueError("Charge et champ électrique incompatibles.")

    return rho * field


# ---------------------------------------------------------------------
# FILTRAGE NUMÉRIQUE DIAGNOSTIQUE
# ---------------------------------------------------------------------

def diagnostic_spatial_low_pass(
    signal,
    x,
    cutoff_length=10.0,
):
    """
    Filtrage spatial spectral d'ordre 2.

    Ce filtre est un outil numérique de diagnostic.
    Il ne représente ni l'écrantage de Debye ni la relaxation
    de Maxwell.
    """

    values = validate_array("signal", signal, minimum_size=2)
    positions = validate_array("x", x, minimum_size=2)

    if values.shape != positions.shape:
        raise ValueError("Signal et grille spatiale incompatibles.")

    if cutoff_length <= 0:
        raise ValueError("La longueur de coupure doit être positive.")

    dx_values = np.diff(positions)
    dx = float(np.mean(dx_values))

    if np.any(dx_values <= 0):
        raise ValueError("La grille spatiale doit être croissante.")

    if not np.allclose(dx_values, dx, atol=1e-8):
        raise ValueError("Le filtre exige une grille uniforme.")

    k = 2.0 * np.pi * np.fft.fftfreq(
        len(values),
        d=dx,
    )

    transfer = 1.0 / (
        1.0 + (k * cutoff_length) ** 2
    )

    spectrum = np.fft.fft(values)

    return np.fft.ifft(spectrum * transfer).real


# ---------------------------------------------------------------------
# PROCESSUS ORNSTEIN-UHLENBECK SPATIAL
# ---------------------------------------------------------------------

def generate_ou_spatial_process(
    x,
    theta=1.0 / 100.0,
    sigma=1.5,
    seed=42,
):
    positions = validate_array("x", x, minimum_size=2)

    if theta <= 0:
        raise ValueError("theta doit être strictement positif.")

    if sigma < 0:
        raise ValueError("sigma ne peut pas être négatif.")

    dx_values = np.diff(positions)

    if np.any(dx_values <= 0):
        raise ValueError("La grille doit être strictement croissante.")

    rng = np.random.default_rng(seed)

    process = np.zeros_like(positions)

    stationary_std = sigma / np.sqrt(2.0 * theta)

    process[0] = rng.normal(
        0.0,
        stationary_std,
    )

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
# ENTROPIE STATISTIQUE NORMALISÉE
# ---------------------------------------------------------------------

def calculate_normalized_entropy(signal):
    values = validate_array("signal", signal)

    energy = np.abs(values) ** 2
    total = float(np.sum(energy))

    if total <= 0:
        return 0.0

    probabilities = energy / total
    probabilities = probabilities[probabilities > 0]

    entropy = -np.sum(
        probabilities * np.log2(probabilities)
    )

    maximum = np.log2(len(values))

    if maximum <= 0:
        return 0.0

    return float(entropy / maximum)


# ---------------------------------------------------------------------
# MOTEUR PRINCIPAL
# ---------------------------------------------------------------------

def executer_modele_integre(
    nx=200,
    dx=2.5,
    advection_velocity=10.0,
    diagnostic_cutoff_length=10.0,
    seed=42,
    output_path=None,
):
    if nx < 10:
        raise ValueError("nx doit être au moins égal à 10.")

    if dx <= 0:
        raise ValueError("dx doit être positif.")

    if advection_velocity < 0:
        raise ValueError("La vitesse d'advection ne peut être négative.")

    # 1. Grille périodique de N points.
    # La longueur de période FFT vaut N * dx.
    x = np.arange(nx, dtype=float) * dx
    domain_length = float(nx * dx)

    # 2. Orograhie synthétique
    terrain, terrain_slope = build_topography(x)

    # 3. Environnement ionique et électrique
    (
        e_field,
        pos_density,
        neg_density,
    ) = build_electrical_environment(x)

    charge_density = calculate_charge_density(
        pos_density,
        neg_density,
    )

    electric_force = calculate_electric_force(
        charge_density,
        e_field,
    )

    # 4. Échelles physiques
    scales = compute_physical_scales(
        positive_density=pos_density,
        negative_density=neg_density,
        electric_field=e_field,
        domain_length=domain_length,
        dx=dx,
        advection_velocity=advection_velocity,
    )

    # 5. Fluctuations de fond
    background = generate_ou_spatial_process(
        x,
        seed=seed,
    )

    # 6. Signal composite diagnostique
    force_scale = max(
        float(np.max(np.abs(electric_force))),
        1e-30,
    )

    composite_signal = (
        background + electric_force / force_scale
    )

    # 7. Lissage numérique indépendant des échelles physiques
    filtered_signal = diagnostic_spatial_low_pass(
        signal=composite_signal,
        x=x,
        cutoff_length=diagnostic_cutoff_length,
    )

    # 8. Diagnostics statistiques
    energy_proxy = np.abs(filtered_signal) ** 2

    normalized_entropy = calculate_normalized_entropy(
        filtered_signal
    )

    # 9. Gel effectif des tableaux
    frozen = {
        "x": immutable_array(x),
        "terrain": immutable_array(terrain),
        "terrain_slope": immutable_array(terrain_slope),
        "electric_field": immutable_array(e_field),
        "positive_ion_density": immutable_array(pos_density),
        "negative_ion_density": immutable_array(neg_density),
        "charge_density": immutable_array(charge_density),
        "electric_force": immutable_array(electric_force),
        "background_fluctuation": immutable_array(background),
        "diagnostic_filtered_signal": immutable_array(filtered_signal),
        "energy_density_proxy": immutable_array(energy_proxy),
    }

    result = MasterResult(
        x=frozen["x"],
        terrain=frozen["terrain"],
        terrain_slope=frozen["terrain_slope"],
        electric_field=frozen["electric_field"],
        positive_ion_density=frozen["positive_ion_density"],
        negative_ion_density=frozen["negative_ion_density"],
        charge_density=frozen["charge_density"],
        electric_force=frozen["electric_force"],
        scales=scales,
        background_fluctuation=frozen["background_fluctuation"],
        diagnostic_filtered_signal=frozen["diagnostic_filtered_signal"],
        energy_density_proxy=frozen["energy_density_proxy"],
        normalized_entropy=normalized_entropy,
    )

    # 10. Export CSV facultatif
    if output_path is not None:
        out_path = Path(output_path)

        try:
            out_path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            with out_path.open(
                "w",
                newline="",
                encoding="utf-8",
            ) as file:

                writer = csv.writer(file)

                writer.writerow([
                    "position_x_m",
                    "terrain_m",
                    "E_V_m",
                    "n_positive_m3",
                    "n_negative_m3",
                    "charge_C_m3",
                    "force_N_m3",
                    "background",
                    "filtered_signal",
                    "energy_proxy",
                ])

                for i in range(nx):
                    writer.writerow([
                        result.x[i],
                        result.terrain[i],
                        result.electric_field[i],
                        result.positive_ion_density[i],
                        result.negative_ion_density[i],
                        result.charge_density[i],
                        result.electric_force[i],
                        result.background_fluctuation[i],
                        result.diagnostic_filtered_signal[i],
                        result.energy_density_proxy[i],
                    ])

        except OSError as error:
            print(f"Export CSV impossible : {error}")

    return result


# ---------------------------------------------------------------------
# EXÉCUTION
# ---------------------------------------------------------------------

if __name__ == "__main__":

    result = executer_modele_integre()
    scales = result.scales

    print("=" * 72)
    print("SHERBROOKE EHD — MOTEUR D'INVESTIGATION 2.2")
    print("=" * 72)

    print("\nÉCHELLES PHYSIQUES :")

    print(
        f"Longueur de Debye : "
        f"{scales.debye_length_m:.6e} m"
    )

    print(
        f"Conductivité ionique : "
        f"{scales.conductivity_S_per_m:.6e} S/m"
    )

    print(
        f"Temps de Maxwell : "
        f"{scales.maxwell_relaxation_time_s:.4f} s"
    )

    print(
        f"Dérive ions positifs : "
        f"{scales.mean_drift_velocity_pos_m_s:.6f} m/s"
    )

    print(
        f"Dérive ions négatifs : "
        f"{scales.mean_drift_velocity_neg_m_s:.6f} m/s"
    )

    print(
        f"Reynolds électrique : "
        f"{scales.electric_reynolds_number:.6f}"
    )

    print(
        f"Rapport Debye / maillage : "
        f"{scales.debye_resolution_ratio:.6e}"
    )

    print("\nDIAGNOSTICS :")

    print(
        f"Charge moyenne : "
        f"{np.mean(result.charge_density):.6e} C/m³"
    )

    print(
        f"Force volumique maximale : "
        f"{np.max(np.abs(result.electric_force)):.6e} N/m³"
    )

    print(
        f"Entropie normalisée : "
        f"{result.normalized_entropy:.6f}"
    )

    print("\nLes résultats sont synthétiques et non calibrés sur le terrain.")
    print("=" * 72)
