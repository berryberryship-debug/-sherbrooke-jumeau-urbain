
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AXIOMS BASE LABS — SHERBROOKE
Module : ehd_sherbrooke.py

Balise EHD — électrohydrodynamique atmosphérique.

Objectifs :
    1. Calculer la force électrique volumique rho_q * E.
    2. Distinguer les espèces neutres des espèces ionisées.
    3. Calculer le transport par advection, dérive électrique et diffusion.
    4. Calculer la densité de courant électrique.
    5. Préparer une interface commune pour les futurs modules EHD.

Conventions SI :
    x                   : m
    E                   : V/m
    rho_q               : C/m³
    concentration       : particules/m³
    mobilité ionique    : m²/(V.s)
    diffusion           : m²/s
    vitesse             : m/s
    flux particulaire   : particules/(m².s)
    courant électrique  : A/m²
    force volumique     : N/m³

Limites :
    - Modèle spatial unidimensionnel selon x.
    - Champ électrique vectoriel en 3 composantes.
    - Pas de résolution temporelle de Poisson.
    - Pas de modèle de turbulence.
    - Pas de force diélectrophorétique moléculaire calculée.
    - Les paramètres des espèces doivent être documentés
      et validés avant toute application expérimentale.

Les valeurs de démonstration sont synthétiques et ne constituent
pas des mesures atmosphériques de Sherbrooke.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping

import numpy as np


ELEMENTARY_CHARGE = 1.602176634e-19


@dataclass(frozen=True)
class GasSpecies:
    """Propriétés de transport d'une espèce gazeuse."""

    name: str
    valence: int
    mobility: float
    diffusion: float

    def validate(self) -> None:
        if not self.name:
            raise ValueError("Le nom de l'espèce est obligatoire.")

        if not isinstance(self.valence, int):
            raise TypeError("La valence doit être un entier.")

        if self.mobility < 0.0:
            raise ValueError("La mobilité ne peut pas être négative.")

        if self.diffusion < 0.0:
            raise ValueError("La diffusion ne peut pas être négative.")

        if self.valence == 0 and self.mobility != 0.0:
            raise ValueError(
                "Une espèce neutre ne peut pas avoir "
                "de mobilité ionique dans ce modèle."
            )


@dataclass
class SpeciesResult:
    """Résultats de transport pour une espèce."""

    concentration: np.ndarray
    diffusive_flux: np.ndarray
    advective_flux: np.ndarray
    electric_flux: np.ndarray
    total_flux: np.ndarray


@dataclass
class EHDResult:
    """Résultats globaux du calcul EHD."""

    charge_density: np.ndarray
    electric_force_density: np.ndarray
    current_density: np.ndarray
    electric_field_magnitude: np.ndarray
    species: Dict[str, SpeciesResult]


def _validate_grid(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)

    if x.ndim != 1 or x.size < 3:
        raise ValueError(
            "La grille x doit contenir au moins trois points."
        )

    if not np.all(np.isfinite(x)):
        raise ValueError("La grille contient des valeurs non finies.")

    if np.any(np.diff(x) <= 0.0):
        raise ValueError(
            "La grille spatiale doit être strictement croissante."
        )

    return x


def _validate_vector_field(
    field: np.ndarray,
    n: int,
    name: str,
) -> np.ndarray:
    field = np.asarray(field, dtype=float)

    if field.shape != (n, 3):
        raise ValueError(
            f"{name} doit avoir la forme ({n}, 3)."
        )

    if not np.all(np.isfinite(field)):
        raise ValueError(f"{name} contient des valeurs non finies.")

    return field


def _validate_scalar_field(
    field: np.ndarray,
    n: int,
    name: str,
    nonnegative: bool = False,
) -> np.ndarray:
    field = np.asarray(field, dtype=float)

    if field.shape != (n,):
        raise ValueError(
            f"{name} doit avoir la forme ({n},)."
        )

    if not np.all(np.isfinite(field)):
        raise ValueError(f"{name} contient des valeurs non finies.")

    if nonnegative and np.any(field < 0.0):
        raise ValueError(
            f"{name} ne peut pas contenir de valeurs négatives."
        )

    return field


def _gradient_x(
    values: np.ndarray,
    x: np.ndarray,
) -> np.ndarray:
    """Gradient spatial selon x, avec grille éventuellement non uniforme."""

    return np.gradient(values, x, axis=0, edge_order=2)


def simulate_ehd_gas(
    x: np.ndarray,
    electric_field: np.ndarray,
    air_velocity: np.ndarray,
    species: Mapping[str, GasSpecies],
    concentrations: Mapping[str, np.ndarray],
    fixed_charge_density: np.ndarray | None = None,
) -> EHDResult:
    """
    Calcule les contributions EHD et les flux de chaque espèce.

    Paramètres
    ----------
    x:
        Coordonnées spatiales en mètres, forme (N,).

    electric_field:
        Champ électrique vectoriel en V/m, forme (N, 3).

    air_velocity:
        Vitesse de l'air en m/s, forme (N, 3).

    species:
        Dictionnaire des propriétés de transport des espèces.

    concentrations:
        Concentrations en particules/m³, une série par espèce.

    fixed_charge_density:
        Charge volumique fixe supplémentaire en C/m³.
        À utiliser uniquement si elle est connue ou explicitement
        définie comme hypothèse du modèle.

    Retour
    ------
    EHDResult:
        Densité de charge, force électrique volumique,
        densité de courant et flux par espèce.
    """

    x = _validate_grid(x)
    n = x.size

    electric_field = _validate_vector_field(
        electric_field, n, "electric_field"
    )

    air_velocity = _validate_vector_field(
        air_velocity, n, "air_velocity"
    )

    if set(species) != set(concentrations):
        raise ValueError(
            "Les clés de species et concentrations doivent correspondre."
        )

    if not species:
        raise ValueError("Au moins une espèce doit être définie.")

    if fixed_charge_density is None:
        fixed_charge_density = np.zeros(n, dtype=float)
    else:
        fixed_charge_density = _validate_scalar_field(
            fixed_charge_density,
            n,
            "fixed_charge_density",
        )

    charge_density = fixed_charge_density.copy()

    current_density = np.zeros((n, 3), dtype=float)

    species_results: Dict[str, SpeciesResult] = {}

    for name, properties in species.items():

        properties.validate()

        concentration = _validate_scalar_field(
            concentrations[name],
            n,
            f"concentration[{name}]",
            nonnegative=True,
        )

        concentration_gradient = _gradient_x(
            concentration,
            x,
        )

        # Advection : transport avec le mouvement de l'air.
        advective_flux = (
            concentration[:, None] * air_velocity
        )

        # Diffusion : loi de Fick.
        diffusive_flux = (
            -properties.diffusion
            * concentration_gradient[:, None]
            * np.array([1.0, 0.0, 0.0])
        )

        # Dérive électrique : uniquement pour les espèces chargées.
        electric_flux = (
            properties.valence
            * properties.mobility
            * concentration[:, None]
            * electric_field
        )

        total_flux = (
            advective_flux
            + diffusive_flux
            + electric_flux
        )

        # Contribution de l'espèce à la densité de charge.
        charge_density += (
            ELEMENTARY_CHARGE
            * properties.valence
            * concentration
        )

        # Contribution au courant électrique.
        current_density += (
            ELEMENTARY_CHARGE
            * properties.valence
            * total_flux
        )

        species_results[name] = SpeciesResult(
            concentration=concentration,
            diffusive_flux=diffusive_flux,
            advective_flux=advective_flux,
            electric_flux=electric_flux,
            total_flux=total_flux,
        )

    # Force électrique volumique de Coulomb.
    electric_force_density = (
        charge_density[:, None] * electric_field
    )

    electric_field_magnitude = np.linalg.norm(
        electric_field,
        axis=1,
    )

    return EHDResult(
        charge_density=charge_density,
        electric_force_density=electric_force_density,
        current_density=current_density,
        electric_field_magnitude=electric_field_magnitude,
        species=species_results,
    )


def run_demonstration() -> EHDResult:
    """
    Démonstration numérique synthétique.

    Les valeurs utilisées ici sont illustratives :
    elles ne représentent pas des mesures de terrain.
    """

    nx = 50

    x = np.linspace(0.0, 49.0, nx)

    electric_field = np.zeros((nx, 3))
    electric_field[:, 0] = np.linspace(100.0, 5000.0, nx)

    air_velocity = np.zeros((nx, 3))
    air_velocity[:, 0] = 0.5

    # Espèces neutres : transport par advection et diffusion.
    # Mobilité électrique nulle dans ce modèle.
    nitrogen = GasSpecies(
        name="N2",
        valence=0,
        mobility=0.0,
        diffusion=1.8e-5,
    )

    oxygen = GasSpecies(
        name="O2",
        valence=0,
        mobility=0.0,
        diffusion=1.8e-5,
    )

    # Espèces ionisées génériques.
    # Paramètres synthétiques, non calibrés.
    positive_ion = GasSpecies(
        name="ion_positif_demo",
        valence=1,
        mobility=1.0e-4,
        diffusion=1.0e-5,
    )

    negative_ion = GasSpecies(
        name="ion_negatif_demo",
        valence=-1,
        mobility=1.0e-4,
        diffusion=1.0e-5,
    )

    species = {
        "N2": nitrogen,
        "O2": oxygen,
        "ion_positif_demo": positive_ion,
        "ion_negatif_demo": negative_ion,
    }

    concentrations = {
        "N2": np.full(nx, 1.8e25),
        "O2": np.full(nx, 4.8e24),
        "ion_positif_demo": np.full(nx, 1.0e8),
        "ion_negatif_demo": np.full(nx, 0.8e8),
    }

    result = simulate_ehd_gas(
        x=x,
        electric_field=electric_field,
        air_velocity=air_velocity,
        species=species,
        concentrations=concentrations,
    )

    print("Démonstration EHD — paramètres synthétiques")
    print("---------------------------------------------")
    print(
        "Champ électrique maximal : "
        f"{np.max(result.electric_field_magnitude):.3e} V/m"
    )
    print(
        "Charge volumique moyenne : "
        f"{np.mean(result.charge_density):.3e} C/m³"
    )
    print(
        "Force électrique volumique moyenne : "
        f"{np.mean(np.linalg.norm(result.electric_force_density, axis=1)):.3e} N/m³"
    )
    print(
        "Courant électrique moyen : "
        f"{np.mean(np.linalg.norm(result.current_density, axis=1)):.3e} A/m²"
    )

    for name, values in result.species.items():
        print(
            f"{name} — flux particulaire moyen : "
            f"{np.mean(np.linalg.norm(values.total_flux, axis=1)):.3e} "
            "particules/(m².s)"
        )

    return result


if __name__ == "__main__":
    run_demonstration()
