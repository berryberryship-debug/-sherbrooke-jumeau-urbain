#!/usr/bin/env python3
"""
AXIOMS BASE LABS
UrbanGasEngine — modèle phénoménologique de couplage urbain

Auteur : Xioranne Lessard
Propriété : Axioms Base Labs

Le moteur distingue :
    1. accumulation de charge triboélectrique
    2. champ électrique associé
    3. densité d'énergie électrostatique
    4. contribution thermique
    5. contribution pollution/UV
    6. observable composite du milieu

IMPORTANT :
Ce modèle est phénoménologique. Les coefficients doivent être
calibrés expérimentalement avant toute interprétation physique
quantitative.
"""

from __future__ import annotations

from dataclasses import dataclass
import math


EPSILON_0 = 8.854_187_8128e-12  # F/m


# ============================================================
# PARAMÈTRES DU MILIEU
# ============================================================

@dataclass(frozen=True)
class UrbanState:
    """
    État instantané du milieu urbain.

    N       : intensité/densité relative du trafic
    delta_T : différence de température effective [K]
    rho     : facteur relatif poussière/pollution [0..1]
    U       : facteur relatif UV [0..1]
    E_ext   : champ électrique externe [V/m]
    """

    N: float
    delta_T: float
    rho: float
    U: float
    E_ext: float

    def validate(self) -> None:
        if self.N < 0:
            raise ValueError("N doit être >= 0.")

        if self.rho < 0:
            raise ValueError("rho doit être >= 0.")

        if self.U < 0:
            raise ValueError("U doit être >= 0.")

        if not math.isfinite(self.delta_T):
            raise ValueError("delta_T doit être fini.")

        if not math.isfinite(self.E_ext):
            raise ValueError("E_ext doit être fini.")


# ============================================================
# RÉSULTAT D'UNE ITÉRATION
# ============================================================

@dataclass(frozen=True)
class UrbanMeasurement:
    time: float
    sigma: float
    E_tribo: float
    E_total: float
    energy_density: float
    traffic_term: float
    thermal_term: float
    photo_term: float
    observable: float


# ============================================================
# MOTEUR
# ============================================================

class UrbanGasEngine:

    def __init__(
        self,
        k1: float = 0.002,
        k2: float = 0.015,
        alpha: float = 1.0,
        kappa: float = 0.05,
        lambda_decay: float = 0.02,
    ) -> None:

        if k1 < 0:
            raise ValueError("k1 doit être >= 0.")

        if k2 < 0:
            raise ValueError("k2 doit être >= 0.")

        if alpha < 0:
            raise ValueError("alpha doit être >= 0.")

        if kappa < 0:
            raise ValueError("kappa doit être >= 0.")

        if lambda_decay < 0:
            raise ValueError("lambda_decay doit être >= 0.")

        self.k1 = k1
        self.k2 = k2
        self.alpha = alpha
        self.kappa = kappa
        self.lambda_decay = lambda_decay

        # Charge surfacique effective [C/m²]
        self.sigma = 0.0

    # --------------------------------------------------------
    # DYNAMIQUE DE CHARGE
    # --------------------------------------------------------

    def update_tribo_charge(
        self,
        N: float,
        rho: float,
        dt: float = 1.0,
    ) -> float:
        """
        Intégration Euler explicite :

            dσ/dt = κ N ρ - λσ

        dt : pas temporel [s]
        """

        if dt <= 0:
            raise ValueError("dt doit être > 0.")

        generation = self.kappa * N * rho
        dissipation = self.lambda_decay * self.sigma

        d_sigma_dt = generation - dissipation

        self.sigma += d_sigma_dt * dt

        return self.sigma

    # --------------------------------------------------------
    # CHAMP TRIBOÉLECTRIQUE
    # --------------------------------------------------------

    def compute_tribo_field(self) -> float:
        """
        Approximation idéalisée :

            E_tribo = σ / ε₀
        """

        return self.sigma / EPSILON_0

    # --------------------------------------------------------
    # DENSITÉ D'ÉNERGIE ÉLECTROSTATIQUE
    # --------------------------------------------------------

    def compute_energy_density(
        self,
        E_total: float,
    ) -> float:
        """
        Densité d'énergie électrostatique :

            u = 1/2 ε₀ E²

        unité : J/m³
        """

        return 0.5 * EPSILON_0 * E_total**2

    # --------------------------------------------------------
    # COMPOSANTES DU MILIEU
    # --------------------------------------------------------

    def compute_environment_terms(
        self,
        state: UrbanState,
    ) -> tuple[float, float, float]:
        """
        Calcule séparément les trois contributions
        phénoménologiques.
        """

        traffic_term = self.k1 * state.N**2
        thermal_term = self.k2 * state.delta_T
        photo_term = state.rho * state.U

        return (
            traffic_term,
            thermal_term,
            photo_term,
        )

    # --------------------------------------------------------
    # OBSERVABLE COMPOSITE
    # --------------------------------------------------------

    def compute_observable(
        self,
        state: UrbanState,
    ) -> float:
        """
        Observable phénoménologique :

            S = α (traffic + thermal + photo) × énergie

        Cette grandeur est un indice composite et non une
        densité spectrale au sens de l'analyse fréquentielle.
        """

        traffic, thermal, photo = self.compute_environment_terms(state)

        E_tribo = self.compute_tribo_field()

        E_total = state.E_ext + E_tribo

        energy_density = self.compute_energy_density(E_total)

        environmental_factor = (
            traffic
            + thermal
            + photo
        )

        return (
            self.alpha
            * environmental_factor
            * energy_density
        )

    # --------------------------------------------------------
    # MESURE COMPLÈTE
    # --------------------------------------------------------

    def measure(
        self,
        state: UrbanState,
        time: float,
    ) -> UrbanMeasurement:

        state.validate()

        traffic, thermal, photo = (
            self.compute_environment_terms(state)
        )

        E_tribo = self.compute_tribo_field()
        E_total = state.E_ext + E_tribo

        energy_density = self.compute_energy_density(
            E_total
        )

        observable = (
            self.alpha
            * (traffic + thermal + photo)
            * energy_density
        )

        return UrbanMeasurement(
            time=time,
            sigma=self.sigma,
            E_tribo=E_tribo,
            E_total=E_total,
            energy_density=energy_density,
            traffic_term=traffic,
            thermal_term=thermal,
            photo_term=photo,
            observable=observable,
        )


# ============================================================
# SIMULATION
# ============================================================

def run_simulation(
    duration: float = 10.0,
    dt: float = 1.0,
) -> list[UrbanMeasurement]:

    state = UrbanState(
        N=75.0,
        delta_T=8.5,
        rho=0.6,
        U=0.9,
        E_ext=150.0,
    )

    engine = UrbanGasEngine()

    results: list[UrbanMeasurement] = []

    time = 0.0

    while time <= duration + 1e-12:

        engine.update_tribo_charge(
            N=state.N,
            rho=state.rho,
            dt=dt,
        )

        measurement = engine.measure(
            state=state,
            time=time,
        )

        results.append(measurement)

        time += dt

    return results


# ============================================================
# AFFICHAGE
# ============================================================

def print_results(
    results: list[UrbanMeasurement],
) -> None:

    header = (
        f"{'t [s]':>7} | "
        f"{'σ [C/m²]':>14} | "
        f"{'Etribo [V/m]':>16} | "
        f"{'Etotal [V/m]':>16} | "
        f"{'u [J/m³]':>14} | "
        f"{'S':>14}"
    )

    print(header)
    print("-" * len(header))

    for r in results:

        print(
            f"{r.time:7.2f} | "
            f"{r.sigma:14.6e} | "
            f"{r.E_tribo:16.6e} | "
            f"{r.E_total:16.6e} | "
            f"{r.energy_density:14.6e} | "
            f"{r.observable:14.6e}"
        )


# ============================================================
# POINT D'ENTRÉE
# ============================================================

def main() -> None:

    results = run_simulation(
        duration=10.0,
        dt=1.0,
    )

    print_results(results)


if __name__ == "__main__":
    main()
