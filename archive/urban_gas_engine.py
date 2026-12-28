
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AXIOMS BASE LABS — UrbanGasEngine (v4 — extension dissipative)
Module : Modélisation électrostatique, thermique et thermodynamique
Auteur : Xioranne Lessard

EXTENSION INSPIRÉE DE PRIGOGINE
-------------------------------
Le moteur est traité comme un système ouvert hors équilibre.

Variables :
    sigma : densité surfacique de charge (C/m², si calibrée)

Évolution :
    d_sigma/dt = kappa * N * rho - lambda_decay * sigma

Énergie électrostatique surfacique :
    W_sigma = sigma² / (2 * C_areal)

Dissipation associée à la relaxation :
    P_diss = lambda_decay * sigma² / C_areal

Production interne d'entropie :
    Pi = P_diss / T

Bilan d'entropie :
    dS/dt = Pi + J_S

où J_S représente le flux d'entropie net entrant dans le système.

IMPORTANT :
- C_areal doit être calibrée expérimentalement.
- Les unités de kappa, N et rho doivent être établies.
- L'entropie calculée ici concerne le mécanisme de relaxation
  électrique représenté, pas l'ensemble de l'atmosphère.
- Le modèle ne démontre pas une structure dissipative au sens
  expérimental de Prigogine.
"""

from __future__ import annotations

import csv
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


EPSILON_0 = 8.854_187_8128e-12
OUTPUT_DIR = Path("results")


def _valider_fini(nom: str, valeur: float) -> None:
    if not math.isfinite(float(valeur)):
        raise ValueError(f"{nom} doit être une valeur finie.")


@dataclass
class UrbanResult:
    """Résultats d'un pas de simulation."""

    time: float
    sigma: float
    e_tribo: float
    e_total: float
    energy_density: float
    observable_s: float

    charge_energy_areal: float
    dissipation_power_areal: float
    entropy_production_rate: float
    entropy_flow_rate: float
    entropy_balance_rate: float

    cumulative_entropy_production: float
    cumulative_entropy_exchange: float
    cumulative_entropy_change: float


class UrbanGasEngine:
    """
    Moteur électrostatique ouvert avec relaxation dissipative.

    C_areal :
        Capacité électrique surfacique en F/m², si sigma est
        effectivement exprimée en C/m².

    field_geometry_factor :
        Approximation géométrique paramétrable du champ.
    """

    def __init__(
        self,
        k1: float = 0.002,
        k2: float = 0.015,
        alpha: float = 1.0,
        kappa: float = 0.05,
        lambda_decay: float = 0.02,
        field_geometry_factor: float = 1.0,
        C_areal: float = 1.0,
    ) -> None:

        parameters = {
            "k1": k1,
            "k2": k2,
            "alpha": alpha,
            "kappa": kappa,
            "lambda_decay": lambda_decay,
            "field_geometry_factor": field_geometry_factor,
            "C_areal": C_areal,
        }

        for name, value in parameters.items():
            _valider_fini(name, value)

        if kappa < 0:
            raise ValueError("kappa doit être positif ou nul.")

        if lambda_decay <= 0:
            raise ValueError("lambda_decay doit être strictement positif.")

        if field_geometry_factor < 0:
            raise ValueError(
                "field_geometry_factor doit être positif ou nul."
            )

        if C_areal <= 0:
            raise ValueError("C_areal doit être strictement positif.")

        self.k1 = float(k1)
        self.k2 = float(k2)
        self.alpha = float(alpha)
        self.kappa = float(kappa)
        self.lambda_decay = float(lambda_decay)
        self.field_geometry_factor = float(field_geometry_factor)
        self.C_areal = float(C_areal)

        self.sigma = 0.0

        # Variables cumulatives du bilan d'entropie.
        self.cumulative_entropy_production = 0.0
        self.cumulative_entropy_exchange = 0.0

    def get_stationary_sigma(self, N: float, rho: float) -> float:
        """Équilibre stationnaire pour des entrées constantes."""

        _valider_fini("N", N)
        _valider_fini("rho", rho)

        if N < 0 or rho < 0:
            raise ValueError("N et rho doivent être positifs ou nuls.")

        return (
            self.kappa * float(N) * float(rho)
            / self.lambda_decay
        )

    def _integrated_sigma_squared(
        self,
        sigma_initial: float,
        sigma_inf: float,
        dt: float,
    ) -> float:
        """
        Intégrale analytique de sigma(t)² sur un pas.

        sigma(t) = sigma_inf + delta * exp(-lambda*t)

        Cette intégration évite d'estimer la dissipation uniquement
        à partir de la valeur finale de sigma.
        """

        delta = sigma_initial - sigma_inf
        lam = self.lambda_decay

        one_minus_exp = -math.expm1(-lam * dt)
        one_minus_exp2 = -math.expm1(-2.0 * lam * dt)

        term1 = sigma_inf**2 * dt

        term2 = (
            2.0 * sigma_inf * delta
            * one_minus_exp / lam
        )

        term3 = (
            delta**2
            * one_minus_exp2
            / (2.0 * lam)
        )

        return term1 + term2 + term3

    def update(
        self,
        N: float,
        rho: float,
        E_ext: float,
        delta_T: float,
        U: float,
        dt: float = 1.0,
        time: float = 0.0,
        temperature_K: float = 293.15,
        entropy_flow_rate: float = 0.0,
    ) -> UrbanResult:

        inputs = {
            "N": N,
            "rho": rho,
            "E_ext": E_ext,
            "delta_T": delta_T,
            "U": U,
            "dt": dt,
            "time": time,
            "temperature_K": temperature_K,
            "entropy_flow_rate": entropy_flow_rate,
        }

        for name, value in inputs.items():
            _valider_fini(name, value)

        if dt <= 0:
            raise ValueError("dt doit être strictement positif.")

        if temperature_K <= 0:
            raise ValueError("temperature_K doit être positive.")

        if N < 0 or rho < 0:
            raise ValueError("N et rho doivent être positifs ou nuls.")

        # ---------------------------------------------------------
        # 1. RELAXATION ÉLECTROSTATIQUE
        # ---------------------------------------------------------

        sigma_initial = self.sigma
        sigma_inf = self.get_stationary_sigma(N, rho)

        exponent = -self.lambda_decay * dt
        relaxation = -math.expm1(exponent)

        self.sigma += (sigma_inf - self.sigma) * relaxation

        # ---------------------------------------------------------
        # 2. CHAMP ÉLECTRIQUE
        # ---------------------------------------------------------

        e_tribo = (
            self.field_geometry_factor
            * self.sigma
            / EPSILON_0
        )

        e_total = E_ext + e_tribo

        energy_density = 0.5 * EPSILON_0 * e_total**2

        # ---------------------------------------------------------
        # 3. ÉNERGIE ÉLECTROSTATIQUE STOCKÉE
        # ---------------------------------------------------------

        charge_energy_areal = (
            self.sigma**2 / (2.0 * self.C_areal)
        )

        # ---------------------------------------------------------
        # 4. DISSIPATION DE LA RELAXATION
        # ---------------------------------------------------------

        integral_sigma_squared = self._integrated_sigma_squared(
            sigma_initial,
            sigma_inf,
            dt,
        )

        dissipated_energy_areal = (
            self.lambda_decay
            * integral_sigma_squared
            / self.C_areal
        )

        # Puissance moyenne dissipée pendant le pas.
        dissipation_power_areal = (
            dissipated_energy_areal / dt
        )

        # ---------------------------------------------------------
        # 5. PRODUCTION INTERNE D'ENTROPIE
        # ---------------------------------------------------------

        entropy_production_rate = (
            dissipation_power_areal / temperature_K
        )

        # L'entropie produite sur le pas est intégrée.
        entropy_production_increment = (
            dissipated_energy_areal / temperature_K
        )

        # ---------------------------------------------------------
        # 6. SYSTÈME OUVERT : FLUX D'ENTROPIE
        # ---------------------------------------------------------

        # Convention :
        # flux positif = entropie entrant dans le système.
        entropy_exchange_increment = (
            entropy_flow_rate * dt
        )

        entropy_balance_rate = (
            entropy_production_rate + entropy_flow_rate
        )

        self.cumulative_entropy_production += (
            entropy_production_increment
        )

        self.cumulative_entropy_exchange += (
            entropy_exchange_increment
        )

        cumulative_entropy_change = (
            self.cumulative_entropy_production
            + self.cumulative_entropy_exchange
        )

        # ---------------------------------------------------------
        # 7. SIGNATURE ENVIRONNEMENTALE HISTORIQUE
        # ---------------------------------------------------------

        env_factor = (
            self.k1 * N**2
            + self.k2 * delta_T
            + rho * U
        )

        observable_s = (
            self.alpha * env_factor * energy_density
        )

        result_values = (
            self.sigma,
            e_tribo,
            e_total,
            energy_density,
            observable_s,
            charge_energy_areal,
            dissipated_energy_areal,
            entropy_production_rate,
            entropy_balance_rate,
            cumulative_entropy_change,
        )

        if not all(math.isfinite(value) for value in result_values):
            raise ArithmeticError(
                "Une valeur non finie a été produite par le modèle."
            )

        if dissipated_energy_areal < -1e-12:
            raise ArithmeticError(
                "La dissipation calculée est négative."
            )

        return UrbanResult(
            time=float(time),
            sigma=self.sigma,
            e_tribo=e_tribo,
            e_total=e_total,
            energy_density=energy_density,
            observable_s=observable_s,
            charge_energy_areal=charge_energy_areal,
            dissipation_power_areal=dissipation_power_areal,
            entropy_production_rate=entropy_production_rate,
            entropy_flow_rate=entropy_flow_rate,
            entropy_balance_rate=entropy_balance_rate,
            cumulative_entropy_production=(
                self.cumulative_entropy_production
            ),
            cumulative_entropy_exchange=(
                self.cumulative_entropy_exchange
            ),
            cumulative_entropy_change=cumulative_entropy_change,
        )


def run_simulation(
    duration_sec: float = 60.0,
    dt: float = 1.0,
) -> tuple[list[UrbanResult], float, Path]:

    _valider_fini("duration_sec", duration_sec)
    _valider_fini("dt", dt)

    if duration_sec <= 0:
        raise ValueError("duration_sec doit être positif.")

    if dt <= 0:
        raise ValueError("dt doit être strictement positif.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    engine = UrbanGasEngine()

    inputs = {
        "N": 75.0,
        "delta_T": 8.5,
        "rho": 0.6,
        "U": 0.9,
        "E_ext": 150.0,
        "temperature_K": 293.15,
        "entropy_flow_rate": 0.0,
    }

    target_sigma = engine.get_stationary_sigma(
        inputs["N"],
        inputs["rho"],
    )

    print(
        "Convergence attendue vers Sigma théorique "
        f"= {target_sigma:.6g}"
    )

    history: list[UrbanResult] = []
    elapsed = 0.0

    tolerance = max(1e-12, duration_sec * 1e-12)

    while elapsed < duration_sec - tolerance:
        step = min(dt, duration_sec - elapsed)
        end_time = elapsed + step

        result = engine.update(
            **inputs,
            dt=step,
            time=end_time,
        )

        history.append(result)
        elapsed = end_time

    csv_path = OUTPUT_DIR / "urban_gas_results.csv"

    fieldnames = list(asdict(history[0]).keys())

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()

        for result in history:
            writer.writerow(asdict(result))

    return history, target_sigma, csv_path


def plot_results(
    history: list[UrbanResult],
    target_sigma: float,
) -> Path:

    if not history:
        raise ValueError("Historique vide.")

    _valider_fini("target_sigma", target_sigma)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    times = [r.time for r in history]

    sigmas = [r.sigma for r in history]
    powers = [r.dissipation_power_areal for r in history]
    entropy = [r.cumulative_entropy_production for r in history]
    observables = [r.observable_s for r in history]

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(10, 11),
        sharex=True,
    )

    try:
        # Charge et observable historique.
        axes[0].plot(
            times,
            sigmas,
            linewidth=2,
            label="Charge sigma",
        )

        axes[0].axhline(
            target_sigma,
            linestyle=":",
            label="Équilibre stationnaire",
        )

        axes[0].set_ylabel("Sigma (unité du modèle)")
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # Puissance dissipée.
        axes[1].plot(
            times,
            powers,
            linewidth=2,
            label="Dissipation moyenne",
        )

        axes[1].set_ylabel("Puissance (W/m²)")
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        # Entropie produite cumulée.
        axes[2].plot(
            times,
            entropy,
            linewidth=2,
            label="Production interne cumulée",
        )

        axes[2].set_xlabel("Temps (s)")
        axes[2].set_ylabel("Entropie (J/m²/K)")
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)

        fig.suptitle(
            "UrbanGasEngine — dynamique électrostatique et dissipation"
        )

        fig.tight_layout()

        png_path = OUTPUT_DIR / "urban_analysis.png"

        fig.savefig(
            png_path,
            dpi=160,
            bbox_inches="tight",
        )

    finally:
        plt.close(fig)

    return png_path


def main() -> None:

    history, target_sigma, csv_path = run_simulation(
        duration_sec=60.0,
        dt=1.0,
    )

    png_path = plot_results(history, target_sigma)

    print("\nSimulation terminée. Dernières mesures :")

    for result in history[-5:]:
        print(
            f"t={result.time:5.1f} s | "
            f"sigma={result.sigma:.6g} | "
            f"E={result.e_total:.3e} V/m | "
            f"P_diss={result.dissipation_power_areal:.3e} W/m² | "
            f"Pi={result.entropy_production_rate:.3e} W/(m² K)"
        )

    final = history[-1]

    print("\nBilan thermodynamique :")
    print(
        "Production interne cumulée : "
        f"{final.cumulative_entropy_production:.6e} J/(m² K)"
    )
    print(
        "Échange avec l'extérieur : "
        f"{final.cumulative_entropy_exchange:.6e} J/(m² K)"
    )
    print(
        "Variation totale du bilan : "
        f"{final.cumulative_entropy_change:.6e} J/(m² K)"
    )

    print(f"\nCSV exporté : {csv_path}")
    print(f"Figure exportée : {png_path}")


if __name__ == "__main__":
    main()
