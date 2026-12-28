
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AXIOMS BASE LABS — UrbanGasEngine (v3 consolidée)
Module : Modélisation phénoménologique couplée statique/thermique
Auteur : Xioranne Lessard

Modèle :
    d_sigma/dt = kappa * N * rho - lambda_decay * sigma

La relaxation est intégrée analytiquement pour des entrées constantes
sur chaque pas de temps.

ATTENTION :
- Les unités de kappa, N et rho doivent être précisées expérimentalement.
- Le champ E_tribo utilise une approximation géométrique paramétrable.
- L'observable S est une signature phénoménologique, non une grandeur
  physique dimensionnellement établie.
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


class UrbanGasEngine:
    """
    Moteur électrostatique phénoménologique.

    field_geometry_factor :
        Facteur représentant l'approximation géométrique du champ.
        La valeur 1.0 conserve la convention historique :
            E_tribo = sigma / epsilon_0

        Ce facteur ne constitue pas une géométrie universelle.
    """

    def __init__(
        self,
        k1: float = 0.002,
        k2: float = 0.015,
        alpha: float = 1.0,
        kappa: float = 0.05,
        lambda_decay: float = 0.02,
        field_geometry_factor: float = 1.0,
    ) -> None:

        parameters = {
            "k1": k1,
            "k2": k2,
            "alpha": alpha,
            "kappa": kappa,
            "lambda_decay": lambda_decay,
            "field_geometry_factor": field_geometry_factor,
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

        self.k1 = float(k1)
        self.k2 = float(k2)
        self.alpha = float(alpha)
        self.kappa = float(kappa)
        self.lambda_decay = float(lambda_decay)
        self.field_geometry_factor = float(field_geometry_factor)

        self.sigma = 0.0

    def get_stationary_sigma(self, N: float, rho: float) -> float:
        """Calcule l'équilibre stationnaire de sigma."""

        _valider_fini("N", N)
        _valider_fini("rho", rho)

        if N < 0 or rho < 0:
            raise ValueError("N et rho doivent être positifs ou nuls.")

        return (
            self.kappa * float(N) * float(rho)
            / self.lambda_decay
        )

    def update(
        self,
        N: float,
        rho: float,
        E_ext: float,
        delta_T: float,
        U: float,
        dt: float = 1.0,
        time: float = 0.0,
    ) -> UrbanResult:

        inputs = {
            "N": N,
            "rho": rho,
            "E_ext": E_ext,
            "delta_T": delta_T,
            "U": U,
            "dt": dt,
            "time": time,
        }

        for name, value in inputs.items():
            _valider_fini(name, value)

        if dt <= 0:
            raise ValueError("dt doit être strictement positif.")

        if N < 0 or rho < 0:
            raise ValueError("N et rho doivent être positifs ou nuls.")

        sigma_inf = self.get_stationary_sigma(N, rho)

        # Solution analytique exacte pour des entrées constantes :
        # sigma(t+dt) = sigma_inf
        #             + (sigma(t)-sigma_inf)*exp(-lambda*dt)

        exponent = -self.lambda_decay * dt
        relaxation = -math.expm1(exponent)

        self.sigma += (sigma_inf - self.sigma) * relaxation

        # Approximation géométrique explicite du champ.
        e_tribo = (
            self.field_geometry_factor
            * self.sigma
            / EPSILON_0
        )

        e_total = E_ext + e_tribo

        # Densité énergétique électrostatique dans l'approximation epsilon_0.
        energy_density = 0.5 * EPSILON_0 * e_total**2

        # Signature environnementale phénoménologique.
        env_factor = (
            self.k1 * N**2
            + self.k2 * delta_T
            + rho * U
        )

        observable_s = self.alpha * env_factor * energy_density

        result_values = (
            self.sigma,
            e_tribo,
            e_total,
            energy_density,
            observable_s,
        )

        if not all(math.isfinite(value) for value in result_values):
            raise ArithmeticError(
                "Une valeur non finie a été produite par le modèle."
            )

        return UrbanResult(
            time=float(time),
            sigma=self.sigma,
            e_tribo=e_tribo,
            e_total=e_total,
            energy_density=energy_density,
            observable_s=observable_s,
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
    }

    target_sigma = engine.get_stationary_sigma(
        inputs["N"],
        inputs["rho"],
    )

    print(
        "Convergence attendue vers Sigma théorique "
        f"= {target_sigma:.6g} (unité dépendant des paramètres)"
    )

    history: list[UrbanResult] = []
    elapsed = 0.0

    # Le dernier pas est ajusté pour atteindre exactement la durée demandée.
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
        raise ValueError(
            "Impossible de tracer un historique vide."
        )

    _valider_fini("target_sigma", target_sigma)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    times = [result.time for result in history]
    sigmas = [result.sigma for result in history]
    observables = [result.observable_s for result in history]

    fig, ax1 = plt.subplots(figsize=(10, 6))

    try:
        line1 = ax1.plot(
            times,
            sigmas,
            linewidth=2,
            label="Charge Sigma",
        )[0]

        line2 = ax1.axhline(
            target_sigma,
            linestyle=":",
            label=f"Asymptote théorique ({target_sigma:.4g})",
        )

        ax1.set_xlabel("Temps (s)")
        ax1.set_ylabel("Sigma (unité du modèle)")
        ax1.grid(True, alpha=0.3)

        ax2 = ax1.twinx()

        line3 = ax2.plot(
            times,
            observables,
            linestyle="--",
            linewidth=2,
            label="Signature S",
        )[0]

        ax2.set_ylabel("Observable S (unité non établie)")

        ax1.legend(
            [line1, line2, line3],
            [
                "Charge Sigma",
                f"Asymptote théorique ({target_sigma:.4g})",
                "Signature S",
            ],
            loc="upper left",
        )

        fig.suptitle(
            "Évolution du couplage électrostatique urbain"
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
            f"E_tribo={result.e_tribo:.3e} V/m | "
            f"S={result.observable_s:.3e}"
        )

    print(f"\nCSV exporté    : {csv_path}")
    print(f"Figure exportée : {png_path}")


if __name__ == "__main__":
    main()
