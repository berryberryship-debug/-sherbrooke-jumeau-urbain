#!/usr/bin/env python3
"""
AXIOMS BASE LABS — UrbanGasEngine (v3)
Module : Modélisation phénoménologique couplée statique/thermique
Auteur : Xioranne Lessard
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


@dataclass
class UrbanResult:
    time: float
    sigma: float
    e_tribo: float
    e_total: float
    energy_density: float
    observable_s: float


class UrbanGasEngine:
    def __init__(
        self,
        k1: float = 0.002,
        k2: float = 0.015,
        alpha: float = 1.0,
        kappa: float = 0.05,
        lambda_decay: float = 0.02,
    ) -> None:
        if lambda_decay <= 0:
            raise ValueError("lambda_decay doit être strictement positif.")
        if kappa < 0:
            raise ValueError("kappa doit être positif ou nul.")

        self.k1 = k1
        self.k2 = k2
        self.alpha = alpha
        self.kappa = kappa
        self.lambda_decay = lambda_decay
        self.sigma = 0.0

    def get_stationary_sigma(self, N: float, rho: float) -> float:
        """Calcule sigma_inf = kappa * N * rho / lambda_decay."""
        return self.kappa * N * rho / self.lambda_decay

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
        if dt <= 0:
            raise ValueError("dt doit être strictement positif.")

        sigma_inf = self.get_stationary_sigma(N, rho)

        # Solution analytique exacte de :
        # d_sigma/dt = kappa * N * rho - lambda_decay * sigma
        relaxation = 1.0 - math.exp(-self.lambda_decay * dt)
        self.sigma += (sigma_inf - self.sigma) * relaxation

        e_tribo = self.sigma / EPSILON_0
        e_total = E_ext + e_tribo
        energy_density = 0.5 * EPSILON_0 * e_total**2

        env_factor = self.k1 * N**2 + self.k2 * delta_T + rho * U
        observable_s = self.alpha * env_factor * energy_density

        return UrbanResult(
            time=time,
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

    target_sigma = engine.get_stationary_sigma(inputs["N"], inputs["rho"])
    print(f"Convergence attendue vers Sigma théorique = {target_sigma:.2f} C/m²")

    n_steps = int(duration_sec / dt)
    history = [
        engine.update(**inputs, dt=dt, time=i * dt)
        for i in range(n_steps)
    ]

    csv_path = OUTPUT_DIR / "urban_gas_results.csv"
    fieldnames = list(asdict(history[0]).keys())
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in history:
            writer.writerow(asdict(row))

    return history, target_sigma, csv_path


def plot_results(
    history: list[UrbanResult],
    target_sigma: float,
) -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    times = [r.time for r in history]
    sigmas = [r.sigma for r in history]
    observables = [r.observable_s for r in history]

    fig, ax1 = plt.subplots(figsize=(10, 6))

    line1 = ax1.plot(
        times,
        sigmas,
        color="tab:blue",
        linewidth=2,
        label="Charge Sigma",
    )[0]

    line2 = ax1.axhline(
        target_sigma,
        color="gray",
        linestyle=":",
        label=f"Asymptote théorique ({target_sigma:.2f})",
    )

    ax1.set_xlabel("Temps (s)")
    ax1.set_ylabel("Charge Sigma (C/m²)", color="tab:blue")
    ax1.tick_params(axis="y", labelcolor="tab:blue")
    ax1.grid(True, alpha=0.3)

    ax2 = ax1.twinx()

    line3 = ax2.plot(
        times,
        observables,
        color="tab:red",
        linestyle="--",
        linewidth=2,
        label="Signature S",
    )[0]

    ax2.set_ylabel("Observable S", color="tab:red")
    ax2.tick_params(axis="y", labelcolor="tab:red")

    ax1.legend(
        [line1, line2, line3],
        [
            "Charge Sigma",
            f"Asymptote théorique ({target_sigma:.2f})",
            "Signature S",
        ],
        loc="upper left",
    )

    fig.suptitle("Évolution du couplage électrostatique urbain")
    fig.tight_layout()

    png_path = OUTPUT_DIR / "urban_analysis.png"
    fig.savefig(png_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

    return png_path


def main() -> None:
    history, target_sigma, csv_path = run_simulation(duration_sec=60.0, dt=1.0)
    png_path = plot_results(history, target_sigma)

    print("\nSimulation terminée. Dernières mesures :")
    for r in history[-5:]:
        print(
            f"t={r.time:5.1f} s | sigma={r.sigma:7.3f} C/m² | "
            f"E_tribo={r.e_tribo:.3e} V/m | S={r.observable_s:.3e}"
        )

    print(f"\nCSV exporté    : {csv_path}")
    print(f"Figure exportée : {png_path}")


if __name__ == "__main__":
    main()
