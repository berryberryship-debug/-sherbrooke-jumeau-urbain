#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Calibration bayésienne pour sherbrooke-jumeau-urbain.

Met à jour la distribution de probabilité du paramètre de filtration
de la canopée (eta_can) à partir d'observations terrain du ratio :
    R = n_light(canopée) / n_light(rue)

Formule de Bayes (version discrète normalisée) :
    P(H_i | E) = [P(E | H_i) * P(H_i)] / sum_j [P(E | H_j) * P(H_j)]
"""

from __future__ import annotations

import csv
import math
import os
import numpy as np


def ratio_theorique_canopee(eta_can: np.ndarray) -> np.ndarray:
    """
    Correspondance interpolée entre eta_can et le ratio Can/Rue issu
    de src/analyse_sensibilite_ions.py :
        eta_can : [0.15, 0.30, 0.45, 0.60]
        ratio   : [1.17, 1.42, 1.81, 2.47]
    """
    eta_ref = np.array([0.15, 0.30, 0.45, 0.60], dtype=float)
    ratio_ref = np.array([1.17, 1.42, 1.81, 2.47], dtype=float)
    return np.interp(eta_can, eta_ref, ratio_ref)


def mise_a_jour_bayesienne(
    prior: np.ndarray,
    hypotheses_ratio: np.ndarray,
    observation_ratio: float,
    incertitude_mesure: float,
) -> np.ndarray:
    """
    Met à jour le prior avec une observation gaussienne (vraisemblance).
    """
    if incertitude_mesure <= 0:
        raise ValueError("incertitude_mesure doit être > 0.")

    # Vraisemblance P(E | H) : densité gaussienne (constante annulée à la normalisation)
    log_vrais = -0.5 * ((observation_ratio - hypotheses_ratio) / incertitude_mesure) ** 2
    log_post = np.log(prior + 1e-300) + log_vrais

    # Décalage numérique pour éviter les débordements
    log_post -= np.max(log_post)
    post = np.exp(log_post)
    return post / np.sum(post)


def calculer_stats_posteriori(
    eta_grille: np.ndarray,
    posteriori: np.ndarray,
) -> dict[str, float]:
    """Calcule la moyenne, l'écart-type et le mode (MAP) a posteriori."""
    moyenne = float(np.sum(eta_grille * posteriori))
    variance = float(np.sum(((eta_grille - moyenne) ** 2) * posteriori))
    ecart_type = math.sqrt(max(variance, 0.0))
    idx_map = int(np.argmax(posteriori))

    return {
        "eta_moyenne": moyenne,
        "eta_ecart_type": ecart_type,
        "eta_map": float(eta_grille[idx_map]),
        "prob_map": float(posteriori[idx_map]),
    }


def charger_ratios_depuis_csv(filepath: str) -> list[float]:
    """
    Lit des relevés terrain au format docs/protocole_terrain.md
    (colonnes : timestamp_iso,site,zone,hauteur_m,...,n_light_cm3,...)
    et calcule un ratio canopée/rue par site.
    """
    valeurs: dict[str, dict[str, list[float]]] = {}
    with open(filepath, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            site = row.get("site", "").strip()
            zone = row.get("zone", "").strip().lower()
            n_light_str = row.get("n_light_cm3", "").strip()
            if not site or not n_light_str:
                continue
            val = float(n_light_str)
            valeurs.setdefault(site, {"rue": [], "canopee": []})
            if "canop" in zone:
                valeurs[site]["canopee"].append(val)
            elif "rue" in zone:
                valeurs[site]["rue"].append(val)

    ratios: list[float] = []
    for data in valeurs.values():
        if data["rue"] and data["canopee"]:
            moy_rue = float(np.mean(data["rue"]))
            moy_can = float(np.mean(data["canopee"]))
            if moy_rue > 0:
                ratios.append(moy_can / moy_rue)
    return ratios


def executer_calibration(
    observations_ratio: list[float],
    incertitude_mesure: float = 0.20,
    out_csv: str = "results/calibration_bayesienne_eta.csv",
) -> None:
    # Grille d'hypothèses sur eta_can
    eta_grille = np.linspace(0.15, 0.60, 46)
    ratio_predit = ratio_theorique_canopee(eta_grille)

    # Prior uniforme (aucune préférence avant observation)
    distribution = np.ones_like(eta_grille) / len(eta_grille)

    print("=" * 72)
    print("CALIBRATION BAYÉSIENNE — FILTRATION CANOPÉE (eta_can)")
    print("=" * 72)
    print(f"Prior initial : uniforme sur [{eta_grille[0]:.2f}, {eta_grille[-1]:.2f}]")
    print(f"Incertitude par mesure (sigma) : ±{incertitude_mesure:.2f}\n")

    for i, obs in enumerate(observations_ratio, start=1):
        distribution = mise_a_jour_bayesienne(
            prior=distribution,
            hypotheses_ratio=ratio_predit,
            observation_ratio=obs,
            incertitude_mesure=incertitude_mesure,
        )
        stats = calculer_stats_posteriori(eta_grille, distribution)
        print(
            f"Obs {i} (R = {obs:.2f}) -> "
            f"eta_can = {stats['eta_moyenne']:.3f} ± {stats['eta_ecart_type']:.3f} "
            f"| MAP = {stats['eta_map']:.2f}"
        )

    # Sauvegarde de la distribution finale
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    with open(out_csv, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["eta_can", "ratio_predit", "probabilite_posteriori"])
        for eta, r_pred, p in zip(eta_grille, ratio_predit, distribution):
            writer.writerow([f"{eta:.4f}", f"{r_pred:.4f}", f"{p:.6f}"])

    print(f"\nDistribution exportée : {out_csv}")


def main() -> None:
    # Auto-test avec des observations fictives tant qu'il n'y a pas de CSV terrain
    fichier_terrain = "results/mesures_terrain.csv"
    if os.path.exists(fichier_terrain):
        observations = charger_ratios_depuis_csv(fichier_terrain)
        if observations:
            print(f"Observations chargées depuis {fichier_terrain}")
            executer_calibration(observations, incertitude_mesure=0.20)
            return

    print("[Mode démonstration — aucun fichier results/mesures_terrain.csv détecté]")
    observations_demo = [1.45, 1.55, 1.38]
    executer_calibration(observations_demo, incertitude_mesure=0.20)


if __name__ == "__main__":
    main()
