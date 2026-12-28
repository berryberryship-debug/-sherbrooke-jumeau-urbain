#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Module unifié : sensibilité à deux populations d'ions et calibration bayésienne
de la filtration de la canopée (eta_can) pour sherbrooke-jumeau-urbain.
"""

from __future__ import annotations

import csv
import math
import os
import numpy as np


def equilibre_stationnaire(
    q_0: float,
    alpha: float,
    beta_0: float,
    N_a: float,
    k_leaf: float,
    k_dep_heavy: float,
) -> tuple[float, float]:
    """Résout alpha*n^2 + (beta*N_a + k_leaf)*n - q_0 = 0 pour n_light, puis n_heavy."""
    c_b = (beta_0 * N_a) + k_leaf
    n_light = (-c_b + np.sqrt(c_b**2 + 4.0 * alpha * q_0)) / (2.0 * alpha)
    n_heavy = (beta_0 * N_a * n_light) / k_dep_heavy
    return float(n_light), float(n_heavy)


def ratio_theorique_canopee(
    eta_can: np.ndarray,
    q_0: float = 10.0,
    alpha: float = 1.6e-6,
    beta_0: float = 5.0e-6,
    N_a0: float = 3.0e4,
    k_leaf: float = 4.0e-4,
    k_dep_heavy: float = 1.0e-3,
) -> np.ndarray:
    """Calcule le ratio n_light(canopée) / n_light(rue) directement sur la grille eta_can."""
    nl_rue, _ = equilibre_stationnaire(
        q_0=q_0,
        alpha=alpha,
        beta_0=beta_0,
        N_a=N_a0,
        k_leaf=0.0,
        k_dep_heavy=k_dep_heavy,
    )
    ratios = []
    for eta in np.asarray(eta_can, dtype=float):
        n_a_can = N_a0 * (1.0 - float(eta))
        nl_can, _ = equilibre_stationnaire(
            q_0=q_0,
            alpha=alpha,
            beta_0=beta_0,
            N_a=n_a_can,
            k_leaf=k_leaf,
            k_dep_heavy=k_dep_heavy,
        )
        ratios.append(nl_can / nl_rue)
    return np.asarray(ratios, dtype=float)


def executer_analyse_sensibilite(
    out_csv: str = "results/sensibilite_ions_canopee.csv",
) -> str:
    """Compare l'état stationnaire rue minéralisée vs canopée pour eta_can in [0.15, 0.30, 0.45, 0.60]."""
    q_0 = 10.0
    alpha = 1.6e-6
    beta_0 = 5.0e-6
    N_a0 = 3.0e4
    k_leaf = 4.0e-4
    k_dep_heavy = 1.0e-3

    nl_rue, nh_rue = equilibre_stationnaire(q_0, alpha, beta_0, N_a0, 0.0, k_dep_heavy)

    print("==========================================================================")
    print("  SPECTROMETRIE TRACEURS : DEUX POPULATIONS & SENSIBILITE (eta_can)")
    print("==========================================================================")
    print(f"[RUE MINERALISEE]  n_light = {nl_rue:.1f} cm^-3 | n_heavy = {nh_rue:.0f} cm^-3 | L/H = {nl_rue / nh_rue:.4f}")
    print("--------------------------------------------------------------------------")
    print(" eta_can | Ratio (Can/Rue) | n_light (Can) | n_heavy (Can) | Ratio L/H (Can)")
    print("--------------------------------------------------------------------------")

    lignes = []
    for eta in [0.15, 0.30, 0.45, 0.60]:
        n_a_can = N_a0 * (1.0 - eta)
        nl_can, nh_can = equilibre_stationnaire(q_0, alpha, beta_0, n_a_can, k_leaf, k_dep_heavy)
        ratio_abs = nl_can / nl_rue
        ratio_lh = nl_can / nh_can
        print(f"  {eta:.2f}   |      {ratio_abs:.2f}       |     {nl_can:.1f}      |    {nh_can:.0f}     |     {ratio_lh:.4f}")
        lignes.append({
            "eta_can": round(eta, 2),
            "N_a_can_cm3": round(n_a_can, 1),
            "n_light_rue_cm3": round(nl_rue, 2),
            "n_heavy_rue_cm3": round(nh_rue, 1),
            "n_light_can_cm3": round(nl_can, 2),
            "n_heavy_can_cm3": round(nh_can, 1),
            "ratio_can_rue": round(ratio_abs, 3),
            "ratio_LH_can": round(ratio_lh, 5),
        })

    print("--------------------------------------------------------------------------")

    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(lignes[0].keys()))
        writer.writeheader()
        writer.writerows(lignes)

    print(f"CSV exporte : {out_csv}")
    return out_csv


def mise_a_jour_bayesienne(
    prior: np.ndarray,
    hypotheses_ratio: np.ndarray,
    observation_ratio: float,
    incertitude_mesure: float,
) -> np.ndarray:
    """Met à jour le prior avec une observation gaussienne (vraisemblance)."""
    if incertitude_mesure <= 0:
        raise ValueError("incertitude_mesure doit être > 0.")

    log_vrais = -0.5 * ((observation_ratio - hypotheses_ratio) / incertitude_mesure) ** 2
    log_post = np.log(prior + 1e-300) + log_vrais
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
    """Lit des relevés terrain (colonnes site, zone, n_light_cm3) et calcule un ratio canopée/rue par site."""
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
    eta_grille = np.linspace(0.15, 0.60, 46)
    ratio_predit = ratio_theorique_canopee(eta_grille)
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

    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    with open(out_csv, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["eta_can", "ratio_predit", "probabilite_posteriori"])
        for eta, r_pred, p in zip(eta_grille, ratio_predit, distribution):
            writer.writerow([f"{eta:.4f}", f"{r_pred:.4f}", f"{p:.6f}"])

    print(f"\nDistribution exportée : {out_csv}")


def main() -> None:
    executer_analyse_sensibilite()

    fichier_terrain = "results/mesures_terrain.csv"
    if os.path.exists(fichier_terrain):
        observations = charger_ratios_depuis_csv(fichier_terrain)
        if observations:
            print(f"\nObservations chargées depuis {fichier_terrain}")
            executer_calibration(observations, incertitude_mesure=0.20)
            return

    print("\n[Mode démonstration — aucun fichier results/mesures_terrain.csv détecté]")
    executer_calibration([1.45, 1.55, 1.38], incertitude_mesure=0.20)


if __name__ == "__main__":
    main()
