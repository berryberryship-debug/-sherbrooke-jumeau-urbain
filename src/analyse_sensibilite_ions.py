"""
Analyse spectrale et sensibilite a deux populations d'ions (n_light / n_heavy).
Compare l'etat stationnaire rue mineralisee vs canopee selon le taux de filtration PM (eta_can).
"""
from __future__ import annotations

import csv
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
    """Resout alpha*n^2 + (beta*N_a + k_leaf)*n - q_0 = 0 pour n_light, puis n_heavy."""
    c_b = (beta_0 * N_a) + k_leaf
    n_light = (-c_b + np.sqrt(c_b**2 + 4.0 * alpha * q_0)) / (2.0 * alpha)
    n_heavy = (beta_0 * N_a * n_light) / k_dep_heavy
    return float(n_light), float(n_heavy)


def executer_analyse_sensibilite(
    out_csv: str = "results/sensibilite_ions_canopee.csv",
) -> str:
    # Parametres physiques de reference (litterature)
    q_0 = 10.0            # paires / (cm^3 * s)
    alpha = 1.6e-6        # cm^3 / s (recombinaison ion-ion)
    beta_0 = 5.0e-6       # cm^3 / s (attachement ion-aerosol)
    N_a0 = 3.0e4          # cm^-3 (aerosols rue urbaine polluee)
    k_leaf = 4.0e-4       # s^-1 (depot foliaire direct, ions legers)
    k_dep_heavy = 1.0e-3  # s^-1 (depot des ions lourds)

    nl_rue, nh_rue = equilibre_stationnaire(
        q_0=q_0,
        alpha=alpha,
        beta_0=beta_0,
        N_a=N_a0,
        k_leaf=0.0,
        k_dep_heavy=k_dep_heavy,
    )

    print("==========================================================================")
    print("  SPECTROMETRIE TRACEURS : DEUX POPULATIONS & SENSIBILITE (eta_can)")
    print("==========================================================================")
    print(f"[RUE MINERALISEE]  n_light = {nl_rue:.1f} cm^-3 | n_heavy = {nh_rue:.0f} cm^-3 | L/H = {nl_rue / nh_rue:.4f}")
    print("--------------------------------------------------------------------------")
    print(" eta_can | Ratio (Can/Rue) | n_light (Can) | n_heavy (Can) | Ratio L/H (Can)")
    print("--------------------------------------------------------------------------")

    lignes = []
    for eta in [0.15, 0.30, 0.45, 0.60]:
        N_a_can = N_a0 * (1.0 - eta)
        nl_can, nh_can = equilibre_stationnaire(
            q_0=q_0,
            alpha=alpha,
            beta_0=beta_0,
            N_a=N_a_can,
            k_leaf=k_leaf,
            k_dep_heavy=k_dep_heavy,
        )
        ratio_abs = nl_can / nl_rue
        ratio_lh = nl_can / nh_can
        print(f"  {eta:.2f}   |      {ratio_abs:.2f}       |     {nl_can:.1f}      |    {nh_can:.0f}     |     {ratio_lh:.4f}")
        lignes.append({
            "eta_can": round(eta, 2),
            "N_a_can_cm3": round(N_a_can, 1),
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


if __name__ == "__main__":
    executer_analyse_sensibilite()
