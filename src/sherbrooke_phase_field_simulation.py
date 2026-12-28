
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
SHERBROOKE — PHASE FIELD SIMULATION
===================================

Simulation comparative de trois champs spatiaux :

1. Bruit OU       : processus d'Ornstein-Uhlenbeck spatial
2. Impulsion sech : profil hyperbolique secant
3. KINK tanh      : profil de transition hyperbolique tangent

Pour chaque v_phase :
- génération du champ spatial ;
- calcul de la longueur de corrélation ;
- calcul de l'entropie spatiale normalisée ;
- export des résultats CSV.

Les lois d'échelle initiales sont calibrées sur les tendances
du tableau de référence fourni. Elles constituent des paramètres
phénoménologiques, pas des lois physiques établies.

Dépendances :
    numpy
    pandas
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# 1. CONFIGURATION
# ============================================================

SEED = 42

V_PHASES = (1.0, 10.0, 50.0)

N_POINTS = 4096
X_MIN = -100.0
X_MAX = 100.0

N_REALISATIONS_OU = 64

OUTPUT_DIR = Path("results")
OUTPUT_CSV = OUTPUT_DIR / "phase_field_simulation.csv"
OUTPUT_JSON = OUTPUT_DIR / "phase_field_metadata.json"


# ============================================================
# 2. PARAMÈTRES PHÉNOMÉNOLOGIQUES
# ============================================================

# Régression initiale des longueurs de corrélation
# de référence en fonction de sqrt(v_phase).
#
# Ces coefficients servent à initialiser les échelles
# spatiales du modèle. Ils ne constituent pas une validation.

OU_SCALE_INTERCEPT = 0.20426647
OU_SCALE_SLOPE = 0.36384536

SECH_SCALE_INTERCEPT = 1.33804475
SECH_SCALE_SLOPE = 0.37262859

KINK_SCALE_INTERCEPT = 21.6675566
KINK_SCALE_SLOPE = 0.01756647

# Paramètres du processus OU
OU_AMPLITUDE = 1.0

# Paramètres des profils déterministes
SECH_AMPLITUDE = 1.0
KINK_AMPLITUDE = 1.0


# ============================================================
# 3. GRILLE SPATIALE
# ============================================================

def construire_grille():
    x = np.linspace(X_MIN, X_MAX, N_POINTS)
    dx = float(x[1] - x[0])
    return x, dx


# ============================================================
# 4. ÉCHELLES SPATIALES
# ============================================================

def echelle_ou(v_phase: float) -> float:
    return (
        OU_SCALE_INTERCEPT
        + OU_SCALE_SLOPE * np.sqrt(v_phase)
    )


def echelle_sech(v_phase: float) -> float:
    return (
        SECH_SCALE_INTERCEPT
        + SECH_SCALE_SLOPE * np.sqrt(v_phase)
    )


def echelle_kink(v_phase: float) -> float:
    return (
        KINK_SCALE_INTERCEPT
        + KINK_SCALE_SLOPE * np.sqrt(v_phase)
    )


# ============================================================
# 5. BRUIT ORNSTEIN-UHLENBECK SPATIAL
# ============================================================

def generer_bruit_ou(
    x: np.ndarray,
    correlation_length: float,
    rng: np.random.Generator,
) -> np.ndarray:

    dx = float(x[1] - x[0])

    if correlation_length <= 0:
        raise ValueError("La longueur OU doit être positive.")

    # Processus OU spatial discrétisé :
    #
    # X(i+1) = a X(i) + sqrt(1-a²) epsilon(i)
    #
    # avec a = exp(-dx / ell).

    a = np.exp(-dx / correlation_length)

    bruit = rng.normal(0.0, 1.0, len(x))

    champ = np.zeros(len(x), dtype=float)
    champ[0] = bruit[0]

    facteur = np.sqrt(max(0.0, 1.0 - a * a))

    for i in range(1, len(x)):
        champ[i] = (
            a * champ[i - 1]
            + facteur * bruit[i]
        )

    champ -= np.mean(champ)

    ecart_type = np.std(champ)

    if ecart_type > 0:
        champ /= ecart_type

    return OU_AMPLITUDE * champ


# ============================================================
# 6. IMPULSION SECH
# ============================================================

def generer_impulsion_sech(
    x: np.ndarray,
    scale: float,
) -> np.ndarray:

    if scale <= 0:
        raise ValueError("L'échelle sech doit être positive.")

    xi = x / scale

    # sech(x) = 1 / cosh(x)
    # Forme numériquement stable.

    champ = 2.0 * np.exp(-np.abs(xi))
    champ /= (1.0 + np.exp(-2.0 * np.abs(xi)))

    return SECH_AMPLITUDE * champ


# ============================================================
# 7. KINK TANH
# ============================================================

def generer_kink_tanh(
    x: np.ndarray,
    scale: float,
) -> np.ndarray:

    if scale <= 0:
        raise ValueError("L'échelle KINK doit être positive.")

    return KINK_AMPLITUDE * np.tanh(x / scale)


# ============================================================
# 8. AUTOCORRÉLATION PAR FFT
# ============================================================

def autocorrelation_fft(
    signal: np.ndarray,
) -> np.ndarray:

    signal = np.asarray(signal, dtype=float)
    signal = signal - np.mean(signal)

    n = len(signal)

    variance = np.dot(signal, signal) / n

    if variance <= 1e-15:
        raise ValueError(
            "Autocorrélation impossible : variance nulle."
        )

    n_fft = 1 << (2 * n - 1).bit_length()

    spectre = np.fft.rfft(signal, n=n_fft)

    correlation = np.fft.irfft(
        spectre * np.conjugate(spectre),
        n=n_fft,
    )[:n]

    # Correction du nombre de paires disponibles.
    correlation /= np.arange(n, 0, -1)

    correlation /= correlation[0]

    return correlation


# ============================================================
# 9. LONGUEUR DE CORRÉLATION
# ============================================================

def calculer_longueur_correlation(
    signal: np.ndarray,
    dx: float,
) -> float:

    correlation = autocorrelation_fft(signal)

    seuil = np.exp(-1.0)

    indices = np.where(correlation <= seuil)[0]

    if len(indices) == 0:
        return float("nan")

    i = int(indices[0])

    if i == 0:
        return 0.0

    y0 = correlation[i - 1]
    y1 = correlation[i]

    if abs(y1 - y0) < 1e-15:
        fraction = 0.0
    else:
        fraction = (seuil - y0) / (y1 - y0)

    fraction = float(np.clip(fraction, 0.0, 1.0))

    return float((i - 1 + fraction) * dx)


# ============================================================
# 10. ENTROPIE SPATIALE NORMALISÉE
# ============================================================

def calculer_entropie_spatiale(
    signal: np.ndarray,
) -> float:

    energie = np.abs(signal) ** 2

    energie_totale = float(np.sum(energie))

    if energie_totale <= 1e-15:
        raise ValueError(
            "Entropie impossible : énergie totale nulle."
        )

    probabilites = energie / energie_totale

    probabilites = probabilites[
        probabilites > 0
    ]

    entropie = -np.sum(
        probabilites * np.log(probabilites)
    )

    entropie_max = np.log(len(signal))

    if entropie_max <= 0:
        raise ValueError("Nombre de points insuffisant.")

    return float(entropie / entropie_max)


# ============================================================
# 11. SIMULATION D'UN BRUIT OU
# ============================================================

def simuler_ou(
    x: np.ndarray,
    dx: float,
    v_phase: float,
    rng: np.random.Generator,
) -> dict:

    ell = echelle_ou(v_phase)

    longueurs = []
    entropies = []

    for _ in range(N_REALISATIONS_OU):

        champ = generer_bruit_ou(
            x=x,
            correlation_length=ell,
            rng=rng,
        )

        longueur = calculer_longueur_correlation(
            champ,
            dx,
        )

        entropie = calculer_entropie_spatiale(
            champ,
        )

        if np.isfinite(longueur):
            longueurs.append(longueur)

        entropies.append(entropie)

    return {
        "correlation_length": float(
            np.mean(longueurs)
        ),
        "normalized_spatial_entropy": float(
            np.mean(entropies)
        ),
        "scale_parameter": float(ell),
        "realisations": N_REALISATIONS_OU,
    }


# ============================================================
# 12. SIMULATION DE L'IMPULSION SECH
# ============================================================

def simuler_sech(
    x: np.ndarray,
    dx: float,
    v_phase: float,
) -> dict:

    scale = echelle_sech(v_phase)

    champ = generer_impulsion_sech(
        x,
        scale,
    )

    longueur = calculer_longueur_correlation(
        champ,
        dx,
    )

    entropie = calculer_entropie_spatiale(
        champ,
    )

    return {
        "correlation_length": longueur,
        "normalized_spatial_entropy": entropie,
        "scale_parameter": float(scale),
        "realisations": 1,
    }


# ============================================================
# 13. SIMULATION DU KINK TANH
# ============================================================

def simuler_kink(
    x: np.ndarray,
    dx: float,
    v_phase: float,
) -> dict:

    scale = echelle_kink(v_phase)

    champ = generer_kink_tanh(
        x,
        scale,
    )

    # Le gradient caractérise la zone de transition
    # du kink pour l'analyse de corrélation.

    gradient = np.gradient(
        champ,
        dx,
    )

    longueur = calculer_longueur_correlation(
        gradient,
        dx,
    )

    # L'entropie est calculée sur le champ tanh lui-même.
    entropie = calculer_entropie_spatiale(
        champ,
    )

    return {
        "correlation_length": longueur,
        "normalized_spatial_entropy": entropie,
        "scale_parameter": float(scale),
        "realisations": 1,
    }


# ============================================================
# 14. EXÉCUTION COMPARATIVE
# ============================================================

def executer_simulation() -> pd.DataFrame:

    rng = np.random.default_rng(SEED)

    x, dx = construire_grille()

    resultats = []

    for v_phase in V_PHASES:

        print(
            f"\nSimulation v_phase = {v_phase}"
        )

        simulations = [
            (
                "Bruit OU",
                simuler_ou(
                    x,
                    dx,
                    v_phase,
                    rng,
                ),
            ),
            (
                "Impulsion sech",
                simuler_sech(
                    x,
                    dx,
                    v_phase,
                ),
            ),
            (
                "KINK tanh",
                simuler_kink(
                    x,
                    dx,
                    v_phase,
                ),
            ),
        ]

        for field_type, resultat in simulations:

            ligne = {
                "v_phase": float(v_phase),
                "field_type": field_type,
                "correlation_length": resultat[
                    "correlation_length"
                ],
                "normalized_spatial_entropy": resultat[
                    "normalized_spatial_entropy"
                ],
            }

            resultats.append(ligne)

            print(
                f"  {field_type:18s} "
                f"ell={ligne['correlation_length']:.6f} "
                f"S={ligne['normalized_spatial_entropy']:.6f}"
            )

    return pd.DataFrame(resultats)


# ============================================================
# 15. EXPORT DES RÉSULTATS
# ============================================================

def exporter_resultats(
    df: pd.DataFrame,
) -> None:

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_csv(
        OUTPUT_CSV,
        index=False,
        encoding="utf-8",
        float_format="%.12g",
    )

    metadata = {
        "projet": "Sherbrooke Phase Field Simulation",
        "seed": SEED,
        "v_phase": list(V_PHASES),
        "nombre_points_spatiaux": N_POINTS,
        "domaine": [
            X_MIN,
            X_MAX,
        ],
        "realisations_ou": N_REALISATIONS_OU,
        "longueur_correlation": (
            "Premier franchissement de exp(-1) "
            "par l'autocorrelation normalisee."
        ),
        "entropie": (
            "Entropie de Shannon de la distribution "
            "normalisee de |champ|^2, divisee par log(N)."
        ),
        "calibration": (
            "Parametres d'echelle phenomenologiques "
            "initialises a partir des tendances "
            "du tableau de reference."
        ),
        "statut": "SIMULATION_NUMERIQUE",
        "unites": "non confirmees",
        "csv": str(OUTPUT_CSV),
    }

    with OUTPUT_JSON.open(
        "w",
        encoding="utf-8",
    ) as fichier:

        json.dump(
            metadata,
            fichier,
            indent=4,
            ensure_ascii=False,
        )

    print("\nExport terminé.")
    print(f"CSV      : {OUTPUT_CSV}")
    print(f"Métadonnées : {OUTPUT_JSON}")


# ============================================================
# 16. POINT D'ENTRÉE
# ============================================================

def main() -> None:

    print("=" * 65)
    print("SHERBROOKE — SIMULATION COMPARATIVE DES CHAMPS")
    print("=" * 65)

    df = executer_simulation()

    exporter_resultats(df)

    print("\nTableau final :")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
