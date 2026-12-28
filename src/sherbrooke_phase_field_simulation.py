
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
SHERBROOKE — PHASE FIELD SIMULATION
===================================

Simulation comparative de neuf configurations :

    3 champs :
        - Bruit OU
        - Impulsion sech
        - KINK tanh

    3 valeurs :
        - v_phase = 1
        - v_phase = 10
        - v_phase = 50

OBJECTIFS
---------
1. Générer les trois familles de champs.
2. Calculer leur autocorrélation selon une méthode commune.
3. Calculer leur entropie spatiale selon une méthode commune.
4. Réaliser plusieurs simulations pour chaque configuration.
5. Quantifier la variabilité numérique.
6. Exporter les résultats et les métadonnées.

IMPORTANT
---------
Les coefficients d'échelle initiaux sont conservés comme
paramètres phénoménologiques.

Les résultats de référence ne sont pas injectés dans les
résultats simulés.

Le modèle ne prétend pas reproduire des mesures physiques.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# 1. CONFIGURATION GÉNÉRALE
# ============================================================

SEED = 42

V_PHASES = (1.0, 10.0, 50.0)

FIELD_TYPES = (
    "Bruit OU",
    "Impulsion sech",
    "KINK tanh",
)

N_POINTS = 4096

X_MIN = -100.0
X_MAX = 100.0

N_REALISATIONS = 64

OUTPUT_DIR = Path("results")

OUTPUT_CSV = (
    OUTPUT_DIR / "phase_field_simulation.csv"
)

OUTPUT_JSON = (
    OUTPUT_DIR / "phase_field_metadata.json"
)


# ============================================================
# 2. PARAMÈTRES PHÉNOMÉNOLOGIQUES
# ============================================================

OU_SCALE_INTERCEPT = 0.20426647
OU_SCALE_SLOPE = 0.36384536

SECH_SCALE_INTERCEPT = 1.33804475
SECH_SCALE_SLOPE = 0.37262859

KINK_SCALE_INTERCEPT = 21.6675566
KINK_SCALE_SLOPE = 0.01756647

OU_AMPLITUDE = 1.0
SECH_AMPLITUDE = 1.0
KINK_AMPLITUDE = 1.0


# ============================================================
# 3. VALIDATION DES PARAMÈTRES
# ============================================================

def valider_configuration() -> None:

    if N_POINTS < 128:
        raise ValueError(
            "N_POINTS doit être supérieur ou égal à 128."
        )

    if N_REALISATIONS < 2:
        raise ValueError(
            "N_REALISATIONS doit être supérieur ou égal à 2."
        )

    if X_MAX <= X_MIN:
        raise ValueError(
            "Le domaine spatial est invalide."
        )

    if any(v <= 0 for v in V_PHASES):
        raise ValueError(
            "Les valeurs de v_phase doivent être positives."
        )


# ============================================================
# 4. GRILLE SPATIALE
# ============================================================

def construire_grille():

    x = np.linspace(
        X_MIN,
        X_MAX,
        N_POINTS,
    )

    dx = float(x[1] - x[0])

    return x, dx


# ============================================================
# 5. ÉCHELLES SPATIALES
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
# 6. BRUIT ORNSTEIN-UHLENBECK
# ============================================================

def generer_bruit_ou(
    x: np.ndarray,
    correlation_length: float,
    rng: np.random.Generator,
) -> np.ndarray:

    dx = float(x[1] - x[0])

    if correlation_length <= 0:
        raise ValueError(
            "La longueur OU doit être positive."
        )

    a = np.exp(
        -dx / correlation_length
    )

    facteur = np.sqrt(
        max(0.0, 1.0 - a * a)
    )

    bruit = rng.normal(
        0.0,
        1.0,
        len(x),
    )

    champ = np.zeros(
        len(x),
        dtype=float,
    )

    champ[0] = bruit[0]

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
# 7. IMPULSION SECH
# ============================================================

def generer_impulsion_sech(
    x: np.ndarray,
    scale: float,
) -> np.ndarray:

    if scale <= 0:
        raise ValueError(
            "L'échelle sech doit être positive."
        )

    xi = x / scale

    champ = (
        2.0 * np.exp(-np.abs(xi))
        / (
            1.0
            + np.exp(-2.0 * np.abs(xi))
        )
    )

    return SECH_AMPLITUDE * champ


# ============================================================
# 8. KINK TANH
# ============================================================

def generer_kink_tanh(
    x: np.ndarray,
    scale: float,
) -> np.ndarray:

    if scale <= 0:
        raise ValueError(
            "L'échelle KINK doit être positive."
        )

    return (
        KINK_AMPLITUDE
        * np.tanh(x / scale)
    )


# ============================================================
# 9. AUTOCORRÉLATION COMMUNE
# ============================================================

def autocorrelation_fft(
    signal: np.ndarray,
) -> np.ndarray:

    signal = np.asarray(
        signal,
        dtype=float,
    )

    signal = signal - np.mean(signal)

    n = len(signal)

    variance = np.dot(
        signal,
        signal,
    ) / n

    if variance <= 1e-15:
        raise ValueError(
            "Variance insuffisante pour calculer "
            "l'autocorrélation."
        )

    n_fft = 1 << (
        2 * n - 1
    ).bit_length()

    spectre = np.fft.rfft(
        signal,
        n=n_fft,
    )

    correlation = np.fft.irfft(
        spectre * np.conjugate(spectre),
        n=n_fft,
    )[:n]

    correlation /= np.arange(
        n,
        0,
        -1,
    )

    correlation /= correlation[0]

    return correlation


# ============================================================
# 10. LONGUEUR DE CORRÉLATION
# ============================================================

def calculer_longueur_correlation(
    signal: np.ndarray,
    dx: float,
) -> float:

    correlation = autocorrelation_fft(
        signal
    )

    seuil = np.exp(-1.0)

    indices = np.where(
        correlation <= seuil
    )[0]

    if len(indices) == 0:
        return float("nan")

    i = int(indices[0])

    if i == 0:
        return 0.0

    y0 = correlation[i - 1]
    y1 = correlation[i]

    difference = y1 - y0

    if abs(difference) < 1e-15:
        fraction = 0.0
    else:
        fraction = (
            (seuil - y0) / difference
        )

    fraction = float(
        np.clip(fraction, 0.0, 1.0)
    )

    return float(
        (i - 1 + fraction) * dx
    )


# ============================================================
# 11. ENTROPIE SPATIALE NORMALISÉE
# ============================================================

def calculer_entropie_spatiale(
    signal: np.ndarray,
) -> float:

    signal = np.asarray(
        signal,
        dtype=float,
    )

    energie = np.abs(signal) ** 2

    energie_totale = float(
        np.sum(energie)
    )

    if energie_totale <= 1e-15:
        raise ValueError(
            "Énergie totale insuffisante."
        )

    probabilites = (
        energie / energie_totale
    )

    probabilites = probabilites[
        probabilites > 0
    ]

    entropie = -np.sum(
        probabilites
        * np.log(probabilites)
    )

    entropie_max = np.log(
        len(signal)
    )

    return float(
        entropie / entropie_max
    )


# ============================================================
# 12. ANALYSE COMMUNE D'UN CHAMP
# ============================================================

def analyser_champ(
    champ: np.ndarray,
    dx: float,
) -> dict:

    # Même signal d'entrée pour les deux métriques.
    # Aucun passage au gradient pour le KINK.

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
    }


# ============================================================
# 13. SIMULATION ENSEMBLE — BRUIT OU
# ============================================================

def simuler_ou(
    x: np.ndarray,
    dx: float,
    v_phase: float,
    rng: np.random.Generator,
) -> list[dict]:

    scale = echelle_ou(
        v_phase
    )

    resultats = []

    for _ in range(N_REALISATIONS):

        champ = generer_bruit_ou(
            x,
            scale,
            rng,
        )

        mesures = analyser_champ(
            champ,
            dx,
        )

        mesures["scale_parameter"] = scale

        resultats.append(
            mesures
        )

    return resultats


# ============================================================
# 14. SIMULATION ENSEMBLE — IMPULSION SECH
# ============================================================

def simuler_sech(
    x: np.ndarray,
    dx: float,
    v_phase: float,
    rng: np.random.Generator,
) -> list[dict]:

    scale = echelle_sech(
        v_phase
    )

    resultats = []

    for _ in range(N_REALISATIONS):

        # Petite translation aléatoire pour explorer
        # les positions du profil sur le domaine.
        centre = rng.uniform(
            -0.5 * scale,
            0.5 * scale,
        )

        champ = generer_impulsion_sech(
            x - centre,
            scale,
        )

        mesures = analyser_champ(
            champ,
            dx,
        )

        mesures["scale_parameter"] = scale

        resultats.append(
            mesures
        )

    return resultats


# ============================================================
# 15. SIMULATION ENSEMBLE — KINK TANH
# ============================================================

def simuler_kink(
    x: np.ndarray,
    dx: float,
    v_phase: float,
    rng: np.random.Generator,
) -> list[dict]:

    scale = echelle_kink(
        v_phase
    )

    resultats = []

    for _ in range(N_REALISATIONS):

        centre = rng.uniform(
            -0.5 * scale,
            0.5 * scale,
        )

        champ = generer_kink_tanh(
            x - centre,
            scale,
        )

        mesures = analyser_champ(
            champ,
            dx,
        )

        mesures["scale_parameter"] = scale

        resultats.append(
            mesures
        )

    return resultats


# ============================================================
# 16. AGRÉGATION STATISTIQUE
# ============================================================

def agreger_resultats(
    resultats: list[dict],
    v_phase: float,
    field_type: str,
) -> dict:

    df = pd.DataFrame(
        resultats
    )

    return {
        "v_phase": float(v_phase),

        "field_type": field_type,

        "correlation_length": float(
            df["correlation_length"].mean()
        ),

        "correlation_length_std": float(
            df["correlation_length"].std(ddof=1)
        ),

        "normalized_spatial_entropy": float(
            df["normalized_spatial_entropy"].mean()
        ),

        "normalized_spatial_entropy_std": float(
            df["normalized_spatial_entropy"].std(ddof=1)
        ),

        "scale_parameter": float(
            df["scale_parameter"].mean()
        ),

        "nombre_realisations": len(df),
    }


# ============================================================
# 17. EXÉCUTION DES NEUF CONFIGURATIONS
# ============================================================

def executer_simulation() -> pd.DataFrame:

    valider_configuration()

    rng = np.random.default_rng(
        SEED
    )

    x, dx = construire_grille()

    resultats_globaux = []

    generateurs = {
        "Bruit OU": simuler_ou,
        "Impulsion sech": simuler_sech,
        "KINK tanh": simuler_kink,
    }

    print("=" * 70)
    print(
        "SHERBROOKE — SIMULATION COMPARATIVE DES CHAMPS"
    )
    print("=" * 70)

    for v_phase in V_PHASES:

        print(
            f"\nSimulation v_phase = {v_phase}"
        )

        for field_type in FIELD_TYPES:

            mesures = generateurs[
                field_type
            ](
                x,
                dx,
                v_phase,
                rng,
            )

            resultat = agreger_resultats(
                mesures,
                v_phase,
                field_type,
            )

            resultats_globaux.append(
                resultat
            )

            print(
                f"  {field_type:18s} "
                f"ell={resultat['correlation_length']:.6f} "
                f"S={resultat['normalized_spatial_entropy']:.6f} "
                f"n={resultat['nombre_realisations']}"
            )

    df = pd.DataFrame(
        resultats_globaux
    )

    if len(df) != 9:
        raise RuntimeError(
            "Le nombre de configurations doit être égal à 9."
        )

    return df


# ============================================================
# 18. EXPORT CSV
# ============================================================

def exporter_csv(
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


# ============================================================
# 19. EXPORT MÉTADONNÉES
# ============================================================

def exporter_metadata() -> None:

    metadata = {

        "projet": (
            "Sherbrooke Phase Field Simulation"
        ),

        "statut": (
            "SIMULATION_NUMERIQUE"
        ),

        "seed": SEED,

        "v_phase": list(
            V_PHASES
        ),

        "champs": list(
            FIELD_TYPES
        ),

        "nombre_configurations": 9,

        "nombre_points_spatiaux": N_POINTS,

        "nombre_realisations_par_configuration": (
            N_REALISATIONS
        ),

        "domaine_spatial": [
            X_MIN,
            X_MAX,
        ],

        "methode_correlation": (
            "Autocorrelation FFT non circulaire "
            "avec correction du nombre de paires "
            "et premier franchissement du seuil exp(-1)."
        ),

        "methode_entropie": (
            "Entropie de Shannon de la distribution "
            "spatiale normalisee de |champ|^2, "
            "divisee par log(N)."
        ),

        "comparabilite": (
            "Les deux observables sont calculees "
            "sur le meme champ pour les trois familles."
        ),

        "calibration": (
            "Echelles phenomenologiques initiales. "
            "Les valeurs de reference ne sont pas "
            "imposees aux resultats simules."
        ),

        "unites": (
            "non confirmees"
        ),

        "fichier_resultats": str(
            OUTPUT_CSV
        ),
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


# ============================================================
# 20. CONTRÔLE DES NEUF CONFIGURATIONS
# ============================================================

def verifier_resultats(
    df: pd.DataFrame,
) -> None:

    attendues = {
        (v, field)
        for v in V_PHASES
        for field in FIELD_TYPES
    }

    obtenues = {
        (
            float(row.v_phase),
            row.field_type,
        )
        for row in df.itertuples()
    }

    if attendues != obtenues:
        raise RuntimeError(
            "Les neuf configurations attendues "
            "ne sont pas toutes présentes."
        )

    colonnes_numeriques = [
        "correlation_length",
        "normalized_spatial_entropy",
        "scale_parameter",
    ]

    if not np.isfinite(
        df[colonnes_numeriques].to_numpy()
    ).all():

        raise RuntimeError(
            "Des valeurs non finies sont présentes."
        )

    if not df[
        "normalized_spatial_entropy"
    ].between(0.0, 1.0).all():

        raise RuntimeError(
            "Entropie normalisée hors de [0, 1]."
        )

    print(
        "\nContrôle structurel : 9 configurations présentes."
    )


# ============================================================
# 21. POINT D'ENTRÉE
# ============================================================

def main() -> None:

    df = executer_simulation()

    verifier_resultats(
        df
    )

    exporter_csv(
        df
    )

    exporter_metadata()

    print("\n" + "=" * 70)
    print("TABLEAU FINAL")
    print("=" * 70)

    colonnes = [
        "v_phase",
        "field_type",
        "correlation_length",
        "correlation_length_std",
        "normalized_spatial_entropy",
        "normalized_spatial_entropy_std",
        "nombre_realisations",
    ]

    print(
        df[colonnes].to_string(
            index=False
        )
    )

    print("\nExport terminé.")

    print(
        f"CSV : {OUTPUT_CSV}"
    )

    print(
        f"Métadonnées : {OUTPUT_JSON}"
    )


if __name__ == "__main__":
    main()
