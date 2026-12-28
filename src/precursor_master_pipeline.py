#!/usr/bin/env python3
"""Pipeline spectral multicanal (V3 sécurisée) avec alignement tabulaire et rapport de colonnes."""

from __future__ import annotations

import math
from numbers import Real
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal

COLONNES_CIBLES = ["O3", "NO2", "NO", "PM2.5-T640", "PM2.5-BAM", "CO", "BC_880nm"]


def _valider_entier_min(valeur: int, nom: str, minimum: int) -> int:
    if isinstance(valeur, bool) or not isinstance(valeur, (int, np.integer)):
        raise ValueError(f"{nom} doit être un entier (reçu : {valeur!r}).")
    val = int(valeur)
    if val < minimum:
        raise ValueError(f"{nom} doit être supérieur ou égal à {minimum} (reçu : {val}).")
    return val


def _valider_reel_positif(valeur: float, nom: str, strict: bool = True) -> float:
    if isinstance(valeur, bool) or not isinstance(valeur, Real):
        raise ValueError(f"{nom} doit être un nombre réel (reçu : {valeur!r}).")
    val = float(valeur)
    if not np.isfinite(val):
        raise ValueError(f"{nom} doit être fini (reçu : {valeur!r}).")
    if strict and val <= 0.0:
        raise ValueError(f"{nom} doit être strictement positif (reçu : {val}).")
    if not strict and val < 0.0:
        raise ValueError(f"{nom} doit être positif ou nul (reçu : {val}).")
    return val


def _valider_matrice_series(
    x_mat: np.ndarray,
    min_canaux: int = 1,
    min_echantillons: int = 8,
    nom: str = "x_mat",
) -> np.ndarray:
    raw = np.asarray(x_mat)
    if np.iscomplexobj(raw):
        raise ValueError(f"{nom} ne doit pas contenir de nombres complexes.")
    try:
        arr = np.asarray(raw, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{nom} doit être convertible en tableau numérique réel.") from exc

    if arr.ndim != 2:
        raise ValueError(f"{nom} doit être un tableau 2D (reçu : {arr.ndim}D).")

    n_channels, n_samples = arr.shape
    if n_channels < min_canaux:
        raise ValueError(
            f"{nom} doit contenir au moins {min_canaux} canal/canaux (reçu : {n_channels})."
        )
    if n_samples < min_echantillons:
        raise ValueError(
            f"{nom} doit contenir au moins {min_echantillons} échantillons (reçu : {n_samples})."
        )

    if not np.all(np.isfinite(arr)):
        n_nan = int(np.sum(np.isnan(arr)))
        n_inf = int(np.sum(np.isinf(arr)))
        raise ValueError(
            f"{nom} contient des valeurs non finies ({n_nan} NaN, {n_inf} inf)."
        )
    return arr


def estimer_matrice_spectrale(
    x_mat: np.ndarray,
    fs: float,
    nperseg: int = 256,
    noverlap: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    fs_val = _valider_reel_positif(fs, "fs", strict=True)
    arr = _valider_matrice_series(x_mat, min_canaux=1, min_echantillons=8, nom="x_mat")
    nperseg_val = _valider_entier_min(nperseg, "nperseg", 2)
    noverlap_val = _valider_entier_min(noverlap, "noverlap", 0)
    if noverlap_val >= nperseg_val:
        raise ValueError(
            f"noverlap ({noverlap_val}) doit être strictement inférieur à nperseg ({nperseg_val})."
        )

    n_channels, n_samples = arr.shape
    seg = min(nperseg_val, max(4, n_samples // 2))
    ov = min(noverlap_val, seg // 2)

    freqs, s_00 = signal.csd(arr[0], arr[0], fs=fs_val, nperseg=seg, noverlap=ov, window="hann")
    if freqs.size == 0 or not np.all(np.isfinite(freqs)) or not np.all(np.isfinite(s_00)):
        raise ValueError("Le calcul spectral initial a produit des valeurs invalides ou vides.")

    spec = np.zeros((len(freqs), n_channels, n_channels), dtype=complex)
    spec[:, 0, 0] = np.maximum(np.real(s_00), 0.0)

    for i in range(n_channels):
        for j in range(i, n_channels):
            if i == 0 and j == 0:
                continue
            _, s_ij = signal.csd(arr[i], arr[j], fs=fs_val, nperseg=seg, noverlap=ov, window="hann")
            if not np.all(np.isfinite(s_ij)):
                raise ValueError(
                    f"Densité interspectrale non finie pour la paire de canaux ({i}, {j})."
                )
            if i == j:
                spec[:, i, i] = np.maximum(np.real(s_ij), 0.0)
            else:
                spec[:, i, j] = s_ij
                spec[:, j, i] = np.conj(s_ij)
    return freqs, spec


def calculer_coherence_partielle_matrice(spec: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    eps_val = _valider_reel_positif(eps, "eps", strict=True)
    spec_arr = np.asarray(spec, dtype=complex)
    if spec_arr.ndim != 3 or spec_arr.shape[0] < 1 or spec_arr.shape[1] != spec_arr.shape[2]:
        raise ValueError("spec doit être un tableau 3D de forme (n_freqs, n_channels, n_channels).")
    if spec_arr.shape[1] < 1:
        raise ValueError("spec doit contenir au moins 1 canal.")
    if not np.all(np.isfinite(spec_arr)):
        raise ValueError("spec contient des valeurs non finies.")

    n_freqs, n_channels, _ = spec_arr.shape
    pc = np.zeros((n_freqs, n_channels, n_channels), dtype=float)
    eye = eps_val * np.eye(n_channels, dtype=complex)

    for k in range(n_freqs):
        sk = 0.5 * (spec_arr[k] + spec_arr[k].conj().T) + eye
        try:
            prec = np.linalg.pinv(sk)
        except np.linalg.LinAlgError:
            np.fill_diagonal(pc[k], 1.0)
            continue

        if not np.all(np.isfinite(prec)):
            np.fill_diagonal(pc[k], 1.0)
            continue

        for i in range(n_channels):
            pc[k, i, i] = 1.0
            for j in range(i + 1, n_channels):
                denom = float(np.real(prec[i, i]) * np.real(prec[j, j]))
                if not np.isfinite(denom) or denom <= 1e-15:
                    val = 0.0
                else:
                    brut = float(abs(prec[i, j]) ** 2) / denom
                    val = float(np.clip(brut, 0.0, 1.0)) if np.isfinite(brut) else 0.0
                pc[k, i, j] = val
                pc[k, j, i] = val
    return pc


def estimer_var_securise(
    data: np.ndarray,
    maxlags: int = 15,
    ridge: float = 1e-6,
    tol_std: float = 1e-12,
    tol_cond: float = 1e10,
    tol_eig: float = 1e-12,
    min_obs_par_param: int = 3,
) -> dict:
    """Estime un modèle VAR avec contrôles de variance, rang, stabilité et AIC sur fenêtre commune."""
    maxlags_val = _valider_entier_min(maxlags, "maxlags", 1)
    ridge_val = _valider_reel_positif(ridge, "ridge", strict=False)
    tol_std_val = _valider_reel_positif(tol_std, "tol_std", strict=True)
    tol_cond_val = _valider_reel_positif(tol_cond, "tol_cond", strict=True)
    tol_eig_val = _valider_reel_positif(tol_eig, "tol_eig", strict=True)
    min_opp_val = _valider_entier_min(min_obs_par_param, "min_obs_par_param", 1)

    if tol_cond_val <= 1.0:
        raise ValueError("tol_cond doit être strictement supérieur à 1.")

    raw = np.asarray(data)
    if np.iscomplexobj(raw):
        return {"statut": "ECHEC", "raison": "DONNEES_COMPLEXES"}
    try:
        arr = np.asarray(raw, dtype=float)
    except (TypeError, ValueError):
        return {"statut": "ECHEC", "raison": "DONNEES_NON_NUMERIQUES"}

    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
        return {"statut": "ECHEC", "raison": "FORME_INVALIDE"}
    if not np.all(np.isfinite(arr)):
        return {"statut": "ECHEC", "raison": "VALEURS_NON_FINIES"}

    nobs, nvar = arr.shape
    means = np.mean(arr, axis=0)
    stds = np.std(arr, axis=0)
    seuils_std = tol_std_val * np.maximum(1.0, np.abs(means))
    indices_constants = np.where(stds <= seuils_std)[0].tolist()
    if indices_constants:
        return {
            "statut": "ECHEC",
            "raison": "SERIE_CONSTANTE",
            "indices_constants": indices_constants,
        }

    # Standardisation interne pour équilibrer la régularisation et les tests de conditionnement
    z = (arr - means) / stds
    if nobs <= nvar:
        return {"statut": "ECHEC", "raison": "SERIE_TROP_COURTE"}

    sv_z = np.linalg.svd(z, compute_uv=False)
    if sv_z.size == 0 or sv_z[-1] <= 0.0 or (sv_z[0] / sv_z[-1]) > tol_cond_val:
        return {"statut": "ECHEC", "raison": "SERIES_SINGULIERES_OU_COLINEAIRES"}

    # Plus grand ordre p garantissant un ratio observations / paramètres suffisant
    p_max = 0
    for p in range(1, min(maxlags_val, nobs - 1) + 1):
        n_params_par_eq = p * nvar + 1  # inclut la constante
        if (nobs - p) >= min_opp_val * n_params_par_eq:
            p_max = p
    if p_max == 0:
        return {
            "statut": "ECHEC",
            "raison": "SERIE_TROP_COURTE",
            "nobs": int(nobs),
            "nvar": int(nvar),
        }

    # Fenêtre commune pour comparer équitablement les AIC entre différents ordres p
    n_common = nobs - p_max
    y_mat = z[p_max:]
    col_const = np.ones((n_common, 1), dtype=float)
    eye = np.eye(nvar, dtype=float)

    best_aic = np.inf
    best_p = 0
    best_a_z = None
    best_sigma_z = None
    best_max_mod = None
    best_cond_sigma = None
    raisons_rejet: set[str] = set()

    for p in range(1, p_max + 1):
        blocs_retard = [z[p_max - k - 1 : nobs - k - 1] for k in range(p)]
        x_lag = np.hstack(blocs_retard + [col_const])

        try:
            sv_x = np.linalg.svd(x_lag, compute_uv=False)
        except np.linalg.LinAlgError:
            raisons_rejet.add("MATRICE_REGRESSION_SINGULIERE")
            continue

        if sv_x.size == 0 or sv_x[-1] <= tol_eig_val or (sv_x[0] / sv_x[-1]) > tol_cond_val:
            raisons_rejet.add("MATRICE_REGRESSION_SINGULIERE")
            continue

        try:
            beta = np.linalg.lstsq(x_lag, y_mat, rcond=None)[0]
        except np.linalg.LinAlgError:
            raisons_rejet.add("ECHEC_MOINDRES_CARRES")
            continue

        if not np.all(np.isfinite(beta)):
            raisons_rejet.add("COEFFICIENTS_NON_FINIS")
            continue

        resid = y_mat - x_lag @ beta
        if not np.all(np.isfinite(resid)):
            raisons_rejet.add("RESIDUS_NON_FINIS")
            continue

        resid_c = resid - np.mean(resid, axis=0)
        sigma = (resid_c.T @ resid_c) / float(n_common)
        sigma = 0.5 * (sigma + sigma.T)
        if not np.all(np.isfinite(sigma)):
            raisons_rejet.add("RESIDUS_NON_FINIS")
            continue

        eig_sigma = np.linalg.eigvalsh(sigma)
        if not np.all(np.isfinite(eig_sigma)) or eig_sigma[-1] <= tol_eig_val:
            raisons_rejet.add("RESIDUS_SINGULIERS")
            continue
        if eig_sigma[0] <= 0.0 or (eig_sigma[-1] / eig_sigma[0]) > tol_cond_val:
            raisons_rejet.add("COVARIANCE_RESIDUS_SINGULIERE")
            continue

        sigma_reg = sigma + ridge_val * eye
        sigma_reg = 0.5 * (sigma_reg + sigma_reg.T)
        sign, logdet = np.linalg.slogdet(sigma_reg)
        if sign <= 0 or not np.isfinite(logdet):
            raisons_rejet.add("COVARIANCE_NON_DEFINIE_POSITIVE")
            continue

        beta_lag = beta[: p * nvar, :]
        a_z = np.stack([beta_lag[k * nvar : (k + 1) * nvar].T for k in range(p)], axis=0)

        # Vérification de stationnarité via les valeurs propres de la matrice compagnon
        comp = np.zeros((nvar * p, nvar * p), dtype=float)
        comp[:nvar, :] = np.hstack([a_z[k] for k in range(p)])
        if p > 1:
            comp[nvar:, : nvar * (p - 1)] = np.eye(nvar * (p - 1), dtype=float)
        try:
            eig_comp = np.linalg.eigvals(comp)
        except np.linalg.LinAlgError:
            raisons_rejet.add("ECHEC_TEST_STABILITE")
            continue

        max_mod = float(np.max(np.abs(eig_comp)))
        if not np.isfinite(max_mod) or max_mod >= 1.0 - 1e-6:
            raisons_rejet.add("VAR_INSTABLE")
            continue

        aic = float(n_common * logdet + 2.0 * (p * (nvar ** 2) + nvar))
        if np.isfinite(aic) and aic < best_aic:
            best_aic = aic
            best_p = p
            best_a_z = a_z
            best_sigma_z = sigma_reg
            best_max_mod = max_mod
            best_cond_sigma = float(eig_sigma[-1] / eig_sigma[0])

    if best_a_z is None or best_sigma_z is None:
        raison = ", ".join(sorted(raisons_rejet)) if raisons_rejet else "AUCUN_MODELE_VAR_VALIDE"
        return {"statut": "ECHEC", "raison": raison}

    # Remise à l'échelle dans les unités d'entrée
    a_orig = np.stack(
        [(stds[:, None] * best_a_z[k]) / stds[None, :] for k in range(best_p)],
        axis=0,
    )
    sigma_orig = best_sigma_z * np.outer(stds, stds)

    return {
        "statut": "OK",
        "a_mats": a_orig,
        "sigma": sigma_orig,
        "order": int(best_p),
        "aic": float(best_aic),
        "n_eff": int(n_common),
        "max_module_racine": float(best_max_mod),
        "cond_sigma": float(best_cond_sigma),
    }


def _estimate_var(data: np.ndarray, maxlags: int = 15, ridge: float = 1e-6):
    res = estimer_var_securise(data, maxlags=maxlags, ridge=ridge)
    if res["statut"] != "OK":
        return None, None, 0
    return res["a_mats"], res["sigma"], res["order"]


def calculer_granger_spectral_securise(
    a_mats: np.ndarray,
    sigma: np.ndarray,
    fs: float,
    nfft: int = 256,
    tol_cond: float = 1e10,
    tol_eig: float = 1e-12,
) -> dict:
    """Calcule la dépendance spectrale conditionnelle entre les canaux 0 et 1 sachant 2, avec garde-fous."""
    fs_val = _valider_reel_positif(fs, "fs", strict=True)
    nfft_val = _valider_entier_min(nfft, "nfft", 2)

    a_arr = np.asarray(a_mats, dtype=float)
    sigma_arr = np.asarray(sigma, dtype=float)
    if a_arr.ndim != 3 or a_arr.shape[0] < 1 or a_arr.shape[1:] != (3, 3):
        return {"statut": "ECHEC", "raison": "DIMENSIONS_VAR_INVALIDES"}
    if sigma_arr.shape != (3, 3):
        return {"statut": "ECHEC", "raison": "DIMENSIONS_SIGMA_INVALIDES"}
    if not np.all(np.isfinite(a_arr)) or not np.all(np.isfinite(sigma_arr)):
        return {"statut": "ECHEC", "raison": "PARAMETRES_VAR_NON_FINIS"}

    sigma_sym = 0.5 * (sigma_arr + sigma_arr.T)
    eig_sig = np.linalg.eigvalsh(sigma_sym)
    if (
        not np.all(np.isfinite(eig_sig))
        or eig_sig[-1] <= tol_eig
        or eig_sig[0] <= 0.0
        or (eig_sig[-1] / eig_sig[0]) > tol_cond
    ):
        return {"statut": "ECHEC", "raison": "COVARIANCE_RESIDUS_SINGULIERE"}

    order = a_arr.shape[0]
    freqs_g = np.fft.rfftfreq(nfft_val, d=1.0 / fs_val)
    f_xy = np.zeros(len(freqs_g), dtype=float)
    f_yx = np.zeros(len(freqs_g), dtype=float)
    eye = np.eye(3, dtype=complex)

    for idx, freq in enumerate(freqs_g):
        h_inv = eye.copy()
        omega = 2.0 * np.pi * freq / fs_val
        for lag in range(order):
            h_inv -= a_arr[lag] * np.exp(-1j * omega * (lag + 1))

        if not np.all(np.isfinite(h_inv)):
            return {"statut": "ECHEC", "raison": "MATRICE_TRANSFERT_NON_FINIE"}

        try:
            sv_h = np.linalg.svd(h_inv, compute_uv=False)
        except np.linalg.LinAlgError:
            return {"statut": "ECHEC", "raison": "MATRICE_TRANSFERT_SINGULIERE"}

        if sv_h.size == 0 or sv_h[-1] <= tol_eig or (sv_h[0] / sv_h[-1]) > tol_cond:
            return {"statut": "ECHEC", "raison": "MATRICE_TRANSFERT_SINGULIERE"}

        try:
            h_mat = np.linalg.solve(h_inv, eye)
        except np.linalg.LinAlgError:
            return {"statut": "ECHEC", "raison": "MATRICE_TRANSFERT_SINGULIERE"}

        sk = h_mat @ sigma_sym @ h_mat.conj().T
        sk = 0.5 * (sk + sk.conj().T)
        if not np.all(np.isfinite(sk)):
            return {"statut": "ECHEC", "raison": "SPECTRE_VAR_NON_FINI"}

        eig_sk = np.linalg.eigvalsh(sk)
        if (
            not np.all(np.isfinite(eig_sk))
            or eig_sk[-1] <= tol_eig
            or eig_sk[0] <= 0.0
            or (eig_sk[-1] / eig_sk[0]) > tol_cond
        ):
            return {"statut": "ECHEC", "raison": "SPECTRE_VAR_SINGULIER"}

        sxx = float(sk[0, 0].real)
        syy = float(sk[1, 1].real)
        szz = float(sk[2, 2].real)
        seuil_diag = max(tol_eig, 1e-12 * float(eig_sk[-1]))
        if min(sxx, syy, szz) <= seuil_diag:
            return {"statut": "ECHEC", "raison": "SPECTRE_VAR_DEGENERE"}

        sxy = sk[0, 1]
        sxz = sk[0, 2]
        syz = sk[1, 2]

        syy_z = syy - (abs(syz) ** 2) / szz
        sxx_z = sxx - (abs(sxz) ** 2) / szz
        if syy_z <= 1e-12 * syy or sxx_z <= 1e-12 * sxx:
            return {"statut": "ECHEC", "raison": "CONDITIONNEMENT_SINGULIER"}

        sxy_z = sxy - sxz * np.conj(syz) / szz
        syy_xz = syy_z - (abs(sxy_z) ** 2) / sxx_z
        sxx_yz = sxx_z - (abs(sxy_z) ** 2) / syy_z
        if syy_xz <= 1e-12 * syy_z or sxx_yz <= 1e-12 * sxx_z:
            return {"statut": "ECHEC", "raison": "CONDITIONNEMENT_SINGULIER"}

        ratio_xy = syy_z / syy_xz
        ratio_yx = sxx_z / sxx_yz
        if (
            not np.isfinite(ratio_xy)
            or not np.isfinite(ratio_yx)
            or ratio_xy <= 0.0
            or ratio_yx <= 0.0
        ):
            return {"statut": "ECHEC", "raison": "RESULTAT_NON_FINI"}

        f_xy[idx] = max(0.0, math.log(ratio_xy))
        f_yx[idx] = max(0.0, math.log(ratio_yx))

    if not np.all(np.isfinite(f_xy)) or not np.all(np.isfinite(f_yx)):
        return {"statut": "ECHEC", "raison": "RESULTAT_NON_FINI"}

    return {
        "statut": "OK",
        "var_order": int(order),
        "F_xy_max": float(np.max(f_xy)),
        "F_yx_max": float(np.max(f_yx)),
        "note_methode": (
            "Formule symétrique de dépendance conditionnelle totale (F_xy == F_yx aux arrondis près) ; "
            "ne mesure pas encore la causalité directionnelle de Geweke."
        ),
    }


def pipeline_diagnostic_global(
    x_data: np.ndarray,
    fs: float = 1.0,
    maxlags: int = 10,
    nfft: int = 256,
    noms_canaux: list[str] | None = None,
    tol_std: float = 1e-12,
) -> dict:
    fs_val = _valider_reel_positif(fs, "fs", strict=True)
    maxlags_val = _valider_entier_min(maxlags, "maxlags", 1)
    nfft_val = _valider_entier_min(nfft, "nfft", 2)
    tol_std_val = _valider_reel_positif(tol_std, "tol_std", strict=True)
    arr = _valider_matrice_series(x_data, min_canaux=1, min_echantillons=8, nom="x_data")

    n_channels, _ = arr.shape
    if noms_canaux is None:
        noms = [f"C{i}" for i in range(n_channels)]
    else:
        if len(noms_canaux) != n_channels:
            raise ValueError(
                f"noms_canaux ({len(noms_canaux)}) ne correspond pas au nombre de canaux ({n_channels})."
            )
        noms = list(noms_canaux)

    means = np.mean(arr, axis=1)
    stds = np.std(arr, axis=1)
    seuils_std = tol_std_val * np.maximum(1.0, np.abs(means))
    idx_actifs = [i for i in range(n_channels) if stds[i] > seuils_std[i]]
    noms_actifs = [noms[i] for i in idx_actifs]
    noms_constants = [noms[i] for i in range(n_channels) if i not in idx_actifs]

    if len(idx_actifs) < 2:
        return {
            "statut": "CANAUX_ACTIFS_INSUFFISANTS",
            "n_channels": int(n_channels),
            "canaux_actifs": noms_actifs,
            "canaux_constants": noms_constants,
            "f_max_hz": 0.0,
            "partial_coherence_shape": [],
            "granger_summary": {
                "statut": "NON_CALCULE",
                "raison": "MOINS_DE_DEUX_CANAUX_ACTIFS",
                "canaux_utilises": [],
            },
        }

    # Normalisation z-score sur les canaux actifs pour harmoniser la régularisation
    x_norm = (arr[idx_actifs] - means[idx_actifs, None]) / stds[idx_actifs, None]
    freqs, spec = estimer_matrice_spectrale(x_norm, fs=fs_val)
    pc = calculer_coherence_partielle_matrice(spec)

    if len(idx_actifs) < 3:
        granger_res: dict = {
            "statut": "NON_CALCULE",
            "raison": "MOINS_DE_TROIS_CANAUX_ACTIFS",
            "canaux_utilises": [],
        }
    else:
        noms_g = noms_actifs[:3]
        data_g = x_norm[:3].T
        var_res = estimer_var_securise(data_g, maxlags=maxlags_val)
        if var_res["statut"] != "OK":
            granger_res = {
                "statut": "NON_CALCULE",
                "raison": var_res["raison"],
                "canaux_utilises": noms_g,
            }
        else:
            g_res = calculer_granger_spectral_securise(
                var_res["a_mats"],
                var_res["sigma"],
                fs=fs_val,
                nfft=nfft_val,
            )
            granger_res = {
                **g_res,
                "canaux_utilises": noms_g,
                "aic": var_res["aic"],
                "n_eff_var": var_res["n_eff"],
                "max_module_racine": var_res["max_module_racine"],
                "cond_sigma": var_res["cond_sigma"],
            }

    return {
        "statut": "OK",
        "n_channels": int(n_channels),
        "canaux_actifs": noms_actifs,
        "canaux_constants": noms_constants,
        "fs_hz": float(fs_val),
        "f_max_hz": float(freqs[-1]) if len(freqs) else 0.0,
        "partial_coherence_shape": list(pc.shape),
        "granger_summary": granger_res,
    }


def executer_sur_csv_rsqaq(csv_path: str | Path, fs: float = 1.0 / 3600.0) -> dict:
    try:
        fs_val = _valider_reel_positif(fs, "fs", strict=True)
    except ValueError as exc:
        return {
            "statut": "FS_INVALIDE",
            "fichier": str(csv_path),
            "raison": str(exc),
            "colonnes_presentes": [],
            "colonnes_manquantes": COLONNES_CIBLES,
        }

    path = Path(csv_path)
    if not path.is_file():
        return {
            "statut": "ABSENT",
            "fichier": str(path),
            "colonnes_presentes": [],
            "colonnes_manquantes": COLONNES_CIBLES,
        }

    try:
        df = pd.read_csv(path, low_memory=False)
    except Exception as exc:
        return {
            "statut": "ERREUR_LECTURE_CSV",
            "fichier": str(path),
            "raison": str(exc),
            "colonnes_presentes": [],
            "colonnes_manquantes": COLONNES_CIBLES,
        }

    presentes = [c for c in COLONNES_CIBLES if c in df.columns]
    manquantes = [c for c in COLONNES_CIBLES if c not in df.columns]

    if len(presentes) < 2:
        return {
            "statut": "INSUFFISANT_POUR_SPECTRE",
            "fichier": str(path),
            "lignes": int(len(df)),
            "colonnes_presentes": presentes,
            "colonnes_manquantes": manquantes,
        }

    num_brut = df[presentes].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    lignes_brutes = int(len(num_brut))
    num = num_brut.dropna()
    lignes_valides = int(len(num))
    lignes_supprimees = lignes_brutes - lignes_valides

    avertissements: list[str] = []
    if lignes_supprimees > 0:
        avertissements.append(
            f"{lignes_supprimees} ligne(s) supprimée(s) pour valeurs manquantes ou non finies : "
            "l'espacement temporel peut ne plus correspondre exactement à fs."
        )

    if lignes_valides < 32:
        return {
            "statut": "DONNEES_TROP_COURTES",
            "fichier": str(path),
            "lignes_brutes": lignes_brutes,
            "lignes_valides": lignes_valides,
            "colonnes_presentes": presentes,
            "colonnes_manquantes": manquantes,
            "avertissements": avertissements,
        }

    try:
        diag = pipeline_diagnostic_global(
            num.to_numpy().T,
            fs=fs_val,
            noms_canaux=presentes,
        )
    except ValueError as exc:
        return {
            "statut": "DONNEES_INVALIDES",
            "fichier": str(path),
            "raison": str(exc),
            "lignes_brutes": lignes_brutes,
            "lignes_valides": lignes_valides,
            "colonnes_presentes": presentes,
            "colonnes_manquantes": manquantes,
            "avertissements": avertissements,
        }

    return {
        "statut": diag["statut"],
        "fichier": str(path),
        "lignes_brutes": lignes_brutes,
        "lignes_valides": lignes_valides,
        "colonnes_presentes": presentes,
        "colonnes_manquantes": manquantes,
        "avertissements": avertissements,
        "diagnostic": diag,
    }
