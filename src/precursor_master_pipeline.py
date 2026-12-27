#!/usr/bin/env python3
"""Pipeline spectral multicanal (V3) avec alignement tabulaire et rapport de colonnes."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal

COLONNES_CIBLES = ["O3", "NO2", "NO", "PM2.5-T640", "PM2.5-BAM", "CO", "BC_880nm"]


def estimer_matrice_spectrale(
    x_mat: np.ndarray,
    fs: float,
    nperseg: int = 256,
    noverlap: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    n_channels, n_samples = x_mat.shape
    seg = min(nperseg, max(8, n_samples // 2))
    ov = min(noverlap, seg // 2)

    freqs, _ = signal.csd(x_mat[0], x_mat[0], fs=fs, nperseg=seg, noverlap=ov, window="hann")
    spec = np.zeros((len(freqs), n_channels, n_channels), dtype=complex)
    for i in range(n_channels):
        for j in range(n_channels):
            _, s_ij = signal.csd(x_mat[i], x_mat[j], fs=fs, nperseg=seg, noverlap=ov, window="hann")
            spec[:, i, j] = s_ij
    return freqs, spec


def calculer_coherence_partielle_matrice(spec: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    n_freqs, n_channels, _ = spec.shape
    pc = np.zeros((n_freqs, n_channels, n_channels), dtype=float)
    eye = eps * np.eye(n_channels, dtype=complex)

    for k in range(n_freqs):
        prec = np.linalg.pinv(spec[k] + eye)
        for i in range(n_channels):
            for j in range(n_channels):
                if i == j:
                    pc[k, i, j] = 1.0
                else:
                    denom = float(np.real(prec[i, i] * prec[j, j]))
                    pc[k, i, j] = 0.0 if abs(denom) < 1e-15 else float(np.clip(abs(prec[i, j]) ** 2 / denom, 0.0, 1.0))
    return pc


def _estimate_var(data: np.ndarray, maxlags: int = 15, ridge: float = 1e-6):
    nobs, nvar = data.shape
    best_aic = np.inf
    best_p = 1
    best_a = None
    best_sigma = None

    for p in range(1, min(maxlags, max(1, nobs // 4)) + 1):
        y_mat = data[p:]
        x_lag = np.hstack([data[p - k - 1 : nobs - k - 1] for k in range(p)])
        beta = np.linalg.lstsq(x_lag, y_mat, rcond=None)[0]
        resid = y_mat - x_lag @ beta
        sigma = np.cov(resid.T) + ridge * np.eye(nvar)
        sign, logdet = np.linalg.slogdet(sigma)
        if sign <= 0:
            continue
        aic = y_mat.shape[0] * logdet + 2 * p * (nvar ** 2)
        if aic < best_aic:
            best_aic = aic
            best_p = p
            best_a = np.stack([beta[k * nvar : (k + 1) * nvar].T for k in range(p)], axis=0)
            best_sigma = sigma

    return best_a, best_sigma, best_p


def pipeline_diagnostic_global(
    x_data: np.ndarray,
    fs: float = 1.0,
    maxlags: int = 10,
    nfft: int = 256,
) -> dict:
    n_channels, _ = x_data.shape
    freqs, spec = estimer_matrice_spectrale(x_data, fs=fs)
    pc = calculer_coherence_partielle_matrice(spec)

    granger_res: dict[str, float | int] = {}
    if n_channels >= 3:
        data_g = x_data[:3].T.astype(float)
        data_g = data_g - data_g.mean(axis=0)
        a_mats, sigma, order = _estimate_var(data_g, maxlags=maxlags)
        if a_mats is not None and sigma is not None:
            freqs_g = np.fft.rfftfreq(nfft, d=1.0 / fs)
            f_xy = np.zeros(len(freqs_g))
            f_yx = np.zeros(len(freqs_g))
            eye = np.eye(3, dtype=complex)
            eps = 1e-12

            for idx, freq in enumerate(freqs_g):
                h_inv = eye.copy()
                omega = 2.0 * np.pi * freq / fs
                for lag in range(order):
                    h_inv -= a_mats[lag] * np.exp(-1j * omega * (lag + 1))
                h_mat = np.linalg.pinv(h_inv)
                sk = h_mat @ sigma @ h_mat.conj().T

                sxx = float(sk[0, 0].real) + eps
                syy = float(sk[1, 1].real) + eps
                szz = float(sk[2, 2].real) + eps
                sxy = sk[0, 1]
                sxz = sk[0, 2]
                syz = sk[1, 2]

                syy_z = syy - (abs(syz) ** 2) / szz
                sxx_z = sxx - (abs(sxz) ** 2) / szz
                sxy_z = sxy - sxz * np.conj(syz) / szz
                syy_xz = syy_z - (abs(sxy_z) ** 2) / (sxx_z + eps)
                sxx_yz = sxx_z - (abs(sxy_z) ** 2) / (syy_z + eps)

                f_xy[idx] = max(0.0, math.log(max(syy_z / max(syy_xz, eps), eps)))
                f_yx[idx] = max(0.0, math.log(max(sxx_z / max(sxx_yz, eps), eps)))

            granger_res = {
                "var_order": int(order),
                "F_xy_max": float(np.max(f_xy)),
                "F_yx_max": float(np.max(f_yx)),
            }

    return {
        "n_channels": int(n_channels),
        "f_max_hz": float(freqs[-1]) if len(freqs) else 0.0,
        "partial_coherence_shape": list(pc.shape),
        "granger_summary": granger_res,
    }


def executer_sur_csv_rsqaq(csv_path: str | Path, fs: float = 1.0 / 3600.0) -> dict:
    path = Path(csv_path)
    if not path.exists():
        return {"statut": "ABSENT", "fichier": str(path), "colonnes_presentes": [], "colonnes_manquantes": COLONNES_CIBLES}

    df = pd.read_csv(path, low_memory=False)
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

    num = df[presentes].apply(pd.to_numeric, errors="coerce").dropna()
    if len(num) < 32:
        return {
            "statut": "DONNEES_TROP_COURTES",
            "fichier": str(path),
            "lignes_valides": int(len(num)),
            "colonnes_presentes": presentes,
            "colonnes_manquantes": manquantes,
        }

    res = pipeline_diagnostic_global(num.to_numpy().T, fs=fs)
    return {
        "statut": "OK",
        "fichier": str(path),
        "lignes_valides": int(len(num)),
        "colonnes_presentes": presentes,
        "colonnes_manquantes": manquantes,
        "diagnostic": res,
    }
