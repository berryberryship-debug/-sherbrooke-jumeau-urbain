#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
jumeau_sherbrooke.py
====================

Prototype numérique unifié d'un environnement urbain (Sherbrooke, QC) :
- Stratification thermique verticale (proxy theta, fréquence N2) ;
- Approximation électrohydrodynamique (EHD) 1D couplée au vent longitudinal ;
- Transport advectif-diffusif de deux populations ioniques (légers / lourds) ;
- Transport, déposition et photochimie simplifiée de polluants (NOx, PM2.5, O3) ;
- Densité de circulation pilotée par des débits indicatifs basés sur les axes MTMD
  avec normalisation horaire exacte ;
- Émission acoustique paramétrique indicative asservie au débit et aux camions ;
- Acoustique atmosphérique multi-fréquences (vitesse c(T), absorption ISO 9613-1,
  masse volumique thermodynamique rho(p, T)) ;
- Force volumique moyenne d'Eckart (x-z) et couplage axial 1D au vent urbain ;
- Réponse visqueuse locale indicative (non-résolue NS 2D) ;
- Décalage spatial par intercorrélation et auto-test numérique borné ;
- Exportation des variables (JSON strict, NPZ compressé) et visualisations.

MISES EN GARDE SCIENTIFIQUES ET LIMITES STRUCTURELLES
------------------------------------------------------
1. DONNÉES DE TRAFIC : Les valeurs de débit proviennent d'extractions indicatives
   et d'estimations d'axes urbains. Elles NE CONSTITUENT PAS une série temporelle
   légalement auditée ou certifiée par le MTMD. Les identifiants municipaux ou
   de campus (ex. URB-SHER, CAMPUS-BU) sont des descripteurs de scénario.
2. ÉMISSION ACOUSTIQUE : La modulation du spectre sonore en fonction du débit et
   du pourcentage de camions est une relation phénoménologique simplifiée
   (heuristique énergétique). Elle NE REMPLACE PAS un modèle de propagation
   réglementaire normé tel que CNOSSOS-EU ou NMPB-08.
3. ÉCHELLE SPATIALE : La grille verticale (dz = 10 m, H = 1000 m) modélise la
   colonne thermique synoptique. Elle ne résout pas la micro-aérodynamique
   urbaine au ras de la chaussée (sillages de véhicules, couche limite visqueuse).
4. COUPLAGE ECKART : La force axiale injectée dans le vent 1D est une moyenne
   verticale basse couche. Le fluide n'est pas encore résolu par Navier-Stokes 2D.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import correlate, correlation_lags


# ---------------------------------------------------------------------------
# Constantes physiques fondamentales (SI)
# ---------------------------------------------------------------------------

EPS0 = 8.8541878128e-12
G = 9.81
P_REF_SPL = 20.0e-6
R_AIR = 287.058
GAMMA_AIR = 1.40

logger = logging.getLogger("jumeau_sherbrooke")


# ---------------------------------------------------------------------------
# Structures de données & États
# ---------------------------------------------------------------------------

@dataclass
class EtatMeteorologique:
    humidite_relative: float = 0.78
    temperature_c: float = 22.5
    pression_pa: float = 101325.0
    champ_electrique_v_m: float = 130.0
    facteur_solaire: float = 0.75


@dataclass
class EtatMetabolique:
    densite_circulation: float = 0.65
    debit_horaire_veh_h: float = 2500.0
    temperature_asphalte_c: float = 34.0
    segment_trafic: str = "portland_king"
    djma_veh_j: float = 50000.0
    pct_camions: float = 6.3
    heure_locale: Optional[int] = None


@dataclass
class EtatPhenomenologique:
    indice_bien_etre: float = 0.0
    entropie_spatiale_shannon: float = 0.0
    decalage_precurseur_m: float = float("nan")
    indice_qualite_air: float = 0.0


@dataclass
class ParamIons:
    q0: float = 10.0
    alpha: float = 1.6e-6
    beta0: float = 5.0e-6
    Na0: float = 3.0e4
    k_leaf: float = 4.0e-4
    k_dep_heavy: float = 1.0e-3
    eta_can: float = 0.30
    f_can_max: float = 0.80
    H_ref: float = 500.0


@dataclass
class ParamPollution:
    e_nox: float = 0.12
    e_pm25: float = 0.035
    e_pm25_resuspension: float = 0.008
    k_dep_nox: float = 2.5e-4
    k_dep_pm25: float = 4.0e-4
    k_dep_o3: float = 1.8e-4
    k_photo: float = 1.5e-5
    nox0: float = 18.0
    pm25_0: float = 12.0
    o3_0: float = 35.0


@dataclass
class ParamAcoustiques:
    """
    Paramètres spectraux et géométriques de la source acoustique urbaine.
    Niveaux de base définis à distance_reference_m pour D_h = 1.0.
    """
    frequences_hz: Tuple[float, ...] = (
        125.0, 250.0, 500.0, 1000.0, 2000.0
    )
    niveaux_db_base: Tuple[float, ...] = (
        62.0, 68.0, 72.0, 76.0, 70.0
    )
    distance_reference_m: float = 1.0
    hauteur_source_m: float = 0.60
    largeur_faisceau_m: float = 3.5
    duree_s: float = 5.0
    dt_s: float = 0.01
    utiliser_profil_vertical: bool = True
    asservir_au_trafic: bool = True
    coupler_au_vent: bool = True


@dataclass
class ConfigGrille:
    nx: int = 256
    dx: float = 2.0
    nz: int = 100
    dz: float = 10.0
    seed: int = 42


# ---------------------------------------------------------------------------
# Répertoire indicatif des axes de circulation (Sherbrooke)
# ---------------------------------------------------------------------------

DONNEES_TRAFIC_REPERTOIRE_INDICATIF = {
    "source_primaire": (
        "Ministère des Transports et de la Mobilité durable (MTMD) / Données Québec"
    ),
    "avertissement": (
        "Valeurs indicatives compilées à des fins de modélisation phénoménologique. "
        "Les segments non provinciaux font l'objet d'estimations d'ingénierie urbaine "
        "et nécessitent une validation in situ."
    ),
    "reference_djma_max": 50000.0,
    "segments": [
        {
            "id": "portland_king",
            "statut_source": "calibre_donneesquebec_mtmd",
            "station_indicative": "112-0120-001",
            "route": "R-112 / Boul. de Portland",
            "debut": "Boulevard de Portland",
            "fin": "R-112, rue King Ouest",
            "djma": 50000.0,
            "djme": 54000.0,
            "djmh": 45000.0,
            "pct_camions": 6.3,
            "role": "axe_principal"
        },
        {
            "id": "a10_portland",
            "statut_source": "calibre_donneesquebec_mtmd",
            "station_indicative": "010-0142-010",
            "route": "Autoroute 10",
            "debut": "Échangeur A-10 / A-55",
            "fin": "Boulevard de Portland",
            "djma": 49000.0,
            "djme": 52000.0,
            "djmh": 45000.0,
            "pct_camions": 4.8,
            "role": "autoroute_acces"
        },
        {
            "id": "king_universite",
            "statut_source": "calibre_donneesquebec_mtmd",
            "station_indicative": "112-0124-002",
            "route": "R-112 (King Ouest)",
            "debut": "R-112 (rue King Ouest)",
            "fin": "Boulevard de l'Université",
            "djma": 47000.0,
            "djme": 51000.0,
            "djmh": 42000.0,
            "pct_camions": 6.6,
            "role": "axe_principal"
        },
        {
            "id": "a55_bourque",
            "statut_source": "calibre_donneesquebec_mtmd",
            "station_indicative": "055-0118-005",
            "route": "A-55 Sud",
            "debut": "A-55 Sud (J.-A.-Bombardier)",
            "fin": "R-112, boul. Bourque",
            "djma": 35000.0,
            "djme": 38000.0,
            "djmh": 31000.0,
            "pct_camions": 11.0,
            "role": "autoroute_acces"
        },
        {
            "id": "universite_price",
            "statut_source": "estimation_locale_a_valider",
            "station_indicative": "ESTIM-SHER-042",
            "route": "Boul. de l'Université",
            "debut": "Boulevard de l'Université",
            "fin": "Rue Price Ouest",
            "djma": 35000.0,
            "djme": 38000.0,
            "djmh": 31000.0,
            "pct_camions": 5.8,
            "role": "axe_principal"
        },
        {
            "id": "universite_stecatherine",
            "statut_source": "estimation_locale_a_valider",
            "station_indicative": "ESTIM-SHER-043",
            "route": "Boul. de l'Université / R-216",
            "debut": "Boulevard de l'Université",
            "fin": "R-216, chemin de Ste-Catherine",
            "djma": 32000.0,
            "djme": 35000.0,
            "djmh": 29000.0,
            "pct_camions": 5.8,
            "role": "axe_principal"
        },
        {
            "id": "sherbrooke_a10",
            "statut_source": "calibre_donneesquebec_mtmd",
            "station_indicative": "112-0110-001",
            "route": "R-112 (rue Sherbrooke)",
            "debut": "R-112, rue Sherbrooke",
            "fin": "A-10, des Cantons-de-l'Est",
            "djma": 17600.0,
            "djme": 19000.0,
            "djmh": 15800.0,
            "pct_camions": 4.2,
            "role": "artère_secondaire"
        },
        {
            "id": "12e_avenue",
            "statut_source": "estimation_locale_a_valider",
            "station_indicative": "ESTIM-SHER-012",
            "route": "12e Avenue Nord",
            "debut": "12e Avenue",
            "fin": "Montée du Comté",
            "djma": 11300.0,
            "djme": 12200.0,
            "djmh": 10100.0,
            "pct_camions": 3.4,
            "role": "artère_secondaire"
        },
        {
            "id": "wellington",
            "statut_source": "estimation_locale_a_valider",
            "station_indicative": "ESTIM-SHER-001",
            "route": "Rue Wellington Sud",
            "debut": "Rue Wellington",
            "fin": "Rue Saint-Marc",
            "djma": 9200.0,
            "djme": 9900.0,
            "djmh": 8300.0,
            "pct_camions": 2.5,
            "role": "artère_secondaire"
        },
        {
            "id": "bishop",
            "statut_source": "estimation_locale_a_valider",
            "station_indicative": "ESTIM-CAMPUS-BU",
            "route": "Rue College / St-Francis",
            "debut": "Entrée ouest Université Bishop's",
            "fin": "Pont rue St-Francis / Bishop's",
            "djma": 9700.0,
            "djme": 10500.0,
            "djmh": 8700.0,
            "pct_camions": 3.1,
            "role": "campus"
        }
    ],
    "profil_horaire_type": {
        "heures": {
            "0": 0.008, "1": 0.005, "2": 0.004, "3": 0.004,
            "4": 0.006, "5": 0.015, "6": 0.040, "7": 0.075,
            "8": 0.085, "9": 0.055, "10": 0.045, "11": 0.050,
            "12": 0.055, "13": 0.050, "14": 0.050, "15": 0.060,
            "16": 0.080, "17": 0.090, "18": 0.070, "19": 0.045,
            "20": 0.030, "21": 0.025, "22": 0.018, "23": 0.012
        }
    }
}


class DonneesTrafic:
    """
    Gestionnaire des données de trafic routier urbain.
    Normalisation horaire rigoureuse sur la somme exacte du profil journalier.
    """

    def __init__(self, chemin: Optional[Union[str, Path]] = None) -> None:
        charge = False

        if chemin is not None:
            p = Path(chemin)
            if p.is_file():
                try:
                    with open(p, encoding="utf-8") as f:
                        self.raw = json.load(f)
                    self.chemin = p
                    charge = True
                except Exception as e:
                    logger.warning("Erreur de lecture du fichier %s : %s", p, e)

        if not charge:
            candidats = [
                Path("data/sherbrooke_trafic_mtmd.json"),
                Path(__file__).resolve().parent / "data" / "sherbrooke_trafic_mtmd.json",
                Path("/home/workdir/artifacts/data/sherbrooke_trafic_mtmd.json"),
            ]

            for c in candidats:
                if c.is_file():
                    try:
                        with open(c, encoding="utf-8") as f:
                            self.raw = json.load(f)
                        self.chemin = c
                        charge = True
                        break
                    except Exception:
                        continue

        if not charge:
            self.raw = DONNEES_TRAFIC_REPERTOIRE_INDICATIF
            self.chemin = Path("embedded://repertoire_indicatif_sherbrooke.json")
            logger.info(
                "Données de trafic : répertoire indicatif embarqué (statut exploratoire)."
            )
        else:
            logger.info("Données de trafic chargées depuis : %s", self.chemin)

        self.segments = {s["id"]: s for s in self.raw["segments"]}
        self.djma_ref = float(self.raw.get("reference_djma_max", 50000.0))

        raw_profil = self.raw.get("profil_horaire_type", {}).get("heures", {})
        self.profil_horaire = {
            int(h): float(v) for h, v in raw_profil.items()
        }

        self.somme_profil = sum(self.profil_horaire.values())

        if self.somme_profil <= 0.0:
            raise ValueError(
                "La somme du profil horaire de trafic doit être strictement positive."
            )

    def liste_segments(self) -> List[str]:
        return list(self.segments.keys())

    def info_segment(self, segment_id: str) -> Dict[str, Any]:
        if segment_id not in self.segments:
            raise KeyError(
                f"Segment inconnu : '{segment_id}'. "
                f"Disponibles : {self.liste_segments()}"
            )
        return self.segments[segment_id]

    def debits_et_densite(
        self,
        segment_id: str = "portland_king",
        heure: Optional[int] = None,
        saison: str = "annuel",
    ) -> Tuple[float, float, float]:

        seg = self.info_segment(segment_id)

        if saison == "ete" and seg.get("djme"):
            debit_jour = float(seg["djme"])
        elif saison == "hiver" and seg.get("djmh"):
            debit_jour = float(seg["djmh"])
        else:
            debit_jour = float(seg["djma"])

        if heure is not None:
            h = int(heure) % 24
            facteur_brut = self.profil_horaire.get(h, 1.0 / 24.0)
            facteur_normalise = facteur_brut / self.somme_profil
            debit_horaire = debit_jour * facteur_normalise
            debit_pointe_ref = self.djma_ref / 12.0
            densite = debit_horaire / debit_pointe_ref
        else:
            debit_horaire = debit_jour / 24.0
            densite = debit_jour / self.djma_ref

        densite_norm = float(np.clip(densite, 0.0, 1.0))
        return debit_horaire, debit_jour, densite_norm

    def densite_normalisee(
        self,
        segment_id: str = "portland_king",
        heure: Optional[int] = None,
        saison: str = "annuel",
    ) -> float:
        _, _, d = self.debits_et_densite(segment_id, heure, saison)
        return d

    def resume_repertoire(self) -> str:
        lignes = [
            f"{'ID':<22} {'DJMA':>6} {'%CAM':>5} {'STATUT SOURCE':<32} RÔLE",
            "-" * 85,
        ]

        for sid, s in self.segments.items():
            dj = s.get("djma", 0.0)
            cam = s.get("pct_camions", 0.0) or 0.0
            stat = s.get("statut_source", "inconnu")[:32]
            rol = s.get("role", "")
            lignes.append(
                f"{sid:<22} {dj:>6.0f} {cam:>5.1f} {stat:<32} {rol}"
            )

        return "\n".join(lignes)


# ---------------------------------------------------------------------------
# Utilitaires mathématiques et sérialisation
# ---------------------------------------------------------------------------

def sigmoide(
    x: Union[np.ndarray, float],
    x0: float,
    w: float
) -> np.ndarray:

    if w <= 0:
        raise ValueError(
            "La largeur de sigmoïde w doit être strictement positive."
        )

    x_arr = np.asarray(x, dtype=float)
    y = np.clip(-(x_arr - x0) / w, -700.0, 700.0)
    return 1.0 / (1.0 + np.exp(y))


def _json_safe(valeur: Any) -> Any:
    if isinstance(valeur, (float, np.floating)):
        return None if not np.isfinite(valeur) else float(valeur)

    if isinstance(valeur, (int, np.integer)):
        return int(valeur)

    if isinstance(valeur, dict):
        return {k: _json_safe(v) for k, v in valeur.items()}

    if isinstance(valeur, (list, tuple, np.ndarray)):
        return [_json_safe(v) for v in valeur]

    return valeur


# ---------------------------------------------------------------------------
# Classe Principale : Jumeau Urbain de Sherbrooke
# ---------------------------------------------------------------------------

class JumeauUrbainSherbrooke:

    def __init__(
        self,
        config: Optional[ConfigGrille] = None,
        meteo: Optional[EtatMeteorologique] = None,
        metabolisme: Optional[EtatMetabolique] = None,
        ions: Optional[ParamIons] = None,
        pollution: Optional[ParamPollution] = None,
        acoustique: Optional[ParamAcoustiques] = None,
    ) -> None:

        cfg = config or ConfigGrille()

        if cfg.nx < 3:
            raise ValueError("nx doit être supérieur ou égal à 3.")
        if cfg.nz < 2:
            raise ValueError("nz doit être supérieur ou égal à 2.")
        if cfg.dx <= 0 or cfg.dz <= 0:
            raise ValueError("dx et dz doivent être strictement positifs.")

        self.nx = int(cfg.nx)
        self.dx = float(cfg.dx)
        self.nz = int(cfg.nz)
        self.dz = float(cfg.dz)

        self.x = np.arange(self.nx, dtype=float) * self.dx
        self.z = (np.arange(self.nz, dtype=float) + 0.5) * self.dz

        self.rng = np.random.default_rng(cfg.seed)
        self.timestamp = time.time()

        self.meteo = meteo or EtatMeteorologique()
        self.metabolisme = metabolisme or EtatMetabolique()
        self.phenom = EtatPhenomenologique()
        self.ions = ions or ParamIons()
        self.pollution = pollution or ParamPollution()
        self.acoustique = acoustique or ParamAcoustiques()

        self._valider_parametres_acoustiques()

        # Masse volumique initiale calculée depuis l'état météorologique.
        T_abs = self.meteo.temperature_c + 273.15
        if T_abs <= 0.0 or self.meteo.pression_pa <= 0.0:
            raise ValueError(
                "Pression et température absolue doivent être positives."
            )

        self.rho_acoustique = float(
            self.meteo.pression_pa / (R_AIR * T_abs)
        )
        self.c_son = float(np.sqrt(GAMMA_AIR * R_AIR * T_abs))

        # Géométrie & couvert végétal (canopée)
        self.topographie = 15.0 * sigmoide(self.x, 250.0, 40.0)
        self.f_can = self.ions.f_can_max * sigmoide(self.x, 250.0, 10.0)

        # Aérodynamique & électrohydrodynamique (1D longitudinal)
        self.u_vent = np.full(self.nx, 1.5, dtype=float)
        self.f_e = np.zeros(self.nx, dtype=float)
        self.f_relax = np.zeros(self.nx, dtype=float)
        self.rho_c = np.zeros(self.nx, dtype=float)
        self.E = np.zeros(self.nx, dtype=float)
        self.f_totale = np.zeros(self.nx, dtype=float)

        # Stabilité thermique atmosphérique
        self.N2 = 0.0
        self.H_mix = 500.0
        self.theta = np.full(self.nz, 295.0, dtype=float)

        # Transport ionique (cm-3)
        self.n_light = np.full(self.nx, 60.0, dtype=float)
        self.n_heavy = np.full(self.nx, 5000.0, dtype=float)

        # Polluants atmosphériques (µg/m3)
        self.nox = np.full(self.nx, self.pollution.nox0, dtype=float)
        self.pm25 = np.full(self.nx, self.pollution.pm25_0, dtype=float)
        self.o3 = np.full(self.nx, self.pollution.o3_0, dtype=float)

        # Domaines acoustiques 2D (x-z)
        shape_xz = (self.nz, self.nx)

        self.alpha_acoustique = np.zeros(
            len(self.acoustique.frequences_hz),
            dtype=float
        )
        self.alpha_acoustique_db_m = np.zeros_like(
            self.alpha_acoustique
        )

        self.intensite_acoustique = np.zeros(shape_xz, dtype=float)
        self.p_ac_rms = np.zeros(shape_xz, dtype=float)
        self.f_eckart_x = np.zeros(shape_xz, dtype=float)
        self.f_eckart_z = np.zeros(shape_xz, dtype=float)
        self.f_eckart_norme = np.zeros(shape_xz, dtype=float)
        self.u_eckart_x = np.zeros(shape_xz, dtype=float)
        self.u_eckart_z = np.zeros(shape_xz, dtype=float)

        self.diagnostics_acoustiques: Dict[str, Any] = {}

    def _valider_parametres_acoustiques(self) -> None:
        frequences = np.asarray(
            self.acoustique.frequences_hz,
            dtype=float
        )
        niveaux = np.asarray(
            self.acoustique.niveaux_db_base,
            dtype=float
        )

        if frequences.ndim != 1 or frequences.size == 0:
            raise ValueError(
                "La liste des fréquences acoustiques doit être non vide."
            )

        if niveaux.ndim != 1 or len(niveaux) != len(frequences):
            raise ValueError(
                "Les niveaux acoustiques doivent correspondre aux fréquences."
            )

        if np.any(~np.isfinite(frequences)) or np.any(frequences <= 0.0):
            raise ValueError(
                "Toutes les fréquences acoustiques doivent être positives et finies."
            )

        if np.any(~np.isfinite(niveaux)):
            raise ValueError(
                "Les niveaux acoustiques doivent être finis."
            )

        if self.acoustique.distance_reference_m <= 0.0:
            raise ValueError(
                "La distance de référence acoustique doit être positive."
            )

        if self.acoustique.largeur_faisceau_m <= 0.0:
            raise ValueError(
                "La largeur du faisceau acoustique doit être positive."
            )

        if self.acoustique.dt_s <= 0.0:
            raise ValueError(
                "Le pas temporel acoustique doit être strictement positif."
            )

        if self.acoustique.duree_s < 0.0:
            raise ValueError(
                "La durée acoustique ne peut pas être négative."
            )

    # ------------------------------------------------------------------
    # PERMITTIVITÉ
    # ------------------------------------------------------------------

    def permittivite_relative(
        self,
        rH: Union[np.ndarray, float]
    ) -> np.ndarray:

        rH_arr = np.asarray(rH, dtype=float)

        return (
            1.00059
            + 1.0e-4 * rH_arr
            + 2.0e-5 * self.metabolisme.densite_circulation
        )

    # ------------------------------------------------------------------
    # STABILITÉ THERMIQUE VERTICALE
    # ------------------------------------------------------------------

    def actualiser_stabilite(self, gamma_env: float = 0.0) -> None:

        gamma_env = float(gamma_env)
        T0 = self.meteo.temperature_c + 273.15

        if not np.isfinite(gamma_env):
            raise ValueError("gamma_env doit être fini.")

        if T0 <= 0.0:
            raise ValueError(
                "La température absolue doit être strictement positive."
            )

        dT = max(
            self.metabolisme.temperature_asphalte_c
            - self.meteo.temperature_c,
            0.0
        )

        self.H_mix = float(
            np.clip(150.0 + 40.0 * dT, 100.0, 1000.0)
        )

        hauteur_sup = np.maximum(self.z - self.H_mix, 0.0)
        theta = T0 + gamma_env * hauteur_sup

        if np.any(theta <= 0.0):
            raise ValueError(
                "Le profil thermique produit une température non physique."
            )

        dtheta_dz = np.gradient(theta, self.dz)
        masque_stable = self.z >= self.H_mix

        if np.any(masque_stable):
            self.N2 = float(
                np.mean(
                    (G / T0) * dtheta_dz[masque_stable]
                )
            )
        else:
            self.N2 = 0.0

        self.theta = theta

    # ------------------------------------------------------------------
    # DIFFUSIVITÉ TURBULENTE
    # ------------------------------------------------------------------

    def diffusivite_turbulente(self, nu_t: float = 1.5) -> np.ndarray:

        nu_t = float(nu_t)

        if nu_t <= 0.0 or not np.isfinite(nu_t):
            raise ValueError(
                "nu_t doit être strictement positif et fini."
            )

        exponent = np.clip(-self.N2 / 1.0e-4, -50.0, 50.0)
        K_val = float(np.clip(nu_t * np.exp(exponent), 0.05, 3.0))

        return np.full(self.nx, K_val, dtype=float)

    # ------------------------------------------------------------------
    # ÉLECTROHYDRODYNAMIQUE & COUPLAGE AU VENT
    # ------------------------------------------------------------------

    def actualiser_ehd(self, inclure_force_eckart: bool = True) -> None:

        dx = self.dx
        x = self.x

        rH = (
            self.meteo.humidite_relative
            - 0.30 * sigmoide(x, 200.0, 30.0)
        )
        rH = np.clip(rH, 0.0, 1.0)

        eps = EPS0 * self.permittivite_relative(rH)
        grad_eps = np.gradient(eps, dx)

        self.E = (
            self.meteo.champ_electrique_v_m
            + 35.0 * sigmoide(x, 250.0, 40.0)
        )

        self.rho_c = np.gradient(eps * self.E, dx)
        self.f_e = (
            self.rho_c * self.E
            - 0.5 * self.E**2 * grad_eps
        )

        sigma_points = max(4.5 / dx, 0.0)

        self.f_relax = gaussian_filter1d(
            self.f_e,
            sigma=sigma_points,
            mode="nearest"
        )

        # Moyenne basse couche (z <= 20 m) pour projection axiale.
        masque_basse_couche = self.z <= 20.0

        if (
            inclure_force_eckart
            and np.any(self.f_eckart_x)
            and np.any(masque_basse_couche)
        ):
            f_ac_axiale_1d = np.mean(
                self.f_eckart_x[masque_basse_couche, :],
                axis=0
            )
        else:
            f_ac_axiale_1d = np.zeros(self.nx, dtype=float)

        self.f_totale = self.f_relax + f_ac_axiale_1d

        fl = np.abs(self.f_relax - self.f_relax.mean())
        p = fl / (fl.sum() + 1.0e-30)

        self.phenom.entropie_spatiale_shannon = float(
            -np.sum(p * np.log2(p + 1.0e-30))
            / np.log2(self.nx)
        )

        if (
            self.phenom.entropie_spatiale_shannon > 0.95
            and self.meteo.humidite_relative > 0.7
        ):
            self.phenom.indice_bien_etre -= 0.1
        else:
            self.phenom.indice_bien_etre += 0.05

        self.phenom.indice_bien_etre = float(
            np.clip(self.phenom.indice_bien_etre, 0.0, 1.0)
        )

    def integrer_vent(self, duree: float) -> None:
        if not np.isfinite(duree) or duree < 0.0:
            raise ValueError("La durée doit être finie et positive ou nulle.")

        if duree == 0.0:
            return

        if self.f_totale.shape != (self.nx,):
            raise ValueError("Dimension invalide pour f_totale.")

        if not np.all(np.isfinite(self.f_totale)):
            raise ValueError("f_totale contient des valeurs non finies.")

        if not np.isfinite(self.rho_acoustique) or self.rho_acoustique <= 0.0:
            raise ValueError("La masse volumique acoustique doit être positive.")

        dx = self.dx
        K = self.diffusivite_turbulente()
        u = self.u_vent.copy()
        t = 0.0

        while t < duree:
            denominateur = (
                max(float(np.max(u)), 1e-12) / dx
                + 2.0 * float(np.max(K)) / dx**2
            )

            dt = min(
                0.8 / max(denominateur, 1e-12),
                duree - t
            )

            adv = -u[1:-1] * (u[1:-1] - u[:-2]) / dx

            dif = (
                K[1:-1]
                * (u[2:] - 2.0 * u[1:-1] + u[:-2])
                / dx**2
            )

            acceleration = self.f_totale[1:-1] / self.rho_acoustique

            u[1:-1] += dt * (adv + dif + acceleration)

            if not np.all(np.isfinite(u)):
                raise FloatingPointError("Instabilité numérique dans le vent.")

            u = np.maximum(u, 0.0)
            u[0] = 1.5
            u[-1] = u[-2]

            t += dt

        self.u_vent = u

    # ------------------------------------------------------------------
    # TRANSPORT IONIQUE
    # ------------------------------------------------------------------

    def integrer_ions(
        self,
        duree: float = 6000.0,
        dt: float = 0.4
    ) -> None:

        duree = float(duree)
        dt = float(dt)

        if not np.isfinite(duree) or not np.isfinite(dt):
            raise ValueError(
                "La durée et le pas temporel ioniques doivent être finis."
            )

        if duree < 0.0:
            raise ValueError(
                "La durée du transport ionique ne peut pas être négative."
            )

        if dt <= 0.0:
            raise ValueError(
                "Le pas temporel ionique doit être strictement positif."
            )

        if duree == 0.0:
            return

        P = self.ions

        eta = P.eta_can * self.f_can
        Na = P.Na0 * (1.0 - eta)
        k_leaf = P.k_leaf * self.f_can
        q = P.q0 * (P.H_ref / self.H_mix)

        K = self.diffusivite_turbulente()
        u = np.maximum(self.u_vent, 0.0)

        nl = self.n_light.copy()
        nh = self.n_heavy.copy()

        att0 = P.beta0 * P.Na0

        if P.alpha <= 0.0 or P.k_dep_heavy <= 0.0:
            raise ValueError(
                "alpha et k_dep_heavy doivent être strictement positifs."
            )

        discriminant = att0**2 + 4.0 * P.alpha * q

        nl_eq = (
            -att0 + np.sqrt(discriminant)
        ) / (2.0 * P.alpha)

        nh_eq = (
            att0 * nl_eq
        ) / P.k_dep_heavy

        if not (
            np.isfinite(nl_eq)
            and np.isfinite(nh_eq)
        ):
            raise FloatingPointError(
                "Équilibre ionique amont non fini."
            )

        nl[0] = nl_eq
        nh[0] = nh_eq

        att = P.beta0 * Na

        temps_ecoule = 0.0

        while temps_ecoule < duree:

            nl[0] = nl_eq
            nh[0] = nh_eq

            dnl = (
                q
                - P.alpha * nl**2
                - (att + k_leaf) * nl
            )

            dnh = (
                att * nl
                - P.k_dep_heavy * nh
            )

            vitesse_max = max(
                float(np.max(u)),
                1.0e-12
            )

            K_max = max(
                float(np.max(K)),
                1.0e-12
            )

            taux_reaction = (
                2.0 * P.alpha * float(np.max(nl))
                + float(np.max(att + k_leaf))
                + P.k_dep_heavy
            )

            dt_adv = 0.80 * self.dx / vitesse_max
            dt_diff = 0.40 * self.dx**2 / (2.0 * K_max)

            dt_reaction = (
                0.20 / max(taux_reaction, 1.0e-12)
            )

            pas = min(
                dt,
                dt_adv,
                dt_diff,
                dt_reaction,
                duree - temps_ecoule
            )

            if pas <= 0.0 or not np.isfinite(pas):
                raise FloatingPointError(
                    "Pas de temps ionique invalide."
                )

            for arr, deriv in (
                (nl, dnl),
                (nh, dnh)
            ):

                adv = (
                    -u[1:-1]
                    * (arr[1:-1] - arr[:-2])
                    / self.dx
                )

                dif = (
                    K[1:-1]
                    * (
                        arr[2:]
                        - 2.0 * arr[1:-1]
                        + arr[:-2]
                    )
                    / self.dx**2
                )

                arr[1:-1] += (
                    deriv[1:-1] + adv + dif
                ) * pas

                arr[-1] = arr[-2]

            nl = np.maximum(nl, 0.0)
            nh = np.maximum(nh, 0.0)

            temps_ecoule += pas

        self.n_light = nl
        self.n_heavy = nh

    # ------------------------------------------------------------------
    # TRANSPORT ET TRANSFORMATION DE POLLUANTS
    # ------------------------------------------------------------------

    def integrer_pollution(
        self,
        duree: float = 6000.0,
        dt: float = 0.4
    ) -> None:

        duree = float(duree)
        dt = float(dt)

        if not np.isfinite(duree) or not np.isfinite(dt):
            raise ValueError(
                "La durée et le pas temporel de pollution doivent être finis."
            )

        if duree < 0.0:
            raise ValueError(
                "La durée du transport de pollution ne peut pas être négative."
            )

        if dt <= 0.0:
            raise ValueError(
                "Le pas temporel de pollution doit être strictement positif."
            )

        if duree == 0.0:
            return

        P = self.pollution

        K = self.diffusivite_turbulente()
        u = np.maximum(self.u_vent, 0.0)

        trafic = float(
            np.clip(
                self.metabolisme.densite_circulation,
                0.0,
                1.0
            )
        )

        dT = max(
            self.metabolisme.temperature_asphalte_c
            - self.meteo.temperature_c,
            0.0
        )

        facteur_resusp = 1.0 + 0.04 * dT

        poids_rue = 1.0 - sigmoide(
            self.x,
            250.0,
            25.0
        )

        S_nox = P.e_nox * trafic * poids_rue

        S_pm25 = (
            P.e_pm25 * trafic * poids_rue
            + P.e_pm25_resuspension
            * facteur_resusp
            * poids_rue
        )

        k_nox = P.k_dep_nox * self.f_can
        k_pm = P.k_dep_pm25 * self.f_can
        k_o3 = P.k_dep_o3 * self.f_can

        fs = float(
            np.clip(
                self.meteo.facteur_solaire,
                0.0,
                1.0
            )
        )

        nox = self.nox.copy()
        pm = self.pm25.copy()
        o3 = self.o3.copy()

        nox[0] = P.nox0
        pm[0] = P.pm25_0
        o3[0] = P.o3_0

        temps_ecoule = 0.0

        while temps_ecoule < duree:

            nox[0] = P.nox0
            pm[0] = P.pm25_0
            o3[0] = P.o3_0

            d_nox = S_nox - k_nox * nox
            d_pm = S_pm25 - k_pm * pm
            d_o3 = P.k_photo * fs * nox - k_o3 * o3

            vitesse_max = max(
                float(np.max(u)),
                1.0e-12
            )

            K_max = max(
                float(np.max(K)),
                1.0e-12
            )

            taux = max(
                float(np.max(k_nox)),
                float(np.max(k_pm)),
                float(np.max(k_o3)),
                P.k_photo * fs,
                1.0e-12
            )

            dt_adv = 0.80 * self.dx / vitesse_max
            dt_diff = 0.40 * self.dx**2 / (2.0 * K_max)
            dt_reac = 0.25 / taux

            pas = min(
                dt,
                dt_adv,
                dt_diff,
                dt_reac,
                duree - temps_ecoule
            )

            if pas <= 0.0 or not np.isfinite(pas):
                raise FloatingPointError(
                    "Pas de temps pollution invalide."
                )

            for arr, deriv in (
                (nox, d_nox),
                (pm, d_pm),
                (o3, d_o3)
            ):

                adv = (
                    -u[1:-1]
                    * (arr[1:-1] - arr[:-2])
                    / self.dx
                )

                dif = (
                    K[1:-1]
                    * (
                        arr[2:]
                        - 2.0 * arr[1:-1]
                        + arr[:-2]
                    )
                    / self.dx**2
                )

                arr[1:-1] += (
                    deriv[1:-1] + adv + dif
                ) * pas

                arr[-1] = arr[-2]

            nox = np.maximum(nox, 0.0)
            pm = np.maximum(pm, 0.0)
            o3 = np.maximum(o3, 0.0)

            temps_ecoule += pas

        self.nox = nox
        self.pm25 = pm
        self.o3 = o3

        score_nox = np.clip(
            1.0 - np.mean(nox) / 80.0,
            0.0,
            1.0
        )

        score_pm = np.clip(
            1.0 - np.mean(pm) / 50.0,
            0.0,
            1.0
        )

        score_o3 = np.clip(
            1.0 - np.mean(o3) / 120.0,
            0.0,
            1.0
        )

        self.phenom.indice_qualite_air = float(
            0.40 * score_pm
            + 0.35 * score_nox
            + 0.25 * score_o3
        )

    # ------------------------------------------------------------------
    # ACOUSTIQUE : THERMODYNAMIQUE, MODÈLE INDICATIF & ECKART
    # ------------------------------------------------------------------

    def calculer_proprietes_thermoacoustiques(
        self
    ) -> Tuple[float, float]:

        T_abs = self.meteo.temperature_c + 273.15
        p = float(self.meteo.pression_pa)

        if (
            T_abs <= 0.0
            or p <= 0.0
            or not np.isfinite(T_abs)
            or not np.isfinite(p)
        ):
            raise ValueError(
                "Pression ou température absolue thermodynamiquement non physique."
            )

        self.c_son = float(
            np.sqrt(GAMMA_AIR * R_AIR * T_abs)
        )

        self.rho_acoustique = float(
            p / (R_AIR * T_abs)
        )

        return self.c_son, self.rho_acoustique

    def calculer_spectre_emission_trafic(self) -> np.ndarray:
        """
        Modulation heuristique logarithmique du spectre à distance_ref.
        NOTE : Modèle phénoménologique simplifié ; ne remplace pas CNOSSOS-EU.
        """

        base_db = np.asarray(
            self.acoustique.niveaux_db_base,
            dtype=float
        )

        if not self.acoustique.asservir_au_trafic:
            return base_db

        densite = float(
            np.clip(
                self.metabolisme.densite_circulation,
                0.0,
                1.0
            )
        )

        densite_eff = max(densite, 0.01)

        p_cam = float(
            np.clip(
                self.metabolisme.pct_camions,
                0.0,
                100.0
            )
        ) / 100.0

        facteur_camion_db = (
            10.0 * np.log10(1.0 + 7.0 * p_cam)
        )

        niveaux_modulés = (
            base_db
            + 10.0 * np.log10(densite_eff)
            + facteur_camion_db
        )

        return niveaux_modulés

    def calculer_absorption_atmospherique(self) -> np.ndarray:

        T = self.meteo.temperature_c + 273.15
        T0 = 293.15

        p = float(self.meteo.pression_pa)
        p0 = 101325.0

        h = float(self.meteo.humidite_relative)

        if (
            T <= 0.0
            or p <= 0.0
            or not np.isfinite(T)
            or not np.isfinite(p)
        ):
            raise ValueError(
                "État thermodynamique invalide pour l'absorption acoustique."
            )

        if not np.isfinite(h) or not 0.0 <= h <= 1.0:
            raise ValueError(
                "L'humidité relative doit être comprise entre 0 et 1."
            )

        pr = p / p0
        tr = T / T0

        C = (
            -6.8346 * (273.16 / T) ** 1.261
            + 4.6151
        )

        h_molaire = 100.0 * h * 10.0**C / pr

        fr_o = pr * (
            24.0
            + 4.04e4
            * h_molaire
            * (0.02 + h_molaire)
            / (0.391 + h_molaire)
        )

        fr_n = (
            pr
            * tr ** (-0.5)
            * (
                9.0
                + 280.0
                * h_molaire
                * np.exp(
                    -4.17 * (tr ** (-1.0 / 3.0) - 1.0)
                )
            )
        )

        frequences = np.asarray(
            self.acoustique.frequences_hz,
            dtype=float
        )

        alpha_db = np.zeros_like(frequences)

        for i, f in enumerate(frequences):

            f2 = f * f

            classique = (
                1.84e-11
                * (1.0 / pr)
                * np.sqrt(tr)
            )

            oxygene = (
                0.01275
                * np.exp(-2239.1 / T)
                / (fr_o + f2 / fr_o)
            )

            azote = (
                0.1068
                * np.exp(-3352.0 / T)
                / (fr_n + f2 / fr_n)
            )

            alpha_db[i] = (
                8.686
                * f2
                * (
                    classique
                    + tr ** (-2.5)
                    * (oxygene + azote)
                )
            )

        if (
            np.any(~np.isfinite(alpha_db))
            or np.any(alpha_db < 0.0)
        ):
            raise FloatingPointError(
                "Coefficients d'absorption atmosphérique ISO 9613-1 invalides."
            )

        self.alpha_acoustique_db_m = alpha_db
        self.alpha_acoustique = alpha_db / 8.686

        return self.alpha_acoustique

    def calculer_champ_eckart(
        self
    ) -> Tuple[np.ndarray, np.ndarray]:

        self.calculer_proprietes_thermoacoustiques()
        self.calculer_absorption_atmospherique()

        niveaux_emis = self.calculer_spectre_emission_trafic()

        frequences = np.asarray(
            self.acoustique.frequences_hz,
            dtype=float
        )

        c = self.c_son
        rho = self.rho_acoustique

        x2d, z2d = np.meshgrid(self.x, self.z)

        xs = 0.0
        zs = float(self.acoustique.hauteur_source_m)

        dxs = x2d - xs
        dzs = z2d - zs

        distance = np.sqrt(
            dxs**2 + dzs**2
        )

        r_ref = float(
            self.acoustique.distance_reference_m
        )

        distance = np.maximum(distance, r_ref)

        ex = dxs / distance
        ez = dzs / distance

        largeur = float(
            self.acoustique.largeur_faisceau_m
        )

        if self.acoustique.utiliser_profil_vertical:
            profil_vertical = np.exp(
                -0.5 * (dzs / largeur) ** 2
            )
        else:
            profil_vertical = np.ones_like(distance)

        intensite_totale = np.zeros_like(distance)
        force_x = np.zeros_like(distance)
        force_z = np.zeros_like(distance)

        intensites_bandes = []

        for i in range(len(frequences)):

            p_rms_ref = (
                P_REF_SPL
                * 10.0 ** (niveaux_emis[i] / 20.0)
            )

            intensite_ref = (
                p_rms_ref**2 / (rho * c)
            )

            distance_propagation = np.maximum(
                distance - r_ref,
                0.0
            )

            divergence = (
                r_ref / distance
            ) ** 2

            attenuation = np.exp(
                -2.0
                * self.alpha_acoustique[i]
                * distance_propagation
            )

            intensite_bande = (
                intensite_ref
                * divergence
                * attenuation
                * profil_vertical
            )

            force_bande = (
                2.0
                * self.alpha_acoustique[i]
                * intensite_bande
                / c
            )

            intensite_totale += intensite_bande

            force_x += force_bande * ex
            force_z += force_bande * ez

            intensites_bandes.append(
                intensite_bande
            )

        self.intensite_acoustique = intensite_totale

        self.f_eckart_x = force_x
        self.f_eckart_z = force_z

        self.f_eckart_norme = np.sqrt(
            force_x**2 + force_z**2
        )

        self.p_ac_rms = np.sqrt(
            intensite_totale * rho * c
        )

        self.diagnostics_acoustiques = {
            "modele": "Eckart_point_source_indicatif",
            "vitesse_son_m_s": float(c),
            "masse_volumique_kg_m3": float(rho),
            "pression_pa": float(self.meteo.pression_pa),
            "temperature_c": float(self.meteo.temperature_c),
            "intensite_max_W_m2": float(
                np.max(intensite_totale)
            ),
            "intensite_moyenne_W_m2": float(
                np.mean(intensite_totale)
            ),
            "pression_rms_max_Pa": float(
                np.max(self.p_ac_rms)
            ),
            "force_max_N_m3": float(
                np.max(self.f_eckart_norme)
            ),
            "force_x_max_N_m3": float(
                np.max(np.abs(force_x))
            ),
            "force_z_max_N_m3": float(
                np.max(np.abs(force_z))
            ),
            "frequences_hz": frequences.tolist(),
            "niveaux_emis_db_spl": niveaux_emis.tolist(),
            "absorption_db_m": (
                self.alpha_acoustique_db_m.tolist()
            ),
            "absorption_np_m": (
                self.alpha_acoustique.tolist()
            ),
            "couplage_vent_actif": bool(
                self.acoustique.coupler_au_vent
            ),
        }

        return self.f_eckart_x, self.f_eckart_z

    def calculer_reponse_eckart_locale(
        self,
        duree: Optional[float] = None
    ) -> Tuple[np.ndarray, np.ndarray]:

        if not np.any(self.f_eckart_norme):
            self.calculer_champ_eckart()

        if duree is None:
            duree = self.acoustique.duree_s

        duree = float(duree)

        if not np.isfinite(duree) or duree < 0.0:
            raise ValueError(
                "La durée de réponse d'Eckart doit être finie et positive ou nulle."
            )

        T = self.meteo.temperature_c + 273.15

        if T <= 0.0:
            raise ValueError(
                "Température absolue non physique pour la viscosité."
            )

        mu0 = 1.716e-5
        T0 = 273.15
        S = 111.0

        mu = (
            mu0
            * (T / T0) ** 1.5
            * (T0 + S)
            / (T + S)
        )

        L = min(self.dx, self.dz)
        rho = self.rho_acoustique

        temps_visqueux = rho * L**2 / mu

        facteur_transitoire = (
            1.0 - np.exp(-duree / temps_visqueux)
        )

        mobilite_visqueuse = L**2 / mu

        self.u_eckart_x = (
            self.f_eckart_x
            * mobilite_visqueuse
            * facteur_transitoire
        )

        self.u_eckart_z = (
            self.f_eckart_z
            * mobilite_visqueuse
            * facteur_transitoire
        )

        vitesse_indicative = np.sqrt(
            self.u_eckart_x**2
            + self.u_eckart_z**2
        )

        self.diagnostics_acoustiques.update({
            "viscosite_dynamique_Pa_s": float(mu),
            "echelle_longueur_m": float(L),
            "temps_visqueux_s": float(temps_visqueux),
            "vitesse_locale_indicative_max_m_s": float(
                np.max(vitesse_indicative)
            ),
            "vitesse_locale_indicative_moyenne_m_s": float(
                np.mean(vitesse_indicative)
            ),
            "statut_vitesse": (
                "estimation_locale_non_resolue_navier_stokes"
            ),
        })

        return self.u_eckart_x, self.u_eckart_z

    def executer_acoustique(self) -> Dict[str, Any]:

        self.calculer_champ_eckart()
        self.calculer_reponse_eckart_locale()

        return self.diagnostics_acoustiques

    # ------------------------------------------------------------------
    # INTERCORRÉLATION & AUTO-TEST BORNÉ
    # ------------------------------------------------------------------

    @staticmethod
    def decalage_intercorrelation(
        a: np.ndarray,
        b: np.ndarray,
        dx: float
    ) -> float:

        a = np.asarray(a, dtype=float)
        b = np.asarray(b, dtype=float)
        dx = float(dx)

        if (
            dx <= 0.0
            or not np.isfinite(dx)
            or a.ndim != 1
            or b.ndim != 1
            or len(a) == 0
            or len(b) == 0
        ):
            raise ValueError(
                "Signaux ou discrétisation spatiale invalides."
            )

        if len(a) != len(b):
            raise ValueError(
                f"Longueur incompatible : a={len(a)}, b={len(b)}"
            )

        if (
            np.any(~np.isfinite(a))
            or np.any(~np.isfinite(b))
        ):
            raise ValueError(
                "Les signaux doivent contenir uniquement des valeurs finies."
            )

        if np.std(a) == 0.0 or np.std(b) == 0.0:
            raise ValueError(
                "Intercorrélation indéfinie pour un signal uniforme."
            )

        a_norm = a - a.mean()
        b_norm = b - b.mean()

        cc = correlate(
            b_norm,
            a_norm,
            mode="full",
            method="auto"
        )

        lags = correlation_lags(
            len(b_norm),
            len(a_norm),
            mode="full"
        )

        return float(
            lags[np.argmax(cc)] * dx
        )

    def valider_decalage(
        self,
        shift_echantillons: int = 12
    ) -> Tuple[float, float]:

        """
        Auto-test borné pour garantir len(a) == len(b) == self.nx sans déborder.
        Contrainte : 1 <= shift_echantillons <= nx // 4.
        """

        shift_echantillons = int(shift_echantillons)

        max_shift = max(
            1,
            self.nx // 4
        )

        if not (
            1 <= shift_echantillons <= max_shift
        ):
            raise ValueError(
                f"shift_echantillons ({shift_echantillons}) "
                f"doit être compris entre 1 et {max_shift}."
            )

        n = self.nx
        marge = shift_echantillons + 30
        taille_totale = n + marge

        bruit = self.rng.normal(
            size=taille_totale
        )

        filtre = np.ones(9) / 9.0

        signal_lisse = np.convolve(
            bruit,
            filtre,
            mode="same"
        )

        idx_debut = 15

        a = signal_lisse[
            idx_debut + shift_echantillons:
            idx_debut + shift_echantillons + n
        ]

        b_pur = signal_lisse[
            idx_debut:
            idx_debut + n
        ]

        b = (
            b_pur
            + self.rng.normal(
                0.0,
                0.05 * np.std(b_pur),
                size=n
            )
        )

        assert len(a) == n, (
            f"Erreur de dimension sur a : {len(a)} != {n}"
        )

        assert len(b) == n, (
            f"Erreur de dimension sur b : {len(b)} != {n}"
        )

        retrouve = self.decalage_intercorrelation(
            a,
            b,
            self.dx
        )

        impose = shift_echantillons * self.dx

        return retrouve, impose

    def actualiser_precurseur(
        self,
        signal_meca_mesure: Optional[np.ndarray] = None
    ) -> None:

        prec = np.gradient(
            self.E,
            self.dx
        )

        if signal_meca_mesure is not None:
            self.phenom.decalage_precurseur_m = (
                self.decalage_intercorrelation(
                    prec,
                    signal_meca_mesure,
                    self.dx
                )
            )

    # ------------------------------------------------------------------
    # APPLICATION DU TRAFIC INDICATIF
    # ------------------------------------------------------------------

    def appliquer_trafic_reel(
        self,
        donnees: DonneesTrafic,
        segment_id: str = "portland_king",
        heure: Optional[int] = None,
        saison: str = "annuel",
    ) -> float:

        q_h, djma, densite = donnees.debits_et_densite(
            segment_id,
            heure=heure,
            saison=saison
        )

        seg = donnees.info_segment(segment_id)

        self.metabolisme.densite_circulation = densite
        self.metabolisme.debit_horaire_veh_h = q_h
        self.metabolisme.segment_trafic = segment_id
        self.metabolisme.djma_veh_j = djma

        self.metabolisme.pct_camions = float(
            seg.get("pct_camions", 5.0) or 5.0
        )

        self.metabolisme.heure_locale = heure

        logger.info(
            "Trafic appliqué : %s "
            "(DJMA=%.0f, Q_h=%.1f véh/h, D_h=%.3f, statut=%s)",
            segment_id,
            djma,
            q_h,
            densite,
            seg.get("statut_source", "N/D")
        )

        return densite

    # ------------------------------------------------------------------
    # CYCLE GLOBAL
    # ------------------------------------------------------------------

    def executer_cycle(
        self,
        gamma_env: float = 0.0,
        duree_ions: float = 6000.0,
        duree_pollution: float = 6000.0,
        executer_acoustique: bool = True,
    ) -> None:

        self.timestamp = time.time()

        self.actualiser_stabilite(gamma_env)

        if executer_acoustique:
            self.executer_acoustique()

        self.actualiser_ehd(
            inclure_force_eckart=self.acoustique.coupler_au_vent
        )

        if not np.isfinite(duree_ions) or duree_ions < 0.0:
            raise ValueError("duree_ions doit être finie et positive ou nulle.")

        if not np.isfinite(duree_pollution) or duree_pollution < 0.0:
            raise ValueError("duree_pollution doit être finie et positive ou nulle.")

        if not np.isclose(duree_ions, duree_pollution):
            raise ValueError("Les deux durées doivent être égales.")

        t = 0.0

        while t < duree_ions:
            bloc = min(10.0, duree_ions - t)

            self.integrer_vent(bloc)
            self.integrer_ions(bloc)
            self.integrer_pollution(bloc)

            t += bloc

        self.actualiser_precurseur()

    # ------------------------------------------------------------------
    # EXPORTS (JSON & NPZ)
    # ------------------------------------------------------------------

    def exporter_donnees(
        self,
        filepath: Union[str, Path] = "results/sherbrooke_etat_global.json"
    ) -> str:

        filepath = Path(filepath)
        filepath.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        rue = slice(
            0,
            min(100, self.nx)
        )

        can = slice(
            max(0, self.nx - 60),
            self.nx
        )

        donnees = {
            "timestamp": self.timestamp,
            "meteo": asdict(self.meteo),
            "metabolisme": asdict(self.metabolisme),
            "phenomenologie": asdict(self.phenom),
            "stabilite": {
                "N2_s-2": self.N2,
                "H_mix_m": self.H_mix
            },
            "ions": {
                "n_light_rue": float(
                    self.n_light[rue].mean()
                ),
                "n_light_canopee": float(
                    self.n_light[can].mean()
                ),
                "n_heavy_rue": float(
                    self.n_heavy[rue].mean()
                ),
                "n_heavy_canopee": float(
                    self.n_heavy[can].mean()
                ),
            },
            "pollution": {
                "nox_rue": float(
                    self.nox[rue].mean()
                ),
                "nox_canopee": float(
                    self.nox[can].mean()
                ),
                "pm25_rue": float(
                    self.pm25[rue].mean()
                ),
                "pm25_canopee": float(
                    self.pm25[can].mean()
                ),
                "o3_rue": float(
                    self.o3[rue].mean()
                ),
                "o3_canopee": float(
                    self.o3[can].mean()
                ),
                "indice_qualite_air": (
                    self.phenom.indice_qualite_air
                ),
            },
            "dynamique_fluide": {
                "vitesse_vent_max_m_s": float(
                    np.max(self.u_vent)
                ),
                "force_ehd_moyenne_N_m3": float(
                    np.mean(self.f_e)
                ),
                "charge_espace_max_C_m3": float(
                    np.max(np.abs(self.rho_c))
                ),
            },
            "acoustique_eckart": self.diagnostics_acoustiques,
        }

        donnees = _json_safe(donnees)

        with open(
            filepath,
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                donnees,
                f,
                indent=4,
                ensure_ascii=False,
                allow_nan=False
            )

        return str(filepath)

    def exporter_profils(
        self,
        filepath: Union[str, Path] = "results/sherbrooke_profils.npz"
    ) -> str:

        filepath = Path(filepath)

        filepath.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        np.savez_compressed(
            filepath,
            x=self.x,
            z=self.z,
            theta=self.theta,
            u_vent=self.u_vent,
            E=self.E,
            f_e=self.f_e,
            f_can=self.f_can,
            n_light=self.n_light,
            n_heavy=self.n_heavy,
            nox=self.nox,
            pm25=self.pm25,
            o3=self.o3,
            intensite_acoustique=self.intensite_acoustique,
            f_eckart_norme=self.f_eckart_norme,
            f_eckart_x=self.f_eckart_x,
            f_eckart_z=self.f_eckart_z,
            u_eckart_x=self.u_eckart_x,
            u_eckart_z=self.u_eckart_z,
            N2=self.N2,
            H_mix=self.H_mix,
        )

        return str(filepath)


# ---------------------------------------------------------------------------
# VISUALISATIONS GRAPHIQUES
# ---------------------------------------------------------------------------

def tracer_graphique_synthese(
    m: JumeauUrbainSherbrooke,
    chemin: Union[str, Path] = "results/sherbrooke_synthese.png",
) -> str:

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    chemin = Path(chemin)

    chemin.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(15, 8.5)
    )

    ax = axes.ravel()

    # 0 - Ions
    ax[0].plot(
        m.x,
        m.n_light,
        color="tab:blue",
        label="n_light"
    )

    ax[0].set_ylabel(
        "Ions légers (cm⁻³)",
        color="tab:blue"
    )

    a0_twin = ax[0].twinx()

    a0_twin.plot(
        m.x,
        m.n_heavy,
        color="tab:red",
        label="n_heavy"
    )

    a0_twin.set_ylabel(
        "Ions lourds (cm⁻³)",
        color="tab:red"
    )

    ax[0].axvline(
        250,
        color="green",
        ls="--",
        lw=1
    )

    ax[0].set_title("Ions — Rue -> canopée")
    ax[0].set_xlabel("x (m)")

    # 1 - Polluants
    ax[1].plot(
        m.x,
        m.nox,
        label="NOx",
        color="tab:purple"
    )

    ax[1].plot(
        m.x,
        m.pm25,
        label="PM2.5",
        color="tab:brown"
    )

    ax[1].plot(
        m.x,
        m.o3,
        label="O3",
        color="tab:green"
    )

    ax[1].axvline(
        250,
        color="gray",
        ls="--",
        lw=1
    )

    ax[1].set_xlabel("x (m)")
    ax[1].set_ylabel("Concentration (µg/m³)")
    ax[1].legend(loc="upper right", fontsize=8)
    ax[1].set_title("Polluants atmosphériques")

    # 2 - Canopée et vent
    ax[2].plot(
        m.x,
        m.f_can,
        color="green",
        label="f_can"
    )

    ax[2].set_ylabel(
        "Couvert végétal",
        color="green"
    )

    a2_twin = ax[2].twinx()

    a2_twin.plot(
        m.x,
        m.u_vent,
        color="tab:cyan",
        label="u_vent"
    )

    a2_twin.set_ylabel(
        "Vent longitudinal (m/s)",
        color="tab:cyan"
    )

    ax[2].set_xlabel("x (m)")
    ax[2].set_title("Canopée & Vent couplé")

    # 3 - Stabilité verticale
    ax[3].plot(
        m.theta,
        m.z,
        color="tab:orange"
    )

    ax[3].axhline(
        m.H_mix,
        color="gray",
        ls=":"
    )

    ax[3].set_xlabel("Proxy thermique theta (K)")
    ax[3].set_ylabel("z (m)")

    ax[3].set_title(
        f"Stabilité — N2={m.N2:.1e} s⁻², "
        f"H_mix={m.H_mix:.0f} m"
    )

    # 4 - Forces volumiques
    ax[4].plot(
        m.x,
        m.f_e,
        color="tab:red",
        alpha=0.4,
        label="f_EHD brut"
    )

    ax[4].plot(
        m.x,
        m.f_relax,
        color="tab:red",
        lw=1.8,
        label="f_EHD relax"
    )

    masque_basse_couche = m.z <= 20.0

    if (
        np.any(m.f_eckart_x)
        and np.any(masque_basse_couche)
    ):

        f_ac_1d = np.mean(
            m.f_eckart_x[masque_basse_couche, :],
            axis=0
        )

        ax[4].plot(
            m.x,
            f_ac_1d,
            color="tab:blue",
            lw=1.5,
            label="f_Eckart axial (z<=20m)"
        )

    ax[4].set_xlabel("x (m)")
    ax[4].set_ylabel("Force volumique (N/m³)")
    ax[4].legend(fontsize=8)
    ax[4].set_title("Forces volumiques longitudinales")

    # 5 - Synthèse textuelle
    ax[5].axis("off")

    texte = (
        f"Paramètres & Métriques du Modèle\n"
        f"--------------------------------\n"
        f"Segment             : {m.metabolisme.segment_trafic}\n"
        f"Débit indicatif Q_h : {m.metabolisme.debit_horaire_veh_h:.0f} véh/h\n"
        f"Densité D_h         : {m.metabolisme.densite_circulation:.3f}\n"
        f"Camions (%)         : {m.metabolisme.pct_camions:.1f}%\n"
        f"Masse vol. rho(p,T) : {m.rho_acoustique:.4f} kg/m³\n"
        f"Vitesse son c(T)    : {m.c_son:.2f} m/s\n\n"
        f"Entropie spatiale   : {m.phenom.entropie_spatiale_shannon:.4f}\n"
        f"Indice qualité air  : {m.phenom.indice_qualite_air:.3f}\n"
        f"NOx / PM2.5 moyens  : "
        f"{np.mean(m.nox):.1f} / {np.mean(m.pm25):.1f} µg/m³\n"
        f"Vent max            : {np.max(m.u_vent):.3f} m/s\n"
        f"Force Eckart max    : "
        f"{np.max(m.f_eckart_norme):.2e} N/m³"
    )

    ax[5].text(
        0.05,
        0.95,
        texte,
        transform=ax[5].transAxes,
        fontsize=9.0,
        verticalalignment="top",
        fontfamily="monospace",
        bbox=dict(
            boxstyle="round",
            facecolor="wheat",
            alpha=0.35
        ),
    )

    fig.suptitle(
        "Jumeau Urbain Sherbrooke — Modèle Numérique Multi-échelles",
        fontsize=13
    )

    fig.tight_layout()

    fig.savefig(
        chemin,
        dpi=140,
        bbox_inches="tight"
    )

    plt.close(fig)

    return str(chemin)


def tracer_graphique_acoustique(
    m: JumeauUrbainSherbrooke,
    chemin: Union[str, Path] = "results/sherbrooke_acoustique_eckart.png",
) -> str:

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    chemin = Path(chemin)

    chemin.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Garantie de calcul de l'intensité ET de la réponse visqueuse locale.
    if not np.any(m.intensite_acoustique):
        m.calculer_champ_eckart()

    if not np.any(m.u_eckart_x):
        m.calculer_reponse_eckart_locale()

    x2d, z2d = np.meshgrid(
        m.x,
        m.z
    )

    vitesse = np.sqrt(
        m.u_eckart_x**2
        + m.u_eckart_z**2
    )

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(17, 5),
        constrained_layout=True
    )

    c0 = axes[0].pcolormesh(
        x2d,
        z2d,
        m.intensite_acoustique,
        shading="auto"
    )

    axes[0].set_title(
        "Intensité acoustique (W/m²)"
    )

    axes[0].set_xlabel("x (m)")
    axes[0].set_ylabel("z (m)")

    fig.colorbar(
        c0,
        ax=axes[0]
    )

    c1 = axes[1].pcolormesh(
        x2d,
        z2d,
        m.f_eckart_norme,
        shading="auto"
    )

    axes[1].set_title(
        "Force volumique d'Eckart (N/m³)"
    )

    axes[1].set_xlabel("x (m)")
    axes[1].set_ylabel("z (m)")

    fig.colorbar(
        c1,
        ax=axes[1]
    )

    c2 = axes[2].pcolormesh(
        x2d,
        z2d,
        vitesse,
        shading="auto"
    )

    axes[2].set_title(
        "Vitesse locale indicative (m/s)"
    )

    axes[2].set_xlabel("x (m)")
    axes[2].set_ylabel("z (m)")

    fig.colorbar(
        c2,
        ax=axes[2]
    )

    pas_x = max(
        1,
        m.nx // 20
    )

    pas_z = max(
        1,
        m.nz // 15
    )

    axes[1].quiver(
        x2d[::pas_z, ::pas_x],
        z2d[::pas_z, ::pas_x],
        m.f_eckart_x[::pas_z, ::pas_x],
        m.f_eckart_z[::pas_z, ::pas_x],
        angles="xy",
        scale_units="xy",
        scale=None,
    )

    fig.savefig(
        chemin,
        dpi=140
    )

    plt.close(fig)

    return str(chemin)


# ---------------------------------------------------------------------------
# AUTO-TESTS NUMÉRIQUES
# ---------------------------------------------------------------------------

def valider_coherence_physique() -> Dict[str, bool]:

    m = JumeauUrbainSherbrooke(
        config=ConfigGrille(
            nx=64,
            dx=2.0,
            nz=24,
            dz=2.0
        ),
        meteo=EtatMeteorologique(
            temperature_c=22.5,
            pression_pa=101325.0
        ),
    )

    c, rho = m.calculer_proprietes_thermoacoustiques()

    m.calculer_champ_eckart()
    m.calculer_reponse_eckart_locale()

    rho_theorique = (
        101325.0
        / (287.058 * (22.5 + 273.15))
    )

    err_rho = abs(
        rho - rho_theorique
    )

    iz = int(
        np.argmin(
            np.abs(
                m.z - m.acoustique.hauteur_source_m
            )
        )
    )

    ligne = m.intensite_acoustique[iz]

    retrouve, impose = m.valider_decalage(
        shift_echantillons=8
    )

    return {
        "rho_thermodynamique_exact": bool(
            err_rho < 1.0e-4
        ),
        "absorption_positive": bool(
            np.all(m.alpha_acoustique >= 0.0)
        ),
        "intensite_non_negative": bool(
            np.all(m.intensite_acoustique >= 0.0)
        ),
        "force_eckart_finie": bool(
            np.all(np.isfinite(m.f_eckart_norme))
        ),
        "decroissance_spatiale": bool(
            ligne[5] > ligne[20]
        ),
        "intercorrelation_exacte": bool(
            abs(retrouve - impose) < 1.0e-5
        ),
    }


# ---------------------------------------------------------------------------
# CLI & EXÉCUTION
# ---------------------------------------------------------------------------

def configurer_logging(niveau: str = "INFO") -> None:

    logging.basicConfig(
        level=getattr(
            logging,
            niveau.upper(),
            logging.INFO
        ),
        format=(
            "%(asctime)s | %(levelname)-7s | "
            "%(name)s | %(message)s"
        ),
        datefmt="%H:%M:%S",
    )


def main(argv: Optional[List[str]] = None) -> None:

    parser = argparse.ArgumentParser(
        description=(
            "Jumeau Urbain Sherbrooke — "
            "Prototype EHD, Trafic, Pollution & Acoustique"
        )
    )

    parser.add_argument(
        "--gamma",
        type=float,
        default=0.005,
        help="Gradient thermique (K/m)"
    )

    parser.add_argument(
        "--duree",
        type=float,
        default=6000.0,
        help="Durée de transport ions/pollution (s)"
    )

    parser.add_argument(
        "--trafic",
        type=float,
        default=None,
        help="Densité de circulation manuelle [0-1]"
    )

    parser.add_argument(
        "--segment",
        default="portland_king",
        help="Segment indicatif"
    )

    parser.add_argument(
        "--heure",
        type=int,
        default=None,
        help="Heure locale (0-23)"
    )

    parser.add_argument(
        "--saison",
        default="annuel",
        choices=["annuel", "ete", "hiver"],
        help="Saison"
    )

    parser.add_argument(
        "--solaire",
        type=float,
        default=0.75,
        help="Facteur solaire [0-1]"
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Graine aléatoire"
    )

    parser.add_argument(
        "--log",
        default="INFO",
        help="Niveau de log"
    )

    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Désactiver les tracés graphiques"
    )

    parser.add_argument(
        "--list-segments",
        action="store_true",
        help="Afficher les segments indicatifs"
    )

    args = parser.parse_args(argv)

    configurer_logging(args.log)

    trafic_data = DonneesTrafic()

    if args.list_segments:

        print(
            "\nRÉPERTOIRE INDICATIF DES AXES DE CIRCULATION "
            "(SHERBROOKE)"
        )

        print(
            trafic_data.resume_repertoire()
        )

        return

    if args.duree < 0.0:
        parser.error("--duree doit être positive ou nulle.")

    if not 0.0 <= args.solaire <= 1.0:
        parser.error("--solaire doit être compris entre 0 et 1.")

    cfg = ConfigGrille(
        seed=args.seed
    )

    meteo = EtatMeteorologique(
        facteur_solaire=args.solaire
    )

    meta = EtatMetabolique()

    m = JumeauUrbainSherbrooke(
        config=cfg,
        meteo=meteo,
        metabolisme=meta
    )

    if args.trafic is not None:

        m.metabolisme.densite_circulation = float(
            np.clip(
                args.trafic,
                0.0,
                1.0
            )
        )

        m.metabolisme.debit_horaire_veh_h = (
            m.metabolisme.densite_circulation
            * (50000.0 / 12.0)
        )

    else:

        m.appliquer_trafic_reel(
            trafic_data,
            segment_id=args.segment,
            heure=args.heure,
            saison=args.saison
        )

    m.executer_cycle(
        gamma_env=args.gamma,
        duree_ions=args.duree,
        duree_pollution=args.duree,
        executer_acoustique=True,
    )

    retrouve, impose = m.valider_decalage()

    rue = slice(
        0,
        min(100, m.nx)
    )

    can = slice(
        max(0, m.nx - 60),
        m.nx
    )

    print(
        "\n================ RÉSULTATS DU CYCLE GLOBAL ================"
    )

    print(
        f"Stabilité atmosphérique : "
        f"N2 = {m.N2:.2e} s⁻² | H_mix = {m.H_mix:.0f} m"
    )

    print(
        f"Circulation routière    : "
        f"Segment = {m.metabolisme.segment_trafic} | "
        f"DJMA = {m.metabolisme.djma_veh_j:.0f} | "
        f"Q_h = {m.metabolisme.debit_horaire_veh_h:.1f} véh/h | "
        f"Densité = {m.metabolisme.densite_circulation:.3f} | "
        f"Camions = {m.metabolisme.pct_camions:.1f}%"
    )

    print(
        f"Thermoacoustique        : "
        f"rho = {m.rho_acoustique:.4f} kg/m³ | "
        f"c = {m.c_son:.2f} m/s | "
        f"p = {m.meteo.pression_pa:.0f} Pa | "
        f"T = {m.meteo.temperature_c:.1f} °C"
    )

    print(
        f"Dynamique EHD & Vent    : "
        f"Force EHD moy = {m.f_e.mean():.2e} N/m³ | "
        f"Vent max = {m.u_vent.max():.4f} m/s"
    )

    print(
        f"Indicateurs & Bien-être : "
        f"Entropie = {m.phenom.entropie_spatiale_shannon:.4f} | "
        f"IQA = {m.phenom.indice_qualite_air:.3f} | "
        f"Bien-être = {m.phenom.indice_bien_etre:.2f}"
    )

    print(
        f"Auto-test Décalage      : "
        f"Retrouvé {retrouve:.1f} m pour {impose:.1f} m imposé"
    )

    print(
        f"Ions légers (cm⁻³)      : "
        f"Rue = {m.n_light[rue].mean():.1f} | "
        f"Canopée = {m.n_light[can].mean():.1f}"
    )

    print(
        f"NOx (µg/m³)             : "
        f"Rue = {m.nox[rue].mean():.1f} | "
        f"Canopée = {m.nox[can].mean():.1f}"
    )

    print(
        f"PM2.5 (µg/m³)           : "
        f"Rue = {m.pm25[rue].mean():.1f} | "
        f"Canopée = {m.pm25[can].mean():.1f}"
    )

    print(
        f"O3 (µg/m³)              : "
        f"Rue = {m.o3[rue].mean():.1f} | "
        f"Canopée = {m.o3[can].mean():.1f}"
    )

    print(
        "\n--- DIAGNOSTICS ACOUSTIQUES INDICATIFS ---"
    )

    for k, v in m.diagnostics_acoustiques.items():

        if isinstance(v, list) and len(v) > 5:

            print(
                f"  {k} : "
                f"[{v[0]:.2e}, ..., {v[-1]:.2e}] "
                f"({len(v)} bandes)"
            )

        else:
            print(
                f"  {k} : {v}"
            )

    print(
        "\n--- EXPORT DES DONNÉES ---"
    )

    print(
        "  JSON global    :",
        m.exporter_donnees()
    )

    print(
        "  Profils (npz)  :",
        m.exporter_profils()
    )

    if not args.no_plot:

        print(
            "  Graphe synthèse:",
            tracer_graphique_synthese(m)
        )

        print(
            "  Graphe Eckart  :",
            tracer_graphique_acoustique(m)
        )

    print(
        "\n--- VALIDATION NUMÉRIQUE DU MODÈLE ---"
    )

    tests = valider_coherence_physique()

    for nom, ok in tests.items():

        print(
            f"  {nom:<32} : "
            f"{'OK' if ok else 'ÉCHEC'}"
        )


if __name__ == "__main__":
    main()
