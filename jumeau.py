
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Module unifié du projet sherbrooke-jumeau-urbain.

Commandes :
  python3 src/jumeau.py decouvrir <nom_source>
  python3 src/jumeau.py rapport
  python3 src/jumeau.py v3

Rôles :
- découverte et téléchargement des sources ;
- cache local avec gestion des erreurs réseau ;
- lecture CSV et XLSX ;
- détection et filtrage des données de Sherbrooke ;
- validation des colonnes et de la portée géographique ;
- classement des sources selon les six axes ;
- intégration des résultats locaux UrbanGasEngine ;
- journal d'exécution ;
- génération du rapport V3 ;
- raccordement facultatif au Bloc 27 et au pipeline RSQAQ.

Les diagnostics produits décrivent l'état des données et des
raccordements. Ils ne constituent pas une validation physique
ou une validation scientifique des modèles raccordés.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import math
import os
import sys
import tempfile
import time

from pathlib import Path
from typing import Any

import pandas as pd
import requests

from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


# ============================================================
# CONFIGURATION GÉNÉRALE
# ============================================================

AXES = ["T", "U", "tau", "C", "M", "R"]

CFG_PATH = Path("resources.json")
CACHE_DIR = Path("cache")

# Résultats locaux du moteur UrbanGasEngine.
URBAN_GAS_PATH = Path("results/urban_gas_results.csv")

URBAN_GAS_REQUIRED = [
    "time",
    "sigma",
    "e_tribo",
    "e_total",
    "energy_density",
    "observable_s",
]

URBAN_GAS_OPTIONAL = [
    "charge_energy_areal",
    "dissipation_power_areal",
    "entropy_production_rate",
    "entropy_flow_rate",
    "entropy_balance_rate",
    "cumulative_entropy_production",
    "cumulative_entropy_exchange",
    "cumulative_entropy_change",
]

URBAN_GAS_ALL = (
    URBAN_GAS_REQUIRED + URBAN_GAS_OPTIONAL
)

TEMPORAIRES = {429, 500, 502, 503, 504}
DEFINITIFS = {400, 401, 403, 404, 410}

UA = {
    "User-Agent": "Mozilla/5.0 (compatible; SherbrookeJumeauUrbain/1.0)"
}

TIMEOUT_DEFAUT = (10.0, 120.0)
CACHE_MAX_AGE_H = 24.0

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)

log = logging.getLogger("jumeau")


# ============================================================
# EXCEPTIONS CONTRÔLÉES
# ============================================================

class Verdict(Exception):
    """
    Erreur contrôlée.

    Catégories utilisées :
    - NON_VERIFIE
    - REJET
    - ECHEC_RESEAU
    - ERREUR_DONNEES
    """


# ============================================================
# OUTILS DE FICHIERS
# ============================================================

def ecrire_atomiquement(path: Path, contenu: bytes) -> None:
    """
    Écrit un fichier temporaire dans le même répertoire,
    puis remplace la destination de manière atomique.
    """

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fd, temporaire = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=str(path.parent),
    )

    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(contenu)
            fh.flush()
            os.fsync(fh.fileno())

        os.replace(temporaire, path)

    except Exception:
        try:
            os.unlink(temporaire)
        except OSError:
            pass
        raise


def ecrire_json_atomiquement(
    path: Path,
    contenu: Any,
) -> None:

    texte = json.dumps(
        contenu,
        ensure_ascii=False,
        indent=2,
    )

    ecrire_atomiquement(
        Path(path),
        texte.encode("utf-8"),
    )


def lire_json(path: Path) -> Any:

    try:
        with Path(path).open("r", encoding="utf-8") as fh:
            return json.load(fh)

    except FileNotFoundError as e:
        raise Verdict(
            f"NON_VERIFIE: fichier absent {path}"
        ) from e

    except json.JSONDecodeError as e:
        raise Verdict(
            f"ERREUR_DONNEES: JSON invalide dans {path}"
        ) from e


def _iso_mtime(path: Path) -> str:

    return time.strftime(
        "%Y-%m-%dT%H:%M:%SZ",
        time.gmtime(path.stat().st_mtime),
    )


# ============================================================
# SESSION HTTP
# ============================================================

def _session() -> requests.Session:

    s = requests.Session()

    retry = Retry(
        total=4,
        connect=4,
        read=2,
        status=4,
        backoff_factor=2,
        status_forcelist=sorted(TEMPORAIRES),
        allowed_methods=["GET"],
        respect_retry_after_header=True,
        raise_on_status=False,
    )

    adapter = HTTPAdapter(
        max_retries=retry,
        pool_connections=10,
        pool_maxsize=10,
    )

    s.mount("https://", adapter)
    s.mount("http://", adapter)
    s.headers.update(UA)

    return s


# ============================================================
# TÉLÉCHARGEMENT ET CACHE
# ============================================================

def telecharger(
    url: str | None,
    timeout: tuple[float, float] = TIMEOUT_DEFAUT,
    cache: bool = True,
    max_age_h: float = CACHE_MAX_AGE_H,
) -> tuple[bytes, str, str]:
    """
    Retourne :
        (blob, origine_cache, date_fichier_iso)

    Origines possibles :
        cache_frais
        cache_perime
        reseau
    """

    if not isinstance(url, str) or not url.strip():
        raise Verdict("NON_VERIFIE: lien direct absent")

    url = url.strip()

    if not url.lower().startswith(("http://", "https://")):
        raise Verdict("NON_VERIFIE: URL HTTP/HTTPS invalide")

    if max_age_h < 0:
        raise Verdict("NON_VERIFIE: durée de cache négative")

    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    nom_cache = hashlib.sha256(
        url.encode("utf-8")
    ).hexdigest()

    fichier_cache = CACHE_DIR / nom_cache

    if cache and fichier_cache.exists():

        age = time.time() - fichier_cache.stat().st_mtime

        if age < max_age_h * 3600:

            log.info("Cache frais : %s", url)

            return (
                fichier_cache.read_bytes(),
                "cache_frais",
                _iso_mtime(fichier_cache),
            )

    try:

        with _session() as session:
            response = session.get(
                url,
                timeout=timeout,
            )

        code = response.status_code

        if code >= 400:

            if fichier_cache.exists():

                log.warning(
                    "HTTP %s : utilisation du cache périmé pour %s",
                    code,
                    url,
                )

                return (
                    fichier_cache.read_bytes(),
                    "cache_perime",
                    _iso_mtime(fichier_cache),
                )

            if code in DEFINITIFS:
                raise Verdict(
                    f"REJET: HTTP {code} définitif"
                )

            raise Verdict(
                f"ECHEC_RESEAU: HTTP {code} après tentatives"
            )

        blob = response.content

        if not blob:
            raise Verdict(
                "ECHEC_RESEAU: réponse HTTP vide"
            )

        attendu = response.headers.get("Content-Length")

        if attendu and attendu.isdigit():

            if len(blob) != int(attendu):
                raise Verdict(
                    "ECHEC_RESEAU: téléchargement tronqué"
                )

        ecrire_atomiquement(
            fichier_cache,
            blob,
        )

        return (
            blob,
            "reseau",
            _iso_mtime(fichier_cache),
        )

    except Verdict:
        raise

    except (
        requests.exceptions.ConnectionError,
        requests.exceptions.Timeout,
        requests.exceptions.ChunkedEncodingError,
        requests.exceptions.RetryError,
    ) as e:

        if fichier_cache.exists():

            log.warning(
                "Réseau indisponible : cache périmé utilisé pour %s",
                url,
            )

            return (
                fichier_cache.read_bytes(),
                "cache_perime",
                _iso_mtime(fichier_cache),
            )

        raise Verdict(
            f"ECHEC_RESEAU: {type(e).__name__}"
        ) from e

    except requests.exceptions.RequestException as e:

        if fichier_cache.exists():

            log.warning(
                "Erreur HTTP : cache périmé utilisé pour %s",
                url,
            )

            return (
                fichier_cache.read_bytes(),
                "cache_perime",
                _iso_mtime(fichier_cache),
            )

        raise Verdict(
            f"ECHEC_RESEAU: {type(e).__name__}"
        ) from e


# ============================================================
# LECTURE DES DONNÉES TABULAIRES
# ============================================================

def lire_tabulaire(
    blob: bytes,
    fmt: str,
    enc: str | None = None,
    sep: str | None = None,
) -> tuple[pd.DataFrame, str | None, str | None]:
    """
    Lit un fichier CSV ou XLSX.

    Retourne :
        dataframe, encodage utilisé, séparateur utilisé
    """

    fmt_norm = str(fmt or "").strip().lower()

    if not blob:
        raise Verdict("NON_VERIFIE: fichier vide")

    if fmt_norm in {"xlsx", "xls"}:

        try:
            df = pd.read_excel(
                io.BytesIO(blob)
            )

        except Exception as e:
            raise Verdict(
                f"NON_VERIFIE: lecture Excel impossible ({type(e).__name__})"
            ) from e

        if df.empty:
            raise Verdict("NON_VERIFIE: tableau Excel vide")

        return df, None, None

    if fmt_norm != "csv":
        raise Verdict(
            f"NON_VERIFIE: format {fmt} non géré"
        )

    encodages = (
        [enc]
        if enc
        else ["utf-8-sig", "latin-1", "cp1252"]
    )

    separateurs = (
        [sep]
        if sep
        else [",", ";", "\t", "|"]
    )

    erreurs: list[str] = []

    for enc_test in encodages:

        for sep_test in separateurs:

            if not enc_test or not sep_test:
                continue

            try:

                df = pd.read_csv(
                    io.BytesIO(blob),
                    encoding=enc_test,
                    sep=sep_test,
                    low_memory=False,
                )

                if df.shape[1] > 1 and not df.empty:
                    return df, enc_test, sep_test

            except Exception as e:
                erreurs.append(type(e).__name__)
                continue

    detail = (
        erreurs[-1]
        if erreurs
        else "aucune combinaison valide"
    )

    raise Verdict(
        f"NON_VERIFIE: lecture CSV impossible ({detail})"
    )


# ============================================================
# URBAN GAS ENGINE — LECTURE ET VALIDATION LOCALE
# ============================================================

def charger_urban_gas(
    path: str | Path = URBAN_GAS_PATH,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Charge les résultats locaux d'UrbanGasEngine.

    Les six colonnes de base sont obligatoires.
    Les huit colonnes dissipatives sont facultatives.

    Aucun champ absent n'est créé ou estimé.
    Les unités ne sont pas présumées.
    """

    fichier = Path(path)

    if not fichier.exists():
        raise Verdict(
            f"NON_VERIFIE: résultats UrbanGasEngine absents ({fichier})"
        )

    if not fichier.is_file():
        raise Verdict(
            f"ERREUR_DONNEES: chemin non fichier ({fichier})"
        )

    try:

        df = pd.read_csv(
            fichier,
            low_memory=False,
        )

    except Exception as e:
        raise Verdict(
            f"ERREUR_DONNEES: lecture UrbanGasEngine impossible "
            f"({type(e).__name__})"
        ) from e

    if df.empty:
        raise Verdict(
            "ERREUR_DONNEES: CSV UrbanGasEngine vide"
        )

    if df.columns.duplicated().any():
        doublons = (
            df.columns[df.columns.duplicated()]
            .astype(str)
            .tolist()
        )

        raise Verdict(
            f"ERREUR_DONNEES: colonnes dupliquées {doublons}"
        )

    colonnes = [
        str(colonne).strip()
        for colonne in df.columns
    ]

    df.columns = colonnes

    manquantes = [
        colonne
        for colonne in URBAN_GAS_REQUIRED
        if colonne not in df.columns
    ]

    if manquantes:
        raise Verdict(
            "ERREUR_DONNEES: colonnes obligatoires absentes "
            f"{manquantes}"
        )

    # Validation numérique des champs connus.
    colonnes_numeriques = [
        colonne
        for colonne in URBAN_GAS_ALL
        if colonne in df.columns
    ]

    for colonne in colonnes_numeriques:

        convertie = pd.to_numeric(
            df[colonne],
            errors="coerce",
        )

        if convertie.isna().any():
            raise Verdict(
                f"ERREUR_DONNEES: valeur non numérique ou absente "
                f"dans {colonne}"
            )

        valeurs = convertie.to_numpy(dtype=float)

        if not all(math.isfinite(float(v)) for v in valeurs):
            raise Verdict(
                f"ERREUR_DONNEES: valeur NaN ou infinie dans {colonne}"
            )

        df[colonne] = convertie

    # Le temps doit être strictement croissant.
    temps = df["time"]

    if not temps.is_monotonic_increasing:
        raise Verdict(
            "ERREUR_DONNEES: le temps n'est pas croissant"
        )

    if temps.duplicated().any():
        raise Verdict(
            "ERREUR_DONNEES: valeurs temporelles dupliquées"
        )

    presentes_optionnelles = [
        colonne
        for colonne in URBAN_GAS_OPTIONAL
        if colonne in df.columns
    ]

    absentes_optionnelles = [
        colonne
        for colonne in URBAN_GAS_OPTIONAL
        if colonne not in df.columns
    ]

    if len(presentes_optionnelles) == len(URBAN_GAS_OPTIONAL):
        schema = "ETENDU_14_COLONNES"

    elif presentes_optionnelles:
        schema = "ETENDU_PARTIEL"

    else:
        schema = "BASE_6_COLONNES"

    metadata = {
        "source": "UrbanGasEngine",
        "type_source": "SIMULATION_LOCALE",
        "fichier": str(fichier),
        "schema": schema,
        "nombre_lignes": int(len(df)),
        "nombre_colonnes": int(len(df.columns)),
        "colonnes_presentes": list(df.columns),
        "colonnes_obligatoires": URBAN_GAS_REQUIRED,
        "colonnes_optionnelles_presentes": presentes_optionnelles,
        "colonnes_optionnelles_absentes": absentes_optionnelles,
        "temps_min": float(temps.min()),
        "temps_max": float(temps.max()),
        "temps_strictement_croissant": True,
        "unites": "UNITES_NON_CONFIRMEES",
        "statut": "OK",
        "interpretation": (
            "Résultats calculés par simulation locale. "
            "Ne constituent pas des mesures instrumentales "
            "ni une validation physique."
        ),
        "date_fichier_utc": _iso_mtime(fichier),
    }

    return df, metadata


# ============================================================
# DÉTECTION DES DONNÉES DE SHERBROOKE
# ============================================================

def lignes_sherbrooke(
    df: pd.DataFrame,
    motif: str = "sherbrooke",
) -> pd.DataFrame:
    """
    Sélectionne les lignes contenant le motif dans au moins
    une colonne textuelle.

    Le motif est recherché comme texte littéral et non comme
    expression régulière.
    """

    if df.empty:
        return df.iloc[0:0].copy()

    masque = pd.Series(
        False,
        index=df.index,
        dtype=bool,
    )

    colonnes_textuelles = df.select_dtypes(
        include=["object", "string"]
    ).columns

    for colonne in colonnes_textuelles:

        valeurs = df[colonne].astype("string")

        correspondance = valeurs.str.contains(
            motif,
            case=False,
            na=False,
            regex=False,
        )

        masque |= correspondance

    return df.loc[masque].copy()


def colonnes_contenant_sherbrooke(
    df: pd.DataFrame,
    motif: str = "sherbrooke",
) -> list[Any]:
    """
    Retourne toutes les colonnes textuelles qui contiennent
    effectivement le motif.
    """

    resultat = []

    for colonne in df.select_dtypes(
        include=["object", "string"]
    ).columns:

        valeurs = df[colonne].astype("string")

        correspondance = valeurs.str.contains(
            motif,
            case=False,
            na=False,
            regex=False,
        )

        if bool(correspondance.any()):
            resultat.append(colonne)

    return resultat


def colonnes_station(df: pd.DataFrame) -> list[Any]:

    return [
        colonne
        for colonne in df.columns
        if "station" in str(colonne).lower()
    ]


# ============================================================
# CONFIGURATION DES SOURCES
# ============================================================

def charger_configuration(
    cfg_path: Path = CFG_PATH,
) -> dict[str, Any]:

    cfg = lire_json(cfg_path)

    if not isinstance(cfg, dict):
        raise Verdict(
            "ERREUR_DONNEES: resources.json doit contenir un objet JSON"
        )

    return cfg


def sauvegarder_configuration(
    cfg: dict[str, Any],
    cfg_path: Path = CFG_PATH,
) -> None:

    ecrire_json_atomiquement(
        cfg_path,
        cfg,
    )


# ============================================================
# DÉCOUVERTE D'UNE SOURCE
# ============================================================

def decouvrir(
    nom: str,
    cfg_path: Path = CFG_PATH,
) -> None:

    cfg = charger_configuration(cfg_path)

    if nom not in cfg:
        raise Verdict(
            f"NON_VERIFIE: source '{nom}' absente de {cfg_path}"
        )

    c = cfg[nom]

    if not isinstance(c, dict):
        raise Verdict(
            f"ERREUR_DONNEES: configuration invalide pour {nom}"
        )

    blob, origine, date_fichier = telecharger(
        c.get("url")
    )

    df, enc, sep = lire_tabulaire(
        blob,
        c.get("fmt", ""),
        c.get("encodage"),
        c.get("sep"),
    )

    c["colonnes"] = [
        str(colonne)
        for colonne in df.columns
    ]

    c["encodage"] = enc
    c["sep"] = sep
    c["origine_derniere_lecture"] = origine
    c["date_fichier"] = date_fichier
    c["nombre_lignes_source"] = int(len(df))
    c["nombre_colonnes_source"] = int(len(df.columns))

    sher = lignes_sherbrooke(df)

    colonnes_correspondantes = (
        colonnes_contenant_sherbrooke(df)
    )

    cols_st = colonnes_station(df)

    if sher.empty:

        c["portee"] = "quebec"
        c["station_valeurs"] = []
        c["station"] = None
        c["colonnes_sherbrooke"] = []
        c["nombre_lignes_sherbrooke"] = 0

    else:

        c["portee"] = "sherbrooke"

        c["colonnes_sherbrooke"] = [
            str(colonne)
            for colonne in colonnes_correspondantes
        ]

        c["nombre_lignes_sherbrooke"] = int(len(sher))

        colonnes_station_correspondantes = [
            col
            for col in cols_st
            if col in colonnes_correspondantes
        ]

        if colonnes_station_correspondantes:

            colonnes_valeurs = colonnes_station_correspondantes

            c["station"] = [
                str(colonnes_station_correspondantes[0]),
                "sherbrooke",
            ]

        else:

            colonnes_valeurs = cols_st
            c["station"] = None

        if colonnes_valeurs:

            c["station_valeurs"] = (
                sher[colonnes_valeurs]
                .drop_duplicates()
                .astype(str)
                .values.tolist()
            )

        else:
            c["station_valeurs"] = []

        fichier_sortie = Path(
            f"{nom}_sherbrooke.csv"
        )

        sher.to_csv(
            fichier_sortie,
            index=False,
            encoding="utf-8",
        )

        c["fichier_sherbrooke"] = str(fichier_sortie)

    sauvegarder_configuration(
        cfg,
        cfg_path,
    )

    print(nom, "colonnes:", c["colonnes"])
    print(
        nom,
        "stations Sherbrooke:",
        c["station_valeurs"],
    )
    print(
        nom,
        "lignes Sherbrooke:",
        c["nombre_lignes_sherbrooke"],
    )
    print(
        nom,
        "origine:",
        origine,
        "| date_fichier:",
        date_fichier,
    )


# ============================================================
# VALIDATION DES SOURCES
# ============================================================

def valider(
    cfg: dict[str, Any],
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, str]:

    if df.empty:
        raise Verdict(
            "NON_VERIFIE: tableau sans données"
        )

    colonnes_config = cfg.get("colonnes")

    if not colonnes_config:
        raise Verdict(
            "NON_VERIFIE: colonnes non relevées (lancer decouvrir)"
        )

    colonnes_df = {
        str(colonne)
        for colonne in df.columns
    }

    manquantes = (
        set(map(str, colonnes_config))
        - colonnes_df
    )

    if manquantes:
        raise Verdict(
            f"NON_VERIFIE: colonnes absentes {sorted(manquantes)}"
        )

    portee = cfg.get(
        "portee",
        "quebec",
    )

    colonnes_filtre = cfg.get(
        "colonnes_sherbrooke"
    )

    if colonnes_filtre:

        colonnes_valides = [
            col
            for col in colonnes_filtre
            if col in df.columns
        ]

        if not colonnes_valides:
            raise Verdict(
                "NON_VERIFIE: colonnes de filtrage Sherbrooke absentes"
            )

        masque = pd.Series(
            False,
            index=df.index,
            dtype=bool,
        )

        for colonne in colonnes_valides:

            valeurs = df[colonne].astype("string")

            masque |= valeurs.str.contains(
                "sherbrooke",
                case=False,
                na=False,
                regex=False,
            )

        sub = df.loc[masque].copy()

        if sub.empty:
            raise Verdict(
                "REJET: aucune ligne Sherbrooke après filtrage"
            )

        return sub, "sherbrooke"

    st = cfg.get("station")

    if (
        st
        and isinstance(st, (list, tuple))
        and len(st) == 2
        and st[0]
    ):

        colonne, valeur = st

        if colonne not in df.columns:
            raise Verdict(
                f"NON_VERIFIE: colonne station absente {colonne}"
            )

        sub = df[
            df[colonne]
            .astype("string")
            .str.contains(
                str(valeur),
                case=False,
                na=False,
                regex=False,
            )
        ].copy()

        if sub.empty:
            raise Verdict(
                "REJET: aucune ligne correspondant à la station"
            )

        return sub, "sherbrooke"

    if portee == "sherbrooke":
        raise Verdict(
            "NON_VERIFIE: portée Sherbrooke déclarée "
            "mais aucun filtre géographique exploitable"
        )

    if portee not in {"quebec", "sherbrooke"}:
        raise Verdict(
            f"NON_VERIFIE: portée inconnue '{portee}'"
        )

    return df, portee


# ============================================================
# MOTEUR PRINCIPAL DU JUMEAU
# ============================================================

class Jumeau:

    def __init__(
        self,
        cfg_path: Path = CFG_PATH,
        urban_gas_path: Path = URBAN_GAS_PATH,
    ):

        self.cfg_path = Path(cfg_path)
        self.urban_gas_path = Path(urban_gas_path)

        self.cfg = charger_configuration(
            self.cfg_path
        )

        self.data: dict[
            str,
            list[tuple[str, pd.DataFrame, str]]
        ] = {
            axe: []
            for axe in AXES
        }

        self.journal: list[
            dict[str, Any]
        ] = []

        self.resultats_locaux: list[
            dict[str, Any]
        ] = []

    # --------------------------------------------------------
    # CHARGEMENT GLOBAL
    # --------------------------------------------------------

    def charger_tout(self) -> None:

        for nom, c in self.cfg.items():

            origine = None
            date_fichier = None

            try:

                if not isinstance(c, dict):
                    raise Verdict(
                        "ERREUR_DONNEES: configuration de source invalide"
                    )

                axe = c.get("axe")

                if axe not in AXES:
                    raise Verdict(
                        f"NON_VERIFIE: axe invalide '{axe}'"
                    )

                # Une source sans URL directe ne doit pas déclencher
                # de téléchargement inutile.
                url = c.get("url")

                if not isinstance(url, str) or not url.strip():
                    raise Verdict(
                        "NON_VERIFIE: lien direct absent; "
                        "source non téléchargée"
                    )

                blob, origine, date_fichier = telecharger(
                    url
                )

                df, _, _ = lire_tabulaire(
                    blob,
                    c.get("fmt", ""),
                    c.get("encodage"),
                    c.get("sep"),
                )

                df, portee = valider(
                    c,
                    df,
                )

                self.data[axe].append(
                    (
                        nom,
                        df,
                        portee,
                    )
                )

                self.journal.append({
                    "source": nom,
                    "type_source": "EXTERNE",
                    "statut": "OK",
                    "axe": axe,
                    "portee": portee,
                    "nombre_lignes": int(len(df)),
                    "nombre_colonnes": int(len(df.columns)),
                    "origine": origine,
                    "date_fichier": date_fichier,
                })

            except Verdict as e:

                log.warning(
                    "%s: %s",
                    nom,
                    e,
                )

                self.journal.append({
                    "source": nom,
                    "type_source": "EXTERNE",
                    "statut": str(e),
                    "axe": c.get("axe") if isinstance(c, dict) else None,
                    "portee": None,
                    "origine": origine,
                    "date_fichier": date_fichier,
                })

            except Exception as e:

                log.exception(
                    "%s: erreur inattendue",
                    nom,
                )

                self.journal.append({
                    "source": nom,
                    "type_source": "EXTERNE",
                    "statut": (
                        f"ERREUR_INTERNE: {type(e).__name__}"
                    ),
                    "axe": c.get("axe") if isinstance(c, dict) else None,
                    "portee": None,
                    "origine": origine,
                    "date_fichier": date_fichier,
                })

        # Les résultats UrbanGasEngine sont locaux.
        # Ils ne passent pas par resources.json ni par HTTP.
        self.charger_resultats_locaux()

    # --------------------------------------------------------
    # CHARGEMENT URBAN GAS ENGINE
    # --------------------------------------------------------

    def charger_resultats_locaux(self) -> None:

        try:

            df, metadata = charger_urban_gas(
                self.urban_gas_path
            )

            self.data["U"].append(
                (
                    "UrbanGasEngine",
                    df,
                    "locale_simulation",
                )
            )

            self.resultats_locaux.append(
                metadata
            )

            self.journal.append({
                "source": "UrbanGasEngine",
                "type_source": "SIMULATION_LOCALE",
                "statut": "OK",
                "axe": "U",
                "portee": "locale_simulation",
                "fichier": str(self.urban_gas_path),
                "schema": metadata["schema"],
                "nombre_lignes": metadata["nombre_lignes"],
                "nombre_colonnes": metadata["nombre_colonnes"],
                "unites": "UNITES_NON_CONFIRMEES",
                "provenance": "results/urban_gas_results.csv",
            })

            log.info(
                "UrbanGasEngine intégré dans l'axe U : "
                "%s (%s lignes, %s)",
                self.urban_gas_path,
                len(df),
                metadata["schema"],
            )

        except Verdict as e:

            log.warning(
                "UrbanGasEngine : %s",
                e,
            )

            self.resultats_locaux.append({
                "source": "UrbanGasEngine",
                "type_source": "SIMULATION_LOCALE",
                "fichier": str(self.urban_gas_path),
                "statut": str(e),
            })

            self.journal.append({
                "source": "UrbanGasEngine",
                "type_source": "SIMULATION_LOCALE",
                "statut": str(e),
                "axe": "U",
                "portee": "locale_simulation",
                "fichier": str(self.urban_gas_path),
            })

        except Exception as e:

            log.exception(
                "Erreur inattendue UrbanGasEngine."
            )

            self.resultats_locaux.append({
                "source": "UrbanGasEngine",
                "type_source": "SIMULATION_LOCALE",
                "fichier": str(self.urban_gas_path),
                "statut": f"ERREUR_INTERNE: {type(e).__name__}",
            })

            self.journal.append({
                "source": "UrbanGasEngine",
                "type_source": "SIMULATION_LOCALE",
                "statut": f"ERREUR_INTERNE: {type(e).__name__}",
                "axe": "U",
                "portee": "locale_simulation",
                "fichier": str(self.urban_gas_path),
            })

    # --------------------------------------------------------
    # ÉTAT D'UN AXE
    # --------------------------------------------------------

    def etat(
        self,
        axe: str,
    ) -> dict[str, Any]:

        if axe not in self.data:
            raise ValueError(
                f"Axe inconnu : {axe}"
            )

        if not self.data[axe]:
            return {
                "axe": axe,
                "statut": "ABSENT",
                "sources": [],
            }

        return {
            "axe": axe,
            "statut": "OK",
            "sources": [
                {
                    "nom": nom,
                    "portee": portee,
                    "nombre_lignes": int(len(df)),
                    "nombre_colonnes": int(len(df.columns)),
                    "type_source": (
                        "SIMULATION_LOCALE"
                        if nom == "UrbanGasEngine"
                        else "EXTERNE"
                    ),
                }
                for nom, df, portee in self.data[axe]
            ],
        }

    # --------------------------------------------------------
    # RAPPORT GLOBAL
    # --------------------------------------------------------

    def rapport(self) -> dict[str, Any]:

        return {
            "projet": "sherbrooke-jumeau-urbain",
            "axes": [
                self.etat(axe)
                for axe in AXES
            ],
            "journal": self.journal,
            "resultats_locaux": self.resultats_locaux,
            "nombre_sources_configurees": len(self.cfg),
            "nombre_sources_chargees": sum(
                len(sources)
                for sources in self.data.values()
            ),
            "nombre_resultats_locaux": len(
                self.resultats_locaux
            ),
        }


# ============================================================
# CHARGEMENT DES MODULES OPTIONNELS
# ============================================================

def _charger_modules_optionnels():

    bloc27_cls = None
    exec_rsqaq = None

    # --------------------------------------------------------
    # Bloc 27
    # --------------------------------------------------------

    try:

        from src.bloc27_engine import (
            Bloc27Engine as _B,
        )

        bloc27_cls = _B

    except ImportError:

        try:

            from bloc27_engine import (
                Bloc27Engine as _B,
            )

            bloc27_cls = _B

        except ImportError:

            log.info(
                "Bloc27Engine indisponible."
            )

    # --------------------------------------------------------
    # Pipeline RSQAQ
    # --------------------------------------------------------

    try:

        from src.precursor_master_pipeline import (
            executer_sur_csv_rsqaq as _E,
        )

        exec_rsqaq = _E

    except ImportError:

        try:

            from precursor_master_pipeline import (
                executer_sur_csv_rsqaq as _E,
            )

            exec_rsqaq = _E

        except ImportError:

            log.info(
                "precursor_master_pipeline indisponible."
            )

    return bloc27_cls, exec_rsqaq


# ============================================================
# RAPPORT V3
# ============================================================

def run_v3(
    cfg_path: str | Path = CFG_PATH,
    rsqaq_csv: str | Path = "C_horaire_sherbrooke.csv",
    urban_gas_path: str | Path = URBAN_GAS_PATH,
) -> dict[str, Any]:

    cfg_file = Path(cfg_path)

    if cfg_file.exists():

        cfg = charger_configuration(
            cfg_file
        )

    else:
        cfg = {}

    par_axe: dict[
        str,
        list[dict[str, Any]]
    ] = {
        axe: []
        for axe in AXES
    }

    # --------------------------------------------------------
    # Inventaire des sources externes
    # --------------------------------------------------------

    for nom, meta in cfg.items():

        if not isinstance(meta, dict):
            continue

        axe = meta.get("axe")

        if axe in par_axe:

            par_axe[axe].append({
                "source": nom,
                "type_source": "EXTERNE",
                "fmt": meta.get("fmt"),
                "portee": meta.get("portee"),
                "url_presente": bool(meta.get("url")),
                "statut": meta.get(
                    "statut",
                    "NON_VERIFIE",
                ),
                "colonnes_relevees": bool(
                    meta.get("colonnes")
                ),
                "origine_derniere_lecture": meta.get(
                    "origine_derniere_lecture"
                ),
                "date_fichier": meta.get("date_fichier"),
            })

    # --------------------------------------------------------
    # Résultats locaux UrbanGasEngine
    # --------------------------------------------------------

    urban_gas_diag: dict[str, Any]

    try:

        urban_df, urban_gas_diag = charger_urban_gas(
            urban_gas_path
        )

        par_axe["U"].append({
            "source": "UrbanGasEngine",
            "type_source": "SIMULATION_LOCALE",
            "fichier": str(urban_gas_path),
            "portee": "locale_simulation",
            "statut": "OK",
            "schema": urban_gas_diag["schema"],
            "nombre_lignes": int(len(urban_df)),
            "nombre_colonnes": int(len(urban_df.columns)),
            "colonnes_presentes": list(urban_df.columns),
            "unites": "UNITES_NON_CONFIRMEES",
            "provenance": "results/urban_gas_results.csv",
        })

    except Verdict as e:

        urban_gas_diag = {
            "source": "UrbanGasEngine",
            "type_source": "SIMULATION_LOCALE",
            "fichier": str(urban_gas_path),
            "statut": str(e),
            "axe": "U",
        }

    except Exception as e:

        log.exception(
            "Erreur pendant le diagnostic UrbanGasEngine."
        )

        urban_gas_diag = {
            "source": "UrbanGasEngine",
            "type_source": "SIMULATION_LOCALE",
            "fichier": str(urban_gas_path),
            "statut": f"ERREUR_INTERNE: {type(e).__name__}",
            "axe": "U",
        }

    # --------------------------------------------------------
    # Modules facultatifs
    # --------------------------------------------------------

    bloc27_cls, exec_rsqaq = (
        _charger_modules_optionnels()
    )

    # --------------------------------------------------------
    # Diagnostic RSQAQ
    # --------------------------------------------------------

    csv_p = Path(rsqaq_csv)

    if exec_rsqaq is not None:

        try:

            rsqaq_diag = exec_rsqaq(
                rsqaq_csv
            )

            if not isinstance(rsqaq_diag, dict):

                rsqaq_diag = {
                    "statut": "NON_VERIFIE",
                    "raison": (
                        "Le pipeline RSQAQ n'a pas retourné "
                        "un dictionnaire."
                    ),
                }

        except Exception as e:

            log.exception(
                "Erreur pendant le diagnostic RSQAQ."
            )

            rsqaq_diag = {
                "statut": "ERREUR_INTERNE",
                "erreur": type(e).__name__,
                "fichier": str(csv_p),
            }

    else:

        rsqaq_diag = {
            "statut": (
                "ABSENT"
                if not csv_p.exists()
                else (
                    "NON_VERIFIE: "
                    "precursor_master_pipeline indisponible"
                )
            ),
            "fichier": str(csv_p),
        }

    # --------------------------------------------------------
    # Échantillon Bloc 27
    # --------------------------------------------------------

    if bloc27_cls is not None:

        try:

            moteur = bloc27_cls()

            bloc27_sample = moteur.simulate(
                28.0,
                101325.0,
                0.45,
                40.0,
                400.0,
                20.0,
            )

            if not isinstance(
                bloc27_sample,
                dict,
            ):

                bloc27_sample = {
                    "statut": "NON_VERIFIE",
                    "raison": (
                        "Le moteur Bloc 27 n'a pas retourné "
                        "un dictionnaire."
                    ),
                    "resultat_brut": str(bloc27_sample),
                }

        except Exception as e:

            log.exception(
                "Erreur pendant la simulation Bloc 27."
            )

            bloc27_sample = {
                "statut": "ERREUR_INTERNE",
                "erreur": type(e).__name__,
            }

    else:

        bloc27_sample = {
            "statut": (
                "NON_VERIFIE: bloc27_engine indisponible"
            ),
        }

    # --------------------------------------------------------
    # État des six axes
    # --------------------------------------------------------

    axes_etat: dict[str, str] = {}

    for axe in AXES:

        entries = par_axe[axe]

        if (
            axe == "C"
            and isinstance(rsqaq_diag, dict)
            and rsqaq_diag.get("statut") == "OK"
        ):

            axes_etat[axe] = "OK_SPECTRAL"

        elif (
            axe == "U"
            and urban_gas_diag.get("statut") == "OK"
        ):

            axes_etat[axe] = "SIMULATION_LOCALE_PRESENTE"

        elif any(
            e.get("origine_derniere_lecture")
            in {"reseau", "cache_frais", "cache_perime"}
            for e in entries
        ):

            axes_etat[axe] = "SOURCE_LUE_A_VERIFIER"

        elif any(
            e.get("url_presente")
            for e in entries
        ):

            axes_etat[axe] = "CONFIGUREE_NON_VERIFIEE"

        elif entries:

            axes_etat[axe] = "INCOMPLET_OU_MANUEL"

        else:

            axes_etat[axe] = "ABSENT"

    # --------------------------------------------------------
    # Assemblage du rapport
    # --------------------------------------------------------

    rapport_v3 = {

        "version": "V3",

        "projet": "sherbrooke-jumeau-urbain",

        "date_generation_utc": time.strftime(
            "%Y-%m-%dT%H:%M:%SZ",
            time.gmtime(),
        ),

        "axes_etat": axes_etat,

        "sources_par_axe": par_axe,

        "resultats_locaux": {
            "UrbanGasEngine": urban_gas_diag,
        },

        "c_horaire_diagnostic": rsqaq_diag,

        "bloc27_reference_exploratoire": bloc27_sample,

        "note_methodologique": (
            "Les données externes, les résultats locaux et les "
            "simulations sont distingués. Un fichier local "
            "UrbanGasEngine est un résultat calculé et non une "
            "mesure instrumentale. Les états de disponibilité "
            "et les raccordements logiciels ne constituent pas "
            "une validation expérimentale ou physique."
        ),

        "note_unites_urban_gas": (
            "Les unités du CSV ne sont pas confirmées par le "
            "raccordement. Elles doivent être vérifiées à partir "
            "du protocole de simulation et de son étalonnage."
        ),
    }

    # --------------------------------------------------------
    # Écriture du rapport
    # --------------------------------------------------------

    out_dir = Path("results")

    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    out_file = (
        out_dir / "audit_v3.json"
    )

    ecrire_json_atomiquement(
        out_file,
        rapport_v3,
    )

    log.info(
        "Rapport V3 écrit : %s",
        out_file,
    )

    return rapport_v3


# ============================================================
# POINT D'ENTRÉE
# ============================================================

def main(
    argv: list[str] | None = None,
) -> None:

    args = (
        sys.argv[1:]
        if argv is None
        else argv
    )

    cmd = (
        args[0]
        if args
        else "rapport"
    )

    try:

        if cmd == "decouvrir":

            if len(args) < 2:
                sys.exit(
                    "Usage : "
                    "python3 src/jumeau.py decouvrir <nom_source>"
                )

            decouvrir(
                args[1]
            )

        elif cmd == "v3":

            rapport = run_v3()

            print(
                json.dumps(
                    rapport,
                    indent=2,
                    ensure_ascii=False,
                )
            )

        elif cmd == "rapport":

            jumeau = Jumeau()

            jumeau.charger_tout()

            print(
                json.dumps(
                    jumeau.rapport(),
                    ensure_ascii=False,
                    indent=2,
                )
            )

        else:

            sys.exit(
                "Commande inconnue : "
                f"{cmd}\n"
                "Commandes disponibles : "
                "decouvrir, rapport, v3"
            )

    except Verdict as e:

        log.error(
            "%s",
            e,
        )

        sys.exit(1)

    except KeyboardInterrupt:

        log.warning(
            "Exécution interrompue."
        )

        sys.exit(130)


if __name__ == "__main__":
    main()
