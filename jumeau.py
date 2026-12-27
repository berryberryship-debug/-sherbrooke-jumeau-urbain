#!/usr/bin/env python3
"""
Module unifié du projet sherbrooke-jumeau-urbain.
Commandes :
  python3 jumeau.py decouvrir <nom_source>
  python3 jumeau.py rapport
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import sys
import time
from pathlib import Path

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

AXES = ["T", "U", "tau", "C", "M", "R"]
CFG_PATH = Path("resources.json")
CACHE_DIR = Path("cache")
TEMPORAIRES = {429, 500, 502, 503, 504}
DEFINITIFS = {401, 403, 404, 410}
UA = {"User-Agent": "Mozilla/5.0"}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
log = logging.getLogger("jumeau")


class Verdict(Exception):
    """Erreur contrôlée : source NON_VERIFIE, REJET ou ECHEC_RESEAU."""


def _session() -> requests.Session:
    s = requests.Session()
    retry = Retry(
        total=4,
        backoff_factor=2,
        status_forcelist=sorted(TEMPORAIRES),
        allowed_methods=["GET"],
        respect_retry_after_header=True,
    )
    adapter = HTTPAdapter(max_retries=retry)
    s.mount("https://", adapter)
    s.mount("http://", adapter)
    s.headers.update(UA)
    return s


def _iso_mtime(path: Path) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(path.stat().st_mtime))


def telecharger(
    url: str | None,
    timeout: tuple[float, float] = (10.0, 120.0),
    cache: bool = True,
    max_age_h: float = 24.0,
) -> tuple[bytes, str, str]:
    """Retourne (blob, origine_cache, date_fichier_iso)."""
    if not url:
        raise Verdict("NON_VERIFIE: lien direct absent")

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    f = CACHE_DIR / hashlib.sha256(url.encode("utf-8")).hexdigest()

    if cache and f.exists() and (time.time() - f.stat().st_mtime) < max_age_h * 3600:
        log.info("cache frais: %s", url)
        return f.read_bytes(), "cache_frais", _iso_mtime(f)

    try:
        r = _session().get(url, timeout=timeout)
        r.raise_for_status()
    except requests.exceptions.HTTPError as e:
        code = e.response.status_code if e.response is not None else -1
        if f.exists():
            log.warning("HTTP %s, cache périmé utilisé pour %s", code, url)
            return f.read_bytes(), "cache_perime", _iso_mtime(f)
        if code in DEFINITIFS:
            raise Verdict(f"REJET: HTTP {code} définitif") from e
        raise Verdict(f"ECHEC_RESEAU: HTTP {code} après tentatives") from e
    except (
        requests.exceptions.ConnectionError,
        requests.exceptions.Timeout,
        requests.exceptions.ChunkedEncodingError,
    ) as e:
        if f.exists():
            log.warning("réseau indisponible, cache périmé utilisé pour %s", url)
            return f.read_bytes(), "cache_perime", _iso_mtime(f)
        raise Verdict(f"ECHEC_RESEAU: {type(e).__name__}") from e

    blob = r.content
    attendu = r.headers.get("Content-Length")
    if attendu and attendu.isdigit() and len(blob) != int(attendu):
        raise Verdict("ECHEC_RESEAU: téléchargement tronqué")

    f.write_bytes(blob)
    return blob, "reseau", _iso_mtime(f)


def lire_tabulaire(
    blob: bytes,
    fmt: str,
    enc: str | None = None,
    sep: str | None = None,
) -> tuple[pd.DataFrame, str | None, str | None]:
    fmt_norm = (fmt or "").lower()
    if fmt_norm == "xlsx":
        return pd.read_excel(io.BytesIO(blob)), None, None
    if fmt_norm != "csv":
        raise Verdict(f"NON_VERIFIE: format {fmt} non géré")

    essais = (
        [(enc, sep)]
        if enc and sep
        else [(e, s) for e in ("utf-8-sig", "latin-1", "cp1252") for s in (",", ";")]
    )
    for e, s in essais:
        try:
            df = pd.read_csv(io.BytesIO(blob), encoding=e, sep=s, low_memory=False)
            if df.shape[1] > 1:
                return df, e, s
        except Exception:
            continue
    raise Verdict("NON_VERIFIE: lecture CSV impossible")


def lignes_sherbrooke(df: pd.DataFrame, motif: str = "sherbrooke") -> pd.DataFrame:
    m = pd.Series(False, index=df.index)
    for c in df.select_dtypes(include=["object", "string"]).columns:
        m |= df[c].astype(str).str.contains(motif, case=False, na=False)
    return df[m]


def decouvrir(nom: str, cfg_path: Path = CFG_PATH) -> None:
    with cfg_path.open("r", encoding="utf-8") as fh:
        cfg = json.load(fh)
    if nom not in cfg:
        raise Verdict(f"NON_VERIFIE: source '{nom}' absente de {cfg_path}")

    c = cfg[nom]
    blob, origine, date_fichier = telecharger(c.get("url"))
    df, enc, sep = lire_tabulaire(blob, c.get("fmt", ""), c.get("encodage"), c.get("sep"))

    c["colonnes"] = list(df.columns)
    c["encodage"] = enc
    c["sep"] = sep
    c["origine_derniere_lecture"] = origine
    c["date_fichier"] = date_fichier

    sher = lignes_sherbrooke(df)
    cols_st = [k for k in df.columns if "station" in k.lower()]
    if sher.empty:
        c["portee"] = "quebec"
        c["station_valeurs"] = []
        c["station"] = None
    else:
        c["portee"] = "sherbrooke"
        if cols_st:
            c["station_valeurs"] = (
                sher[cols_st].drop_duplicates().astype(str).values.tolist()
            )
            c["station"] = [cols_st[0], "sherbrooke"]
        else:
            c["station_valeurs"] = []
            c["station"] = None
        out_sher = Path(f"{nom}_sherbrooke.csv")
        sher.to_csv(out_sher, index=False)

    with cfg_path.open("w", encoding="utf-8") as fh:
        json.dump(cfg, fh, ensure_ascii=False, indent=2)

    print(nom, "colonnes:", c["colonnes"])
    print(nom, "stations Sherbrooke:", c["station_valeurs"])
    print(nom, "origine:", origine, "| date_fichier:", date_fichier)


def valider(cfg: dict, df: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    if not cfg.get("colonnes"):
        raise Verdict("NON_VERIFIE: colonnes non relevées (lancer decouvrir)")
    manq = set(cfg["colonnes"]) - set(df.columns)
    if manq:
        raise Verdict(f"NON_VERIFIE: colonnes absentes {sorted(manq)}")

    st = cfg.get("station")
    if st and isinstance(st, (list, tuple)) and len(st) == 2 and st[0]:
        col, val = st
        if col not in df.columns:
            raise Verdict(f"NON_VERIFIE: colonne station absente {col}")
        sub = df[df[col].astype(str).str.contains(str(val), case=False, na=False)]
        if sub.empty:
            raise Verdict("REJET: aucune ligne Sherbrooke")
        return sub, "sherbrooke"

    return df, cfg.get("portee", "quebec")


class Jumeau:
    def __init__(self, cfg_path: Path = CFG_PATH):
        self.cfg_path = Path(cfg_path)
        with self.cfg_path.open("r", encoding="utf-8") as fh:
            self.cfg = json.load(fh)
        self.data: dict[str, list[tuple[str, pd.DataFrame, str]]] = {a: [] for a in AXES}
        self.journal: list[dict[str, str | None]] = []

    def charger_tout(self) -> None:
        for nom, c in self.cfg.items():
            axe = c.get("axe")
            origine = None
            date_fichier = None
            try:
                blob, origine, date_fichier = telecharger(c.get("url"))
                df, _, _ = lire_tabulaire(
                    blob,
                    c.get("fmt", ""),
                    c.get("encodage"),
                    c.get("sep"),
                )
                df, portee = valider(c, df)
                if axe in self.data:
                    self.data[axe].append((nom, df, portee))
                self.journal.append({
                    "source": nom,
                    "statut": "OK",
                    "portee": portee,
                    "origine": origine,
                    "date_fichier": date_fichier,
                })
            except Verdict as e:
                log.warning("%s: %s", nom, e)
                self.journal.append({
                    "source": nom,
                    "statut": str(e),
                    "portee": None,
                    "origine": origine,
                    "date_fichier": date_fichier,
                })
            except Exception as e:
                log.exception("%s: erreur inattendue", nom)
                self.journal.append({
                    "source": nom,
                    "statut": f"ERREUR_INTERNE: {type(e).__name__}",
                    "portee": None,
                    "origine": origine,
                    "date_fichier": date_fichier,
                })

    def etat(self, axe: str) -> dict:
        if not self.data[axe]:
            return {"axe": axe, "statut": "ABSENT"}
        return {
            "axe": axe,
            "statut": "OK",
            "sources": [(n, p, len(d)) for n, d, p in self.data[axe]],
        }

    def rapport(self) -> dict:
        return {
            "axes": [self.etat(a) for a in AXES],
            "journal": self.journal,
        }


def main(argv: list[str] | None = None) -> None:
    args = sys.argv[1:] if argv is None else argv
    cmd = args[0] if args else "rapport"
    if cmd == "decouvrir":
        if len(args) < 2:
            sys.exit("Usage: python3 jumeau.py decouvrir <nom_source>")
        decouvrir(args[1])
    else:
        j = Jumeau()
        j.charger_tout()
        print(json.dumps(j.rapport(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
