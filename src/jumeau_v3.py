#!/usr/bin/env python3
"""Orchestrateur V3 : audite resources.json, branche RSQAQ si présent et exporte results/audit_v3.json."""

from __future__ import annotations

import json
from pathlib import Path

from bloc27_engine import Bloc27Engine
from precursor_master_pipeline import executer_sur_csv_rsqaq

AXES = ["T", "U", "tau", "C", "M", "R"]


def run_v3(cfg_path: str = "resources.json", rsqaq_csv: str = "C_horaire_sherbrooke.csv") -> dict:
    cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    par_axe = {a: [] for a in AXES}

    for nom, meta in cfg.items():
        axe = meta.get("axe")
        if axe in par_axe:
            par_axe[axe].append({
                "source": nom,
                "fmt": meta.get("fmt"),
                "portee": meta.get("portee"),
                "url_presente": bool(meta.get("url")),
                "statut": meta.get("statut", "NON_VERIFIE"),
            })

    rsqaq_diag = executer_sur_csv_rsqaq(rsqaq_csv)
    bloc27_sample = Bloc27Engine().simulate(28.0, 101325.0, 0.45, 40.0, 400.0, 20.0)

    axes_etat = {}
    for axe in AXES:
        entries = par_axe[axe]
        if axe == "C" and rsqaq_diag.get("statut") == "OK":
            axes_etat[axe] = "OK_SPECTRAL"
        elif any(e["url_presente"] for e in entries):
            axes_etat[axe] = "PRET_TELECHARGEMENT"
        elif entries:
            axes_etat[axe] = "INCOMPLET_OU_MANUEL"
        else:
            axes_etat[axe] = "ABSENT"

    rapport = {
        "version": "V3",
        "axes_etat": axes_etat,
        "sources_par_axe": par_axe,
        "c_horaire_diagnostic": rsqaq_diag,
        "bloc27_reference_exploratoire": bloc27_sample,
    }

    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "audit_v3.json"
    out_file.write_text(json.dumps(rapport, indent=2, ensure_ascii=False), encoding="utf-8")
    return rapport


if __name__ == "__main__":
    print(json.dumps(run_v3(), indent=2, ensure_ascii=False))
