#!/usr/bin/env python3
"""
Piston urbain V3 — Modèle réduit de pompage aéraulique induit par le trafic
Projet : sherbrooke-jumeau-urbain
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

from bloc27_engine import Atmosphere, Vehicle


@dataclass
class CanyonUrbain:
    largeur_m: float = 18.0
    hauteur_m: float = 16.0
    longueur_m: float = 120.0
    porosite_laterale: float = 0.25  # intersections, cours, écarts de toiture

    @property
    def section_m2(self) -> float:
        return max(self.largeur_m * self.hauteur_m, 1e-3)

    @property
    def volume_m3(self) -> float:
        return self.section_m2 * self.longueur_m


@dataclass
class TraficPiston:
    debit_veh_h: float = 900.0        # véhicules / heure dans le couloir
    vitesse_kmh: float = 40.0
    surface_frontale_m2: float = 2.2
    longueur_veh_m: float = 4.5

    @property
    def vitesse_ms(self) -> float:
        return self.vitesse_kmh / 3.6

    @property
    def espacement_m(self) -> float:
        debit_s = max(self.debit_veh_h / 3600.0, 1e-6)
        return self.vitesse_ms / debit_s


class PistonUrbainV3:
    def __init__(self, atmosphere: Atmosphere | None = None) -> None:
        self.atmosphere = atmosphere or Atmosphere()

    def simuler(
        self,
        canyon: CanyonUrbain,
        trafic: TraficPiston,
        vent_ambiant_ms: float = 1.2,
        memoire_couche_m: float = 0.6,
        temperature_c: float = 28.0,
        humidite: float = 0.45,
    ) -> dict[str, float | str]:
        self.atmosphere.temperature_c = temperature_c
        self.atmosphere.humidity = humidite

        rho = self.atmosphere.air_density()
        veh = Vehicle(speed_kmh=trafic.vitesse_kmh)
        v_veh = veh.speed_ms()

        # Facteur de blocage borné (évite les singularités si un canyon étroit est passé)
        blocage = min(0.85, max(0.01, trafic.surface_frontale_m2 / canyon.section_m2))

        # Vitesse axiale induite (approximation de pompage volumétrique avec fuites)
        debit_vol_veh = blocage * v_veh * trafic.surface_frontale_m2
        facteur_fuite = 1.0 - max(0.0, min(0.9, canyon.porosite_laterale))
        u_piston_ms = (debit_vol_veh / canyon.section_m2) * facteur_fuite

        # Pulsation de pression dynamique effective
        delta_p_pa = 0.5 * rho * (u_piston_ms ** 2) * (1.0 + blocage)

        # Fréquence de passage et temps de renouvellement effectif du tronçon
        freq_passage_hz = trafic.debit_veh_h / 3600.0
        u_effectif_ms = math.hypot(vent_ambiant_ms, u_piston_ms)
        tau_renouvellement_s = canyon.longueur_m / max(u_effectif_ms, 1e-3)

        # Couplage vers les axes (borné, sans prétendre remplacer une CFD 3D)
        gain_brassage_u = min(1.0, u_piston_ms / max(vent_ambiant_ms + 0.25, 0.25))
        reduction_memoire_m = max(0.0, min(1.0, 1.0 - 0.35 * gain_brassage_u)) * memoire_couche_m

        regime = "piston_dominant" if u_piston_ms > vent_ambiant_ms else "vent_dominant"

        return {
            "version": "V3",
            "regime": regime,
            "densite_air_kg_m3": round(rho, 4),
            "blocage_section": round(blocage, 4),
            "espacement_veh_m": round(trafic.espacement_m, 2),
            "frequence_passage_hz": round(freq_passage_hz, 4),
            "u_piston_m_s": round(u_piston_ms, 4),
            "u_effectif_m_s": round(u_effectif_ms, 4),
            "delta_p_pa": round(delta_p_pa, 4),
            "tau_renouvellement_s": round(tau_renouvellement_s, 2),
            "gain_brassage_U": round(gain_brassage_u, 4),
            "memoire_couche_M_post_piston": round(reduction_memoire_m, 4),
        }


def main() -> None:
    moteur = PistonUrbainV3()
    canyon = CanyonUrbain(largeur_m=18.0, hauteur_m=16.0, longueur_m=120.0, porosite_laterale=0.25)
    trafic = TraficPiston(debit_veh_h=1200.0, vitesse_kmh=40.0)

    resultat = moteur.simuler(
        canyon=canyon,
        trafic=trafic,
        vent_ambiant_ms=0.8,
        memoire_couche_m=0.75,
        temperature_c=29.0,
        humidite=0.50,
    )

    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "piston_urbain_v3.json"
    out_file.write_text(json.dumps(resultat, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(resultat, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
