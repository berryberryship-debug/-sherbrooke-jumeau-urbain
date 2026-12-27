#!/usr/bin/env python3
"""
Module unifié Piston urbain & Bloc 27 (V3)
Projet : sherbrooke-jumeau-urbain
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Atmosphere:
    temperature_c: float = 20.0
    pressure_pa: float = 101325.0
    humidity: float = 0.5

    def air_density(self) -> float:
        r_spec = 287.05
        temp_k = self.temperature_c + 273.15
        humidity_clamped = max(0.0, min(1.0, self.humidity))
        return (self.pressure_pa / (r_spec * temp_k)) * (1.0 - 0.05 * humidity_clamped)


@dataclass
class Vehicle:
    speed_kmh: float
    mass_kg: float = 1500.0

    def speed_ms(self) -> float:
        return self.speed_kmh / 3.6


class AcousticField:
    def __init__(self, atmosphere: Atmosphere) -> None:
        self.atmosphere = atmosphere

    def speed_of_sound(self) -> float:
        return 331.3 + 0.606 * self.atmosphere.temperature_c

    def pressure_wave(self, vehicle: Vehicle) -> dict[str, float]:
        rho = self.atmosphere.air_density()
        v = vehicle.speed_ms()
        c = self.speed_of_sound()
        q_pa = 0.5 * rho * (v ** 2)
        return {
            "pression_dynamique_pa": q_pa,
            "nombre_mach": v / c if c else 0.0,
        }

    @staticmethod
    def geometric_spreading(distance_m: float) -> float:
        d = max(distance_m, 1e-3)
        return 1.0 / (4.0 * math.pi * (d ** 2))

    @staticmethod
    def resonance_index(frequency_hz: float) -> float:
        bandes = (30.0, 60.0, 400.0, 1000.0, 3000.0)
        score = sum(math.exp(-((frequency_hz - f) / 100.0) ** 2) for f in bandes)
        return min(score, 1.0)


class UrbanEnvironment:
    def __init__(self, absorption: float = 0.3, reflection: float = 0.7) -> None:
        self.absorption = max(0.0, min(1.0, absorption))
        self.reflection = max(0.0, min(1.0, reflection))

    def feedback_flux(self, incident_flux: float) -> float:
        return incident_flux * self.reflection * (1.0 - self.absorption)


class Bloc27Engine:
    def __init__(self, atmosphere: Atmosphere | None = None) -> None:
        self.atmosphere = atmosphere or Atmosphere()
        self.field = AcousticField(self.atmosphere)
        self.city = UrbanEnvironment()

    def simulate(
        self,
        temperature: float,
        pressure: float,
        humidity: float,
        speed: float,
        frequency: float,
        distance: float,
        reference_intensity_w_m2: float = 1.0,
    ) -> dict[str, float]:
        self.atmosphere.temperature_c = temperature
        self.atmosphere.pressure_pa = pressure
        self.atmosphere.humidity = humidity

        vehicle = Vehicle(speed)
        wave = self.field.pressure_wave(vehicle)
        spreading = self.field.geometric_spreading(distance)
        resonance = self.field.resonance_index(frequency)

        flux_recu = reference_intensity_w_m2 * spreading
        retour_urbain = self.city.feedback_flux(flux_recu)

        return {
            "temperature_c": temperature,
            "densite_air_kg_m3": self.atmosphere.air_density(),
            "vitesse_son_m_s": self.field.speed_of_sound(),
            "vitesse_vehicule_m_s": vehicle.speed_ms(),
            "pression_dynamique_pa": wave["pression_dynamique_pa"],
            "mach": wave["nombre_mach"],
            "flux_recu_relatif": flux_recu,
            "retour_urbain_relatif": retour_urbain,
            "indice_resonance": resonance,
        }


@dataclass
class CanyonUrbain:
    largeur_m: float = 18.0
    hauteur_m: float = 16.0
    longueur_m: float = 120.0
    porosite_laterale: float = 0.25

    @property
    def section_m2(self) -> float:
        return max(self.largeur_m * self.hauteur_m, 1e-3)

    @property
    def volume_m3(self) -> float:
        return self.section_m2 * self.longueur_m


@dataclass
class TraficPiston:
    debit_veh_h: float = 900.0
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

        blocage = min(0.85, max(0.01, trafic.surface_frontale_m2 / canyon.section_m2))
        debit_vol_veh = blocage * v_veh * trafic.surface_frontale_m2
        facteur_fuite = 1.0 - max(0.0, min(0.9, canyon.porosite_laterale))
        u_piston_ms = (debit_vol_veh / canyon.section_m2) * facteur_fuite

        delta_p_pa = 0.5 * rho * (u_piston_ms ** 2) * (1.0 + blocage)
        freq_passage_hz = trafic.debit_veh_h / 3600.0
        u_effectif_ms = math.hypot(vent_ambiant_ms, u_piston_ms)
        tau_renouvellement_s = canyon.longueur_m / max(u_effectif_ms, 1e-3)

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

    resultat_piston = moteur.simuler(
        canyon=canyon,
        trafic=trafic,
        vent_ambiant_ms=0.8,
        memoire_couche_m=0.75,
        temperature_c=29.0,
        humidite=0.50,
    )
    resultat_bloc27 = Bloc27Engine(moteur.atmosphere).simulate(
        temperature=29.0,
        pressure=101325.0,
        humidity=0.50,
        speed=40.0,
        frequency=400.0,
        distance=20.0,
    )

    payload = {
        "piston_urbain_v3": resultat_piston,
        "bloc27_reference": resultat_bloc27,
    }

    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "piston_urbain_v3.json"
    out_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
