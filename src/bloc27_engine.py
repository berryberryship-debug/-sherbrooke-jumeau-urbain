#!/usr/bin/env python3
"""Bloc 27 (V3) : pression dynamique, propagation et couplage vent/température."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass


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
    def __init__(self) -> None:
        self.atmosphere = Atmosphere()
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


if __name__ == "__main__":
    engine = Bloc27Engine()
    print(json.dumps(engine.simulate(28.0, 101325.0, 0.45, 40.0, 400.0, 20.0), indent=2, ensure_ascii=False))
