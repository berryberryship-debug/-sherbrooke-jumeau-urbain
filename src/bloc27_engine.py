
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AXIOMS BASE LABS — Bloc 27 (V4)
Module : pression dynamique, propagation, couplage thermique
         et dissipation dans l'environnement urbain.

Extension thermodynamique inspirée de Prigogine :
- système ouvert ;
- flux incident et réfléchi ;
- absorption et dissipation ;
- production d'entropie associée à l'énergie absorbée.

La pression dynamique du véhicule et le champ acoustique
restent deux observables distinctes.

La géométrie de propagation est une approximation.
Ce module ne constitue pas une simulation CFD ou acoustique
géométriquement résolue.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass


R_SPECIFIC_AIR = 287.05
GAMMA_AIR = 1.4


def _finite(name: str, value: float) -> None:
    if not math.isfinite(float(value)):
        raise ValueError(f"{name} doit être fini.")


@dataclass
class Atmosphere:
    temperature_c: float = 20.0
    pressure_pa: float = 101325.0
    humidity: float = 0.5

    def validate(self) -> None:
        for name, value in (
            ("temperature_c", self.temperature_c),
            ("pressure_pa", self.pressure_pa),
            ("humidity", self.humidity),
        ):
            _finite(name, value)

        if self.temperature_c <= -273.15:
            raise ValueError("Température inférieure au zéro absolu.")

        if self.pressure_pa <= 0:
            raise ValueError("La pression doit être positive.")

    def air_density(self) -> float:
        self.validate()

        temp_k = self.temperature_c + 273.15
        humidity = max(0.0, min(1.0, self.humidity))

        # Approximation simplifiée de l'effet de l'humidité.
        # Une formulation avec pression partielle de vapeur est
        # nécessaire pour une densité métrologiquement précise.
        correction = 1.0 - 0.05 * humidity

        return (
            self.pressure_pa
            / (R_SPECIFIC_AIR * temp_k)
            * correction
        )

    def temperature_k(self) -> float:
        return self.temperature_c + 273.15


@dataclass
class Vehicle:
    speed_kmh: float
    mass_kg: float = 1500.0

    def __post_init__(self) -> None:
        _finite("speed_kmh", self.speed_kmh)
        _finite("mass_kg", self.mass_kg)

        if self.speed_kmh < 0:
            raise ValueError("La vitesse ne peut pas être négative.")

        if self.mass_kg <= 0:
            raise ValueError("La masse doit être positive.")

    def speed_ms(self) -> float:
        return self.speed_kmh / 3.6


class AcousticField:
    def __init__(self, atmosphere: Atmosphere) -> None:
        self.atmosphere = atmosphere

    def speed_of_sound(self) -> float:
        return 331.3 + 0.606 * self.atmosphere.temperature_c

    def pressure_wave(self, vehicle: Vehicle) -> dict[str, float]:
        rho = self.atmosphere.air_density()
        velocity = vehicle.speed_ms()
        sound_speed = self.speed_of_sound()

        dynamic_pressure = 0.5 * rho * velocity**2
        mach = velocity / sound_speed

        return {
            "pression_dynamique_pa": dynamic_pressure,
            "nombre_mach": mach,
        }

    @staticmethod
    def geometric_spreading(distance_m: float) -> float:
        """
        Facteur d'intensité relatif à une distance de référence
        de 1 m pour une source ponctuelle en champ libre.
        """
        _finite("distance_m", distance_m)

        if distance_m <= 0:
            raise ValueError("La distance doit être positive.")

        return 1.0 / (distance_m**2)

    @staticmethod
    def resonance_index(frequency_hz: float) -> float:
        _finite("frequency_hz", frequency_hz)

        if frequency_hz < 0:
            raise ValueError("La fréquence doit être positive ou nulle.")

        bands = (30.0, 60.0, 400.0, 1000.0, 3000.0)

        score = sum(
            math.exp(-((frequency_hz - band) / 100.0) ** 2)
            for band in bands
        )

        return min(score, 1.0)


class UrbanEnvironment:
    """
    Environnement urbain simplifié.

    absorption et reflection sont des fractions énergétiques.
    Leur somme doit être inférieure ou égale à 1.
    """

    def __init__(
        self,
        absorption: float = 0.3,
        reflection: float = 0.7,
    ) -> None:

        for name, value in (
            ("absorption", absorption),
            ("reflection", reflection),
        ):
            _finite(name, value)

        if not 0 <= absorption <= 1:
            raise ValueError("absorption doit être comprise entre 0 et 1.")

        if not 0 <= reflection <= 1:
            raise ValueError("reflection doit être comprise entre 0 et 1.")

        if absorption + reflection > 1.0 + 1e-12:
            raise ValueError(
                "La somme absorption + réflexion ne peut dépasser 1."
            )

        self.absorption = float(absorption)
        self.reflection = float(reflection)

    def energy_partition(
        self,
        incident_intensity: float,
    ) -> dict[str, float]:

        _finite("incident_intensity", incident_intensity)

        if incident_intensity < 0:
            raise ValueError("L'intensité incidente ne peut être négative.")

        absorbed = incident_intensity * self.absorption
        reflected = incident_intensity * self.reflection
        transmitted = incident_intensity * (
            1.0 - self.absorption - self.reflection
        )

        return {
            "incident": incident_intensity,
            "absorbed": absorbed,
            "reflected": reflected,
            "transmitted": transmitted,
        }

    def feedback_flux(self, incident_flux: float) -> float:
        return self.energy_partition(incident_flux)["reflected"]


class Bloc27Engine:
    def __init__(
        self,
        absorption: float = 0.3,
        reflection: float = 0.7,
    ) -> None:

        self.atmosphere = Atmosphere()
        self.field = AcousticField(self.atmosphere)

        self.city = UrbanEnvironment(
            absorption=absorption,
            reflection=reflection,
        )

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

        values = {
            "temperature": temperature,
            "pressure": pressure,
            "humidity": humidity,
            "speed": speed,
            "frequency": frequency,
            "distance": distance,
            "reference_intensity_w_m2": reference_intensity_w_m2,
        }

        for name, value in values.items():
            _finite(name, value)

        if reference_intensity_w_m2 < 0:
            raise ValueError("L'intensité de référence doit être positive.")

        self.atmosphere.temperature_c = temperature
        self.atmosphere.pressure_pa = pressure
        self.atmosphere.humidity = humidity
        self.atmosphere.validate()

        vehicle = Vehicle(speed)

        wave = self.field.pressure_wave(vehicle)
        spreading = self.field.geometric_spreading(distance)
        resonance = self.field.resonance_index(frequency)

        # Intensité de référence définie à 1 m.
        # Le facteur géométrique est donc sans dimension.
        incident_intensity = (
            reference_intensity_w_m2 * spreading
        )

        partition = self.city.energy_partition(
            incident_intensity
        )

        temperature_k = self.atmosphere.temperature_k()

        # Production d'entropie surfacique associée à l'absorption.
        # Hypothèse : l'énergie absorbée est finalement dissipée
        # thermiquement à la température locale.
        entropy_production_rate = (
            partition["absorbed"] / temperature_k
        )

        energy_closure = (
            partition["absorbed"]
            + partition["reflected"]
            + partition["transmitted"]
        )

        return {
            "temperature_c": temperature,
            "temperature_k": temperature_k,
            "densite_air_kg_m3": self.atmosphere.air_density(),
            "vitesse_son_m_s": self.field.speed_of_sound(),
            "vitesse_vehicule_m_s": vehicle.speed_ms(),
            "pression_dynamique_pa": wave["pression_dynamique_pa"],
            "mach": wave["nombre_mach"],
            "intensite_incidente_w_m2": incident_intensity,
            "intensite_absorbee_w_m2": partition["absorbed"],
            "intensite_reflechie_w_m2": partition["reflected"],
            "intensite_transmise_w_m2": partition["transmitted"],
            "production_entropie_w_m2_k": entropy_production_rate,
            "indice_resonance": resonance,
            "facteur_propagation": spreading,
            "bilan_energetique_w_m2": energy_closure,
        }


if __name__ == "__main__":
    engine = Bloc27Engine()

    result = engine.simulate(
        temperature=28.0,
        pressure=101325.0,
        humidity=0.45,
        speed=40.0,
        frequency=400.0,
        distance=20.0,
    )

    print(
        json.dumps(
            result,
            indent=2,
            ensure_ascii=False,
        )
    )
