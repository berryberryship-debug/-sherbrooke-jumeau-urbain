"""
AXIOMS BASE LABS
BLOC 27 - Acoustic Environmental Field Simulator v1.0

Auteur : Xio
Objectif :
Simulation exploratoire des interactions :
- dynamique véhicule
- milieu gazeux
- propagation acoustique
- résonance urbaine
- perception spectrale

Ce modèle est phénoménologique.
"""

from dataclasses import dataclass
import json
import math


@dataclass
class Atmosphere:
    temperature_c: float = 20.0
    pressure_pa: float = 101325.0
    humidity: float = 0.5

    def air_density(self) -> float:
        """Approximation gaz parfait avec correction simplifiée d'humidité."""
        R = 287.05
        T = self.temperature_c + 273.15
        rho = self.pressure_pa / (R * T)
        rho *= 1.0 - 0.05 * self.humidity
        return rho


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
        T = self.atmosphere.temperature_c
        return 331.3 + (0.606 * T)

    def pressure_wave(self, vehicle: Vehicle) -> dict[str, float]:
        """Estimation simplifiée d'une perturbation de pression (non CFD)."""
        rho = self.atmosphere.air_density()
        v = vehicle.speed_ms()
        c = self.speed_of_sound()
        return {
            "pression_dynamique_pa": 0.5 * rho * v**2,
            "nombre_mach": v / c,
        }

    def propagation_distance(self, distance: float) -> float:
        """Perte géométrique sphérique simplifiée."""
        return 1.0 / (4.0 * math.pi * distance**2)

    def resonance_index(self, frequency: float) -> float:
        """Indice de proximité d'une fréquence cible."""
        frequences_sensibles = [30, 60, 400, 1000, 3000]
        score = sum(math.exp(-((abs(frequency - f) / 100.0) ** 2)) for f in frequences_sensibles)
        return min(score, 1.0)


class UrbanEnvironment:

    def __init__(self, absorption: float = 0.3, reflection: float = 0.7) -> None:
        self.absorption = absorption
        self.reflection = reflection

    def acoustic_feedback(self, sound: float) -> float:
        """Retour d'énergie par surfaces urbaines."""
        return sound * self.reflection * (1.0 - self.absorption)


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
    ) -> dict[str, float]:
        self.atmosphere.temperature_c = temperature
        self.atmosphere.pressure_pa = pressure
        self.atmosphere.humidity = humidity

        vehicle = Vehicle(speed)
        wave = self.field.pressure_wave(vehicle)
        propagation = self.field.propagation_distance(distance)
        resonance = self.field.resonance_index(frequency)

        received_energy = wave["pression_dynamique_pa"] * propagation
        urban_feedback = self.city.acoustic_feedback(received_energy)

        return {
            "temperature": temperature,
            "densite_air": self.atmosphere.air_density(),
            "vitesse_son": self.field.speed_of_sound(),
            "vitesse_vehicle_ms": vehicle.speed_ms(),
            "pression_pa": wave["pression_dynamique_pa"],
            "mach": wave["nombre_mach"],
            "energie_recue": received_energy,
            "retour_urbain": urban_feedback,
            "indice_resonance": resonance,
        }


if __name__ == "__main__":
    moteur = Bloc27Engine()
    simulation = moteur.simulate(
        temperature=28.0,
        pressure=101325.0,
        humidity=0.45,
        speed=40.0,
        frequency=400.0,
        distance=20.0,
    )
    print("\n=== RESULTAT BLOC 27 ===\n")
    print(json.dumps(simulation, indent=4, ensure_ascii=False))
