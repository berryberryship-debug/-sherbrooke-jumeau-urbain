#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
URBAN-FOREST CARBON MODEL
=========================

Comparaison de l'accumulation du carbone dans les arbres
urbains et forestiers.

Objectifs :
- Tester l'effet d'une différence de CO2 atmosphérique.
- Modéliser la saturation de la réponse photosynthétique.
- Introduire les contraintes environnementales.
- Comparer le carbone accumulé dans la biomasse.
- Calculer le seuil auquel l'avantage urbain disparaît.

Modèle exploratoire : paramètres illustratifs, non mesures réelles.
"""

from dataclasses import dataclass


@dataclass
class Environment:
    name: str
    co2_ppm: float
    co_ppm: float
    stress_factor: float
    annual_carbon_reference: float


@dataclass
class ModelParameters:
    reference_co2: float = 420.0
    maximum_response: float = 0.30
    saturation_constant: float = 200.0
    years: int = 30


def co2_response(co2_ppm: float, params: ModelParameters) -> float:
    """Réponse relative saturante au CO2 (vaut 1 au CO2 de référence)."""
    delta = max(0.0, co2_ppm - params.reference_co2)
    return (
        1.0
        + params.maximum_response
        * delta
        / (delta + params.saturation_constant)
    )


def annual_carbon_accumulation(
    environment: Environment,
    params: ModelParameters,
) -> float:
    """Accumulation annuelle nette dans la biomasse (kg C)."""
    response = co2_response(environment.co2_ppm, params)
    return (
        environment.annual_carbon_reference
        * response
        * environment.stress_factor
    )


def carbon_stock(environment: Environment, params: ModelParameters) -> float:
    """Accumulation simplifiée sur plusieurs années (kg C)."""
    return annual_carbon_accumulation(environment, params) * params.years


def report(environment: Environment, params: ModelParameters) -> tuple[float, float]:
    response = co2_response(environment.co2_ppm, params)
    annual = annual_carbon_accumulation(environment, params)
    total = carbon_stock(environment, params)

    print(f"\n--- {environment.name} ---")
    print(f"CO2 atmosphérique : {environment.co2_ppm:.1f} ppm")
    print(f"CO atmosphérique  : {environment.co_ppm:.3f} ppm")
    print(f"Réponse CO2       : {response:.4f}")
    print(f"Facteur de stress : {environment.stress_factor:.2f}")
    print(f"Carbone annuel    : {annual:.3f} kg C")
    print(f"Carbone sur {params.years} ans : {total:.3f} kg C")

    return annual, total


def comparison(
    urban: Environment,
    forest: Environment,
    params: ModelParameters,
) -> dict[str, float]:
    urban_annual, urban_total = report(urban, params)
    forest_annual, forest_total = report(forest, params)

    print("\n========== COMPARAISON ==========")
    difference = urban_total - forest_total
    print(f"Différence annuelle : {urban_annual - forest_annual:.3f} kg C")
    print(f"Différence cumulée  : {difference:.3f} kg C")

    if difference > 0:
        print("Résultat : avantage urbain.")
    elif difference < 0:
        print("Résultat : avantage forestier.")
    else:
        print("Résultat : égalité.")

    urban_response = co2_response(urban.co2_ppm, params)
    forest_response = co2_response(forest.co2_ppm, params)

    if urban.annual_carbon_reference > 0:
        break_even = (
            forest.annual_carbon_reference
            * forest.stress_factor
            * forest_response
            / (urban.annual_carbon_reference * urban_response)
        )
        print(f"Stress urbain d'équilibre : {break_even:.4f}")

    return {
        "urban_annual": urban_annual,
        "forest_annual": forest_annual,
        "urban_total": urban_total,
        "forest_total": forest_total,
        "difference": difference,
    }


def run_tests() -> None:
    params = ModelParameters()

    assert co2_response(420, params) == 1.0
    assert co2_response(450, params) > 1.0
    assert co2_response(10000, params) < (1.0 + params.maximum_response)

    env = Environment("Test", 420, 0.1, 0.0, 20)
    assert annual_carbon_accumulation(env, params) == 0

    env = Environment("Test", 420, 0.1, 1.0, 20)
    assert carbon_stock(env, params) == 600

    print("5/5 TESTS OK")


def main() -> None:
    params = ModelParameters(
        reference_co2=420,
        maximum_response=0.30,
        saturation_constant=200,
        years=30,
    )

    urban = Environment(
        name="ARBRE URBAIN",
        co2_ppm=440,
        co_ppm=0.2,
        stress_factor=0.80,
        annual_carbon_reference=20,
    )

    forest = Environment(
        name="ARBRE FORESTIER",
        co2_ppm=420,
        co_ppm=0.05,
        stress_factor=1.00,
        annual_carbon_reference=20,
    )

    run_tests()
    comparison(urban, forest, params)

    print("\n========== INTERPRÉTATION ==========")
    print("Le CO2 augmente potentiellement l'assimilation.")
    print("Le stress environnemental peut réduire le gain.")
    print("Le CO n'est pas comptabilisé comme substrat.")
    print("\nModèle terminé.")


if __name__ == "__main__":
    main()
