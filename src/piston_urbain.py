
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
PISTON URBAIN — MOTEUR UNIFIÉ V27
Projet : sherbrooke-jumeau-urbain

Architecture :
    1. Atmosphère et propriétés de l'air
    2. Géométrie du canyon urbain
    3. Trafic et piston mécanique
    4. Dynamique phénoménologique A -> B
    5. Cohérence directionnelle du trafic
    6. Couplage piston / pression acoustique
    7. Propagation spatiale 2D
    8. Bloc 27 : retour acoustique urbain
    9. Historique temporel et indicateurs
   10. Validation et exports

Le modèle est un prototype numérique exploratoire.
Il ne constitue pas une simulation CFD complète.

Les coefficients phénoménologiques et de couplage ne sont
pas des constantes universelles et nécessitent une calibration.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ============================================================
# 1. OUTILS NUMÉRIQUES
# ============================================================

EPS = 1e-12


def borner(
    valeur: float,
    minimum: float,
    maximum: float,
) -> float:
    return max(minimum, min(maximum, valeur))


def valeur_finie(
    valeur: float,
    nom: str,
) -> float:
    resultat = float(valeur)

    if not math.isfinite(resultat):
        raise ValueError(f"{nom} doit être fini.")

    return resultat


def json_safe(objet: Any) -> Any:

    if isinstance(objet, dict):
        return {
            str(k): json_safe(v)
            for k, v in objet.items()
        }

    if isinstance(objet, (list, tuple)):
        return [json_safe(v) for v in objet]

    if isinstance(objet, np.ndarray):
        return objet.tolist()

    if isinstance(objet, np.generic):
        return objet.item()

    if isinstance(objet, float) and not math.isfinite(objet):
        return None

    return objet


# ============================================================
# 2. ATMOSPHÈRE
# ============================================================

@dataclass
class Atmosphere:

    temperature_c: float = 20.0
    pressure_pa: float = 101325.0
    humidity: float = 0.5

    def temperature_k(self) -> float:

        return self.temperature_c + 273.15

    def air_density(self) -> float:

        r_spec = 287.05
        temp_k = self.temperature_k()

        if temp_k <= 0.0:
            raise ValueError("Température absolue invalide.")

        if self.pressure_pa <= 0.0:
            raise ValueError("Pression atmosphérique invalide.")

        humidity = borner(self.humidity, 0.0, 1.0)

        # Approximation simplifiée de densité.
        return (
            self.pressure_pa / (r_spec * temp_k)
        ) * (1.0 - 0.05 * humidity)

    def speed_of_sound(self) -> float:

        return 331.3 + 0.606 * self.temperature_c


# ============================================================
# 3. VÉHICULES ET TRAFIC
# ============================================================

@dataclass
class Vehicle:

    speed_kmh: float
    mass_kg: float = 1500.0
    frontal_area_m2: float = 2.2
    length_m: float = 4.5

    @property
    def speed_ms(self) -> float:

        return self.speed_kmh / 3.6


@dataclass
class TraficPiston:

    debit_veh_h: float = 900.0
    vitesse_kmh: float = 40.0

    surface_frontale_m2: float = 2.2
    longueur_veh_m: float = 4.5

    masse_veh_kg: float = 1500.0

    @property
    def vitesse_ms(self) -> float:

        return self.vitesse_kmh / 3.6

    @property
    def debit_veh_s(self) -> float:

        return max(self.debit_veh_h, 0.0) / 3600.0

    @property
    def espacement_m(self) -> float:

        if self.debit_veh_s <= EPS:
            return float("inf")

        return self.vitesse_ms / self.debit_veh_s

    @property
    def densite_lineaire_veh_m(self) -> float:

        return 1.0 / max(self.espacement_m, EPS)


# ============================================================
# 4. GÉOMÉTRIE DU CANYON URBAIN
# ============================================================

@dataclass
class CanyonUrbain:

    largeur_m: float = 18.0
    hauteur_m: float = 16.0
    longueur_m: float = 120.0

    porosite_laterale: float = 0.25

    orientation_deg: float = 0.0

    @property
    def section_m2(self) -> float:

        return max(
            self.largeur_m * self.hauteur_m,
            EPS,
        )

    @property
    def volume_m3(self) -> float:

        return self.section_m2 * self.longueur_m

    @property
    def porosite(self) -> float:

        return borner(self.porosite_laterale, 0.0, 0.9)


# ============================================================
# 5. DYNAMIQUE PHÉNOMÉNOLOGIQUE A -> B
# ============================================================

@dataclass
class ParametresIntentionnels:

    # Linéarité de l'itinéraire.
    linearite_itineraire: float = 0.90

    # Anticipation directionnelle.
    anticipation_directionnelle: float = 0.75

    # Continuité de l'orientation.
    continuite_directionnelle: float = 0.85

    # Dispersion angulaire des trajectoires.
    dispersion_angulaire_deg: float = 8.0

    # Intensité du couplage exploratoire.
    coefficient_intentionnel: float = 0.20


class DynamiqueIntentionnelleTrajectoire:

    """
    Module phénoménologique.

    Représente l'organisation directionnelle du déplacement :
        A -> B

    La motivation et l'anticipation sont représentées par
    des paramètres exploratoires, pas par des mesures directes
    de l'état mental des conducteurs.
    """

    def __init__(
        self,
        params: ParametresIntentionnels | None = None,
    ) -> None:

        self.params = params or ParametresIntentionnels()

    def calculer(self) -> dict[str, float]:

        p = self.params

        linearite = borner(
            p.linearite_itineraire,
            0.0,
            1.0,
        )

        anticipation = borner(
            p.anticipation_directionnelle,
            0.0,
            1.0,
        )

        continuite = borner(
            p.continuite_directionnelle,
            0.0,
            1.0,
        )

        dispersion = max(
            0.0,
            p.dispersion_angulaire_deg,
        )

        # Réduction de la dispersion relative.
        # Une voie linéaire favorise une orientation
        # géométriquement plus cohérente.
        dispersion_normalisee = math.exp(
            -dispersion / 45.0
        )

        coherence = (
            linearite
            * anticipation
            * continuite
            * dispersion_normalisee
        )

        coefficient = borner(
            p.coefficient_intentionnel,
            0.0,
            1.0,
        )

        organisation_directionnelle = (
            1.0
            + coefficient * coherence
        )

        return {
            "linearite_itineraire": linearite,
            "anticipation_directionnelle": anticipation,
            "continuite_directionnelle": continuite,
            "dispersion_angulaire_deg": dispersion,
            "dispersion_normalisee": dispersion_normalisee,
            "coherence_directionnelle": coherence,
            "organisation_directionnelle": organisation_directionnelle,
        }


# ============================================================
# 6. CHAMP ACOUSTIQUE ET BLOC 27
# ============================================================

class AcousticField:

    def __init__(
        self,
        atmosphere: Atmosphere,
    ) -> None:

        self.atmosphere = atmosphere

    def pressure_wave(
        self,
        vehicle: Vehicle,
    ) -> dict[str, float]:

        rho = self.atmosphere.air_density()

        velocity = vehicle.speed_ms
        sound_speed = self.atmosphere.speed_of_sound()

        dynamic_pressure = (
            0.5 * rho * velocity**2
        )

        mach = (
            velocity / sound_speed
            if sound_speed > 0.0 else 0.0
        )

        return {
            "pression_dynamique_pa": dynamic_pressure,
            "nombre_mach": mach,
        }

    @staticmethod
    def geometric_spreading(
        distance_m: float,
    ) -> float:

        distance = max(distance_m, 1e-3)

        return 1.0 / (
            4.0 * math.pi * distance**2
        )

    @staticmethod
    def resonance_index(
        frequency_hz: float,
    ) -> float:

        bandes = (
            30.0,
            60.0,
            400.0,
            1000.0,
            3000.0,
        )

        score = sum(
            math.exp(
                -((frequency_hz - f) / 100.0)**2
            )
            for f in bandes
        )

        return min(score, 1.0)


class UrbanEnvironment:

    def __init__(
        self,
        absorption: float = 0.3,
        reflection: float = 0.7,
    ) -> None:

        self.absorption = borner(
            absorption,
            0.0,
            1.0,
        )

        self.reflection = borner(
            reflection,
            0.0,
            1.0,
        )

    def feedback_flux(
        self,
        incident_flux: float,
    ) -> float:

        return (
            incident_flux
            * self.reflection
            * (1.0 - self.absorption)
        )


class Bloc27Engine:

    def __init__(
        self,
        atmosphere: Atmosphere,
    ) -> None:

        self.atmosphere = atmosphere

        self.field = AcousticField(atmosphere)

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

        spreading = self.field.geometric_spreading(
            distance
        )

        resonance = self.field.resonance_index(
            frequency
        )

        flux_received = (
            reference_intensity_w_m2 * spreading
        )

        urban_return = self.city.feedback_flux(
            flux_received
        )

        return {
            "temperature_c": temperature,
            "densite_air_kg_m3": self.atmosphere.air_density(),
            "vitesse_son_m_s": self.atmosphere.speed_of_sound(),
            "vitesse_vehicule_m_s": vehicle.speed_ms,
            "pression_dynamique_pa": wave["pression_dynamique_pa"],
            "mach": wave["nombre_mach"],
            "flux_recu_relatif": flux_received,
            "retour_urbain_relatif": urban_return,
            "indice_resonance": resonance,
        }


# ============================================================
# 7. MOTEUR PRINCIPAL DU PISTON URBAIN
# ============================================================

class PistonUrbain:

    def __init__(
        self,
        atmosphere: Atmosphere | None = None,
        intention: ParametresIntentionnels | None = None,
    ) -> None:

        self.atmosphere = atmosphere or Atmosphere()

        self.intention = (
            DynamiqueIntentionnelleTrajectoire(intention)
        )

        self.derniers_resultats: dict[str, Any] = {}

    def simuler(
        self,
        canyon: CanyonUrbain,
        trafic: TraficPiston,
        vent_ambiant_ms: float = 1.2,
        memoire_couche_m: float = 0.6,
        temperature_c: float = 28.0,
        humidite: float = 0.45,
    ) -> dict[str, Any]:

        self.atmosphere.temperature_c = temperature_c
        self.atmosphere.humidity = humidite

        rho = self.atmosphere.air_density()

        v_vehicle = trafic.vitesse_ms

        # ----------------------------------------------------
        # Blocage géométrique
        # ----------------------------------------------------

        blocage = borner(
            trafic.surface_frontale_m2 / canyon.section_m2,
            0.01,
            0.85,
        )

        # ----------------------------------------------------
        # Débit volumique induit
        # ----------------------------------------------------

        debit_volumique = (
            blocage
            * v_vehicle
            * trafic.surface_frontale_m2
        )

        facteur_fuite = (
            1.0 - canyon.porosite
        )

        # ----------------------------------------------------
        # Dynamique phénoménologique
        # ----------------------------------------------------

        intention = self.intention.calculer()

        organisation = intention[
            "organisation_directionnelle"
        ]

        # Le facteur intentionnel agit uniquement comme
        # correction exploratoire du débit effectif.
        # Il ne représente pas une force physique mesurée.
        debit_volumique_effectif = (
            debit_volumique
            * facteur_fuite
            * organisation
        )

        u_piston = (
            debit_volumique_effectif
            / canyon.section_m2
        )

        # ----------------------------------------------------
        # Pression dynamique induite
        # ----------------------------------------------------

        delta_p = (
            0.5
            * rho
            * u_piston**2
            * (1.0 + blocage)
        )

        # ----------------------------------------------------
        # Trafic et renouvellement
        # ----------------------------------------------------

        frequence_passage = trafic.debit_veh_s

        espacement = trafic.espacement_m

        u_effectif = math.hypot(
            vent_ambiant_ms,
            u_piston,
        )

        tau_renouvellement = (
            canyon.longueur_m
            / max(u_effectif, 1e-3)
        )

        gain_brassage = min(
            1.0,
            u_piston / max(
                vent_ambiant_ms + 0.25,
                0.25,
            ),
        )

        reduction_memoire = (
            borner(
                1.0 - 0.35 * gain_brassage,
                0.0,
                1.0,
            )
            * memoire_couche_m
        )

        regime = (
            "piston_dominant"
            if u_piston > vent_ambiant_ms
            else "vent_dominant"
        )

        resultats = {
            "version": "PISTON_URBAIN_V27",
            "regime": regime,
            "densite_air_kg_m3": rho,
            "blocage_section": blocage,
            "debit_volumique_m3_s": debit_volumique_effectif,
            "espacement_veh_m": espacement,
            "frequence_passage_hz": frequence_passage,
            "u_piston_m_s": u_piston,
            "u_effectif_m_s": u_effectif,
            "delta_p_pa": delta_p,
            "tau_renouvellement_s": tau_renouvellement,
            "gain_brassage": gain_brassage,
            "memoire_couche_post_piston_m": reduction_memoire,
            "intention_directionnelle": intention,
        }

        self.derniers_resultats = resultats

        return resultats


# ============================================================
# 8. GRILLE SPATIALE DE SHERBROOKE
# ============================================================

@dataclass
class ParametresGrille:

    nx: int = 120
    ny: int = 120

    longueur_terrain_m: float = 3000.0

    largeur_rue_m: float = 80.0

    friction_batiments: float = 0.8
    reduction_friction_rue: float = 0.7


def generer_grille_sherbrooke(
    params: ParametresGrille,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:

    nx = params.nx
    ny = params.ny

    if nx < 16 or ny < 16:
        raise ValueError("Grille trop petite.")

    longueur = params.longueur_terrain_m

    x = np.linspace(
        -longueur / 2.0,
        longueur / 2.0,
        nx,
    )

    y = np.linspace(
        -longueur / 2.0,
        longueur / 2.0,
        ny,
    )

    X, Y = np.meshgrid(
        x,
        y,
        indexing="ij",
    )

    friction = np.ones(
        (nx, ny),
        dtype=float,
    ) * params.friction_batiments

    largeur = max(
        params.largeur_rue_m,
        1e-3,
    )

    rue = np.exp(
        -(Y**2) / (2.0 * (largeur / 2.0)**2)
    )

    friction -= (
        rue * params.reduction_friction_rue
    )

    friction = np.clip(
        friction,
        0.05,
        1.0,
    )

    return friction, X, Y


# ============================================================
# 9. PROPAGATION SPATIALE DE PRESSION 2D
# ============================================================

@dataclass
class ParametresPropagation:

    nx: int = 120
    ny: int = 120

    longueur_terrain_m: float = 3000.0

    dt_s: float = 0.05
    vitesse_son_m_s: float = 343.0

    etapes: int = 150

    epaisseur_absorbante: int = 12

    amortissement_batiments: float = 0.02

    coefficient_couplage: float = 0.02

    largeur_source_cellules: float = 1.5

    source_initiale_x: float = 0.10

    direction_source: float = 1.0


class PropagationPiston2D:

    def __init__(
        self,
        params: ParametresPropagation | None = None,
    ) -> None:

        self.params = params or ParametresPropagation()

        grille = ParametresGrille(
            nx=self.params.nx,
            ny=self.params.ny,
            longueur_terrain_m=self.params.longueur_terrain_m,
        )

        (
            self.friction,
            self.X,
            self.Y,
        ) = generer_grille_sherbrooke(grille)

        self.nx = self.params.nx
        self.ny = self.params.ny

        self.dx = float(
            self.X[1, 0] - self.X[0, 0]
        )

        self.dy = float(
            self.Y[0, 1] - self.Y[0, 0]
        )

        self.dt = self.params.dt_s
        self.c = self.params.vitesse_son_m_s

        if self.dt <= 0.0 or self.c <= 0.0:
            raise ValueError("Paramètres temporels invalides.")

        # Condition CFL du schéma explicite 2D.
        self.cfl_x = self.c * self.dt / self.dx
        self.cfl_y = self.c * self.dt / self.dy

        self.cfl = (
            self.cfl_x**2
            + self.cfl_y**2
        )

        if self.cfl > 1.0:
            raise ValueError(
                f"Instabilité CFL : {self.cfl:.4f}"
            )

        self.P = np.zeros(
            (self.nx, self.ny),
            dtype=float,
        )

        self.P_prev = np.zeros_like(self.P)

        self.masque_absorbant = (
            self._creer_masque_absorbant()
        )

        self.historique_max: list[float] = []

        self.historique_source: list[int] = []

    def _creer_masque_absorbant(self) -> np.ndarray:

        ep = self.params.epaisseur_absorbante

        if ep < 1 or ep * 2 >= min(self.nx, self.ny):
            raise ValueError("Épaisseur absorbante invalide.")

        bord = np.ones(
            (self.nx, self.ny),
            dtype=float,
        )

        rampe = np.linspace(
            0.0,
            1.0,
            ep,
        )

        bord[:ep, :] *= rampe[:, None]
        bord[-ep:, :] *= rampe[::-1, None]

        bord[:, :ep] *= rampe[None, :]
        bord[:, -ep:] *= rampe[None, ::-1]

        return 0.92 + 0.08 * bord

    def reinitialiser(self) -> None:

        self.P.fill(0.0)
        self.P_prev.fill(0.0)

        self.historique_max.clear()
        self.historique_source.clear()

    def simuler(
        self,
        vitesse_piston_ms: float,
        pression_dynamique_pa: float,
        coherence_directionnelle: float = 1.0,
    ) -> dict[str, float]:

        vitesse = valeur_finie(
            vitesse_piston_ms,
            "vitesse_piston_ms",
        )

        pression = valeur_finie(
            pression_dynamique_pa,
            "pression_dynamique_pa",
        )

        coherence = borner(
            coherence_directionnelle,
            0.0,
            1.0,
        )

        if vitesse < 0.0 or pression < 0.0:
            raise ValueError("Source physique négative.")

        self.reinitialiser()

        source_initiale = int(
            self.nx * self.params.source_initiale_x
        )

        source_y = self.ny // 2

        vitesse_index = (
            vitesse
            * self.dt
            / self.dx
        )

        direction = (
            1.0
            if self.params.direction_source >= 0
            else -1.0
        )

        # Amplitude de forçage relative.
        amplitude = (
            pression
            * self.params.coefficient_couplage
        )

        sigma = max(
            self.params.largeur_source_cellules,
            0.5,
        )

        y_indices = np.arange(self.ny)

        profil_source = np.exp(
            -0.5 * ((y_indices - source_y) / sigma)**2
        )

        # Cohérence directionnelle :
        # modulation exploratoire de la distribution spatiale
        # de la source, sans création d'une force indépendante.
        profil_source *= (
            0.75 + 0.25 * coherence
        )

        for step in range(self.params.etapes):

            source_x = (
                source_initiale
                + direction * step * vitesse_index
            )

            laplacien = np.zeros_like(self.P)

            laplacien[1:-1, 1:-1] = (

                (
                    self.P[2:, 1:-1]
                    - 2.0 * self.P[1:-1, 1:-1]
                    + self.P[:-2, 1:-1]
                ) / self.dx**2

                +

                (
                    self.P[1:-1, 2:]
                    - 2.0 * self.P[1:-1, 1:-1]
                    + self.P[1:-1, :-2]
                ) / self.dy**2
            )

            next_pressure = (
                2.0 * self.P
                - self.P_prev
                + (self.c * self.dt)**2 * laplacien
            )

            damping = (
                1.0
                - self.params.amortissement_batiments
                * self.friction
            )

            next_pressure *= damping

            next_pressure *= self.masque_absorbant

            source_index = int(round(source_x))

            if 1 <= source_index < self.nx - 1:

                next_pressure[source_index, :] += (
                    amplitude * profil_source
                )

            self.P_prev, self.P = (
                self.P,
                next_pressure,
            )

            self.historique_max.append(
                float(np.max(np.abs(self.P)))
            )

            self.historique_source.append(
                source_index
            )

        return {
            "pression_max_relative": float(
                np.max(np.abs(self.P))
            ),
            "pression_min_relative": float(
                np.min(self.P)
            ),
            "pression_moyenne_relative": float(
                np.mean(self.P)
            ),
            "amplitude_source_relative": amplitude,
            "vitesse_source_ms": vitesse,
            "coherence_directionnelle": coherence,
            "cfl_x": self.cfl_x,
            "cfl_y": self.cfl_y,
            "cfl_2d": self.cfl,
            "temps_simulation_s": (
                self.params.etapes * self.dt
            ),
        }

    def exporter_carte(
        self,
        chemin: str = "results/piston_urbain_carte_2d.png",
    ) -> str:

        output = Path(chemin)
        output.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        fig, ax = plt.subplots(
            figsize=(11, 8),
        )

        image = ax.imshow(
            self.P.T,
            extent=[
                float(self.X.min()),
                float(self.X.max()),
                float(self.Y.min()),
                float(self.Y.max()),
            ],
            origin="lower",
            cmap="seismic",
            aspect="equal",
        )

        ax.contour(
            self.X,
            self.Y,
            self.friction,
            levels=5,
            alpha=0.3,
            linewidths=0.7,
        )

        ax.axhline(
            0.0,
            color="white",
            linestyle="--",
            alpha=0.4,
            label="Axe est-ouest",
        )

        if self.historique_source:

            idx = self.historique_source[-1]

            if 0 <= idx < self.nx:

                ax.plot(
                    self.X[idx, self.ny // 2],
                    0.0,
                    "ko",
                    markersize=6,
                    label="Source piston",
                )

        ax.set_title(
            "Sherbrooke — Piston urbain et propagation 2D"
        )

        ax.set_xlabel("Est-Ouest (m)")
        ax.set_ylabel("Nord-Sud (m)")

        ax.legend()

        fig.colorbar(
            image,
            ax=ax,
            label="Pression relative",
        )

        plt.tight_layout()
        fig.savefig(
            output,
            dpi=200,
        )

        plt.close(fig)

        return str(output)

    def exporter_historique(
        self,
        chemin: str = "results/piston_urbain_historique.png",
    ) -> str:

        output = Path(chemin)
        output.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        temps = (
            np.arange(len(self.historique_max))
            * self.dt
        )

        fig, ax = plt.subplots(
            figsize=(10, 4),
        )

        ax.plot(
            temps,
            self.historique_max,
            label="Amplitude maximale",
        )

        ax.set_xlabel("Temps (s)")
        ax.set_ylabel("Pression relative")
        ax.set_title("Évolution temporelle du piston acoustique")
        ax.grid(True, alpha=0.3)
        ax.legend()

        plt.tight_layout()
        fig.savefig(
            output,
            dpi=200,
        )

        plt.close(fig)

        return str(output)


# ============================================================
# 10. MOTEUR ACOUSTIQUE UNIFIÉ
# ============================================================

class MoteurPistonAcoustique:

    def __init__(self) -> None:

        self.atmosphere = Atmosphere()

        self.piston = PistonUrbain(
            self.atmosphere,
        )

        self.bloc27 = Bloc27Engine(
            self.atmosphere,
        )

        self.propagation = PropagationPiston2D()

    def executer(
        self,
        temperature_c: float = 29.0,
        pression_pa: float = 101325.0,
        humidite: float = 0.50,
        vitesse_kmh: float = 40.0,
        debit_veh_h: float = 1200.0,
        vent_ambiant_ms: float = 0.8,
        frequence_hz: float = 400.0,
        distance_m: float = 20.0,
        linearite_itineraire: float = 0.90,
        anticipation_directionnelle: float = 0.75,
        continuite_directionnelle: float = 0.85,
        dispersion_angulaire_deg: float = 8.0,
    ) -> dict[str, Any]:

        canyon = CanyonUrbain()

        trafic = TraficPiston(
            debit_veh_h=debit_veh_h,
            vitesse_kmh=vitesse_kmh,
        )

        self.piston.intention.params.linearite_itineraire = (
            linearite_itineraire
        )

        self.piston.intention.params.anticipation_directionnelle = (
            anticipation_directionnelle
        )

        self.piston.intention.params.continuite_directionnelle = (
            continuite_directionnelle
        )

        self.piston.intention.params.dispersion_angulaire_deg = (
            dispersion_angulaire_deg
        )

        # ----------------------------------------------------
        # A. Piston mécanique et phénoménologique
        # ----------------------------------------------------

        resultat_piston = self.piston.simuler(
            canyon=canyon,
            trafic=trafic,
            vent_ambiant_ms=vent_ambiant_ms,
            memoire_couche_m=0.75,
            temperature_c=temperature_c,
            humidite=humidite,
        )

        # ----------------------------------------------------
        # B. Bloc 27 acoustique
        # ----------------------------------------------------

        resultat_bloc27 = self.bloc27.simulate(
            temperature=temperature_c,
            pressure=pression_pa,
            humidity=humidite,
            speed=vitesse_kmh,
            frequency=frequence_hz,
            distance=distance_m,
        )

        # ----------------------------------------------------
        # C. Propagation 2D
        # ----------------------------------------------------

        coherence = resultat_piston[
            "intention_directionnelle"
        ]["coherence_directionnelle"]

        resultat_2d = self.propagation.simuler(
            vitesse_piston_ms=resultat_piston[
                "u_piston_m_s"
            ],
            pression_dynamique_pa=resultat_piston[
                "delta_p_pa"
            ],
            coherence_directionnelle=coherence,
        )

        return {
            "projet": "sherbrooke-jumeau-urbain",
            "nom_moteur": "PISTON_URBAIN",
            "version": "V27_FUSION",
            "atmosphere": {
                "temperature_c": temperature_c,
                "pression_pa": pression_pa,
                "humidite": humidite,
                "densite_air_kg_m3": (
                    self.atmosphere.air_density()
                ),
                "vitesse_son_m_s": (
                    self.atmosphere.speed_of_sound()
                ),
            },
            "trafic": {
                "vitesse_kmh": vitesse_kmh,
                "debit_veh_h": debit_veh_h,
                "vent_ambiant_ms": vent_ambiant_ms,
                "espacement_veh_m": trafic.espacement_m,
            },
            "geometrie_canyon": {
                "largeur_m": canyon.largeur_m,
                "hauteur_m": canyon.hauteur_m,
                "longueur_m": canyon.longueur_m,
                "section_m2": canyon.section_m2,
                "volume_m3": canyon.volume_m3,
                "porosite_laterale": canyon.porosite,
            },
            "piston_mecanique_et_phenomenologique": (
                resultat_piston
            ),
            "bloc27_acoustique": resultat_bloc27,
            "propagation_spatiale_2d": resultat_2d,
        }


# ============================================================
# 11. VALIDATION NUMÉRIQUE
# ============================================================

def valider_coherence(
    resultats: dict[str, Any],
) -> dict[str, Any]:

    tests: dict[str, bool] = {}

    piston = resultats[
        "piston_mecanique_et_phenomenologique"
    ]

    bloc27 = resultats["bloc27_acoustique"]

    spatial = resultats["propagation_spatiale_2d"]

    intention = piston["intention_directionnelle"]

    tests["densite_air_positive"] = (
        piston["densite_air_kg_m3"] > 0.0
    )

    tests["vitesse_piston_positive_ou_nulle"] = (
        piston["u_piston_m_s"] >= 0.0
    )

    tests["pression_dynamique_positive_ou_nulle"] = (
        piston["delta_p_pa"] >= 0.0
    )

    tests["mach_fini"] = math.isfinite(
        bloc27["mach"]
    )

    tests["coherence_bornee"] = (
        0.0 <= intention["coherence_directionnelle"] <= 1.0
    )

    tests["organisation_directionnelle_positive"] = (
        intention["organisation_directionnelle"] >= 1.0
    )

    tests["cfl_stable"] = (
        spatial["cfl_2d"] <= 1.0
    )

    tests["pression_spatiale_finie"] = math.isfinite(
        spatial["pression_max_relative"]
    )

    tests["source_positive"] = (
        spatial["amplitude_source_relative"] >= 0.0
    )

    return {
        "tests": tests,
        "nombre_tests": len(tests),
        "nombre_reussis": sum(tests.values()),
        "nombre_echecs": len(tests) - sum(tests.values()),
        "coherence_elementaire": all(tests.values()),
    }


# ============================================================
# 12. EXPORT JSON
# ============================================================

def exporter_json(
    payload: dict[str, Any],
    chemin: str = "results/piston_urbain_v27.json",
) -> str:

    output = Path(chemin)

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output.write_text(
        json.dumps(
            json_safe(payload),
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    return str(output)


# ============================================================
# 13. INTERFACE EN LIGNE DE COMMANDE
# ============================================================

def main() -> None:

    parser = argparse.ArgumentParser(
        description="Moteur unifié du piston urbain V27."
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=29.0,
    )

    parser.add_argument(
        "--pressure",
        type=float,
        default=101325.0,
    )

    parser.add_argument(
        "--humidity",
        type=float,
        default=0.50,
    )

    parser.add_argument(
        "--speed",
        type=float,
        default=40.0,
    )

    parser.add_argument(
        "--traffic",
        type=float,
        default=1200.0,
    )

    parser.add_argument(
        "--wind",
        type=float,
        default=0.8,
    )

    parser.add_argument(
        "--frequency",
        type=float,
        default=400.0,
    )

    parser.add_argument(
        "--distance",
        type=float,
        default=20.0,
    )

    parser.add_argument(
        "--linearity",
        type=float,
        default=0.90,
    )

    parser.add_argument(
        "--anticipation",
        type=float,
        default=0.75,
    )

    parser.add_argument(
        "--continuity",
        type=float,
        default=0.85,
    )

    parser.add_argument(
        "--angular-dispersion",
        type=float,
        default=8.0,
    )

    parser.add_argument(
        "--output",
        type=str,
        default="results/piston_urbain_v27.json",
    )

    args = parser.parse_args()

    moteur = MoteurPistonAcoustique()

    resultats = moteur.executer(
        temperature_c=args.temperature,
        pression_pa=args.pressure,
        humidite=args.humidity,
        vitesse_kmh=args.speed,
        debit_veh_h=args.traffic,
        vent_ambiant_ms=args.wind,
        frequence_hz=args.frequency,
        distance_m=args.distance,
        linearite_itineraire=args.linearity,
        anticipation_directionnelle=args.anticipation,
        continuite_directionnelle=args.continuity,
        dispersion_angulaire_deg=args.angular_dispersion,
    )

    validation = valider_coherence(resultats)

    resultats["validation"] = validation

    figure_carte = moteur.propagation.exporter_carte()

    figure_historique = (
        moteur.propagation.exporter_historique()
    )

    resultats["exports"] = {
        "carte_2d": figure_carte,
        "historique": figure_historique,
    }

    fichier = exporter_json(
        resultats,
        args.output,
    )

    print("=" * 72)
    print("PISTON URBAIN — MOTEUR UNIFIÉ V27")
    print("=" * 72)

    print(
        json.dumps(
            json_safe(resultats),
            indent=2,
            ensure_ascii=False,
        )
    )

    print()
    print(f"JSON : {fichier}")
    print(f"Carte 2D : {figure_carte}")
    print(f"Historique : {figure_historique}")

    print()
    print(
        "Validation : "
        f"{validation['nombre_reussis']}/"
        f"{validation['nombre_tests']} tests"
    )


if __name__ == "__main__":
    main()
