
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
jumeau_sherbrooke.py
====================

Prototype numérique simplifié d'un environnement urbain :
- stratification thermique verticale ;
- approximation de la dynamique électrohydrodynamique (EHD) ;
- transport de deux populations ioniques ;
- estimation d'un décalage spatial par intercorrélation ;
- export des variables du modèle.

LIMITES SCIENTIFIQUES
---------------------
Ce module ne constitue pas un jumeau urbain validé expérimentalement.

Les profils thermiques, les paramètres de canopée, la permittivité,
les coefficients ioniques et les termes de couplage sont des
paramétrisations. Leur calibration exige des observations locales.

La variable theta est ici un proxy thermique de stratification.
Elle n'est pas une température potentielle météorologique complète :
le profil de pression n'est pas modélisé.

Les variables phénoménologiques sont des indicateurs heuristiques,
et non des mesures validées du bien-être humain ou de la conscience.
"""

import json
import os
import time
from dataclasses import asdict, dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import correlate, correlation_lags


EPS0 = 8.8541878128e-12  # F/m
RHO_AIR = 1.225  # kg/m3
G = 9.81  # m/s2


@dataclass
class EtatMeteorologique:
    humidite_relative: float = 0.78
    temperature_c: float = 22.5
    champ_electrique_v_m: float = 130.0


@dataclass
class EtatMetabolique:
    densite_circulation: float = 0.65
    temperature_asphalte_c: float = 34.0


@dataclass
class EtatPhenomenologique:
    indice_bien_etre: float = 0.0
    entropie_spatiale_shannon: float = 0.0
    decalage_precurseur_m: float = float("nan")


@dataclass
class ParamIons:
    q0: float = 10.0
    alpha: float = 1.6e-6
    beta0: float = 5.0e-6
    Na0: float = 3e4
    k_leaf: float = 4.0e-4
    k_dep_heavy: float = 1.0e-3
    eta_can: float = 0.30
    f_can_max: float = 0.8
    H_ref: float = 500.0


def sigmoide(x, x0, w):
    """Transition logistique avec largeur strictement positive."""
    if w <= 0:
        raise ValueError("La largeur w doit être strictement positive.")

    x = np.asarray(x, dtype=float)
    y = np.clip(-(x - x0) / w, -700.0, 700.0)
    return 1.0 / (1.0 + np.exp(y))


class JumeauUrbainSherbrooke:

    def __init__(self, nx=256, dx=2.0, nz=100, dz=10.0, seed=42):

        if nx < 3:
            raise ValueError("nx doit être supérieur ou égal à 3.")
        if nz < 2:
            raise ValueError("nz doit être supérieur ou égal à 2.")
        if dx <= 0 or dz <= 0:
            raise ValueError("dx et dz doivent être positifs.")

        self.nx = int(nx)
        self.dx = float(dx)
        self.nz = int(nz)
        self.dz = float(dz)

        self.x = np.arange(self.nx) * self.dx
        self.z = (np.arange(self.nz) + 0.5) * self.dz

        self.rng = np.random.default_rng(seed)
        self.timestamp = time.time()

        self.meteo = EtatMeteorologique()
        self.metabolisme = EtatMetabolique()
        self.phenom = EtatPhenomenologique()
        self.ions = ParamIons()

        self.topographie = (
            15.0 * sigmoide(self.x, 250.0, 40.0)
        )

        self.f_can = (
            self.ions.f_can_max
            * sigmoide(self.x, 250.0, 10.0)
        )

        self.u_vent = np.full(self.nx, 1.5, dtype=float)
        self.f_e = np.zeros(self.nx, dtype=float)
        self.f_relax = np.zeros(self.nx, dtype=float)
        self.rho_c = np.zeros(self.nx, dtype=float)
        self.E = np.zeros(self.nx, dtype=float)

        self.N2 = 0.0
        self.H_mix = 500.0
        self.theta = np.full(self.nz, 295.0, dtype=float)

        self.n_light = np.full(self.nx, 60.0, dtype=float)
        self.n_heavy = np.full(self.nx, 5000.0, dtype=float)

    # ------------------------------------------------------------------
    # PERMITTIVITE
    # ------------------------------------------------------------------

    def permittivite_relative(self, rH):

        """
        Approximation paramétrique de la permittivité relative.

        Cette expression est empirique. Elle ne remplace pas un modèle
        diélectrique dépendant de la température, de la pression et
        de la composition de l'air.
        """

        rH = np.asarray(rH, dtype=float)

        return (
            1.00059
            + 1.0e-4 * rH
            + 2.0e-5 * self.metabolisme.densite_circulation
        )

    # ------------------------------------------------------------------
    # STABILITE THERMIQUE
    # ------------------------------------------------------------------

    def actualiser_stabilite(self, gamma_env=0.0):

        """
        Construit un profil thermique continu.

        gamma_env :
            Gradient thermique vertical en K/m.

        H_mix :
            Hauteur paramétrisée de la couche mélangée.

        N2 :
            Approximation de la fréquence de Brunt-Väisälä au carré.

        La température potentielle exacte nécessiterait un profil
        de pression. theta est donc ici un proxy thermique.
        """

        gamma_env = float(gamma_env)

        T0 = self.meteo.temperature_c + 273.15

        if T0 <= 0:
            raise ValueError("La température absolue doit être positive.")

        dT = max(
            self.metabolisme.temperature_asphalte_c
            - self.meteo.temperature_c,
            0.0,
        )

        self.H_mix = float(
            np.clip(150.0 + 40.0 * dT, 100.0, 1000.0)
        )

        # Profil continu : aucun saut artificiel au sommet de H_mix.
        hauteur_sup = np.maximum(self.z - self.H_mix, 0.0)

        theta = T0 + gamma_env * hauteur_sup

        if np.any(theta <= 0):
            raise ValueError(
                "Le profil thermique produit une température absolue "
                "non positive."
            )

        dtheta_dz = np.gradient(theta, self.dz)

        masque_stable = self.z >= self.H_mix

        if np.any(masque_stable):
            self.N2 = float(
                np.mean(
                    (G / T0) * dtheta_dz[masque_stable]
                )
            )
        else:
            self.N2 = 0.0

        self.theta = theta

    # ------------------------------------------------------------------
    # DIFFUSIVITE TURBULENTE
    # ------------------------------------------------------------------

    def diffusivite_turbulente(self, nu_t=1.5):

        """
        Diffusivité turbulente paramétrisée en m2/s.

        La dépendance exponentielle à N2 est une fermeture empirique,
        et non une loi universelle de turbulence atmosphérique.
        """

        nu_t = float(nu_t)

        if nu_t <= 0:
            raise ValueError("nu_t doit être strictement positif.")

        exponent = np.clip(-self.N2 / 1.0e-4, -50.0, 50.0)

        K_val = float(
            np.clip(nu_t * np.exp(exponent), 0.05, 3.0)
        )

        return np.full(self.nx, K_val, dtype=float)

    # ------------------------------------------------------------------
    # ELECTROHYDRODYNAMIQUE
    # ------------------------------------------------------------------

    def actualiser_ehd(self):

        """
        Approximation EHD unidimensionnelle.

        Charge libre :
            rho = d(epsilon * E)/dx

        Force volumique simplifiée :
            f = rho * E - 0.5 * E² * d(epsilon)/dx

        La formulation suppose une géométrie unidimensionnelle
        et une approximation électrostatique locale.
        """

        dx = self.dx
        x = self.x

        rH = (
            self.meteo.humidite_relative
            - 0.30 * sigmoide(x, 200.0, 30.0)
        )

        rH = np.clip(rH, 0.0, 1.0)

        eps = EPS0 * self.permittivite_relative(rH)

        grad_eps = np.gradient(eps, dx)

        self.E = (
            self.meteo.champ_electrique_v_m
            + 35.0 * sigmoide(x, 250.0, 40.0)
        )

        # Approximation 1D de la loi de Gauss : div(D) = rho_libre.
        self.rho_c = np.gradient(eps * self.E, dx)

        self.f_e = (
            self.rho_c * self.E
            - 0.5 * self.E**2 * grad_eps
        )

        # Filtrage spatial non périodique.
        # Évite le raccord artificiel entre les deux extrémités
        # qu'introduirait un filtrage spectral périodique.
        sigma_points = max(4.5 / dx, 0.0)

        self.f_relax = gaussian_filter1d(
            self.f_e,
            sigma=sigma_points,
            mode="nearest",
        )

        # Dynamique simplifiée du vent.
        K = self.diffusivite_turbulente()

        du = np.gradient(self.u_vent, dx)
        d2u = np.gradient(du, dx)

        dt_total = 0.01

        vmax = max(float(np.max(np.abs(self.u_vent))), 1.0e-12)
        kmax = max(float(np.max(K)), 1.0e-12)

        # Limites de stabilité pour advection et diffusion explicites.
        dt_adv = 0.45 * dx / vmax
        dt_diff = 0.40 * dx**2 / (2.0 * kmax)

        dt_stable = min(dt_total, dt_adv, dt_diff)

        n_steps = max(
            1,
            int(np.ceil(dt_total / dt_stable)),
        )

        dt = dt_total / n_steps

        for _ in range(n_steps):

            du = np.gradient(self.u_vent, dx)
            d2u = np.gradient(du, dx)

            acceleration = (
                -self.u_vent * du
                + self.f_relax / RHO_AIR
                + K * d2u
            )

            self.u_vent += acceleration * dt

            # Le modèle conserve un écoulement longitudinal non négatif.
            self.u_vent = np.maximum(self.u_vent, 0.0)

            self.u_vent[0] = 1.5
            self.u_vent[-1] = self.u_vent[-2]

        # Entropie spatiale normalisée du module de la force.
        fl = np.abs(self.f_relax - self.f_relax.mean())

        p = fl / (fl.sum() + 1.0e-30)

        self.phenom.entropie_spatiale_shannon = float(
            -np.sum(p * np.log2(p + 1.0e-30))
            / np.log2(self.nx)
        )

        # Indice heuristique borné.
        if (
            self.phenom.entropie_spatiale_shannon > 0.95
            and self.meteo.humidite_relative > 0.7
        ):
            self.phenom.indice_bien_etre -= 0.1
        else:
            self.phenom.indice_bien_etre += 0.05

        self.phenom.indice_bien_etre = float(
            np.clip(self.phenom.indice_bien_etre, 0.0, 1.0)
        )

    # ------------------------------------------------------------------
    # TRANSPORT IONIQUE A DEUX POPULATIONS
    # ------------------------------------------------------------------

    def integrer_ions(self, duree=6000.0, dt=0.4):

        """
        Transport 1D de deux populations ioniques.

        Concentrations :
            cm-3

        Sources :
            cm-3 s-1

        Coefficients cinétiques :
            cm3/s ou s-1 selon le terme.

        Diffusivité :
            m2/s

        Coordonnée spatiale :
            m

        Schéma :
            advection amont + diffusion centrale + réactions locales.

        La condition amont est imposée à l'équilibre stationnaire.
        La condition aval est de type gradient nul.
        """

        duree = float(duree)
        dt = float(dt)

        if duree < 0:
            raise ValueError("La durée doit être positive.")

        if dt <= 0:
            raise ValueError("dt doit être strictement positif.")

        if duree == 0:
            return

        P = self.ions

        eta = P.eta_can * self.f_can

        Na = P.Na0 * (1.0 - eta)

        k_leaf = P.k_leaf * self.f_can

        q = P.q0 * (P.H_ref / self.H_mix)

        K = self.diffusivite_turbulente()

        u = np.maximum(self.u_vent, 0.0)

        nl = self.n_light.copy()
        nh = self.n_heavy.copy()

        # Équilibre amont :
        # q - alpha * nl² - beta0 * Na0 * nl = 0.
        att0 = P.beta0 * P.Na0

        if P.alpha <= 0 or P.k_dep_heavy <= 0:
            raise ValueError(
                "Les coefficients alpha et k_dep_heavy "
                "doivent être strictement positifs."
            )

        discriminant = att0**2 + 4.0 * P.alpha * q

        nl_eq = (
            -att0 + np.sqrt(discriminant)
        ) / (2.0 * P.alpha)

        nh_eq = (
            att0 * nl_eq
        ) / P.k_dep_heavy

        if not np.isfinite(nl_eq) or not np.isfinite(nh_eq):
            raise FloatingPointError(
                "Équilibre ionique amont non fini."
            )

        nl[0] = nl_eq
        nh[0] = nh_eq

        att = P.beta0 * Na

        temps_ecoule = 0.0

        while temps_ecoule < duree:

            # Les conditions aux limites sont réimposées à chaque pas.
            nl[0] = nl_eq
            nh[0] = nh_eq

            # Réactions locales.
            dnl = (
                q
                - P.alpha * nl**2
                - (att + k_leaf) * nl
            )

            dnh = (
                att * nl
                - P.k_dep_heavy * nh
            )

            # Contraintes de stabilité du schéma explicite.
            vitesse_max = max(
                float(np.max(u)),
                1.0e-12,
            )

            K_max = max(
                float(np.max(K)),
                1.0e-12,
            )

            taux_reaction = (
                2.0 * P.alpha * float(np.max(nl))
                + float(np.max(att + k_leaf))
                + P.k_dep_heavy
            )

            dt_adv = 0.80 * self.dx / vitesse_max

            dt_diff = (
                0.40 * self.dx**2 / (2.0 * K_max)
            )

            dt_reaction = (
                0.20 / max(taux_reaction, 1.0e-12)
            )

            pas = min(
                dt,
                dt_adv,
                dt_diff,
                dt_reaction,
                duree - temps_ecoule,
            )

            if pas <= 0 or not np.isfinite(pas):
                raise FloatingPointError(
                    "Pas de temps ionique invalide."
                )

            # Transport intérieur.
            for arr, deriv in (
                (nl, dnl),
                (nh, dnh),
            ):

                adv = (
                    -u[1:-1]
                    * (arr[1:-1] - arr[:-2])
                    / self.dx
                )

                dif = (
                    K[1:-1]
                    * (
                        arr[2:]
                        - 2.0 * arr[1:-1]
                        + arr[:-2]
                    )
                    / self.dx**2
                )

                arr[1:-1] += (
                    deriv[1:-1] + adv + dif
                ) * pas

                # Condition aval : gradient spatial nul.
                arr[-1] = arr[-2]

            # Les concentrations physiques ne peuvent être négatives.
            nl = np.maximum(nl, 0.0)
            nh = np.maximum(nh, 0.0)

            temps_ecoule += pas

        self.n_light = nl
        self.n_heavy = nh

    # ------------------------------------------------------------------
    # INTERCORRELATION
    # ------------------------------------------------------------------

    @staticmethod
    def decalage_intercorrelation(a, b, dx):

        """
        Retard de b par rapport à a, en mètres.

        Convention :
            valeur positive = b est en retard par rapport à a.

        Les deux signaux doivent être échantillonnés avec le même dx.
        """

        a = np.asarray(a, dtype=float)
        b = np.asarray(b, dtype=float)

        dx = float(dx)

        if dx <= 0:
            raise ValueError("dx doit être strictement positif.")

        if a.ndim != 1 or b.ndim != 1:
            raise ValueError("Les signaux doivent être unidimensionnels.")

        if len(a) == 0 or len(b) == 0:
            raise ValueError("Les signaux ne peuvent pas être vides.")

        if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
            raise ValueError("Les signaux doivent contenir des valeurs finies.")

        if np.std(a) == 0 or np.std(b) == 0:
            raise ValueError(
                "L'intercorrélation est indéfinie pour un signal constant."
            )

        a = a - a.mean()
        b = b - b.mean()

        cc = correlate(
            b,
            a,
            mode="full",
            method="auto",
        )

        lags = correlation_lags(
            len(b),
            len(a),
            mode="full",
        )

        return float(lags[np.argmax(cc)] * dx)

    def valider_decalage(self, shift_echantillons=12):

        """
        Auto-test sur bruit coloré avec retard non circulaire connu.

        Le test vérifie la convention du signe et la récupération
        du décalage imposé.
        """

        shift_echantillons = int(shift_echantillons)

        if shift_echantillons <= 0:
            raise ValueError(
                "shift_echantillons doit être strictement positif."
            )

        n = self.nx

        s = np.convolve(
            self.rng.normal(size=n + 40),
            np.ones(9) / 9,
            mode="same",
        )[20 : 20 + n + shift_echantillons]

        a = s[shift_echantillons:]

        b = (
            s[:n]
            + self.rng.normal(
                0,
                0.05 * np.std(s),
                n,
            )
        )

        retrouve = self.decalage_intercorrelation(
            a,
            b,
            self.dx,
        )

        impose = shift_echantillons * self.dx

        return retrouve, impose

    # ------------------------------------------------------------------
    # PRECURSEUR
    # ------------------------------------------------------------------

    def actualiser_precurseur(self, signal_meca_mesure=None):

        prec = np.gradient(self.E, self.dx)

        if signal_meca_mesure is not None:

            self.phenom.decalage_precurseur_m = (
                self.decalage_intercorrelation(
                    prec,
                    signal_meca_mesure,
                    self.dx,
                )
            )

    # ------------------------------------------------------------------
    # CYCLE GLOBAL
    # ------------------------------------------------------------------

    def executer_cycle(
        self,
        gamma_env=0.0,
        duree_ions=6000.0,
    ):

        self.timestamp = time.time()

        self.actualiser_stabilite(gamma_env)

        self.actualiser_ehd()

        self.integrer_ions(duree_ions)

        self.actualiser_precurseur()

    # ------------------------------------------------------------------
    # EXPORT JSON
    # ------------------------------------------------------------------

    @staticmethod
    def _valeur_json(valeur):

        """
        Convertit les valeurs non finies en null JSON.

        Le format JSON strict n'accepte pas NaN ou Infinity.
        """

        if isinstance(valeur, (float, np.floating)):

            if not np.isfinite(valeur):
                return None

            return float(valeur)

        if isinstance(valeur, (int, np.integer)):
            return int(valeur)

        if isinstance(valeur, dict):

            return {
                cle: JumeauUrbainSherbrooke._valeur_json(v)
                for cle, v in valeur.items()
            }

        if isinstance(valeur, (list, tuple)):
            return [
                JumeauUrbainSherbrooke._valeur_json(v)
                for v in valeur
            ]

        return valeur

    def exporter_donnees(
        self,
        filepath="results/sherbrooke_etat_global.json",
    ):

        os.makedirs(
            os.path.dirname(filepath) or ".",
            exist_ok=True,
        )

        rue = slice(0, min(100, self.nx))
        can = slice(max(0, self.nx - 60), self.nx)

        donnees = {

            "timestamp": self.timestamp,

            "meteo": asdict(self.meteo),

            "metabolisme": asdict(self.metabolisme),

            "phenomenologie": asdict(self.phenom),

            "stabilite": {
                "N2_s-2": self.N2,
                "H_mix_m": self.H_mix,
            },

            "ions": {
                "n_light_rue": float(self.n_light[rue].mean()),
                "n_light_canopee": float(self.n_light[can].mean()),
                "n_heavy_rue": float(self.n_heavy[rue].mean()),
                "n_heavy_canopee": float(self.n_heavy[can].mean()),
            },

            "dynamique_fluide": {
                "vitesse_vent_max_m_s": float(
                    np.max(self.u_vent)
                ),

                "force_ehd_moyenne_N_m3": float(
                    np.mean(self.f_e)
                ),

                "charge_espace_max_C_m3": float(
                    np.max(np.abs(self.rho_c))
                ),
            },
        }

        donnees = self._valeur_json(donnees)

        with open(filepath, "w", encoding="utf-8") as fichier:

            json.dump(
                donnees,
                fichier,
                indent=4,
                ensure_ascii=False,
                allow_nan=False,
            )

        return filepath


# ----------------------------------------------------------------------
# VISUALISATION
# ----------------------------------------------------------------------

def tracer_graphique(
    m,
    chemin="results/sherbrooke_ions.png",
):

    import matplotlib

    matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    os.makedirs(
        os.path.dirname(chemin) or ".",
        exist_ok=True,
    )

    fig, ax = plt.subplots(
        1,
        3,
        figsize=(15, 4.2),
    )

    ax[0].plot(
        m.x,
        m.n_light,
        color="tab:blue",
        label="n_light",
    )

    ax[0].set_xlabel("x (m)")
    ax[0].set_ylabel(
        "Ions légers (cm-3)",
        color="tab:blue",
    )

    a2 = ax[0].twinx()

    a2.plot(
        m.x,
        m.n_heavy,
        color="tab:red",
        label="n_heavy",
    )

    a2.set_ylabel(
        "Ions lourds (cm-3)",
        color="tab:red",
    )

    ax[0].axvline(
        250,
        color="green",
        ls="--",
        lw=1,
    )

    ax[0].set_title("Rue -> canopée (x = 250 m)")

    ax[1].plot(
        m.x,
        m.f_can,
        color="green",
    )

    ax[1].set_xlabel("x (m)")
    ax[1].set_ylabel("Fraction de couvert f_can")
    ax[1].set_title("Canopée")

    ax[2].plot(
        m.theta,
        m.z,
        color="tab:orange",
    )

    ax[2].axhline(
        m.H_mix,
        color="gray",
        ls=":",
    )

    ax[2].set_xlabel("Proxy thermique (K)")
    ax[2].set_ylabel("z (m)")

    ax[2].set_title(
        f"Stabilité : N2={m.N2:.1e} s-2, "
        f"H_mix={m.H_mix:.0f} m"
    )

    fig.tight_layout()

    fig.savefig(
        chemin,
        dpi=130,
    )

    plt.close(fig)

    return chemin


# ----------------------------------------------------------------------
# EXECUTION
# ----------------------------------------------------------------------

if __name__ == "__main__":

    m = JumeauUrbainSherbrooke()

    m.executer_cycle(
        gamma_env=0.005,
    )

    retrouve, impose = m.valider_decalage()

    print(
        f"N2 = {m.N2:.2e} s-2 ; "
        f"H_mix = {m.H_mix:.0f} m"
    )

    print(
        f"Entropie spatiale "
        f"{m.phenom.entropie_spatiale_shannon:.4f} ; "
        f"indice heuristique "
        f"{m.phenom.indice_bien_etre:.2f}"
    )

    print(
        f"Force EHD moyenne "
        f"{m.f_e.mean():.2e} N/m3 ; "
        f"vent max {m.u_vent.max():.4f} m/s"
    )

    print(
        f"Auto-test décalage : "
        f"retrouvé {retrouve:.1f} m "
        f"pour {impose:.1f} m imposé"
    )

    rue = slice(0, min(100, m.nx))
    can = slice(max(0, m.nx - 60), m.nx)

    moyenne_rue = float(m.n_light[rue].mean())
    moyenne_can = float(m.n_light[can].mean())

    ratio = (
        moyenne_can / moyenne_rue
        if moyenne_rue > 0
        else float("nan")
    )

    print(
        f"n_light rue {moyenne_rue:.1f} / "
        f"canopée {moyenne_can:.1f} "
        f"(ratio {ratio:.2f})"
    )

    print(
        f"n_heavy rue {m.n_heavy[rue].mean():.0f} / "
        f"canopée {m.n_heavy[can].mean():.0f}"
    )

    print(
        "Export :",
        m.exporter_donnees(),
    )

    print(
        "Graphique :",
        tracer_graphique(m),
    )
