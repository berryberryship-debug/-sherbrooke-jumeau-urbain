import json
import os
import time
from dataclasses import asdict, dataclass

import numpy as np
from numpy.fft import fft, fftfreq, ifft
from scipy.signal import correlate

EPS0 = 8.8541878128e-12  # F/m
RHO_AIR = 1.225  # kg/m3
G = 9.81  # m/s2


@dataclass
class EtatMeteorologique:
    humidite_relative: float = 0.78
    temperature_c: float = 22.5
    champ_electrique_v_m: float = 130.0  # beau temps 100-150 V/m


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
    q0: float = 10.0  # paires/cm3/s
    alpha: float = 1.6e-6  # cm3/s
    beta0: float = 5.0e-6  # cm3/s
    Na0: float = 3e4  # cm-3
    k_leaf: float = 4.0e-4  # s-1 (depot foliaire, ions legers)
    k_dep_heavy: float = 1.0e-3  # s-1
    eta_can: float = 0.30  # filtration PM sous canopee
    f_can_max: float = 0.8  # couvert maximal
    H_ref: float = 500.0  # m, couche de reference pour l'accumulation du radon


def sigmoide(x, x0, w):
    return 1.0 / (1.0 + np.exp(-(x - x0) / w))


class JumeauUrbainSherbrooke:
    def __init__(self, nx=256, dx=2.0, nz=100, dz=10.0, seed=42):
        self.nx, self.dx, self.nz, self.dz = nx, dx, nz, dz
        self.x = np.arange(nx) * dx
        self.z = (np.arange(nz) + 0.5) * dz
        self.rng = np.random.default_rng(seed)
        self.timestamp = time.time()
        self.meteo = EtatMeteorologique()
        self.metabolisme = EtatMetabolique()
        self.phenom = EtatPhenomenologique()
        self.ions = ParamIons()
        self.topographie = 15.0 * sigmoide(self.x, 250, 40)  # m
        self.f_can = self.ions.f_can_max * sigmoide(self.x, 250, 10)
        self.u_vent = np.full(nx, 1.5)
        self.f_e = np.zeros(nx)
        self.rho_c = np.zeros(nx)
        self.E = np.zeros(nx)
        self.N2 = 0.0
        self.H_mix = 500.0
        self.n_light = np.full(nx, 60.0)
        self.n_heavy = np.full(nx, 5000.0)

    def permittivite_relative(self, rH):
        return 1.00059 + 1.0e-4 * rH + 2.0e-5 * self.metabolisme.densite_circulation

    # ---------- stabilite ----------
    def actualiser_stabilite(self, gamma_env=0.0):
        """theta(z) avec flux de chaleur de l'asphalte -> couche limite chauffee.
        N2 = (g/theta0) dtheta/dz moyen au-dessus de H_mix ; gamma_env en K/m (>0 = stable)."""
        T0 = self.meteo.temperature_c + 273.15
        dT = max(self.metabolisme.temperature_asphalte_c - self.meteo.temperature_c, 0.0)
        self.H_mix = float(np.clip(150.0 + 40.0 * dT, 100.0, 1000.0))
        theta = np.where(
            self.z < self.H_mix,
            T0 + 0.0 * self.z,
            T0 + gamma_env * (self.z - self.H_mix) + 0.5,
        )
        dtheta = np.gradient(theta, self.dz)
        self.N2 = (
            float(np.mean(G / T0 * dtheta[self.z >= self.H_mix]))
            if np.any(self.z >= self.H_mix)
            else 0.0
        )
        self.theta = theta

    def diffusivite_turbulente(self, nu_t=1.5):
        # Mixage reduit par la stratification, borne pour eviter toute divergence si N2 < 0
        K_val = float(np.clip(nu_t * np.exp(-self.N2 / 1e-4), 0.05, 3.0))
        return np.full(self.nx, K_val)

    # ---------- EHD ----------
    def actualiser_ehd(self):
        dx, nx, x = self.dx, self.nx, self.x
        rH = self.meteo.humidite_relative - 0.30 * sigmoide(x, 200, 30)
        eps = EPS0 * self.permittivite_relative(rH)
        grad_eps = np.gradient(eps, dx)
        self.E = self.meteo.champ_electrique_v_m + 35.0 * sigmoide(x, 250, 40)
        self.rho_c = eps * np.gradient(self.E, dx)
        self.f_e = self.rho_c * self.E - 0.5 * self.E**2 * grad_eps
        k = 2.0 * np.pi * fftfreq(nx, d=dx)
        H_k = 1.0 / (1.0 + (k * 4.5) ** 2)
        self.f_relax = np.real(ifft(fft(self.f_e) * H_k))

        K = self.diffusivite_turbulente()
        dt = 0.01
        du = np.gradient(self.u_vent, dx)
        d2u = np.gradient(du, dx)
        self.u_vent += (-self.u_vent * du + self.f_relax / RHO_AIR + K * d2u) * dt
        self.u_vent[0], self.u_vent[-1] = 1.5, self.u_vent[-2]

        fl = np.abs(self.f_relax - self.f_relax.mean())
        p = fl / (fl.sum() + 1e-30)
        self.phenom.entropie_spatiale_shannon = float(
            -np.sum(p * np.log2(p + 1e-30)) / np.log2(nx)
        )
        if self.phenom.entropie_spatiale_shannon > 0.95 and self.meteo.humidite_relative > 0.7:
            self.phenom.indice_bien_etre -= 0.1
        else:
            self.phenom.indice_bien_etre += 0.05

    # ---------- ions a deux populations ----------
    def integrer_ions(self, duree=6000.0, dt=0.4):
        P = self.ions
        eta = P.eta_can * self.f_can
        Na = P.Na0 * (1.0 - eta)
        k_leaf = P.k_leaf * self.f_can
        q = P.q0 * (P.H_ref / self.H_mix)
        K = self.diffusivite_turbulente()
        u = np.maximum(self.u_vent, 0.0)

        nl, nh = self.n_light.copy(), self.n_heavy.copy()
        # Condition limite amont fixee a l'equilibre stationnaire de la rue
        att0 = P.beta0 * P.Na0
        nl_eq = (-att0 + np.sqrt(att0**2 + 4.0 * P.alpha * q)) / (2.0 * P.alpha)
        nh_eq = (att0 * nl_eq) / P.k_dep_heavy
        nl[0], nh[0] = nl_eq, nh_eq

        att = P.beta0 * Na
        for _ in range(int(duree / dt)):
            dnl = q - P.alpha * nl**2 - (att + k_leaf) * nl
            dnh = att * nl - P.k_dep_heavy * nh
            for arr, d in ((nl, dnl), (nh, dnh)):
                adv = -u[1:-1] * (arr[1:-1] - arr[:-2]) / self.dx
                dif = K[1:-1] * (arr[2:] - 2 * arr[1:-1] + arr[:-2]) / self.dx**2
                arr[1:-1] += (d[1:-1] + adv + dif) * dt
                arr[-1] = arr[-2]
            nl = np.maximum(nl, 0.0)
            nh = np.maximum(nh, 0.0)
        self.n_light, self.n_heavy = nl, nh

    # ---------- precurseur (mesure externe) ----------
    @staticmethod
    def decalage_intercorrelation(a, b, dx):
        """Retard de b par rapport a, en m (positif = b en retard)."""
        a = a - a.mean()
        b = b - b.mean()
        cc = correlate(b, a, mode="full")
        lags = np.arange(-len(a) + 1, len(a)) * dx
        return float(lags[np.argmax(cc)])

    def valider_decalage(self, shift_echantillons=12):
        """Auto-test : bruit colore, decalage non circulaire connu, bruit de mesure ajoute."""
        n = self.nx
        s = np.convolve(
            self.rng.normal(size=n + 40), np.ones(9) / 9, mode="same"
        )[20 : 20 + n + shift_echantillons]
        a = s[shift_echantillons:]
        b = s[:n] + self.rng.normal(0, 0.05 * np.std(s), n)
        return self.decalage_intercorrelation(a, b, self.dx), shift_echantillons * self.dx

    def actualiser_precurseur(self, signal_meca_mesure=None):
        prec = np.gradient(self.E, self.dx)
        if signal_meca_mesure is not None:
            self.phenom.decalage_precurseur_m = self.decalage_intercorrelation(
                prec, signal_meca_mesure, self.dx
            )

    def executer_cycle(self, gamma_env=0.0, duree_ions=6000.0):
        self.timestamp = time.time()
        self.actualiser_stabilite(gamma_env)
        self.actualiser_ehd()
        self.integrer_ions(duree_ions)
        self.actualiser_precurseur()

    def exporter_donnees(self, filepath="results/sherbrooke_etat_global.json"):
        os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
        rue, can = slice(0, 100), slice(-60, None)
        d = {
            "timestamp": self.timestamp,
            "meteo": asdict(self.meteo),
            "metabolisme": asdict(self.metabolisme),
            "phenomenologie": asdict(self.phenom),
            "stabilite": {"N2_s-2": self.N2, "H_mix_m": self.H_mix},
            "ions": {
                "n_light_rue": float(self.n_light[rue].mean()),
                "n_light_canopee": float(self.n_light[can].mean()),
                "n_heavy_rue": float(self.n_heavy[rue].mean()),
                "n_heavy_canopee": float(self.n_heavy[can].mean()),
            },
            "dynamique_fluide": {
                "vitesse_vent_max_m_s": float(np.max(self.u_vent)),
                "force_ehd_moyenne_N_m3": float(np.mean(self.f_e)),
                "charge_espace_max_C_m3": float(np.max(np.abs(self.rho_c))),
            },
        }
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(d, f, indent=4)
        return filepath


def tracer_graphique(m, chemin="results/sherbrooke_ions.png"):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(os.path.dirname(chemin) or ".", exist_ok=True)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    ax[0].plot(m.x, m.n_light, color="tab:blue", label="n_light")
    ax[0].set_xlabel("x (m)")
    ax[0].set_ylabel("Ions legers (cm-3)", color="tab:blue")
    a2 = ax[0].twinx()
    a2.plot(m.x, m.n_heavy, color="tab:red", label="n_heavy")
    a2.set_ylabel("Ions lourds (cm-3)", color="tab:red")
    ax[0].axvline(250, color="green", ls="--", lw=1)
    ax[0].set_title("Rue -> canopee (x = 250 m)")
    ax[1].plot(m.x, m.f_can, color="green")
    ax[1].set_xlabel("x (m)")
    ax[1].set_ylabel("Fraction de couvert f_can")
    ax[1].set_title("Canopee")
    ax[2].plot(m.theta, m.z, color="tab:orange")
    ax[2].axhline(m.H_mix, color="gray", ls=":")
    ax[2].set_xlabel("theta (K)")
    ax[2].set_ylabel("z (m)")
    ax[2].set_title(f"Stabilite : N2={m.N2:.1e} s-2, H_mix={m.H_mix:.0f} m")
    fig.tight_layout()
    fig.savefig(chemin, dpi=130)
    plt.close(fig)
    return chemin


if __name__ == "__main__":
    m = JumeauUrbainSherbrooke()
    m.executer_cycle(gamma_env=0.005)
    rec, imp = m.valider_decalage()
    print(f"N2 = {m.N2:.2e} s-2 ; H_mix = {m.H_mix:.0f} m")
    print(f"Entropie {m.phenom.entropie_spatiale_shannon:.4f} ; bien-etre {m.phenom.indice_bien_etre:.2f}")
    print(f"Force EHD moy {m.f_e.mean():.2e} N/m3 ; vent max {m.u_vent.max():.4f} m/s")
    print(f"Auto-test decalage : retrouve {rec:.1f} m pour {imp:.1f} m impose")
    r, c = slice(0, 100), slice(-60, None)
    print(
        f"n_light rue {m.n_light[r].mean():.1f} / canopee {m.n_light[c].mean():.1f} "
        f"(ratio {m.n_light[c].mean()/m.n_light[r].mean():.2f})"
    )
    print(f"n_heavy rue {m.n_heavy[r].mean():.0f} / canopee {m.n_heavy[c].mean():.0f}")
    print("Export :", m.exporter_donnees())
    print("Graphique :", tracer_graphique(m))
