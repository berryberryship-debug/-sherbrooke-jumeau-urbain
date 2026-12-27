"""
Cycle diurne de l'etat thermodynamique statique — Sherbrooke, ete anticyclonique.
Variables d'entree : T_s(t), RH_s(t), P_s(t).
Sorties : profils theta_v(z, t), N^2(z, t), H_mix(t) et figure PNG.
"""
from __future__ import annotations

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

g = 9.81       # m/s^2
R_d = 287.05   # J/(kg*K)
R_v = 461.5    # J/(kg*K)
c_pd = 1005.0  # J/(kg*K)
P_0 = 100_000.0  # Pa


def diurnal_T(h: float, T_day: float = 303.15, T_night: float = 290.15) -> float:
    """T_s(t) sinusoidal : min a 05h, max a 15h (K)."""
    return T_day - (T_day - T_night) * 0.5 * (1.0 + np.cos((h - 15.0) * np.pi / 12.0))


def diurnal_RH(h: float, RH_day: float = 0.42, RH_night: float = 0.80) -> float:
    """RH_s(t) : max la nuit, min l'apres-midi."""
    return RH_night - (RH_night - RH_day) * 0.5 * (1.0 + np.cos((h - 15.0) * np.pi / 12.0))


def mixed_layer_depth(h: float, H_min: float = 80.0, H_max: float = 2000.0) -> float:
    """Croissance diurne de la couche limite convective (06h -> 20h)."""
    if h < 6.0 or h > 20.0:
        return H_min
    return H_min + (H_max - H_min) * np.sin((h - 6.0) * np.pi / 14.0) ** 2


def static_state_at(h: float, z: np.ndarray) -> dict:
    """Retourne T(z), theta_v(z), N^2(z) pour l'heure locale h et l'altitude z (m)."""
    T_s = diurnal_T(h)
    RH_s = diurnal_RH(h)
    P_s = 102_300.0 + 200.0 * np.cos((h - 10.0) * np.pi / 12.0)
    H_mix = mixed_layer_depth(h)

    H_s = R_d * T_s / g
    P_z = P_s * np.exp(-z / H_s)

    # Couche bien melangee sous H_mix, gradient libre stable au-dessus (+3 K/km)
    theta_mix = T_s * (P_0 / P_s) ** (R_d / c_pd)
    theta_free = theta_mix + 3.0e-3 * (z - H_mix)
    theta_v = np.where(z <= H_mix, theta_mix, theta_free)
    T_z = theta_v * (P_z / P_0) ** (R_d / c_pd)

    N2 = (g / theta_v) * np.gradient(theta_v, z)
    return {
        "T": T_z,
        "theta_v": theta_v,
        "N2": N2,
        "H_mix": H_mix,
        "P_z": P_z,
        "T_s": T_s,
        "RH_s": RH_s,
        "P_s": P_s,
    }


def cycle_24h(
    z_max: float = 2500.0,
    nz: int = 80,
    nh: int = 48,
    out: str = "results/sherbrooke_static_diurne.png",
) -> str:
    z = np.linspace(0.0, z_max, nz)
    hours = np.linspace(0.0, 24.0, nh, endpoint=False)
    theta_v = np.zeros((nh, nz))
    N2 = np.zeros((nh, nz))
    H_mix = np.zeros(nh)

    for i, h in enumerate(hours):
        s = static_state_at(float(h), z)
        theta_v[i] = s["theta_v"]
        N2[i] = s["N2"]
        H_mix[i] = s["H_mix"]

    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    im0 = axes[0].pcolormesh(hours, z, theta_v.T, cmap="RdBu_r", shading="auto")
    axes[0].plot(hours, H_mix, "k--", lw=2, label="H_mix")
    axes[0].set_xlabel("Heure locale")
    axes[0].set_ylabel("z (m)")
    axes[0].set_title("theta_v(z, t) — K")
    axes[0].legend()
    plt.colorbar(im0, ax=axes[0])

    N2_plot = np.sign(N2.T) * np.log10(1.0 + np.abs(N2.T) * 1e4)
    im1 = axes[1].pcolormesh(hours, z, N2_plot, cmap="seismic", shading="auto", vmin=-3, vmax=3)
    axes[1].set_xlabel("Heure locale")
    axes[1].set_ylabel("z (m)")
    axes[1].set_title("log10(1 + |N^2|*10^4) * signe(N^2)")
    plt.colorbar(im1, ax=axes[1])

    plt.tight_layout()
    plt.savefig(out, dpi=200)
    plt.close(fig)

    print(f"Figure exportee : {out}")
    print("\n--- Diagnostics statiques 24h ---")
    print(f"theta_v au sol : min {theta_v[:, 0].min():.2f} K, max {theta_v[:, 0].max():.2f} K")
    print(f"N^2 au sol     : min {N2[:, 0].min():.2e} s^-2, max {N2[:, 0].max():.2e} s^-2")
    print(f"H_mix          : min {H_mix.min():.0f} m, max {H_mix.max():.0f} m")
    print(f"Ratio H_mix    : {H_mix.max() / H_mix.min():.1f}x")
    return out


if __name__ == "__main__":
    cycle_24h()
