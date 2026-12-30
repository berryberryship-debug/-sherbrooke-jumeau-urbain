#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Cycle diurne thermodynamique référencé au relief LiDAR de Sherbrooke.

Ce module reprend le cycle diurne exploratoire existant et lui raccorde le
paquet géométrique produit par src/urban_geometry.py.

Le transect est une médiane est-ouest calculée sur toute la largeur nord-sud
du carré de 600 m. Il s'agit donc d'un profil agrégé, pas d'une rue particulière.
La hauteur des obstacles est affichée comme enveloppe de retours surélevés :
le LiDAR exploité ici ne sépare pas encore bâtiments et végétation.

Les profils météorologiques et H_mix restent des scénarios paramétriques,
pas des observations ni une estimation météorologique validée.
Aucune circulation horizontale ou équation de Navier–Stokes n'est résolue.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

G = 9.81
R_D = 287.05
R_V = 461.5
CP_D = 1005.0
EPSILON = R_D / R_V
P_0 = 100_000.0

SITE_X_DEFAULT = 195888.1363326663


def _finite(value: float, name: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} doit être fini.")
    return result


def diurnal_T(
    hour: float,
    T_day: float = 303.15,
    T_night: float = 290.15,
) -> float:
    """Température de scénario : minimum vers 03 h, maximum vers 15 h."""
    h = float(hour) % 24.0
    mean = 0.5 * (T_day + T_night)
    amplitude = 0.5 * (T_day - T_night)
    return mean + amplitude * math.cos((h - 15.0) * math.pi / 12.0)


def diurnal_RH(
    hour: float,
    RH_day: float = 0.42,
    RH_night: float = 0.80,
) -> float:
    """Humidité de scénario : minimum vers 15 h, maximum vers 03 h."""
    h = float(hour) % 24.0
    mean = 0.5 * (RH_day + RH_night)
    amplitude = 0.5 * (RH_night - RH_day)
    return mean - amplitude * math.cos((h - 15.0) * math.pi / 12.0)


def surface_pressure(hour: float) -> float:
    """Pression de scénario anticyclonique (Pa), non issue d'une observation."""
    h = float(hour) % 24.0
    return 102300.0 + 200.0 * math.cos((h - 10.0) * math.pi / 12.0)


def mixed_layer_depth(
    hour: float,
    H_min: float = 80.0,
    H_max: float = 2000.0,
) -> float:
    """Profondeur de couche limite prescrite comme scénario diurne.

    Elle représente une enveloppe de scénario : elle n'est pas calculée
    par Richardson ni déterminée à partir d'un profil météorologique observé.
    """
    h = float(hour) % 24.0
    if h < 6.0 or h > 20.0:
        return H_min
    return H_min + (H_max - H_min) * math.sin((h - 6.0) * math.pi / 14.0) ** 2


def saturation_vapor_pressure_pa(temperature_k: float) -> float:
    """Pression de vapeur saturante (Pa), approximation de Bolton (1980)."""
    tc = float(temperature_k) - 273.15
    if tc <= -100.0 or tc >= 100.0:
        raise ValueError("Température hors domaine de l'approximation de saturation.")
    return 611.2 * math.exp(17.67 * tc / (tc + 243.5))


def specific_humidity_from_rh(
    temperature_k: float,
    pressure_pa: float,
    relative_humidity: float,
) -> float:
    if not 0.0 <= relative_humidity <= 1.0:
        raise ValueError("L'humidité relative doit être comprise entre 0 et 1.")
    e = relative_humidity * saturation_vapor_pressure_pa(temperature_k)
    if e >= pressure_pa:
        raise ValueError("Pression de vapeur incompatible avec la pression totale.")
    mixing_ratio = EPSILON * e / (pressure_pa - e)
    return mixing_ratio / (1.0 + mixing_ratio)


def _column_stat(
    field: np.ndarray,
    valid: np.ndarray,
    statistic: str,
    minimum_samples: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Statistique par colonne est-ouest, agrégée sur toutes les lignes nord-sud."""
    if field.ndim != 2 or valid.shape != field.shape:
        raise ValueError("Le champ géométrique doit être une matrice 2D cohérente.")
    values = np.asarray(field, dtype=np.float64)
    mask = np.asarray(valid, dtype=bool) & np.isfinite(values)
    result = np.full(values.shape[1], np.nan, dtype=np.float64)
    counts = mask.sum(axis=0).astype(np.int32)
    for col in range(values.shape[1]):
        column = values[:, col][mask[:, col]]
        if column.size < minimum_samples:
            continue
        if statistic == "median":
            result[col] = float(np.median(column))
        elif statistic == "p90":
            result[col] = float(np.percentile(column, 90.0))
        else:
            raise ValueError(f"Statistique inconnue : {statistic}")
    return result, counts


def _fill_profile_gaps_1d(
    x: np.ndarray,
    profile: np.ndarray,
    name: str,
    max_gap_cells: int = 8,
) -> tuple[np.ndarray, int]:
    """Comble seulement de petites lacunes dans le profil agrégé 1D.

    Le raster 2D d'origine n'est jamais modifié ni interpolé. Les colonnes
    sans support et les interpolations sont comptées dans les diagnostics.
    """
    out = np.asarray(profile, dtype=np.float64).copy()
    valid = np.isfinite(out)
    missing = np.flatnonzero(~valid)
    if missing.size == 0:
        return out, 0
    if valid.sum() < 2:
        raise ValueError(f"Profil {name}: moins de deux colonnes renseignées.")

    # Refuser les longues lacunes : elles signalent une couverture insuffisante.
    groups = np.split(missing, np.where(np.diff(missing) != 1)[0] + 1)
    for group in groups:
        if group.size == 0:
            continue
        if group.size > max_gap_cells:
            raise ValueError(
                f"Profil {name}: lacune de {group.size} colonnes (> {max_gap_cells}); "
                "ne pas extrapoler cette zone."
            )
        if group[0] == 0 or group[-1] == len(out) - 1:
            raise ValueError(
                f"Profil {name}: lacune en bordure; le transect n'est pas entièrement couvert."
            )
    out[~valid] = np.interp(x[~valid], x[valid], out[valid])
    return out, int(missing.size)


def load_geometry_transect(
    geometry_npz: str | Path,
    site_x_m: float = SITE_X_DEFAULT,
) -> dict[str, Any]:
    """Charge le paquet NPZ et calcule la médiane E-W sur toute la bande N-S."""
    path = Path(geometry_npz)
    if not path.is_file():
        raise FileNotFoundError(f"Paquet géométrique introuvable : {path}")

    required = {
        "x_center_m",
        "ground_elevation_m",
        "ground_valid",
        "obstacle_height_max_m",
    }
    with np.load(path, allow_pickle=False) as data:
        missing = required.difference(data.files)
        if missing:
            raise ValueError("Clés manquantes dans le NPZ : " + ", ".join(sorted(missing)))
        x_abs = np.asarray(data["x_center_m"], dtype=np.float64)
        ground = np.asarray(data["ground_elevation_m"], dtype=np.float64)
        ground_valid = np.asarray(data["ground_valid"], dtype=bool)
        obstacle = np.asarray(data["obstacle_height_max_m"], dtype=np.float64)
        density5 = (
            np.asarray(data["obstacle_density_ge_5m"], dtype=np.float64)
            if "obstacle_density_ge_5m" in data.files
            else np.full_like(ground, np.nan)
        )
        exg = (
            np.asarray(data["orthophoto_excess_green_proxy"], dtype=np.float64)
            if "orthophoto_excess_green_proxy" in data.files
            else np.full_like(ground, np.nan)
        )
        crs_epsg = int(np.asarray(data["crs_epsg"]).item()) if "crs_epsg" in data.files else None

    if crs_epsg is not None and crs_epsg != 2949:
        raise ValueError(f"CRS EPSG:{crs_epsg} inattendu; EPSG:2949 requis.")
    if ground.ndim != 2 or ground.shape != ground_valid.shape or obstacle.shape != ground.shape:
        raise ValueError("Dimensions incompatibles entre terrain, masque et obstacles.")
    if x_abs.ndim != 1 or x_abs.size != ground.shape[1] or x_abs.size < 10:
        raise ValueError("Axe X géographique incompatible avec les rasters.")
    if np.any(np.diff(x_abs) <= 0.0):
        raise ValueError("Les coordonnées X doivent être strictement croissantes.")

    ground_profile, ground_count = _column_stat(
        ground, ground_valid & np.isfinite(ground), "median", minimum_samples=8
    )
    obstacle_valid = np.isfinite(obstacle) & (obstacle > 0.0)
    obstacle_profile, obstacle_count = _column_stat(
        obstacle, obstacle_valid, "p90", minimum_samples=3
    )
    density_profile, density_count = _column_stat(
        density5, np.isfinite(density5), "median", minimum_samples=3
    )
    exg_profile, exg_count = _column_stat(
        exg, np.isfinite(exg), "median", minimum_samples=3
    )

    ground_profile, ground_filled = _fill_profile_gaps_1d(
        x_abs, ground_profile, "altitude du sol"
    )
    # Obstacles/densité/ExG restent NaN là où aucune observation n'existe.
    x_relative = x_abs - float(site_x_m)

    return {
        "source_npz": str(path),
        "crs_epsg": crs_epsg,
        "x_abs_m": x_abs,
        "x_relative_m": x_relative,
        "ground_elevation_m": ground_profile,
        "ground_valid_count_by_column": ground_count,
        "ground_profile_gap_filled_columns": ground_filled,
        "obstacle_height_p90_m": obstacle_profile,
        "obstacle_valid_count_by_column": obstacle_count,
        "obstacle_density_ge_5m_median": density_profile,
        "obstacle_density_valid_count_by_column": density_count,
        "exg_median_unclassified": exg_profile,
        "exg_valid_count_by_column": exg_count,
        "aggregation": "médiane par colonne est-ouest sur toutes les lignes nord-sud",
    }


def static_state_at(
    hour: float,
    z_agl_m: np.ndarray,
    T_day: float = 303.15,
    T_night: float = 290.15,
    RH_day: float = 0.42,
    RH_night: float = 0.80,
    H_min: float = 80.0,
    H_max: float = 2000.0,
    gamma_stable_surface: float = 8.0e-3,
    gamma_free: float = 3.0e-3,
) -> dict[str, Any]:
    """État vertical de scénario en coordonnées au-dessus du sol (AGL)."""
    z = np.asarray(z_agl_m, dtype=np.float64)
    if z.ndim != 1 or z.size < 3 or np.any(np.diff(z) <= 0.0) or z[0] < 0.0:
        raise ValueError("z_agl_m doit être un vecteur croissant d'au moins 3 niveaux.")

    h = float(hour) % 24.0
    T_s = diurnal_T(h, T_day, T_night)
    RH_s = diurnal_RH(h, RH_day, RH_night)
    P_s = surface_pressure(h)
    H_mix = mixed_layer_depth(h, H_min, H_max)

    q_s = specific_humidity_from_rh(T_s, P_s, RH_s)
    Tv_s = T_s * (1.0 + 0.608 * q_s)
    scale_height = R_D * Tv_s / G
    P_z = P_s * np.exp(-z / scale_height)

    theta_v_s = Tv_s * (P_0 / P_s) ** (R_D / CP_D)
    convective_fraction = (H_mix - H_min) / max(H_max - H_min, 1.0)
    convective_fraction = float(np.clip(convective_fraction, 0.0, 1.0))
    # Inversion nocturne prescrite près du sol, atténuée à mesure que la
    # couche mélangée diurne s'approfondit. Ce gradient reste un paramètre.
    gamma_lower = gamma_stable_surface * (1.0 - convective_fraction)
    theta_v = (
        theta_v_s
        + gamma_lower * np.minimum(z, H_mix)
        + gamma_free * np.maximum(z - H_mix, 0.0)
    )

    Tv_z = theta_v * (P_z / P_0) ** (R_D / CP_D)
    T_z = Tv_z / (1.0 + 0.608 * q_s)
    rho_z = P_z / (R_D * Tv_z)
    N2 = (G / theta_v) * np.gradient(theta_v, z, edge_order=2)

    return {
        "hour": h,
        "T_s": T_s,
        "RH_s": RH_s,
        "P_s": P_s,
        "q_s": q_s,
        "H_mix_scenario_m": H_mix,
        "gamma_lower_K_m": gamma_lower,
        "z_agl_m": z,
        "P_z_pa": P_z,
        "T_z_k": T_z,
        "theta_v_k": theta_v,
        "N2_s2": N2,
        "rho_kg_m3": rho_z,
    }


def _nearest_hour_index(hours: np.ndarray, target: float) -> int:
    delta = np.abs(((hours - target + 12.0) % 24.0) - 12.0)
    return int(np.argmin(delta))


def _write_outputs(
    geometry: dict[str, Any],
    hours: np.ndarray,
    z_agl: np.ndarray,
    states: list[dict[str, Any]],
    output_dir: Path,
    diagnostic_hour: float,
) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    x = geometry["x_relative_m"]
    ground = geometry["ground_elevation_m"]
    obstacle = geometry["obstacle_height_p90_m"]

    hmix = np.asarray([s["H_mix_scenario_m"] for s in states])
    t_surface = np.asarray([s["T_s"] for s in states])
    rh_surface = np.asarray([s["RH_s"] for s in states])
    p_surface = np.asarray([s["P_s"] for s in states])
    q_surface = np.asarray([s["q_s"] for s in states])
    theta_v = np.stack([s["theta_v_k"] for s in states])
    N2 = np.stack([s["N2_s2"] for s in states])
    density = np.stack([s["rho_kg_m3"] for s in states])
    temperature = np.stack([s["T_z_k"] for s in states])

    csv_path = output_dir / "sherbrooke_cycle_diurne_terrain.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "hour_local_scenario", "temperature_surface_K", "relative_humidity_surface",
            "pressure_surface_Pa", "specific_humidity_surface_kg_kg",
            "H_mix_scenario_m", "theta_v_surface_K", "N2_surface_s-2",
            "N2_100m_s-2", "N2_500m_s-2", "density_surface_kg_m3",
        ])
        for i, state in enumerate(states):
            def sample(arr: np.ndarray, altitude: float) -> float:
                return float(np.interp(altitude, z_agl, arr))
            writer.writerow([
                f"{hours[i]:.3f}", f"{t_surface[i]:.6f}", f"{rh_surface[i]:.6f}",
                f"{p_surface[i]:.3f}", f"{q_surface[i]:.9f}", f"{hmix[i]:.3f}",
                f"{theta_v[i, 0]:.6f}", f"{N2[i, 0]:.9e}",
                f"{sample(N2[i], 100.0):.9e}", f"{sample(N2[i], 500.0):.9e}",
                f"{density[i, 0]:.9f}",
            ])

    npz_path = output_dir / "sherbrooke_cycle_diurne_terrain.npz"
    np.savez_compressed(
        npz_path,
        hours_local_scenario=hours,
        z_agl_m=z_agl,
        temperature_k=temperature,
        theta_v_k=theta_v,
        N2_s2=N2,
        pressure_pa=np.stack([s["P_z_pa"] for s in states]),
        density_kg_m3=density,
        H_mix_scenario_m=hmix,
        x_relative_m=x,
        x_absolute_epsg2949_m=geometry["x_abs_m"],
        ground_elevation_profile_m=ground,
        obstacle_height_p90_profile_m=obstacle,
        obstacle_density_ge_5m_median=geometry["obstacle_density_ge_5m_median"],
        orthophoto_excess_green_median_unclassified=geometry["exg_median_unclassified"],
    )

    idx = _nearest_hour_index(hours, diagnostic_hour)
    state = states[idx]
    z_absolute = ground[None, :] + z_agl[:, None]
    x_grid = np.broadcast_to(x[None, :], z_absolute.shape)
    theta_grid = np.broadcast_to(state["theta_v_k"][:, None], z_absolute.shape)

    figure_path = output_dir / "sherbrooke_static_diurne_terrain.png"
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), constrained_layout=True)

    axes[0].plot(hours, hmix, linewidth=2.2, label="H_mix de scénario")
    axes[0].set_xlabel("Heure locale (scénario)")
    axes[0].set_ylabel("Hauteur (m au-dessus du sol)")
    axes[0].set_title("Évolution prescrite de la couche limite")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    contour = axes[1].contourf(
        x_grid, z_absolute, theta_grid,
        levels=18, cmap="RdYlBu_r",
    )
    axes[1].plot(x, ground, color="black", linewidth=1.4, label="Sol LiDAR — médiane N-S")
    obstacle_mask = np.isfinite(obstacle)
    axes[1].scatter(
        x[obstacle_mask],
        ground[obstacle_mask] + obstacle[obstacle_mask],
        s=5, color="dimgray", alpha=0.45,
        label="P90 des retours surélevés",
    )
    axes[1].plot(
        x, ground + state["H_mix_scenario_m"],
        linestyle="--", color="black", linewidth=1.0,
        label="Sommet H_mix (scénario)",
    )
    axes[1].set_xlabel("Distance est-ouest au site (m)")
    axes[1].set_ylabel("Altitude (m; référence verticale héritée du MNT)")
    axes[1].set_title(
        f"Coupe terrain-atmosphère — {hours[idx]:.1f} h\n"
        "θv constant en AGL dans ce premier modèle"
    )
    axes[1].legend(loc="upper left", fontsize=7)
    fig.colorbar(contour, ax=axes[1], label="Température potentielle virtuelle (K)")

    for target, label in ((5.0, "05 h — stable nocturne"),
                          (13.0, "13 h — couche mélangée"),
                          (22.0, "22 h — stable nocturne")):
        j = _nearest_hour_index(hours, target)
        axes[2].plot(states[j]["N2_s2"], z_agl, linewidth=1.8, label=label)
    axes[2].axvline(0.0, color="black", linewidth=0.8)
    axes[2].set_xlabel("N² (s⁻²)")
    axes[2].set_ylabel("Hauteur au-dessus du sol (m)")
    axes[2].set_title("Stabilité verticale — profils de scénario")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(fontsize=8)

    fig.suptitle(
        "Sherbrooke — cycle thermodynamique sur géométrie LiDAR réelle\n"
        "Scénario estival anticyclonique ; profils atmosphériques paramétriques",
        fontsize=13,
    )
    fig.savefig(figure_path, dpi=180)
    plt.close(fig)

    manifest = {
        "model": "cycle_diurne_statique_terrain_v2",
        "geometry_source_npz": geometry["source_npz"],
        "geometry_crs_epsg": geometry["crs_epsg"],
        "geometry_aggregation": geometry["aggregation"],
        "geometry_profile_filled_columns": geometry["ground_profile_gap_filled_columns"],
        "horizontal_profile": "600 m E-W, ground median aggregated over all N-S rows",
        "meteorology_status": "scenario only; no observed hourly meteorological profile loaded",
        "synoptic_scenario": "summer anticyclonic high pressure, weak non-dominant wind (qualitative condition)",
        "pressure_model": "102300 +/- 200 Pa prescribed sinusoidal scenario",
        "surface_temperature_model": "sinusoidal scenario, minimum near 03:00, maximum near 15:00",
        "humidity_model": "sinusoidal scenario, maximum near 03:00, minimum near 15:00",
        "humidity_vertical_assumption": "surface specific humidity held constant with height",
        "virtual_temperature_method": "Tv = T * (1 + 0.608 q); q derived from surface RH using Bolton saturation-vapor-pressure approximation",
        "H_mix_status": "prescribed scenario envelope 80-2000 m; not estimated from Richardson or observations",
        "potential_temperature_gradient": {
            "surface_stable_max_K_per_m": 8.0e-3,
            "free_atmosphere_K_per_m": 3.0e-3,
            "description": "surface stable gradient fades as prescribed daytime mixed layer deepens",
        },
        "geometry_limits": [
            "Ground profile is the median of measured 1 m ground cells in each easting column across the full north-south swath.",
            "NoData gaps in the 2D DTM are not filled; only short gaps in the aggregated 1D column profile may be linearly interpolated and are counted.",
            "Obstacle heights are percentiles of above-ground returns, not classified building or vegetation heights.",
            "Orthophoto ExG remains an unclassified RGB proxy and is not used as canopy fraction.",
        ],
        "dynamics_limits": [
            "No horizontal wind field, advection, Navier-Stokes solver, surface energy balance, or measured turbulence is included.",
            "The atmospheric column is repeated along the east-west profile and placed above the observed terrain; topography does not yet feed back on the flow.",
        ],
        "diagnostic_hour_local_scenario": float(hours[idx]),
        "outputs": [csv_path.name, npz_path.name, figure_path.name],
    }
    manifest_path = output_dir / "sherbrooke_cycle_diurne_terrain_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    return {
        "csv": str(csv_path),
        "npz": str(npz_path),
        "figure": str(figure_path),
        "manifest": str(manifest_path),
    }


def cycle_24h(
    geometry_npz: str | Path,
    output_dir: str | Path = "results/thermo_terrain",
    z_max: float = 2500.0,
    nz: int = 100,
    nh: int = 48,
    site_x_m: float = SITE_X_DEFAULT,
    diagnostic_hour: float = 13.0,
) -> dict[str, str]:
    z_max = _finite(z_max, "z_max")
    if z_max <= 0.0 or nz < 3 or nh < 4:
        raise ValueError("z_max doit être positif, nz >= 3 et nh >= 4.")
    geometry = load_geometry_transect(geometry_npz, site_x_m)
    z_agl = np.linspace(0.0, z_max, nz, dtype=np.float64)
    hours = np.linspace(0.0, 24.0, nh, endpoint=False, dtype=np.float64)
    states = [static_state_at(float(h), z_agl) for h in hours]
    outputs = _write_outputs(
        geometry, hours, z_agl, states, Path(output_dir), diagnostic_hour
    )

    hmix = np.asarray([s["H_mix_scenario_m"] for s in states])
    ground = geometry["ground_elevation_m"]
    obstacle = geometry["obstacle_height_p90_m"]
    print("CYCLE DIURNE — GÉOMÉTRIE LiDAR RACCORDEE")
    print(f"Transect agrégé E-W : {geometry['x_relative_m'][0]:.1f} à {geometry['x_relative_m'][-1]:.1f} m")
    print(f"Altitude du terrain médiane (transect) : {np.median(ground):.2f} m")
    print(f"Relief médian E-W (étendue du profil) : {np.min(ground):.2f} à {np.max(ground):.2f} m")
    finite_obstacles = obstacle[np.isfinite(obstacle)]
    if finite_obstacles.size:
        print(f"Obstacle P90 par colonne : médiane {np.median(finite_obstacles):.2f} m; max {np.max(finite_obstacles):.2f} m")
    else:
        print("Obstacle P90 par colonne : aucune colonne suffisamment renseignée")
    print(f"Couche mélangée prescrite : {hmix.min():.0f} à {hmix.max():.0f} m")
    print("NOTE : H_mix, T, RH et pression sont des scénarios, pas des observations.")
    print("Fichiers produits :")
    for name, path in outputs.items():
        print(f"  {name}: {path}")
    return outputs


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Cycle thermodynamique diurne raccordé à la géométrie LiDAR de Sherbrooke."
    )
    parser.add_argument("--geometry-npz", type=Path, required=True,
                        help="Paquet NPZ produit par urban_geometry.py.")
    parser.add_argument("--output-dir", type=Path, default=Path("results/thermo_terrain"))
    parser.add_argument("--z-max", type=float, default=2500.0)
    parser.add_argument("--nz", type=int, default=100)
    parser.add_argument("--nh", type=int, default=48)
    parser.add_argument("--site-x-m", type=float, default=SITE_X_DEFAULT)
    parser.add_argument("--diagnostic-hour", type=float, default=13.0)
    args = parser.parse_args()
    try:
        cycle_24h(
            geometry_npz=args.geometry_npz,
            output_dir=args.output_dir,
            z_max=args.z_max,
            nz=args.nz,
            nh=args.nh,
            site_x_m=args.site_x_m,
            diagnostic_hour=args.diagnostic_hour,
        )
    except Exception as exc:
        parser.exit(1, f"ERREUR: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
