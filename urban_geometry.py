#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build a shared, georeferenced urban-geometry package for Sherbrooke.

This script DOES NOT reprocess LAZ files. It uses the existing 1 m LiDAR
rasters and the local 2023 orthophoto around 207 rue Ball, then aligns them on
one common EPSG:2949 grid. It deliberately does not infer a canopy/building
classification from the RGB orthophoto.

Inputs in --data-dir:
  ehd_lidar_ground_mean_1m_4tiles.tif
  ehd_lidar_ground_count_1m_4tiles.tif
  ehd_lidar_obstacle_height_1m_4tiles.tif       (band 1=max, band 2=mean)
  ehd_lidar_obstacle_density_1m_4tiles.tif      (bands 1/2/3: >=2/5/10 m)
  ortho_2023_207_rue_ball_600m.tif              (RGB orthophoto)

Outputs in --output-dir:
  sherbrooke_urban_geometry_207_rue_ball_600m.tif
  sherbrooke_urban_geometry_207_rue_ball_600m.npz
  sherbrooke_urban_geometry_207_rue_ball_manifest.json
  sherbrooke_urban_geometry_207_rue_ball_overview.png

The GeoTIFF and NPZ share the same 1 m grid. Empty ground cells remain
NoData; no terrain interpolation or canopy classification is performed.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.warp import reproject
from rasterio.windows import Window


EPSG = 2949
SITE_NAME = "207 rue Ball, Sherbrooke, Quebec"
CENTER_X = 195888.1363326663
CENTER_Y = 5029658.563040925
NODATA_FLOAT = -9999.0

INPUTS = {
    "ground_mean": "ehd_lidar_ground_mean_1m_4tiles.tif",
    "ground_count": "ehd_lidar_ground_count_1m_4tiles.tif",
    "obstacle_height": "ehd_lidar_obstacle_height_1m_4tiles.tif",
    "obstacle_density": "ehd_lidar_obstacle_density_1m_4tiles.tif",
    "orthophoto": "ortho_2023_207_rue_ball_600m.tif",
}


def _finite(value: float, name: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} doit être fini.")
    return result


def _read_ground_crop(
    path: Path,
    xmin: float,
    ymax: float,
    width: int,
    height: int,
    resolution: float,
) -> tuple[np.ndarray, np.ndarray, rasterio.Affine, dict[str, Any]]:
    with rasterio.open(path) as src:
        if src.crs is None or src.crs.to_epsg() != EPSG:
            raise ValueError(
                f"CRS invalide pour {path.name}: {src.crs}; EPSG:{EPSG} attendu."
            )
        if src.count < 1:
            raise ValueError(f"Aucune bande dans {path.name}.")
        if not np.isclose(abs(src.transform.a), resolution, atol=1e-6):
            raise ValueError(
                f"Résolution X inattendue dans {path.name}: {src.transform.a}; "
                f"{resolution} m attendu."
            )
        if not np.isclose(abs(src.transform.e), resolution, atol=1e-6):
            raise ValueError(
                f"Résolution Y inattendue dans {path.name}: {src.transform.e}; "
                f"{resolution} m attendu."
            )
        if not np.isclose(src.transform.b, 0.0) or not np.isclose(src.transform.d, 0.0):
            raise ValueError(f"Grille tournée non prise en charge: {path.name}.")

        col_off = int(round((xmin - src.bounds.left) / resolution))
        row_off = int(round((src.bounds.top - ymax) / resolution))
        window = Window(col_off, row_off, width, height)
        if (
            col_off < 0 or row_off < 0
            or col_off + width > src.width
            or row_off + height > src.height
        ):
            raise ValueError(
                f"L'emprise demandée dépasse {path.name}. "
                f"Fenêtre demandée: col={col_off}, row={row_off}, "
                f"width={width}, height={height}; "
                f"raster={src.width}x{src.height}, bounds={src.bounds}."
            )

        masked = src.read(1, window=window, masked=True)
        array = np.asarray(masked.filled(np.nan), dtype=np.float32)
        valid = np.isfinite(array)
        transform = src.window_transform(window)
        metadata = {
            "file": path.name,
            "crs": src.crs.to_string(),
            "resolution_x_m": float(src.transform.a),
            "resolution_y_m": float(src.transform.e),
            "nodata": src.nodata,
            "band_description": src.descriptions[0],
            "source_bounds": [
                float(src.bounds.left), float(src.bounds.bottom),
                float(src.bounds.right), float(src.bounds.top),
            ],
        }
    return array, valid, transform, metadata


def _read_aligned_band(
    path: Path,
    band: int,
    dst_crs: Any,
    dst_transform: rasterio.Affine,
    shape: tuple[int, int],
    resampling: Resampling = Resampling.nearest,
    dst_nodata: float = NODATA_FLOAT,
) -> tuple[np.ndarray, dict[str, Any]]:
    with rasterio.open(path) as src:
        if src.crs is None:
            raise ValueError(f"CRS absent dans {path.name}.")
        if src.crs.to_epsg() != EPSG:
            raise ValueError(
                f"CRS inattendu dans {path.name}: {src.crs}; EPSG:{EPSG} attendu."
            )
        if band < 1 or band > src.count:
            raise ValueError(
                f"Bande {band} absente de {path.name} (nombre de bandes: {src.count})."
            )
        destination = np.full(shape, dst_nodata, dtype=np.float32)
        reproject(
            source=rasterio.band(src, band),
            destination=destination,
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=src.nodata,
            dst_transform=dst_transform,
            dst_crs=dst_crs,
            dst_nodata=dst_nodata,
            resampling=resampling,
            init_dest_nodata=True,
        )
        meta = {
            "file": path.name,
            "band": band,
            "description": src.descriptions[band - 1],
            "crs": src.crs.to_string(),
            "nodata": src.nodata,
            "source_resolution": [float(src.transform.a), float(src.transform.e)],
            "source_bounds": [
                float(src.bounds.left), float(src.bounds.bottom),
                float(src.bounds.right), float(src.bounds.top),
            ],
        }
    destination[destination == dst_nodata] = np.nan
    return destination, meta


def _terrain_derivatives(
    elevation: np.ndarray,
    valid: np.ndarray,
    resolution: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return slope (degrees) and downslope azimuth (degrees clockwise from N).

    Central differences are used only where all four cardinal neighbours and
    the centre cell have valid ground returns. No NoData values are filled.
    """
    rows, cols = elevation.shape
    slope = np.full((rows, cols), np.nan, dtype=np.float32)
    azimuth = np.full((rows, cols), np.nan, dtype=np.float32)
    if rows < 3 or cols < 3:
        return slope, azimuth

    ok = (
        valid[1:-1, 1:-1]
        & valid[1:-1, :-2]
        & valid[1:-1, 2:]
        & valid[:-2, 1:-1]
        & valid[2:, 1:-1]
    )
    center = elevation[1:-1, 1:-1]
    dz_deast = (elevation[1:-1, 2:] - elevation[1:-1, :-2]) / (2.0 * resolution)
    # Raster rows increase southward, hence the minus sign for northward derivative.
    dz_dnorth = -(elevation[2:, 1:-1] - elevation[:-2, 1:-1]) / (2.0 * resolution)
    magnitude = np.hypot(dz_deast, dz_dnorth)
    slope_inner = np.degrees(np.arctan(magnitude))
    # Downslope vector = negative terrain gradient; compass azimuth from north.
    az_inner = (np.degrees(np.arctan2(-dz_deast, -dz_dnorth)) + 360.0) % 360.0

    slope_view = slope[1:-1, 1:-1]
    az_view = azimuth[1:-1, 1:-1]
    slope_view[ok] = slope_inner[ok].astype(np.float32)
    az_view[ok] = az_inner[ok].astype(np.float32)
    return slope, azimuth


def _stats(array: np.ndarray, valid: np.ndarray | None = None) -> dict[str, Any]:
    mask = np.isfinite(array)
    if valid is not None:
        mask &= valid
    values = np.asarray(array[mask], dtype=np.float64)
    if values.size == 0:
        return {"count": 0, "minimum": None, "mean": None, "median": None,
                "p90": None, "p95": None, "maximum": None}
    q = np.percentile(values, [50, 90, 95])
    return {
        "count": int(values.size),
        "minimum": float(values.min()),
        "mean": float(values.mean()),
        "median": float(q[0]),
        "p90": float(q[1]),
        "p95": float(q[2]),
        "maximum": float(values.max()),
    }


def _safe_json(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _safe_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe_json(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _plot_overview(
    output: Path,
    extent: tuple[float, float, float, float],
    rgb: np.ndarray,
    elevation: np.ndarray,
    slope: np.ndarray,
    obstacle_max: np.ndarray,
    density_5m: np.ndarray,
    exg: np.ndarray,
) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(16, 10), constrained_layout=True)

    axes[0, 0].imshow(np.clip(rgb, 0, 255).astype(np.uint8).transpose(1, 2, 0), extent=extent,
                       origin="upper")
    axes[0, 0].set_title("Orthophoto 2023 — RGB")

    layers = [
        (elevation, "MNT LiDAR — altitude du sol (m)", "terrain"),
        (slope, "Pente terrain (degrés)", "viridis"),
        (obstacle_max, "Hauteur maximale des retours surélevés (m)", "magma"),
        (density_5m, "Densité des obstacles ≥ 5 m (retours/cellule)", "inferno"),
        (exg, "Indice vert ExG — proxy RGB, non classifié", "YlGn"),
    ]
    for ax, (layer, title, cmap) in zip(axes.flat[1:], layers):
        image = ax.imshow(layer, extent=extent, origin="upper", cmap=cmap)
        ax.set_title(title)
        fig.colorbar(image, ax=ax, shrink=0.82)

    for ax in axes.flat:
        ax.set_xlabel("X — MTM zone 7 (m)")
        ax.set_ylabel("Y — MTM zone 7 (m)")
        ax.set_aspect("equal")

    fig.suptitle("Sherbrooke — géométrie urbaine commune | secteur 207 rue Ball", fontsize=14)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def build_geometry(
    data_dir: Path,
    output_dir: Path,
    radius_m: float = 300.0,
    center_x: float = CENTER_X,
    center_y: float = CENTER_Y,
    resolution_m: float = 1.0,
) -> dict[str, Any]:
    radius_m = _finite(radius_m, "radius_m")
    center_x = _finite(center_x, "center_x")
    center_y = _finite(center_y, "center_y")
    resolution_m = _finite(resolution_m, "resolution_m")
    if radius_m <= 0 or resolution_m <= 0:
        raise ValueError("radius_m et resolution_m doivent être positifs.")

    cells_float = (2.0 * radius_m) / resolution_m
    cells = int(round(cells_float))
    if cells < 3 or not np.isclose(cells_float, cells, atol=1e-8):
        raise ValueError("Le diamètre demandé doit être un multiple entier de la résolution.")

    # Integer-metre bounds keep the crop aligned with the existing 1 m LiDAR grid.
    xmin = math.floor(center_x - radius_m)
    ymax = math.ceil(center_y + radius_m)
    xmax = xmin + cells * resolution_m
    ymin = ymax - cells * resolution_m
    width = height = cells

    paths = {key: data_dir / filename for key, filename in INPUTS.items()}
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Entrées manquantes:\n  " + "\n  ".join(missing))
    output_dir.mkdir(parents=True, exist_ok=True)

    ground, ground_valid, transform, ground_meta = _read_ground_crop(
        paths["ground_mean"], xmin, ymax, width, height, resolution_m
    )
    if not np.any(ground_valid):
        raise RuntimeError("Aucun retour sol valide dans l'emprise demandée.")

    target_crs = rasterio.crs.CRS.from_epsg(EPSG)
    shape = (height, width)
    ground_count, meta_ground_count = _read_aligned_band(
        paths["ground_count"], 1, target_crs, transform, shape, Resampling.nearest
    )
    obstacle_max, meta_obstacle_max = _read_aligned_band(
        paths["obstacle_height"], 1, target_crs, transform, shape, Resampling.nearest
    )
    obstacle_mean, meta_obstacle_mean = _read_aligned_band(
        paths["obstacle_height"], 2, target_crs, transform, shape, Resampling.nearest
    )
    density_2m, meta_density_2m = _read_aligned_band(
        paths["obstacle_density"], 1, target_crs, transform, shape, Resampling.nearest
    )
    density_5m, meta_density_5m = _read_aligned_band(
        paths["obstacle_density"], 2, target_crs, transform, shape, Resampling.nearest
    )
    density_10m, meta_density_10m = _read_aligned_band(
        paths["obstacle_density"], 3, target_crs, transform, shape, Resampling.nearest
    )

    rgb_bands = []
    ortho_metadata: dict[str, Any] | None = None
    for band in (1, 2, 3):
        rgb_band, ortho_metadata = _read_aligned_band(
            paths["orthophoto"], band, target_crs, transform, shape, Resampling.average,
            dst_nodata=NODATA_FLOAT,
        )
        rgb_bands.append(rgb_band)
    rgb_float = np.stack(rgb_bands, axis=0)
    rgb_valid = np.all(np.isfinite(rgb_float), axis=0)
    rgb = np.where(np.isfinite(rgb_float), rgb_float, 0.0).astype(np.float32)

    rgb_sum = rgb.sum(axis=0)
    exg = np.full(shape, np.nan, dtype=np.float32)
    exg_valid = rgb_valid & (rgb_sum > 0.0)
    exg[exg_valid] = (
        (2.0 * rgb[1, exg_valid] - rgb[0, exg_valid] - rgb[2, exg_valid])
        / rgb_sum[exg_valid]
    ).astype(np.float32)

    slope, downslope_azimuth = _terrain_derivatives(ground, ground_valid, resolution_m)
    x_centers = xmin + (np.arange(width, dtype=np.float64) + 0.5) * resolution_m
    y_centers = ymax - (np.arange(height, dtype=np.float64) + 0.5) * resolution_m

    extent = (float(xmin), float(xmax), float(ymin), float(ymax))
    prefix = "sherbrooke_urban_geometry_207_rue_ball_600m"
    tif_path = output_dir / f"{prefix}.tif"
    npz_path = output_dir / f"{prefix}.npz"
    manifest_path = output_dir / f"{prefix}_manifest.json"
    png_path = output_dir / f"{prefix}_overview.png"

    bands = [
        ground, ground_count, obstacle_max, obstacle_mean,
        density_2m, density_5m, density_10m,
        slope, downslope_azimuth, exg,
    ]
    band_names = [
        "ground_elevation_m",
        "ground_return_count_per_cell",
        "obstacle_height_max_m",
        "obstacle_height_mean_m",
        "obstacle_return_density_ge_2m_per_cell",
        "obstacle_return_density_ge_5m_per_cell",
        "obstacle_return_density_ge_10m_per_cell",
        "terrain_slope_deg",
        "downslope_azimuth_deg_clockwise_from_north",
        "orthophoto_excess_green_proxy_unclassified",
    ]
    profile = {
        "driver": "GTiff", "height": height, "width": width,
        "count": len(bands), "dtype": "float32", "crs": target_crs,
        "transform": transform, "nodata": NODATA_FLOAT,
        "compress": "deflate", "predictor": 3, "tiled": True,
        "blockxsize": 256, "blockysize": 256,
    }
    with rasterio.open(tif_path, "w", **profile) as dst:
        for index, (name, band) in enumerate(zip(band_names, bands), start=1):
            out_band = np.where(np.isfinite(band), band, NODATA_FLOAT).astype(np.float32)
            dst.write(out_band, index)
            dst.set_band_description(index, name)
        dst.update_tags(
            site=SITE_NAME,
            horizontal_crs=f"EPSG:{EPSG}",
            resolution_m=str(resolution_m),
            method="Aligned stack of existing LiDAR-derived rasters and 2023 RGB orthophoto; no gap filling.",
            warning="Obstacle returns are not classified as buildings vs vegetation. ExG is an unclassified RGB proxy, not canopy fraction.",
            vertical_reference="Inherited from input DTM; CGVD 1928 is reported by prior MRNF index metadata but not independently verified by this script.",
        )

    np.savez_compressed(
        npz_path,
        x_center_m=x_centers,
        y_center_m=y_centers,
        ground_elevation_m=ground,
        ground_valid=ground_valid,
        ground_return_count=ground_count,
        obstacle_height_max_m=obstacle_max,
        obstacle_height_mean_m=obstacle_mean,
        obstacle_density_ge_2m=density_2m,
        obstacle_density_ge_5m=density_5m,
        obstacle_density_ge_10m=density_10m,
        terrain_slope_deg=slope,
        downslope_azimuth_deg=downslope_azimuth,
        orthophoto_rgb=rgb,
        orthophoto_excess_green_proxy=exg,
        crs_epsg=np.asarray(EPSG, dtype=np.int32),
        transform=np.asarray(tuple(transform)[:6], dtype=np.float64),
        extent_m=np.asarray(extent, dtype=np.float64),
    )

    _plot_overview(png_path, extent, rgb, ground, slope, obstacle_max, density_5m, exg)

    valid_ground_count = int(np.count_nonzero(ground_valid))
    valid_obstacle = np.isfinite(obstacle_max) & (obstacle_max > 0.0)
    manifest = {
        "dataset": "Sherbrooke shared urban geometry package",
        "site": SITE_NAME,
        "center_epsg2949_m": {"x": center_x, "y": center_y},
        "horizontal_crs": f"EPSG:{EPSG}",
        "vertical_reference_note": (
            "Input DTM metadata reports CGVD 1928 according to prior MRNF index; "
            "this datum was not independently verified here."
        ),
        "extent_epsg2949_m": {"xmin": xmin, "xmax": xmax, "ymin": ymin, "ymax": ymax},
        "grid": {"width": width, "height": height, "resolution_m": resolution_m,
                 "pixel_count": width * height, "transform": list(transform)[:6]},
        "coverage": {
            "ground_valid_cells": valid_ground_count,
            "ground_valid_percent": 100.0 * valid_ground_count / (width * height),
            "ground_missing_cells": int(width * height - valid_ground_count),
            "obstacle_height_valid_cells": int(valid_obstacle.sum()),
            "orthophoto_rgb_valid_cells": int(rgb_valid.sum()),
        },
        "statistics": {
            "ground_elevation_m": _stats(ground, ground_valid),
            "terrain_slope_deg": _stats(slope),
            "obstacle_height_max_m": _stats(obstacle_max, valid_obstacle),
            "obstacle_height_mean_m": _stats(obstacle_mean),
            "obstacle_density_ge_2m": _stats(density_2m),
            "obstacle_density_ge_5m": _stats(density_5m),
            "obstacle_density_ge_10m": _stats(density_10m),
            "orthophoto_excess_green_proxy": _stats(exg),
        },
        "inputs": {
            "ground_mean": ground_meta,
            "ground_count": meta_ground_count,
            "obstacle_height_max": meta_obstacle_max,
            "obstacle_height_mean": meta_obstacle_mean,
            "obstacle_density_ge_2m": meta_density_2m,
            "obstacle_density_ge_5m": meta_density_5m,
            "obstacle_density_ge_10m": meta_density_10m,
            "orthophoto_rgb": ortho_metadata,
        },
        "interpretation_limits": [
            "No LiDAR point-cloud processing is performed; existing derived rasters are inputs.",
            "Ground NoData cells are not interpolated.",
            "Obstacle height and density describe above-ground returns and do not separate buildings from vegetation.",
            "Excess-green is a simple RGB spectral proxy, not a validated vegetation or canopy classification.",
            "This package provides geometry and morphology inputs; it does not itself calculate airflow or thermodynamics.",
        ],
        "outputs": [tif_path.name, npz_path.name, manifest_path.name, png_path.name],
    }
    manifest_path.write_text(
        json.dumps(_safe_json(manifest), indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )

    print("GÉOMÉTRIE URBAINE COMMUNE — SHERBROOKE")
    print(f"Emprise EPSG:{EPSG}: X [{xmin:.0f}, {xmax:.0f}], Y [{ymin:.0f}, {ymax:.0f}]")
    print(f"Grille: {width} x {height} cellules de {resolution_m:g} m")
    print(f"Sol mesuré: {valid_ground_count:,}/{width * height:,} cellules ({manifest['coverage']['ground_valid_percent']:.2f} %)")
    print("Altitude sol (m):", manifest["statistics"]["ground_elevation_m"])
    print("Pente (deg):", manifest["statistics"]["terrain_slope_deg"])
    print("Obstacles max (m):", manifest["statistics"]["obstacle_height_max_m"])
    print("Fichiers produits:")
    for path in (tif_path, npz_path, manifest_path, png_path):
        print(f"  {path} ({path.stat().st_size:,} octets)")
    return manifest


def load_geometry_package(npz_path: str | Path) -> dict[str, np.ndarray]:
    """Load the shared geometry arrays for reuse by other model modules.

    The returned arrays are independent copies; the NPZ archive is closed
    before returning. Coordinates are projected metres in EPSG:2949.
    """
    path = Path(npz_path)
    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=False) as archive:
        required = {
            "x_center_m", "y_center_m", "ground_elevation_m", "ground_valid",
            "ground_return_count", "obstacle_height_max_m",
            "obstacle_height_mean_m", "obstacle_density_ge_2m",
            "obstacle_density_ge_5m", "obstacle_density_ge_10m",
            "terrain_slope_deg", "downslope_azimuth_deg", "orthophoto_rgb",
            "orthophoto_excess_green_proxy", "crs_epsg", "transform", "extent_m",
        }
        missing = sorted(required.difference(archive.files))
        if missing:
            raise ValueError(
                "Paquet géométrique incomplet; clés absentes: " + ", ".join(missing)
            )
        data = {key: archive[key].copy() for key in required}
    if int(data["crs_epsg"]) != EPSG:
        raise ValueError(
            f"CRS du paquet inattendu: EPSG:{int(data['crs_epsg'])}; EPSG:{EPSG} attendu."
        )
    expected_shape = data["ground_elevation_m"].shape
    for key in (
        "ground_valid", "ground_return_count", "obstacle_height_max_m",
        "obstacle_height_mean_m", "obstacle_density_ge_2m",
        "obstacle_density_ge_5m", "obstacle_density_ge_10m",
        "terrain_slope_deg", "downslope_azimuth_deg",
        "orthophoto_excess_green_proxy",
    ):
        if data[key].shape != expected_shape:
            raise ValueError(
                f"Dimension incohérente dans le paquet: {key}={data[key].shape}, "
                f"attendu {expected_shape}."
            )
    return data


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Construit une couche géométrique commune à partir des rasters LiDAR déjà dérivés."
    )
    parser.add_argument("--data-dir", type=Path, required=True,
                        help="Dossier contenant les quatre rasters LiDAR et l'orthophoto 2023.")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="Dossier de sortie; défaut: <data-dir>/urban_geometry.")
    parser.add_argument("--radius-m", type=float, default=300.0,
                        help="Demi-largeur du carré autour du 207 rue Ball (défaut: 300 m).")
    parser.add_argument("--center-x", type=float, default=CENTER_X,
                        help="Coordonnée X MTM7 EPSG:2949 du centre.")
    parser.add_argument("--center-y", type=float, default=CENTER_Y,
                        help="Coordonnée Y MTM7 EPSG:2949 du centre.")
    parser.add_argument("--resolution-m", type=float, default=1.0,
                        help="Résolution cible en mètres; doit correspondre au MNT source.")
    args = parser.parse_args()
    output_dir = args.output_dir or (args.data_dir / "urban_geometry")
    try:
        build_geometry(
            data_dir=args.data_dir,
            output_dir=output_dir,
            radius_m=args.radius_m,
            center_x=args.center_x,
            center_y=args.center_y,
            resolution_m=args.resolution_m,
        )
    except Exception as exc:
        print(f"ERREUR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
