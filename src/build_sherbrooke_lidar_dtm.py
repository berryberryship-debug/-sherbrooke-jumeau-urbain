#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build a first-pass 1 m ground-return DTM from three MRNF LAZ tiles.

Inputs are read only. Outputs are written under data/derived/.
The DTM uses the arithmetic mean of LAS class 2 points in each 1 m cell.
Cells with no class 2 points are retained as NoData; no interpolation is done.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import laspy
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from rasterio.transform import from_origin


ROOT = Path(__file__).resolve().parent
LAZ_DIR = ROOT / "data" / "laz"
OUT_DIR = ROOT / "data" / "derived"

TILES = [
    "25_1975024F07_DC.laz",
    "25_1985024F07_DC.laz",
    "25_1995024F07_DC.laz",
]

CRS_EPSG = 2949
X_MIN = 197000.0
X_MAX = 200000.0
Y_MIN = 5024000.0
Y_MAX = 5025000.0
RESOLUTION_M = 1.0
NODATA = -9999.0

WIDTH = int(round((X_MAX - X_MIN) / RESOLUTION_M))  # 3000 columns
HEIGHT = int(round((Y_MAX - Y_MIN) / RESOLUTION_M))  # 1000 rows
TILE_WIDTH = 1000
CELL_COUNT_PER_TILE = HEIGHT * TILE_WIDTH


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    missing = [name for name in TILES if not (LAZ_DIR / name).is_file()]
    if missing:
        raise FileNotFoundError(
            "Fichiers LAZ manquants dans " + str(LAZ_DIR) + ": " + ", ".join(missing)
        )

    # Accumulated arrays for the full 3 km x 1 km raster.
    sum_z = np.zeros((HEIGHT, WIDTH), dtype=np.float64)
    counts = np.zeros((HEIGHT, WIDTH), dtype=np.uint32)
    tile_report: list[dict[str, object]] = []

    print("Construction du MNT LiDAR — classe 2 uniquement")
    print(f"Domaine : X [{X_MIN:.0f}, {X_MAX:.0f}] m; Y [{Y_MIN:.0f}, {Y_MAX:.0f}] m")
    print(f"Grille : {WIDTH} x {HEIGHT} cellules de {RESOLUTION_M:g} m")
    print(f"CRS horizontal attendu : EPSG:{CRS_EPSG}")

    for tile_index, filename in enumerate(TILES):
        path = LAZ_DIR / filename
        tile_x_min = X_MIN + tile_index * TILE_WIDTH
        tile_x_max = tile_x_min + TILE_WIDTH
        tile_sum = np.zeros(CELL_COUNT_PER_TILE, dtype=np.float64)
        tile_count = np.zeros(CELL_COUNT_PER_TILE, dtype=np.uint32)
        tile_ground_points = 0

        with laspy.open(path) as reader:
            header = reader.header
            crs = header.parse_crs()
            epsg = crs.to_epsg() if crs is not None else None
            if epsg != CRS_EPSG:
                raise ValueError(
                    f"CRS inattendu pour {filename}: {epsg!r}; attendu {CRS_EPSG}."
                )

            print(f"\n{filename}")
            print(f"  Points dans l'en-tête : {header.point_count:,}")
            print(f"  Emprise XYZ : min={header.mins}, max={header.maxs}")
            print(f"  EPSG : {epsg}")

            for chunk in reader.chunk_iterator(1_000_000):
                class_values = np.asarray(chunk.classification)
                ground_mask = class_values == 2
                if not np.any(ground_mask):
                    continue

                x = np.asarray(chunk.x, dtype=np.float64)[ground_mask]
                y = np.asarray(chunk.y, dtype=np.float64)[ground_mask]
                z = np.asarray(chunk.z, dtype=np.float64)[ground_mask]

                # Half-open X intervals avoid double-counting points on tile seams.
                if tile_index < len(TILES) - 1:
                    inside_x = (x >= tile_x_min) & (x < tile_x_max)
                else:
                    inside_x = (x >= tile_x_min) & (x <= tile_x_max)
                inside = (
                    inside_x
                    & (y >= Y_MIN)
                    & (y <= Y_MAX)
                    & np.isfinite(z)
                )
                if not np.any(inside):
                    continue

                xv = x[inside]
                yv = y[inside]
                zv = z[inside]

                cols = np.floor((xv - tile_x_min) / RESOLUTION_M).astype(np.int32)
                rows = np.floor((Y_MAX - yv) / RESOLUTION_M).astype(np.int32)
                # Include points exactly on the outer east/south boundary.
                cols = np.clip(cols, 0, TILE_WIDTH - 1)
                rows = np.clip(rows, 0, HEIGHT - 1)
                flat = rows.astype(np.int64) * TILE_WIDTH + cols

                tile_sum += np.bincount(
                    flat, weights=zv, minlength=CELL_COUNT_PER_TILE
                )
                tile_count += np.bincount(
                    flat, minlength=CELL_COUNT_PER_TILE
                ).astype(np.uint32, copy=False)
                tile_ground_points += int(zv.size)

        tile_sum_2d = tile_sum.reshape(HEIGHT, TILE_WIDTH)
        tile_count_2d = tile_count.reshape(HEIGHT, TILE_WIDTH)
        col_start = tile_index * TILE_WIDTH
        col_end = col_start + TILE_WIDTH
        sum_z[:, col_start:col_end] = tile_sum_2d
        counts[:, col_start:col_end] = tile_count_2d

        tile_report.append(
            {
                "file": filename,
                "file_size_bytes": path.stat().st_size,
                "header_point_count": int(header.point_count),
                "ground_class_2_points_in_domain": tile_ground_points,
                "horizontal_epsg": epsg,
                "x_interval_m": [tile_x_min, tile_x_max],
            }
        )
        print(f"  Points de sol (classe 2) retenus : {tile_ground_points:,}")

    valid = counts > 0
    if not np.any(valid):
        raise RuntimeError("Aucun point de classe 2 n'a été rasterisé.")

    dtm = np.full((HEIGHT, WIDTH), NODATA, dtype=np.float32)
    dtm[valid] = (sum_z[valid] / counts[valid]).astype(np.float32)

    transform = from_origin(X_MIN, Y_MAX, RESOLUTION_M, RESOLUTION_M)
    dtm_path = OUT_DIR / "sherbrooke_dtm_1m.tif"
    density_path = OUT_DIR / "sherbrooke_ground_density_1m.tif"
    relief_png = OUT_DIR / "sherbrooke_dtm_elevation_1m.png"
    density_png = OUT_DIR / "sherbrooke_ground_density_1m.png"
    manifest_path = OUT_DIR / "sherbrooke_lidar_dtm_manifest.json"

    base_profile = {
        "driver": "GTiff",
        "height": HEIGHT,
        "width": WIDTH,
        "count": 1,
        "crs": f"EPSG:{CRS_EPSG}",
        "transform": transform,
        "compress": "deflate",
        "tiled": True,
        "blockxsize": 256,
        "blockysize": 256,
    }

    dtm_profile = {
        **base_profile,
        "dtype": "float32",
        "nodata": NODATA,
        "predictor": 3,
    }
    with rasterio.open(dtm_path, "w", **dtm_profile) as dataset:
        dataset.write(dtm, 1)
        dataset.set_band_description(1, "Mean elevation of LAS class 2 ground returns (m)")
        dataset.update_tags(
            source="MRNF Quebec LiDAR, 2024_Estrie_LiDAR project; acquisition date 2025-04-21 per index",
            input_files=", ".join(TILES),
            ground_classification="LAS class 2",
            cell_aggregation="arithmetic mean of class 2 returns within each 1 m cell",
            interpolation="none; empty cells are NoData",
            horizontal_crs=f"EPSG:{CRS_EPSG}",
            vertical_reference="CGVD 1928 according to MRNF index metadata; not independently confirmed from LAZ VLR in this script",
        )

    density_profile = {
        **base_profile,
        "dtype": "uint32",
        "nodata": None,
        "predictor": 2,
    }
    with rasterio.open(density_path, "w", **density_profile) as dataset:
        dataset.write(counts, 1)
        dataset.set_band_description(1, "Number of LAS class 2 ground returns per 1 m cell")
        dataset.update_tags(
            source="Same three MRNF LAZ files as the DTM",
            ground_classification="LAS class 2",
            zero_value="No class 2 points in cell",
            horizontal_crs=f"EPSG:{CRS_EPSG}",
        )

    # Elevation image with NoData cells masked; this is a visualization, not a new dataset.
    masked_dtm = np.ma.masked_where(~valid, dtm)
    fig, ax = plt.subplots(figsize=(15, 5.5), constrained_layout=True)
    image = ax.imshow(
        masked_dtm,
        extent=(X_MIN, X_MAX, Y_MIN, Y_MAX),
        origin="upper",
        aspect="auto",
        cmap="terrain",
    )
    ax.set_title("Sherbrooke — relief LiDAR, moyenne des retours sol (classe 2), 1 m")
    ax.set_xlabel("Easting MTM zone 7 (m)")
    ax.set_ylabel("Northing MTM zone 7 (m)")
    fig.colorbar(image, ax=ax, label="Élévation (m)")
    fig.savefig(relief_png, dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(15, 5.5), constrained_layout=True)
    density_image = ax.imshow(
        counts,
        extent=(X_MIN, X_MAX, Y_MIN, Y_MAX),
        origin="upper",
        aspect="auto",
        cmap="viridis",
    )
    ax.set_title("Sherbrooke — nombre de retours sol LiDAR par cellule de 1 m")
    ax.set_xlabel("Easting MTM zone 7 (m)")
    ax.set_ylabel("Northing MTM zone 7 (m)")
    fig.colorbar(density_image, ax=ax, label="Points de classe 2 / cellule")
    fig.savefig(density_png, dpi=180)
    plt.close(fig)

    valid_elevations = dtm[valid].astype(np.float64)
    total_ground_points = int(counts.sum(dtype=np.uint64))
    valid_cells = int(valid.sum())
    total_cells = int(HEIGHT * WIDTH)

    manifest = {
        "dataset": "Sherbrooke first-pass LiDAR ground-return DTM",
        "source": "MRNF Quebec LiDAR index and LAZ tile files",
        "project": "2024_Estrie_LiDAR",
        "acquisition_date_from_index": "2025-04-21",
        "horizontal_crs": f"EPSG:{CRS_EPSG} — NAD83(CSRS) / MTM zone 7",
        "vertical_reference_from_index": "CGVD 1928; LAZ vertical CRS not independently verified here",
        "extent_m": {"xmin": X_MIN, "xmax": X_MAX, "ymin": Y_MIN, "ymax": Y_MAX},
        "raster": {"width": WIDTH, "height": HEIGHT, "resolution_m": RESOLUTION_M},
        "method": "Arithmetic mean of LAS class 2 returns in each 1 m cell; no interpolation; empty cells retained as NoData.",
        "nodata_elevation": NODATA,
        "ground_points_used": total_ground_points,
        "valid_cells": valid_cells,
        "total_cells": total_cells,
        "coverage_percent": 100.0 * valid_cells / total_cells,
        "elevation_statistics_m": {
            "minimum": float(valid_elevations.min()),
            "mean": float(valid_elevations.mean()),
            "maximum": float(valid_elevations.max()),
        },
        "tiles": tile_report,
        "outputs": [dtm_path.name, density_path.name, relief_png.name, density_png.name],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\nRÉSULTATS")
    print(f"Points de classe 2 utilisés : {total_ground_points:,}")
    print(f"Cellules renseignées : {valid_cells:,} / {total_cells:,} ({manifest['coverage_percent']:.2f} %)")
    print(
        "Élévation des cellules valides (m) : "
        f"min={valid_elevations.min():.3f}, "
        f"moyenne={valid_elevations.mean():.3f}, "
        f"max={valid_elevations.max():.3f}"
    )
    print(f"\nFichiers produits dans : {OUT_DIR}")
    for output in (dtm_path, density_path, relief_png, density_png, manifest_path):
        print(f"  {output.name} — {output.stat().st_size:,} octets")

    print("\nNOTE : MNT préliminaire dérivé des retours classés au sol; ce n'est pas un produit DTM officiel validé.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERREUR: {exc}", file=sys.stderr)
        raise
