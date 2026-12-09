#!/usr/bin/env python3
"""Build 3D UTM Zone 12N MODFLOW 6 hydrostratigraphic DIS grid for Jackson Hole.

Outputs (all in SI meters, UTM Zone 12N EPSG:26912, NAVD88 meters vertically):
  - /hd2/cache/powjh-water-map/mf6/grid_3d.npz
  - /hd2/cache/powjh-water-map/mf6/grid_3d_meta.json
  - /hd2/cache/powjh-water-map/mf6/qa_grid_zones.png

Run with ~/.venv/bin/python (requires numpy, scipy, pyproj, rasterio, shapely,
requests, matplotlib).
"""

from __future__ import annotations

import argparse
import datetime as dt
import heapq
import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
import numpy as np
import pyproj
import rasterio
from rasterio.features import rasterize
from rasterio.transform import from_bounds
import requests
from scipy.interpolate import RBFInterpolator
from scipy.ndimage import (
    binary_dilation,
    binary_fill_holes,
    distance_transform_edt,
    gaussian_filter,
    label,
    map_coordinates,
)
from scipy.spatial import cKDTree
import shapely
from shapely.geometry import LineString, box as shapely_box, shape as shapely_shape
from shapely.ops import unary_union

ROOT_DIR = Path("/srv/work/powjh-water-map")
DATA_DIR = ROOT_DIR / "data"
DEM_PATH = Path("/hd2/cache/powjh-water-map/dem/jh_3dep_10m.tif")
MF6_DIR = Path("/hd2/cache/powjh-water-map/mf6")
NHD_CACHE_FALLBACK = Path("/hd2/cache/powjh-water-map/nhd_streams_cache.json")
NHD_L6_URL = "https://hydro.nationalmap.gov/arcgis/rest/services/nhd/MapServer/6/query"

# Import exact 287-unit geology hydro-class mapping & GeologyStack from sibling scripts
sys.path.insert(0, str(ROOT_DIR / "scripts"))
from build_flow_field import classify_geol_symbol  # noqa: E402
from build_hydro_3d import GeologyStack  # noqa: E402

FT_TO_M = 0.3048
M_TO_FT = 1.0 / FT_TO_M

# Structured 3D DIS grid in UTM Zone 12N (EPSG:26912)
X_MIN = 504500.0
X_MAX = 540000.0
Y_MIN = 4788000.0
Y_MAX = 4837000.0
DELR = 100.0
DELC = 100.0
NCOL = int(round((X_MAX - X_MIN) / DELR))  # 355
NROW = int(round((Y_MAX - Y_MIN) / DELC))  # 490
NLAY = 6

# Valley butte bounding boxes (lon_w, lat_s, lon_e, lat_n)
BUTTE_BOXES: dict[str, tuple[float, float, float, float]] = {
    "west_gv_butte": (-110.822, 43.465, -110.775, 43.538),
    "east_gv_butte": (-110.785, 43.475, -110.730, 43.548),
    "blacktail_butte": (-110.715, 43.605, -110.660, 43.662),
    "snow_king_flank": (-110.780, 43.455, -110.730, 43.475),
}

# JAC Pinedale glacial outwash terrace box (Wright 2013 K = 1,200-2,900 ft/d)
JAC_TERRACE_BOX = (-110.790, 43.550, -110.700, 43.645)

# West Bank / Fish Creek high-T alluvium box (Nelson 1992)
WEST_BANK_BOX = (-110.895, 43.465, -110.810, 43.595)

# JAC west-ramp / apron PFAS source footprint (~650m x 300m)
JAC_APRON_BOX = (-110.7395, 43.5985, -110.7355, 43.6048)

# 9 explicit physical hydrogeologic zones
ZONE_CATALOG: dict[str, dict[str, Any]] = {
    "1": {"id": 1, "name": "Coarse Snake River Alluvium / Outwash", "symbols_hint": "Qal, Qag, Qa, Qao", "color": "#f6d76b"},
    "2": {"id": 2, "name": "Floodplain / Overbank Alluvium", "symbols_hint": "Qfp, Qal2, Qac", "color": "#f3b34c"},
    "3": {"id": 3, "name": "Alluvial Fan & Terrace Gravel", "symbols_hint": "Qtg, Qf, Qaf", "color": "#d9924c"},
    "4": {"id": 4, "name": "Glacial Drift, Moraine & Loess", "symbols_hint": "Qg, Qgm, Ql, Qgt", "color": "#a7c4a0"},
    "5": {"id": 5, "name": "Colluvium, Landslide & Tertiary Basin Fill", "symbols_hint": "Qls, Qc, Tte, Tcd, basal fill", "color": "#c9a87c"},
    "6": {"id": 6, "name": "Fractured Sedimentary / Paleozoic Bedrock", "symbols_hint": "Mm, Dd, IPt, Pzs, basement", "color": "#8c8f94"},
    "7": {"id": 7, "name": "JAC Pinedale Glacial Outwash Terrace (Wright 2013)", "symbols_hint": "Qtg east-bank airport-Moose terrace", "color": "#e35d5b"},
    "8": {"id": 8, "name": "West Bank / Fish Creek Alluvium (Nelson 1992)", "symbols_hint": "Class 1-3 west of Snake River", "color": "#3fb0c9"},
    "9": {"id": 9, "name": "Bedrock Buttes (W/E GV Butte, Blacktail, Snow King)", "symbols_hint": "Tight bedrock core L2-L6 (L1=zone 5)", "color": "#4f3a65"},
}

RIV_GROUPS: dict[int, dict[str, Any]] = {
    1: {"id": 1, "name": "snake_upper", "gage": "13013650->13018750", "bed_depth_m": 1.5, "width_m": 65.0},
    2: {"id": 2, "name": "snake_lower", "gage": "13018750", "bed_depth_m": 1.5, "width_m": 60.0},
    3: {"id": 3, "name": "gros_ventre", "gage": "13015000", "bed_depth_m": 1.0, "width_m": 25.0},
    4: {"id": 4, "name": "fish_creek", "gage": "13016450", "bed_depth_m": 0.8, "width_m": 10.0},
    5: {"id": 5, "name": "flat_creek_upper", "gage": "13018350", "bed_depth_m": 0.8, "width_m": 10.0},
    6: {"id": 6, "name": "flat_creek_lower", "gage": "13018350", "bed_depth_m": 0.8, "width_m": 10.0},
    7: {"id": 7, "name": "hoback", "gage": "13019500", "bed_depth_m": 1.0, "width_m": 22.0},
}

# Reference USGS stream gage coordinates (WGS84 lon, lat, from usgs_live_snapshot.json / NWIS)
USGS_GAGES: dict[str, tuple[float, float]] = {
    "13013650": (-110.71547, 43.65406),  # Snake River at Moose
    "13018750": (-110.73861, 43.37222),  # Snake River blw Flat Creek nr Jackson
    "13014500": (-110.62306, 43.62089),  # Gros Ventre River at Kelly
    "13015000": (-110.75030, 43.56250),  # Gros Ventre River at Zenith
    "13016450": (-110.87160, 43.50076),  # Fish Creek at Wilson
    "13018350": (-110.79703, 43.45836),  # Flat Creek below Cache Creek nr Jackson
    "13019500": (-110.68019, 43.30528),  # Hoback River near Jackson
}


def utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def project_geom(geom: Any, transformer: pyproj.Transformer) -> Any:
    def _xf(coords: np.ndarray) -> np.ndarray:
        ux, uy = transformer.transform(coords[:, 0], coords[:, 1])
        return np.column_stack([ux, uy])

    return shapely.transform(geom, _xf)


def build_horizontal_grid() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, pyproj.Transformer, pyproj.Transformer]:
    """Construct 490x355 UTM 12N 100m grid (row 0 = north, col 0 = west)."""
    xc = X_MIN + (np.arange(NCOL, dtype=np.float64) + 0.5) * DELR
    yc = Y_MAX - (np.arange(NROW, dtype=np.float64) + 0.5) * DELC
    x_2d, y_2d = np.meshgrid(xc, yc)
    to_utm = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:26912", always_xy=True)
    from_utm = pyproj.Transformer.from_crs("EPSG:26912", "EPSG:4326", always_xy=True)
    lon_2d, lat_2d = from_utm.transform(x_2d, y_2d)
    return xc, yc, x_2d, y_2d, lon_2d, lat_2d, to_utm, from_utm


def load_dem_and_sample_top(
    dem_path: Path, lon_2d: np.ndarray, lat_2d: np.ndarray
) -> tuple[np.ndarray, np.ndarray, Any, Any]:
    """Load 10m 3DEP DEM and bilinearly sample top_m (NAVD88 m) onto 490x355 grid."""
    with rasterio.open(dem_path) as src:
        dem_arr = src.read(1).astype(np.float32)
        dem_tr = src.transform
        dem_inv = ~src.transform
    if not np.isfinite(dem_arr).all():
        raise RuntimeError(f"Non-finite pixels in DEM {dem_path}")

    col_f, row_f = dem_inv * (lon_2d, lat_2d)
    top_m = map_coordinates(
        dem_arr, [row_f - 0.5, col_f - 0.5], order=1, mode="nearest"
    ).astype(np.float32)
    return top_m, dem_arr, dem_tr, dem_inv


def rasterize_geology_utm(
    data_dir: Path, to_utm: pyproj.Transformer
) -> tuple[np.ndarray, np.ndarray, list[dict[str, str]]]:
    """Rasterize 4-tier vector geology stack directly onto the 100m UTM 12N grid."""
    t0 = time.monotonic()
    geol = GeologyStack(data_dir)
    utm_transform = from_bounds(X_MIN, Y_MIN, X_MAX, Y_MAX, NCOL, NROW)
    geol_idx = np.full((NROW, NCOL), 65535, dtype=np.uint16)

    # Render lowest priority first, highest priority last (detailed_24k wins)
    for layer in reversed(geol.layers):
        shapes_utm = []
        for geom, idx in zip(layer["geoms"], layer["idxs"]):
            g_utm = project_geom(geom, to_utm)
            if not g_utm.is_empty:
                shapes_utm.append((g_utm, int(idx)))
        if shapes_utm:
            rasterize(
                shapes=shapes_utm,
                out=geol_idx,
                transform=utm_transform,
                all_touched=False,
            )

    # Fill tiny edge strips outside STUDY_BBOX (e.g. lat 43.680..43.686 at Moose north edge,
    # lat 43.244..43.250 at Hoback south edge) from nearest valid geology polygon cell.
    missing = geol_idx == 65535
    if missing.any():
        _, nn_idx = distance_transform_edt(missing, return_indices=True)
        geol_idx = np.where(missing, geol_idx[nn_idx[0], nn_idx[1]], geol_idx)

    # Map every palette entry through build_flow_field.classify_geol_symbol (1..6)
    pal_cls = np.array([classify_geol_symbol(p["symbol"]) for p in geol.palette], dtype=np.int16)
    base_zone = np.where(
        geol_idx < len(geol.palette),
        pal_cls[np.minimum(geol_idx, max(0, len(geol.palette) - 1))],
        6,
    ).astype(np.int16)
    print(
        f"[GEOL] Rasterized 4-tier geology directly in UTM 12N in {time.monotonic() - t0:.2f}s "
        f"(edge-filled {int(missing.sum())} cells) | class counts: {dict(Counter(base_zone.ravel().tolist()))}"
    )
    return geol_idx, base_zone, geol.palette


def sample_tps_prior_wt(
    data_dir: Path, lon_2d: np.ndarray, lat_2d: np.ndarray, top_m: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample TPS prior water-table elevation (m NAVD88) and vadose depth (m) from hydro_grid.bin."""
    meta = json.loads((data_dir / "hydro_grid_meta.json").read_text(encoding="utf-8"))
    nx_hi, ny_hi = int(meta["nx"]), int(meta["ny"])
    west, south, east, north = meta["bbox"]
    dx, dy = (east - west) / nx_hi, (north - south) / ny_hi

    raw = (data_dir / "hydro_grid.bin").read_bytes()
    n_hi = nx_hi * ny_hi
    wt_hi = np.frombuffer(raw, dtype="<u2", count=n_hi, offset=n_hi * 2).reshape(ny_hi, nx_hi)

    c_f = np.clip((lon_2d - west) / dx - 0.5, 0.0, nx_hi - 1.0)
    r_f = np.clip((north - lat_2d) / dy - 0.5, 0.0, ny_hi - 1.0)
    r_nn = np.rint(r_f).astype(np.int32)
    c_nn = np.rint(c_f).astype(np.int32)

    has_wt = wt_hi[r_nn, c_nn] > 0
    # Bilinear interpolation over valid neighborhood (fallback to nearest valid)
    wt_hi_f = np.where(wt_hi > 0, wt_hi.astype(np.float64) * 0.5 * FT_TO_M, np.nan)
    wt_nn = wt_hi_f[r_nn, c_nn]

    # Simple bilinear using mask-weighted weights
    r0 = np.clip(np.floor(r_f).astype(np.int32), 0, ny_hi - 2)
    c0 = np.clip(np.floor(c_f).astype(np.int32), 0, nx_hi - 2)
    dr = r_f - r0
    dc = c_f - c0
    w00 = (1.0 - dr) * (1.0 - dc)
    w01 = (1.0 - dr) * dc
    w10 = dr * (1.0 - dc)
    w11 = dr * dc
    v00 = wt_hi_f[r0, c0]
    v01 = wt_hi_f[r0, c0 + 1]
    v10 = wt_hi_f[r0 + 1, c0]
    v11 = wt_hi_f[r0 + 1, c0 + 1]
    num = np.zeros_like(top_m, dtype=np.float64)
    den = np.zeros_like(top_m, dtype=np.float64)
    for w, v in ((w00, v00), (w01, v01), (w10, v10), (w11, v11)):
        ok = np.isfinite(v)
        num += np.where(ok, w * v, 0.0)
        den += np.where(ok, w, 0.0)
    wt_prior_m = np.where(has_wt & (den > 0.0), num / np.maximum(den, 1e-12), wt_nn)
    wt_prior_m = np.where(has_wt & np.isfinite(wt_prior_m), np.minimum(wt_prior_m, top_m), np.nan).astype(np.float32)

    # Smooth vadose depth everywhere (nearest-neighbor fill outside TPS mask, then gentle Gaussian)
    vad_raw = np.where(np.isfinite(wt_prior_m), np.clip(top_m - wt_prior_m, 0.0, 60.0), np.nan)
    valid_mask = np.isfinite(vad_raw)
    _, nn_idx = distance_transform_edt(~valid_mask, return_indices=True)
    vad_filled = vad_raw[nn_idx[0], nn_idx[1]]
    vad_smooth = gaussian_filter(vad_filled.astype(np.float64), sigma=2.0).astype(np.float32)
    vadose_prior_m = np.where(valid_mask, np.clip(vad_raw, 0.0, 60.0), np.clip(vad_smooth, 2.0, 35.0)).astype(np.float32)
    return wt_prior_m, vadose_prior_m, has_wt


def fetch_river_geometries(
    data_dir: Path, to_utm: pyproj.Transformer
) -> dict[str, list[LineString]]:
    """Load high-res NHD Layer 6 mainstems (Snake, Gros Ventre, Hoback) and
    WDEQ impaired_streams.geojson (Fish Creek, Flat Creek) projected to UTM 12N."""
    t0 = time.monotonic()
    clip_utm = shapely_box(X_MIN, Y_MIN, X_MAX, Y_MAX)

    def _extract_lines(geom: Any) -> list[LineString]:
        if geom is None or geom.is_empty:
            return []
        gt = geom.geom_type
        if gt == "LineString":
            return [geom] if geom.length > 1.0 else []
        if gt in ("MultiLineString", "GeometryCollection"):
            out: list[LineString] = []
            for sub in geom.geoms:
                out.extend(_extract_lines(sub))
            return out
        return []

    rivers_utm: dict[str, list[LineString]] = {
        "snake": [],
        "gros_ventre": [],
        "fish_creek": [],
        "flat_creek": [],
        "hoback": [],
    }

    # 1. Fish Creek & Flat Creek from local data/impaired_streams.geojson (complete reaches to Snake)
    imp = json.loads((data_dir / "impaired_streams.geojson").read_text(encoding="utf-8"))
    fish_ids = {"WYSR170401030101_01", "WYSR170401030101_02"}
    flat_ids = {"WYSR170401030205_01", "WYSR170401030205_02", "WYSR170401030205_03"}
    for feat in imp.get("features") or []:
        au_id = (feat.get("properties") or {}).get("au_id")
        if au_id in fish_ids and feat.get("geometry"):
            g_utm = project_geom(shapely_shape(feat["geometry"]), to_utm).intersection(clip_utm)
            rivers_utm["fish_creek"].extend(_extract_lines(g_utm))
        elif au_id in flat_ids and feat.get("geometry"):
            g_utm = project_geom(shapely_shape(feat["geometry"]), to_utm).intersection(clip_utm)
            rivers_utm["flat_creek"].extend(_extract_lines(g_utm))

    # 2. Snake River, Gros Ventre River, Hoback River from USGS NHD MapServer Layer 4 (clean mainstems, fast; fallback Layer 6)
    nhd_feats = None
    nhd_urls = [
        ("Layer 4", "https://hydro.nationalmap.gov/arcgis/rest/services/nhd/MapServer/4/query", "GNIS_NAME IN ('Snake River','Gros Ventre River','Hoback River')", "GNIS_NAME,FTYPE,FCODE", 30),
        ("Layer 6", NHD_L6_URL, "gnis_name IN ('Snake River','Gros Ventre River','Hoback River')", "gnis_name,ftype,fcode", 45),
    ]
    for label_l, url_l, where_l, fields_l, to_s in nhd_urls:
        for attempt in range(1, 4):
            try:
                params = {
                    "geometry": "-110.96,43.24,-110.50,43.69",
                    "geometryType": "esriGeometryEnvelope",
                    "inSR": "4326",
                    "outSR": "4326",
                    "spatialRel": "esriSpatialRelIntersects",
                    "where": where_l,
                    "outFields": fields_l,
                    "f": "geojson",
                }
                resp = requests.get(
                    url_l, params=params, timeout=to_s, headers={"User-Agent": "powjh-water-map/1.0"}
                )
                resp.raise_for_status()
                payload = resp.json()
                if isinstance(payload, dict) and isinstance(payload.get("features"), list) and payload["features"]:
                    nhd_feats = payload["features"]
                    print(f"[RIV] Fetched {len(nhd_feats)} NHD {label_l} flowlines in {time.monotonic() - t0:.2f}s")
                    break
            except Exception as exc:
                print(
                    f"[RIV] WARNING: NHD {label_l} attempt {attempt}/3 failed ({exc})",
                    file=sys.stderr,
                )
                if attempt < 3:
                    time.sleep(2.0 * attempt)
        if nhd_feats:
            break

    name_map = {
        "Snake River": "snake",
        "Gros Ventre River": "gros_ventre",
        "Hoback River": "hoback",
    }
    if nhd_feats:
        for feat in nhd_feats:
            p = feat.get("properties") or {}
            gname = p.get("gnis_name") or p.get("GNIS_NAME")
            key = name_map.get(gname)
            if not key or not feat.get("geometry"):
                continue
            g_utm = project_geom(shapely_shape(feat["geometry"]), to_utm).intersection(clip_utm)
            rivers_utm[key].extend(_extract_lines(g_utm))
    elif NHD_CACHE_FALLBACK.is_file():
        cached = json.loads(NHD_CACHE_FALLBACK.read_text(encoding="utf-8"))
        for feat in cached.get("layer4") or []:
            gname = (feat.get("properties") or {}).get("GNIS_NAME")
            key = name_map.get(gname)
            if not key or not feat.get("geometry"):
                continue
            g_utm = project_geom(shapely_shape(feat["geometry"]), to_utm).intersection(clip_utm)
            rivers_utm[key].extend(_extract_lines(g_utm))

    for k, lines in rivers_utm.items():
        total_km = sum(ln.length for ln in lines) / 1000.0
        print(f"  [RIV] {k:14s}: {len(lines):3d} UTM polylines, total length = {total_km:.2f} km")
        if not lines:
            raise RuntimeError(f"Missing river polylines for {k}")
    return rivers_utm


def compute_snake_centerline_x(snake_lines: list[LineString], yc: np.ndarray) -> np.ndarray:
    """Compute representative Snake River UTM x-coordinate for every grid row (for east/west bank splits)."""
    pts_x = []
    pts_y = []
    for ln in snake_lines:
        n_seg = max(2, int(math.ceil(ln.length / 50.0)))
        for t in np.linspace(0.0, 1.0, n_seg):
            p = ln.interpolate(t, normalized=True)
            pts_x.append(p.x)
            pts_y.append(p.y)
    px = np.asarray(pts_x, dtype=np.float64)
    py = np.asarray(pts_y, dtype=np.float64)

    snake_x_row = np.full(NROW, np.nan, dtype=np.float64)
    for r in range(NROW):
        m = np.abs(py - yc[r]) <= 150.0
        if m.any():
            snake_x_row[r] = float(np.median(px[m]))
    valid = np.isfinite(snake_x_row)
    snake_x_row = np.interp(np.arange(NROW), np.flatnonzero(valid), snake_x_row[valid])
    return snake_x_row


def rasterize_river_mask(lines: list[LineString]) -> np.ndarray:
    """Rasterize river polylines onto the 490x355 UTM grid (all_touched=True for continuity)."""
    utm_transform = from_bounds(X_MIN, Y_MIN, X_MAX, Y_MAX, NCOL, NROW)
    arr = rasterize(
        shapes=((ln, 1) for ln in lines),
        out_shape=(NROW, NCOL),
        transform=utm_transform,
        fill=0,
        dtype=np.uint8,
        all_touched=True,
    )
    return arr > 0


def build_active_domain(
    top_m: np.ndarray,
    base_zone: np.ndarray,
    has_wt: np.ndarray,
    rivers_utm: dict[str, list[LineString]],
    to_utm: pyproj.Transformer,
) -> np.ndarray:
    """Build single connected 2D active valley + bedrock-butte domain (490x355 bool)."""
    # Core unconsolidated valley fill below 2,200 m
    valley_core = (base_zone <= 4) & (top_m <= 2200.0)
    dist_to_core_m = distance_transform_edt(~valley_core) * DELR

    # Include valley fill, alluvial fans, terraces, lower foothills (<= 2260 m), and river corridors
    cand = (top_m <= 2260.0) & (
        (base_zone <= 4)
        | has_wt
        | ((base_zone == 5) & (dist_to_core_m <= 800.0))
        | ((base_zone == 6) & (dist_to_core_m <= 400.0) & (top_m <= 2220.0))
    )

    # Ensure all 5 valley river corridors (<= 2260 m) have a 1-cell active collar
    all_riv_mask = np.zeros((NROW, NCOL), dtype=bool)
    for lines in rivers_utm.values():
        all_riv_mask |= rasterize_river_mask(lines)
    riv_collar = binary_dilation(all_riv_mask & (top_m <= 2260.0), iterations=1) & (top_m <= 2260.0)
    cand |= riv_collar

    # Keep the single 4-connected component containing Snake River @ Wilson Bridge
    lbl, _ = label(cand)
    wx, wy = to_utm.transform(-110.8400, 43.5015)
    wr = int(np.clip((Y_MAX - wy) / DELC, 0, NROW - 1))
    wc = int(np.clip((wx - X_MIN) / DELR, 0, NCOL - 1))
    main_lbl = int(lbl[wr, wc])
    if main_lbl == 0:
        raise RuntimeError("Wilson Bridge is not active in candidate valley domain!")
    active = lbl == main_lbl

    # Fill interior holes (West/East Gros Ventre Butte, Blacktail Butte summits!)
    # Restrict filled holes to <= 600 cells so we never swallow a mountain range block.
    filled = binary_fill_holes(active)
    holes = filled & (~active)
    hlbl, nholes = label(holes)
    for hid in range(1, nholes + 1):
        hm = hlbl == hid
        h_size = int(hm.sum())
        h_max_elev = float(top_m[hm].max())
        if h_size <= 600 and h_max_elev <= 2400.0:
            active |= hm

    # Re-verify single 4-connected component from Moose (y=4,836,300) to Hoback (y=4,788,600)
    lbl2, ncomp2 = label(active)
    assert ncomp2 == 1, f"Expected 1 connected active component, got {ncomp2}"
    r_moose = int((Y_MAX - 4836300.0) / DELC)
    r_hoback = int((Y_MAX - 4788600.0) / DELC)
    assert active[r_moose, :].any(), "Moose row (y=4,836,300) has no active cells"
    assert active[r_hoback, :].any(), "Hoback row (y=4,788,600) has no active cells"
    print(
        f"[DOMAIN] Active 2D cells: {int(active.sum()):,} / {NROW * NCOL:,} "
        f"({100.0 * active.mean():.1f}%) | elev={top_m[active].min():.1f}..{top_m[active].max():.1f} m | "
        f"row0 active={int(active[0].sum())}, row489 active={int(active[-1].sum())}"
    )
    return active


def detect_bedrock_buttes(
    top_m: np.ndarray,
    base_zone: np.ndarray,
    active: np.ndarray,
    x_2d: np.ndarray,
    y_2d: np.ndarray,
    lon_2d: np.ndarray,
    lat_2d: np.ndarray,
) -> tuple[np.ndarray, dict[str, int]]:
    """Detect West GV Butte, East GV Butte, Blacktail Butte, and Snow King flank.

    CRITICAL FIX: Detect cells inside mapped bedrock/Tertiary butte polygons OR
    where top_m > local_valley_floor_m + 10.0 inside each valley butte box,
    even if mantled by thin Ql loess or Qg2 glacial drift.
    """
    butte_mask = np.zeros((NROW, NCOL), dtype=bool)
    counts: dict[str, int] = {}

    for bname, (lon_w, lat_s, lon_e, lat_n) in BUTTE_BOXES.items():
        box_m = (
            active
            & (lon_2d >= lon_w)
            & (lon_2d <= lon_e)
            & (lat_2d >= lat_s)
            & (lat_2d <= lat_n)
        )
        # Fit a tilted plane z_floor(x, y) to surrounding/interior alluvial floor cells
        pad_box = (
            active
            & (lon_2d >= lon_w - 0.012)
            & (lon_2d <= lon_e + 0.012)
            & (lat_2d >= lat_s - 0.010)
            & (lat_2d <= lat_n + 0.010)
        )
        floor_cands = pad_box & np.isin(base_zone, [1, 2])
        if int(floor_cands.sum()) < 25:
            floor_cands = pad_box & np.isin(base_zone, [1, 2, 3])

        # Filter out high alluvial fans from valley-floor plane fit using lower 45th percentile
        z_cut = float(np.percentile(top_m[floor_cands], 45))
        floor_fit = floor_cands & (top_m <= z_cut + 8.0)
        fx = (x_2d[floor_fit] - X_MIN) / 1000.0
        fy = (y_2d[floor_fit] - Y_MIN) / 1000.0
        fz = top_m[floor_fit].astype(np.float64)
        A = np.column_stack([np.ones_like(fx), fx, fy])
        coef, _, _, _ = np.linalg.lstsq(A, fz, rcond=None)
        local_floor = (
            coef[0]
            + coef[1] * ((x_2d - X_MIN) / 1000.0)
            + coef[2] * ((y_2d - Y_MIN) / 1000.0)
        )

        # Butte bedrock criteria:
        # 1. Topographically elevated > 10.0 m above local valley floor (catches Ql-mantled buttes!)
        # 2. OR mapped bedrock/Tertiary outcrop (base_zone in {5, 6}) above valley floor + 3 m
        elev_above = top_m - local_floor
        is_butte = box_m & (
            (elev_above > 10.0)
            | (np.isin(base_zone, [5, 6]) & (elev_above > 3.0))
        )
        # Keep coherent connected components >= 4 cells (removes isolated 1-2 cell road/levee noise)
        blbl, nbc = label(is_butte)
        clean_butte = np.zeros_like(is_butte)
        for cid in range(1, nbc + 1):
            cm = blbl == cid
            if int(cm.sum()) >= 4:
                clean_butte |= cm

        butte_mask |= clean_butte
        counts[bname] = int(clean_butte.sum())
        print(
            f"  [BUTTE] {bname:16s}: {counts[bname]:4d} cells | "
            f"floor~{float(local_floor[box_m].mean()):.1f}m | "
            f"butte elev={top_m[clean_butte].min():.1f}..{top_m[clean_butte].max():.1f}m"
        )

    print(f"[BUTTE] Total bedrock butte cells: {int(butte_mask.sum()):,}")
    return butte_mask, counts


def build_alluvial_thickness(
    data_dir: Path,
    top_m: np.ndarray,
    base_zone: np.ndarray,
    butte_mask: np.ndarray,
    active: np.ndarray,
    x_2d: np.ndarray,
    y_2d: np.ndarray,
    to_utm: pyproj.Transformer,
) -> np.ndarray:
    """Build smooth Nolan & Miller (1995) / Nolan et al. (1998) valley-fill thickness B_alluv_m (m),
    floored by nearby cleaned alluvial well depths + 15 m."""
    # Control points (lon, lat, thickness_m) from Nolan & Miller (1995) / Nolan et al. (1998)
    ctrl_pts = [
        # Mid-valley & Wilson deep graben fill (~200-245 m)
        (-110.875, 43.500, 225.0),  # Wilson
        (-110.855, 43.525, 240.0),  # Fish Creek / West Bank mid-valley
        (-110.835, 43.560, 215.0),  # Aspens / Teton Village bench
        (-110.840, 43.470, 200.0),  # South Wilson / Fall Creek fan
        (-110.820, 43.435, 175.0),  # South Fall Creek
        # Gros Ventre confluence & airport outwash terrace (~140-175 m)
        (-110.790, 43.540, 140.0),  # Gros Ventre confluence
        (-110.745, 43.600, 165.0),  # Jackson Hole Airport terrace
        (-110.715, 43.650, 155.0),  # Moose throat
        (-110.675, 43.625, 110.0),  # Kelly / east GV bench
        # Town of Jackson & Flat Creek (~130-155 m)
        (-110.765, 43.480, 145.0),  # Jackson Town Square
        (-110.750, 43.510, 130.0),  # Elk Refuge / Flat Creek
        (-110.785, 43.420, 135.0),  # South Park / Pub Place
        (-110.770, 43.375, 105.0),  # Lower South Park
        # Tapering toward Hoback Junction & narrows (~30-55 m)
        (-110.733, 43.326, 45.0),   # Hoback Junction
        (-110.755, 43.290, 32.0),   # Snake canyon below Hoback Jct
        (-110.775, 43.252, 30.0),   # Hoback south narrows
        (-110.640, 43.290, 35.0),   # Hoback River valley east
    ]
    c_lon = np.array([p[0] for p in ctrl_pts], dtype=np.float64)
    c_lat = np.array([p[1] for p in ctrl_pts], dtype=np.float64)
    c_b = np.array([p[2] for p in ctrl_pts], dtype=np.float64)
    cx, cy = to_utm.transform(c_lon, c_lat)

    rbf = RBFInterpolator(
        np.column_stack([cx / 1000.0, cy / 1000.0]),
        c_b,
        kernel="thin_plate_spline",
        smoothing=1.5,
    )
    xy_km = np.column_stack([x_2d.ravel() / 1000.0, y_2d.ravel() / 1000.0])
    b_reg = rbf(xy_km).reshape(NROW, NCOL)
    b_reg = np.clip(b_reg, 25.0, 250.0)

    # Taper smoothly toward bedrock outcrops & bedrock buttes (10 m at bedrock)
    bedrock_mask = (base_zone == 6) | butte_mask | (~active)
    dist_bedrock_m = distance_transform_edt(~bedrock_mask) * DELR
    taper = np.clip(dist_bedrock_m / 900.0, 0.0, 1.0)
    b_alluv = 10.0 + (b_reg - 10.0) * np.sqrt(taper)

    # Floor by nearby cleaned alluvial well depths + 15 m (using cleaned wells.geojson!)
    wells_doc = json.loads((data_dir / "wells.geojson").read_text(encoding="utf-8"))
    well_floor = np.zeros((NROW, NCOL), dtype=np.float64)
    w_used = 0
    for feat in wells_doc.get("features") or []:
        p = feat.get("properties") or {}
        d_ft = p.get("total_depth_ft")
        if d_ft is None or float(d_ft) <= 0.0 or float(d_ft) > 950.0:
            continue
        lon, lat = feat["geometry"]["coordinates"][:2]
        ux, uy = to_utm.transform(float(lon), float(lat))
        c = int((ux - X_MIN) / DELR)
        r = int((Y_MAX - uy) / DELC)
        if 0 <= r < NROW and 0 <= c < NCOL and active[r, c] and (not butte_mask[r, c]) and base_zone[r, c] <= 4:
            d_m = min(float(d_ft) * FT_TO_M + 15.0, 260.0)
            if d_m > well_floor[r, c]:
                well_floor[r, c] = d_m
                w_used += 1

    # Gently dilate/smooth well-depth floor within ~300 m in alluvial valley fill
    if w_used > 0:
        from scipy.ndimage import maximum_filter
        wf_local = maximum_filter(well_floor, size=3)
        wf_smooth = gaussian_filter(wf_local, sigma=2.5)
        b_alluv = np.where((base_zone <= 4) & (~butte_mask) & active, np.maximum(b_alluv, wf_smooth), b_alluv)

    b_alluv = gaussian_filter(b_alluv, sigma=2.0)
    b_alluv = np.where(bedrock_mask, np.minimum(b_alluv, 15.0), b_alluv)
    b_alluv = np.clip(b_alluv, 10.0, 260.0).astype(np.float32)
    print(
        f"[STRAT] B_alluv_m (from {w_used} alluvial well-depth constraints): "
        f"active range={b_alluv[active].min():.1f}..{b_alluv[active].max():.1f} m "
        f"(median={float(np.median(b_alluv[active])):.1f} m)"
    )
    return b_alluv


def build_zones_3d(
    base_zone: np.ndarray,
    geol_idx: np.ndarray,
    palette: list[dict[str, str]],
    active: np.ndarray,
    butte_mask: np.ndarray,
    x_2d: np.ndarray,
    lon_2d: np.ndarray,
    lat_2d: np.ndarray,
    snake_x_row: np.ndarray,
    b_alluv_m: np.ndarray,
    top_m: np.ndarray,
    botm_m: np.ndarray,
) -> np.ndarray:
    """Build 6x490x355 hydrogeologic zone_id map (0=inactive, 1..9=physical zones)."""
    # Identify exact Qtg symbols for JAC terrace detection
    qtg_idxs = {i for i, p in enumerate(palette) if p["symbol"] in ("Qtg", "Qt")}
    is_qtg = np.isin(geol_idx, list(qtg_idxs))

    surf_zone = base_zone.copy()

    # Zone 7: JAC Pinedale Glacial Outwash Terrace (Qtg in airport-Golf&Tennis-Moose east-bank box)
    jw, js, je, jn = JAC_TERRACE_BOX
    east_of_snake = x_2d >= (snake_x_row[:, None] - 50.0)
    jac_box = (lon_2d >= jw) & (lon_2d <= je) & (lat_2d >= js) & (lat_2d <= jn)
    zone7_mask = active & jac_box & east_of_snake & (~butte_mask) & (is_qtg | (base_zone == 3))
    surf_zone[zone7_mask] = 7

    # Zone 8: West Bank / Fish Creek Alluvium (Class 1/2/3 west of Snake River)
    ww, ws, we, wn = WEST_BANK_BOX
    west_of_snake = x_2d < (snake_x_row[:, None] - 50.0)
    wb_box = (lon_2d >= ww) & (lon_2d <= we) & (lat_2d >= ws) & (lat_2d <= wn)
    zone8_mask = active & wb_box & west_of_snake & (~butte_mask) & np.isin(base_zone, [1, 2, 3])
    surf_zone[zone8_mask] = 8

    # Construct 6-layer zone_id
    zone_id = np.zeros((NLAY, NROW, NCOL), dtype=np.int16)
    alluvial_surf = np.isin(surf_zone, [1, 2, 3, 4, 7, 8])

    for k in range(NLAY):
        layer_top = top_m if k == 0 else botm_m[k - 1]
        layer_mid_depth = top_m - 0.5 * (layer_top + botm_m[k])

        if k == 0:
            z_k = surf_zone.copy()
            # Layer 1 on bedrock buttes: thin weathered skin (zone 5)
            z_k[butte_mask] = 5
        elif k in (1, 2, 3):
            z_k = surf_zone.copy()
            # Where shallow valley margin / Hoback narrows has thin alluvium, transition below B_alluv_m
            below_alluv = alluvial_surf & (layer_mid_depth > b_alluv_m)
            z_k[below_alluv] = 5
            deep_below = alluvial_surf & (layer_mid_depth > b_alluv_m + 35.0)
            z_k[deep_below] = 6
            # Layers 2-4 on bedrock buttes: tight bedrock zone 9!
            z_k[butte_mask] = 9
        elif k == 4:
            # Layer 5: lower basin fill (zone 5) in alluvial columns; bedrock (6) in bedrock columns; zone 9 in buttes
            z_k = np.where(base_zone == 6, 6, 5).astype(np.int16)
            z_k[alluvial_surf & (layer_mid_depth > b_alluv_m + 45.0)] = 6
            z_k[butte_mask] = 9
        else:
            # Layer 6: deep bedrock base (zone 6), keeping zone 9 in butte columns
            z_k = np.full((NROW, NCOL), 6, dtype=np.int16)
            z_k[butte_mask] = 9

        z_k[~active] = 0
        zone_id[k] = z_k

    for k in range(NLAY):
        cnt = Counter(zone_id[k][active].tolist())
        print(f"  [ZONE] Layer {k + 1}: {dict(sorted(cnt.items()))}")
    return zone_id


def build_riv_cells(
    rivers_utm: dict[str, list[LineString]],
    active: np.ndarray,
    top_m: np.ndarray,
    dem_arr: np.ndarray,
    dem_inv: Any,
    x_2d: np.ndarray,
    y_2d: np.ndarray,
    lon_2d: np.ndarray,
    lat_2d: np.ndarray,
    to_utm: pyproj.Transformer,
    from_utm: pyproj.Transformer,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Rasterize the 5 valley rivers into 7 stream groups with exact 10m DEM
    thalweg extraction, monotonic downstream profiles, and verified chainage."""

    def _cell_min_dem_m(r: int, c: int, lines_union: Any) -> tuple[float, float]:
        """Compute minimum 10m DEM thalweg elevation (m) inside 100m cell (r, c)
        near the river polyline, plus exact polyline length inside cell."""
        x0 = X_MIN + c * DELR
        x1 = x0 + DELR
        y1 = Y_MAX - r * DELC
        y0 = y1 - DELC
        cbox = shapely_box(x0, y0, x1, y1)
        inter = lines_union.intersection(cbox)
        cell_len = float(np.clip(inter.length, 40.0, 200.0)) if not inter.is_empty else 100.0

        # Sample dense 10m grid (10x10 = 100 sub-pixels) inside cell
        sub_x = x0 + (np.arange(10) + 0.5) * 10.0
        sub_y = y1 - (np.arange(10) + 0.5) * 10.0
        sx, sy = np.meshgrid(sub_x, sub_y)
        slon, slat = from_utm.transform(sx, sy)
        cf, rf = dem_inv * (slon, slat)
        elevs = map_coordinates(dem_arr, [rf - 0.5, cf - 0.5], order=1, mode="nearest")

        # Prefer pixels within 35 m of the river line inside the cell to capture true channel thalweg
        if not inter.is_empty:
            buf = inter.buffer(35.0)
            near = shapely.contains_xy(buf, sx, sy)
            if near.any():
                # 5th percentile of near-channel 10m pixels avoids single-pixel DEM noise while hitting thalweg
                return float(np.percentile(elevs[near], 5)), cell_len
        return float(np.percentile(elevs, 5)), cell_len

    def _order_cells_downstream(
        cells: list[tuple[int, int]],
        upstream_score_fn,
    ) -> tuple[list[tuple[int, int]], np.ndarray]:
        """Order rasterized river cells from upstream -> downstream via Dijkstra
        along the 8-connected river cell graph starting from the upstreammost cell."""
        cell_set = set(cells)
        # Pick upstreammost cell (highest upstream_score)
        start = max(cells, key=upstream_score_fn)

        # Build connected components in case a tiny 1-cell diagonal gap exists; bridge gaps greedily
        dist: dict[tuple[int, int], float] = {start: 0.0}
        pq: list[tuple[float, tuple[int, int]]] = [(0.0, start)]
        unvisited = set(cell_set)

        while unvisited:
            while pq:
                d, cur = heapq.heappop(pq)
                if cur not in unvisited:
                    continue
                unvisited.remove(cur)
                r, c = cur
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        if dr == 0 and dc == 0:
                            continue
                        nb = (r + dr, c + dc)
                        if nb in unvisited:
                            step = math.hypot(dr * DELC, dc * DELR)
                            nd = d + step
                            if nd < dist.get(nb, float("inf")):
                                dist[nb] = nd
                                heapq.heappush(pq, (nd, nb))
            if unvisited:
                # Bridge nearest unvisited cell to already-visited set
                vis_list = [p for p in cell_set if p not in unvisited]
                best_pair = None
                best_gap = float("inf")
                for u in unvisited:
                    for v in vis_list:
                        g = math.hypot((u[0] - v[0]) * DELC, (u[1] - v[1]) * DELR)
                        if g < best_gap:
                            best_gap = g
                            best_pair = (u, v)
                u, v = best_pair
                dist[u] = dist[v] + best_gap
                heapq.heappush(pq, (dist[u], u))

        ordered = sorted(cells, key=lambda rc: (dist[rc], -upstream_score_fn(rc)))
        d_arr = np.array([dist[rc] for rc in ordered], dtype=np.float64)
        max_d = max(float(d_arr.max()), 1.0)
        chain_frac = d_arr / max_d
        return ordered, chain_frac

    # Process rivers in priority order (Snake first, then Gros Ventre & Hoback, then Flat & Fish)
    # so receiving river owns confluence cells (zero duplicate (r, c) cells!)
    river_specs = [
        # (river_key, upstream_score_fn)
        ("snake", lambda rc: float(y_2d[rc[0], rc[1]])),  # North (Moose) -> South (Hoback)
        ("gros_ventre", lambda rc: float(x_2d[rc[0], rc[1]]) + 0.35 * float(y_2d[rc[0], rc[1]])),  # ENE -> WSW
        ("hoback", lambda rc: float(x_2d[rc[0], rc[1]]) - 0.5 * float(y_2d[rc[0], rc[1]])),  # SE -> NW
        ("flat_creek", lambda rc: float(x_2d[rc[0], rc[1]]) + float(y_2d[rc[0], rc[1]])),  # NE (Elk Refuge) -> SW (South Park)
        ("fish_creek", lambda rc: float(y_2d[rc[0], rc[1]])),  # North (Teton Village) -> South (Snake)
    ]

    occupied: dict[tuple[int, int], float] = {}  # (r, c) -> thalweg_m of higher-order river
    rows_out: list[list[float]] = []
    river_meta: dict[str, Any] = {}

    for rkey, score_fn in river_specs:
        lines = rivers_utm[rkey]
        lines_u = unary_union(lines)
        rmask = rasterize_river_mask(lines) & active
        rr, cc = np.nonzero(rmask)
        raw_cells = [(int(r), int(c)) for r, c in zip(rr, cc)]
        if not raw_cells:
            raise RuntimeError(f"No active cells rasterized for river {rkey}")

        ordered, chain_frac = _order_cells_downstream(raw_cells, score_fn)

        # Extract 10m DEM thalweg per cell along ordered stream
        raw_thalweg = np.empty(len(ordered), dtype=np.float64)
        cell_lens = np.empty(len(ordered), dtype=np.float64)
        for i, (r, c) in enumerate(ordered):
            tw, cl = _cell_min_dem_m(r, c, lines_u)
            raw_thalweg[i] = tw
            cell_lens[i] = cl

        # Enforce strict monotonic non-increasing thalweg profile from upstream -> downstream
        # (removes highway bridges / canyon wall spikes cleanly)
        mono_thalweg = np.minimum.accumulate(raw_thalweg)

        # Anchor tributary mouth so thalweg never drops below receiving Snake River thalweg
        confluence_elev = None
        for rc in reversed(ordered):
            if rc in occupied:
                confluence_elev = occupied[rc]
                break
            # Also check immediate 8-neighbors of mouth for receiving river cell
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if (rc[0] + dr, rc[1] + dc) in occupied:
                        confluence_elev = occupied[(rc[0] + dr, rc[1] + dc)]
                        break
                if confluence_elev is not None:
                    break
            if confluence_elev is not None:
                break
        if confluence_elev is not None:
            mono_thalweg = np.maximum(mono_thalweg, confluence_elev)
            # Re-assert non-increasing monotonicity after mouth floor
            mono_thalweg = np.minimum.accumulate(mono_thalweg)

        # Assign group_id & emit unique (r, c) cells
        kept_idx = []
        for i, (r, c) in enumerate(ordered):
            if (r, c) in occupied:
                continue
            lat = float(lat_2d[r, c])
            if rkey == "snake":
                gid = 1 if lat >= 43.493 else 2
            elif rkey == "gros_ventre":
                gid = 3
            elif rkey == "fish_creek":
                gid = 4
            elif rkey == "flat_creek":
                gid = 5 if lat > 43.486 else 6
            else:
                gid = 7

            gspec = RIV_GROUPS[gid]
            tw = float(mono_thalweg[i])
            rbot = tw - float(gspec["bed_depth_m"])
            occupied[(r, c)] = tw
            kept_idx.append(i)
            rows_out.append([
                float(r),
                float(c),
                float(gid),
                round(tw, 3),
                round(rbot, 3),
                round(float(chain_frac[i]), 5),
                round(float(cell_lens[i]), 2),
                float(gspec["width_m"]),
            ])

        # Record gage chainage positions along this river
        gage_anchors = {}
        for g_id, (glon, glat) in USGS_GAGES.items():
            gx, gy = to_utm.transform(glon, glat)
            d_best = float("inf")
            c_best = None
            for i, (r, c) in enumerate(ordered):
                d = math.hypot(float(x_2d[r, c]) - gx, float(y_2d[r, c]) - gy)
                if d < d_best:
                    d_best = d
                    c_best = (r, c, float(chain_frac[i]), float(mono_thalweg[i]))
            if c_best is not None and d_best < 1500.0:
                gage_anchors[g_id] = {
                    "row": c_best[0],
                    "col": c_best[1],
                    "dist_m": round(d_best, 1),
                    "chainage_frac": round(c_best[2], 5),
                    "thalweg_m": round(c_best[3], 2),
                }

        river_meta[rkey] = {
            "total_ordered_cells": len(ordered),
            "emitted_cells": len(kept_idx),
            "upstream_thalweg_m": round(float(mono_thalweg[0]), 2),
            "downstream_thalweg_m": round(float(mono_thalweg[-1]), 2),
            "total_drop_m": round(float(mono_thalweg[0] - mono_thalweg[-1]), 2),
            "gage_anchors": gage_anchors,
        }

    riv_cells = np.asarray(rows_out, dtype=np.float64)
    # Verify uniqueness of (row, col)
    rc_pairs = [(int(row[0]), int(row[1])) for row in riv_cells]
    assert len(rc_pairs) == len(set(rc_pairs)), "Duplicate (row, col) detected in riv_cells!"

    grp_counts = Counter(int(row[2]) for row in riv_cells)
    print(f"[RIV] Total unique RIV cells: {len(riv_cells):,}")
    for gid in sorted(RIV_GROUPS):
        gname = RIV_GROUPS[gid]["name"]
        sub = riv_cells[riv_cells[:, 2] == gid]
        print(
            f"  group {gid} ({gname:17s}): {grp_counts[gid]:4d} cells | "
            f"thalweg={sub[:, 3].max():.1f} -> {sub[:, 3].min():.1f} m"
        )
    return riv_cells, river_meta


def build_layer_bottoms(
    top_m: np.ndarray,
    vadose_prior_m: np.ndarray,
    b_alluv_m: np.ndarray,
    riv_cells: np.ndarray,
) -> np.ndarray:
    """Build strictly monotonic 6-layer stratigraphy botm_m (6x490x355, Float32)."""
    botm = np.empty((NLAY, NROW, NCOL), dtype=np.float64)

    # Layer 1 bottom: top_m - clip(vadose_prior_m + 8.0, 18.0, 28.0)
    l1_thick = np.clip(vadose_prior_m.astype(np.float64) + 8.0, 18.0, 28.0)
    botm[0] = top_m.astype(np.float64) - l1_thick

    # Guarantee every RIV cell satisfies rbot_m > botm[0] + 1.0 (lower botm[0] locally if ever needed)
    riv_lowered = 0
    for row in riv_cells:
        r, c = int(row[0]), int(row[1])
        rbot = float(row[4])
        if botm[0, r, c] >= rbot - 1.0:
            botm[0, r, c] = rbot - 1.5
            riv_lowered += 1

    # Layer 2 (shallow domestic + JH-1..4): 15 m thick
    botm[1] = botm[0] - 15.0
    # Layer 3 (intermediate outwash + JH-1.5D/JH-3DR/CT): 20 m thick
    botm[2] = botm[1] - 20.0
    # Layer 4 (Town of Jackson 200-245 ft municipal zone): 35 m thick
    botm[3] = botm[2] - 35.0
    # Layer 5 (lower basin fill): minimum(botm[3] - 45.0, top_m - maximum(B_alluv_m, 125.0))
    botm[4] = np.minimum(
        botm[3] - 45.0,
        top_m.astype(np.float64) - np.maximum(b_alluv_m.astype(np.float64), 125.0),
    )
    # Layer 6 (deep bedrock base): 80 m thick
    botm[5] = botm[4] - 80.0

    # Strict monotonicity & min thickness >= 5.0 m assertion everywhere
    thick_0 = top_m.astype(np.float64) - botm[0]
    assert float(thick_0.min()) >= 5.0, f"Layer 1 min thickness {thick_0.min():.2f}m < 5m"
    for k in range(1, NLAY):
        th = botm[k - 1] - botm[k]
        assert float(th.min()) >= 5.0, f"Layer {k + 1} min thickness {th.min():.2f}m < 5m"

    # Verify RIV cells strictly above botm[0] + 1.0
    for row in riv_cells:
        r, c = int(row[0]), int(row[1])
        rbot = float(row[4])
        assert rbot > botm[0, r, c] + 1.0, (
            f"RIV cell ({r},{c}) rbot={rbot:.2f} <= botm[0]+1.0={botm[0,r,c]+1.0:.2f}"
        )

    print(
        f"[LAYERS] Verified 6 strictly monotonic layers (min thick >= 5.0 m; riv_lowered={riv_lowered}):"
    )
    for k in range(NLAY):
        upper = top_m.astype(np.float64) if k == 0 else botm[k - 1]
        th = upper - botm[k]
        print(f"  L{k + 1}: thickness {th.min():.1f}..{th.max():.1f} m (med={np.median(th):.1f} m)")
    return botm.astype(np.float32)


def build_boundary_masks(
    active: np.ndarray,
    top_m: np.ndarray,
    base_zone: np.ndarray,
    butte_mask: np.ndarray,
    lon_2d: np.ndarray,
    lat_2d: np.ndarray,
    riv_cells: np.ndarray,
    x_2d: np.ndarray,
    snake_x_row: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build ghb_north, ghb_south, irrig_mask, and jac_apron_mask (all 490x355 bool)."""
    # GHB North: active alluvial/valley-floor cells along northern boundary (Moose throat, row=0)
    ghb_north = np.zeros((NROW, NCOL), dtype=bool)
    ghb_north[0, :] = active[0, :] & (top_m[0, :] <= 2120.0) & (base_zone[0, :] <= 4)

    # GHB South: active valley-floor / canyon cells along southern boundary (Hoback outflow, row=489)
    ghb_south = np.zeros((NROW, NCOL), dtype=bool)
    ghb_south[-1, :] = active[-1, :] & (top_m[-1, :] <= 1980.0)

    # Irrigation mask: West Bank / Lake Creek / Snake River floodplain & South Park irrigated meadows
    riv_mask = np.zeros((NROW, NCOL), dtype=bool)
    for row in riv_cells:
        riv_mask[int(row[0]), int(row[1])] = True

    west_bank_irrig = (
        active
        & (~butte_mask)
        & (~riv_mask)
        & np.isin(base_zone, [1, 2, 3])
        & (x_2d < snake_x_row[:, None] + 300.0)
        & (lat_2d >= 43.445)
        & (lat_2d <= 43.585)
        & (lon_2d >= -110.895)
        & (top_m <= 1975.0)
    )
    south_park_irrig = (
        active
        & (~butte_mask)
        & (~riv_mask)
        & np.isin(base_zone, [1, 2, 3])
        & (lat_2d >= 43.365)
        & (lat_2d <= 43.465)
        & (lon_2d >= -110.835)
        & (lon_2d <= -110.750)
        & (top_m <= 1900.0)
    )
    irrig_mask = west_bank_irrig | south_park_irrig

    # JAC west-ramp / apron PFAS source cells (~650m x 300m)
    aw, as_, ae, an = JAC_APRON_BOX
    jac_apron_mask = (
        active
        & (lon_2d >= aw)
        & (lon_2d <= ae)
        & (lat_2d >= as_)
        & (lat_2d <= an)
    )

    print(
        f"[MASKS] ghb_north={int(ghb_north.sum())} | ghb_south={int(ghb_south.sum())} | "
        f"irrig_mask={int(irrig_mask.sum()):,} | jac_apron_mask={int(jac_apron_mask.sum())}"
    )
    assert ghb_north.sum() >= 10, "ghb_north has too few cells"
    assert ghb_south.sum() >= 3, "ghb_south has too few cells"
    assert jac_apron_mask.sum() >= 12, "jac_apron_mask has too few cells"
    return ghb_north, ghb_south, irrig_mask, jac_apron_mask


def render_qa_map(
    out_path: Path,
    zone_id: np.ndarray,
    top_m: np.ndarray,
    riv_cells: np.ndarray,
    butte_mask: np.ndarray,
    jac_apron_mask: np.ndarray,
    ghb_north: np.ndarray,
    ghb_south: np.ndarray,
    to_utm: pyproj.Transformer,
) -> None:
    """Render QA map showing Layer 2 zone_id, RIV rivers, Bedrock Buttes, and JAC apron."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 11), dpi=160, gridspec_kw={"width_ratios": [1.35, 1.0]})

    colors = [
        "#e8ecef",  # 0 inactive
        ZONE_CATALOG["1"]["color"],
        ZONE_CATALOG["2"]["color"],
        ZONE_CATALOG["3"]["color"],
        ZONE_CATALOG["4"]["color"],
        ZONE_CATALOG["5"]["color"],
        ZONE_CATALOG["6"]["color"],
        ZONE_CATALOG["7"]["color"],
        ZONE_CATALOG["8"]["color"],
        ZONE_CATALOG["9"]["color"],
    ]
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(np.arange(-0.5, 10.5, 1.0), cmap.N)
    extent_km = [X_MIN / 1000.0, X_MAX / 1000.0, Y_MIN / 1000.0, Y_MAX / 1000.0]

    # Panel 1: Full valley Layer 2 hydrostratigraphic zones
    ax1.imshow(zone_id[1], cmap=cmap, norm=norm, extent=extent_km, origin="upper", interpolation="nearest")
    # Elevation contours on inactive mountains for geographic context
    ax1.contour(
        np.linspace(extent_km[0], extent_km[1], NCOL),
        np.linspace(extent_km[3], extent_km[2], NROW),
        top_m,
        levels=[1900, 2100, 2300, 2600, 3000],
        colors="#555555",
        linewidths=0.4,
        alpha=0.45,
    )

    # Plot RIV cells by stream group
    riv_colors = {
        1: "#0057b8",  # snake_upper
        2: "#003580",  # snake_lower
        3: "#00a6fb",  # gros_ventre
        4: "#00c49a",  # fish_creek
        5: "#ff6b6b",  # flat_creek_upper
        6: "#c1121f",  # flat_creek_lower
        7: "#7209b7",  # hoback
    }
    for gid, rcol in riv_colors.items():
        sub = riv_cells[riv_cells[:, 2] == gid]
        if len(sub) > 0:
            rx = (X_MIN + (sub[:, 1] + 0.5) * DELR) / 1000.0
            ry = (Y_MAX - (sub[:, 0] + 0.5) * DELC) / 1000.0
            ax1.scatter(rx, ry, s=2.2, c=rcol, marker="s", linewidths=0, zorder=4)

    # Highlight JAC apron and GHB boundaries
    jr, jc = np.nonzero(jac_apron_mask)
    ax1.scatter(
        (X_MIN + (jc + 0.5) * DELR) / 1000.0,
        (Y_MAX - (jr + 0.5) * DELC) / 1000.0,
        s=14, c="#ff00ff", edgecolors="black", linewidths=0.4, zorder=6, label="JAC Apron PFAS",
    )
    for gmask, gcol in ((ghb_north, "#00ff00"), (ghb_south, "#ffaa00")):
        gr, gc = np.nonzero(gmask)
        ax1.scatter(
            (X_MIN + (gc + 0.5) * DELR) / 1000.0,
            (Y_MAX - (gr + 0.5) * DELC) / 1000.0,
            s=8, c=gcol, marker="s", linewidths=0, zorder=5,
        )

    # Annotate key landmarks
    annots = [
        ("Moose", -110.7166, 43.6538),
        ("JAC Apron", -110.7375, 43.6016),
        ("Blacktail Butte", -110.690, 43.632),
        ("Teton Village", -110.828, 43.583),
        ("Wilson", -110.8755, 43.4998),
        ("W GV Butte", -110.800, 43.488),
        ("E GV Butte", -110.758, 43.515),
        ("Jackson", -110.7624, 43.4799),
        ("Hoback Jct", -110.7323, 43.3262),
    ]
    for label_txt, lo, la in annots:
        ux, uy = to_utm.transform(lo, la)
        ax1.plot(ux / 1000.0, uy / 1000.0, "ko", ms=3.5, zorder=7)
        ax1.text(
            ux / 1000.0 + 0.4,
            uy / 1000.0 + 0.3,
            label_txt,
            fontsize=8.2,
            fontweight="bold",
            color="#111111",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", alpha=0.82, edgecolor="none"),
            zorder=8,
        )

    ax1.set_title("MODFLOW 6 Layer 2 Hydrostratigraphic Zones + RIV + Buttes\n(UTM Zone 12N, 490x355 @ 100 m)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("UTM 12N Easting (km)")
    ax1.set_ylabel("UTM 12N Northing (km)")
    ax1.set_aspect("equal")

    # Panel 2: Zoom on Wilson / West & East GV Buttes / Jackson / JAC Airport
    ax2.imshow(zone_id[1], cmap=cmap, norm=norm, extent=extent_km, origin="upper", interpolation="nearest")
    ax2.contour(
        np.linspace(extent_km[0], extent_km[1], NCOL),
        np.linspace(extent_km[3], extent_km[2], NROW),
        top_m,
        levels=np.arange(1850, 2350, 50),
        colors="#222222",
        linewidths=0.45,
        alpha=0.55,
    )
    for gid, rcol in riv_colors.items():
        sub = riv_cells[riv_cells[:, 2] == gid]
        if len(sub) > 0:
            rx = (X_MIN + (sub[:, 1] + 0.5) * DELR) / 1000.0
            ry = (Y_MAX - (sub[:, 0] + 0.5) * DELC) / 1000.0
            ax2.scatter(rx, ry, s=6.5, c=rcol, marker="s", linewidths=0, zorder=4)
    ax2.scatter(
        (X_MIN + (jc + 0.5) * DELR) / 1000.0,
        (Y_MAX - (jr + 0.5) * DELC) / 1000.0,
        s=22, c="#ff00ff", edgecolors="black", linewidths=0.5, zorder=6,
    )
    for label_txt, lo, la in annots:
        ux, uy = to_utm.transform(lo, la)
        if 508000 <= ux <= 532000 and 4809000 <= uy <= 4834000:
            ax2.plot(ux / 1000.0, uy / 1000.0, "ko", ms=4, zorder=7)
            ax2.text(
                ux / 1000.0 + 0.3,
                uy / 1000.0 + 0.25,
                label_txt,
                fontsize=8.5,
                fontweight="bold",
                color="#111111",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white", alpha=0.86, edgecolor="none"),
                zorder=8,
            )

    ax2.set_xlim(508.0, 531.0)
    ax2.set_ylim(4809.0, 4834.0)
    ax2.set_title("Detail Zoom: West/East GV Buttes, Wilson, Jackson & JAC Terrace\n(50 m DEM contours; purple = Zone 9 tight bedrock)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("UTM 12N Easting (km)")
    ax2.set_ylabel("UTM 12N Northing (km)")
    ax2.set_aspect("equal")

    # Shared Legend
    legend_handles = [Patch(facecolor="#e8ecef", edgecolor="#aaaaaa", label="0: Inactive mountains")]
    for z in range(1, 10):
        zc = ZONE_CATALOG[str(z)]
        legend_handles.append(Patch(facecolor=zc["color"], edgecolor="#555555", label=f"{z}: {zc['name']}"))
    legend_handles.append(Patch(facecolor="#ff00ff", edgecolor="black", label="JAC Apron PFAS Source (21 cells)"))
    fig.legend(handles=legend_handles, loc="lower center", ncol=3, fontsize=8.5, frameon=True, bbox_to_anchor=(0.5, 0.01))

    plt.tight_layout(rect=[0.0, 0.11, 1.0, 1.0])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".tmp.png")
    fig.savefig(tmp_path, dpi=160)
    plt.close(fig)
    os.replace(tmp_path, out_path)
    print(f"[QA] Rendered {out_path} ({out_path.stat().st_size / 1e3:.1f} KB)")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build 3D UTM 12N MODFLOW 6 hydrostratigraphic grid.")
    parser.add_argument("--out-dir", type=Path, default=MF6_DIR, help="Output directory for grid_3d.npz/meta/QA PNG.")
    args = parser.parse_args()

    t0 = time.monotonic()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[GRID] Building 3D MODFLOW 6 DIS grid: {NLAY} layers x {NROW} rows x {NCOL} cols @ {DELR:.0f}m UTM 12N")
    xc, yc, x_2d, y_2d, lon_2d, lat_2d, to_utm, from_utm = build_horizontal_grid()
    top_m, dem_arr, _, dem_inv = load_dem_and_sample_top(DEM_PATH, lon_2d, lat_2d)
    geol_idx, base_zone, palette = rasterize_geology_utm(DATA_DIR, to_utm)
    wt_prior_m, vadose_prior_m, has_wt = sample_tps_prior_wt(DATA_DIR, lon_2d, lat_2d, top_m)
    rivers_utm = fetch_river_geometries(DATA_DIR, to_utm)
    snake_x_row = compute_snake_centerline_x(rivers_utm["snake"], yc)

    active = build_active_domain(top_m, base_zone, has_wt, rivers_utm, to_utm)
    idomain = np.broadcast_to(active[None, :, :], (NLAY, NROW, NCOL)).astype(np.int32).copy()

    butte_mask, butte_counts = detect_bedrock_buttes(
        top_m, base_zone, active, x_2d, y_2d, lon_2d, lat_2d
    )
    b_alluv_m = build_alluvial_thickness(
        DATA_DIR, top_m, base_zone, butte_mask, active, x_2d, y_2d, to_utm
    )
    riv_cells, river_meta = build_riv_cells(
        rivers_utm, active, top_m, dem_arr, dem_inv, x_2d, y_2d, lon_2d, lat_2d, to_utm, from_utm
    )
    botm_m = build_layer_bottoms(top_m, vadose_prior_m, b_alluv_m, riv_cells)
    zone_id = build_zones_3d(
        base_zone, geol_idx, palette, active, butte_mask, x_2d, lon_2d, lat_2d, snake_x_row, b_alluv_m, top_m, botm_m
    )
    ghb_north, ghb_south, irrig_mask, jac_apron_mask = build_boundary_masks(
        active, top_m, base_zone, butte_mask, lon_2d, lat_2d, riv_cells, x_2d, snake_x_row
    )

    # Save grid_3d.npz atomically
    npz_path = out_dir / "grid_3d.npz"
    tmp_npz = out_dir / "grid_3d.tmp.npz"
    np.savez_compressed(
        tmp_npz,
        xc=xc,
        yc=yc,
        lon_grid=lon_2d,
        lat_grid=lat_2d,
        top_m=top_m,
        botm_m=botm_m,
        idomain=idomain,
        zone_id=zone_id,
        vadose_prior_m=vadose_prior_m,
        wt_prior_m=wt_prior_m,
        b_alluv_m=b_alluv_m,
        butte_mask=butte_mask,
        riv_cells=riv_cells,
        ghb_north=ghb_north,
        ghb_south=ghb_south,
        irrig_mask=irrig_mask,
        jac_apron_mask=jac_apron_mask,
    )
    os.replace(tmp_npz, npz_path)
    print(f"[OUT] Wrote {npz_path} ({npz_path.stat().st_size / 1e6:.2f} MB)")

    # Build metadata JSON
    riv_counts_by_group = {
        RIV_GROUPS[gid]["name"]: int((riv_cells[:, 2] == gid).sum())
        for gid in sorted(RIV_GROUPS)
    }
    zone_counts_by_layer = {
        f"layer_{k + 1}": {str(z): int((zone_id[k] == z).sum()) for z in range(1, 10)}
        for k in range(NLAY)
    }
    meta = {
        "generated_at": utc_now_iso(),
        "crs": "EPSG:26912",
        "vertical_datum": "NAVD88 (m)",
        "units": "meters",
        "grid": {
            "nlay": NLAY,
            "nrow": NROW,
            "ncol": NCOL,
            "delr_m": DELR,
            "delc_m": DELC,
            "x_min": X_MIN,
            "x_max": X_MAX,
            "y_min": Y_MIN,
            "y_max": Y_MAX,
            "xorigin": X_MIN,
            "yorigin": Y_MIN,
            "row_order": "north_to_south",
            "col_order": "west_to_east",
        },
        "active_cells_per_layer": [int((idomain[k] == 1).sum()) for k in range(NLAY)],
        "total_active_cells": int((idomain == 1).sum()),
        "top_m_active_range": [round(float(top_m[active].min()), 2), round(float(top_m[active].max()), 2)],
        "botm_m_min_thickness_m": round(
            float(min((top_m - botm_m[0]).min(), *( (botm_m[k - 1] - botm_m[k]).min() for k in range(1, NLAY) ))),
            2,
        ),
        "zones": ZONE_CATALOG,
        "zone_counts_by_layer": zone_counts_by_layer,
        "buttes": {
            "boxes_wgs84": BUTTE_BOXES,
            "cell_counts": butte_counts,
            "total_butte_cells": int(butte_mask.sum()),
        },
        "riv": {
            "columns": ["row", "col", "group_id", "thalweg_m", "rbot_m", "chainage_frac", "cell_len_m", "width_m"],
            "total_riv_cells": int(len(riv_cells)),
            "groups": {str(k): v for k, v in RIV_GROUPS.items()},
            "counts_by_group": riv_counts_by_group,
            "rivers": river_meta,
        },
        "boundaries": {
            "ghb_north_cells": int(ghb_north.sum()),
            "ghb_south_cells": int(ghb_south.sum()),
            "irrig_mask_cells": int(irrig_mask.sum()),
            "jac_apron_cells": int(jac_apron_mask.sum()),
            "jac_apron_bbox_wgs84": list(JAC_APRON_BOX),
        },
        "npz_arrays": [
            "xc", "yc", "lon_grid", "lat_grid", "top_m", "botm_m", "idomain", "zone_id",
            "vadose_prior_m", "wt_prior_m", "b_alluv_m", "butte_mask", "riv_cells",
            "ghb_north", "ghb_south", "irrig_mask", "jac_apron_mask",
        ],
    }
    meta_path = out_dir / "grid_3d_meta.json"
    tmp_meta = out_dir / "grid_3d_meta.tmp.json"
    tmp_meta.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp_meta, meta_path)
    print(f"[OUT] Wrote {meta_path} ({meta_path.stat().st_size / 1e3:.1f} KB)")

    qa_path = out_dir / "qa_grid_zones.png"
    render_qa_map(
        qa_path, zone_id, top_m, riv_cells, butte_mask, jac_apron_mask, ghb_north, ghb_south, to_utm
    )

    print(f"\n[DONE] Built 3D MODFLOW 6 grid in {time.monotonic() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
