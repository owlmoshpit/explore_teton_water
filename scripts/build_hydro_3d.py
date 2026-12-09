#!/usr/bin/env python3
"""Build 10m 3DEP DEM, 3D enriched wells, valley water-table surface,
regional 3D grids, hydrogeologic cross-section presets, and compact binary
hydro grid for powjh-water-map.

Run with ~/.venv/bin/python (requires rasterio, numpy, scipy, shapely, pyproj, requests).

Examples:
    ~/.venv/bin/python scripts/build_hydro_3d.py
    ~/.venv/bin/python scripts/build_hydro_3d.py --skip-dem-download
    ~/.venv/bin/python scripts/build_hydro_3d.py --refresh-geology
"""

from __future__ import annotations

import argparse
import datetime as dt
import gzip
import json
import math
import os
import struct
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pyproj
import rasterio
from rasterio.features import rasterize
from rasterio.io import MemoryFile
from rasterio.transform import from_bounds
import requests
from scipy.interpolate import RBFInterpolator
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
from shapely import Point, transform as shapely_transform
from shapely.geometry import LineString, shape
from shapely.strtree import STRtree

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
DEM_CACHE_DIR = Path("/hd2/cache/powjh-water-map/dem")
DEM_CACHE_PATH = DEM_CACHE_DIR / "jh_3dep_10m.tif"

STUDY_BBOX = (-111.06, 43.25, -110.50, 43.68)  # [west, south, east, north]
DEM_PAD_DEG = 0.005
DEM_BBOX = (
    STUDY_BBOX[0] - DEM_PAD_DEG,
    STUDY_BBOX[1] - DEM_PAD_DEG,
    STUDY_BBOX[2] + DEM_PAD_DEG,
    STUDY_BBOX[3] + DEM_PAD_DEG,
)
TILE_W = 3024
TILE_H = 2322
DEM_W = TILE_W * 2  # 6048
DEM_H = TILE_H * 2  # 4644

THREE_DEP_URL = (
    "https://elevation.nationalmap.gov/arcgis/rest/services/"
    "3DEPElevation/ImageServer/exportImage"
)
M_TO_FT = 3.28084
M_TO_MI = 1.0 / 1609.344

FORBIDDEN_PII_KEYS = {
    "firstname",
    "lastname",
    "company",
    "facilityname",
    "createdby",
    "first_name",
    "last_name",
    "owner",
    "owner_name",
    "applicant",
}

AREA_LABELS = {
    "wilson_fall_creek": "Wilson & Fall Creek",
    "fish_creek": "Fish Creek / Aspens / Teton Village",
    "flat_creek": "Jackson & Flat Creek",
    "hoback": "South Park & Hoback",
    "other_valley": "Other Valley / Uplands",
}

# Named landmarks for DEM verification and 3D / cross-section context
LANDMARKS: list[dict[str, Any]] = [
    {"id": "wilson_hwy22", "label": "Wilson (Hwy 22)", "lon": -110.8755, "lat": 43.4998, "expected_ft": 6149.0},
    {"id": "fish_creek_wilson", "label": "Fish Creek @ Wilson", "lon": -110.8695, "lat": 43.5008, "expected_ft": 6151.0},
    {"id": "snake_river_wilson_bridge", "label": "Snake River @ Wilson Bridge", "lon": -110.8400, "lat": 43.5015, "expected_ft": 6156.0},
    {"id": "jackson_town_square", "label": "Jackson Town Square", "lon": -110.7624, "lat": 43.4799, "expected_ft": 6244.0},
    {"id": "flat_creek_jackson", "label": "Flat Creek @ Jackson", "lon": -110.7640, "lat": 43.4720, "expected_ft": 6226.0},
    {"id": "teton_village_base", "label": "Teton Village Base", "lon": -110.8279, "lat": 43.5828, "expected_ft": 6299.0},
    {"id": "teton_pass_summit", "label": "Teton Pass Summit", "lon": -110.9553, "lat": 43.4974, "expected_ft": 8430.0},
    {"id": "hoback_junction", "label": "Hoback Junction", "lon": -110.7323, "lat": 43.3262, "expected_ft": 5975.0},
    {"id": "fall_creek_mosquito", "label": "Fall Creek Rd & Mosquito Creek", "lon": -110.8805, "lat": 43.4435, "expected_ft": None},
    {"id": "south_park_pub_place", "label": "South Park / Pub Place", "lon": -110.7885, "lat": 43.4175, "expected_ft": None},
]

# Additional transect-context geographic references (not required in top-level landmarks check)
TRANSECT_EXTRA_MARKERS: list[dict[str, Any]] = [
    {"id": "teton_pass_foot", "label": "Teton Pass Foot", "lon": -110.9220, "lat": 43.4975},
    {"id": "fall_creek_wilson", "label": "Fall Creek Rd", "lon": -110.8780, "lat": 43.4995},
    {"id": "aspens", "label": "The Aspens", "lon": -110.8205, "lat": 43.5535},
    {"id": "fish_creek_mid", "label": "Fish Creek", "lon": -110.8085, "lat": 43.5410},
    {"id": "snake_river_moose_wilson", "label": "Snake River", "lon": -110.7935, "lat": 43.5240},
    {"id": "west_gv_butte", "label": "West Gros Ventre Butte", "lon": -110.7980, "lat": 43.4800},
    {"id": "snow_king_foot", "label": "Snow King Foot", "lon": -110.7510, "lat": 43.4725},
    {"id": "red_top_fall_creek", "label": "Red Top / S. Fall Creek", "lon": -110.8715, "lat": 43.3680},
    {"id": "snake_river_south_park", "label": "Snake River (South Park)", "lon": -110.7680, "lat": 43.3740},
]

TERRAIN_REGIONS: list[dict[str, Any]] = [
    {
        "id": "wilson_fall_creek",
        "label": "Wilson & Fall Creek",
        "bbox": [-110.955, 43.365, -110.805, 43.525],
        "nx": 150,
        "ny": 150,
    },
    {
        "id": "fish_creek",
        "label": "Fish Creek / Aspens / Teton Village",
        "bbox": [-110.925, 43.485, -110.785, 43.615],
        "nx": 140,
        "ny": 140,
    },
    {
        "id": "flat_creek",
        "label": "Jackson & Flat Creek",
        "bbox": [-110.835, 43.415, -110.715, 43.525],
        "nx": 140,
        "ny": 140,
    },
    {
        "id": "hoback",
        "label": "Hoback Junction & Camp Davis",
        "bbox": [-110.835, 43.275, -110.675, 43.385],
        "nx": 140,
        "ny": 140,
    },
    {
        "id": "all_valley",
        "label": "Full Jackson Hole Valley",
        "bbox": [-111.02, 43.26, -110.56, 43.66],
        "nx": 160,
        "ny": 140,
    },
]

CROSS_SECTION_PRESETS: list[dict[str, Any]] = [
    {
        "id": "wilson_teton_pass",
        "title": "Teton Pass Foot → Fall Creek → Wilson → Fish Creek → Snake River Bridge",
        "short_label": "Teton Pass → Wilson → Snake River",
        "direction": "W → E",
        "start": [-110.935, 43.497],
        "end": [-110.810, 43.501],
        "area": "wilson_fall_creek",
    },
    {
        "id": "fall_creek_corridor",
        "title": "Wilson → Fall Creek Rd → Mosquito Creek → Red Top / South Fall Creek",
        "short_label": "Wilson → Fall Creek Corridor",
        "direction": "N → S",
        "start": [-110.876, 43.502],
        "end": [-110.870, 43.355],
        "area": "wilson_fall_creek",
    },
    {
        "id": "fish_creek_tvwsd",
        "title": "Teton Village (TVWSD) → Aspens → Fish Creek → Snake River",
        "short_label": "Teton Village → Fish Creek → Snake River",
        "direction": "NW → SE",
        "start": [-110.836, 43.584],
        "end": [-110.785, 43.515],
        "area": "fish_creek",
    },
    {
        "id": "jackson_flat_creek",
        "title": "West Gros Ventre Butte → Flat Creek → Jackson Town Square → Snow King Foot",
        "short_label": "W. Gros Ventre Butte → Jackson",
        "direction": "W → E",
        "start": [-110.812, 43.482],
        "end": [-110.742, 43.471],
        "area": "flat_creek",
    },
    {
        "id": "south_park_hoback",
        "title": "South Park / Pub Place → Snake River → Hoback Junction",
        "short_label": "South Park → Hoback Junction",
        "direction": "N → S",
        "start": [-110.790, 43.425],
        "end": [-110.735, 43.318],
        "area": "hoback",
    },
]

HYDRO_GRID_NX = 1120
HYDRO_GRID_NY = 860

WT_MAX_DIST_M = 1600.0
WT_MAX_DEPTH_FT = 300.0
WT_MAX_GROUND_FT = 7000.0
RBF_SMOOTHING = 25.0


def utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def assert_no_pii(obj: Any, context: str = "object") -> None:
    """Recursively verify no forbidden well-owner PII keys appear anywhere."""
    stack: list[Any] = [obj]
    while stack:
        cur = stack.pop()
        if isinstance(cur, dict):
            for k, v in cur.items():
                if isinstance(k, str) and k.lower() in FORBIDDEN_PII_KEYS:
                    raise ValueError(f"Forbidden PII key {k!r} detected in {context}")
                if isinstance(v, (dict, list)):
                    stack.append(v)
        elif isinstance(cur, list):
            for item in cur:
                if isinstance(item, (dict, list)):
                    stack.append(item)


def write_json_atomic(path: Path, payload: Any, compact: bool = True) -> tuple[int, int]:
    """Write JSON atomically and return (raw_bytes, gzip_bytes)."""
    assert_no_pii(payload, context=path.name)
    text = (
        json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
        if compact
        else json.dumps(payload, indent=2, ensure_ascii=False)
    )
    raw = text.encode("utf-8")
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(raw)
    os.replace(tmp, path)
    gz_size = len(gzip.compress(raw, compresslevel=6))
    return len(raw), gz_size


def round_half(val: float) -> int | float:
    """Round to nearest 0.5 ft; emit int when whole number to keep JSON compact."""
    r = round(float(val) * 2.0) / 2.0
    return int(r) if r.is_integer() else r


def fetch_3dep_dem(dem_path: Path, force: bool = False) -> Path:
    """Fetch 2x2 tiled 10m Float32 USGS 3DEP DEM and merge into a GeoTIFF."""
    if dem_path.is_file() and not force:
        with rasterio.open(dem_path) as src:
            if src.shape == (DEM_H, DEM_W) and src.dtypes[0] == "float32":
                print(f"[DEM] Reusing cached 10m DEM: {dem_path} ({src.width}x{src.height}, {src.dtypes[0]})")
                return dem_path
            print(f"[DEM] Cached DEM shape/dtype mismatch ({src.shape}, {src.dtypes}); re-downloading...")

    dem_path.parent.mkdir(parents=True, exist_ok=True)
    xmin, ymin, xmax, ymax = DEM_BBOX
    mid_x = (xmin + xmax) / 2.0
    mid_y = (ymin + ymax) / 2.0

    quadrants = [
        ("NW", (xmin, mid_y, mid_x, ymax), 0, 0),
        ("NE", (mid_x, mid_y, xmax, ymax), 0, TILE_W),
        ("SW", (xmin, ymin, mid_x, mid_y), TILE_H, 0),
        ("SE", (mid_x, ymin, xmax, mid_y), TILE_H, TILE_W),
    ]

    merged = np.empty((DEM_H, DEM_W), dtype=np.float32)
    session = requests.Session()
    session.headers.update({"User-Agent": "powjh-water-map/1.0 (local hydro pipeline)"})

    for qname, (qx0, qy0, qx1, qy1), r0, c0 in quadrants:
        params = {
            "bbox": f"{qx0:.6f},{qy0:.6f},{qx1:.6f},{qy1:.6f}",
            "bboxSR": "4326",
            "imageSR": "4326",
            "size": f"{TILE_W},{TILE_H}",
            "format": "tiff",
            "pixelType": "F32",
            "interpolation": "RSP_BilinearInterpolation",
            "adjustAspectRatio": "false",
            "f": "image",
        }
        last_err: Exception | None = None
        for attempt in range(1, 4):
            t0 = time.monotonic()
            try:
                print(f"[DEM] Fetching {qname} quadrant ({TILE_W}x{TILE_H}) attempt {attempt}...")
                resp = session.get(THREE_DEP_URL, params=params, timeout=120)
                resp.raise_for_status()
                ctype = resp.headers.get("content-type", "")
                if "tiff" not in ctype and "octet-stream" not in ctype:
                    raise RuntimeError(f"Unexpected content-type {ctype!r}: {resp.text[:250]}")
                with MemoryFile(resp.content) as mem:
                    with mem.open() as src:
                        arr = src.read(1).astype(np.float32)
                        if arr.shape != (TILE_H, TILE_W):
                            raise RuntimeError(f"{qname} shape mismatch: got {arr.shape}")
                        b = src.bounds
                        if (
                            abs(b.left - qx0) > 1e-4
                            or abs(b.bottom - qy0) > 1e-4
                            or abs(b.right - qx1) > 1e-4
                            or abs(b.top - qy1) > 1e-4
                        ):
                            raise RuntimeError(f"{qname} bounds mismatch: {b} vs {(qx0, qy0, qx1, qy1)}")
                        if not np.isfinite(arr).all():
                            nan_n = int((~np.isfinite(arr)).sum())
                            raise RuntimeError(f"{qname} contains {nan_n} non-finite pixels")
                        merged[r0 : r0 + TILE_H, c0 : c0 + TILE_W] = arr
                        elapsed = time.monotonic() - t0
                        print(
                            f"      {qname} OK in {elapsed:.1f}s "
                            f"(range {float(arr.min()):.1f}..{float(arr.max()):.1f} m)"
                        )
                        last_err = None
                        break
            except Exception as exc:
                last_err = exc
                print(f"      {qname} failed: {exc}", file=sys.stderr)
                if attempt < 3:
                    time.sleep(2.5 * attempt)
        if last_err is not None:
            raise RuntimeError(f"Failed fetching 3DEP {qname} quadrant") from last_err

    # Seam continuity diagnostics
    v_seam = np.abs(merged[:, TILE_W - 1] - merged[:, TILE_W])
    h_seam = np.abs(merged[TILE_H - 1, :] - merged[TILE_H, :])
    print(
        f"[DEM] Seam continuity: vertical med={float(np.median(v_seam)):.3f}m "
        f"(p99={float(np.percentile(v_seam, 99)):.2f}m), "
        f"horizontal med={float(np.median(h_seam)):.3f}m "
        f"(p99={float(np.percentile(h_seam, 99)):.2f}m)"
    )

    transform = from_bounds(*DEM_BBOX, DEM_W, DEM_H)
    tmp_path = dem_path.with_suffix(".tif.tmp")
    with rasterio.open(
        tmp_path,
        "w",
        driver="GTiff",
        height=DEM_H,
        width=DEM_W,
        count=1,
        dtype="float32",
        crs="EPSG:4326",
        transform=transform,
        compress="deflate",
        predictor=3,
        tiled=True,
        blockxsize=256,
        blockysize=256,
        nodata=-9999.0,
    ) as dst:
        dst.write(merged, 1)
    os.replace(tmp_path, dem_path)
    print(f"[DEM] Wrote merged 10m DEM: {dem_path} ({dem_path.stat().st_size / 1e6:.2f} MB)")
    return dem_path


class DemSampler:
    """Fast exact bilinear sampler over the cached 10m Float32 DEM."""

    def __init__(self, dem_path: Path):
        with rasterio.open(dem_path) as src:
            self.arr_m = src.read(1).astype(np.float32)
            self.transform = src.transform
            self.inv_transform = ~src.transform
            self.bounds = src.bounds
            self.shape = src.shape
        if not np.isfinite(self.arr_m).all():
            raise RuntimeError("DEM contains non-finite values")

    def sample_ft(self, lons: np.ndarray, lats: np.ndarray) -> np.ndarray:
        lons_a = np.asarray(lons, dtype=np.float64)
        lats_a = np.asarray(lats, dtype=np.float64)
        col_f, row_f = self.inv_transform * (lons_a, lats_a)
        # Pixel center of index (0, 0) is at affine pixel coord (0.5, 0.5)
        coords = np.vstack([row_f - 0.5, col_f - 0.5])
        elev_m = map_coordinates(self.arr_m, coords, order=1, mode="nearest")
        return elev_m.astype(np.float64) * M_TO_FT

    def sample_point_ft(self, lon: float, lat: float) -> float:
        return float(self.sample_ft(np.array([lon]), np.array([lat]))[0])


class GeologyStack:
    """Priority-ordered vector geology stack with unified palette, STRtree point
    lookup, and fast rasterization."""

    LAYER_SPECS = [
        ("detailed_24k", "geology_detailed.geojson", ("symbol", "map_unit"), ("unit_name", "name"), ("color_hex", "color")),
        ("analog_24k", "geology_analog_vectorized.geojson", ("symbol", "map_unit"), ("unit_name", "name"), ("color_hex", "color")),
        ("surficial_100k", "geology_surficial_100k.geojson", ("map_unit", "symbol"), ("name", "unit_name"), ("color_hex", "color")),
        ("bedrock_500k", "geology_bedrock.geojson", ("symbol", "map_unit"), ("unit_name", "name"), ("color_hex", "color")),
    ]

    def __init__(self, data_dir: Path):
        self.palette: list[dict[str, str]] = []
        self._palette_key_to_idx: dict[tuple[str, str], int] = {}
        self.layers: list[dict[str, Any]] = []
        self.loaded_tiers: list[str] = []

        for tier, filename, sym_keys, name_keys, color_keys in self.LAYER_SPECS:
            path = data_dir / filename
            if not path.is_file():
                print(f"[GEOL] Optional layer not present, skipping: {filename}")
                continue
            doc = json.loads(path.read_text(encoding="utf-8"))
            feats = doc.get("features", [])
            geoms = []
            idxs = []
            for f in feats:
                g = f.get("geometry")
                if not g:
                    continue
                geom = shape(g)
                if geom.is_empty:
                    continue
                if not geom.is_valid:
                    geom = geom.buffer(0)
                props = f.get("properties") or {}
                sym = next((str(props[k]).strip() for k in sym_keys if props.get(k)), "UNK")
                name = next((str(props[k]).strip() for k in name_keys if props.get(k)), sym)
                color = next((str(props[k]).strip() for k in color_keys if props.get(k)), "#9e9b93")
                key = (tier, sym)
                if key not in self._palette_key_to_idx:
                    self._palette_key_to_idx[key] = len(self.palette)
                    self.palette.append(
                        {
                            "symbol": sym,
                            "name": name,
                            "color_hex": color,
                            "tier": tier,
                        }
                    )
                geoms.append(geom)
                idxs.append(self._palette_key_to_idx[key])
            if geoms:
                tree = STRtree(geoms)
                self.layers.append(
                    {
                        "tier": tier,
                        "filename": filename,
                        "geoms": geoms,
                        "idxs": np.asarray(idxs, dtype=np.int32),
                        "tree": tree,
                    }
                )
                self.loaded_tiers.append(tier)
                print(f"[GEOL] Loaded {tier:14s} ({filename}): {len(geoms)} polygons")

        print(f"[GEOL] Unified palette entries: {len(self.palette)} across {self.loaded_tiers}")

    def query_points(self, lons: np.ndarray, lats: np.ndarray) -> np.ndarray:
        """Return palette index per point (-1 if unmatched) in priority order."""
        n = len(lons)
        out = np.full(n, -1, dtype=np.int32)
        pts = np.array([Point(float(x), float(y)) for x, y in zip(lons, lats)], dtype=object)

        for layer in self.layers:
            unmatched = np.flatnonzero(out < 0)
            if unmatched.size == 0:
                break
            pairs = layer["tree"].query(pts[unmatched], predicate="intersects")
            if pairs.size == 0:
                continue
            q_pos = pairs[0]
            poly_pos = pairs[1]
            # Keep first matching polygon per query point deterministically
            _, first_idx = np.unique(q_pos, return_index=True)
            out[unmatched[q_pos[first_idx]]] = layer["idxs"][poly_pos[first_idx]]

        return out

    def rasterize_grid(self, bbox: tuple[float, float, float, float], nx: int, ny: int) -> np.ndarray:
        """Rasterize priority stack onto cell-center grid (row 0 = north).
        Unmatched cells are 65535 (uint16)."""
        transform = from_bounds(bbox[0], bbox[1], bbox[2], bbox[3], nx, ny)
        out = np.full((ny, nx), 65535, dtype=np.uint16)
        # Render lowest priority first, highest priority last so top tier wins
        for layer in reversed(self.layers):
            shapes_iter = ((g, int(idx)) for g, idx in zip(layer["geoms"], layer["idxs"]))
            rasterize(
                shapes=shapes_iter,
                out=out,
                transform=transform,
                all_touched=False,
            )
        return out


def verify_landmarks(dem: DemSampler) -> dict[str, dict[str, Any]]:
    print("\n[DEM] Landmark elevation check (NAVD88 ft):")
    out: dict[str, dict[str, Any]] = {}
    for lm in LANDMARKS:
        ft = dem.sample_point_ft(lm["lon"], lm["lat"])
        m = ft / M_TO_FT
        exp = lm["expected_ft"]
        delta_str = ""
        if exp is not None:
            diff = ft - exp
            delta_str = f"  (expected ~{exp:,.0f} ft, diff {diff:+.1f} ft)"
            if abs(diff) > 35.0:
                raise RuntimeError(
                    f"Landmark {lm['id']} elevation {ft:.1f} ft differs from expected {exp:.1f} ft by {diff:+.1f} ft"
                )
        print(f"  {lm['label']:32s} ({lm['lon']:.4f}, {lm['lat']:.4f}): {ft:7.1f} ft ({m:6.1f} m){delta_str}")
        out[lm["id"]] = {
            "id": lm["id"],
            "label": lm["label"],
            "lon": lm["lon"],
            "lat": lm["lat"],
            "elev_ft": round(ft, 1),
            "elev_m": round(m, 2),
        }
    return out


def classify_aquifer(ground_ft: float, swl_ft: float | None, total_depth_ft: float | None) -> str:
    if swl_ft is None:
        return "unknown"
    if ground_ft > 6950.0:
        return "upland_bedrock"
    if 0.0 <= swl_ft <= 120.0 and (total_depth_ft is None or total_depth_ft <= 250.0):
        return "alluvial_unconfined"
    return "deep_or_confined"


def build_wells_and_wt_model(
    data_dir: Path,
    dem: DemSampler,
    geol: GeologyStack,
    landmarks: dict[str, dict[str, Any]],
    to_utm: pyproj.Transformer,
) -> tuple[list[dict[str, Any]], dict[str, Any], RBFInterpolator, cKDTree, dict[str, Any]]:
    """Enrich all WSEO wells + USGS GW sites, filter unconfined water-table outliers,
    fit thin-plate-spline RBF water-table surface, and compute CV accuracy."""
    wseo_doc = json.loads((data_dir / "wells.geojson").read_text(encoding="utf-8"))
    assert_no_pii(wseo_doc, context="wells.geojson")
    gw_doc = json.loads((data_dir / "gw_levels.json").read_text(encoding="utf-8"))
    assert_no_pii(gw_doc, context="gw_levels.json")

    # Preserve previously enriched street addresses for USGS sites if wells_3d.json already exists
    existing_usgs_addr: dict[str, str | None] = {}
    prev_w3d_path = data_dir / "wells_3d.json"
    if prev_w3d_path.is_file():
        try:
            prev_w3d = json.loads(prev_w3d_path.read_text(encoding="utf-8"))
            pcols = prev_w3d.get("columns") or []
            if "id" in pcols and "src" in pcols and "address" in pcols:
                id_i = pcols.index("id")
                src_i = pcols.index("src")
                addr_i = pcols.index("address")
                for row in prev_w3d.get("rows") or []:
                    if row[src_i] == "usgs" and row[addr_i]:
                        existing_usgs_addr[str(row[id_i])] = str(row[addr_i])
        except Exception:
            pass

    records: list[dict[str, Any]] = []

    for feat in wseo_doc.get("features", []):
        coords = feat["geometry"]["coordinates"]
        p = feat.get("properties") or {}
        lon = float(coords[0])
        lat = float(coords[1])
        records.append(
            {
                "id": str(p.get("wr_number") or f"WSEO-{p.get('permit_no')}"),
                "src": "wseo",
                "lon": round(lon, 5),
                "lat": round(lat, 5),
                "area": str(p.get("area") or "other_valley"),
                "uses": p.get("uses"),
                "status": p.get("status"),
                "priority_date": p.get("priority_date"),
                "total_depth_ft": p.get("total_depth_ft"),
                "static_water_level_ft": p.get("static_water_level_ft"),
                "yield_gpm": p.get("yield_gpm"),
                "pump_depth_ft": p.get("pump_depth_ft"),
                "water_zone_top_ft": p.get("water_zone_top_ft"),
                "water_zone_bot_ft": p.get("water_zone_bot_ft"),
                "address": p.get("address") or None,
            }
        )

    wseo_count = len(records)

    for site_id, s in (gw_doc.get("sites") or {}).items():
        coords = s["coords"]
        lon = float(coords[0])
        lat = float(coords[1])
        records.append(
            {
                "id": str(site_id),
                "src": "usgs",
                "lon": round(lon, 5),
                "lat": round(lat, 5),
                "area": str(s.get("area") or "other_valley"),
                "uses": "USGS_MON",
                "status": "USGS",
                "priority_date": s.get("latest_date"),
                "total_depth_ft": s.get("well_depth_ft"),
                "static_water_level_ft": s.get("latest_ft"),
                "yield_gpm": None,
                "pump_depth_ft": None,
                "water_zone_top_ft": None,
                "water_zone_bot_ft": None,
                "address": existing_usgs_addr.get(str(site_id)),
            }
        )

    usgs_count = len(records) - wseo_count
    print(f"\n[WELLS] Loaded {wseo_count} WSEO wells + {usgs_count} USGS GW sites = {len(records)} total")

    lons = np.array([r["lon"] for r in records], dtype=np.float64)
    lats = np.array([r["lat"] for r in records], dtype=np.float64)
    ground_ft_arr = dem.sample_ft(lons, lats)
    geol_idx_arr = geol.query_points(lons, lats)
    utm_x, utm_y = to_utm.transform(lons, lats)

    for i, rec in enumerate(records):
        g = float(ground_ft_arr[i])
        rec["ground_elev_ft"] = round(g, 1)
        td = rec["total_depth_ft"]
        swl = rec["static_water_level_ft"]
        pd = rec["pump_depth_ft"]
        zt = rec["water_zone_top_ft"]
        zb = rec["water_zone_bot_ft"]

        rec["bottom_elev_ft"] = round(g - float(td), 1) if td is not None else None
        rec["water_elev_ft"] = round(g - float(swl), 1) if swl is not None else None
        rec["pump_elev_ft"] = round(g - float(pd), 1) if pd is not None else None
        rec["zone_top_elev_ft"] = round(g - float(zt), 1) if zt is not None else None
        rec["zone_bot_elev_ft"] = round(g - float(zb), 1) if zb is not None else None

        gidx = int(geol_idx_arr[i])
        rec["geol_idx"] = gidx
        if gidx >= 0:
            pe = geol.palette[gidx]
            rec["geol_symbol"] = pe["symbol"]
            rec["geol_name"] = pe["name"]
            rec["geol_color"] = pe["color_hex"]
            rec["geol_tier"] = pe["tier"]
        else:
            rec["geol_symbol"] = None
            rec["geol_name"] = None
            rec["geol_color"] = None
            rec["geol_tier"] = None

        rec["aquifer_class"] = classify_aquifer(g, swl, td)
        rec["wt_eligible"] = False
        rec["_utm_x"] = float(utm_x[i])
        rec["_utm_y"] = float(utm_y[i])

    # Local spatial MAD outlier filter on alluvial_unconfined wells (k=12 within 2.5 km UTM)
    cand_indices = [i for i, r in enumerate(records) if r["aquifer_class"] == "alluvial_unconfined"]
    cand_xy = np.array([[records[i]["_utm_x"], records[i]["_utm_y"]] for i in cand_indices], dtype=np.float64)
    cand_wt = np.array([records[i]["water_elev_ft"] for i in cand_indices], dtype=np.float64)

    cand_tree = cKDTree(cand_xy)
    k_query = min(13, len(cand_indices))
    dists, nbr_idxs = cand_tree.query(cand_xy, k=k_query, distance_upper_bound=2500.0)

    rejected_mad = 0
    rejected_isolated = 0
    for pos, rec_idx in enumerate(cand_indices):
        d_row = dists[pos]
        n_row = nbr_idxs[pos]
        # Exclude self and out-of-range sentinels
        valid_nbrs = [
            int(ni)
            for di, ni in zip(d_row, n_row)
            if math.isfinite(di) and ni < len(cand_indices) and int(ni) != pos
        ]
        if len(valid_nbrs) < 3:
            # Exclude isolated trans-divide / canyon wells (<3 neighbors within 2.5 km)
            rejected_isolated += 1
            continue
        nbr_vals = cand_wt[valid_nbrs]
        local_med = float(np.median(nbr_vals))
        local_mad = float(np.median(np.abs(nbr_vals - local_med)))
        thresh = max(45.0, 3.0 * local_mad)
        if abs(float(cand_wt[pos]) - local_med) <= thresh:
            records[rec_idx]["wt_eligible"] = True
        else:
            rejected_mad += 1

    eligible_indices = [i for i, r in enumerate(records) if r["wt_eligible"]]
    eligible_wseo = sum(1 for i in eligible_indices if records[i]["src"] == "wseo")
    eligible_usgs = sum(1 for i in eligible_indices if records[i]["src"] == "usgs")
    class_counts = Counter(r["aquifer_class"] for r in records)
    print(
        f"[WELLS] Aquifer classes: {dict(class_counts)} | "
        f"MAD rejected: {rejected_mad}, isolated(<3 nbrs/2.5km): {rejected_isolated} | "
        f"wt_eligible: {len(eligible_indices)} (WSEO={eligible_wseo}, USGS={eligible_usgs})"
    )

    # Fit RBF thin-plate-spline water-table model in UTM 12N
    wt_xy = np.array([[records[i]["_utm_x"], records[i]["_utm_y"]] for i in eligible_indices], dtype=np.float64)
    wt_vals = np.array([records[i]["water_elev_ft"] for i in eligible_indices], dtype=np.float64)

    t0 = time.monotonic()
    rbf = RBFInterpolator(wt_xy, wt_vals, kernel="thin_plate_spline", smoothing=RBF_SMOOTHING)
    wt_tree = cKDTree(wt_xy)
    print(f"[WT] Fitted thin_plate_spline RBF (smoothing={RBF_SMOOTHING}) on {len(wt_xy)} wells in {time.monotonic()-t0:.2f}s")

    # 5-fold cross-validation for honest accuracy metrics
    rng = np.random.default_rng(42)
    n_folds = 5
    perm = rng.permutation(len(wt_xy))
    fold_ids = np.arange(len(wt_xy)) % n_folds
    cv_preds = np.empty(len(wt_xy), dtype=np.float64)
    t_cv = time.monotonic()
    for f_idx in range(n_folds):
        val_mask = fold_ids == f_idx
        val_idx = perm[val_mask]
        trn_idx = perm[~val_mask]
        f_rbf = RBFInterpolator(
            wt_xy[trn_idx], wt_vals[trn_idx], kernel="thin_plate_spline", smoothing=RBF_SMOOTHING
        )
        cv_preds[val_idx] = f_rbf(wt_xy[val_idx])
    abs_err = np.abs(cv_preds - wt_vals)
    cv_mae = float(np.mean(abs_err))
    cv_med_ae = float(np.median(abs_err))
    cv_rmse = float(np.sqrt(np.mean((cv_preds - wt_vals) ** 2)))
    cv_p90 = float(np.percentile(abs_err, 90))
    print(
        f"[WT] {n_folds}-fold CV ({time.monotonic()-t_cv:.1f}s): "
        f"MAE={cv_mae:.2f} ft, Median AE={cv_med_ae:.2f} ft, RMSE={cv_rmse:.2f} ft, P90 AE={cv_p90:.2f} ft"
    )

    wt_model_stats = {
        "eligible_wells": len(eligible_indices),
        "eligible_wseo": eligible_wseo,
        "eligible_usgs": eligible_usgs,
        "rejected_mad_outliers": rejected_mad,
        "rejected_isolated_wells": rejected_isolated,
        "rbf_kernel": "thin_plate_spline",
        "rbf_smoothing": RBF_SMOOTHING,
        "cv_folds": n_folds,
        "cv_mae_ft": round(cv_mae, 2),
        "cv_median_ae_ft": round(cv_med_ae, 2),
        "cv_rmse_ft": round(cv_rmse, 2),
        "cv_p90_ae_ft": round(cv_p90, 2),
        "max_dist_m": WT_MAX_DIST_M,
        "max_ground_ft": WT_MAX_GROUND_FT,
        "max_depth_to_wt_ft": WT_MAX_DEPTH_FT,
    }

    # Build per-area and overall summary comparing against Wilson Hwy 22 elevation
    wilson_ft = landmarks["wilson_hwy22"]["elev_ft"]

    def summarize_subset(sub: list[dict[str, Any]], label: str) -> dict[str, Any]:
        g_vals = [r["ground_elev_ft"] for r in sub if r["ground_elev_ft"] is not None]
        d_vals = [r["total_depth_ft"] for r in sub if r["total_depth_ft"] is not None]
        swl_vals = [r["static_water_level_ft"] for r in sub if r["static_water_level_ft"] is not None]
        wt_v = [r["water_elev_ft"] for r in sub if r["water_elev_ft"] is not None]
        wt_unconf = [r["water_elev_ft"] for r in sub if r["wt_eligible"] and r["water_elev_ft"] is not None]
        bot_v = [r["bottom_elev_ft"] for r in sub if r["bottom_elev_ft"] is not None]
        cls_c = Counter(r["aquifer_class"] for r in sub)
        geol_c = Counter(r["geol_symbol"] for r in sub if r["geol_symbol"])

        med_g = round(float(np.median(g_vals)), 1) if g_vals else None
        med_wt = round(float(np.median(wt_v)), 1) if wt_v else None
        med_wt_unconf = round(float(np.median(wt_unconf)), 1) if wt_unconf else None
        return {
            "label": label,
            "count": len(sub),
            "wseo_count": sum(1 for r in sub if r["src"] == "wseo"),
            "usgs_count": sum(1 for r in sub if r["src"] == "usgs"),
            "wt_eligible_count": sum(1 for r in sub if r["wt_eligible"]),
            "aquifer_classes": {
                "alluvial_unconfined": cls_c.get("alluvial_unconfined", 0),
                "deep_or_confined": cls_c.get("deep_or_confined", 0),
                "upland_bedrock": cls_c.get("upland_bedrock", 0),
                "unknown": cls_c.get("unknown", 0),
            },
            "median_ground_elev_ft": med_g,
            "ground_vs_wilson_ft": round(med_g - wilson_ft, 1) if med_g is not None else None,
            "median_depth_ft": round(float(np.median(d_vals)), 1) if d_vals else None,
            "median_swl_ft": round(float(np.median(swl_vals)), 1) if swl_vals else None,
            "median_water_elev_ft": med_wt,
            "water_vs_wilson_ft": round(med_wt - wilson_ft, 1) if med_wt is not None else None,
            "median_unconfined_wt_ft": med_wt_unconf,
            "unconfined_wt_vs_wilson_ft": round(med_wt_unconf - wilson_ft, 1) if med_wt_unconf is not None else None,
            "median_bottom_elev_ft": round(float(np.median(bot_v)), 1) if bot_v else None,
            "top_geol_units": geol_c.most_common(5),
        }

    by_area: dict[str, Any] = {}
    for area_id, area_label in AREA_LABELS.items():
        sub = [r for r in records if r["area"] == area_id]
        by_area[area_id] = summarize_subset(sub, area_label)

    summary = {
        "wilson_ref_elev_ft": wilson_ft,
        "wilson_ref_label": landmarks["wilson_hwy22"]["label"],
        "overall": summarize_subset(records, "All Jackson Hole Study Area"),
        "by_area": by_area,
    }

    # Build compact columnar wells_3d.json
    # Store geol_idx (linking to geol_palette for symbol, name, color_hex, tier) plus geol_symbol directly
    columns = [
        "id",
        "src",
        "lon",
        "lat",
        "area",
        "uses",
        "status",
        "priority_date",
        "total_depth_ft",
        "static_water_level_ft",
        "yield_gpm",
        "pump_depth_ft",
        "water_zone_top_ft",
        "water_zone_bot_ft",
        "ground_elev_ft",
        "bottom_elev_ft",
        "water_elev_ft",
        "pump_elev_ft",
        "zone_top_elev_ft",
        "zone_bot_elev_ft",
        "geol_idx",
        "geol_symbol",
        "geol_tier",
        "aquifer_class",
        "wt_eligible",
        "address",
    ]
    rows = [[r[c] for c in columns] for r in records]

    wells_3d_doc = {
        "generated_at": utc_now_iso(),
        "dem_source": "USGS 3DEP 1/3 arc-second (~10m) Float32 NAVD88",
        "vertical_datum": "NAVD88 (ft)",
        "geol_tiers_loaded": geol.loaded_tiers,
        "total_wseo": wseo_count,
        "total_usgs": usgs_count,
        "total_records": len(records),
        "landmarks": landmarks,
        "summary": summary,
        "wt_model_stats": wt_model_stats,
        "geol_palette": geol.palette,
        "columns": columns,
        "rows": rows,
    }

    return records, wells_3d_doc, rbf, wt_tree, wt_model_stats


def eval_masked_water_table(
    lons: np.ndarray,
    lats: np.ndarray,
    ground_ft: np.ndarray,
    to_utm: pyproj.Transformer,
    rbf: RBFInterpolator,
    wt_tree: cKDTree,
    batch_size: int = 30000,
) -> np.ndarray:
    """Evaluate masked & clamped unconfined valley water table in ft NAVD88.
    Masked cells are returned as np.nan."""
    n = lons.size
    wt_out = np.full(n, np.nan, dtype=np.float64)
    g_flat = ground_ft.ravel()
    lon_flat = lons.ravel()
    lat_flat = lats.ravel()

    # Pre-filter by ground elevation before UTM / KDTree / RBF
    elev_ok = np.isfinite(g_flat) & (g_flat <= WT_MAX_GROUND_FT)
    cand_idx = np.flatnonzero(elev_ok)
    if cand_idx.size == 0:
        return wt_out.reshape(lons.shape)

    ux, uy = to_utm.transform(lon_flat[cand_idx], lat_flat[cand_idx])
    xy = np.column_stack([ux, uy])
    dists, _ = wt_tree.query(xy, k=1)
    near_mask = dists <= WT_MAX_DIST_M
    eval_idx = cand_idx[near_mask]
    if eval_idx.size == 0:
        return wt_out.reshape(lons.shape)

    eval_xy = xy[near_mask]
    raw_wt = np.empty(eval_xy.shape[0], dtype=np.float64)
    for start in range(0, eval_xy.shape[0], batch_size):
        end = min(start + batch_size, eval_xy.shape[0])
        raw_wt[start:end] = rbf(eval_xy[start:end])

    g_eval = g_flat[eval_idx]
    depth_ok = (g_eval - raw_wt) <= WT_MAX_DEPTH_FT
    keep_idx = eval_idx[depth_ok]
    # Clamp cleanly to ground_elev_ft so water never floats above terrain
    wt_clamped = np.minimum(raw_wt[depth_ok], g_eval[depth_ok])
    wt_out[keep_idx] = wt_clamped
    return wt_out.reshape(lons.shape)


def make_grid_lon_lat(bbox: tuple[float, float, float, float], nx: int, ny: int) -> tuple[np.ndarray, np.ndarray]:
    """Return 2D (ny, nx) cell-center lon/lat grids with row 0 = north, col 0 = west."""
    west, south, east, north = bbox
    dx = (east - west) / nx
    dy = (north - south) / ny
    xs = west + (np.arange(nx, dtype=np.float64) + 0.5) * dx
    ys = north - (np.arange(ny, dtype=np.float64) + 0.5) * dy
    return np.meshgrid(xs, ys)


def build_terrain_3d(
    dem: DemSampler,
    geol: GeologyStack,
    landmarks: dict[str, dict[str, Any]],
    to_utm: pyproj.Transformer,
    rbf: RBFInterpolator,
    wt_tree: cKDTree,
    wt_model_stats: dict[str, Any],
) -> dict[str, Any]:
    """Build 5 regional 3D elevation + water-table + geology grids."""
    regions_out: dict[str, Any] = {}
    region_order: list[str] = []

    print("\n[TERRAIN] Building 5 regional 3D grids...")
    for reg in TERRAIN_REGIONS:
        rid = reg["id"]
        west, south, east, north = reg["bbox"]
        nx, ny = reg["nx"], reg["ny"]
        lons_2d, lats_2d = make_grid_lon_lat((west, south, east, north), nx, ny)
        ground_2d = dem.sample_ft(lons_2d.ravel(), lats_2d.ravel()).reshape(ny, nx)
        wt_2d = eval_masked_water_table(lons_2d, lats_2d, ground_2d, to_utm, rbf, wt_tree)
        geol_2d = geol.rasterize_grid((west, south, east, north), nx, ny)

        ground_flat = [round_half(v) for v in ground_2d.ravel()]
        wt_flat = [round_half(v) if math.isfinite(v) else None for v in wt_2d.ravel()]
        geol_flat = [-1 if int(v) == 65535 else int(v) for v in geol_2d.ravel()]

        wt_valid = int(np.isfinite(wt_2d).sum())
        wt_pct = round(100.0 * wt_valid / (nx * ny), 1)

        reg_landmarks = [
            lm
            for lm in landmarks.values()
            if west <= lm["lon"] <= east and south <= lm["lat"] <= north
        ]

        regions_out[rid] = {
            "id": rid,
            "label": reg["label"],
            "bbox": [west, south, east, north],
            "nx": nx,
            "ny": ny,
            "dx_deg": round((east - west) / nx, 7),
            "dy_deg": round((north - south) / ny, 7),
            "row_order": "north_to_south",
            "col_order": "west_to_east",
            "registration": "cell_center",
            "z_min_ft": round(float(np.min(ground_2d)), 1),
            "z_max_ft": round(float(np.max(ground_2d)), 1),
            "wt_coverage_pct": wt_pct,
            "ground_ft": ground_flat,
            "wt_ft": wt_flat,
            "geol_idx": geol_flat,
            "landmarks": reg_landmarks,
        }
        region_order.append(rid)
        print(
            f"  {rid:18s} {nx}x{ny} z={regions_out[rid]['z_min_ft']:.0f}..{regions_out[rid]['z_max_ft']:.0f} ft "
            f"wt_cov={wt_pct:4.1f}% landmarks={len(reg_landmarks)}"
        )

    return {
        "generated_at": utc_now_iso(),
        "dem_source": "USGS 3DEP 1/3 arc-second (~10m) Float32 NAVD88",
        "vertical_datum": "NAVD88 (ft)",
        "geol_tiers_loaded": geol.loaded_tiers,
        "region_order": region_order,
        "geol_palette": geol.palette,
        "wt_model_stats": wt_model_stats,
        "regions": regions_out,
    }


def _extract_intersection_points(geom: Any) -> list[Point]:
    if geom.is_empty:
        return []
    gtype = geom.geom_type
    if gtype == "Point":
        return [geom]
    if gtype == "MultiPoint":
        return list(geom.geoms)
    if gtype == "LineString":
        return [geom.interpolate(0.5, normalized=True)]
    if gtype in ("MultiLineString", "GeometryCollection"):
        pts: list[Point] = []
        for sub in geom.geoms:
            pts.extend(_extract_intersection_points(sub))
        return pts
    return []


def build_cross_sections(
    data_dir: Path,
    dem: DemSampler,
    geol: GeologyStack,
    records: list[dict[str, Any]],
    landmarks: dict[str, dict[str, Any]],
    to_utm: pyproj.Transformer,
    from_utm: pyproj.Transformer,
    rbf: RBFInterpolator,
    wt_tree: cKDTree,
    wt_model_stats: dict[str, Any],
    n_samples: int = 220,
) -> dict[str, Any]:
    """Build 5 named hydrogeologic cross-section presets sampled from full 10m DEM."""
    faults_doc = json.loads((data_dir / "faults.geojson").read_text(encoding="utf-8"))
    fault_lines_utm: list[tuple[Any, dict[str, Any]]] = []

    def _project_coords(coords: np.ndarray) -> np.ndarray:
        ux, uy = to_utm.transform(coords[:, 0], coords[:, 1])
        return np.column_stack([ux, uy])

    for f in faults_doc.get("features", []):
        g = f.get("geometry")
        if not g or g.get("type") not in ("LineString", "MultiLineString"):
            continue
        geom_utm = shapely_transform(shape(g), _project_coords)
        fault_lines_utm.append((geom_utm, f.get("properties") or {}))

    # Pre-project all candidate markers (primary landmarks get priority=0, extras get priority=1)
    all_markers: list[dict[str, Any]] = []
    for lm in landmarks.values():
        mx, my = to_utm.transform(lm["lon"], lm["lat"])
        all_markers.append({**lm, "utm_x": mx, "utm_y": my, "priority": 0})
    for em in TRANSECT_EXTRA_MARKERS:
        mx, my = to_utm.transform(em["lon"], em["lat"])
        all_markers.append(
            {
                "id": em["id"],
                "label": em["label"],
                "lon": em["lon"],
                "lat": em["lat"],
                "elev_ft": round(dem.sample_point_ft(em["lon"], em["lat"]), 1),
                "utm_x": mx,
                "utm_y": my,
                "priority": 1,
            }
        )

    well_utm_x = np.array([r["_utm_x"] for r in records], dtype=np.float64)
    well_utm_y = np.array([r["_utm_y"] for r in records], dtype=np.float64)

    presets_out: list[dict[str, Any]] = []
    print("\n[XSEC] Building 5 hydrogeologic cross-section presets...")

    for preset in CROSS_SECTION_PRESETS:
        lon0, lat0 = preset["start"]
        lon1, lat1 = preset["end"]
        x0, y0 = to_utm.transform(lon0, lat0)
        x1, y1 = to_utm.transform(lon1, lat1)
        dx = x1 - x0
        dy = y1 - y0
        length_m = math.hypot(dx, dy)
        ux = dx / length_m
        uy = dy / length_m
        length_mi = length_m * M_TO_MI

        ts = np.linspace(0.0, 1.0, n_samples)
        sx = x0 + ts * dx
        sy = y0 + ts * dy
        s_lons, s_lats = from_utm.transform(sx, sy)
        s_dist_mi = ts * length_mi

        s_ground = dem.sample_ft(s_lons, s_lats)
        s_wt = eval_masked_water_table(s_lons, s_lats, s_ground, to_utm, rbf, wt_tree)
        s_geol = geol.query_points(s_lons, s_lats)

        # Build contiguous geology segments along the transect
        geol_segments: list[dict[str, Any]] = []
        seg_start = 0
        for i in range(1, n_samples + 1):
            if i == n_samples or int(s_geol[i]) != int(s_geol[seg_start]):
                gidx = int(s_geol[seg_start])
                seg: dict[str, Any] = {
                    "start_mi": round(float(s_dist_mi[seg_start]), 3),
                    "end_mi": round(float(s_dist_mi[min(i, n_samples - 1)]), 3),
                    "geol_idx": gidx,
                }
                if gidx >= 0:
                    pe = geol.palette[gidx]
                    seg["symbol"] = pe["symbol"]
                    seg["name"] = pe["name"]
                    seg["color_hex"] = pe["color_hex"]
                    seg["tier"] = pe["tier"]
                else:
                    seg["symbol"] = None
                    seg["name"] = None
                    seg["color_hex"] = "#d9d6ce"
                    seg["tier"] = None
                geol_segments.append(seg)
                seg_start = i

        # Project wells within 1000 m corridor
        rel_x = well_utm_x - x0
        rel_y = well_utm_y - y0
        along_m = rel_x * ux + rel_y * uy
        perp_m = np.abs(-rel_x * uy + rel_y * ux)
        in_corridor = (along_m >= 0.0) & (along_m <= length_m) & (perp_m <= 1000.0)
        corr_indices = np.flatnonzero(in_corridor)

        projected_wells: list[dict[str, Any]] = []
        for idx in corr_indices:
            r = records[int(idx)]
            pw: dict[str, Any] = {
                "id": r["id"],
                "src": r["src"],
                "dist_mi": round(float(along_m[idx] * M_TO_MI), 3),
                "offset_m": round(float(perp_m[idx]), 1),
                "ground_elev_ft": r["ground_elev_ft"],
                "bottom_elev_ft": r["bottom_elev_ft"],
                "water_elev_ft": r["water_elev_ft"],
                "pump_elev_ft": r["pump_elev_ft"],
                "zone_top_elev_ft": r["zone_top_elev_ft"],
                "zone_bot_elev_ft": r["zone_bot_elev_ft"],
                "total_depth_ft": r["total_depth_ft"],
                "static_water_level_ft": r["static_water_level_ft"],
                "yield_gpm": r["yield_gpm"],
                "uses": r["uses"],
                "geol_symbol": r["geol_symbol"],
                "aquifer_class": r["aquifer_class"],
                "wt_eligible": r["wt_eligible"],
            }
            if r.get("address"):
                pw["address"] = r["address"]
            projected_wells.append(pw)
        projected_wells.sort(key=lambda w: (w["dist_mi"], w["offset_m"]))

        # Fault crossings along transect
        line_utm = LineString([(x0, y0), (x1, y1)])
        raw_crossings: list[dict[str, Any]] = []
        for fgeom, fprops in fault_lines_utm:
            if not line_utm.intersects(fgeom):
                continue
            inter = line_utm.intersection(fgeom)
            for pt in _extract_intersection_points(inter):
                d_mi = line_utm.project(pt) * M_TO_MI
                raw_crossings.append(
                    {
                        "dist_mi": round(d_mi, 3),
                        "name": str(fprops.get("name") or "Mapped fault"),
                        "fault_class": str(fprops.get("fault_class") or "fault"),
                        "slip_sense": fprops.get("slip_sense"),
                    }
                )
        raw_crossings.sort(key=lambda c: (c["dist_mi"], c["fault_class"], c["name"]))
        fault_crossings: list[dict[str, Any]] = []
        for fc in raw_crossings:
            if any(
                abs(fc["dist_mi"] - prev["dist_mi"]) < 0.03
                and fc["name"] == prev["name"]
                and fc["fault_class"] == prev["fault_class"]
                for prev in fault_crossings
            ):
                continue
            fault_crossings.append(fc)

        # Landmark markers near transect (within 1,500 m)
        transect_landmarks: list[dict[str, Any]] = []
        for mk in all_markers:
            rx = mk["utm_x"] - x0
            ry = mk["utm_y"] - y0
            al = rx * ux + ry * uy
            pp = abs(-rx * uy + ry * ux)
            if -250.0 <= al <= length_m + 250.0 and pp <= 1500.0:
                clamped_al = max(0.0, min(length_m, al))
                transect_landmarks.append(
                    {
                        "id": mk["id"],
                        "label": mk["label"],
                        "dist_mi": round(clamped_al * M_TO_MI, 3),
                        "offset_m": round(pp, 1),
                        "elev_ft": mk["elev_ft"],
                        "_priority": mk["priority"],
                    }
                )
        transect_landmarks.sort(key=lambda m: (m["dist_mi"], m["_priority"], m["offset_m"]))
        # Deduplicate overlapping landmark labels within 0.18 mi, preferring primary landmarks
        dedup_landmarks: list[dict[str, Any]] = []
        for mk in transect_landmarks:
            if dedup_landmarks and abs(mk["dist_mi"] - dedup_landmarks[-1]["dist_mi"]) < 0.18:
                prev = dedup_landmarks[-1]
                if (mk["_priority"], mk["offset_m"]) < (prev["_priority"], prev["offset_m"]):
                    dedup_landmarks[-1] = mk
            else:
                dedup_landmarks.append(mk)
        for mk in dedup_landmarks:
            mk.pop("_priority", None)

        wells_500 = sum(1 for w in projected_wells if w["offset_m"] <= 500.0)
        print(
            f"  {preset['id']:22s} len={length_mi:5.2f} mi | "
            f"wells(<=500m)={wells_500:3d} (<=1000m={len(projected_wells):3d}) | "
            f"faults={len(fault_crossings):2d} | landmarks={len(dedup_landmarks)}"
        )

        presets_out.append(
            {
                "id": preset["id"],
                "title": preset["title"],
                "short_label": preset["short_label"],
                "direction": preset["direction"],
                "area": preset["area"],
                "start": preset["start"],
                "end": preset["end"],
                "length_mi": round(length_mi, 3),
                "length_m": round(length_m, 1),
                "default_corridor_m": 500,
                "max_corridor_m": 1000,
                "n_samples": n_samples,
                "profile": {
                    "dist_mi": [round(float(v), 3) for v in s_dist_mi],
                    "lon": [round(float(v), 5) for v in s_lons],
                    "lat": [round(float(v), 5) for v in s_lats],
                    "ground_ft": [round(float(v), 1) for v in s_ground],
                    "wt_ft": [round(float(v), 1) if math.isfinite(v) else None for v in s_wt],
                    "geol_idx": [int(v) for v in s_geol],
                },
                "geol_segments": geol_segments,
                "fault_crossings": fault_crossings,
                "landmarks": dedup_landmarks,
                "wells": projected_wells,
            }
        )

    return {
        "generated_at": utc_now_iso(),
        "dem_source": "USGS 3DEP 1/3 arc-second (~10m) Float32 NAVD88",
        "vertical_datum": "NAVD88 (ft)",
        "geol_tiers_loaded": geol.loaded_tiers,
        "geol_palette": geol.palette,
        "wt_model_stats": wt_model_stats,
        "presets": presets_out,
    }


def build_hydro_binary_grid(
    data_dir: Path,
    dem: DemSampler,
    geol: GeologyStack,
    to_utm: pyproj.Transformer,
    rbf: RBFInterpolator,
    wt_tree: cKDTree,
    wt_model_stats: dict[str, Any],
) -> dict[str, Any]:
    """Build compact 1120x860 binary grid (hydro_grid.bin + hydro_grid_meta.json)
    for fast stdlib live custom cross-section sampling."""
    nx, ny = HYDRO_GRID_NX, HYDRO_GRID_NY
    west, south, east, north = STUDY_BBOX
    dx = (east - west) / nx
    dy = (north - south) / ny

    print(f"\n[GRID] Building {nx}x{ny} compact binary hydro grid (~50m spacing)...")
    t0 = time.monotonic()
    lons_2d, lats_2d = make_grid_lon_lat(STUDY_BBOX, nx, ny)
    ground_2d = dem.sample_ft(lons_2d.ravel(), lats_2d.ravel()).reshape(ny, nx)
    wt_2d = eval_masked_water_table(lons_2d, lats_2d, ground_2d, to_utm, rbf, wt_tree)
    geol_2d = geol.rasterize_grid(STUDY_BBOX, nx, ny)

    # Encode 3 contiguous little-endian uint16 layers
    g_u16 = np.clip(np.rint(ground_2d * 2.0), 1, 65535).astype("<u2")
    wt_valid = np.isfinite(wt_2d) & (wt_2d > 0.0)
    wt_u16 = np.zeros((ny, nx), dtype="<u2")
    wt_u16[wt_valid] = np.clip(np.rint(wt_2d[wt_valid] * 2.0), 1, 65535).astype("<u2")
    geol_u16 = geol_2d.astype("<u2")

    layer_bytes = nx * ny * 2
    bin_path = data_dir / "hydro_grid.bin"
    tmp_bin = bin_path.with_suffix(".bin.tmp")
    with tmp_bin.open("wb") as fh:
        fh.write(g_u16.tobytes(order="C"))
        fh.write(wt_u16.tobytes(order="C"))
        fh.write(geol_u16.tobytes(order="C"))
    os.replace(tmp_bin, bin_path)

    total_bytes = bin_path.stat().st_size
    assert total_bytes == layer_bytes * 3, f"Expected {layer_bytes * 3} bytes, got {total_bytes}"

    wt_cov_cells = int(wt_valid.sum())
    wt_cov_pct = round(100.0 * wt_cov_cells / (nx * ny), 2)
    geol_cov_cells = int((geol_u16 != 65535).sum())

    meta = {
        "version": 1,
        "generated_at": utc_now_iso(),
        "dem_source": "USGS 3DEP 1/3 arc-second (~10m) Float32 NAVD88",
        "vertical_datum": "NAVD88 (ft)",
        "geol_tiers_loaded": geol.loaded_tiers,
        "binary_file": "hydro_grid.bin",
        "byte_size": total_bytes,
        "bbox": [west, south, east, north],
        "nx": nx,
        "ny": ny,
        "dx_deg": round(dx, 8),
        "dy_deg": round(dy, 8),
        "row_order": "north_to_south",
        "col_order": "west_to_east",
        "registration": "cell_center",
        "endianness": "little",
        "struct_format": "<H",
        "index_formula": "cell_idx = row * nx + col; row = int((north - lat) / dy_deg); col = int((lon - west) / dx_deg)",
        "layers": [
            {
                "name": "ground_ft_x2",
                "dtype": "uint16",
                "scale": 2.0,
                "units": "ft NAVD88 (value / 2.0)",
                "nodata": 0,
                "byte_offset": 0,
                "byte_length": layer_bytes,
            },
            {
                "name": "wt_ft_x2",
                "dtype": "uint16",
                "scale": 2.0,
                "units": "ft NAVD88 (value / 2.0; 0 = masked)",
                "nodata": 0,
                "byte_offset": layer_bytes,
                "byte_length": layer_bytes,
            },
            {
                "name": "geol_idx",
                "dtype": "uint16",
                "scale": 1.0,
                "units": "index into geol_palette (65535 = none)",
                "nodata": 65535,
                "byte_offset": layer_bytes * 2,
                "byte_length": layer_bytes,
            },
        ],
        "elevation_range_ft": [
            round(float(np.min(ground_2d)), 1),
            round(float(np.max(ground_2d)), 1),
        ],
        "wt_coverage_cells": wt_cov_cells,
        "wt_coverage_pct": wt_cov_pct,
        "geol_coverage_cells": geol_cov_cells,
        "wt_model_stats": wt_model_stats,
        "geol_palette": geol.palette,
    }
    print(
        f"[GRID] Wrote {bin_path.name} ({total_bytes:,} bytes = {total_bytes/1e6:.2f} MB) in {time.monotonic()-t0:.1f}s | "
        f"wt_cov={wt_cov_pct}% | geol_cov={100.0*geol_cov_cells/(nx*ny):.1f}%"
    )
    return meta


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build 10m 3DEP DEM & 3D hydrogeology datasets.")
    p.add_argument(
        "--skip-dem-download",
        action="store_true",
        help="Require cached DEM at --dem-path without downloading from USGS 3DEP.",
    )
    p.add_argument(
        "--force-dem-download",
        action="store_true",
        help="Re-download 2x2 USGS 3DEP tiles even if cached DEM exists.",
    )
    p.add_argument(
        "--refresh-geology",
        action="store_true",
        help="Fast re-run using cached DEM to re-join geology (e.g. after geology_analog_vectorized.geojson lands).",
    )
    p.add_argument("--dem-path", type=Path, default=DEM_CACHE_PATH, help="Cached merged 10m DEM GeoTIFF path.")
    p.add_argument("--data-dir", type=Path, default=DATA_DIR, help="Output data directory.")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    t_start = time.monotonic()

    if args.skip_dem_download or args.refresh_geology:
        if not args.dem_path.is_file():
            print(f"ERROR: Cached DEM not found at {args.dem_path}", file=sys.stderr)
            return 1
        dem_path = args.dem_path
        print(f"[DEM] Using cached 10m DEM: {dem_path}")
    else:
        dem_path = fetch_3dep_dem(args.dem_path, force=args.force_dem_download)

    dem = DemSampler(dem_path)
    landmarks = verify_landmarks(dem)
    geol = GeologyStack(args.data_dir)

    to_utm = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:26912", always_xy=True)
    from_utm = pyproj.Transformer.from_crs("EPSG:26912", "EPSG:4326", always_xy=True)

    records, wells_3d_doc, rbf, wt_tree, wt_model_stats = build_wells_and_wt_model(
        args.data_dir, dem, geol, landmarks, to_utm
    )
    w_raw, w_gz = write_json_atomic(args.data_dir / "wells_3d.json", wells_3d_doc, compact=True)
    print(f"[OUT] wells_3d.json: {w_raw/1e6:.2f} MB raw ({w_gz/1e3:.1f} KB gz)")

    terrain_doc = build_terrain_3d(dem, geol, landmarks, to_utm, rbf, wt_tree, wt_model_stats)
    t_raw, t_gz = write_json_atomic(args.data_dir / "terrain_3d.json", terrain_doc, compact=True)
    print(f"[OUT] terrain_3d.json: {t_raw/1e6:.2f} MB raw ({t_gz/1e3:.1f} KB gz)")

    xsec_doc = build_cross_sections(
        args.data_dir, dem, geol, records, landmarks, to_utm, from_utm, rbf, wt_tree, wt_model_stats
    )
    x_raw, x_gz = write_json_atomic(args.data_dir / "cross_sections_presets.json", xsec_doc, compact=True)
    print(f"[OUT] cross_sections_presets.json: {x_raw/1e6:.2f} MB raw ({x_gz/1e3:.1f} KB gz)")

    grid_meta = build_hydro_binary_grid(args.data_dir, dem, geol, to_utm, rbf, wt_tree, wt_model_stats)
    m_raw, m_gz = write_json_atomic(args.data_dir / "hydro_grid_meta.json", grid_meta, compact=False)
    print(f"[OUT] hydro_grid_meta.json: {m_raw/1e3:.1f} KB raw ({m_gz/1e3:.1f} KB gz)")

    print(f"\n[DONE] Pipeline completed in {time.monotonic() - t_start:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
