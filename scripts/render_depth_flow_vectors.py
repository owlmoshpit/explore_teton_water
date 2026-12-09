#!/usr/bin/env python3
"""Depth-Selectable Wind-Vector Groundwater Flow Animation CLI for Jackson Hole.

Extracts exact depth-below-surface velocity slices from the 3D GPU MODFLOW-parity
groundwater flow archive (gpu_flow_233sp.npz / gpu_flow_1915_1978_256sp.npz) with
strict vadose-zone masking, renders Nullschool-style RK2 streamline animations
(MP4 + 2-pass GIF + steady-state PNG) per depth plus an optional 4-depth layered
color-coded composite, and emits manifest.json with measured hydrogeologic metrics.

Usage:
  ~/.venv/bin/python scripts/render_depth_flow_vectors.py \
      --depths-ft 25,95,165,320 --composite
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ---------------------------------------------------------------------------
# Paths & Physical Constants
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
DEFAULT_OUT_DIR = REPO_ROOT / "static" / "media" / "flow_vectors"

MF6_CACHE = Path("/hd2/cache/powjh-water-map/mf6")
GRID_3D_NPZ = MF6_CACHE / "grid_3d.npz"
GPU_FLOW_233_NPZ = MF6_CACHE / "gpu" / "gpu_flow_233sp.npz"
GPU_FLOW_1915_NPZ = MF6_CACHE / "gpu" / "gpu_flow_1915_1978_256sp.npz"

FT_PER_M = 3.28084
M_PER_FT = 1.0 / FT_PER_M
CELL_M = 100.0
M_PER_MILE = 1609.344

# Effective porosity by zone_id (0..9) matching 3D GPU transport calibration
ZONE_NE = np.array(
    [0.24, 0.24, 0.24, 0.24, 0.15, 0.10, 0.05, 0.30, 0.24, 0.05],
    dtype=np.float32,
)
ALLUVIAL_ZONE_IDS = (1, 2, 3, 7, 8)

SEASON_QUARTERS: dict[str, tuple[int, ...]] = {
    "annual": (0, 1, 2, 3),
    "q1": (0,),
    "q2": (1,),
    "q3": (2,),
    "q4": (3,),
}
SEASON_LABELS: dict[str, str] = {
    "annual": "Annual Mean",
    "q1": "Q1 Winter Baseflow",
    "q2": "Q2 Spring Snowmelt",
    "q3": "Q3 Summer Runoff",
    "q4": "Q4 Autumn Recession",
}

# Region definitions: (r_min, r_max, c_min, c_max, title_suffix)
REGIONS: dict[str, tuple[int, int, int, int, str]] = {
    "all": (10, 436, 0, 355, "Jackson Hole Valley"),
    "wilson": (92, 286, 16, 198, "Wilson & Fish Creek"),
    "jackson": (146, 318, 66, 232, "Jackson & Gros Ventre Buttes"),
    "airport": (16, 196, 82, 256, "JAC Airport & Moose Outwash"),
    "south_park": (236, 444, 58, 256, "South Park & Hoback"),
}

# Clean town & landmark coordinates (lat, lon, label, align, kind)
LANDMARKS: list[dict[str, Any]] = [
    {"name": "Moose", "lat": 43.6552, "lon": -110.7176, "align": "right", "kind": "town"},
    {"name": "Kelly", "lat": 43.6231, "lon": -110.6235, "align": "right", "kind": "town"},
    {"name": "JAC Airport", "lat": 43.6020, "lon": -110.7375, "align": "right", "kind": "airport"},
    {"name": "Teton Village", "lat": 43.5828, "lon": -110.8278, "align": "left", "kind": "town"},
    {"name": "Wilson", "lat": 43.5005, "lon": -110.8755, "align": "left", "kind": "town"},
    {"name": "Jackson", "lat": 43.4799, "lon": -110.7624, "align": "right", "kind": "town_major"},
    {"name": "Hoback", "lat": 43.3170, "lon": -110.7425, "align": "left", "kind": "town"},
]

# Per-depth speed colormap breakpoints (ft/d -> RGB 0..255)
SPEED_STOPS_FT_D = np.array([0.0, 2.0, 8.0, 18.0, 35.0, 60.0], dtype=np.float32)
SPEED_STOPS_RGB = np.array(
    [
        [20, 108, 122],    # #146c7a slow deep teal
        [27, 127, 142],    # #1b7f8e <2 ft/d teal
        [56, 189, 248],    # #38bdf8 5-12 ft/d sky cyan
        [245, 158, 11],    # #f59e0b 18-30 ft/d warm amber
        [254, 240, 138],   # #fef08a 35+ ft/d luminous gold
        [255, 251, 214],   # incandescent tip
    ],
    dtype=np.float32,
)

# Colorblind-safe 4-depth composite palette (ordered shallow -> deep)
COMPOSITE_PALETTE: list[dict[str, Any]] = [
    {"name": "Warm Amber", "hex": "#f0b429", "rgb": (240, 180, 41), "core": (254, 236, 168)},
    {"name": "Sky Cyan", "hex": "#38bdf8", "rgb": (56, 189, 248), "core": (196, 236, 255)},
    {"name": "Periwinkle Indigo", "hex": "#818cf8", "rgb": (129, 140, 248), "core": (212, 217, 255)},
    {"name": "Coral Rose", "hex": "#f472b6", "rgb": (244, 114, 182), "core": (253, 210, 232)},
]


def depth_role(depth_ft: float) -> str:
    if depth_ft <= 40.0:
        return "Shallow Water Table / Septic Horizon"
    if depth_ft <= 125.0:
        return "Primary Alluvial Aquifer (Domestic Wells)"
    if depth_ft <= 230.0:
        return "Lower Alluvial Gravel & Fan Horizon"
    return "Deep Basin Fill & Bedrock Transition"


# ---------------------------------------------------------------------------
# Font Loading
# ---------------------------------------------------------------------------

def _load_font(candidates: list[str], size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in candidates:
        if Path(path).is_file():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


FONT_SANS_REG = [
    "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]
FONT_SANS_BOLD = [
    "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
]
FONT_SANS_ITALIC = [
    "/usr/share/fonts/truetype/liberation/LiberationSans-Italic.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-BoldItalic.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Oblique.ttf",
]
FONT_MONO = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
]
FONT_MONO_BOLD = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
]


# ---------------------------------------------------------------------------
# Data Loading & Physics Extraction
# ---------------------------------------------------------------------------

@dataclass
class GridAndFlow:
    xc: np.ndarray
    yc: np.ndarray
    lon_grid: np.ndarray
    lat_grid: np.ndarray
    top_m: np.ndarray
    botm_m: np.ndarray
    idomain: np.ndarray
    zone_id: np.ndarray
    butte_mask: np.ndarray
    riv_cells: np.ndarray
    qx: np.ndarray       # (6, nrow, ncol) m/d (+East)
    qy: np.ndarray       # (6, nrow, ncol) m/d (+North)
    qz: np.ndarray       # (6, nrow, ncol) m/d (+Up)
    h_l1: np.ndarray     # (nrow, ncol) m NAVD88
    sat_l1_3: np.ndarray # (3, nrow, ncol) 0..1
    year: int
    season: str
    sp_indices: list[int]
    source_npz: str


@dataclass
class DepthField:
    depth_ft: float
    layer_idx: np.ndarray      # (nrow, ncol) int32, -1 inactive
    sat_mask: np.ndarray       # (nrow, ncol) bool
    vadose_mask: np.ndarray    # (nrow, ncol) bool
    butte_active: np.ndarray   # (nrow, ncol) bool
    zone_at_depth: np.ndarray  # (nrow, ncol) int16
    vx_ft_d: np.ndarray        # (nrow, ncol) float32 (+East / +col)
    vy_ft_d: np.ndarray        # (nrow, ncol) float32 (+North / -row)
    speed_ft_d: np.ndarray     # (nrow, ncol) float32
    metrics: dict[str, Any]


def resolve_stress_periods(year: int, season: str) -> tuple[Path, list[int]]:
    """Map (year, season) to the exact source .npz path and 0-based SP indices."""
    season_key = season.lower().strip()
    if season_key not in SEASON_QUARTERS:
        raise ValueError(f"Unsupported season '{season}'. Choose from {sorted(SEASON_QUARTERS)}.")
    qs = SEASON_QUARTERS[season_key]
    if 1979 <= year <= 2036:
        base = 1 + (year - 1979) * 4
        return GPU_FLOW_233_NPZ, [base + q for q in qs]
    if 1915 <= year <= 1978:
        base = (year - 1915) * 4
        return GPU_FLOW_1915_NPZ, [base + q for q in qs]
    raise ValueError(f"Year {year} out of supported range 1915..2036.")


def load_grid_and_flow(
    year: int = 2026,
    season: str = "annual",
    grid_path: Path = GRID_3D_NPZ,
    flow_path: Path | None = None,
) -> GridAndFlow:
    """Load 3D grid geometry and average the requested stress periods."""
    resolved_flow_path, sp_indices = resolve_stress_periods(year, season)
    if flow_path is not None:
        resolved_flow_path = flow_path

    if not grid_path.is_file():
        raise FileNotFoundError(f"Grid archive not found: {grid_path}")
    if not resolved_flow_path.is_file():
        raise FileNotFoundError(f"Flow archive not found: {resolved_flow_path}")

    with np.load(grid_path) as g:
        xc = np.array(g["xc"], dtype=np.float64)
        yc = np.array(g["yc"], dtype=np.float64)
        lon_grid = np.array(g["lon_grid"], dtype=np.float64)
        lat_grid = np.array(g["lat_grid"], dtype=np.float64)
        top_m = np.array(g["top_m"], dtype=np.float32)
        botm_m = np.array(g["botm_m"], dtype=np.float32)
        idomain = np.array(g["idomain"], dtype=np.int32)
        zone_id = np.array(g["zone_id"], dtype=np.int16)
        butte_mask = np.array(g["butte_mask"], dtype=bool)
        riv_cells = np.array(g["riv_cells"], dtype=np.float64)

    with np.load(resolved_flow_path, mmap_mode="r") as f:
        qx = np.mean(f["qx"][sp_indices], axis=0, dtype=np.float64).astype(np.float32)
        qy = np.mean(f["qy"][sp_indices], axis=0, dtype=np.float64).astype(np.float32)
        qz = np.mean(f["qz"][sp_indices], axis=0, dtype=np.float64).astype(np.float32)
        h_l1 = np.mean(f["h_l1"][sp_indices], axis=0, dtype=np.float64).astype(np.float32)
        sat_l1_3 = np.mean(f["sat_l1_3"][sp_indices], axis=0, dtype=np.float64).astype(np.float32)

    return GridAndFlow(
        xc=xc,
        yc=yc,
        lon_grid=lon_grid,
        lat_grid=lat_grid,
        top_m=top_m,
        botm_m=botm_m,
        idomain=idomain,
        zone_id=zone_id,
        butte_mask=butte_mask,
        riv_cells=riv_cells,
        qx=qx,
        qy=qy,
        qz=qz,
        h_l1=h_l1,
        sat_l1_3=sat_l1_3,
        year=year,
        season=season.lower(),
        sp_indices=sp_indices,
        source_npz=resolved_flow_path.name,
    )


def _nearest_cell(lat_grid: np.ndarray, lon_grid: np.ndarray, lat: float, lon: float) -> tuple[int, int]:
    d2 = (lat_grid - lat) ** 2 + (lon_grid - lon) ** 2
    idx = int(np.argmin(d2))
    r, c = divmod(idx, lat_grid.shape[1])
    return int(r), int(c)


def extract_depth_field(gf: GridAndFlow, depth_ft: float) -> DepthField:
    """Extract exact depth-below-surface pore velocity slice with strict vadose mask."""
    top_m = gf.top_m
    botm_m = gf.botm_m
    nrow, ncol = top_m.shape
    z_m = top_m - np.float32(depth_ft * M_PER_FT)

    layer_idx = np.full((nrow, ncol), -1, dtype=np.int32)
    for l in range(6):
        upper = top_m if l == 0 else botm_m[l - 1]
        lower = botm_m[l]
        if l == 0:
            in_lay = (z_m <= upper + np.float32(1e-5)) & (z_m > lower)
        else:
            in_lay = (z_m <= upper) & (z_m > lower)
        layer_idx[in_lay] = l

    valid_layer = layer_idx >= 0
    safe_lay = np.clip(layer_idx, 0, 5)
    rr, cc = np.indices((nrow, ncol))

    id_l = gf.idomain[safe_lay, rr, cc]
    zone_l = gf.zone_id[safe_lay, rr, cc]
    sat_l = np.where(safe_lay < 3, gf.sat_l1_3[np.minimum(safe_lay, 2), rr, cc], np.float32(1.0))

    # CRITICAL VADOSE MASK: active only when idomain>0, z_m <= h_l1, and saturated (sat>1e-3 for L1-L3)
    sat_mask = valid_layer & (id_l > 0) & (z_m <= gf.h_l1) & (sat_l > np.float32(1e-3))
    vadose_mask = (gf.idomain[0] > 0) & (z_m > gf.h_l1)
    butte_active = gf.butte_mask & (gf.idomain[0] > 0)

    ne = ZONE_NE[np.clip(zone_l, 0, len(ZONE_NE) - 1)]
    vx_raw = (gf.qx[safe_lay, rr, cc] / ne) * np.float32(FT_PER_M)
    vy_raw = (gf.qy[safe_lay, rr, cc] / ne) * np.float32(FT_PER_M)

    vx_ft_d = np.where(sat_mask, vx_raw, np.float32(0.0)).astype(np.float32)
    vy_ft_d = np.where(sat_mask, vy_raw, np.float32(0.0)).astype(np.float32)
    speed_ft_d = np.hypot(vx_ft_d, vy_ft_d).astype(np.float32)

    # Metrics
    active_domain = gf.idomain[0] > 0
    alluvial_mask = active_domain & np.isin(gf.zone_id[0], ALLUVIAL_ZONE_IDS)
    n_active = int(active_domain.sum())
    n_alluv = int(alluvial_mask.sum())
    n_sat_domain = int(sat_mask.sum())
    n_sat_alluv = int((sat_mask & alluvial_mask).sum())
    n_vad_alluv = int((vadose_mask & alluvial_mask).sum())

    sat_pct = round(100.0 * n_sat_alluv / max(n_alluv, 1), 1)
    vadose_pct = round(100.0 * n_vad_alluv / max(n_alluv, 1), 1)
    sat_domain_pct = round(100.0 * n_sat_domain / max(n_active, 1), 1)

    sp_sat = speed_ft_d[sat_mask]
    sp_alluv = speed_ft_d[sat_mask & alluvial_mask]

    if sp_sat.size > 0:
        p50 = float(np.median(sp_sat))
        p90 = float(np.percentile(sp_sat, 90))
        p99 = float(np.percentile(sp_sat, 99))
        smax = float(sp_sat.max())
    else:
        p50 = p90 = p99 = smax = 0.0

    if sp_alluv.size > 0:
        al_p50 = float(np.median(sp_alluv))
        al_p90 = float(np.percentile(sp_alluv, 90))
    else:
        al_p50 = al_p90 = 0.0

    lays, cnts = np.unique(layer_idx[sat_mask], return_counts=True)
    layer_dist = {f"L{int(l) + 1}": int(c) for l, c in zip(lays, cnts)}
    dominant_layer = int(lays[int(np.argmax(cnts))]) + 1 if lays.size > 0 else 0

    # Sample JAC Airport diagnostics (43.6020, -110.7375)
    jr, jc = _nearest_cell(gf.lat_grid, gf.lon_grid, 43.6020, -110.7375)
    j_sat = bool(sat_mask[jr, jc])
    j_vx = float(vx_ft_d[jr, jc])
    j_vy = float(vy_ft_d[jr, jc])
    j_spd = float(speed_ft_d[jr, jc])
    j_az = float((math.degrees(math.atan2(j_vx, j_vy)) + 360.0) % 360.0) if j_spd > 1e-6 else None

    # Sample Wilson diagnostics (43.5005, -110.8755)
    wr, wc = _nearest_cell(gf.lat_grid, gf.lon_grid, 43.5005, -110.8755)
    w_sat = bool(sat_mask[wr, wc])
    w_vx = float(vx_ft_d[wr, wc])
    w_vy = float(vy_ft_d[wr, wc])
    w_spd = float(speed_ft_d[wr, wc])
    w_az = float((math.degrees(math.atan2(w_vx, w_vy)) + 360.0) % 360.0) if w_spd > 1e-6 else None

    metrics: dict[str, Any] = {
        "depth_ft": int(depth_ft) if float(depth_ft).is_integer() else float(depth_ft),
        "slug": f"d{int(round(depth_ft))}",
        "role": depth_role(depth_ft),
        "dominant_layer": f"L{dominant_layer}" if dominant_layer > 0 else "None",
        "dominant_layer_num": dominant_layer,
        "layer_distribution": layer_dist,
        "sat_pct": sat_pct,
        "vadose_pct": vadose_pct,
        "sat_domain_pct": sat_domain_pct,
        "sat_cells": n_sat_domain,
        "sat_alluvial_cells": n_sat_alluv,
        "p50_ft_d": round(p50, 2),
        "p90_ft_d": round(p90, 2),
        "p99_ft_d": round(p99, 2),
        "max_ft_d": round(smax, 1),
        "alluvial_p50_ft_d": round(al_p50, 2),
        "alluvial_p90_ft_d": round(al_p90, 2),
        "shear_gt15_pct": 0.0,
        "shear_gt30_pct": 0.0,
        "shear_median_deg": 0.0,
        "jac_airport": {
            "row": jr,
            "col": jc,
            "layer": int(layer_idx[jr, jc]) + 1 if layer_idx[jr, jc] >= 0 else 0,
            "saturated": j_sat,
            "speed_ft_d": round(j_spd, 2),
            "azimuth_deg": round(j_az, 1) if j_az is not None else None,
        },
        "wilson": {
            "row": wr,
            "col": wc,
            "layer": int(layer_idx[wr, wc]) + 1 if layer_idx[wr, wc] >= 0 else 0,
            "saturated": w_sat,
            "speed_ft_d": round(w_spd, 2),
            "azimuth_deg": round(w_az, 1) if w_az is not None else None,
        },
    }

    return DepthField(
        depth_ft=float(depth_ft),
        layer_idx=layer_idx,
        sat_mask=sat_mask,
        vadose_mask=vadose_mask,
        butte_active=butte_active,
        zone_at_depth=zone_l,
        vx_ft_d=vx_ft_d,
        vy_ft_d=vy_ft_d,
        speed_ft_d=speed_ft_d,
        metrics=metrics,
    )


def attach_shear_metrics(fields: list[DepthField], gf: GridAndFlow, ref_depth_ft: float = 95.0) -> None:
    """Compute directional shear angle statistics relative to reference depth (95 ft)."""
    ref = next((df for df in fields if abs(df.depth_ft - ref_depth_ft) < 1e-3), None)
    if ref is None:
        ref = extract_depth_field(gf, ref_depth_ft)

    for df in fields:
        both = df.sat_mask & ref.sat_mask & (df.speed_ft_d > 0.2) & (ref.speed_ft_d > 0.2)
        if int(both.sum()) == 0:
            continue
        dot = df.vx_ft_d[both] * ref.vx_ft_d[both] + df.vy_ft_d[both] * ref.vy_ft_d[both]
        denom = df.speed_ft_d[both] * ref.speed_ft_d[both] + np.float32(1e-12)
        ang = np.degrees(np.arccos(np.clip(dot / denom, -1.0, 1.0)))
        df.metrics["shear_gt15_pct"] = round(float(100.0 * np.mean(ang > 15.0)), 1)
        df.metrics["shear_gt30_pct"] = round(float(100.0 * np.mean(ang > 30.0)), 1)
        df.metrics["shear_median_deg"] = round(float(np.median(ang)), 1)


# ---------------------------------------------------------------------------
# Map Projection (1:1 Isotropic Grid <-> Canvas)
# ---------------------------------------------------------------------------

@dataclass
class Viewport:
    width: int
    height: int
    header_h: int
    footer_h: int
    map_y0: int
    map_y1: int
    map_h: int
    r_min: float
    r_max: float
    c_min: float
    c_max: float
    scale: float        # px per 100 m grid cell (strictly isotropic X == Y)
    x_origin: float     # canvas x of grid col 0
    y_origin: float     # canvas y of grid row 0 (inside full canvas)
    region_key: str
    region_title: str

    def rc_to_xy(self, r: np.ndarray | float, c: np.ndarray | float) -> tuple[Any, Any]:
        x = self.x_origin + c * self.scale
        y = self.y_origin + r * self.scale
        return x, y

    def rc_to_map_xy(self, r: np.ndarray | float, c: np.ndarray | float) -> tuple[Any, Any]:
        x = self.x_origin + c * self.scale
        y = (self.y_origin - self.map_y0) + r * self.scale
        return x, y


def build_viewport(width: int, height: int, region: str) -> Viewport:
    if region not in REGIONS:
        raise ValueError(f"Unknown region '{region}'. Choose from {sorted(REGIONS)}.")
    r0, r1, c0, c1, title = REGIONS[region]

    header_h = int(round(height * 0.094))   # ~127 px at 1350
    footer_h = int(round(height * 0.086))   # ~116 px at 1350
    map_y0 = header_h
    map_y1 = height - footer_h
    map_h = map_y1 - map_y0

    span_r = float(r1 - r0)
    span_c = float(c1 - c0)

    if region == "all":
        # Fit entire north->south valley cleanly with 1:1 isotropic scale
        scale = min(width / span_c, map_h / span_r)
    else:
        # Regional zoom: fill viewport tightly while staying 1:1 isotropic
        scale = min(width / span_c, map_h / span_r)

    cx_grid = 0.5 * (c0 + c1)
    cy_grid = 0.5 * (r0 + r1)
    x_origin = 0.5 * width - cx_grid * scale
    y_origin = map_y0 + 0.5 * map_h - cy_grid * scale

    return Viewport(
        width=width,
        height=height,
        header_h=header_h,
        footer_h=footer_h,
        map_y0=map_y0,
        map_y1=map_y1,
        map_h=map_h,
        r_min=float(r0),
        r_max=float(r1),
        c_min=float(c0),
        c_max=float(c1),
        scale=scale,
        x_origin=x_origin,
        y_origin=y_origin,
        region_key=region,
        region_title=title,
    )


# ---------------------------------------------------------------------------
# Basemap, Hillshade, Hydrography & Faults
# ---------------------------------------------------------------------------

def _grid_to_map_array(
    arr: np.ndarray,
    vp: Viewport,
    *,
    interp: int = cv2.INTER_LINEAR,
    border_value: float = 0.0,
) -> np.ndarray:
    """Warp a (nrow, ncol) grid array onto the (map_h, width) canvas using exact affine transform."""
    m = np.array(
        [
            [vp.scale, 0.0, vp.x_origin],
            [0.0, vp.scale, vp.y_origin - vp.map_y0],
        ],
        dtype=np.float32,
    )
    return cv2.warpAffine(
        arr.astype(np.float32),
        m,
        (vp.width, vp.map_h),
        flags=interp,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=float(border_value),
    )


def _compute_hillshade(top_m: np.ndarray) -> np.ndarray:
    """Multi-directional 3DEP hillshade normalized to [0, 1]."""
    dy, dx = np.gradient(top_m.astype(np.float32), CELL_M, CELL_M)
    # Note: row increases South, so -dy is North gradient
    z_exag = 2.4
    sx = dx * z_exag
    sy = -dy * z_exag
    slope = np.arctan(np.hypot(sx, sy))
    aspect = np.arctan2(-sx, sy)

    def _shade(az_deg: float, alt_deg: float) -> np.ndarray:
        az = math.radians(az_deg)
        alt = math.radians(alt_deg)
        hs = (
            math.sin(alt) * np.cos(slope)
            + math.cos(alt) * np.sin(slope) * np.cos(az - aspect)
        )
        return np.clip(hs, 0.0, 1.0)

    # Blend classic NW 315° with subtle W 275° fill to sculpt Teton & GV ridges
    hs = 0.72 * _shade(315.0, 38.0) + 0.28 * _shade(265.0, 44.0)
    return hs.astype(np.float32)


def _smooth_polyline(pts: np.ndarray, passes: int = 2) -> np.ndarray:
    if len(pts) < 3:
        return pts
    out = pts.astype(np.float32)
    for _ in range(passes):
        nxt = out.copy()
        nxt[1:-1] = 0.25 * out[:-2] + 0.50 * out[1:-1] + 0.25 * out[2:]
        out = nxt
    return out


def _extract_river_polylines(gf: GridAndFlow, vp: Viewport) -> list[tuple[int, np.ndarray]]:
    """Build smooth canvas-space river polylines from grid_3d.npz riv_cells."""
    riv = gf.riv_cells
    lines: list[tuple[int, np.ndarray]] = []
    for gid in range(1, 8):
        sub = riv[riv[:, 2] == gid]
        if sub.shape[0] < 2:
            continue
        order = np.argsort(sub[:, 5])  # sort by chainage_frac
        sub = sub[order]
        xs, ys = vp.rc_to_map_xy(sub[:, 0], sub[:, 1])
        pts = np.column_stack([xs, ys])
        # Break segments if jump > 25 px (rare tributary discontinuity)
        diffs = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
        breaks = np.where(diffs > 22.0)[0] + 1
        for seg in np.split(pts, breaks):
            if len(seg) >= 2:
                lines.append((gid, _smooth_polyline(seg, passes=2)))
    return lines


def _load_fault_polylines(gf: GridAndFlow, vp: Viewport) -> list[np.ndarray]:
    """Load subtle regional faults from data/faults.geojson projected onto map canvas."""
    faults_path = DATA_DIR / "faults.geojson"
    if not faults_path.is_file():
        return []
    try:
        with faults_path.open("r", encoding="utf-8") as fh:
            gj = json.load(fh)
    except (OSError, json.JSONDecodeError):
        return []

    lat_max = float(gf.lat_grid[0, 0])
    lat_min = float(gf.lat_grid[-1, 0])
    lon_min = float(gf.lon_grid[0, 0])
    lon_max = float(gf.lon_grid[0, -1])
    nrow, ncol = gf.top_m.shape

    def _lonlat_to_map(coords: list[list[float]]) -> np.ndarray | None:
        arr = np.asarray(coords, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 2:
            return None
        lons = arr[:, 0]
        lats = arr[:, 1]
        if lons.max() < lon_min or lons.min() > lon_max or lats.max() < lat_min or lats.min() > lat_max:
            return None
        # Linear grid approx (accurate to <0.5 px over this small UTM zone)
        cols = (lons - lon_min) / (lon_max - lon_min) * (ncol - 1)
        rows = (lat_max - lats) / (lat_max - lat_min) * (nrow - 1)
        xs, ys = vp.rc_to_map_xy(rows, cols)
        return np.column_stack([xs, ys]).astype(np.int32)

    out: list[np.ndarray] = []
    for feat in gj.get("features", []):
        geom = feat.get("geometry") or {}
        gtype = geom.get("type")
        coords = geom.get("coordinates")
        if not coords:
            continue
        if gtype == "LineString":
            seg = _lonlat_to_map(coords)
            if seg is not None:
                out.append(seg)
        elif gtype == "MultiLineString":
            for part in coords:
                seg = _lonlat_to_map(part)
                if seg is not None:
                    out.append(seg)
    return out


def build_basemap(
    gf: GridAndFlow,
    vp: Viewport,
    *,
    sat_mask: np.ndarray | None,
    vadose_mask: np.ndarray | None,
    butte_active: np.ndarray,
    is_composite: bool = False,
    shallow_vadose_contour: np.ndarray | None = None,
) -> np.ndarray:
    """Render dark slate-charcoal 3DEP hillshade basemap with vadose, buttes, rivers, and faults."""
    hs_grid = _compute_hillshade(gf.top_m)
    hs_map = _grid_to_map_array(hs_grid, vp, interp=cv2.INTER_CUBIC, border_value=0.45)
    valid_grid = _grid_to_map_array(np.ones_like(gf.top_m), vp, interp=cv2.INTER_NEAREST, border_value=0.0) > 0.5
    active_map = _grid_to_map_array((gf.idomain[0] > 0).astype(np.float32), vp, interp=cv2.INTER_LINEAR, border_value=0.0) > 0.5
    butte_map = _grid_to_map_array(butte_active.astype(np.float32), vp, interp=cv2.INTER_LINEAR, border_value=0.0) > 0.45

    h, w = vp.map_h, vp.width
    canvas = np.zeros((h, w, 3), dtype=np.float32)
    canvas[:] = np.array([15.0, 21.0, 26.0], dtype=np.float32)  # #0f151a outer canvas

    # Subtle mountain relief outside active valley (Teton Range, Gros Ventre, Snow King)
    mtn_shade = np.clip((hs_map - 0.50) * 1.45, -0.55, 0.70)
    mtn_rgb = np.stack(
        [
            24.0 + 28.0 * mtn_shade,
            32.0 + 34.0 * mtn_shade,
            40.0 + 40.0 * mtn_shade,
        ],
        axis=-1,
    )
    canvas[valid_grid] = np.clip(mtn_rgb[valid_grid], 10.0, 72.0)

    if is_composite:
        # Composite: active basin in deep nocturnal navy-slate so 4 colors pop sharply
        basin_shade = np.clip((hs_map - 0.52) * 0.75, -0.35, 0.35)
        basin_rgb = np.stack(
            [
                16.0 + 16.0 * basin_shade,
                25.0 + 21.0 * basin_shade,
                34.0 + 26.0 * basin_shade,
            ],
            axis=-1,
        )
        canvas[active_map] = np.clip(basin_rgb[active_map], 10.0, 56.0)

        # Subtle outline of 25-ft vadose dry terrace boundary so readers see why amber stops
        if shallow_vadose_contour is not None:
            vad25 = _grid_to_map_array(shallow_vadose_contour.astype(np.float32), vp, interp=cv2.INTER_LINEAR) > 0.5
            vad25_u8 = vad25.astype(np.uint8) * 255
            edge = cv2.Canny(vad25_u8, 60, 150) > 0
            edge &= active_map & (~butte_map)
            canvas[edge] = canvas[edge] * 0.65 + np.array([140.0, 122.0, 82.0]) * 0.35
    else:
        assert sat_mask is not None and vadose_mask is not None
        sat_map = _grid_to_map_array(sat_mask.astype(np.float32), vp, interp=cv2.INTER_LINEAR, border_value=0.0) > 0.45
        vad_map = _grid_to_map_array(vadose_mask.astype(np.float32), vp, interp=cv2.INTER_LINEAR, border_value=0.0) > 0.45
        vad_only = vad_map & (~sat_map) & (~butte_map) & active_map

        # Active Saturated Groundwater: rich deep nocturnal blue-slate
        sat_shade = np.clip((hs_map - 0.52) * 0.70, -0.35, 0.35)
        sat_rgb = np.stack(
            [
                14.0 + 14.0 * sat_shade,
                24.0 + 20.0 * sat_shade,
                35.0 + 26.0 * sat_shade,
            ],
            axis=-1,
        )
        canvas[sat_map] = np.clip(sat_rgb[sat_map], 9.0, 55.0)

        # Unsaturated Vadose Gravel: warm muted slate-taupe + subtle diagonal micro-hatch
        vad_shade = np.clip((hs_map - 0.50) * 1.05, -0.45, 0.45)
        vad_rgb = np.stack(
            [
                47.0 + 22.0 * vad_shade,
                50.0 + 22.0 * vad_shade,
                55.0 + 22.0 * vad_shade,
            ],
            axis=-1,
        )
        yy, xx = np.indices((h, w))
        hatch = ((xx + yy) % 7 == 0) & vad_only
        canvas[vad_only] = np.clip(vad_rgb[vad_only], 30.0, 84.0)
        canvas[hatch] = np.clip(canvas[hatch] + np.array([11.0, 10.0, 8.0]), 0.0, 96.0)

        # Subtle shoreline contour between saturated aquifer and vadose gravel
        sat_u8 = (sat_map & active_map).astype(np.uint8) * 255
        sat_edge = (cv2.morphologyEx(sat_u8, cv2.MORPH_GRADIENT, np.ones((2, 2), np.uint8)) > 0) & vad_map
        canvas[sat_edge] = canvas[sat_edge] * 0.45 + np.array([118.0, 134.0, 148.0]) * 0.55

    # Bedrock Buttes (W/E Gros Ventre Butte, Blacktail Butte, Snow King): sculpted basalt-charcoal
    butte_shade = np.clip((hs_map - 0.48) * 1.9, -0.60, 0.75)
    butte_rgb = np.stack(
        [
            33.0 + 24.0 * butte_shade,
            29.0 + 21.0 * butte_shade,
            42.0 + 28.0 * butte_shade,
        ],
        axis=-1,
    )
    canvas[butte_map] = np.clip(butte_rgb[butte_map], 14.0, 74.0)
    butte_u8 = butte_map.astype(np.uint8) * 255
    butte_edge = cv2.morphologyEx(butte_u8, cv2.MORPH_GRADIENT, np.ones((2, 2), np.uint8)) > 0
    canvas[butte_edge] = canvas[butte_edge] * 0.35 + np.array([114.0, 102.0, 146.0]) * 0.65

    # Ultra-subtle geologic faults
    img_u8 = np.clip(canvas, 0, 255).astype(np.uint8)
    fault_layer = img_u8.copy()
    for seg in _load_fault_polylines(gf, vp):
        cv2.polylines(fault_layer, [seg], isClosed=False, color=(64, 76, 92), thickness=1, lineType=cv2.LINE_AA)
    img_u8 = cv2.addWeighted(img_u8, 0.84, fault_layer, 0.16, 0.0)

    # Crisp steel-blue hydrography (Snake River, Gros Ventre, Fish Creek, Flat Creek, Hoback)
    riv_glow = img_u8.copy()
    riv_core = img_u8.copy()
    for gid, pts in _extract_river_polylines(gf, vp):
        ipts = np.round(pts).astype(np.int32)
        if gid in (1, 2):  # Snake River
            cv2.polylines(riv_glow, [ipts], False, (24, 62, 86), thickness=5, lineType=cv2.LINE_AA)
            cv2.polylines(riv_core, [ipts], False, (64, 128, 166), thickness=2, lineType=cv2.LINE_AA)
        elif gid in (3, 7):  # Gros Ventre, Hoback
            cv2.polylines(riv_glow, [ipts], False, (22, 54, 76), thickness=3, lineType=cv2.LINE_AA)
            cv2.polylines(riv_core, [ipts], False, (56, 112, 146), thickness=2, lineType=cv2.LINE_AA)
        else:  # Fish Creek, Flat Creek
            cv2.polylines(riv_glow, [ipts], False, (22, 50, 70), thickness=3, lineType=cv2.LINE_AA)
            cv2.polylines(riv_core, [ipts], False, (52, 104, 136), thickness=1, lineType=cv2.LINE_AA)
    img_u8 = cv2.addWeighted(img_u8, 0.55, riv_glow, 0.45, 0.0)
    img_u8 = cv2.addWeighted(img_u8, 0.35, riv_core, 0.65, 0.0)

    # Smooth left/right feather into outer dark canvas when region=='all' has side margins
    if vp.region_key == "all":
        x_left = int(max(0, math.floor(vp.x_origin)))
        x_right = int(min(w, math.ceil(vp.x_origin + gf.top_m.shape[1] * vp.scale)))
        feather = 22
        bg = np.array([15, 21, 26], dtype=np.float32)
        f_img = img_u8.astype(np.float32)
        if x_left + feather < w:
            ramp = np.linspace(0.0, 1.0, feather, dtype=np.float32)[None, :, None]
            f_img[:, x_left : x_left + feather] = bg * (1.0 - ramp) + f_img[:, x_left : x_left + feather] * ramp
        if x_right - feather > 0:
            ramp = np.linspace(1.0, 0.0, feather, dtype=np.float32)[None, :, None]
            f_img[:, x_right - feather : x_right] = bg * (1.0 - ramp) + f_img[:, x_right - feather : x_right] * ramp
        img_u8 = np.clip(f_img, 0, 255).astype(np.uint8)

    return img_u8


# ---------------------------------------------------------------------------
# RK2 Wind-Vector Particle Simulator
# ---------------------------------------------------------------------------

def speed_to_rgb(speed: np.ndarray) -> np.ndarray:
    """Map physical pore speed (ft/d) to luminous colorblind-friendly RGB (N, 3)."""
    s = np.clip(speed, SPEED_STOPS_FT_D[0], SPEED_STOPS_FT_D[-1])
    out = np.empty((s.shape[0], 3), dtype=np.float32)
    for ch in range(3):
        out[:, ch] = np.interp(s, SPEED_STOPS_FT_D, SPEED_STOPS_RGB[:, ch])
    return out


class StreamlineEnsemble:
    """Vectorized RK2 streamline particle ensemble over a 2D depth velocity slice."""

    def __init__(
        self,
        df: DepthField,
        vp: Viewport,
        *,
        n_particles: int = 2600,
        seed: int = 42,
        fixed_rgb: tuple[int, int, int] | None = None,
        core_rgb: tuple[int, int, int] | None = None,
        trail_decay: float = 0.91,
        line_thickness: int = 2,
    ) -> None:
        self.df = df
        self.vp = vp
        self.n = n_particles
        self.rng = np.random.default_rng(seed)
        self.fixed_rgb = fixed_rgb
        self.core_rgb = core_rgb
        self.trail_decay = trail_decay
        self.line_thickness = line_thickness

        self.nrow, self.ncol = df.vx_ft_d.shape
        # Restrict spawn candidates to visible viewport saturated cells with non-trivial flow
        r0 = max(0, int(math.floor(vp.r_min)) - 2)
        r1 = min(self.nrow, int(math.ceil(vp.r_max)) + 2)
        c0 = max(0, int(math.floor(vp.c_min)) - 2)
        c1 = min(self.ncol, int(math.ceil(vp.c_max)) + 2)
        vis_mask = np.zeros_like(df.sat_mask)
        vis_mask[r0:r1, c0:c1] = True
        spawn_mask = df.sat_mask & vis_mask & (df.speed_ft_d >= 0.08)

        sr, sc = np.where(spawn_mask)
        if sr.size == 0:
            sr, sc = np.where(df.sat_mask)
        self.spawn_r = sr.astype(np.float32)
        self.spawn_c = sc.astype(np.float32)

        # Gentle speed weighting so fast corridors look vibrant while slow deep zones still stay well-populated
        sp_vals = df.speed_ft_d[sr, sc]
        weights = np.power(np.clip(sp_vals, 0.25, 45.0), 0.35).astype(np.float64)
        self.spawn_cdf = np.cumsum(weights)
        self.spawn_cdf /= self.spawn_cdf[-1]

        self.r = np.empty(self.n, dtype=np.float32)
        self.c = np.empty(self.n, dtype=np.float32)
        self.age = np.empty(self.n, dtype=np.int32)
        self.max_age = np.empty(self.n, dtype=np.int32)
        self._respawn(np.arange(self.n), stagger_age=True)

        self.trail = np.zeros((vp.map_h, vp.width, 3), dtype=np.float32)

    def _respawn(self, idx: np.ndarray, *, stagger_age: bool = False) -> None:
        k = idx.size
        if k == 0 or self.spawn_r.size == 0:
            return
        u = self.rng.random(k)
        pick = np.searchsorted(self.spawn_cdf, u, side="right")
        pick = np.clip(pick, 0, self.spawn_r.size - 1)
        self.r[idx] = self.spawn_r[pick] + self.rng.uniform(-0.45, 0.45, size=k).astype(np.float32)
        self.c[idx] = self.spawn_c[pick] + self.rng.uniform(-0.45, 0.45, size=k).astype(np.float32)
        self.max_age[idx] = self.rng.integers(42, 92, size=k, dtype=np.int32)
        if stagger_age:
            self.age[idx] = self.rng.integers(0, 42, size=k, dtype=np.int32)
        else:
            self.age[idx] = 0

    def _sample_vel(self, r: np.ndarray, c: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Bilinear sample (vx, vy, valid_mask) in grid coordinates."""
        r_cl = np.clip(r, 0.0, self.nrow - 1.001)
        c_cl = np.clip(c, 0.0, self.ncol - 1.001)
        r0 = r_cl.astype(np.int32)
        c0 = c_cl.astype(np.int32)
        r1 = np.minimum(r0 + 1, self.nrow - 1)
        c1 = np.minimum(c0 + 1, self.ncol - 1)
        fr = r_cl - r0
        fc = c_cl - c0

        w00 = (1.0 - fr) * (1.0 - fc)
        w01 = (1.0 - fr) * fc
        w10 = fr * (1.0 - fc)
        w11 = fr * fc

        vx = (
            w00 * self.df.vx_ft_d[r0, c0]
            + w01 * self.df.vx_ft_d[r0, c1]
            + w10 * self.df.vx_ft_d[r1, c0]
            + w11 * self.df.vx_ft_d[r1, c1]
        )
        vy = (
            w00 * self.df.vy_ft_d[r0, c0]
            + w01 * self.df.vy_ft_d[r0, c1]
            + w10 * self.df.vy_ft_d[r1, c0]
            + w11 * self.df.vy_ft_d[r1, c1]
        )
        rr_n = np.clip(np.rint(r_cl).astype(np.int32), 0, self.nrow - 1)
        cc_n = np.clip(np.rint(c_cl).astype(np.int32), 0, self.ncol - 1)
        valid = self.df.sat_mask[rr_n, cc_n]
        return vx, vy, valid

    @staticmethod
    def _visual_step(vx: np.ndarray, vy: np.ndarray, scale_cells_ref: float = 0.72) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Convert (vx_East, vy_North) ft/d into smooth visual (dcol, drow) per frame.

        CRITICAL SIGN CONVENTION:
          +vx is East (+col -> right on map)
          +vy is North (-row -> up on map), so drow = -vy!
        """
        spd = np.hypot(vx, vy)
        # Preserve EXACT flow direction while compressing dynamic range so 1 ft/d creeps visibly
        # and 38 ft/d races dramatically without teleporting across bends.
        step_mag = np.where(
            spd > 0.04,
            np.clip(0.11 + scale_cells_ref * np.power(spd / 22.0, 0.65), 0.08, 1.45),
            0.0,
        )
        inv = np.where(spd > 1e-6, step_mag / np.maximum(spd, 1e-6), 0.0)
        dcol = vx * inv       # +East -> +col
        drow = -vy * inv      # +North -> -row (South flow moves DOWNWARD!)
        return dcol, drow, spd

    def step_frame(self, *, draw: bool = True) -> np.ndarray:
        """Advance particles one frame (2 RK2 substeps) and update fading trail canvas."""
        self.trail *= self.trail_decay
        step_img = np.zeros((self.vp.map_h, self.vp.width, 3), dtype=np.uint8) if draw else None
        core_img = np.zeros((self.vp.map_h, self.vp.width, 3), dtype=np.uint8) if draw else None

        substeps = 2
        dt_sub = 1.0 / substeps
        h_map, w_map = self.vp.map_h, self.vp.width

        for _ in range(substeps):
            r_prev = self.r.copy()
            c_prev = self.c.copy()

            vx1, vy1, ok1 = self._sample_vel(r_prev, c_prev)
            dc1, dr1, spd1 = self._visual_step(vx1, vy1)

            # RK2 midpoint
            r_mid = r_prev + 0.5 * dt_sub * dr1
            c_mid = c_prev + 0.5 * dt_sub * dc1
            vx2, vy2, ok2 = self._sample_vel(r_mid, c_mid)
            dc2, dr2, spd2 = self._visual_step(vx2, vy2)

            r_new = r_prev + dt_sub * dr2
            c_new = c_prev + dt_sub * dc2

            in_bounds = (
                (r_new >= 0.0)
                & (r_new < self.nrow - 1.0)
                & (c_new >= 0.0)
                & (c_new < self.ncol - 1.0)
            )
            alive = ok1 & ok2 & in_bounds & (spd2 > 0.05) & (self.age < self.max_age)

            if draw and step_img is not None and core_img is not None:
                # Fade particle brightness smoothly at birth & death
                life_frac = self.age.astype(np.float32) / np.maximum(self.max_age.astype(np.float32), 1.0)
                fade = np.minimum(life_frac * 5.0, 1.0) * np.minimum((1.0 - life_frac) * 4.5, 1.0)

                x0, y0 = self.vp.rc_to_map_xy(r_prev, c_prev)
                x1, y1 = self.vp.rc_to_map_xy(r_new, c_new)

                vis = (
                    alive
                    & (fade > 0.04)
                    & (x0 >= -4) & (x0 < w_map + 4)
                    & (y0 >= -4) & (y0 < h_map + 4)
                    & (x1 >= -4) & (x1 < w_map + 4)
                    & (y1 >= -4) & (y1 < h_map + 4)
                )
                idxs = np.where(vis)[0]
                if idxs.size > 0:
                    if self.fixed_rgb is not None:
                        base_c = np.array(self.fixed_rgb, dtype=np.float32)
                        core_c = np.array(self.core_rgb or self.fixed_rgb, dtype=np.float32)
                        # Speed modulates brightness slightly so fast corridors gleam brighter
                        sp_gain = np.clip(0.55 + 0.55 * np.power(spd2[idxs] / 18.0, 0.45), 0.52, 1.15)
                        f_vals = fade[idxs] * sp_gain
                        for i_loc, idx in enumerate(idxs):
                            fv = float(min(f_vals[i_loc], 1.0))
                            col_b = (int(base_c[0] * fv), int(base_c[1] * fv), int(base_c[2] * fv))
                            col_k = (int(core_c[0] * fv), int(core_c[1] * fv), int(core_c[2] * fv))
                            p0 = (int(round(float(x0[idx]))), int(round(float(y0[idx]))))
                            p1 = (int(round(float(x1[idx]))), int(round(float(y1[idx]))))
                            cv2.line(step_img, p0, p1, col_b, thickness=self.line_thickness, lineType=cv2.LINE_AA)
                            cv2.line(core_img, p0, p1, col_k, thickness=1, lineType=cv2.LINE_AA)
                    else:
                        rgbs = speed_to_rgb(spd2[idxs])
                        f_vals = fade[idxs]
                        for i_loc, idx in enumerate(idxs):
                            fv = float(f_vals[i_loc])
                            rgb = rgbs[i_loc] * fv
                            col_b = (int(rgb[0]), int(rgb[1]), int(rgb[2]))
                            col_k = (
                                int(min(255.0, rgb[0] * 1.15 + 22.0 * fv)),
                                int(min(255.0, rgb[1] * 1.15 + 22.0 * fv)),
                                int(min(255.0, rgb[2] * 1.15 + 22.0 * fv)),
                            )
                            p0 = (int(round(float(x0[idx]))), int(round(float(y0[idx]))))
                            p1 = (int(round(float(x1[idx]))), int(round(float(y1[idx]))))
                            cv2.line(step_img, p0, p1, col_b, thickness=self.line_thickness, lineType=cv2.LINE_AA)
                            cv2.line(core_img, p0, p1, col_k, thickness=1, lineType=cv2.LINE_AA)

            self.r = r_new
            self.c = c_new
            dead = np.where(~alive)[0]
            if dead.size > 0:
                self._respawn(dead, stagger_age=False)

        self.age += 1

        if draw and step_img is not None and core_img is not None:
            bloom = cv2.GaussianBlur(step_img.astype(np.float32), (0, 0), sigmaX=1.35)
            fresh = np.clip(core_img.astype(np.float32) * 0.92 + bloom * 0.55, 0.0, 255.0)
            self.trail = np.maximum(self.trail, fresh)

        return self.trail


def composite_trails_over_basemap(basemap_u8: np.ndarray, trail_f32: np.ndarray) -> np.ndarray:
    """Screen-style luminous blend of neon streamlines onto dark slate basemap."""
    base = basemap_u8.astype(np.float32) / 255.0
    glow = np.clip(trail_f32, 0.0, 255.0) / 255.0
    # Screen blend preserves deep basemap detail while making bright cores pop cleanly
    out = 1.0 - (1.0 - base) * (1.0 - glow * 0.96)
    return np.clip(out * 255.0, 0.0, 255.0).astype(np.uint8)


# ---------------------------------------------------------------------------
# Cartographic HUD: Header, Footer, Labels, Scale Bar, North Arrow & Callouts
# ---------------------------------------------------------------------------

def _draw_text_halo(
    draw: ImageDraw.ImageDraw,
    pos: tuple[float, float],
    text: str,
    font: ImageFont.ImageFont,
    fill: tuple[int, int, int, int],
    halo: tuple[int, int, int, int] = (10, 15, 20, 235),
    anchor: str = "lm",
    stroke_width: int = 3,
) -> None:
    draw.text(
        pos,
        text,
        font=font,
        fill=fill,
        anchor=anchor,
        stroke_width=stroke_width,
        stroke_fill=halo,
    )


def _draw_scale_and_north(draw: ImageDraw.ImageDraw, vp: Viewport, gf: GridAndFlow) -> None:
    """Draw subtle 5-mile scale bar and clean compass N-arrow in lower-left margin."""
    f_micro = _load_font(FONT_MONO, 13)
    f_n = _load_font(FONT_SANS_BOLD, 15)

    # Choose clean scale bar distance (5 mi for full valley, 2 mi for regional zoom)
    miles = 5 if vp.region_key == "all" else 2
    bar_px = (miles * M_PER_MILE / CELL_M) * vp.scale

    bx0 = 32
    by0 = vp.map_y1 - 26
    draw.line([(bx0, by0), (bx0 + bar_px, by0)], fill=(192, 206, 218, 220), width=2)
    draw.line([(bx0, by0 - 5), (bx0, by0 + 4)], fill=(192, 206, 218, 220), width=2)
    draw.line([(bx0 + bar_px, by0 - 5), (bx0 + bar_px, by0 + 4)], fill=(192, 206, 218, 220), width=2)
    _draw_text_halo(draw, (bx0 + bar_px * 0.5, by0 - 13), f"{miles} mi", f_micro, (208, 220, 232, 230), anchor="mm", stroke_width=2)

    # North arrow above scale bar
    nx = bx0 + 14
    ny = by0 - 54
    draw.polygon([(nx, ny - 14), (nx - 6, ny + 4), (nx, ny), (nx + 6, ny + 4)], fill=(208, 220, 232, 225))
    _draw_text_halo(draw, (nx, ny - 23), "N", f_n, (226, 234, 242, 240), anchor="mm", stroke_width=2)

    # Subtle lat/lon edge ticks for 'all' view
    if vp.region_key == "all":
        f_tick = _load_font(FONT_MONO, 11)
        for tlat in (43.65, 43.55, 43.45, 43.35):
            r = int(np.argmin(np.abs(gf.lat_grid[:, 175] - tlat)))
            _, y = vp.rc_to_xy(r, 0)
            if vp.map_y0 + 18 < y < vp.map_y1 - 18:
                draw.line([(8, y), (16, y)], fill=(104, 120, 136, 140), width=1)
                draw.text((20, y), f"{tlat:.2f}°N", font=f_tick, fill=(118, 134, 150, 165), anchor="lm")


def build_static_overlay(
    gf: GridAndFlow,
    vp: Viewport,
    *,
    df: DepthField | None = None,
    all_fields: list[DepthField] | None = None,
    is_composite: bool = False,
) -> np.ndarray:
    """Pre-render crisp RGBA overlay (header, footer, legend, labels, callouts) composited over every frame."""
    overlay = Image.new("RGBA", (vp.width, vp.height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    # Header & Footer solid dark slate chrome
    draw.rectangle([(0, 0), (vp.width, vp.header_h)], fill=(13, 19, 24, 255))
    draw.line([(0, vp.header_h - 1), (vp.width, vp.header_h - 1)], fill=(44, 58, 72, 255), width=1)

    draw.rectangle([(0, vp.map_y1), (vp.width, vp.height)], fill=(13, 19, 24, 255))
    draw.line([(0, vp.map_y1), (vp.width, vp.map_y1)], fill=(44, 58, 72, 255), width=1)

    # Fonts
    f_kicker = _load_font(FONT_MONO_BOLD, 14)
    f_title = _load_font(FONT_SANS_BOLD, 30)
    f_sub = _load_font(FONT_SANS_REG, 17)
    f_stat_val = _load_font(FONT_MONO_BOLD, 21)
    f_stat_lbl = _load_font(FONT_SANS_REG, 12)
    f_town = _load_font(FONT_SANS_BOLD, 16)
    f_town_maj = _load_font(FONT_SANS_BOLD, 18)
    f_butte = _load_font(FONT_SANS_ITALIC, 13)
    f_leg_title = _load_font(FONT_MONO_BOLD, 13)
    f_leg = _load_font(FONT_SANS_REG, 14)
    f_leg_mono = _load_font(FONT_MONO, 13)

    season_lbl = SEASON_LABELS.get(gf.season, gf.season.upper())

    # ------------------------------------------------------------------
    # HEADER BANNER
    # ------------------------------------------------------------------
    if is_composite:
        assert all_fields is not None
        depths_str = " · ".join(f"{int(round(f.depth_ft))} ft" for f in all_fields)
        draw.text((30, 18), f"JACKSON HOLE 3D GROUNDWATER FLOW  ·  {gf.year} {season_lbl.upper()}", font=f_kicker, fill=(134, 176, 206, 255))
        draw.text((30, 40), "Multi-Depth Velocity & Shear Composite", font=f_title, fill=(241, 246, 250, 255))
        draw.text((30, 82), f"Simultaneous pore-velocity streamlines at {depths_str} below ground surface", font=f_sub, fill=(168, 184, 198, 255))

        # Top-right key contrast stat pill
        max_shear = max(f.metrics.get("shear_gt15_pct", 0.0) for f in all_fields)
        rx = vp.width - 30
        draw.text((rx, 36), f"{max_shear:.1f}%", font=f_stat_val, fill=(244, 114, 182, 255), anchor="rt")
        draw.text((rx, 62), "320 ft cells >15° shear", font=f_stat_lbl, fill=(154, 170, 184, 255), anchor="rt")
        draw.text((rx, 78), "relative to 95 ft aquifer", font=f_stat_lbl, fill=(122, 138, 152, 255), anchor="rt")
    else:
        assert df is not None
        m = df.metrics
        d_int = m["depth_ft"]
        draw.text(
            (30, 17),
            f"JACKSON HOLE 3D GROUNDWATER FLOW  ·  {gf.year} {season_lbl.upper()}  ·  {m['dominant_layer']} DOMINANT",
            font=f_kicker,
            fill=(134, 176, 206, 255),
        )
        draw.text((30, 39), f"{d_int} ft below surface", font=f_title, fill=(241, 246, 250, 255))
        draw.text((30, 81), m["role"], font=f_sub, fill=(168, 184, 198, 255))

        # Right-aligned tabular KPI metrics (Sat alluvial %, Median / p90 speed)
        col2_x = vp.width - 30
        col1_x = vp.width - 215
        draw.text((col1_x, 34), f"{m['sat_pct']:.1f}%", font=f_stat_val, fill=(56, 189, 248, 255), anchor="rt")
        draw.text((col1_x, 60), "SATURATED ALLUVIAL", font=f_stat_lbl, fill=(156, 172, 186, 255), anchor="rt")
        draw.text((col1_x, 76), f"{m['vadose_pct']:.1f}% vadose gravel", font=f_stat_lbl, fill=(128, 142, 154, 255), anchor="rt")

        draw.text((col2_x, 34), f"{m['p50_ft_d']:.1f} / {m['p90_ft_d']:.1f}", font=f_stat_val, fill=(250, 204, 21, 255), anchor="rt")
        draw.text((col2_x, 60), "MEDIAN / P90 (FT/D)", font=f_stat_lbl, fill=(156, 172, 186, 255), anchor="rt")
        draw.text((col2_x, 76), f"p99 {m['p99_ft_d']:.1f} ft/d pore vel.", font=f_stat_lbl, fill=(128, 142, 154, 255), anchor="rt")

    # ------------------------------------------------------------------
    # MAP TOWN & LANDMARK LABELS
    # ------------------------------------------------------------------
    for lm in LANDMARKS:
        r, c = _nearest_cell(gf.lat_grid, gf.lon_grid, lm["lat"], lm["lon"])
        x, y = vp.rc_to_xy(r, c)
        if not (24 < x < vp.width - 24 and vp.map_y0 + 18 < y < vp.map_y1 - 18):
            continue
        kind = lm["kind"]
        if kind == "airport":
            # Crisp diamond marker for JAC Airport
            s = 5.5
            draw.polygon([(x, y - s), (x + s, y), (x, y + s), (x - s, y)], fill=(248, 250, 252, 240), outline=(14, 20, 26, 255))
            tx = x + 11 if lm["align"] == "right" else x - 11
            anchor = "lm" if lm["align"] == "right" else "rm"
            _draw_text_halo(draw, (tx, y - 1), lm["name"], f_town, (238, 244, 248, 245), anchor=anchor, stroke_width=3)
        else:
            rad = 4.2 if kind == "town_major" else 3.3
            draw.ellipse([(x - rad, y - rad), (x + rad, y + rad)], fill=(244, 248, 252, 245), outline=(12, 18, 24, 255), width=2)
            tx = x + 10 if lm["align"] == "right" else x - 10
            anchor = "lm" if lm["align"] == "right" else "rm"
            f_use = f_town_maj if kind == "town_major" else f_town
            _draw_text_halo(draw, (tx, y - 1), lm["name"], f_use, (242, 247, 251, 250), anchor=anchor, stroke_width=3)

    # Subtle italic bedrock label on West Gros Ventre Butte (clear of Jackson & Wilson)
    wbr, wbc = _nearest_cell(gf.lat_grid, gf.lon_grid, 43.5145, -110.7995)
    wbx, wby = vp.rc_to_xy(wbr, wbc)
    if 60 < wbx < vp.width - 60 and vp.map_y0 + 30 < wby < vp.map_y1 - 30:
        _draw_text_halo(draw, (wbx, wby - 12), "W. Gros Ventre", f_butte, (186, 174, 214, 235), anchor="mm", stroke_width=3)
        _draw_text_halo(draw, (wbx, wby + 3), "Butte (bedrock)", f_butte, (166, 154, 196, 225), anchor="mm", stroke_width=3)

    # Subtle river name labels (Snake River & Fish Creek) in clear gaps
    if vp.region_key == "all":
        f_riv = _load_font(FONT_SANS_ITALIC, 12)
        sr_r, sr_c = _nearest_cell(gf.lat_grid, gf.lon_grid, 43.400, -110.808)
        sx, sy = vp.rc_to_xy(sr_r, sr_c)
        _draw_text_halo(draw, (sx - 12, sy), "Snake River", f_riv, (124, 184, 218, 215), anchor="rm", stroke_width=2)

        fc_r, fc_c = _nearest_cell(gf.lat_grid, gf.lon_grid, 43.535, -110.858)
        fx, fy = vp.rc_to_xy(fc_r, fc_c)
        _draw_text_halo(draw, (fx - 10, fy), "Fish Cr.", f_riv, (118, 174, 206, 205), anchor="rm", stroke_width=2)

    _draw_scale_and_north(draw, vp, gf)

    # ------------------------------------------------------------------
    # COMPOSITE SHEAR CALLOUTS (placed cleanly over inactive mountain flanks)
    # ------------------------------------------------------------------
    if is_composite and vp.region_key == "all" and all_fields is not None:
        f_call_t = _load_font(FONT_SANS_BOLD, 14)
        f_call_b = _load_font(FONT_SANS_REG, 13)

        # Pull real measured JAC speeds at 95 ft and 165 ft if available
        f95 = next((f for f in all_fields if abs(f.depth_ft - 95.0) < 1.0), None)
        f165 = next((f for f in all_fields if abs(f.depth_ft - 165.0) < 1.0), None)
        jac95 = f95.metrics["jac_airport"]["speed_ft_d"] if f95 else 37.9
        jac165 = f165.metrics["jac_airport"]["speed_ft_d"] if f165 else 0.6

        # Target anchors
        jac_r, jac_c = _nearest_cell(gf.lat_grid, gf.lon_grid, 43.6020, -110.7375)
        jac_xy = vp.rc_to_xy(jac_r, jac_c)
        butte_r, butte_c = _nearest_cell(gf.lat_grid, gf.lon_grid, 43.5050, -110.8050)
        butte_xy = vp.rc_to_xy(butte_r, butte_c)
        shear_r, shear_c = _nearest_cell(gf.lat_grid, gf.lon_grid, 43.4650, -110.7780)
        shear_xy = vp.rc_to_xy(shear_r, shear_c)

        callouts = [
            {
                "box": (688, 354, 1046, 424),
                "anchor": (688, 378),
                "target": (jac_xy[0] + 106, jac_xy[1] + 2),
                "accent": (56, 189, 248, 240),
                "title": "JAC Outwash Terrace",
                "line1": f"Dry at 25 ft · 95 to 165 ft: {jac95:.0f} to {jac165:.1f} ft/d",
                "line2": "High-K Pinedale gravel over tight strata",
            },
            {
                "box": (24, 432, 276, 502),
                "anchor": (276, 482),
                "target": (butte_xy[0] - 10, butte_xy[1] - 8),
                "accent": (168, 148, 224, 240),
                "title": "W. Gros Ventre Butte Split",
                "line1": "Impermeable bedrock core splits",
                "line2": "95-320 ft streams east & west",
            },
            {
                "box": (688, 766, 1046, 836),
                "anchor": (688, 790),
                "target": (shear_xy[0] + 12, shear_xy[1] + 4),
                "accent": (244, 114, 182, 240),
                "title": "Wilson / Flat Creek Deep Shear",
                "line1": "320 ft basin fill diverges >15° from 95 ft",
                "line2": "Deep flow slows 5-10x vs shallow gravel",
            },
        ]
        for co in callouts:
            bx0, by0, bx1, by1 = co["box"]
            ax, ay = co["anchor"]
            tx, ty = co["target"]
            draw.line([(ax, ay), (tx, ty)], fill=co["accent"], width=2)
            draw.ellipse([(tx - 3.5, ty - 3.5), (tx + 3.5, ty + 3.5)], fill=co["accent"])
            draw.rounded_rectangle([(bx0, by0), (bx1, by1)], radius=5, fill=(13, 19, 25, 222), outline=(66, 84, 100, 210), width=1)
            draw.rectangle([(bx0, by0 + 6), (bx0 + 4, by1 - 6)], fill=co["accent"])
            draw.text((bx0 + 13, by0 + 11), co["title"], font=f_call_t, fill=(242, 247, 251, 255))
            draw.text((bx0 + 13, by0 + 31), co["line1"], font=f_call_b, fill=(196, 210, 222, 245))
            draw.text((bx0 + 13, by0 + 48), co["line2"], font=f_call_b, fill=(154, 170, 184, 235))

    # ------------------------------------------------------------------
    # FOOTER LEGEND BAR
    # ------------------------------------------------------------------
    fy = vp.map_y1 + 14
    if is_composite:
        assert all_fields is not None
        draw.text((30, fy), "DEPTH HORIZONS (SIMULTANEOUS COLOR-CODED STREAMLINES)", font=f_leg_title, fill=(142, 162, 180, 255))
        n_d = len(all_fields)
        col_w = (vp.width - 60) / max(n_d, 1)
        for i, f_item in enumerate(all_fields):
            pal = COMPOSITE_PALETTE[i % len(COMPOSITE_PALETTE)]
            lx = 30 + i * col_w
            ly = fy + 26
            draw.rounded_rectangle([(lx, ly + 2), (lx + 24, ly + 12)], radius=3, fill=pal["rgb"] + (255,))
            m = f_item.metrics
            draw.text((lx + 32, ly), f"{m['depth_ft']} ft  ({m['dominant_layer']})", font=f_town, fill=(238, 244, 248, 255))
            draw.text((lx + 32, ly + 22), f"p50 {m['p50_ft_d']:.1f} ft/d · sat {m['sat_pct']:.0f}%", font=f_leg_mono, fill=(156, 172, 186, 255))

        draw.text(
            (30, vp.height - 20),
            "Model: 6-layer 100 m GPU MODFLOW-parity 3D flow · Strict vadose mask (z <= h_l1) · East=+qx, North=+qy",
            font=_load_font(FONT_MONO, 11),
            fill=(108, 124, 138, 255),
        )
    else:
        # Left side: Continuous speed colorbar
        cb_x0 = 30
        cb_y0 = fy + 24
        cb_w = 430
        cb_h = 15
        draw.text((cb_x0, fy), "PORE VELOCITY (FT / DAY)", font=f_leg_title, fill=(148, 166, 182, 255))
        sample_spds = np.linspace(0.0, 40.0, cb_w, dtype=np.float32)
        cb_rgbs = speed_to_rgb(sample_spds).astype(np.uint8)
        for ix in range(cb_w):
            c_rgb = (int(cb_rgbs[ix, 0]), int(cb_rgbs[ix, 1]), int(cb_rgbs[ix, 2]), 255)
            draw.line([(cb_x0 + ix, cb_y0), (cb_x0 + ix, cb_y0 + cb_h)], fill=c_rgb, width=1)
        draw.rectangle([(cb_x0, cb_y0), (cb_x0 + cb_w, cb_y0 + cb_h)], outline=(78, 96, 112, 255), width=1)

        for val, lbl in [(0.0, "0"), (2.0, "2"), (8.0, "8"), (18.0, "18"), (35.0, "35+")]:
            tx = cb_x0 + (val / 40.0) * cb_w
            draw.line([(tx, cb_y0 + cb_h), (tx, cb_y0 + cb_h + 4)], fill=(152, 168, 182, 255), width=1)
            draw.text((tx, cb_y0 + cb_h + 8), lbl, font=f_leg_mono, fill=(196, 210, 222, 255), anchor="mt")

        # Right side: Hydrogeologic map key (Saturated / Vadose / Bedrock Buttes / Rivers)
        kx = 510
        draw.text((kx, fy), "SUBSURFACE STATE AT DEPTH", font=f_leg_title, fill=(148, 166, 182, 255))
        items = [
            ((18, 30, 44, 255), (56, 140, 180, 255), "Saturated Groundwater"),
            ((54, 57, 62, 255), (120, 134, 146, 255), "Unsaturated Vadose Gravel"),
            ((38, 33, 48, 255), (118, 106, 148, 255), "Bedrock Buttes (Low-K)"),
            ((56, 120, 158, 255), (82, 154, 194, 255), "Rivers & Creeks"),
        ]
        for idx, (fill_c, out_c, label) in enumerate(items):
            col_i = idx % 2
            row_i = idx // 2
            ix = kx + col_i * 272
            iy = fy + 24 + row_i * 25
            if idx == 3:
                draw.line([(ix, iy + 7), (ix + 18, iy + 7)], fill=fill_c, width=3)
            else:
                draw.rectangle([(ix, iy + 1), (ix + 18, iy + 14)], fill=fill_c, outline=out_c, width=1)
            draw.text((ix + 26, iy + 7), label, font=f_leg, fill=(208, 220, 232, 255), anchor="lm")

        draw.text(
            (30, vp.height - 19),
            "Model: 6-layer 100 m GPU MODFLOW-parity 3D flow · Strict vadose mask (z <= h_l1) · 3DEP hillshade",
            font=_load_font(FONT_MONO, 11),
            fill=(104, 120, 134, 255),
        )

    return np.array(overlay, dtype=np.uint8)


def alpha_composite_overlay(frame_rgb: np.ndarray, overlay_rgba: np.ndarray) -> np.ndarray:
    """Fast vectorized RGBA overlay compositing onto RGB uint8 frame."""
    alpha = overlay_rgba[:, :, 3:4].astype(np.float32) * (1.0 / 255.0)
    ov_rgb = overlay_rgba[:, :, :3].astype(np.float32)
    out = frame_rgb.astype(np.float32) * (1.0 - alpha) + ov_rgb * alpha
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


# ---------------------------------------------------------------------------
# Animation Rendering & Encoding (MP4 + 2-Pass GIF + PNG)
# ---------------------------------------------------------------------------

def _ffmpeg_encode_mp4(
    frames_iter,
    mp4_path: Path,
    width: int,
    height: int,
    fps: int,
    *,
    prefer_nvenc: bool = True,
) -> str:
    """Encode raw RGB frames directly to H.264 MP4 via ffmpeg."""
    encoders = (
        [("h264_nvenc", ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "21"]), ("libx264", ["-c:v", "libx264", "-preset", "medium", "-crf", "19"])]
        if prefer_nvenc
        else [("libx264", ["-c:v", "libx264", "-preset", "medium", "-crf", "19"])]
    )

    # Materialize frames once in RAM if fallback needed (for 240 frames @ 1080x1350 ~1 GB -> better: test nvenc once!)
    chosen_name, chosen_args = encoders[-1]
    if prefer_nvenc:
        probe = subprocess.run(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", "color=c=black:s=160x160:d=0.1",
                "-c:v", "h264_nvenc", "-pix_fmt", "yuv420p", "-f", "null", "-",
            ],
            capture_output=True,
            check=False,
        )
        if probe.returncode == 0:
            chosen_name, chosen_args = encoders[0]

    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel", "error",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{width}x{height}",
        "-r", str(fps),
        "-i", "-",
        *chosen_args,
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(mp4_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for frame in frames_iter:
            proc.stdin.write(frame.tobytes())
    finally:
        proc.stdin.close()
        rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg MP4 encoding failed with code {rc} using {chosen_name}")
    return chosen_name


def _mp4_to_gif(mp4_path: Path, gif_path: Path, *, max_bytes: int = 8 * 1024 * 1024) -> None:
    """Two-pass palettegen/paletteuse GIF conversion keeping crisp motion under max_bytes."""
    attempts = [
        (12, 540, 224),
        (10, 480, 192),
        (9, 432, 160),
    ]
    with tempfile.TemporaryDirectory() as tmpdir:
        palette = Path(tmpdir) / "palette.png"
        for gif_fps, gif_w, max_colors in attempts:
            vf_base = f"fps={gif_fps},scale={gif_w}:-1:flags=lanczos"
            subprocess.run(
                [
                    "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-i", str(mp4_path),
                    "-vf", f"{vf_base},palettegen=max_colors={max_colors}:stats_mode=diff",
                    str(palette),
                ],
                check=True,
            )
            subprocess.run(
                [
                    "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-i", str(mp4_path),
                    "-i", str(palette),
                    "-lavfi", f"{vf_base}[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=3:diff_mode=rectangle",
                    "-loop", "0",
                    str(gif_path),
                ],
                check=True,
            )
            if gif_path.stat().st_size <= max_bytes:
                return


def render_single_depth(
    gf: GridAndFlow,
    df: DepthField,
    vp: Viewport,
    out_dir: Path,
    *,
    fps: int,
    duration: float,
    n_particles: int = 2600,
) -> dict[str, Any]:
    """Render MP4 + GIF + PNG for a single depth slice."""
    slug = df.metrics["slug"]
    stem = f"flow_{slug}_{vp.region_key}_{gf.season}"
    mp4_path = out_dir / f"{stem}.mp4"
    gif_path = out_dir / f"{stem}.gif"
    png_path = out_dir / f"{stem}.png"

    basemap = build_basemap(
        gf,
        vp,
        sat_mask=df.sat_mask,
        vadose_mask=df.vadose_mask,
        butte_active=df.butte_active,
        is_composite=False,
    )
    overlay_rgba = build_static_overlay(gf, vp, df=df, is_composite=False)

    ensemble = StreamlineEnsemble(
        df,
        vp,
        n_particles=n_particles,
        seed=1000 + int(round(df.depth_ft)),
        trail_decay=0.91,
        line_thickness=2,
    )

    n_frames = max(24, int(round(fps * duration)))
    warmup = 72
    blend_len = min(18, n_frames // 5)
    still_idx = n_frames // 2

    # Warm up particle trails to steady state
    for _ in range(warmup):
        ensemble.step_frame(draw=True)

    # Pre-capture first blend_len trail states for seamless loop cross-fade
    head_trails: list[np.ndarray] = []

    def _compose_full(trail_f32: np.ndarray) -> np.ndarray:
        full = np.empty((vp.height, vp.width, 3), dtype=np.uint8)
        full[: vp.map_y0] = 13
        full[vp.map_y1 :] = 13
        full[vp.map_y0 : vp.map_y1] = composite_trails_over_basemap(basemap, trail_f32)
        return alpha_composite_overlay(full, overlay_rgba)

    def _frame_gen():
        for i in range(n_frames):
            tr = ensemble.step_frame(draw=True)
            if i < blend_len:
                head_trails.append(tr.copy())
                out_tr = tr
            elif i >= n_frames - blend_len:
                bi = i - (n_frames - blend_len)
                w = float(bi + 1) / float(blend_len + 1)
                out_tr = tr * (1.0 - w) + head_trails[bi] * w
            else:
                out_tr = tr
            frame = _compose_full(out_tr)
            if i == still_idx:
                Image.fromarray(frame).save(png_path, format="PNG", optimize=True)
            yield frame

    encoder = _ffmpeg_encode_mp4(_frame_gen(), mp4_path, vp.width, vp.height, fps)
    _mp4_to_gif(mp4_path, gif_path)

    return {
        "stem": stem,
        "encoder": encoder,
        "files": {
            "mp4": f"media/flow_vectors/{mp4_path.name}",
            "gif": f"media/flow_vectors/{gif_path.name}",
            "png": f"media/flow_vectors/{png_path.name}",
        },
        "sizes_bytes": {
            "mp4": mp4_path.stat().st_size,
            "gif": gif_path.stat().st_size,
            "png": png_path.stat().st_size,
        },
    }


def render_composite(
    gf: GridAndFlow,
    fields: list[DepthField],
    vp: Viewport,
    out_dir: Path,
    *,
    fps: int,
    duration: float,
    particles_per_depth: int = 1250,
) -> dict[str, Any]:
    """Render layered multi-depth color-coded composite MP4 + GIF + PNG."""
    stem = f"flow_composite_{vp.region_key}_{gf.season}"
    mp4_path = out_dir / f"{stem}.mp4"
    gif_path = out_dir / f"{stem}.gif"
    png_path = out_dir / f"{stem}.png"

    shallow_vad = fields[0].vadose_mask if fields else None
    basemap = build_basemap(
        gf,
        vp,
        sat_mask=None,
        vadose_mask=None,
        butte_active=fields[0].butte_active,
        is_composite=True,
        shallow_vadose_contour=shallow_vad,
    )
    overlay_rgba = build_static_overlay(gf, vp, all_fields=fields, is_composite=True)

    # Create independent ensembles per depth
    ensembles: list[StreamlineEnsemble] = []
    for i, df in enumerate(fields):
        pal = COMPOSITE_PALETTE[i % len(COMPOSITE_PALETTE)]
        ensembles.append(
            StreamlineEnsemble(
                df,
                vp,
                n_particles=particles_per_depth,
                seed=2000 + i * 137 + int(round(df.depth_ft)),
                fixed_rgb=pal["rgb"],
                core_rgb=pal["core"],
                trail_decay=0.90,
                line_thickness=2,
            )
        )

    n_frames = max(24, int(round(fps * duration)))
    warmup = 72
    blend_len = min(18, n_frames // 5)
    still_idx = n_frames // 2

    def _merge_trails() -> np.ndarray:
        # Draw deepest -> shallowest using soft screen-like merge so all 4 hues stay crisp and distinct
        acc = np.zeros((vp.map_h, vp.width, 3), dtype=np.float32)
        for ens in reversed(ensembles):
            t = np.clip(ens.trail, 0.0, 255.0)
            # Peak-preserving chromatic blend (avoids whiteout where streams cross)
            luma = np.max(t, axis=2, keepdims=True) / 255.0
            acc = acc * (1.0 - 0.58 * luma) + t * 0.96
        return np.clip(acc, 0.0, 255.0)

    for _ in range(warmup):
        for ens in ensembles:
            ens.step_frame(draw=True)

    head_trails: list[np.ndarray] = []

    def _compose_full(trail_f32: np.ndarray) -> np.ndarray:
        full = np.empty((vp.height, vp.width, 3), dtype=np.uint8)
        full[: vp.map_y0] = 13
        full[vp.map_y1 :] = 13
        full[vp.map_y0 : vp.map_y1] = composite_trails_over_basemap(basemap, trail_f32)
        return alpha_composite_overlay(full, overlay_rgba)

    def _frame_gen():
        for i in range(n_frames):
            for ens in ensembles:
                ens.step_frame(draw=True)
            tr = _merge_trails()
            if i < blend_len:
                head_trails.append(tr.copy())
                out_tr = tr
            elif i >= n_frames - blend_len:
                bi = i - (n_frames - blend_len)
                w = float(bi + 1) / float(blend_len + 1)
                out_tr = tr * (1.0 - w) + head_trails[bi] * w
            else:
                out_tr = tr
            frame = _compose_full(out_tr)
            if i == still_idx:
                Image.fromarray(frame).save(png_path, format="PNG", optimize=True)
            yield frame

    encoder = _ffmpeg_encode_mp4(_frame_gen(), mp4_path, vp.width, vp.height, fps)
    _mp4_to_gif(mp4_path, gif_path)

    palette_meta = [
        {
            "depth_ft": df.metrics["depth_ft"],
            "dominant_layer": df.metrics["dominant_layer"],
            "role": df.metrics["role"],
            "color_name": COMPOSITE_PALETTE[i % len(COMPOSITE_PALETTE)]["name"],
            "hex": COMPOSITE_PALETTE[i % len(COMPOSITE_PALETTE)]["hex"],
        }
        for i, df in enumerate(fields)
    ]

    return {
        "stem": stem,
        "encoder": encoder,
        "depths_ft": [df.metrics["depth_ft"] for df in fields],
        "palette": palette_meta,
        "callouts": [
            "W. Gros Ventre Butte flow split",
            "JAC outwash 38 -> 0.5 ft/d (95 -> 165 ft)",
            "Wilson / Flat Creek deep azimuth shear (>15 deg at 320 ft)",
        ],
        "files": {
            "mp4": f"media/flow_vectors/{mp4_path.name}",
            "gif": f"media/flow_vectors/{gif_path.name}",
            "png": f"media/flow_vectors/{png_path.name}",
        },
        "sizes_bytes": {
            "mp4": mp4_path.stat().st_size,
            "gif": gif_path.stat().st_size,
            "png": png_path.stat().st_size,
        },
    }


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def parse_size(raw: str) -> tuple[int, int]:
    parts = raw.lower().split("x")
    if len(parts) != 2:
        raise ValueError(f"Invalid --size '{raw}'. Expected WxH (e.g. 1080x1350).")
    w, h = int(parts[0]), int(parts[1])
    if w < 320 or h < 320 or (w % 2 != 0) or (h % 2 != 0):
        raise ValueError("--size width and height must be even integers >= 320.")
    return w, h


def parse_depths(raw: str) -> list[float]:
    vals = [float(x.strip()) for x in raw.split(",") if x.strip()]
    if not vals:
        raise ValueError("--depths-ft must contain at least one positive depth.")
    for v in vals:
        if v <= 0 or not math.isfinite(v):
            raise ValueError(f"Invalid depth value: {v}")
    return vals


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Render depth-selectable Nullschool-style 3D groundwater flow vector animations."
    )
    p.add_argument(
        "--depths-ft",
        type=str,
        default="25,95,165,320",
        help="Comma-separated depths in feet below ground surface (default: 25,95,165,320)",
    )
    p.add_argument(
        "--season",
        type=str,
        default="annual",
        choices=sorted(SEASON_QUARTERS.keys()),
        help="Seasonal stress-period window (default: annual)",
    )
    p.add_argument(
        "--year",
        type=int,
        default=2026,
        help="Simulation year 1915..2036 (default: 2026)",
    )
    p.add_argument(
        "--region",
        type=str,
        default="all",
        choices=list(REGIONS.keys()),
        help="Map framing region (default: all)",
    )
    p.add_argument(
        "--out-dir",
        type=str,
        default=str(DEFAULT_OUT_DIR),
        help="Output directory for MP4/GIF/PNG/manifest.json",
    )
    p.add_argument(
        "--composite",
        action="store_true",
        help="Also render the layered multi-depth color-coded composite animation",
    )
    p.add_argument("--fps", type=int, default=24, help="Video frame rate (default: 24)")
    p.add_argument("--duration", type=float, default=10.0, help="Loop duration in seconds (default: 10.0)")
    p.add_argument("--size", type=str, default="1080x1350", help="Canvas size WxH (default: 1080x1350)")
    p.add_argument("--dry-run", action="store_true", help="Compute and print per-depth metrics without rendering")
    p.add_argument("--json", action="store_true", help="Print machine-readable JSON summary (with --dry-run)")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    depths = parse_depths(args.depths_ft)
    width, height = parse_size(args.size)
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir

    gf = load_grid_and_flow(year=args.year, season=args.season)
    fields = [extract_depth_field(gf, d) for d in depths]
    attach_shear_metrics(fields, gf, ref_depth_ft=95.0)

    summary_payload: dict[str, Any] = {
        "generated_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "year": gf.year,
        "season": gf.season,
        "season_label": SEASON_LABELS.get(gf.season, gf.season),
        "sp_indices": gf.sp_indices,
        "source_npz": gf.source_npz,
        "region": args.region,
        "region_title": REGIONS[args.region][4],
        "size": f"{width}x{height}",
        "fps": args.fps,
        "duration_s": args.duration,
        "depths": [dict(df.metrics) for df in fields],
        "composite": None,
    }

    if args.dry_run:
        if args.json:
            print(json.dumps(summary_payload, indent=2))
        else:
            print(
                f"=== Jackson Hole 3D Flow Depth Summary ({gf.year} {gf.season}, SPs {gf.sp_indices}, {gf.source_npz}) ==="
            )
            for m in summary_payload["depths"]:
                jac = m["jac_airport"]
                jac_s = (
                    f"{jac['speed_ft_d']:.1f} ft/d @ {jac['azimuth_deg']:.0f}°"
                    if jac["saturated"] and jac["azimuth_deg"] is not None
                    else "DRY (vadose)"
                )
                print(
                    f"  {m['depth_ft']:4} ft | {m['dominant_layer']:2s} | "
                    f"sat_alluv={m['sat_pct']:5.1f}% (domain {m['sat_domain_pct']:4.1f}%) | "
                    f"p50={m['p50_ft_d']:5.2f} p90={m['p90_ft_d']:5.2f} ft/d | "
                    f"shear>15°={m['shear_gt15_pct']:4.1f}% | JAC: {jac_s}"
                )
        return 0

    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg not found on PATH; required for MP4/GIF rendering.")

    out_dir.mkdir(parents=True, exist_ok=True)
    vp = build_viewport(width, height, args.region)

    for idx, df in enumerate(fields):
        d_lbl = df.metrics["depth_ft"]
        print(f"[render] Depth {d_lbl} ft ({df.metrics['dominant_layer']}) ...", flush=True)
        render_info = render_single_depth(
            gf,
            df,
            vp,
            out_dir,
            fps=args.fps,
            duration=args.duration,
        )
        summary_payload["depths"][idx].update(render_info)
        sz = render_info["sizes_bytes"]
        print(
            f"  -> {render_info['stem']} ({render_info['encoder']}) "
            f"MP4={sz['mp4']/1e6:.2f} MB  GIF={sz['gif']/1e6:.2f} MB  PNG={sz['png']/1e6:.2f} MB",
            flush=True,
        )

    if args.composite:
        print(f"[render] Multi-depth composite ({args.depths_ft} ft) ...", flush=True)
        comp_info = render_composite(
            gf,
            fields,
            vp,
            out_dir,
            fps=args.fps,
            duration=args.duration,
        )
        summary_payload["composite"] = comp_info
        sz = comp_info["sizes_bytes"]
        print(
            f"  -> {comp_info['stem']} ({comp_info['encoder']}) "
            f"MP4={sz['mp4']/1e6:.2f} MB  GIF={sz['gif']/1e6:.2f} MB  PNG={sz['png']/1e6:.2f} MB",
            flush=True,
        )

    manifest_path = out_dir / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as fh:
        json.dump(summary_payload, fh, indent=2)
    print(f"[done] Wrote {manifest_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
