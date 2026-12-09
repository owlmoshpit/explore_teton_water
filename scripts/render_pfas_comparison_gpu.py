#!/usr/bin/env python3
"""Render publication-grade 3-way synchronized side-by-side PFAS model comparison
(1920x1080, 30 fps, 24.0 s = 720 frames) for the Jackson Hole Airport (JAC) PFAS
groundwater plume on RTX PRO 5000 Blackwell using PyTorch GPU grid_sample + NVENC.

Three synchronized panels with identical 10 m 3DEP DEM basemap, NHD rivers/creeks,
Teton County roads, camera zoom-out trajectory, and 1979 -> 2023 -> 2026 -> 2036
calendar timeline:
  - Panel 1 (Left):   Legacy 2D Steady-State Darcy RWPT (single-point release,
                      flow_field_2d.bin, relative plume density bands; stalls at
                      West Gros Ventre Butte).
  - Panel 2 (Center): CPU 3D MODFLOW 6 (Zone-K, 6-layer GWF+GWT+IST, 100 m TVD,
                      15.9 min CPU, 11/11 JAC wells, USGS MedAE 6.66 ft) using
                      conc_l1_l2_l3_max_ppt in calibrated 0.5 / 4.0 / 40.0 ppt bands.
  - Panel 3 (Right):  GPU 3D Spatial-K + 2M RWPT+IST (Blackwell Spatial-K
                      CV -21.6%, 4.84 ft unseen CV, 50 m 2M particles, 25×+ GPU,
                      11/11 JAC wells, USGS MedAE 3.84 ft) using
                      conc_l1_l2_l3_max_ppt in identical 0.5 / 4.0 / 40.0 ppt bands.

Outputs:
  - static/media/jac_pfas_3way_compare.mp4      (1920x1080, 30 fps, 24.0 s, NVENC)
  - static/media/jac_pfas_3way_compare.gif      (<=10 MB, 2-pass palette GIF)
  - static/media/jac_pfas_3way_2026_today.png   (1920x1080 TODAY Dec 2026 poster)
  - static/media/jac_pfas_3way_2036_outlook.png (1920x1080 2036 Outlook poster)
  - /hd2/cache/powjh-water-map/pfas_qa/3way_{1980,2023,2026_today,2036_jackson}.png

Run with /srv/work/powjh-water-map/.venv-gpu/bin/python.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import subprocess
import tempfile
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import pyproj
import rasterio
from rasterio.windows import from_bounds
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter
import shapefile
import torch
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------

ROOT_DIR = Path("/srv/work/powjh-water-map")
DATA_DIR = ROOT_DIR / "data"
MEDIA_DIR = ROOT_DIR / "static" / "media"
CACHE_DIR = Path("/hd2/cache/powjh-water-map")
QA_DIR = CACHE_DIR / "pfas_qa"

LEGACY_2D_BIN_PATH = CACHE_DIR / "mf6" / "legacy_2d" / "flow_field_2d.bin"
LEGACY_2D_META_PATH = CACHE_DIR / "mf6" / "legacy_2d" / "flow_field_2d_meta.json"
CPU_GWT_NPZ_PATH = CACHE_DIR / "mf6" / "gwt" / "gwt_pfas_233sp.npz"
GPU_3D_NPZ_PATH = CACHE_DIR / "mf6" / "gpu" / "gpu_pfas_3d.npz"
CPU_JSON_PATH = DATA_DIR / "mf6_pfas_3d.json"
GPU_JSON_PATH = DATA_DIR / "gpu_pfas_3d.json"

IMPAIRED_STREAMS_PATH = DATA_DIR / "impaired_streams.geojson"
DEM_PATH = CACHE_DIR / "dem" / "jh_3dep_10m.tif"
NHD_PATH = CACHE_DIR / "nhd_streams_cache.json"
ROADS_ZIP_PATH = CACHE_DIR / "tetonwy" / "roads_shp.zip"

OUT_MP4 = MEDIA_DIR / "jac_pfas_3way_compare.mp4"
OUT_GIF = MEDIA_DIR / "jac_pfas_3way_compare.gif"
OUT_POSTER_2026 = MEDIA_DIR / "jac_pfas_3way_2026_today.png"
OUT_POSTER_2036 = MEDIA_DIR / "jac_pfas_3way_2036_outlook.png"

FFMPEG_BIN = "/usr/bin/ffmpeg"

# Canvas geometry (1920x1080 16:9 widescreen)
CANVAS_W = 1920
CANVAS_H = 1080
FPS = 30
DURATION_SEC = 24.0
NUM_FRAMES = int(FPS * DURATION_SEC)  # 720

# Panel geometry: y = 118..870 (752 px tall = 52 px sub-header + 700 px map)
# x = 28, 654, 1280; each 612 px wide; 14 px gutters; 28 px side margins
HEADER_H = 108
PANEL_Y0 = 118
PANEL_SUBHDR_H = 52
MAP_Y0 = PANEL_Y0 + PANEL_SUBHDR_H  # 170
MAP_W = 612
MAP_H = 700
PANEL_H = PANEL_SUBHDR_H + MAP_H    # 752
PANEL_Y1 = PANEL_Y0 + PANEL_H       # 870
PANEL_XS = (28, 654, 1280)

# Bottom bar regions (y: 882..1080)
LEGEND_Y0 = 882
LEGEND_Y1 = 926
TIMELINE_Y0 = 938
TIMELINE_Y1 = 1026
FOOTER_Y0 = 1036

# High-resolution master basemap bounds (covering full 2036 South Park + Jackson bbox + margin)
MASTER_LAT_MIN = 43.3700
MASTER_LAT_MAX = 43.6450
MASTER_LON_MIN = -111.0450
MASTER_LON_MAX = -110.5600
MASTER_W = 3400
MASTER_H = 2600

# Calendar simulation window (1979.0 -> Oct 2023 shutoff -> Dec 2026 TODAY -> Dec 2036 +10 yr)
SIM_START_YR = 1979.00
SIM_TEST_START_YR = 2019.00
SIM_SPRAY_HALT_YR = 2022.00
SIM_SHUTOFF_YR = 2023.75
SIM_TODAY_YR = 2026.90
SIM_END_YR = 2036.90

# JAC single-point (legacy 2D) & 650 m apron (3D models)
LEGACY_2D_SRC_LON = -110.7370
LEGACY_2D_SRC_LAT = 43.6030
SOURCE_LON = -110.7376
SOURCE_LAT = 43.6039

M_TO_FT = 3.280839895013123
M_TO_MI = 1.0 / 1609.344

# Tufte Archival-Paper Editorial Palette (matches render_pfas_social.py)
COL_PAPER = (247, 246, 242)          # #f7f6f2
COL_CARD = (255, 255, 255)           # #ffffff
COL_BORDER = (216, 213, 205)         # #d8d5cd
COL_BORDER_DARK = (188, 183, 173)    # #bcb7ad
COL_INK = (29, 35, 32)               # #1d2320
COL_INK_MUTED = (90, 99, 93)         # #5a635d
COL_INK_LIGHT = (122, 130, 125)      # #7a827d
COL_RIVER = (44, 93, 124)            # #2c5d7c

# Calibrated ppt concentration tier colors (shared identically across Panels 2 & 3)
COL_PPT_TRACE = (184, 168, 214)      # 0.5-4.0 ppt soft pale lavender
COL_PPT_TRACE_LINE = (118, 96, 158)  # 0.5 ppt thin dashed outer contour
COL_PPT_MCL = (107, 76, 154)         # #6b4c9a 4.0-40.0 ppt (>EPA MCL)
COL_PPT_MCL_LINE = (72, 46, 114)     # 4.0 ppt solid contour
COL_PPT_CORE = (63, 35, 102)         # #3f2366 >40.0 ppt high-conc core
COL_PPT_CORE_LINE = (38, 18, 68)     # 40.0 ppt bold contour

COL_WELL_HIT = (168, 74, 40)         # #a84a28 terracotta (TODAY badge)
COL_MOSS = (58, 102, 72)             # #3a6648 moss green (F3 shutoff / clear)
COL_CORRIDOR = (46, 36, 64)          # #2e2440 WQMP C-5J corridor

# Font paths
FONT_SERIF_BOLD = "/usr/share/fonts/truetype/noto/NotoSerif-Bold.ttf"
FONT_SERIF_REG = "/usr/share/fonts/truetype/noto/NotoSerif-Regular.ttf"
FONT_SERIF_ITALIC = "/usr/share/fonts/truetype/noto/NotoSerif-Italic.ttf"
FONT_SANS_REG = "/usr/share/fonts/truetype/lato/Lato-Regular.ttf"
FONT_SANS_MED = "/usr/share/fonts/truetype/lato/Lato-Medium.ttf"
FONT_SANS_SEMI = "/usr/share/fonts/truetype/lato/Lato-Semibold.ttf"
FONT_SANS_BOLD = "/usr/share/fonts/truetype/lato/Lato-Bold.ttf"

# Runway 01/19 at Jackson Hole Airport
RUNWAY_SOUTH = (-110.7417, 43.5991)
RUNWAY_NORTH = (-110.7339, 43.6155)
APRON_LONLAT = [
    (-110.7398, 43.6008),
    (-110.7355, 43.6008),
    (-110.7355, 43.6070),
    (-110.7398, 43.6070),
]

# Observed PFAS plume / Filter Eligibility corridor (Teton County WQMP 2024 App. C-5J)
WQMP_CORRIDOR_LONLAT: list[tuple[float, float]] = [
    (-110.7335, 43.6050),
    (-110.7440, 43.6046),
    (-110.7585, 43.6025),
    (-110.7755, 43.5955),
    (-110.7832, 43.5865),
    (-110.7895, 43.5758),
    (-110.7962, 43.5635),
    (-110.7980, 43.5515),
    (-110.7918, 43.5490),
    (-110.7825, 43.5572),
    (-110.7725, 43.5698),
    (-110.7615, 43.5818),
    (-110.7465, 43.5930),
    (-110.7335, 43.5992),
]

PANEL_SPECS = [
    {
        "title": "1 · 2D Steady-State Darcy",
        "subtitle": "Single-point RWPT · Annual avg WT · 9/11 JAC wells · Stalls at W. GV Butte",
        "accent": (122, 114, 106),
        "short_tag": "Rel. density · 2D stall",
    },
    {
        "title": "2 · CPU 3D MODFLOW 6 (Zone-K)",
        "subtitle": "6-layer GWF+GWT+IST · 100 m TVD · 15.9 min CPU · 11/11 wells · MedAE 6.66 ft",
        "accent": COL_RIVER,
        "short_tag": "100 m Eulerian TVD",
    },
    {
        "title": "3 · GPU 3D Spatial-K + 2M RWPT+IST",
        "subtitle": "Blackwell Spatial-K (CV -21.6%) · 50 m 2M · 37.8 s (25×) · 11/11 · MedAE 3.84 ft",
        "accent": COL_PPT_MCL,
        "short_tag": "50 m 2M Lagrangian",
    },
]


# ---------------------------------------------------------------------------
# Coordinate, Viewport & Math Helpers
# ---------------------------------------------------------------------------

def meters_per_deg_lat(lat_deg: float) -> float:
    rad = math.radians(lat_deg)
    return 111132.92 - 559.82 * math.cos(2.0 * rad) + 1.175 * math.cos(4.0 * rad)


def meters_per_deg_lon(lat_deg: float) -> float:
    rad = math.radians(lat_deg)
    return 111412.84 * math.cos(rad) - 93.5 * math.cos(3.0 * rad)


def clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else hi if v > hi else v


def smoothstep(edge0: float, edge1: float, x: float) -> float:
    t = clamp((x - edge0) / max(1e-9, edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


@dataclass(frozen=True)
class CameraView:
    """Isotropic 1:1 geographic camera viewport for each MAP_W x MAP_H panel."""

    lon_c: float
    lat_c: float
    span_lat: float
    span_lon: float
    lon_min: float
    lon_max: float
    lat_min: float
    lat_max: float
    m_per_px: float
    mile_px: float
    width_mi: float

    @classmethod
    def from_center(cls, lon_c: float, lat_c: float, span_lat: float) -> "CameraView":
        m_lat = meters_per_deg_lat(lat_c)
        m_lon = meters_per_deg_lon(lat_c)
        span_lon = span_lat * (MAP_W / MAP_H) * (m_lat / m_lon)
        lon_min = lon_c - 0.5 * span_lon
        lon_max = lon_c + 0.5 * span_lon
        lat_min = lat_c - 0.5 * span_lat
        lat_max = lat_c + 0.5 * span_lat
        m_per_px = (span_lat * m_lat) / MAP_H
        mile_px = 1609.344 / m_per_px
        width_mi = (MAP_W * m_per_px) * M_TO_MI
        return cls(
            lon_c=lon_c,
            lat_c=lat_c,
            span_lat=span_lat,
            span_lon=span_lon,
            lon_min=lon_min,
            lon_max=lon_max,
            lat_min=lat_min,
            lat_max=lat_max,
            m_per_px=m_per_px,
            mile_px=mile_px,
            width_mi=width_mi,
        )

    def to_px(self, lon: float, lat: float) -> tuple[float, float]:
        x = (lon - self.lon_min) / self.span_lon * MAP_W
        y = (self.lat_max - lat) / self.span_lat * MAP_H
        return x, y


def master_lonlat_to_px(lon: float, lat: float) -> tuple[float, float]:
    x = (lon - MASTER_LON_MIN) / (MASTER_LON_MAX - MASTER_LON_MIN) * MASTER_W
    y = (MASTER_LAT_MAX - lat) / (MASTER_LAT_MAX - MASTER_LAT_MIN) * MASTER_H
    return x, y


# Synchronized PCHIP dynamic camera zoom-out tailored for 612 x 700 portrait panels:
#   0.0 - 1.4 s (1979-1981): tight JAC apron & upper terrace (0-1 mi)
#   4.6 s       (1986.5):    mid corridor down to Gros Ventre Confluence
#  13.0 s       (2023.1):    shutoff corridor (JAC -> GV -> W. GV Butte -> Wilson -> Jackson)
#  16.5 s       (2026.9):    TODAY view (JAC -> Wilson -> W. GV Butte -> N South Park -> Jackson)
#  21.5 s       (2035.7):    full South Valley (Wilson, WY-22/Wilson Bridge, W. GV Butte, South Park, Jackson)
#  24.0 s       (2036.9):    editorial hold on full South Valley 2036 frame
CAMERA_KEYFRAMES: list[tuple[float, float, float, float]] = [
    (0.0,  -110.7520, 43.5960, 0.0560),
    (1.4,  -110.7520, 43.5960, 0.0560),
    (4.6,  -110.7740, 43.5680, 0.1060),
    (13.0, -110.7980, 43.5320, 0.1860),
    (16.5, -110.8020, 43.5200, 0.2150),
    (21.5, -110.8050, 43.5050, 0.2580),
    (24.0, -110.8050, 43.5050, 0.2580),
]

_CAM_T = np.array([k[0] for k in CAMERA_KEYFRAMES], dtype=np.float64)
_CAM_LON_SPL = PchipInterpolator(_CAM_T, np.array([k[1] for k in CAMERA_KEYFRAMES], dtype=np.float64))
_CAM_LAT_SPL = PchipInterpolator(_CAM_T, np.array([k[2] for k in CAMERA_KEYFRAMES], dtype=np.float64))
_CAM_SPAN_SPL = PchipInterpolator(_CAM_T, np.array([k[3] for k in CAMERA_KEYFRAMES], dtype=np.float64))


def camera_for_time(time_sec: float) -> CameraView:
    tc = clamp(time_sec, 0.0, DURATION_SEC)
    return CameraView.from_center(
        lon_c=float(_CAM_LON_SPL(tc)),
        lat_c=float(_CAM_LAT_SPL(tc)),
        span_lat=float(_CAM_SPAN_SPL(tc)),
    )


# ---------------------------------------------------------------------------
# Calendar Animation Time Curve (Identical to render_pfas_social.py)
# ---------------------------------------------------------------------------

def frame_to_calendar_year(frame_idx: int) -> float:
    t = frame_idx / FPS
    if t <= 5.5:
        u = t / 5.5
        return 1979.00 + u * (1988.00 - 1979.00)
    if t <= 9.5:
        u = (t - 5.5) / 4.0
        return 1988.00 + u * (2019.00 - 1988.00)
    if t <= 13.5:
        u = (t - 9.5) / 4.0
        return 2019.00 + u * (SIM_SHUTOFF_YR - 2019.00)
    if t <= 16.0:
        u = (t - 13.5) / 2.5
        return SIM_SHUTOFF_YR + u * (SIM_TODAY_YR - SIM_SHUTOFF_YR)
    if t <= 16.5:
        return SIM_TODAY_YR
    if t <= 22.2:
        u = (t - 16.5) / 5.7
        return SIM_TODAY_YR + u * (SIM_END_YR - SIM_TODAY_YR)
    return SIM_END_YR


def calendar_year_to_bar_u(year: float) -> float:
    return clamp((year - SIM_START_YR) / (SIM_END_YR - SIM_START_YR), 0.0, 1.0)


def format_year_kpi(year: float) -> tuple[str, str, tuple[int, int, int], tuple[int, int, int]]:
    if abs(year - SIM_TODAY_YR) <= 0.40:
        return "2026", "TODAY", COL_WELL_HIT, COL_WELL_HIT
    yr_int = max(1979, min(2036, int(math.floor(year + 0.05))))
    if yr_int == 2026:
        return "2026", "TODAY", COL_WELL_HIT, COL_WELL_HIT
    if yr_int > 2026:
        return str(yr_int), "PROJECTED", COL_RIVER, COL_RIVER
    if year >= SIM_SHUTOFF_YR - 1e-4 and yr_int == 2023:
        return "2023", "STOPPED", COL_MOSS, COL_MOSS
    return str(yr_int), "HISTORICAL", COL_INK, COL_INK_LIGHT


def get_phase_pill(year: float) -> tuple[str, tuple[int, int, int]]:
    if year < SIM_SHUTOFF_YR - 0.01:
        return "AFFF ACTIVE (1979–2023)", COL_PPT_CORE
    if year < SIM_TODAY_YR - 0.40:
        return "SOURCE STOPPED (2023)", COL_MOSS
    if year <= SIM_TODAY_YR + 0.40:
        return "TODAY · 2026", COL_WELL_HIT
    return "PROJECTED (2027–2036)", COL_RIVER


def load_model_telemetry() -> dict[str, Any]:
    """Load audited 3D CPU (MODFLOW 6) and GPU (Spatial-K + 2M RWPT+IST) metrics
    from data/mf6_pfas_3d.json and data/gpu_pfas_3d.json for dynamic UI copy & badges."""
    mf6 = json.loads(CPU_JSON_PATH.read_text(encoding="utf-8"))
    gpu = json.loads(GPU_JSON_PATH.read_text(encoding="utf-8"))

    cpu_qs = mf6["quarterly_summary"]
    gpu_qs = gpu["quarterly_summary"]
    cpu_area_gt4 = np.array([float(q["area_gt4_km2"]) for q in cpu_qs], dtype=np.float32)
    gpu_area_gt4 = np.array([float(q["area_gt4_km2"]) for q in gpu_qs], dtype=np.float32)

    def _area_for_yq(qs: list[dict[str, Any]], yr: int, qtr: int) -> float:
        for row in qs:
            if int(row["year"]) == yr and int(row["quarter"]) == qtr:
                return float(row["area_gt4_km2"])
        return float(qs[-1]["area_gt4_km2"])

    cpu_gwt_s = float(mf6["model_info"].get("gwt_runtime_s", 954.34))
    gpu_transport_s = float(gpu["model_info"].get("transport_2m_s", 35.63))
    speedup_x = max(1, int(round(cpu_gwt_s / max(1e-3, gpu_transport_s))))

    cv_ba = gpu["calibration_metrics"]["before_after_cv"]
    val_before, val_after = [float(v) for v in cv_ba["usgs_val_medae_ft"]]
    all_after = float(cv_ba["usgs_all_medae_ft"][1])
    cv_imp_pct = ((val_after - val_before) / max(1e-6, val_before)) * 100.0
    cpu_medae_ft = float(mf6["calibration_metrics"].get("gwf_usgs_medae_ft", 6.66))

    return {
        "cpu_area_gt4": cpu_area_gt4,
        "gpu_area_gt4": gpu_area_gt4,
        "cpu_2023_km2": _area_for_yq(cpu_qs, 2023, 4),
        "gpu_2023_km2": _area_for_yq(gpu_qs, 2023, 4),
        "cpu_2026_km2": _area_for_yq(cpu_qs, 2026, 4),
        "gpu_2026_km2": _area_for_yq(gpu_qs, 2026, 4),
        "cpu_2036_km2": _area_for_yq(cpu_qs, 2036, 4),
        "gpu_2036_km2": _area_for_yq(gpu_qs, 2036, 4),
        "cpu_gwt_s": cpu_gwt_s,
        "gpu_transport_s": gpu_transport_s,
        "speedup_x": speedup_x,
        "cpu_medae_ft": cpu_medae_ft,
        "gpu_all_medae_ft": all_after,
        "gpu_val_medae_ft": val_after,
        "gpu_cv_imp_pct": cv_imp_pct,
    }


def get_era_takeaway(year: float, telemetry: dict[str, Any]) -> tuple[str, str, tuple[int, int, int]]:
    """Return (era_tag, single crisp comparison takeaway, accent_color) driven dynamically
    by data/mf6_pfas_3d.json and data/gpu_pfas_3d.json."""
    if year < 1988.0:
        return (
            "1979–1988 GROWTH",
            "All 3 track WSW→SSW outwash flow; 3D models capture the full 650 m apron width (11/11 JAC wells).",
            COL_PPT_MCL,
        )
    if year < 2025.0:
        return (
            "2023 F3 SHUTOFF",
            (
                f"2D stalls at W. GV Butte; independent 3D solvers agree ({telemetry['cpu_2023_km2']:.1f} vs "
                f"{telemetry['gpu_2023_km2']:.1f} km² >4 ppt) while GPU resolves 50 m channels."
            ),
            COL_MOSS if year >= SIM_SHUTOFF_YR - 0.05 else COL_PPT_CORE,
        )
    if year <= 2028.0:
        return (
            "2026 TODAY",
            (
                f"3D solvers closely converge (>4 ppt: CPU {telemetry['cpu_2026_km2']:.2f} vs "
                f"GPU {telemetry['gpu_2026_km2']:.2f} km²); GPU runs {telemetry['speedup_x']}× faster at 50 m "
                f"({telemetry['gpu_val_medae_ft']:.2f} ft unseen CV)."
            ),
            COL_WELL_HIT,
        )
    return (
        "2036 OUTLOOK",
        (
            f"Both 3D models shrink & converge (CPU {telemetry['cpu_2036_km2']:.2f} vs "
            f"GPU {telemetry['gpu_2036_km2']:.2f} km² >4 ppt) west of W. GV Butte — Town of Jackson stays clear."
        ),
        COL_RIVER,
    )


# ---------------------------------------------------------------------------
# Legacy 2D Steady-State Darcy RWPT Replay on GPU (from flow_field_2d.bin)
# ---------------------------------------------------------------------------

def simulate_legacy_2d_quarterly_gpu(
    year_mid_target: np.ndarray,
    utm_x_min: float,
    utm_x_max: float,
    utm_y_min: float,
    utm_y_max: float,
    utm_dx: float,
    gh: int,
    gw: int,
    device: torch.device,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Replay legacy 2D steady-state Darcy single-point RWPT directly from
    /hd2/cache/powjh-water-map/mf6/legacy_2d/flow_field_2d.bin + meta.json on GPU.

    Returns:
      - conc_2d: (232, gh, gw) float32 relative plume density scaled to [0..100]
                 comparable to the 0.5 / 4.0 / 40.0 visual tier thresholds
      - legacy_meta: parsed flow_field_2d_meta.json dict
    """
    t0 = time.time()
    meta = json.loads(LEGACY_2D_META_PATH.read_text(encoding="utf-8"))
    raw = LEGACY_2D_BIN_PATH.read_bytes()

    nx = int(meta["nx"])
    ny = int(meta["ny"])
    west, south, east, north = [float(v) for v in meta["bbox"]]
    dx_deg = float(meta["dx_deg"])
    dy_deg = float(meta["dy_deg"])
    n_cells = nx * ny
    layers = meta["layers"]

    vx_np = (
        np.frombuffer(raw, dtype="<i2", count=n_cells, offset=layers["vx_cm_day"]["byte_offset"])
        .reshape(ny, nx)
        .astype(np.float32)
        / float(layers["vx_cm_day"]["scale"])
    )
    vy_np = (
        np.frombuffer(raw, dtype="<i2", count=n_cells, offset=layers["vy_cm_day"]["byte_offset"])
        .reshape(ny, nx)
        .astype(np.float32)
        / float(layers["vy_cm_day"]["scale"])
    )
    wt_np = (
        np.frombuffer(raw, dtype="<u2", count=n_cells, offset=layers["wt_ft_x2"]["byte_offset"])
        .reshape(ny, nx)
        .astype(np.float32)
        / float(layers["wt_ft_x2"]["scale"])
    )
    geol_np = np.frombuffer(raw, dtype="u1", count=n_cells, offset=layers["geol_class"]["byte_offset"]).reshape(ny, nx)
    sc_np = np.frombuffer(raw, dtype="u1", count=n_cells, offset=layers["stream_capture"]["byte_offset"]).reshape(ny, nx)

    active_np = (geol_np > 0) & (wt_np > 0)
    # PFAS retardation by class from flow_field_2d_meta.json (1..3: 1.4, 4..5: 2.0, 6: 1.5)
    r_lut = np.array([1.0, 1.4, 1.4, 1.4, 2.0, 2.0, 1.5], dtype=np.float32)
    r_grid = r_lut[np.clip(geol_np, 0, 6)]
    vx_eff_np = np.where(active_np, vx_np / r_grid, 0.0).astype(np.float32)
    vy_eff_np = np.where(active_np, vy_np / r_grid, 0.0).astype(np.float32)

    # Stream capture daily probability from flow_field_2d_meta.json stream_regimes
    # (gaining codes 1,2,3,4,5,7; losing Snake River code 6 has base_prob=0.0)
    cap_prob_lut = np.zeros(16, dtype=np.float32)
    for k_str, sreg in meta.get("stream_regimes", {}).items():
        if sreg.get("gaining"):
            cap_prob_lut[int(k_str)] = float(sreg.get("base_prob", 0.0))
    cap_prob_grid = cap_prob_lut[np.clip(sc_np, 0, 15)]

    # Upload 2D flow fields to CUDA
    # Stack [vx_eff, vy_eff, active_mask] -> (1, 3, ny, nx) for bilinear grid_sample
    field_t = torch.from_numpy(
        np.stack([vx_eff_np, vy_eff_np, active_np.astype(np.float32)], axis=0)
    ).unsqueeze(0).to(device=device, dtype=torch.float32)
    cap_t = torch.from_numpy(cap_prob_grid).to(device=device, dtype=torch.float32)

    # Continuous-source particle schedule: 1979.00 -> 2036.90 (232 quarters)
    # 200,000 particles released proportionally to 1979-2021 (100%) + 2022-2023.75 (35%)
    n_q = len(year_mid_target)
    n_particles = 200_000
    dt_days = 5.0
    total_days = int(round((2037.0 - 1979.0) * 365.25))  # 21,185 days
    n_steps = total_days // int(dt_days)

    # Build emission birth step for each particle matching exact AFFF timeline
    gen = torch.Generator(device=device)
    gen.manual_seed(20260401)
    step_years = 1979.0 + (np.arange(n_steps, dtype=np.float64) * dt_days) / 365.25
    emit_w = np.where(
        step_years < SIM_SPRAY_HALT_YR,
        1.0,
        np.where(step_years < SIM_SHUTOFF_YR, 0.35, 0.0),
    )
    emit_cdf = np.cumsum(emit_w)
    emit_cdf /= emit_cdf[-1]
    u_birth = np.linspace(0.0, 1.0, n_particles, endpoint=False) + (0.5 / n_particles)
    birth_step_np = np.searchsorted(emit_cdf, u_birth, side="right").astype(np.int32)
    birth_step_t = torch.from_numpy(birth_step_np).to(device=device)

    # Quarter snapshot steps
    q_steps = np.clip(
        np.round((year_mid_target - 1979.0) * 365.25 / dt_days).astype(np.int32),
        0,
        n_steps - 1,
    )
    step_to_q: dict[int, list[int]] = {}
    for qi, st in enumerate(q_steps):
        step_to_q.setdefault(int(st), []).append(qi)

    # Particle state tensors (single-point JAC release at -110.7370, 43.6030 with +/- 15 m jitter)
    m_lat0 = meters_per_deg_lat(LEGACY_2D_SRC_LAT)
    m_lon0 = meters_per_deg_lon(LEGACY_2D_SRC_LAT)
    inv_m_lon = 1.0 / m_lon0
    inv_m_lat = 1.0 / m_lat0

    p_lon = torch.full((n_particles,), LEGACY_2D_SRC_LON, device=device, dtype=torch.float32)
    p_lat = torch.full((n_particles,), LEGACY_2D_SRC_LAT, device=device, dtype=torch.float32)
    p_lon += (torch.rand(n_particles, generator=gen, device=device) * 2.0 - 1.0) * (15.0 * inv_m_lon)
    p_lat += (torch.rand(n_particles, generator=gen, device=device) * 2.0 - 1.0) * (15.0 * inv_m_lat)
    p_travel = torch.zeros(n_particles, device=device, dtype=torch.float32)
    p_alive = torch.ones(n_particles, device=device, dtype=torch.bool)

    # Exact linear WGS84 -> UTM 12N approximation calibrated at valley center for fast GPU binning
    # (verified <3 m error across entire 20x34 km domain, well below 50 m cell size)
    tf_fwd = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:26912", always_xy=True)
    c_lon_pts = np.array([-110.88, -110.72, -110.88, -110.72], dtype=np.float64)
    c_lat_pts = np.array([43.42, 43.42, 43.62, 43.62], dtype=np.float64)
    c_ux, c_uy = tf_fwd.transform(c_lon_pts, c_lat_pts)
    A = np.column_stack([c_lon_pts, c_lat_pts, np.ones(4)])
    coef_ux, _, _, _ = np.linalg.lstsq(A, c_ux, rcond=None)
    coef_uy, _, _, _ = np.linalg.lstsq(A, c_uy, rcond=None)

    conc_raw_q = np.zeros((n_q, gh, gw), dtype=np.float32)
    inv_span_lon = 2.0 / (east - west)
    inv_span_lat = 2.0 / (north - south)

    for st in range(n_steps):
        active = p_alive & (birth_step_t <= st)
        idx = torch.nonzero(active, as_tuple=False).squeeze(1)
        if idx.numel() > 0:
            lo = p_lon[idx]
            la = p_lat[idx]

            # Normalized grid coords for bilinear sampling of flow_field_2d.bin
            gx = (lo - west) * inv_span_lon - 1.0
            gy = (north - la) * inv_span_lat - 1.0
            grid = torch.stack([gx, gy], dim=-1).view(1, 1, -1, 2)
            sampled = F.grid_sample(
                field_t, grid, mode="bilinear", padding_mode="zeros", align_corners=False
            ).view(3, -1)

            vx = sampled[0]
            vy = sampled[1]
            act_v = sampled[2]

            # Kill particles leaving active aquifer domain
            in_dom = (act_v > 0.25) & (lo >= west) & (lo <= east) & (la >= south) & (la <= north)

            v_mag = torch.hypot(vx, vy)
            adv_m = v_mag * dt_days

            # Xu & Eckstein (1995) scale-dependent dispersivity (exact match to flow_model.js)
            L_val = torch.clamp(p_travel[idx], min=10.0)
            logL = torch.log10(L_val)
            alpha_l = torch.clamp(0.83 * torch.pow(logL, 2.414), min=3.0, max=30.0)
            alpha_t = 0.10 * alpha_l
            two_adv = 2.0 * adv_m
            sig_l = torch.sqrt(alpha_l * two_adv)
            sig_t = torch.sqrt(alpha_t * two_adv)

            n_l = torch.randn(idx.numel(), generator=gen, device=device)
            n_t = torch.randn(idx.numel(), generator=gen, device=device)

            has_v = v_mag > 1e-4
            inv_v = torch.where(has_v, 1.0 / torch.clamp(v_mag, min=1e-4), torch.zeros_like(v_mag))
            ux = vx * inv_v
            uy = vy * inv_v
            ds_l = adv_m + n_l * sig_l
            ds_t = n_t * sig_t

            dx_m = torch.where(has_v, ds_l * ux - ds_t * uy, n_l * 0.05 * math.sqrt(dt_days))
            dy_m = torch.where(has_v, ds_l * uy + ds_t * ux, n_t * 0.05 * math.sqrt(dt_days))

            new_lo = lo + dx_m * inv_m_lon
            new_la = la + dy_m * inv_m_lat

            # Stream capture check on gaining reaches
            col_nn = torch.clamp(((new_lo - west) / dx_deg).long(), 0, nx - 1)
            row_nn = torch.clamp(((north - new_la) / dy_deg).long(), 0, ny - 1)
            cp = cap_t[row_nn, col_nn]
            # Scale capture probability smoothly per 5-day step when crossing gaining cells
            captured = (cp > 0.0) & (torch.rand(idx.numel(), generator=gen, device=device) < (cp * 0.35))

            still_alive = in_dom & (~captured)
            p_lon[idx] = new_lo
            p_lat[idx] = new_la
            p_travel[idx] = p_travel[idx] + torch.hypot(dx_m, dy_m)
            p_alive[idx] = still_alive

        if st in step_to_q:
            live_mask = p_alive & (birth_step_t <= st)
            if torch.any(live_mask):
                lo_v = p_lon[live_mask]
                la_v = p_lat[live_mask]
                ux_v = lo_v * float(coef_ux[0]) + la_v * float(coef_ux[1]) + float(coef_ux[2])
                uy_v = lo_v * float(coef_uy[0]) + la_v * float(coef_uy[1]) + float(coef_uy[2])
                c_idx = ((ux_v - utm_x_min) / utm_dx).long()
                r_idx = ((utm_y_max - uy_v) / utm_dx).long()
                ok_bin = (c_idx >= 0) & (c_idx < gw) & (r_idx >= 0) & (r_idx < gh)
                if torch.any(ok_bin):
                    flat_i = r_idx[ok_bin] * gw + c_idx[ok_bin]
                    counts = torch.bincount(flat_i, minlength=gh * gw).view(gh, gw).float().cpu().numpy()
                    for qi in step_to_q[st]:
                        conc_raw_q[qi] = counts

    # Smooth gently (sigma = 1.15 cells = 57 m) and normalize against the active
    # JAC -> Gros Ventre terrace corridor (north of 43.545N / UTM y >= 4821500)
    # so the active single-point ribbon maps cleanly onto the 4-40 relative band
    # while the stalled lobe at West Gros Ventre Butte caps cleanly at 80.
    q_2020 = int(np.argmin(np.abs(year_mid_target - 2020.12)))
    ref_grid = gaussian_filter(conc_raw_q[q_2020], sigma=1.15)
    row_gv = int(np.clip((utm_y_max - 4821500.0) / utm_dx, 1, gh - 1))
    ref_upper = ref_grid[:row_gv, :]
    nz = ref_upper[ref_upper > 0.08]
    scale_ref = 32.0 / max(1e-3, float(np.percentile(nz, 96.0))) if len(nz) > 20 else 1.0

    conc_scaled = np.empty((n_q, gh, gw), dtype=np.float32)
    for qi in range(n_q):
        sm = gaussian_filter(conc_raw_q[qi], sigma=1.15) * scale_ref
        conc_scaled[qi] = np.minimum(sm, 85.0)

    print(
        f"    Legacy 2D GPU RWPT ({n_particles:,} particles x {n_steps} steps) done in {time.time() - t0:.2f}s | "
        f"2026 active cells (>4 rel): {(conc_scaled[191] >= 4.0).sum() * 0.0025:.2f} km²",
        flush=True,
    )
    return conc_scaled, meta


# ---------------------------------------------------------------------------
# High-Res Master Basemap Builder (Reuses exact 10 m 3DEP DEM + NHD + Roads)
# ---------------------------------------------------------------------------

def render_master_dem_and_gros_ventre() -> tuple[np.ndarray, list[tuple[float, float]]]:
    """Load 10 m 3DEP DEM for full master bbox, render archival-paper hillshade
    + topographic contours at 3400x2600, and extract the real Gros Ventre River thalweg."""
    with rasterio.open(DEM_PATH) as src:
        win = from_bounds(MASTER_LON_MIN, MASTER_LAT_MIN, MASTER_LON_MAX, MASTER_LAT_MAX, src.transform)
        dem = src.read(1, window=win).astype(np.float32)
        tf = src.window_transform(win)

        gv_pts: list[tuple[float, float]] = []
        h_d, w_d = dem.shape
        guide_lons = np.array([-110.6180, -110.6780, -110.7050, -110.7324, -110.7638, -110.7996])
        guide_lats = np.array([43.6110, 43.5860, 43.5726, 43.5653, 43.5554, 43.5447])
        for lon in np.linspace(-110.6180, -110.7996, 72):
            col = int((lon - tf.c) / tf.a)
            if not (0 <= col < w_d):
                continue
            lat_g = float(np.interp(lon, guide_lons[::-1], guide_lats[::-1]))
            r_lo = max(0, int((lat_g + 0.0055 - tf.f) / tf.e))
            r_hi = min(h_d, int((lat_g - 0.0055 - tf.f) / tf.e))
            if r_hi <= r_lo + 2:
                continue
            sl = dem[r_lo:r_hi, max(0, col - 2):min(w_d, col + 3)].mean(axis=1)
            r_min = r_lo + int(np.argmin(sl))
            lat_m = float(tf.f + (r_min + 0.5) * tf.e)
            gv_pts.append((float(lon), lat_m))

    if len(gv_pts) > 5:
        gv_arr = np.array(gv_pts, dtype=np.float64)
        gv_arr[1:-1, 1] = gaussian_filter(gv_arr[:, 1], sigma=1.4)[1:-1]
        gv_arr[-1] = (-110.79962, 43.54474)
        gv_pts = [(float(p[0]), float(p[1])) for p in gv_arr]

    dem_rs = cv2.resize(dem, (MASTER_W, MASTER_H), interpolation=cv2.INTER_CUBIC)
    dem_smooth = gaussian_filter(dem_rs, sigma=1.4)

    lat_mid = 0.5 * (MASTER_LAT_MIN + MASTER_LAT_MAX)
    m_per_px_x = (MASTER_LON_MAX - MASTER_LON_MIN) * meters_per_deg_lon(lat_mid) / MASTER_W
    m_per_px_y = (MASTER_LAT_MAX - MASTER_LAT_MIN) * meters_per_deg_lat(lat_mid) / MASTER_H

    dz_dy, dz_dx = np.gradient(dem_smooth, m_per_px_y, m_per_px_x)
    dz_dn = -dz_dy
    slope = np.arctan(np.hypot(dz_dx, dz_dn) * 1.55)
    aspect = np.arctan2(dz_dn, dz_dx)

    def calc_hs(az_deg: float, alt_deg: float) -> np.ndarray:
        az = math.radians(az_deg)
        alt = math.radians(alt_deg)
        sun_ang = math.pi / 2.0 - az
        hs = (
            math.sin(alt) * np.cos(slope)
            + math.cos(alt) * np.sin(slope) * np.cos(sun_ang - aspect)
        )
        return np.clip(hs, 0.0, 1.0)

    hs = 0.72 * calc_hs(315.0, 42.0) + 0.28 * calc_hs(265.0, 35.0)
    flat_val = 0.72 * math.sin(math.radians(42.0)) + 0.28 * math.sin(math.radians(35.0))
    relief = np.clip((hs - flat_val) * 1.12, -0.45, 0.35)

    base_rgb = np.zeros((MASTER_H, MASTER_W, 3), dtype=np.float32)
    elev_ft = dem_smooth * M_TO_FT
    upland = np.clip((elev_ft - 6450.0) / 850.0, 0.0, 1.0)

    base_rgb[:, :, 0] = np.clip(245.0 - 6.0 * upland + 26.0 * relief, 210, 253)
    base_rgb[:, :, 1] = np.clip(243.0 - 9.0 * upland + 25.0 * relief, 206, 252)
    base_rgb[:, :, 2] = np.clip(236.0 - 13.0 * upland + 24.0 * relief, 196, 248)

    contour_mask = np.zeros((MASTER_H, MASTER_W), dtype=np.float32)
    for level in range(6000, 8400, 100):
        diff = elev_ft - float(level)
        contour_mask[:, :-1] = np.maximum(contour_mask[:, :-1], ((diff[:, :-1] * diff[:, 1:]) <= 0).astype(np.float32))
        contour_mask[:-1, :] = np.maximum(contour_mask[:-1, :], ((diff[:-1, :] * diff[1:, :]) <= 0).astype(np.float32))
    contour_mask = gaussian_filter(contour_mask, sigma=0.75) * 0.22
    for ch, col_c in enumerate((162.0, 154.0, 138.0)):
        base_rgb[:, :, ch] = base_rgb[:, :, ch] * (1.0 - contour_mask) + col_c * contour_mask

    return np.clip(base_rgb, 0, 255).astype(np.uint8), gv_pts


def load_snake_river_segments() -> list[list[tuple[float, float]]]:
    nhd = json.loads(NHD_PATH.read_text(encoding="utf-8"))
    segs: list[list[tuple[float, float]]] = []
    for feat in nhd.get("layer4", []):
        name = str(feat.get("properties", {}).get("GNIS_NAME") or "")
        if "Snake" not in name:
            continue
        coords = feat["geometry"]["coordinates"]
        lons = [c[0] for c in coords]
        lats = [c[1] for c in coords]
        if (
            max(lons) >= MASTER_LON_MIN - 0.02
            and min(lons) <= MASTER_LON_MAX + 0.02
            and max(lats) >= MASTER_LAT_MIN - 0.02
            and min(lats) <= MASTER_LAT_MAX + 0.02
        ):
            segs.append([(float(c[0]), float(c[1])) for c in coords])
    return segs


def load_valley_creeks() -> tuple[list[list[tuple[float, float]]], list[list[tuple[float, float]]]]:
    flat_segs: list[list[tuple[float, float]]] = []
    fish_segs: list[list[tuple[float, float]]] = []
    if not IMPAIRED_STREAMS_PATH.is_file():
        return flat_segs, fish_segs
    doc = json.loads(IMPAIRED_STREAMS_PATH.read_text(encoding="utf-8"))
    for feat in doc.get("features", []):
        nm = str(feat.get("properties", {}).get("name") or "")
        if nm not in ("Flat Creek", "Fish Creek"):
            continue
        geom = feat.get("geometry") or {}
        gtype = geom.get("type")
        lines = [geom["coordinates"]] if gtype == "LineString" else (geom.get("coordinates") or [])
        for coords in lines:
            if len(coords) < 2:
                continue
            pts = [(float(c[0]), float(c[1])) for c in coords]
            if nm == "Flat Creek":
                flat_segs.append(pts)
            else:
                fish_segs.append(pts)
    return flat_segs, fish_segs


def load_roads_in_master() -> tuple[list[list[tuple[float, float]]], list[list[tuple[float, float]]], list[list[tuple[float, float]]]]:
    highways: list[list[tuple[float, float]]] = []
    collectors: list[list[tuple[float, float]]] = []
    locals_r: list[list[tuple[float, float]]] = []

    with zipfile.ZipFile(ROADS_ZIP_PATH) as zf:
        prj = zf.read("roads/roads.prj").decode("utf-8", errors="ignore")
        sf = shapefile.Reader(
            shp=io.BytesIO(zf.read("roads/roads.shp")),
            dbf=io.BytesIO(zf.read("roads/roads.dbf")),
            shx=io.BytesIO(zf.read("roads/roads.shx")),
        )
        transformer = pyproj.Transformer.from_crs(prj, "EPSG:4326", always_xy=True)

        for sr in sf.iterShapeRecords():
            pts = sr.shape.points
            if len(pts) < 2:
                continue
            xs, ys = zip(*pts)
            lons, lats = transformer.transform(xs, ys)
            if (
                max(lons) < MASTER_LON_MIN - 0.01
                or min(lons) > MASTER_LON_MAX + 0.01
                or max(lats) < MASTER_LAT_MIN - 0.01
                or min(lats) > MASTER_LAT_MAX + 0.01
            ):
                continue

            rec = sr.record.as_dict()
            fn = str(rec.get("fullname") or rec.get("street") or "").upper()
            prio = int(rec.get("priority") or 5)
            parts = list(sr.shape.parts) + [len(pts)]
            for pi in range(len(parts) - 1):
                seg = [(float(lons[k]), float(lats[k])) for k in range(parts[pi], parts[pi + 1])]
                if len(seg) < 2:
                    continue
                if "HWY 89" in fn or "HWY 390" in fn or "HWY 22" in fn or "BROADWAY" in fn or prio == 1:
                    highways.append(seg)
                elif "SPRING GULCH" in fn or "AIRPORT RD" in fn or "CACHE" in fn or "FALL CREEK" in fn or "SOUTH PARK" in fn or prio == 2:
                    collectors.append(seg)
                else:
                    locals_r.append(seg)

    return highways, collectors, locals_r


def draw_master_polyline(
    img: np.ndarray,
    lonlat_pts: list[tuple[float, float]],
    color_rgb: tuple[int, int, int],
    thickness: float,
    alpha: float = 1.0,
) -> None:
    if len(lonlat_pts) < 2:
        return
    shift = 4
    scale = 1 << shift
    pts = np.array(
        [[int(round(master_lonlat_to_px(lo, la)[0] * scale)), int(round(master_lonlat_to_px(lo, la)[1] * scale))]
         for lo, la in lonlat_pts],
        dtype=np.int32,
    )
    t_i = max(1, int(round(thickness)))
    if alpha >= 0.999:
        cv2.polylines(img, [pts], False, color_rgb, t_i, lineType=cv2.LINE_AA, shift=shift)
    else:
        overlay = img.copy()
        cv2.polylines(overlay, [pts], False, color_rgb, t_i, lineType=cv2.LINE_AA, shift=shift)
        cv2.addWeighted(overlay, alpha, img, 1.0 - alpha, 0.0, dst=img)


def build_master_basemap(legacy_meta: dict[str, Any]) -> np.ndarray:
    """Pre-render ONE high-resolution (3400x2600) master basemap covering the
    entire 2036 South Park & Jackson bbox (exact same style as render_pfas_social.py)."""
    base_rgb, gv_pts = render_master_dem_and_gros_ventre()

    # Subtle alluvial valley floor highlight using legacy_2d geol_class
    raw = LEGACY_2D_BIN_PATH.read_bytes()
    nx, ny = int(legacy_meta["nx"]), int(legacy_meta["ny"])
    west, _, _, north = [float(v) for v in legacy_meta["bbox"]]
    dx_d, dy_d = float(legacy_meta["dx_deg"]), float(legacy_meta["dy_deg"])
    geol_raw = np.frombuffer(
        raw, dtype="u1", count=nx * ny, offset=legacy_meta["layers"]["geol_class"]["byte_offset"]
    ).reshape(ny, nx)

    lons_arr = np.linspace(MASTER_LON_MIN, MASTER_LON_MAX, MASTER_W)
    lats_arr = np.linspace(MASTER_LAT_MAX, MASTER_LAT_MIN, MASTER_H)
    cols_ff = np.clip(((lons_arr - west) / dx_d).astype(np.int32), 0, nx - 1)
    rows_ff = np.clip(((north - lats_arr) / dy_d).astype(np.int32), 0, ny - 1)
    geol_map = geol_raw[rows_ff[:, None], cols_ff[None, :]]
    alluv_mask = gaussian_filter(np.isin(geol_map, [1, 2, 3]).astype(np.float32), sigma=6.0)
    tint = np.array([247.0, 246.0, 241.0], dtype=np.float32)
    base_f = base_rgb.astype(np.float32)
    base_f = base_f * (1.0 - 0.16 * alluv_mask[:, :, None]) + tint[None, None, :] * (0.16 * alluv_mask[:, :, None])
    img = np.clip(base_f, 0, 255).astype(np.uint8)

    highways, collectors, local_roads = load_roads_in_master()
    shift = 4
    scale = 1 << shift

    ov = img.copy()
    for seg in local_roads:
        pts = np.array(
            [[int(round(master_lonlat_to_px(lo, la)[0] * scale)), int(round(master_lonlat_to_px(lo, la)[1] * scale))]
             for lo, la in seg],
            dtype=np.int32,
        )
        cv2.polylines(ov, [pts], False, (198, 193, 182), 2, lineType=cv2.LINE_AA, shift=shift)
    cv2.addWeighted(ov, 0.72, img, 0.28, 0.0, dst=img)

    ov = img.copy()
    for seg in collectors:
        pts = np.array(
            [[int(round(master_lonlat_to_px(lo, la)[0] * scale)), int(round(master_lonlat_to_px(lo, la)[1] * scale))]
             for lo, la in seg],
            dtype=np.int32,
        )
        cv2.polylines(ov, [pts], False, (176, 170, 158), 4, lineType=cv2.LINE_AA, shift=shift)
    cv2.addWeighted(ov, 0.85, img, 0.15, 0.0, dst=img)

    ov = img.copy()
    for seg in highways:
        pts = np.array(
            [[int(round(master_lonlat_to_px(lo, la)[0] * scale)), int(round(master_lonlat_to_px(lo, la)[1] * scale))]
             for lo, la in seg],
            dtype=np.int32,
        )
        cv2.polylines(ov, [pts], False, (156, 149, 136), 8, lineType=cv2.LINE_AA, shift=shift)
        cv2.polylines(ov, [pts], False, (244, 241, 232), 4, lineType=cv2.LINE_AA, shift=shift)
    cv2.addWeighted(ov, 0.94, img, 0.06, 0.0, dst=img)

    flat_segs, fish_segs = load_valley_creeks()
    for creek_segs in (flat_segs, fish_segs):
        ov = img.copy()
        for seg in creek_segs:
            pts = np.array(
                [[int(round(master_lonlat_to_px(lo, la)[0] * scale)), int(round(master_lonlat_to_px(lo, la)[1] * scale))]
                 for lo, la in seg],
                dtype=np.int32,
            )
            cv2.polylines(ov, [pts], False, (194, 215, 228), 7, lineType=cv2.LINE_AA, shift=shift)
            cv2.polylines(ov, [pts], False, (76, 122, 150), 3, lineType=cv2.LINE_AA, shift=shift)
        cv2.addWeighted(ov, 0.78, img, 0.22, 0.0, dst=img)

    snake_segs = load_snake_river_segments()
    for thick, col, alp in (
        (24, (214, 229, 238), 0.58),
        (13, (184, 210, 226), 0.68),
        (6, COL_RIVER, 0.95),
    ):
        ov = img.copy()
        for seg in snake_segs:
            pts = np.array(
                [[int(round(master_lonlat_to_px(lo, la)[0] * scale)), int(round(master_lonlat_to_px(lo, la)[1] * scale))]
                 for lo, la in seg],
                dtype=np.int32,
            )
            cv2.polylines(ov, [pts], False, col, thick, lineType=cv2.LINE_AA, shift=shift)
        cv2.addWeighted(ov, alp, img, 1.0 - alp, 0.0, dst=img)

    draw_master_polyline(img, gv_pts, (218, 232, 240), thickness=15.0, alpha=0.55)
    draw_master_polyline(img, gv_pts, (56, 108, 138), thickness=5.0, alpha=0.92)

    return img


# ---------------------------------------------------------------------------
# Crisp Drawing Helpers
# ---------------------------------------------------------------------------

def draw_dashed_polygon(
    img: np.ndarray,
    px_pts: list[tuple[float, float]],
    color_rgb: tuple[int, int, int],
    thickness: int = 2,
    dash_px: float = 7.0,
    gap_px: float = 5.0,
    alpha: float = 0.80,
) -> None:
    if len(px_pts) < 3 or alpha <= 0.01:
        return
    overlay = img.copy()
    n = len(px_pts)
    cycle = dash_px + gap_px
    acc = 0.0
    for i in range(n):
        x0, y0 = float(px_pts[i][0]), float(px_pts[i][1])
        x1, y1 = float(px_pts[(i + 1) % n][0]), float(px_pts[(i + 1) % n][1])
        seg_len = math.hypot(x1 - x0, y1 - y0)
        if seg_len < 1e-3:
            continue
        dx = (x1 - x0) / seg_len
        dy = (y1 - y0) / seg_len
        pos = 0.0
        while pos < seg_len:
            phase = (acc + pos) % cycle
            if phase < dash_px:
                rem = min(dash_px - phase, seg_len - pos)
                sx0, sy0 = x0 + dx * pos, y0 + dy * pos
                sx1, sy1 = x0 + dx * (pos + rem), y0 + dy * (pos + rem)
                p_pair = np.array(
                    [[int(round(sx0 * 16)), int(round(sy0 * 16))],
                     [int(round(sx1 * 16)), int(round(sy1 * 16))]],
                    dtype=np.int32,
                )
                cv2.polylines(overlay, [p_pair], False, color_rgb, thickness, lineType=cv2.LINE_AA, shift=4)
                pos += rem
            else:
                pos += min(cycle - phase, seg_len - pos)
        acc += seg_len
    cv2.addWeighted(overlay, alpha, img, 1.0 - alpha, 0.0, dst=img)


def draw_dashed_contours(
    img: np.ndarray,
    contours: list[np.ndarray],
    color_rgb: tuple[int, int, int],
    thickness: int = 1,
    dash_px: float = 5.0,
    gap_px: float = 4.0,
    alpha: float = 0.74,
) -> None:
    if not contours or alpha <= 0.01:
        return
    overlay = img.copy()
    cycle = dash_px + gap_px
    for cnt in contours:
        if len(cnt) < 4:
            continue
        approx = cv2.approxPolyDP(cnt, epsilon=1.1, closed=True)
        pts = approx.reshape(-1, 2)
        n = len(pts)
        if n < 3:
            continue
        acc = 0.0
        for i in range(n):
            x0, y0 = float(pts[i, 0]), float(pts[i, 1])
            x1, y1 = float(pts[(i + 1) % n, 0]), float(pts[(i + 1) % n, 1])
            seg_len = math.hypot(x1 - x0, y1 - y0)
            if seg_len < 0.5:
                continue
            dx = (x1 - x0) / seg_len
            dy = (y1 - y0) / seg_len
            pos = 0.0
            while pos < seg_len:
                phase = (acc + pos) % cycle
                if phase < dash_px:
                    rem = min(dash_px - phase, seg_len - pos)
                    sx0, sy0 = x0 + dx * pos, y0 + dy * pos
                    sx1, sy1 = x0 + dx * (pos + rem), y0 + dy * (pos + rem)
                    p_pair = np.array(
                        [[int(round(sx0 * 16)), int(round(sy0 * 16))],
                         [int(round(sx1 * 16)), int(round(sy1 * 16))]],
                        dtype=np.int32,
                    )
                    cv2.polylines(overlay, [p_pair], False, color_rgb, thickness, lineType=cv2.LINE_AA, shift=4)
                    pos += rem
                else:
                    pos += min(cycle - phase, seg_len - pos)
            acc += seg_len
    cv2.addWeighted(overlay, alpha, img, 1.0 - alpha, 0.0, dst=img)


def draw_halo_text(
    draw: ImageDraw.ImageDraw,
    pos: tuple[float, float],
    text: str,
    font: ImageFont.FreeTypeFont,
    fill: tuple[int, int, int],
    halo_fill: tuple[int, int, int] = COL_PAPER,
    halo_w: int = 2,
    anchor: str = "la",
) -> None:
    draw.text(
        pos,
        text,
        font=font,
        fill=fill,
        anchor=anchor,
        stroke_width=halo_w,
        stroke_fill=halo_fill,
    )


def make_rotated_label_img(
    text: str,
    font_path: str,
    font_size: int,
    angle_deg: float,
    fill_rgba: tuple[int, int, int, int],
    halo_rgba: tuple[int, int, int, int] = (247, 246, 242, 230),
) -> Image.Image:
    scale = 2
    f = ImageFont.truetype(font_path, font_size * scale)
    tmp_draw = ImageDraw.Draw(Image.new("RGBA", (10, 10)))
    bbox = tmp_draw.textbbox((0, 0), text, font=f, stroke_width=3 * scale)
    tw = bbox[2] - bbox[0] + 16 * scale
    th = bbox[3] - bbox[1] + 16 * scale
    strip = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    d = ImageDraw.Draw(strip)
    d.text(
        (tw // 2, th // 2),
        text,
        font=f,
        fill=fill_rgba,
        anchor="mm",
        stroke_width=2 * scale,
        stroke_fill=halo_rgba,
    )
    rot = strip.rotate(angle_deg, resample=Image.Resampling.BICUBIC, expand=True)
    return rot.resize((rot.width // scale, rot.height // scale), resample=Image.Resampling.LANCZOS)


def close_small_interior_holes(mask: np.ndarray, max_hole_px: int = 30) -> np.ndarray:
    """Apply light morphological hole-closing on a binary uint8 mask (0/255):
    closes interior background holes strictly smaller than max_hole_px pixels
    without dilating exterior plume boundaries or filling large real voids."""
    if not np.any(mask):
        return mask
    inv = (mask == 0).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    if num_labels <= 1:
        return mask
    h, w = mask.shape
    out = mask.copy()
    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area >= max_hole_px:
            continue
        x0 = int(stats[lbl, cv2.CC_STAT_LEFT])
        y0 = int(stats[lbl, cv2.CC_STAT_TOP])
        x1 = x0 + int(stats[lbl, cv2.CC_STAT_WIDTH])
        y1 = y0 + int(stats[lbl, cv2.CC_STAT_HEIGHT])
        if x0 == 0 or y0 == 0 or x1 >= w or y1 >= h:
            continue
        out[labels == lbl] = 255
    return out


# ---------------------------------------------------------------------------
# PyTorch CUDA 3-Model Synchronized Renderer (1920 x 1080)
# ---------------------------------------------------------------------------

class ThreeWayComparisonRenderer:
    def __init__(
        self,
        master_basemap: np.ndarray,
        conc_2d: np.ndarray,
        conc_cpu3d: np.ndarray,
        conc_gpu3d: np.ndarray,
        telemetry: dict[str, Any],
        year_mid: np.ndarray,
        utm_50_bounds: tuple[float, float, float, float],
        utm_100_bounds: tuple[float, float, float, float],
        device: torch.device,
    ) -> None:
        self.device = device
        self.telemetry = telemetry
        self.year_mid = year_mid.astype(np.float64)
        self.utm_50_bounds = utm_50_bounds    # (x_min, x_max, y_min, y_max)
        self.utm_100_bounds = utm_100_bounds  # (x_min, x_max, y_min, y_max)

        # Exact unsmoothed >4 ppt areas per quarter from mf6_pfas_3d.json & gpu_pfas_3d.json
        self.cpu_area_gt4 = telemetry["cpu_area_gt4"].astype(np.float32)
        self.gpu_area_gt4 = telemetry["gpu_area_gt4"].astype(np.float32)

        # Upload master basemap & all 3 plume stacks to CUDA GPU
        self.master_gpu = (
            torch.from_numpy(master_basemap)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .to(device=device, dtype=torch.float32)
        )  # (1, 3, MASTER_H, MASTER_W)
        self.conc_2d_gpu = torch.from_numpy(conc_2d.astype(np.float16)).to(device=device)
        self.conc_cpu_gpu = torch.from_numpy(conc_cpu3d.astype(np.float16)).to(device=device)
        self.conc_gpu_gpu = torch.from_numpy(conc_gpu3d.astype(np.float16)).to(device=device)

        # Color tensors on GPU for blazing-fast compositing
        self.c_trace = torch.tensor(COL_PPT_TRACE, device=device, dtype=torch.float32).view(1, 3, 1, 1)
        self.c_mcl = torch.tensor(COL_PPT_MCL, device=device, dtype=torch.float32).view(1, 3, 1, 1)
        self.c_core = torch.tensor(COL_PPT_CORE, device=device, dtype=torch.float32).view(1, 3, 1, 1)

        # Pre-built pixel-center fractional coordinate ramps [0, 1] for coarse 17x15 UTM mesh
        self.tf_fwd = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:26912", always_xy=True)
        self._mesh_u = np.linspace(0.5 / MAP_W, 1.0 - 0.5 / MAP_W, 17, dtype=np.float64)
        self._mesh_v = np.linspace(0.5 / MAP_H, 1.0 - 0.5 / MAP_H, 19, dtype=np.float64)
        self._base_u = torch.linspace(0.5 / MAP_W, 1.0 - 0.5 / MAP_W, MAP_W, device=device, dtype=torch.float32)
        self._base_v = torch.linspace(0.5 / MAP_H, 1.0 - 0.5 / MAP_H, MAP_H, device=device, dtype=torch.float32)

        # Typography
        self.f_title = ImageFont.truetype(FONT_SERIF_BOLD, 30)
        self.f_subtitle = ImageFont.truetype(FONT_SANS_REG, 14)
        self.f_pill = ImageFont.truetype(FONT_SANS_BOLD, 11)
        self.f_kpi_lbl = ImageFont.truetype(FONT_SANS_BOLD, 10)
        self.f_kpi_val = ImageFont.truetype(FONT_SANS_BOLD, 21)
        self.f_kpi_val_sm = ImageFont.truetype(FONT_SANS_BOLD, 17)
        self.f_kpi_sub = ImageFont.truetype(FONT_SANS_MED, 11)

        self.f_panel_title = ImageFont.truetype(FONT_SANS_BOLD, 15)
        self.f_panel_sub = ImageFont.truetype(FONT_SANS_REG, 11)

        self.f_leg_txt = ImageFont.truetype(FONT_SANS_MED, 12)
        self.f_leg_bold = ImageFont.truetype(FONT_SANS_BOLD, 12)
        self.f_tick_yr = ImageFont.truetype(FONT_SANS_BOLD, 13)
        self.f_tick_sub = ImageFont.truetype(FONT_SANS_REG, 11)
        self.f_foot_bold = ImageFont.truetype(FONT_SANS_SEMI, 12)
        self.f_foot_reg = ImageFont.truetype(FONT_SANS_REG, 12)
        self.f_micro = ImageFont.truetype(FONT_SANS_SEMI, 11)
        self.f_badge = ImageFont.truetype(FONT_SANS_BOLD, 11)

        # Crisp minimal map labels (compact for 612 px panels -> ZERO collisions!)
        self.f_town = ImageFont.truetype(FONT_SERIF_BOLD, 14)
        self.f_major = ImageFont.truetype(FONT_SANS_BOLD, 12)
        self.f_sub = ImageFont.truetype(FONT_SANS_SEMI, 11)
        self.f_road = ImageFont.truetype(FONT_SANS_MED, 10)
        self.f_hwy = ImageFont.truetype(FONT_SANS_BOLD, 10)
        self.f_butte = ImageFont.truetype(FONT_SERIF_ITALIC, 10)

        self.lbl_snake = make_rotated_label_img(
            "Snake R.", FONT_SERIF_ITALIC, 11, 63.0, (34, 78, 106, 245)
        )
        self.lbl_gv = make_rotated_label_img(
            "Gros Ventre R.", FONT_SERIF_ITALIC, 10, 17.0, (44, 88, 116, 230)
        )

        self.static_shell = self._build_static_shell()

    def _build_static_shell(self) -> Image.Image:
        img = Image.new("RGB", (CANVAS_W, CANVAS_H), COL_PAPER)
        draw = ImageDraw.Draw(img)

        # Top Header Strip (y: 0..108)
        draw.text(
            (28, 14),
            "Jackson Hole Airport PFAS Plume — 3-Model Comparison",
            font=self.f_title,
            fill=COL_INK,
            anchor="la",
        )
        draw.text(
            (28, 53),
            "1979–2023 AFFF Releases → Today (2026) → 10-Year Outlook (2036) · Identical Valley Geography & Timeline",
            font=self.f_subtitle,
            fill=COL_INK_MUTED,
            anchor="la",
        )

        # Panel Sub-Header Strips (y: 118..170, 52 px tall)
        t = self.telemetry
        panel_subtitles = [
            PANEL_SPECS[0]["subtitle"],
            (
                f"6-layer GWF+GWT+IST · 100 m TVD · {t['cpu_gwt_s'] / 60.0:.1f} min CPU · "
                f"11/11 wells · MedAE {t['cpu_medae_ft']:.2f} ft"
            ),
            (
                f"Blackwell Spatial-K (CV {t['gpu_val_medae_ft']:.2f} ft, {t['gpu_cv_imp_pct']:.1f}%) · "
                f"50 m 2M · {t['gpu_transport_s']:.1f} s ({t['speedup_x']}×) · 11/11 · MedAE {t['gpu_all_medae_ft']:.2f} ft"
            ),
        ]
        for px0, spec, sub_txt in zip(PANEL_XS, PANEL_SPECS, panel_subtitles):
            px1 = px0 + MAP_W
            draw.rectangle([px0, PANEL_Y0, px1 - 1, MAP_Y0], fill=COL_CARD, outline=COL_BORDER, width=1)
            # Left accent bar
            draw.rectangle([px0, PANEL_Y0, px0 + 5, MAP_Y0], fill=spec["accent"])
            draw.text(
                (px0 + 15, PANEL_Y0 + 9),
                spec["title"],
                font=self.f_panel_title,
                fill=COL_INK,
                anchor="la",
            )
            draw.text(
                (px0 + 15, PANEL_Y0 + 31),
                sub_txt,
                font=self.f_panel_sub,
                fill=COL_INK_MUTED,
                anchor="la",
            )

        # Shared Legend Card Base (y: 882..926, x: 28..1892)
        draw.rounded_rectangle(
            [28, LEGEND_Y0, CANVAS_W - 28, LEGEND_Y1],
            radius=6,
            fill=COL_CARD,
            outline=COL_BORDER,
            width=1,
        )
        # Draw static legend swatches on the left half (x: 42..1060)
        yc = (LEGEND_Y0 + LEGEND_Y1) // 2
        x = 42

        # Swatch 1: 0.5-4 ppt (trace)
        draw.rectangle([x, yc - 6, x + 26, yc + 6], fill=(224, 216, 238))
        for dx0 in (0, 8, 16, 22):
            draw.line([(x + dx0, yc - 6), (min(x + 26, x + dx0 + 4), yc - 6)], fill=COL_PPT_TRACE_LINE, width=1)
            draw.line([(x + dx0, yc + 6), (min(x + 26, x + dx0 + 4), yc + 6)], fill=COL_PPT_TRACE_LINE, width=1)
        draw.line([(x, yc - 6), (x, yc)], fill=COL_PPT_TRACE_LINE, width=1)
        draw.line([(x + 26, yc), (x + 26, yc + 6)], fill=COL_PPT_TRACE_LINE, width=1)
        draw.text((x + 33, yc), "0.5–4 ppt (trace)", font=self.f_leg_txt, fill=COL_INK, anchor="lm")
        x += 146

        # Swatch 2: 4-40 ppt (>EPA MCL)
        draw.rounded_rectangle([x, yc - 6, x + 26, yc + 6], radius=2, fill=COL_PPT_MCL, outline=COL_PPT_MCL_LINE, width=2)
        draw.text((x + 33, yc), "4–40 ppt (>EPA MCL)", font=self.f_leg_txt, fill=COL_INK, anchor="lm")
        x += 172

        # Swatch 3: >40 ppt (core)
        draw.rounded_rectangle([x, yc - 6, x + 26, yc + 6], radius=2, fill=COL_PPT_CORE, outline=COL_PPT_CORE_LINE, width=2)
        draw.text((x + 33, yc), ">40 ppt (core)", font=self.f_leg_txt, fill=COL_INK, anchor="lm")
        x += 130

        # Swatch 4: Observed WQMP C-5J corridor
        for dx0 in (0, 10, 20):
            draw.line([(x + dx0, yc), (x + dx0 + 6, yc)], fill=COL_CORRIDOR, width=2)
        draw.text((x + 33, yc), "Observed WQMP C-5J corridor", font=self.f_leg_txt, fill=COL_INK, anchor="lm")
        x += 224

        # Swatch 5: Active AFFF -> Oct 2023 F3 shutoff
        draw.rectangle([x, yc - 6, x + 12, yc + 6], fill=COL_PPT_CORE, outline=COL_PAPER, width=1)
        draw.rectangle([x + 15, yc - 6, x + 27, yc + 6], fill=COL_PAPER, outline=COL_MOSS, width=2)
        draw.text((x + 34, yc), "Active AFFF → Oct 2023 F3 shutoff", font=self.f_leg_txt, fill=COL_INK, anchor="lm")

        # Vertical hairline separating legend from dynamic beat takeaway
        draw.line([(972, LEGEND_Y0 + 8), (972, LEGEND_Y1 - 8)], fill=COL_BORDER, width=1)

        # Footer Attribution (y: 1036..1072)
        draw.line([(28, FOOTER_Y0 - 4), (CANVAS_W - 28, FOOTER_Y0 - 4)], fill=COL_BORDER, width=1)
        draw.text(
            (28, FOOTER_Y0 + 16),
            "Sources: USGS SIR 2013-5184 (Wright 2013), Teton County WQMP 2024 App. C-5J, JAC Trihydro (Sep 2025), WSEO Wells · RTX PRO 5000 Blackwell + USGS MODFLOW 6 v6.8.2",
            font=self.f_foot_reg,
            fill=COL_INK_MUTED,
            anchor="lm",
        )
        draw.text(
            (CANVAS_W - 28, FOOTER_Y0 + 16),
            "Teton County Water Explorer",
            font=self.f_foot_bold,
            fill=COL_RIVER,
            anchor="rm",
        )

        return img

    def _interp_quarter_weights(self, year: float) -> tuple[int, int, float, float]:
        """Return (lo_idx, hi_idx, alpha_hi, scale_mult) for smooth interpolation across 232 quarters."""
        ym = self.year_mid
        if year <= float(ym[0]):
            ramp = clamp((year - SIM_START_YR) / max(1e-6, float(ym[0]) - SIM_START_YR), 0.0, 1.0)
            return 0, 0, 0.0, ramp
        if year >= float(ym[-1]):
            n = len(ym) - 1
            return n, n, 0.0, 1.0
        hi = int(np.searchsorted(ym, year, side="right"))
        hi = max(1, min(hi, len(ym) - 1))
        lo = hi - 1
        a = clamp((year - float(ym[lo])) / max(1e-9, float(ym[hi] - ym[lo])), 0.0, 1.0)
        return lo, hi, a, 1.0

    @torch.no_grad()
    def _gpu_warp_and_composite(
        self,
        cam: CameraView,
        year: float,
    ) -> tuple[list[np.ndarray], list[np.ndarray], float, float]:
        """Warp master basemap + all 3 plume grids on CUDA GPU via F.grid_sample and
        composite the 3 calibrated concentration bands directly on GPU.

        Returns:
          - panels_rgb: list of 3 uint8 arrays (MAP_H, MAP_W, 3)
          - fields_ppt: list of 3 float32 arrays (MAP_H, MAP_W) for crisp vector contours
          - cpu_area_gt4_km2, gpu_area_gt4_km2
        """
        lo, hi, a, ramp = self._interp_quarter_weights(year)
        cpu_a4 = float((self.cpu_area_gt4[lo] * (1.0 - a) + self.cpu_area_gt4[hi] * a) * ramp)
        gpu_a4 = float((self.gpu_area_gt4[lo] * (1.0 - a) + self.gpu_area_gt4[hi] * a) * ramp)

        # 1. Warp master basemap (3400x2600) -> (1, 3, MAP_H, MAP_W) on GPU
        lon_row = cam.lon_min + self._base_u * cam.span_lon
        lat_col = cam.lat_max - self._base_v * cam.span_lat
        gx_m = ((lon_row - MASTER_LON_MIN) / (MASTER_LON_MAX - MASTER_LON_MIN)) * 2.0 - 1.0
        gy_m = ((MASTER_LAT_MAX - lat_col) / (MASTER_LAT_MAX - MASTER_LAT_MIN)) * 2.0 - 1.0
        grid_m = torch.stack(
            [gx_m.view(1, MAP_W).expand(MAP_H, MAP_W), gy_m.view(MAP_H, 1).expand(MAP_H, MAP_W)],
            dim=-1,
        ).unsqueeze(0)
        base_cam = F.grid_sample(
            self.master_gpu, grid_m, mode="bilinear", padding_mode="border", align_corners=False
        )  # (1, 3, MAP_H, MAP_W) float32 in [0..255]

        # 2. Exact WGS84 -> UTM 12N sampling grids via 19x17 pyproj mesh upsampled on GPU
        #    (sub-meter accuracy across entire Jackson Hole valley, <0.1 ms/frame)
        m_lons = cam.lon_min + self._mesh_u * cam.span_lon
        m_lats = cam.lat_max - self._mesh_v * cam.span_lat
        mlo_2d, mla_2d = np.meshgrid(m_lons, m_lats)
        mux, muy = self.tf_fwd.transform(mlo_2d, mla_2d)

        utm_coarse = torch.from_numpy(
            np.stack([mux.astype(np.float32), muy.astype(np.float32)], axis=0)
        ).unsqueeze(0).to(self.device)  # (1, 2, 19, 17)
        utm_full = F.interpolate(
            utm_coarse, size=(MAP_H, MAP_W), mode="bilinear", align_corners=True
        )  # (1, 2, MAP_H, MAP_W)
        ux_full = utm_full[:, 0]
        uy_full = utm_full[:, 1]

        # Normalized grid_sample coordinates for 50 m grids (Panels 1 & 3) and 100 m grid (Panel 2)
        x50_0, x50_1, y50_0, y50_1 = self.utm_50_bounds
        gx_50 = ((ux_full - x50_0) / (x50_1 - x50_0)) * 2.0 - 1.0
        gy_50 = ((y50_1 - uy_full) / (y50_1 - y50_0)) * 2.0 - 1.0
        grid_50 = torch.stack([gx_50, gy_50], dim=-1)  # (1, MAP_H, MAP_W, 2)

        x100_0, x100_1, y100_0, y100_1 = self.utm_100_bounds
        gx_100 = ((ux_full - x100_0) / (x100_1 - x100_0)) * 2.0 - 1.0
        gy_100 = ((y100_1 - uy_full) / (y100_1 - y100_0)) * 2.0 - 1.0
        grid_100 = torch.stack([gx_100, gy_100], dim=-1)  # (1, MAP_H, MAP_W, 2)

        # 3. Temporally interpolate all 3 plume fields on GPU & sample into camera viewport
        if lo == hi:
            f_2d_src = self.conc_2d_gpu[lo].float() * ramp
            f_cpu_src = self.conc_cpu_gpu[lo].float() * ramp
            f_gpu_src = self.conc_gpu_gpu[lo].float() * ramp
        else:
            w0, w1 = 1.0 - a, a
            f_2d_src = self.conc_2d_gpu[lo].float() * w0 + self.conc_2d_gpu[hi].float() * w1
            f_cpu_src = self.conc_cpu_gpu[lo].float() * w0 + self.conc_cpu_gpu[hi].float() * w1
            f_gpu_src = self.conc_gpu_gpu[lo].float() * w0 + self.conc_gpu_gpu[hi].float() * w1

        # Batch Panel 1 (2D) and Panel 3 (GPU 3D) in one 2-channel grid_sample call
        src_50 = torch.stack([f_2d_src, f_gpu_src], dim=0).unsqueeze(0)  # (1, 2, 680, 400)
        warped_50 = F.grid_sample(
            src_50, grid_50, mode="bilinear", padding_mode="zeros", align_corners=False
        )  # (1, 2, MAP_H, MAP_W)
        warped_cpu = F.grid_sample(
            f_cpu_src.unsqueeze(0).unsqueeze(0), grid_100, mode="bilinear", padding_mode="zeros", align_corners=False
        )  # (1, 1, MAP_H, MAP_W)

        ppt_stack = torch.clamp(
            torch.cat([warped_50[:, 0:1], warped_cpu, warped_50[:, 1:2]], dim=0),
            min=0.0,
        )  # (3, 1, MAP_H, MAP_W)

        # 4. Smooth anti-aliased 3-tier color blending on GPU (exact match to render_pfas_social.py)
        def smoothstep_t(e0: float, e1: float, x: torch.Tensor) -> torch.Tensor:
            t = torch.clamp((x - e0) / (e1 - e0), 0.0, 1.0)
            return t * t * (3.0 - 2.0 * t)

        w_trace = smoothstep_t(0.42, 0.58, ppt_stack)
        w_mcl = smoothstep_t(3.70, 4.30, ppt_stack)
        w_core = smoothstep_t(38.0, 42.0, ppt_stack)

        u_trace = torch.clamp(torch.log1p(torch.clamp(ppt_stack - 0.5, min=0.0)) / math.log1p(3.5), 0.0, 1.0)
        u_mcl = torch.clamp(torch.log1p(torch.clamp(ppt_stack - 4.0, min=0.0)) / math.log1p(36.0), 0.0, 1.0)

        a1 = (0.28 + 0.14 * u_trace) * w_trace
        a2 = (0.54 + 0.14 * u_mcl) * w_mcl
        a3 = 0.84 * w_core

        blended = base_cam.expand(3, -1, -1, -1)
        blended = blended * (1.0 - a1) + self.c_trace * a1
        blended = blended * (1.0 - a2) + self.c_mcl * a2
        blended = blended * (1.0 - a3) + self.c_core * a3

        panels_u8 = (
            torch.clamp(blended, 0.0, 255.0)
            .to(torch.uint8)
            .permute(0, 2, 3, 1)
            .contiguous()
            .cpu()
            .numpy()
        )
        ppt_np = ppt_stack.squeeze(1).contiguous().cpu().numpy()

        return [panels_u8[0], panels_u8[1], panels_u8[2]], [ppt_np[0], ppt_np[1], ppt_np[2]], cpu_a4, gpu_a4

    def _draw_contours_on_panel(
        self,
        map_rgb: np.ndarray,
        ppt: np.ndarray,
        close_small_holes: bool = False,
    ) -> None:
        pmax = float(ppt.max())
        if pmax < 0.48:
            return

        # 0.5 ppt: thin dashed outer contour
        mask_05 = (ppt >= 0.5).astype(np.uint8) * 255
        if close_small_holes:
            mask_05 = close_small_interior_holes(mask_05, max_hole_px=30)
        cnts_05, _ = cv2.findContours(mask_05, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cnts_05 = [c for c in cnts_05 if cv2.contourArea(c) >= 14.0]
        if cnts_05:
            draw_dashed_contours(
                map_rgb, cnts_05, COL_PPT_TRACE_LINE, thickness=1, dash_px=4.5, gap_px=3.5, alpha=0.72
            )

        # 4.0 ppt (>EPA MCL): solid crisp contour
        if pmax >= 4.0:
            mask_4 = (ppt >= 4.0).astype(np.uint8) * 255
            if close_small_holes:
                mask_4 = close_small_interior_holes(mask_4, max_hole_px=30)
            cnts_4, _ = cv2.findContours(mask_4, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
            cnts_4 = [c for c in cnts_4 if cv2.contourArea(c) >= 10.0]
            if cnts_4:
                ov4 = map_rgb.copy()
                cv2.drawContours(ov4, cnts_4, -1, COL_PPT_MCL_LINE, 2, lineType=cv2.LINE_AA)
                cv2.addWeighted(ov4, 0.84, map_rgb, 0.16, 0.0, dst=map_rgb)

        # 40.0 ppt (core): crisp bold contour
        if pmax >= 40.0:
            mask_40 = (ppt >= 40.0).astype(np.uint8) * 255
            if close_small_holes:
                mask_40 = close_small_interior_holes(mask_40, max_hole_px=30)
            cnts_40, _ = cv2.findContours(mask_40, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
            cnts_40 = [c for c in cnts_40 if cv2.contourArea(c) >= 6.0]
            if cnts_40:
                ov40 = map_rgb.copy()
                cv2.drawContours(ov40, cnts_40, -1, COL_PPT_CORE_LINE, 2, lineType=cv2.LINE_AA)
                cv2.addWeighted(ov40, 0.92, map_rgb, 0.08, 0.0, dst=map_rgb)

    def _draw_runway_and_source(
        self,
        map_rgb: np.ndarray,
        cam: CameraView,
        panel_idx: int,
        source_active: bool,
        time_sec: float,
        year: float,
    ) -> None:
        rx0, ry0 = cam.to_px(*RUNWAY_SOUTH)
        rx1, ry1 = cam.to_px(*RUNWAY_NORTH)
        rw_pts = np.array(
            [[int(round(rx0 * 16)), int(round(ry0 * 16))],
             [int(round(rx1 * 16)), int(round(ry1 * 16))]],
            dtype=np.int32,
        )
        rw_w = int(round(clamp(48.0 / cam.m_per_px, 3.0, 6.5)))
        cv2.polylines(map_rgb, [rw_pts], False, COL_PAPER, rw_w + 2, lineType=cv2.LINE_AA, shift=4)
        cv2.polylines(map_rgb, [rw_pts], False, (64, 72, 68), rw_w, lineType=cv2.LINE_AA, shift=4)

        if panel_idx == 0:
            # Panel 1: single-point source dot (highlights single-point vs 650 m apron!)
            sx, sy = cam.to_px(LEGACY_2D_SRC_LON, LEGACY_2D_SRC_LAT)
            col_s = COL_PPT_CORE if source_active else COL_MOSS
            cv2.circle(map_rgb, (int(round(sx * 16)), int(round(sy * 16))), 7 * 16, (255, 255, 255), -1, lineType=cv2.LINE_AA, shift=4)
            cv2.circle(map_rgb, (int(round(sx * 16)), int(round(sy * 16))), 5 * 16, col_s, -1, lineType=cv2.LINE_AA, shift=4)
        else:
            # Panels 2 & 3: full 650 m JAC apron source box
            apron_px = np.array(
                [[int(round(cam.to_px(lo, la)[0])), int(round(cam.to_px(lo, la)[1]))] for lo, la in APRON_LONLAT],
                dtype=np.int32,
            )
            sx, sy = cam.to_px(SOURCE_LON, SOURCE_LAT)
            if source_active:
                ov = map_rgb.copy()
                cv2.fillPoly(ov, [apron_px], COL_PPT_CORE, lineType=cv2.LINE_AA)
                cv2.addWeighted(ov, 0.34, map_rgb, 0.66, 0.0, dst=map_rgb)
                cv2.polylines(map_rgb, [apron_px], True, (255, 255, 255), 3, lineType=cv2.LINE_AA)
                cv2.polylines(map_rgb, [apron_px], True, COL_PPT_CORE, 2, lineType=cv2.LINE_AA)
            else:
                ov = map_rgb.copy()
                cv2.fillPoly(ov, [apron_px], COL_MOSS, lineType=cv2.LINE_AA)
                cv2.addWeighted(ov, 0.16, map_rgb, 0.84, 0.0, dst=map_rgb)
                cv2.polylines(map_rgb, [apron_px], True, (255, 255, 255), 3, lineType=cv2.LINE_AA)
                cv2.polylines(map_rgb, [apron_px], True, COL_MOSS, 2, lineType=cv2.LINE_AA)

        # Subtle synchronized pulse ring on active source or shutoff transition
        sx_p, sy_p = cam.to_px(SOURCE_LON, SOURCE_LAT)
        if source_active:
            pulse = (time_sec * 0.95) % 1.0
            rad_p = 6.0 + 13.0 * pulse
            fade_p = (1.0 - pulse) * 0.50
            p_ov = map_rgb.copy()
            cv2.circle(
                p_ov,
                (int(round(sx_p * 16)), int(round(sy_p * 16))),
                int(round(rad_p * 16)),
                COL_PPT_MCL,
                2,
                lineType=cv2.LINE_AA,
                shift=4,
            )
            cv2.addWeighted(p_ov, fade_p, map_rgb, 1.0 - fade_p, 0.0, dst=map_rgb)
        else:
            dt_shut = year - SIM_SHUTOFF_YR
            if 0.0 <= dt_shut < 1.2:
                u_s = dt_shut / 1.2
                rad_s = 6.5 + 16.0 * u_s
                p_ov = map_rgb.copy()
                cv2.circle(
                    p_ov,
                    (int(round(sx_p * 16)), int(round(sy_p * 16))),
                    int(round(rad_s * 16)),
                    COL_MOSS,
                    2,
                    lineType=cv2.LINE_AA,
                    shift=4,
                )
                cv2.addWeighted(p_ov, 0.62 * (1.0 - u_s), map_rgb, 1.0 - 0.62 * (1.0 - u_s), 0.0, dst=map_rgb)

    def _draw_panel_landmarks(
        self,
        pil_map: Image.Image,
        cam: CameraView,
        panel_idx: int,
        year: float,
        cpu_a4: float,
        gpu_a4: float,
    ) -> None:
        """Render clean, minimal, ZERO-overlap shared landmarks on each 612x700 panel."""
        mdraw = ImageDraw.Draw(pil_map)
        sp = cam.span_lat

        def in_safe(x: float, y: float, mx: float = 18.0, my: float = 16.0) -> bool:
            return mx <= x <= MAP_W - mx and my <= y <= MAP_H - my

        def paste_rot(lbl_img: Image.Image, lon: float, lat: float) -> None:
            cx, cy = cam.to_px(lon, lat)
            if not in_safe(cx, cy, 26.0, 22.0):
                return
            pil_map.paste(lbl_img, (int(round(cx - lbl_img.width / 2)), int(round(cy - lbl_img.height / 2))), lbl_img)

        # 1. JAC (cleanly right of Runway 01/19)
        ax, ay = cam.to_px(-110.7310, 43.6115)
        if in_safe(ax, ay, 10.0, 14.0):
            draw_halo_text(mdraw, (ax, ay), "JAC", self.f_major, COL_INK, halo_w=3, anchor="lm")
            if sp <= 0.140:
                draw_halo_text(mdraw, (ax, ay + 13), "Runway 01/19", self.f_road, COL_INK_MUTED, halo_w=2, anchor="lm")

        # 2. Tight-zoom neighborhood anchor (Golf & Tennis only when zoomed in)
        if sp <= 0.130:
            gx, gy = cam.to_px(-110.7480, 43.5782)
            if in_safe(gx, gy, 24.0, 18.0):
                draw_halo_text(mdraw, (gx, gy), "JH Golf & Tennis", self.f_road, (58, 65, 60), halo_w=2, anchor="lm")

        # 3. Snake R. rotated river label (placed west of river, clear of plume)
        sr_lat = 43.5910 if sp < 0.085 else (43.5760 if sp < 0.165 else 43.5680)
        sr_lon = -110.7830 if sp < 0.085 else (-110.8050 if sp < 0.165 else -110.8180)
        paste_rot(self.lbl_snake, sr_lon, sr_lat)

        if 0.090 <= sp <= 0.160:
            paste_rot(self.lbl_gv, -110.7280, 43.5635)

        # 4. GV Confl. (Gros Ventre Confluence dot + compact label cleanly east)
        cfx, cfy = cam.to_px(-110.79962, 43.54474)
        if in_safe(cfx, cfy, 20.0, 20.0):
            mdraw.ellipse([cfx - 4.0, cfy - 4.0, cfx + 4.0, cfy + 4.0], fill=COL_PAPER)
            mdraw.ellipse([cfx - 2.6, cfy - 2.6, cfx + 2.6, cfy + 2.6], fill=COL_RIVER)
            lx_g, ly_g = cam.to_px(-110.7850, 43.5425)
            if in_safe(lx_g, ly_g, 16.0, 18.0):
                mdraw.line([(cfx + 3, cfy + 1), (lx_g - 3, ly_g)], fill=(78, 114, 138), width=1)
                draw_halo_text(mdraw, (lx_g, ly_g), "GV Confl.", self.f_sub, COL_RIVER, halo_w=3, anchor="lm")

        # 5. West Gros Ventre Butte (italic serif, cleanly placed on butte ridge — key story feature!)
        if sp >= 0.135:
            bx, by = cam.to_px(-110.7990, 43.5110)
            if in_safe(bx, by, 24.0, 18.0):
                draw_halo_text(mdraw, (bx, by), "W. GV Butte", self.f_butte, (82, 78, 68), halo_w=2, anchor="lm")

        # 6. Wilson + WY-22 / Wilson Bridge
        if sp >= 0.160:
            # Wilson dot + label cleanly west
            wlx, wly = cam.to_px(-110.8755, 43.4998)
            if in_safe(wlx, wly, 22.0, 18.0):
                mdraw.ellipse([wlx - 4.0, wly - 4.0, wlx + 4.0, wly + 4.0], fill=COL_PAPER)
                mdraw.ellipse([wlx - 2.6, wly - 2.6, wlx + 2.6, wly + 2.6], fill=COL_INK_MUTED)
                draw_halo_text(mdraw, (wlx - 8, wly - 2), "Wilson", self.f_major, COL_INK, halo_w=3, anchor="rm")

            # WY-22 small highway pill near Wilson Bridge
            wbx, wby = cam.to_px(-110.8415, 43.5015)
            if in_safe(wbx, wby, 28.0, 20.0):
                mdraw.ellipse([wbx - 3.0, wby - 3.0, wbx + 3.0, wby + 3.0], fill=COL_PAPER)
                mdraw.ellipse([wbx - 2.0, wby - 2.0, wbx + 2.0, wby + 2.0], fill=(86, 92, 88))
                hx, hy = wbx - 22, wby - 15
                mdraw.rounded_rectangle(
                    [hx - 19, hy - 8, hx + 19, hy + 8],
                    radius=3,
                    fill=(252, 251, 248),
                    outline=(155, 149, 138),
                    width=1,
                )
                mdraw.text((hx, hy), "WY-22", font=self.f_hwy, fill=(76, 74, 68), anchor="mm")

        # 7. South Park (revealed at widest 2026->2036 zoom)
        if sp >= 0.195:
            spx, spy = cam.to_px(-110.7885, 43.4175)
            if in_safe(spx, spy, 22.0, 22.0):
                mdraw.ellipse([spx - 4.0, spy - 4.0, spx + 4.0, spy + 4.0], fill=COL_PAPER)
                mdraw.ellipse([spx - 2.6, spy - 2.6, spx + 2.6, spy + 2.6], fill=COL_INK_MUTED)
                draw_halo_text(mdraw, (spx + 8, spy), "South Park", self.f_major, COL_INK, halo_w=3, anchor="lm")

        # 8. Town of Jackson (prominently & cleanly visible on the right in 2023->2036!)
        if sp >= 0.155:
            jx, jy = cam.to_px(-110.7624, 43.4799)
            if in_safe(jx, jy, 24.0, 22.0):
                mdraw.ellipse([jx - 6.0, jy - 6.0, jx + 6.0, jy + 6.0], fill=COL_PAPER)
                mdraw.ellipse([jx - 4.4, jy - 4.4, jx + 4.4, jy + 4.4], fill=COL_INK)
                mdraw.ellipse([jx - 1.6, jy - 1.6, jx + 1.6, jy + 1.6], fill=COL_CARD)
                draw_halo_text(mdraw, (jx + 9, jy - 2), "Jackson", self.f_town, COL_INK, halo_w=3, anchor="lm")
                draw_halo_text(mdraw, (jx + 9, jy + 12), "Clear of plume", self.f_road, COL_MOSS, halo_w=2, anchor="lm")

        # 9. Crisp compact per-panel metric badge at bottom-right (SE corner is completely clear of plume & labels!)
        if panel_idx == 0:
            b_txt = "Rel. density · Stalls at Butte" if year >= 1994.0 else "Rel. density · Single-pt 2D"
            b_col = (92, 86, 78)
        elif panel_idx == 1:
            b_txt = f">4 ppt: {cpu_a4:.1f} km² · 100 m"
            b_col = COL_RIVER
        else:
            b_txt = f">4 ppt: {gpu_a4:.1f} km² · 50 m"
            b_col = COL_PPT_MCL

        bw = int(mdraw.textlength(b_txt, font=self.f_badge)) + 16
        bh = 24
        badge = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
        bd = ImageDraw.Draw(badge)
        bd.rounded_rectangle(
            [0, 0, bw - 1, bh - 1],
            radius=5,
            fill=(247, 246, 242, 232),
            outline=(198, 194, 184, 245),
            width=1,
        )
        bd.text((bw // 2, bh // 2), b_txt, font=self.f_badge, fill=(*b_col, 255), anchor="mm")
        pil_map.paste(badge, (MAP_W - bw - 10, MAP_H - bh - 10), badge)

    def _build_dynamic_scalebar(self, cam: CameraView) -> Image.Image:
        """Crisp compact dynamic scale bar for Panel 1 bottom-left."""
        if cam.mile_px >= 95.0:
            miles_total = 1.0
            mid_lbl, end_lbl = "0.5", "1 mi"
        elif cam.mile_px >= 50.0:
            miles_total = 2.0
            mid_lbl, end_lbl = "1", "2 mi"
        else:
            miles_total = 4.0
            mid_lbl, end_lbl = "2", "4 mi"

        bar_px = int(round(cam.mile_px * miles_total))
        bar_px = max(86, min(168, bar_px))
        w = bar_px + 54
        h = 36
        card = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(card)
        d.rounded_rectangle(
            [0, 0, w - 1, h - 1],
            radius=5,
            fill=(247, 246, 242, 234),
            outline=(198, 194, 184, 248),
            width=1,
        )
        bx0, by0 = 10, 21
        half = bar_px // 2
        d.rectangle([bx0, by0, bx0 + half, by0 + 5], fill=(29, 35, 32, 255))
        d.rectangle([bx0 + half, by0, bx0 + bar_px, by0 + 5], fill=(247, 246, 242, 255), outline=(29, 35, 32, 255), width=1)
        d.text((bx0, 10), "0", font=self.f_micro, fill=(29, 35, 32, 255), anchor="lm")
        d.text((bx0 + half, 10), mid_lbl, font=self.f_micro, fill=(90, 99, 93, 255), anchor="mm")
        d.text((bx0 + bar_px, 10), end_lbl, font=self.f_micro, fill=(29, 35, 32, 255), anchor="rm")

        nx = bx0 + bar_px + 22
        d.polygon([(nx, 5), (nx - 4, 17), (nx, 14), (nx + 4, 17)], fill=(29, 35, 32, 255))
        d.text((nx, 26), "N", font=self.f_kpi_lbl, fill=(29, 35, 32, 255), anchor="mm")
        return card

    def render_frame(self, frame_idx: int) -> np.ndarray:
        time_sec = frame_idx / FPS
        year = frame_to_calendar_year(frame_idx)
        cam = camera_for_time(time_sec)
        source_active = year < SIM_SHUTOFF_YR - 1e-4

        # 1. GPU warp & composite all 3 panels simultaneously
        panels_rgb, fields_ppt, cpu_a4, gpu_a4 = self._gpu_warp_and_composite(cam, year)

        # Shared WQMP C-5J corridor polygon in camera pixel space
        corr_alpha = 0.34 + 0.40 * smoothstep(1982.0, 1992.0, year)
        corridor_px = [cam.to_px(lo, la) for lo, la in WQMP_CORRIDOR_LONLAT]

        canvas = self.static_shell.copy()

        # 2. Vector overlays & landmarks per panel
        for pi in range(3):
            map_rgb = panels_rgb[pi]
            self._draw_contours_on_panel(map_rgb, fields_ppt[pi], close_small_holes=(pi in (1, 2)))
            draw_dashed_polygon(
                map_rgb, corridor_px, COL_CORRIDOR, thickness=2, dash_px=6.5, gap_px=5.0, alpha=corr_alpha
            )
            self._draw_runway_and_source(map_rgb, cam, pi, source_active, time_sec, year)
            pil_map = Image.fromarray(map_rgb, mode="RGB")
            self._draw_panel_landmarks(pil_map, cam, pi, year, cpu_a4, gpu_a4)
            if pi == 0:
                sb = self._build_dynamic_scalebar(cam)
                pil_map.paste(sb, (10, MAP_H - sb.height - 10), sb)
            canvas.paste(pil_map, (PANEL_XS[pi], MAP_Y0))

        draw = ImageDraw.Draw(canvas)

        # Crisp panel borders around all 3 panels
        for px0 in PANEL_XS:
            draw.rectangle([px0, PANEL_Y0, px0 + MAP_W - 1, PANEL_Y1 - 1], outline=COL_BORDER_DARK, width=1)
            draw.line([(px0, MAP_Y0), (px0 + MAP_W - 1, MAP_Y0)], fill=COL_BORDER, width=1)

        # 3. Header Left Phase Pill + Synchronized Note (y: 78..100)
        pill_txt, pill_col = get_phase_pill(year)
        pill_w = int(draw.textlength(pill_txt, font=self.f_pill)) + 18
        draw.rounded_rectangle([28, 79, 28 + pill_w, 101], radius=4, fill=pill_col)
        draw.text((28 + pill_w / 2, 90), pill_txt, font=self.f_pill, fill=(255, 255, 255), anchor="mm")
        draw.text(
            (28 + pill_w + 12, 90),
            "Same 10 m 3DEP DEM · Same Synchronized Camera · Exact 0.5 / 4.0 / 40.0 ppt Scale (Panels 2 & 3)",
            font=self.f_foot_reg,
            fill=COL_INK_MUTED,
            anchor="lm",
        )

        # 4. Header Right Shared KPI Pill: YEAR | AFFF SOURCE | SCALE (x: 1324..1892, y: 14..98)
        kpi_x0, kpi_y0, kpi_x1, kpi_y1 = 1324, 14, CANVAS_W - 28, 98
        draw.rounded_rectangle(
            [kpi_x0, kpi_y0, kpi_x1, kpi_y1],
            radius=8,
            fill=COL_CARD,
            outline=COL_BORDER,
            width=1,
        )
        col_bounds = [kpi_x0, kpi_x0 + 158, kpi_x0 + 394, kpi_x1]
        for vx in col_bounds[1:-1]:
            draw.line([(vx, kpi_y0 + 12), (vx, kpi_y1 - 12)], fill=(232, 229, 222), width=1)

        # Cell 1: YEAR (strictly 4-digit year + sub-tag)
        cx1 = 0.5 * (col_bounds[0] + col_bounds[1])
        yr_str, yr_sub, yr_col, yr_sub_col = format_year_kpi(year)
        draw.text((cx1, kpi_y0 + 18), "YEAR", font=self.f_kpi_lbl, fill=COL_INK_MUTED, anchor="mm")
        draw.text((cx1, kpi_y0 + 44), yr_str, font=self.f_kpi_val, fill=yr_col, anchor="mm")
        draw.text((cx1, kpi_y0 + 68), yr_sub, font=self.f_kpi_lbl, fill=yr_sub_col, anchor="mm")

        # Cell 2: AFFF SOURCE
        cx2 = 0.5 * (col_bounds[1] + col_bounds[2])
        draw.text((cx2, kpi_y0 + 18), "AFFF SOURCE", font=self.f_kpi_lbl, fill=COL_INK_MUTED, anchor="mm")
        if source_active:
            src_main = "Active"
            src_sub = "Active 1979–2023" if year < SIM_SPRAY_HALT_YR else "Closed-loop 2022 (35%)"
            src_col = COL_PPT_CORE
        else:
            src_main = "Stopped"
            src_sub = "Stopped Oct 2023 (F3)"
            src_col = COL_MOSS
        draw.text((cx2, kpi_y0 + 44), src_main, font=self.f_kpi_val_sm, fill=src_col, anchor="mm")
        draw.text((cx2, kpi_y0 + 68), src_sub, font=self.f_kpi_sub, fill=COL_INK_MUTED, anchor="mm")

        # Cell 3: SCALE (live dynamic synchronized view width + era zoom)
        cx3 = 0.5 * (col_bounds[2] + col_bounds[3])
        draw.text((cx3, kpi_y0 + 18), "SCALE", font=self.f_kpi_lbl, fill=COL_INK_MUTED, anchor="mm")
        scale_val = f"{cam.width_mi:.1f} mi wide"
        if cam.span_lat <= 0.080:
            scale_sub = "JAC Apron (Tight)"
        elif cam.span_lat <= 0.165:
            scale_sub = "Mid Corridor"
        else:
            scale_sub = "South Valley + Jackson"
        draw.text((cx3, kpi_y0 + 44), scale_val, font=self.f_kpi_val_sm, fill=COL_INK, anchor="mm")
        draw.text((cx3, kpi_y0 + 68), scale_sub, font=self.f_kpi_sub, fill=COL_INK_MUTED, anchor="mm")

        # 5. Dynamic Beat Takeaway on Right Half of Shared Legend Strip (x: 986..1880, y: 882..926)
        era_tag, era_msg, era_col = get_era_takeaway(year, self.telemetry)
        yc = (LEGEND_Y0 + LEGEND_Y1) // 2
        et_w = int(draw.textlength(era_tag, font=self.f_pill)) + 14
        draw.rounded_rectangle([986, yc - 10, 986 + et_w, yc + 10], radius=4, fill=era_col)
        draw.text((986 + et_w / 2, yc), era_tag, font=self.f_pill, fill=(255, 255, 255), anchor="mm")
        draw.text((986 + et_w + 10, yc), era_msg, font=self.f_leg_txt, fill=COL_INK, anchor="lm")

        # 6. Shared Linear Calendar Timeline (y: 938..1026, strictly 4-digit years only!)
        bx0, bx1 = 56, CANVAS_W - 56
        by = 978
        bar_w = bx1 - bx0

        x_shut = bx0 + calendar_year_to_bar_u(SIM_SHUTOFF_YR) * bar_w
        x_today = bx0 + calendar_year_to_bar_u(SIM_TODAY_YR) * bar_w
        x_now = bx0 + calendar_year_to_bar_u(year) * bar_w

        # AFFF active span
        draw.rounded_rectangle(
            [bx0, by - 6, int(round(x_shut)), by + 6],
            radius=3,
            fill=(232, 224, 244),
            outline=(176, 156, 206),
            width=1,
        )
        draw.text((bx0, by - 18), "AFFF active (1979–2023)", font=self.f_foot_bold, fill=COL_PPT_CORE, anchor="lm")

        # Outlook span (2026 -> 2036)
        draw.rounded_rectangle(
            [int(round(x_today)), by - 4, bx1, by + 4],
            radius=2,
            fill=(228, 236, 241),
        )
        draw.text((bx1, by - 18), "10-Year Outlook (2036) →", font=self.f_foot_bold, fill=COL_RIVER, anchor="rm")

        # Post-shutoff track (2023 -> 2026)
        draw.rounded_rectangle([int(round(x_shut)), by - 2, int(round(x_today)), by + 2], radius=2, fill=(214, 210, 200))

        # Progress fill
        if x_now > bx0 + 2:
            x_seg1 = min(x_now, x_shut)
            draw.rounded_rectangle([bx0, by - 2, int(round(x_seg1)), by + 2], radius=2, fill=COL_PPT_MCL)
            if x_now > x_shut:
                x_seg2 = min(x_now, x_today)
                draw.rounded_rectangle([int(round(x_shut)), by - 2, int(round(x_seg2)), by + 2], radius=2, fill=COL_MOSS)
            if x_now > x_today:
                draw.rounded_rectangle([int(round(x_today)), by - 2, int(round(x_now)), by + 2], radius=2, fill=COL_RIVER)

        # Bold terracotta TODAY marker & badge
        draw.line([(x_today, by - 12), (x_today, by + 11)], fill=COL_WELL_HIT, width=3)
        tb_w = int(draw.textlength("TODAY", font=self.f_pill)) + 16
        tb_x0 = int(round(x_today - tb_w / 2))
        tb_y0 = by - 35
        tb_x1 = tb_x0 + tb_w
        tb_y1 = by - 16
        draw.rounded_rectangle([tb_x0, tb_y0, tb_x1, tb_y1], radius=4, fill=COL_WELL_HIT)
        draw.polygon([(x_today, by - 11), (x_today - 5, tb_y1), (x_today + 5, tb_y1)], fill=COL_WELL_HIT)
        draw.text((x_today, (tb_y0 + tb_y1) * 0.5), "TODAY", font=self.f_pill, fill=(255, 255, 255), anchor="mm")

        # Animated pulse ring around TODAY during 2026 arrival & hold
        if 15.65 <= time_sec <= 17.05:
            u_t = (time_sec - 15.65) / 1.40
            ring_r = 9.0 + 14.0 * u_t
            ring_alpha = math.sin(u_t * math.pi)
            if ring_alpha > 0.05:
                ov_t = Image.new("RGBA", (CANVAS_W, CANVAS_H), (0, 0, 0, 0))
                od = ImageDraw.Draw(ov_t)
                od.ellipse(
                    [x_today - ring_r, by - ring_r, x_today + ring_r, by + ring_r],
                    outline=(*COL_WELL_HIT, int(round(210 * ring_alpha))),
                    width=2,
                )
                canvas = Image.alpha_composite(canvas.convert("RGBA"), ov_t).convert("RGB")
                draw = ImageDraw.Draw(canvas)

        # Strictly 4-digit year ticks
        ticks = [
            (SIM_START_YR, "1979", "Sim starts", "la", 0.0, COL_PPT_CORE),
            (1995.00, "1995", "", "ma", 0.0, COL_PPT_CORE),
            (2010.00, "2010", "", "ma", 0.0, COL_PPT_CORE),
            (SIM_SHUTOFF_YR, "2023", "Stopped", "ma", -4.0, COL_MOSS),
            (SIM_TODAY_YR, "2026", "TODAY", "ma", 4.0, COL_WELL_HIT),
            (SIM_END_YR, "2036", "Outlook", "ra", 0.0, COL_RIVER),
        ]
        for t_yr, yr_lbl, sub_lbl, anc, x_nudge, accent_c in ticks:
            tx = bx0 + calendar_year_to_bar_u(t_yr) * bar_w
            is_today_tick = abs(t_yr - SIM_TODAY_YR) < 0.05
            reached = year >= t_yr - 0.05
            if not is_today_tick:
                t_col = accent_c if reached else (165, 160, 150)
                draw.line([(tx, by - 7), (tx, by + 7)], fill=t_col, width=2 if reached else 1)

            yr_fill = (
                COL_WELL_HIT
                if is_today_tick
                else (accent_c if (reached and abs(t_yr - SIM_SHUTOFF_YR) < 0.05) else (COL_INK if reached else COL_INK_MUTED))
            )
            sub_fill = COL_WELL_HIT if is_today_tick else (COL_INK_MUTED if reached else COL_INK_LIGHT)
            draw.text((tx + x_nudge, by + 14), yr_lbl, font=self.f_tick_yr, fill=yr_fill, anchor=anc)
            if sub_lbl:
                draw.text((tx + x_nudge, by + 30), sub_lbl, font=self.f_tick_sub, fill=sub_fill, anchor=anc)

        # Crisp playhead marker
        _, ph_col = get_phase_pill(year)
        r_ph = 7
        draw.ellipse([x_now - r_ph - 2, by - r_ph - 2, x_now + r_ph + 2, by + r_ph + 2], fill=COL_PAPER)
        draw.ellipse([x_now - r_ph, by - r_ph, x_now + r_ph, by + r_ph], fill=ph_col)
        draw.ellipse([x_now - 2.5, by - 2.5, x_now + 2.5, by + 2.5], fill=COL_CARD)

        return np.array(canvas, dtype=np.uint8)


# ---------------------------------------------------------------------------
# GIF 2-Pass Palette Encoder (<= 10 MB)
# ---------------------------------------------------------------------------

def encode_gif_from_mp4(mp4_path: Path, gif_path: Path) -> tuple[int, int, int]:
    """Encode crisp 2-pass palette GIF at 960x540 or 800x450 (or 720x405 fallback),
    6-8 fps, tuned cleanly <= 10 MB."""
    configs = [
        (960, 540, 8, 64, "none"),
        (960, 540, 6, 48, "none"),
        (800, 450, 8, 48, "none"),
        (800, 450, 6, 48, "none"),
        (800, 450, 6, 32, "none"),
        (800, 450, 6, 24, "none"),
        (720, 405, 6, 32, "none"),
    ]
    with tempfile.TemporaryDirectory() as tmpd:
        palette_path = Path(tmpd) / "palette_3way.png"
        for width, height, fps, max_colors, dither in configs:
            vf_pal = f"fps={fps},scale={width}:{height}:flags=lanczos,palettegen=max_colors={max_colors}:stats_mode=diff"
            subprocess.run(
                [
                    FFMPEG_BIN, "-y", "-v", "warning",
                    "-i", str(mp4_path),
                    "-vf", vf_pal,
                    "-frames:v", "1", "-update", "1",
                    str(palette_path),
                ],
                check=True,
            )
            lavfi = (
                f"fps={fps},scale={width}:{height}:flags=lanczos[x];"
                f"[x][1:v]paletteuse=dither={dither}:diff_mode=rectangle"
            )
            subprocess.run(
                [
                    FFMPEG_BIN, "-y", "-v", "warning",
                    "-i", str(mp4_path),
                    "-i", str(palette_path),
                    "-lavfi", lavfi,
                    "-loop", "0",
                    str(gif_path),
                ],
                check=True,
            )
            size_mb = gif_path.stat().st_size / (1024 * 1024)
            print(f"    GIF pass ({width}x{height}, {fps}fps, {max_colors} colors): {size_mb:.2f} MB", flush=True)
            if size_mb <= 9.6:
                return width, height, fps
    return configs[-1][0], configs[-1][1], configs[-1][2]


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Render 3-way synchronized PFAS model comparison (GPU + NVENC)")
    parser.add_argument("--qa-only", action="store_true", help="Render only the 4 QA frames for fast visual inspection")
    parser.add_argument("--gif-only", action="store_true", help="Re-encode GIF from existing MP4")
    args = parser.parse_args()

    if args.gif_only:
        t_gif = time.time()
        gif_w, gif_h, gif_fps = encode_gif_from_mp4(OUT_MP4, OUT_GIF)
        print(
            f"GIF written ({gif_w}x{gif_h} @ {gif_fps} fps in {time.time() - t_gif:.1f}s): "
            f"{OUT_GIF} ({OUT_GIF.stat().st_size / (1024 * 1024):.2f} MB)",
            flush=True,
        )
        return

    t0 = time.time()
    MEDIA_DIR.mkdir(parents=True, exist_ok=True)
    QA_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"1/5 Loading all 3 PFAS model datasets on {dev_name}...", flush=True)

    # Load dynamic telemetry from audited data/mf6_pfas_3d.json & data/gpu_pfas_3d.json
    telemetry = load_model_telemetry()
    print(
        f"    Telemetry loaded: 2026 >4 ppt CPU={telemetry['cpu_2026_km2']:.2f} vs GPU={telemetry['gpu_2026_km2']:.2f} km² | "
        f"2036 CPU={telemetry['cpu_2036_km2']:.2f} vs GPU={telemetry['gpu_2036_km2']:.2f} km² | "
        f"GPU speedup={telemetry['speedup_x']}× ({telemetry['gpu_transport_s']:.1f}s) | "
        f"unseen CV={telemetry['gpu_val_medae_ft']:.2f} ft",
        flush=True,
    )

    # Panel 3: GPU 3D Spatial-K + 2M RWPT+IST (232, 680, 400) @ 50 m — apples-to-apples conc_l1_l2_l3_max_ppt
    z_gpu = np.load(GPU_3D_NPZ_PATH)
    conc_gpu_raw = z_gpu["conc_l1_l2_l3_max_ppt"]  # (232, 680, 400) float16
    year_mid = z_gpu["year_mid"].astype(np.float64)
    x50_min, x50_max = float(z_gpu["x_min"]), float(z_gpu["x_max"])
    y50_min, y50_max = float(z_gpu["y_min"]), float(z_gpu["y_max"])
    dx50 = float(z_gpu["dx"])
    gh50, gw50 = conc_gpu_raw.shape[1], conc_gpu_raw.shape[2]

    conc_gpu_sm = np.empty((len(year_mid), gh50, gw50), dtype=np.float32)
    for qi in range(len(year_mid)):
        c_f = conc_gpu_raw[qi].astype(np.float32)
        conc_gpu_sm[qi] = gaussian_filter(c_f, sigma=0.65)
    print(f"    GPU 3D loaded (conc_l1_l2_l3_max_ppt): {conc_gpu_sm.shape} ({dx50:.0f} m UTM)", flush=True)

    # Panel 2: CPU 3D MODFLOW 6 Zone-K GWF+GWT+IST (233, 490, 355) @ 100 m -> SP 2..233 = indices 1..232
    z_cpu = np.load(CPU_GWT_NPZ_PATH)
    conc_cpu_raw = z_cpu["conc_l1_l2_l3_max_ppt"][1:].astype(np.float32)  # (232, 490, 355)
    xc_cpu = z_cpu["xc"].astype(np.float64)
    yc_cpu = z_cpu["yc"].astype(np.float64)
    dx100 = float(xc_cpu[1] - xc_cpu[0])
    x100_min, x100_max = float(xc_cpu[0] - 0.5 * dx100), float(xc_cpu[-1] + 0.5 * dx100)
    y100_min, y100_max = float(yc_cpu[-1] - 0.5 * dx100), float(yc_cpu[0] + 0.5 * dx100)
    conc_cpu_sm = np.empty_like(conc_cpu_raw)
    for qi in range(conc_cpu_raw.shape[0]):
        conc_cpu_sm[qi] = gaussian_filter(conc_cpu_raw[qi], sigma=0.45)
    print(f"    CPU 3D MF6 loaded (conc_l1_l2_l3_max_ppt): {conc_cpu_sm.shape} ({dx100:.0f} m UTM)", flush=True)

    # Panel 1: Legacy 2D Steady-State Darcy RWPT replayed directly on GPU from flow_field_2d.bin
    conc_2d_sm, legacy_meta = simulate_legacy_2d_quarterly_gpu(
        year_mid_target=year_mid,
        utm_x_min=x50_min,
        utm_x_max=x50_max,
        utm_y_min=y50_min,
        utm_y_max=y50_max,
        utm_dx=dx50,
        gh=gh50,
        gw=gw50,
        device=device,
    )

    print("2/5 Building 3400x2600 10 m 3DEP DEM master basemap (rivers, creeks, Teton County roads)...", flush=True)
    master_basemap = build_master_basemap(legacy_meta)
    print(f"    Master basemap ready: {master_basemap.shape}", flush=True)

    renderer = ThreeWayComparisonRenderer(
        master_basemap=master_basemap,
        conc_2d=conc_2d_sm,
        conc_cpu3d=conc_cpu_sm,
        conc_gpu3d=conc_gpu_sm,
        telemetry=telemetry,
        year_mid=year_mid,
        utm_50_bounds=(x50_min, x50_max, y50_min, y50_max),
        utm_100_bounds=(x100_min, x100_max, y100_min, y100_max),
        device=device,
    )

    qa_frames = {
        22: QA_DIR / "3way_1980.png",
        405: QA_DIR / "3way_2023.png",
        488: QA_DIR / "3way_2026_today.png",
        690: QA_DIR / "3way_2036_jackson.png",
    }
    poster_2026_idx = 488
    poster_2036_idx = 690

    if args.qa_only:
        print("3/5 (--qa-only) Rendering 4 QA frames for visual inspection...", flush=True)
        for fidx, out_p in qa_frames.items():
            yr = frame_to_calendar_year(fidx)
            cam = camera_for_time(fidx / FPS)
            frame_rgb = renderer.render_frame(fidx)
            Image.fromarray(frame_rgb, mode="RGB").save(out_p, optimize=True)
            print(
                f"    Saved {out_p.name}: f={fidx} t={fidx/FPS:.2f}s yr={yr:.2f} "
                f"cam=({cam.lon_c:.4f}, {cam.lat_c:.4f}, span_lat={cam.span_lat:.3f}, w={cam.width_mi:.1f}mi)",
                flush=True,
            )
        print(f"QA-only done in {time.time() - t0:.1f}s!", flush=True)
        return

    print(
        f"3/5 Rendering {NUM_FRAMES} frames ({CANVAS_W}x{CANVAS_H} @ {FPS} fps, {DURATION_SEC:.1f}s) "
        f"with GPU grid_sample + h264_nvenc -> {OUT_MP4.name}...",
        flush=True,
    )
    ffmpeg_cmd = [
        FFMPEG_BIN, "-y", "-v", "warning",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{CANVAS_W}x{CANVAS_H}",
        "-r", str(FPS),
        "-i", "-",
        "-c:v", "h264_nvenc",
        "-preset", "p6",
        "-cq", "25",
        "-g", "60",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(OUT_MP4),
    ]
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None

    t_ren = time.time()
    for fidx in range(NUM_FRAMES):
        frame_rgb = renderer.render_frame(fidx)
        proc.stdin.write(frame_rgb.tobytes())

        if fidx in qa_frames:
            Image.fromarray(frame_rgb, mode="RGB").save(qa_frames[fidx], optimize=True)
        if fidx == poster_2026_idx:
            Image.fromarray(frame_rgb, mode="RGB").save(OUT_POSTER_2026, optimize=True)
        if fidx == poster_2036_idx:
            Image.fromarray(frame_rgb, mode="RGB").save(OUT_POSTER_2036, optimize=True)

        if (fidx + 1) % 90 == 0 or fidx == NUM_FRAMES - 1:
            elapsed = time.time() - t_ren
            fps_eff = (fidx + 1) / max(1e-6, elapsed)
            print(f"    Rendered {fidx + 1}/{NUM_FRAMES} frames ({elapsed:.1f}s, {fps_eff:.1f} fps)", flush=True)

    proc.stdin.close()
    ret = proc.wait()
    nvenc_elapsed = time.time() - t_ren
    if ret != 0:
        raise RuntimeError(f"ffmpeg h264_nvenc encoding failed with exit code {ret}")
    print(
        f"    MP4 written (GPU render + h264_nvenc in {nvenc_elapsed:.1f}s): "
        f"{OUT_MP4} ({OUT_MP4.stat().st_size / (1024 * 1024):.2f} MB)",
        flush=True,
    )
    print(f"    Poster 2026: {OUT_POSTER_2026} ({OUT_POSTER_2026.stat().st_size / 1024:.1f} KB)", flush=True)
    print(f"    Poster 2036: {OUT_POSTER_2036} ({OUT_POSTER_2036.stat().st_size / 1024:.1f} KB)", flush=True)

    print(f"4/5 Encoding 2-pass palette GIF (<=10 MB) -> {OUT_GIF.name}...", flush=True)
    t_gif = time.time()
    gif_w, gif_h, gif_fps = encode_gif_from_mp4(OUT_MP4, OUT_GIF)
    print(
        f"    GIF written ({gif_w}x{gif_h} @ {gif_fps} fps in {time.time() - t_gif:.1f}s): "
        f"{OUT_GIF} ({OUT_GIF.stat().st_size / (1024 * 1024):.2f} MB)",
        flush=True,
    )

    print(f"5/5 All outputs complete in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
