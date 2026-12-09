#!/usr/bin/env python3
"""
Model 3 (Neon M3): Phone-First Animation, GIF, Poster & 3-Way Comparison Renderer
for Downtown Jackson Benzene + Active Construction Dewatering.

Reads exact outputs from run_gpu_jackson_benzene.py:
  - /hd2/cache/powjh-water-map/mf6/gpu/gpu_jackson_benzene.npz
  - /srv/work/powjh-water-map/data/gpu_jackson_benzene.json
  - /hd2/cache/powjh-water-map/dem/jh_3dep_10m.tif (10 m 3DEP DEM hillshade)
  - /hd2/cache/powjh-water-map/tetonwy/roads_shp.zip (Teton County real streets)
  - /srv/work/powjh-water-map/data/impaired_streams.geojson (Flat Creek)

Owned Outputs:
  - /srv/work/powjh-water-map/static/media/jackson_benzene.mp4          (1080x1350, 30 fps, 24 s, h264_nvenc -cq 25 -g 60)
  - /srv/work/powjh-water-map/static/media/jackson_benzene.gif          (<= 10.0 MB, 2-pass palette GIF)
  - /srv/work/powjh-water-map/static/media/jackson_benzene_dewater_2026.png (1080x1350, 400 GPM phone poster)
  - /srv/work/powjh-water-map/static/media/jackson_benzene_3way_compare.png (1920x1080, 3-panel 0 vs 150 vs 400 GPM)

Visual Standard (matching render_pfas_social.py):
  - Phone-first 1080x1350: HEADER_H=172, MAP_W=1032, MAP_H=1020, FOOTER_Y0=1192
  - 22-70 px phone-readable typography (Noto Serif Bold + Lato Bold/SemiBold)
  - ZERO explanatory callout cards, ZERO footer source/disclaimer text
  - Clean bold scenario timeline bar only in footer!

Run with /srv/work/powjh-water-map/.venv-gpu/bin/python.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import subprocess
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
from scipy.ndimage import gaussian_filter
import shapefile

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------
ROOT_DIR = Path("/srv/work/powjh-water-map")
DATA_DIR = ROOT_DIR / "data"
MEDIA_DIR = ROOT_DIR / "static" / "media"
CACHE_DIR = Path("/hd2/cache/powjh-water-map")
GPU_DIR = CACHE_DIR / "mf6" / "gpu"

BENZENE_NPZ_PATH = GPU_DIR / "gpu_jackson_benzene.npz"
BENZENE_JSON_PATH = DATA_DIR / "gpu_jackson_benzene.json"
DEM_PATH = CACHE_DIR / "dem" / "jh_3dep_10m.tif"
IMPAIRED_STREAMS_PATH = DATA_DIR / "impaired_streams.geojson"
ROADS_ZIP_PATH = CACHE_DIR / "tetonwy" / "roads_shp.zip"

OUT_MP4 = MEDIA_DIR / "jackson_benzene.mp4"
OUT_GIF = MEDIA_DIR / "jackson_benzene.gif"
OUT_POSTER = MEDIA_DIR / "jackson_benzene_dewater_2026.png"
OUT_3WAY = MEDIA_DIR / "jackson_benzene_3way_compare.png"

FFMPEG_BIN = "/usr/bin/ffmpeg"

# Phone-First Canvas Geometry (exact match to render_pfas_social.py!)
CANVAS_W = 1080
CANVAS_H = 1350
FPS = 30
DURATION_SEC = 24.0
NUM_FRAMES = int(FPS * DURATION_SEC)  # 720

PAD_X = 24
HEADER_H = 172
MAP_X0 = PAD_X
MAP_Y0 = HEADER_H
MAP_W = CANVAS_W - 2 * PAD_X  # 1032
MAP_H = 1020
MAP_X1 = MAP_X0 + MAP_W
MAP_Y1 = MAP_Y0 + MAP_H       # 1192
FOOTER_Y0 = MAP_Y1            # 1192..1350 (158 px clean scenario bar only)

# 25 m Concentration Grid UTM 12N bounds (matches run_gpu_jackson_benzene.py)
X_MIN_25 = 517000.0
X_MAX_25 = 521500.0
Y_MIN_25 = 4812000.0
Y_MAX_25 = 4816000.0
NX_25 = 180
NY_25 = 160

# Master Downtown Jackson Basemap bounds (tight high-res render around downtown Jackson)
MASTER_LON_MIN = -110.7880
MASTER_LON_MAX = -110.7420
MASTER_LAT_MIN = 43.4650
MASTER_LAT_MAX = 43.4945
MASTER_W = 2400
MASTER_H = 2200

M_TO_FT = 3.280839895013123

# Editorial Tufte Archival-Paper Palette + Crimson-Rust Benzene + Steel-Navy Drawdown
COL_PAPER = (247, 246, 242)          # #f7f6f2
COL_CARD = (255, 255, 255)           # #ffffff
COL_BORDER = (216, 213, 205)         # #d8d5cd
COL_BORDER_DARK = (186, 180, 170)    # #bab4aa
COL_INK = (29, 35, 32)               # #1d2320
COL_INK_MUTED = (88, 96, 91)         # #58605b
COL_INK_LIGHT = (122, 130, 125)      # #7a827d
COL_RIVER = (42, 96, 130)            # #2a6082
COL_MOSS = (52, 104, 70)             # #346846

# Crimson-Rust Benzene Concentration Tiers (1 / 5 / 50+ ppb)
COL_BENZ_TRACE = (235, 186, 152)     # 1-5 ppb soft warm apricot-blush
COL_BENZ_TRACE_LINE = (162, 86, 52)  # 1 ppb thin dashed contour
COL_BENZ_MCL = (196, 58, 38)         # 5-50 ppb (> EPA 5 ppb MCL) bold crimson-rust
COL_BENZ_MCL_LINE = (132, 18, 16)    # 5 ppb bold solid EPA MCL contour
COL_BENZ_CORE = (118, 16, 22)        # >50 ppb deep oxblood smear core
COL_BENZ_CORE_LINE = (72, 6, 10)     # 50 ppb crisp inner contour

# Water-Table Drawdown Contours (crisp engineering steel-navy)
COL_DD_LINE = (20, 78, 130)          # #144e82
COL_DD_BOLD = (12, 52, 94)           # #0c345e
COL_DD_TINT = (168, 204, 232)        # subtle blue drawdown cone wash

# Phase Accent Colors
COL_PHASE_AMB = (84, 92, 88)         # 0 GPM Ambient slate
COL_PHASE_150 = (198, 92, 24)        # 150 GPM Moderate burnt amber
COL_PHASE_400 = (156, 24, 24)        # 400 GPM Heavy crimson
COL_PHASE_REC = (46, 108, 74)        # Recovery moss green

# Font paths
FONT_SERIF_BOLD = "/usr/share/fonts/truetype/noto/NotoSerif-Bold.ttf"
FONT_SERIF_REG = "/usr/share/fonts/truetype/noto/NotoSerif-Regular.ttf"
FONT_SERIF_ITALIC = "/usr/share/fonts/truetype/noto/NotoSerif-Italic.ttf"
FONT_SANS_REG = "/usr/share/fonts/truetype/lato/Lato-Regular.ttf"
FONT_SANS_MED = "/usr/share/fonts/truetype/lato/Lato-Medium.ttf"
FONT_SANS_SEMI = "/usr/share/fonts/truetype/lato/Lato-Semibold.ttf"
FONT_SANS_BOLD = "/usr/share/fonts/truetype/lato/Lato-Bold.ttf"

# Key Sites (WGS84)
MOGUL_LONLAT = (-110.76298, 43.48271)
GLENWOOD_417_LONLAT = (-110.76490, 43.48520)
MILLWARD_50_LONLAT = (-110.76488, 43.47910)
JACKSON_175_LONLAT = (-110.76810, 43.48180)
HIDDEN_HOLLOW_LONLAT = (-110.76950, 43.47960)
TOWN_SQUARE_LONLAT = (-110.76240, 43.47990)
WSK_WELL_LONLAT = (-110.77492, 43.47435)
ELK_REFUGE_LONLAT = (-110.74505, 43.48309)

# Smear corridor polygon (417 N Glenwood <-> 235 N Cache / Mogul)
SMEAR_POLY_LONLAT = [
    (-110.7654, 43.4855),
    (-110.7642, 43.4856),
    (-110.7624, 43.4830),
    (-110.7626, 43.4821),
    (-110.7636, 43.4823),
    (-110.7655, 43.4848),
]


# ---------------------------------------------------------------------------
# Coordinate & Camera Helpers
# ---------------------------------------------------------------------------

def meters_per_deg_lat(lat_deg: float) -> float:
    rad = math.radians(lat_deg)
    return 111132.92 - 559.82 * math.cos(2.0 * rad) + 1.175 * math.cos(4.0 * rad)


def meters_per_deg_lon(lat_deg: float) -> float:
    rad = math.radians(lat_deg)
    return 111412.84 * math.cos(rad) - 93.5 * math.cos(3.0 * rad)


def clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else hi if v > hi else v


def smoothstep(e0: float, e1: float, x: float) -> float:
    t = clamp((x - e0) / max(1e-9, e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def smoothstep_arr(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / max(1e-9, e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


@dataclass(frozen=True)
class Viewport:
    """Isotropic 1:1 geographic viewport of arbitrary pixel size (w, h)."""
    w: int
    h: int
    lon_c: float
    lat_c: float
    span_lat: float
    span_lon: float
    lon_min: float
    lon_max: float
    lat_min: float
    lat_max: float
    m_per_px: float

    @classmethod
    def from_center(cls, w: int, h: int, lon_c: float, lat_c: float, span_lat: float) -> "Viewport":
        m_lat = meters_per_deg_lat(lat_c)
        m_lon = meters_per_deg_lon(lat_c)
        span_lon = span_lat * (w / h) * (m_lat / m_lon)
        return cls(
            w=w,
            h=h,
            lon_c=lon_c,
            lat_c=lat_c,
            span_lat=span_lat,
            span_lon=span_lon,
            lon_min=lon_c - 0.5 * span_lon,
            lon_max=lon_c + 0.5 * span_lon,
            lat_min=lat_c - 0.5 * span_lat,
            lat_max=lat_c + 0.5 * span_lat,
            m_per_px=(span_lat * m_lat) / h,
        )

    def to_px(self, lon: float, lat: float) -> tuple[float, float]:
        x = (lon - self.lon_min) / self.span_lon * self.w
        y = (self.lat_max - lat) / self.span_lat * self.h
        return x, y

    def arrays_to_px(self, lons: np.ndarray, lats: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        xs = (lons - self.lon_min) / self.span_lon * self.w
        ys = (self.lat_max - lats) / self.span_lat * self.h
        return xs, ys


def master_lonlat_to_px(lon: float, lat: float) -> tuple[float, float]:
    x = (lon - MASTER_LON_MIN) / (MASTER_LON_MAX - MASTER_LON_MIN) * MASTER_W
    y = (MASTER_LAT_MAX - lat) / (MASTER_LAT_MAX - MASTER_LAT_MIN) * MASTER_H
    return x, y


# ---------------------------------------------------------------------------
# High-Res Downtown Jackson 10 m DEM + Streets + Flat Creek Master Basemap
# ---------------------------------------------------------------------------

def build_downtown_basemap() -> tuple[np.ndarray, dict[str, list[list[tuple[float, float]]]]]:
    """Render 2400x2200 crisp Tufte archival-paper basemap of Downtown Jackson
    using USGS 3DEP 10 m DEM hillshade + 40 ft topo contours + Teton County roads + Flat Creek."""
    with rasterio.open(DEM_PATH) as src:
        win = from_bounds(MASTER_LON_MIN, MASTER_LAT_MIN, MASTER_LON_MAX, MASTER_LAT_MAX, src.transform)
        dem = src.read(1, window=win).astype(np.float32)

    dem_rs = cv2.resize(dem, (MASTER_W, MASTER_H), interpolation=cv2.INTER_CUBIC)
    dem_smooth = gaussian_filter(dem_rs, sigma=1.8)

    lat_mid = 0.5 * (MASTER_LAT_MIN + MASTER_LAT_MAX)
    m_px_x = (MASTER_LON_MAX - MASTER_LON_MIN) * meters_per_deg_lon(lat_mid) / MASTER_W
    m_px_y = (MASTER_LAT_MAX - MASTER_LAT_MIN) * meters_per_deg_lat(lat_mid) / MASTER_H

    dz_dy, dz_dx = np.gradient(dem_smooth, m_px_y, m_px_x)
    dz_dn = -dz_dy
    slope = np.arctan(np.hypot(dz_dx, dz_dn) * 1.45)
    aspect = np.arctan2(dz_dn, dz_dx)

    def calc_hs(az_deg: float, alt_deg: float) -> np.ndarray:
        az = math.radians(az_deg)
        alt = math.radians(alt_deg)
        sun_ang = math.pi / 2.0 - az
        return np.clip(
            math.sin(alt) * np.cos(slope) + math.cos(alt) * np.sin(slope) * np.cos(sun_ang - aspect),
            0.0,
            1.0,
        )

    hs = 0.72 * calc_hs(315.0, 42.0) + 0.28 * calc_hs(265.0, 35.0)
    flat_val = 0.72 * math.sin(math.radians(42.0)) + 0.28 * math.sin(math.radians(35.0))
    relief = np.clip((hs - flat_val) * 1.15, -0.45, 0.35)

    elev_ft = dem_smooth * M_TO_FT
    upland = np.clip((elev_ft - 6240.0) / 550.0, 0.0, 1.0)

    base = np.zeros((MASTER_H, MASTER_W, 3), dtype=np.float32)
    base[:, :, 0] = np.clip(246.0 - 7.0 * upland + 25.0 * relief, 206, 253)
    base[:, :, 1] = np.clip(244.0 - 10.0 * upland + 24.0 * relief, 202, 252)
    base[:, :, 2] = np.clip(237.0 - 14.0 * upland + 22.0 * relief, 192, 248)

    # Subtle 40 ft topographic contours (crisp East Gros Ventre Butte & Snow King slopes)
    cmask = np.zeros((MASTER_H, MASTER_W), dtype=np.float32)
    for lvl in range(6160, 7400, 40):
        diff = elev_ft - float(lvl)
        cmask[:, :-1] = np.maximum(cmask[:, :-1], ((diff[:, :-1] * diff[:, 1:]) <= 0).astype(np.float32))
        cmask[:-1, :] = np.maximum(cmask[:-1, :], ((diff[:-1, :] * diff[1:, :]) <= 0).astype(np.float32))
    cmask = gaussian_filter(cmask, sigma=0.7) * 0.20
    for ch, cc in enumerate((160.0, 152.0, 136.0)):
        base[:, :, ch] = base[:, :, ch] * (1.0 - cmask) + cc * cmask

    img = np.clip(base, 0, 255).astype(np.uint8)

    # Load real Teton County roads within Downtown Jackson
    highways: list[list[tuple[float, float]]] = []
    arterials: list[list[tuple[float, float]]] = []
    streets: list[list[tuple[float, float]]] = []

    with zipfile.ZipFile(ROADS_ZIP_PATH) as zf:
        prj = zf.read("roads/roads.prj").decode("utf-8", errors="ignore")
        sf = shapefile.Reader(
            shp=io.BytesIO(zf.read("roads/roads.shp")),
            dbf=io.BytesIO(zf.read("roads/roads.dbf")),
            shx=io.BytesIO(zf.read("roads/roads.shx")),
        )
        tr_rd = pyproj.Transformer.from_crs(prj, "EPSG:4326", always_xy=True)
        for sr in sf.iterShapeRecords():
            pts = sr.shape.points
            if len(pts) < 2:
                continue
            xs, ys = zip(*pts)
            lons, lats = tr_rd.transform(xs, ys)
            if (
                max(lons) < MASTER_LON_MIN - 0.005
                or min(lons) > MASTER_LON_MAX + 0.005
                or max(lats) < MASTER_LAT_MIN - 0.005
                or min(lats) > MASTER_LAT_MAX + 0.005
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
                if "BROADWAY" in fn or "HWY 89" in fn or "CACHE" in fn or prio == 1:
                    highways.append(seg)
                elif any(k in fn for k in ("GLENWOOD", "MILLWARD", "JACKSON", "SNOW KING", "PEARL", "DELONEY", "KELLY", "WILLOW")) or prio == 2:
                    arterials.append(seg)
                else:
                    streets.append(seg)

    shift = 4
    scale = 1 << shift

    def draw_road_layer(segs: list[list[tuple[float, float]]], col_out: tuple[int, int, int], w_out: int, col_in: tuple[int, int, int] | None, w_in: int, alpha: float) -> None:
        ov = img.copy()
        for seg in segs:
            pts = np.array(
                [[int(round(master_lonlat_to_px(lo, la)[0] * scale)), int(round(master_lonlat_to_px(lo, la)[1] * scale))] for lo, la in seg],
                dtype=np.int32,
            )
            cv2.polylines(ov, [pts], False, col_out, w_out, lineType=cv2.LINE_AA, shift=shift)
            if col_in is not None:
                cv2.polylines(ov, [pts], False, col_in, w_in, lineType=cv2.LINE_AA, shift=shift)
        cv2.addWeighted(ov, alpha, img, 1.0 - alpha, 0.0, dst=img)

    draw_road_layer(streets, (194, 189, 178), 3, None, 0, 0.72)
    draw_road_layer(arterials, (172, 166, 154), 6, (240, 237, 229), 3, 0.85)
    draw_road_layer(highways, (148, 140, 128), 11, (247, 244, 236), 6, 0.94)

    # Load Flat Creek from impaired_streams.geojson
    flat_segs: list[list[tuple[float, float]]] = []
    if IMPAIRED_STREAMS_PATH.is_file():
        doc = json.loads(IMPAIRED_STREAMS_PATH.read_text(encoding="utf-8"))
        for feat in doc.get("features", []):
            if str(feat.get("properties", {}).get("name") or "") != "Flat Creek":
                continue
            geom = feat.get("geometry") or {}
            lines = [geom["coordinates"]] if geom.get("type") == "LineString" else (geom.get("coordinates") or [])
            for coords in lines:
                if len(coords) >= 2:
                    flat_segs.append([(float(c[0]), float(c[1])) for c in coords])

    for thick, col, alp in (
        (20, (206, 226, 238), 0.62),
        (11, (168, 204, 224), 0.78),
        (5, COL_RIVER, 0.96),
    ):
        ov = img.copy()
        for seg in flat_segs:
            pts = np.array(
                [[int(round(master_lonlat_to_px(lo, la)[0] * scale)), int(round(master_lonlat_to_px(lo, la)[1] * scale))] for lo, la in seg],
                dtype=np.int32,
            )
            cv2.polylines(ov, [pts], False, col, thick, lineType=cv2.LINE_AA, shift=shift)
        cv2.addWeighted(ov, alp, img, 1.0 - alp, 0.0, dst=img)

    return img, {"flat_creek": flat_segs}


# ---------------------------------------------------------------------------
# Animated Streamlines Directly from Solved 3D GPU Velocity Fields (S0/S1/S2)
# ---------------------------------------------------------------------------

def build_scenario_streamlines(
    vx_25: np.ndarray,
    vy_25: np.ndarray,
    xc_25: np.ndarray,
    yc_25: np.ndarray,
    tr_utm_wgs: pyproj.Transformer,
    seed: int = 9001,
) -> list[dict[str, Any]]:
    """Trace smooth RK2 groundwater streamlines on the 25 m solved velocity grid."""
    rng = np.random.default_rng(seed)
    streamlines: list[dict[str, Any]] = []
    x_seeds = np.linspace(517800.0, 520400.0, 15)
    y_seeds = np.linspace(4812900.0, 4815300.0, 14)

    def sample_v(x: float, y: float) -> tuple[float, float]:
        fx = (x - X_MIN_25) / 25.0 - 0.5
        fy = (Y_MAX_25 - y) / 25.0 - 0.5
        c0 = int(math.floor(fx))
        r0 = int(math.floor(fy))
        if c0 < 0 or c0 >= NX_25 - 1 or r0 < 0 or r0 >= NY_25 - 1:
            return 0.0, 0.0
        tx = fx - c0
        ty = fy - r0
        vx = (
            (1 - tx) * (1 - ty) * vx_25[r0, c0]
            + tx * (1 - ty) * vx_25[r0, c0 + 1]
            + (1 - tx) * ty * vx_25[r0 + 1, c0]
            + tx * ty * vx_25[r0 + 1, c0 + 1]
        )
        vy = (
            (1 - tx) * (1 - ty) * vy_25[r0, c0]
            + tx * (1 - ty) * vy_25[r0, c0 + 1]
            + (1 - tx) * ty * vy_25[r0 + 1, c0]
            + tx * ty * vy_25[r0 + 1, c0 + 1]
        )
        return float(vx), float(vy)

    for x0 in x_seeds:
        for y0 in y_seeds:
            x = float(x0 + rng.uniform(-65.0, 65.0))
            y = float(y0 + rng.uniform(-65.0, 65.0))
            vx0, vy0 = sample_v(x, y)
            if math.hypot(vx0, vy0) < 0.8:
                continue

            def trace(sign: float, max_steps: int) -> list[tuple[float, float]]:
                pts: list[tuple[float, float]] = []
                cx, cy = x, y
                for _ in range(max_steps):
                    v1x, v1y = sample_v(cx, cy)
                    s1 = math.hypot(v1x, v1y)
                    if s1 < 0.5:
                        break
                    step = 18.0
                    mx = cx + sign * 0.5 * (v1x / s1) * step
                    my = cy + sign * 0.5 * (v1y / s1) * step
                    v2x, v2y = sample_v(mx, my)
                    s2 = math.hypot(v2x, v2y)
                    if s2 < 0.5:
                        break
                    cx += sign * (v2x / s2) * step
                    cy += sign * (v2y / s2) * step
                    if not (X_MIN_25 + 30 <= cx <= X_MAX_25 - 30 and Y_MIN_25 + 30 <= cy <= Y_MAX_25 - 30):
                        break
                    pts.append((cx, cy))
                return pts

            bwd = trace(-1.0, 14)
            fwd = trace(1.0, 22)
            full = list(reversed(bwd)) + [(x, y)] + fwd
            if len(full) < 8:
                continue
            xs = np.array([p[0] for p in full], dtype=np.float64)
            ys = np.array([p[1] for p in full], dtype=np.float64)
            lons, lats = tr_utm_wgs.transform(xs, ys)
            cum = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(xs), np.diff(ys)))])
            if float(cum[-1]) < 160.0:
                continue
            streamlines.append({
                "lons": np.asarray(lons, dtype=np.float64),
                "lats": np.asarray(lats, dtype=np.float64),
                "cum_m": cum,
                "total_m": float(cum[-1]),
                "phase": float(rng.uniform(0.0, 1.0)),
            })
    return streamlines


def draw_streamlines(
    map_rgb: np.ndarray,
    streamlines: list[dict[str, Any]],
    time_sec: float,
    vp: Viewport,
    alpha: float = 0.28,
) -> None:
    overlay = map_rgb.copy()
    pulse_spacing = vp.m_per_px * 125.0
    tail_len = vp.m_per_px * 48.0
    v_vis = vp.m_per_px * 38.0

    for sl in streamlines:
        cum = sl["cum_m"]
        tlen = sl["total_m"]
        head = (sl["phase"] * pulse_spacing + time_sec * v_vis) % pulse_spacing
        while head < tlen + tail_len:
            s0 = max(0.0, head - tail_len)
            s1 = min(tlen, head)
            if (s1 - s0) >= vp.m_per_px * 8.0:
                ss = np.linspace(s0, s1, 7)
                lo = np.interp(ss, cum, sl["lons"])
                la = np.interp(ss, cum, sl["lats"])
                xs, ys = vp.arrays_to_px(lo, la)
                if xs.max() >= -8 and xs.min() <= vp.w + 8 and ys.max() >= -8 and ys.min() <= vp.h + 8:
                    for k in range(6):
                        frac = (k + 1) / 6.0
                        seg = np.array(
                            [[int(round(xs[k] * 16)), int(round(ys[k] * 16))],
                             [int(round(xs[k + 1] * 16)), int(round(ys[k + 1] * 16))]],
                            dtype=np.int32,
                        )
                        col = (
                            int(round(168 * (1 - frac) + 38 * frac)),
                            int(round(192 * (1 - frac) + 88 * frac)),
                            int(round(206 * (1 - frac) + 122 * frac)),
                        )
                        cv2.polylines(overlay, [seg], False, col, 1 if k < 3 else 2, lineType=cv2.LINE_AA, shift=4)
            head += pulse_spacing
    cv2.addWeighted(overlay, alpha, map_rgb, 1.0 - alpha, 0.0, dst=map_rgb)


# ---------------------------------------------------------------------------
# Vector & Raster Compositing Helpers (Plume + Drawdown Contours + Labels)
# ---------------------------------------------------------------------------

def draw_halo_text(
    draw: ImageDraw.ImageDraw,
    pos: tuple[float, float],
    text: str,
    font: ImageFont.FreeTypeFont,
    fill: tuple[int, int, int] | tuple[int, int, int, int],
    halo_fill: tuple[int, int, int] | tuple[int, int, int, int] = COL_PAPER,
    halo_w: int = 4,
    anchor: str = "la",
) -> None:
    draw.text(pos, text, font=font, fill=fill, anchor=anchor, stroke_width=halo_w, stroke_fill=halo_fill)


def make_rotated_label(
    text: str,
    font_path: str,
    font_size: int,
    angle_deg: float,
    fill_rgba: tuple[int, int, int, int],
    halo_rgba: tuple[int, int, int, int] = (247, 246, 242, 232),
) -> Image.Image:
    sc = 2
    f = ImageFont.truetype(font_path, font_size * sc)
    tmp = ImageDraw.Draw(Image.new("RGBA", (10, 10)))
    bb = tmp.textbbox((0, 0), text, font=f, stroke_width=3 * sc)
    tw, th = bb[2] - bb[0] + 16 * sc, bb[3] - bb[1] + 16 * sc
    strip = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    d = ImageDraw.Draw(strip)
    d.text((tw // 2, th // 2), text, font=f, fill=fill_rgba, anchor="mm", stroke_width=2 * sc, stroke_fill=halo_rgba)
    rot = strip.rotate(angle_deg, resample=Image.Resampling.BICUBIC, expand=True)
    return rot.resize((rot.width // sc, rot.height // sc), resample=Image.Resampling.LANCZOS)


def draw_dashed_contours(
    img: np.ndarray,
    contours: list[np.ndarray],
    color_rgb: tuple[int, int, int],
    thickness: int = 2,
    dash_px: float = 7.0,
    gap_px: float = 5.0,
    alpha: float = 0.80,
) -> None:
    if not contours or alpha <= 0.01:
        return
    ov = img.copy()
    cycle = dash_px + gap_px
    for cnt in contours:
        if len(cnt) < 4:
            continue
        approx = cv2.approxPolyDP(cnt, epsilon=1.2, closed=True)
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
            dx, dy = (x1 - x0) / seg_len, (y1 - y0) / seg_len
            pos = 0.0
            while pos < seg_len:
                ph = (acc + pos) % cycle
                if ph < dash_px:
                    rem = min(dash_px - ph, seg_len - pos)
                    p = np.array(
                        [[int(round((x0 + dx * pos) * 16)), int(round((y0 + dy * pos) * 16))],
                         [int(round((x0 + dx * (pos + rem)) * 16)), int(round((y0 + dy * (pos + rem)) * 16))]],
                        dtype=np.int32,
                    )
                    cv2.polylines(ov, [p], False, color_rgb, thickness, lineType=cv2.LINE_AA, shift=4)
                    pos += rem
                else:
                    pos += min(cycle - ph, seg_len - pos)
            acc += seg_len
    cv2.addWeighted(ov, alpha, img, 1.0 - alpha, 0.0, dst=img)


def crop_basemap(master: np.ndarray, vp: Viewport) -> np.ndarray:
    mx0, my0 = master_lonlat_to_px(vp.lon_min, vp.lat_max)
    mx1, my1 = master_lonlat_to_px(vp.lon_max, vp.lat_min)
    sx = vp.w / max(1e-6, mx1 - mx0)
    sy = vp.h / max(1e-6, my1 - my0)
    M = np.array([[sx, 0.0, -mx0 * sx], [0.0, sy, -my0 * sy]], dtype=np.float32)
    interp = cv2.INTER_AREA if sx < 0.85 else cv2.INTER_LANCZOS4
    return cv2.warpAffine(master, M, (vp.w, vp.h), flags=interp, borderMode=cv2.BORDER_REPLICATE)


def warp_utm25_to_vp(
    field_25: np.ndarray,
    corners_wgs84: list[tuple[float, float]],
    vp: Viewport,
) -> np.ndarray:
    src_pts = np.array([[0.0, 0.0], [float(NX_25), 0.0], [float(NX_25), float(NY_25)], [0.0, float(NY_25)]], dtype=np.float32)
    dst_pts = np.array([vp.to_px(lo, la) for lo, la in corners_wgs84], dtype=np.float32)
    H = cv2.getPerspectiveTransform(src_pts, dst_pts)
    out = cv2.warpPerspective(field_25, H, (vp.w, vp.h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    np.maximum(out, 0.0, out=out)
    return out


def composite_benzene_plume(
    map_rgb: np.ndarray,
    ppb_vp: np.ndarray,
    line_scale: float = 1.0,
) -> None:
    """Composite crisp crimson-rust benzene concentration tiers (1 / 5 / 50+ ppb) + EPA 5 ppb MCL contour."""
    if float(ppb_vp.max()) < 0.8:
        return

    w1 = smoothstep_arr(0.85, 1.15, ppb_vp)
    w5 = smoothstep_arr(4.6, 5.4, ppb_vp)
    w50 = smoothstep_arr(46.0, 54.0, ppb_vp)

    u1 = np.clip(np.log1p(np.maximum(0.0, ppb_vp - 1.0)) / math.log1p(4.0), 0.0, 1.0)
    u5 = np.clip(np.log1p(np.maximum(0.0, ppb_vp - 5.0)) / math.log1p(45.0), 0.0, 1.0)

    a1 = (0.30 + 0.14 * u1) * w1
    a5 = (0.56 + 0.16 * u5) * w5
    a50 = 0.82 * w50

    bf = map_rgb.astype(np.float32)
    bf = bf * (1.0 - a1[:, :, None]) + np.array(COL_BENZ_TRACE, dtype=np.float32)[None, None, :] * a1[:, :, None]
    bf = bf * (1.0 - a5[:, :, None]) + np.array(COL_BENZ_MCL, dtype=np.float32)[None, None, :] * a5[:, :, None]
    if float(ppb_vp.max()) >= 46.0:
        bf = bf * (1.0 - a50[:, :, None]) + np.array(COL_BENZ_CORE, dtype=np.float32)[None, None, :] * a50[:, :, None]
    map_rgb[:] = np.clip(bf, 0, 255).astype(np.uint8)

    # 1 ppb thin dashed outer contour
    m1 = (ppb_vp >= 1.0).astype(np.uint8) * 255
    cnts1, _ = cv2.findContours(m1, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnts1 = [c for c in cnts1 if cv2.contourArea(c) >= 24.0]
    if cnts1:
        draw_dashed_contours(map_rgb, cnts1, COL_BENZ_TRACE_LINE, thickness=max(1, int(round(1.5 * line_scale))), dash_px=6.0, gap_px=4.5, alpha=0.78)

    # 5 ppb EPA MCL — BOLD unmistakable solid contour
    m5 = (ppb_vp >= 5.0).astype(np.uint8) * 255
    cnts5, _ = cv2.findContours(m5, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    cnts5 = [c for c in cnts5 if cv2.contourArea(c) >= 18.0]
    if cnts5:
        ov = map_rgb.copy()
        cv2.drawContours(ov, cnts5, -1, (255, 246, 240), max(3, int(round(4.5 * line_scale))), lineType=cv2.LINE_AA)
        cv2.drawContours(ov, cnts5, -1, COL_BENZ_MCL_LINE, max(2, int(round(2.8 * line_scale))), lineType=cv2.LINE_AA)
        cv2.addWeighted(ov, 0.92, map_rgb, 0.08, 0.0, dst=map_rgb)

    # 50 ppb inner high-concentration smear contour
    if float(ppb_vp.max()) >= 50.0:
        m50 = (ppb_vp >= 50.0).astype(np.uint8) * 255
        cnts50, _ = cv2.findContours(m50, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        cnts50 = [c for c in cnts50 if cv2.contourArea(c) >= 12.0]
        if cnts50:
            ov = map_rgb.copy()
            cv2.drawContours(ov, cnts50, -1, COL_BENZ_CORE_LINE, max(1, int(round(2.0 * line_scale))), lineType=cv2.LINE_AA)
            cv2.addWeighted(ov, 0.88, map_rgb, 0.12, 0.0, dst=map_rgb)


def composite_drawdown_contours(
    map_rgb: np.ndarray,
    dd_vp: np.ndarray,
    vp: Viewport,
    line_scale: float = 1.0,
) -> list[tuple[float, float, str]]:
    """Composite crisp steel-navy water-table drawdown contours (0.25 / 0.50 / 1.0 / 2.0 ft)
    and return label placements (x, y, text) for clean PIL annotation."""
    max_dd = float(dd_vp.max())
    if max_dd < 0.22:
        return []

    # Very subtle cool blue cone tint where dd >= 0.25 ft so drawdown cone reads immediately
    w_cone = smoothstep_arr(0.20, 0.30, dd_vp) * np.clip(0.08 + 0.14 * (dd_vp / 1.2), 0.0, 0.24)
    bf = map_rgb.astype(np.float32)
    bf = bf * (1.0 - w_cone[:, :, None]) + np.array(COL_DD_TINT, dtype=np.float32)[None, None, :] * w_cone[:, :, None]
    map_rgb[:] = np.clip(bf, 0, 255).astype(np.uint8)

    labels_out: list[tuple[float, float, str]] = []
    levels = [
        (0.25, "0.25 ft", True, 1.8, COL_DD_LINE, 0.82, 30.0),
        (0.50, "0.5 ft", False, 2.5, COL_DD_LINE, 0.90, 24.0),
        (1.00, "1.0 ft", False, 2.8, COL_DD_BOLD, 0.95, 8.0),
    ]
    for lvl, txt, is_dashed, base_w, col, alp, min_area in levels:
        if max_dd < lvl + 0.01:
            continue
        mask = (dd_vp >= lvl).astype(np.uint8) * 255
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cnts = [c for c in cnts if cv2.contourArea(c) >= min_area]
        if not cnts:
            continue
        if is_dashed:
            draw_dashed_contours(map_rgb, cnts, col, thickness=max(1, int(round(base_w * line_scale))), dash_px=9.0, gap_px=5.5, alpha=alp)
        else:
            ov = map_rgb.copy()
            cv2.drawContours(ov, cnts, -1, (247, 246, 242), max(3, int(round((base_w + 2.0) * line_scale))), lineType=cv2.LINE_AA)
            cv2.drawContours(ov, cnts, -1, col, max(2, int(round(base_w * line_scale))), lineType=cv2.LINE_AA)
            cv2.addWeighted(ov, alp, map_rgb, 1.0 - alp, 0.0, dst=map_rgb)

        # Pick clean contour label anchor completely clear of the "Mogul" text right of pit:
        #   - 0.25 ft on large 400 GPM cone: ESE flank (high x, moderate y)
        #   - 0.25 ft on small 150 GPM ring or 0.5 ft ring: bottom-south edge (max y)
        #   - 1.0 ft tiny inner pit ring: skip text label so it never crowds Mogul marker
        if lvl >= 0.99:
            continue
        c_big = max(cnts, key=cv2.contourArea).reshape(-1, 2)
        in_frame = (c_big[:, 0] > 60) & (c_big[:, 0] < vp.w - 86) & (c_big[:, 1] > 80) & (c_big[:, 1] < vp.h - 90)
        pts_ok = c_big[in_frame] if np.any(in_frame) else c_big
        area_big = cv2.contourArea(max(cnts, key=cv2.contourArea))
        if lvl <= 0.30 and area_big > 40000:
            score = pts_ok[:, 0].astype(np.float32) + 0.50 * pts_ok[:, 1].astype(np.float32)
            best = pts_ok[int(np.argmax(score))]
            labels_out.append((float(best[0]) + 4.0, float(best[1]) + 14.0, txt, "lm"))
        elif lvl >= 0.45:
            # Top-northeast edge of 0.5 ft ring (wide open space between Mogul and N. Cache St.)
            score = 0.75 * pts_ok[:, 0].astype(np.float32) - pts_ok[:, 1].astype(np.float32)
            best = pts_ok[int(np.argmax(score))]
            labels_out.append((float(best[0]) + 6.0, float(best[1]) - 6.0, txt, "lb"))
        else:
            # East-southeast flank of small 0.25 ft ring (150 GPM), clear of red plume outline & below Mogul
            score = pts_ok[:, 0].astype(np.float32) + 0.55 * pts_ok[:, 1].astype(np.float32)
            best = pts_ok[int(np.argmax(score))]
            labels_out.append((float(best[0]) + 14.0, float(best[1]) + 12.0, txt, "lm"))

    return labels_out


def draw_sump_and_markers(
    map_rgb: np.ndarray,
    vp: Viewport,
    gpm: float,
    time_sec: float,
    marker_scale: float = 1.0,
) -> None:
    """Draw smear corridor outline, active Mogul dewatering excavation sump pulse, and key site markers."""
    # Subtle historical smear outline (417 N Glenwood <-> 235 N Cache)
    sm_px = np.array([[int(round(vp.to_px(lo, la)[0])), int(round(vp.to_px(lo, la)[1]))] for lo, la in SMEAR_POLY_LONLAT], dtype=np.int32)
    ov = map_rgb.copy()
    cv2.polylines(ov, [sm_px], True, (255, 248, 244), max(2, int(round(3 * marker_scale))), lineType=cv2.LINE_AA)
    cv2.polylines(ov, [sm_px], True, COL_BENZ_CORE_LINE, max(1, int(round(1.8 * marker_scale))), lineType=cv2.LINE_AA)
    cv2.addWeighted(ov, 0.72, map_rgb, 0.28, 0.0, dst=map_rgb)

    # Mogul Excavation Sump Marker + animated pumping pulse when GPM > 10
    mx, my = vp.to_px(*MOGUL_LONLAT)
    if gpm >= 10.0:
        p_col = COL_PHASE_400 if gpm >= 250.0 else COL_PHASE_150
        speed = 1.25 if gpm >= 250.0 else 0.85
        for k in range(2):
            u = (time_sec * speed + 0.5 * k) % 1.0
            # Inward-contracting suction ring!
            rad = (28.0 - 20.0 * u) * marker_scale
            alp = math.sin(u * math.pi) * (0.68 if gpm >= 250.0 else 0.52)
            if alp > 0.05:
                ov_p = map_rgb.copy()
                cv2.circle(ov_p, (int(round(mx * 16)), int(round(my * 16))), int(round(rad * 16)), p_col, max(2, int(round(2.5 * marker_scale))), lineType=cv2.LINE_AA, shift=4)
                cv2.addWeighted(ov_p, alp, map_rgb, 1.0 - alp, 0.0, dst=map_rgb)

    # Crisp square excavation pit icon at Mogul
    hs = int(round(9.0 * marker_scale))
    pit_col = COL_PHASE_400 if gpm >= 250.0 else (COL_PHASE_150 if gpm >= 10.0 else COL_INK)
    cv2.rectangle(map_rgb, (int(round(mx)) - hs - 2, int(round(my)) - hs - 2), (int(round(mx)) + hs + 2, int(round(my)) + hs + 2), (255, 255, 255), -1, lineType=cv2.LINE_AA)
    cv2.rectangle(map_rgb, (int(round(mx)) - hs, int(round(my)) - hs), (int(round(mx)) + hs, int(round(my)) + hs), pit_col, -1, lineType=cv2.LINE_AA)
    cv2.rectangle(map_rgb, (int(round(mx)) - hs // 2, int(round(my)) - hs // 2), (int(round(mx)) + hs // 2, int(round(my)) + hs // 2), (255, 255, 255), 1, lineType=cv2.LINE_AA)

    # Other key receptor / landmark dots
    for lonlat, r_dot, col_dot, is_mun in (
        (GLENWOOD_417_LONLAT, 6.0, COL_BENZ_CORE_LINE, False),
        (MILLWARD_50_LONLAT, 6.5, COL_INK, False),
        (JACKSON_175_LONLAT, 6.5, COL_DD_BOLD, False),
        (TOWN_SQUARE_LONLAT, 6.5, COL_INK_MUTED, False),
        (WSK_WELL_LONLAT, 9.5, COL_MOSS, True),
    ):
        px, py = vp.to_px(*lonlat)
        if not (6 <= px <= vp.w - 6 and 6 <= py <= vp.h - 6):
            continue
        r1 = int(round((r_dot + 2.5) * marker_scale * 16))
        r2 = int(round(r_dot * marker_scale * 16))
        cv2.circle(map_rgb, (int(round(px * 16)), int(round(py * 16))), r1, (255, 255, 255), -1, lineType=cv2.LINE_AA, shift=4)
        cv2.circle(map_rgb, (int(round(px * 16)), int(round(py * 16))), r2, col_dot, -1, lineType=cv2.LINE_AA, shift=4)
        if is_mun:
            cv2.circle(map_rgb, (int(round(px * 16)), int(round(py * 16))), int(round(3.5 * marker_scale * 16)), (255, 255, 255), -1, lineType=cv2.LINE_AA, shift=4)


# ---------------------------------------------------------------------------
# Animation Timeline Mapping (24.0 s = 720 frames)
# ---------------------------------------------------------------------------
#   0.0 -  7.0 s : 0 GPM Ambient Baseline (steady equilibrium plume)
#   7.0 - 14.0 s : 150 GPM Moderate Dewatering (ramp 7.0-8.0 s -> day 0..365 of S1)
#  14.0 - 22.0 s : 400 GPM Heavy Dewatering (ramp 14.0-15.0 s -> day 0..365 of S2)
#  22.0 - 24.0 s : Pumps Off · Post-Dewatering Recovery (day 365..730 of S2)

def sample_snap(arr_3d: np.ndarray, snap_days: np.ndarray, day_f: float) -> np.ndarray:
    """Linearly interpolate a 2D snapshot from (N_snap, NY, NX) at continuous day_f."""
    if day_f <= float(snap_days[0]):
        return arr_3d[0]
    if day_f >= float(snap_days[-1]):
        return arr_3d[-1]
    idx = int(np.searchsorted(snap_days, day_f, side="right")) - 1
    idx = max(0, min(len(snap_days) - 2, idx))
    d0, d1 = float(snap_days[idx]), float(snap_days[idx + 1])
    u = clamp((day_f - d0) / max(1e-6, d1 - d0), 0.0, 1.0)
    return (1.0 - u) * arr_3d[idx] + u * arr_3d[idx + 1]


def frame_state(t_sec: float, data: dict[str, Any]) -> dict[str, Any]:
    """Compute interpolated plume grid, drawdown grid, streamline set, GPM, sump metrics, and phase UI."""
    sd = data["snap_days"]
    b0 = data["meta"]["scenarios"]["S0_0gpm"]["steady_dewater_budget"]
    b1 = data["meta"]["scenarios"]["S1_150gpm"]["steady_dewater_budget"]
    b2 = data["meta"]["scenarios"]["S2_400gpm"]["steady_dewater_budget"]

    if t_sec < 7.0:
        # Phase 1: 0 GPM Ambient
        day_f = (t_sec / 7.0) * 365.0
        ppb = np.maximum(sample_snap(data["c1_s0"], sd, day_f), sample_snap(data["c2_s0"], sd, day_f))
        dd = np.zeros_like(data["dd_150"])
        return {
            "phase": "ambient",
            "pill_txt": "AMBIENT · NO DEWATERING",
            "pill_col": COL_PHASE_AMB,
            "gpm": 0.0,
            "gpm_str": "0",
            "gpm_sub": "GPM · AMBIENT",
            "sump_ppb": 0.0,
            "sump_g_day": 0.0,
            "fc_depl_gpm": 0.0,
            "ppb_25": ppb,
            "dd_25": dd,
            "sl_key": "s0",
        }

    if t_sec < 14.0:
        # Phase 2: 150 GPM Moderate Dewatering
        u_ramp = smoothstep(7.0, 8.0, t_sec)
        day_f = ((t_sec - 7.0) / 7.0) * 365.0
        ppb = np.maximum(sample_snap(data["c1_s1"], sd, day_f), sample_snap(data["c2_s1"], sd, day_f))
        dd = u_ramp * data["dd_150"]
        sump_ppb = float(np.interp(day_f, sd, data["sump_ppb_s1"])) if day_f > 2.0 else u_ramp * b1["sump_raw_ppb"]
        sump_gd = float(np.interp(day_f, sd, data["sump_gd_s1"])) if day_f > 2.0 else u_ramp * b1["sump_g_day"]
        return {
            "phase": "moderate",
            "pill_txt": "MODERATE DEWATERING · L1",
            "pill_col": COL_PHASE_150,
            "gpm": 150.0 * u_ramp,
            "gpm_str": f"{int(round(150.0 * u_ramp))}",
            "gpm_sub": "GPM · L1 SUMP",
            "sump_ppb": sump_ppb,
            "sump_g_day": sump_gd,
            "fc_depl_gpm": 60.3 * u_ramp,
            "ppb_25": ppb,
            "dd_25": dd,
            "sl_key": "s1",
        }

    if t_sec < 22.0:
        # Phase 3: 400 GPM Heavy Dewatering (65% L1 + 35% L2)
        u_ramp = smoothstep(14.0, 15.0, t_sec)
        day_f = ((t_sec - 14.0) / 8.0) * 365.0
        ppb_s2 = np.maximum(sample_snap(data["c1_s2"], sd, day_f), sample_snap(data["c2_s2"], sd, day_f))
        if u_ramp < 0.999:
            ppb_s1_end = np.maximum(sample_snap(data["c1_s1"], sd, 365.0), sample_snap(data["c2_s1"], sd, 365.0))
            ppb = (1.0 - u_ramp) * ppb_s1_end + u_ramp * ppb_s2
        else:
            ppb = ppb_s2
        dd = (1.0 - u_ramp) * data["dd_150"] + u_ramp * data["dd_400"]
        gpm_cur = 150.0 + 250.0 * u_ramp
        sump_ppb_s2 = float(np.interp(max(day_f, 14.0), sd, data["sump_ppb_s2"]))
        sump_gd_s2 = float(np.interp(max(day_f, 14.0), sd, data["sump_gd_s2"]))
        sump_ppb = (1.0 - u_ramp) * b1["sump_raw_ppb"] + u_ramp * sump_ppb_s2
        sump_gd = (1.0 - u_ramp) * b1["sump_g_day"] + u_ramp * sump_gd_s2
        return {
            "phase": "heavy",
            "pill_txt": "HEAVY DEWATERING · L1+L2",
            "pill_col": COL_PHASE_400,
            "gpm": gpm_cur,
            "gpm_str": f"{int(round(gpm_cur))}",
            "gpm_sub": "GPM · L1+L2 BREACH",
            "sump_ppb": sump_ppb,
            "sump_g_day": sump_gd,
            "fc_depl_gpm": 60.3 + (160.7 - 60.3) * u_ramp,
            "ppb_25": ppb,
            "dd_25": dd,
            "sl_key": "s2",
        }

    # Phase 4 (22.0 - 24.0 s): Pumps Off · Post-Dewatering Recovery
    u_rec = smoothstep(22.0, 23.0, t_sec)
    day_f = 365.0 + ((t_sec - 22.0) / 2.0) * 365.0
    ppb = np.maximum(sample_snap(data["c1_s2"], sd, day_f), sample_snap(data["c2_s2"], sd, day_f))
    dd = (1.0 - u_rec) * data["dd_400"]
    return {
        "phase": "recovery",
        "pill_txt": "PUMPS OFF · RECOVERY",
        "pill_col": COL_PHASE_REC,
        "gpm": 400.0 * (1.0 - u_rec),
        "gpm_str": "0" if u_rec > 0.75 else f"{int(round(400.0 * (1.0 - u_rec)))}",
        "gpm_sub": "GPM · REBOUND",
        "sump_ppb": 0.0,
        "sump_g_day": 0.0,
        "fc_depl_gpm": 0.0,
        "ppb_25": ppb,
        "dd_25": dd,
        "sl_key": "s0",
    }


# ---------------------------------------------------------------------------
# Phone-First 1080x1350 Renderer (Video + Poster)
# ---------------------------------------------------------------------------

class PhoneBenzeneRenderer:
    def __init__(
        self,
        master_basemap: np.ndarray,
        data: dict[str, Any],
        streamlines: dict[str, list[dict[str, Any]]],
    ) -> None:
        self.data = data
        self.streamlines = streamlines

        # Tight Downtown Jackson viewport framing 417 N Glenwood, Mogul, Broadway, Town Square,
        # 50 S Millward, 175 N Jackson St, Flat Creek, and West Snow King Well!
        self.vp = Viewport.from_center(MAP_W, MAP_H, lon_c=-110.7676, lat_c=43.4797, span_lat=0.0222)
        self.base_map_rgb = crop_basemap(master_basemap, self.vp)

        # Phone-first large typography (22-66 px — matches render_pfas_social.py)
        self.f_title = ImageFont.truetype(FONT_SERIF_BOLD, 42)
        self.f_pill = ImageFont.truetype(FONT_SANS_BOLD, 24)
        self.f_rate_big = ImageFont.truetype(FONT_SANS_BOLD, 66)
        self.f_rate_sub = ImageFont.truetype(FONT_SANS_BOLD, 20)
        self.f_kpi_num = ImageFont.truetype(FONT_SANS_BOLD, 34)
        self.f_kpi_lbl = ImageFont.truetype(FONT_SANS_SEMI, 23)
        self.f_leg_hdr = ImageFont.truetype(FONT_SANS_BOLD, 21)
        self.f_leg_txt = ImageFont.truetype(FONT_SANS_BOLD, 21)
        self.f_tick_big = ImageFont.truetype(FONT_SANS_BOLD, 26)
        self.f_tick_sub = ImageFont.truetype(FONT_SANS_SEMI, 20)
        self.f_bar_hdr = ImageFont.truetype(FONT_SANS_BOLD, 22)
        self.f_micro = ImageFont.truetype(FONT_SANS_BOLD, 20)

        # Map labels (21-31 px with crisp halos)
        self.f_site_hero = ImageFont.truetype(FONT_SANS_BOLD, 27)
        self.f_site = ImageFont.truetype(FONT_SANS_BOLD, 23)
        self.f_street = ImageFont.truetype(FONT_SANS_BOLD, 20)
        self.f_dd_lbl = ImageFont.truetype(FONT_SANS_BOLD, 20)
        self.f_butte = ImageFont.truetype(FONT_SERIF_ITALIC, 22)

        self.lbl_flat = make_rotated_label("Flat Creek", FONT_SERIF_ITALIC, 24, 70.0, (28, 78, 110, 248))
        self.lbl_broadway = make_rotated_label("Broadway (US-89)", FONT_SANS_BOLD, 19, 0.0, (74, 70, 62, 235))
        self.lbl_cache = make_rotated_label("N. Cache St.", FONT_SANS_BOLD, 19, 90.0, (74, 70, 62, 235))

        self.static_shell = self._build_static_shell()
        self.legend_rgba = self._build_legend_card()
        self.scalebar_rgba = self._build_scalebar()

    def _build_static_shell(self) -> Image.Image:
        img = Image.new("RGB", (CANVAS_W, CANVAS_H), COL_PAPER)
        d = ImageDraw.Draw(img)
        d.text((PAD_X, 20), "Jackson Benzene & Dewatering", font=self.f_title, fill=COL_INK, anchor="la")
        return img

    def _build_legend_card(self) -> Image.Image:
        w, h = 342, 228
        card = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(card)
        d.rounded_rectangle([0, 0, w - 1, h - 1], radius=10, fill=(247, 246, 242, 244), outline=(190, 185, 175, 255), width=2)
        d.text((16, 13), "GROUNDWATER BENZENE", font=self.f_leg_hdr, fill=(72, 80, 75, 255), anchor="la")

        y = 48
        d.rounded_rectangle([16, y, 56, y + 20], radius=3, fill=(*COL_BENZ_CORE, 235), outline=(*COL_BENZ_CORE_LINE, 255), width=2)
        d.text((68, y + 10), ">50 ppb (smear core)", font=self.f_leg_txt, fill=(*COL_INK, 255), anchor="lm")

        y += 34
        d.rounded_rectangle([16, y, 56, y + 20], radius=3, fill=(*COL_BENZ_MCL, 210), outline=(*COL_BENZ_MCL_LINE, 255), width=3)
        d.text((68, y + 10), "5–50 ppb (>EPA MCL)", font=self.f_leg_txt, fill=(*COL_INK, 255), anchor="lm")

        y += 34
        d.rectangle([16, y, 56, y + 20], fill=(*COL_BENZ_TRACE, 155))
        for dx0 in (16, 28, 40, 50):
            d.line([(dx0, y), (min(56, dx0 + 7), y)], fill=(*COL_BENZ_TRACE_LINE, 240), width=2)
            d.line([(dx0, y + 20), (min(56, dx0 + 7), y + 20)], fill=(*COL_BENZ_TRACE_LINE, 240), width=2)
        d.text((68, y + 10), "1–5 ppb (outer halo)", font=self.f_leg_txt, fill=(*COL_INK, 255), anchor="lm")

        y += 36
        d.line([(16, y + 10), (56, y + 10)], fill=(*COL_DD_LINE, 255), width=3)
        d.text((68, y + 10), "Drawdown (0.25–1 ft)", font=self.f_leg_txt, fill=(*COL_DD_BOLD, 255), anchor="lm")

        y += 34
        d.ellipse([26, y + 1, 46, y + 21], fill=(*COL_MOSS, 255), outline=(255, 255, 255, 255), width=2)
        d.ellipse([32, y + 7, 40, y + 15], fill=(255, 255, 255, 255))
        d.text((68, y + 11), "Municipal water well", font=self.f_leg_txt, fill=(*COL_INK, 255), anchor="lm")
        return card

    def _build_scalebar(self) -> Image.Image:
        # 500 m (~0.31 mi) crisp urban scalebar
        bar_m = 500.0
        bar_px = int(round(bar_m / self.vp.m_per_px))
        w = bar_px + 82
        h = 58
        card = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(card)
        d.rounded_rectangle([0, 0, w - 1, h - 1], radius=8, fill=(247, 246, 242, 238), outline=(190, 185, 175, 248), width=2)
        bx0, by0 = 16, 36
        half = bar_px // 2
        d.rectangle([bx0, by0, bx0 + half, by0 + 8], fill=(*COL_INK, 255))
        d.rectangle([bx0 + half, by0, bx0 + bar_px, by0 + 8], fill=(*COL_PAPER, 255), outline=(*COL_INK, 255), width=2)
        d.text((bx0, 18), "0", font=self.f_micro, fill=(*COL_INK, 255), anchor="lm")
        d.text((bx0 + bar_px, 18), "500 m", font=self.f_micro, fill=(*COL_INK, 255), anchor="rm")
        nx = bx0 + bar_px + 36
        d.polygon([(nx, 8), (nx - 8, 28), (nx, 23), (nx + 8, 28)], fill=(*COL_INK, 255))
        d.text((nx, 43), "N", font=self.f_micro, fill=(*COL_INK, 255), anchor="mm")
        return card

    def _draw_map_labels(
        self,
        pil_map: Image.Image,
        st: dict[str, Any],
        dd_labels: list[tuple[float, float, str]],
    ) -> None:
        md = ImageDraw.Draw(pil_map)
        vp = self.vp

        # Rotated creek & street labels (cleanly placed on unobstructed stretches)
        for img_rot, lon, lat in (
            (self.lbl_flat, -110.7646, 43.4882),
            (self.lbl_broadway, -110.7574, 43.4793),
            (self.lbl_cache, -110.7614, 43.4865),
        ):
            cx, cy = vp.to_px(lon, lat)
            pil_map.paste(img_rot, (int(round(cx - img_rot.width / 2)), int(round(cy - img_rot.height / 2))), img_rot)

        # Drawdown inline contour labels
        for lx, ly, ltxt, lanc in dd_labels:
            x_off = 6 if lanc == "lm" else 0
            draw_halo_text(md, (lx + x_off, ly), ltxt, self.f_dd_lbl, COL_DD_BOLD, halo_w=4, anchor=lanc)

        # Geographic context: East Gros Ventre Butte (NW)
        bx, by = vp.to_px(-110.7765, 43.4848)
        draw_halo_text(md, (bx, by), "E. Gros Ventre", self.f_butte, (96, 90, 80), halo_w=4, anchor="mm")
        draw_halo_text(md, (bx, by + 23), "Butte", self.f_butte, (96, 90, 80), halo_w=4, anchor="mm")

        # 417 N. Glenwood (Teton Texaco smear head)
        gx, gy = vp.to_px(*GLENWOOD_417_LONLAT)
        draw_halo_text(md, (gx - 12, gy - 12), "417 N. Glenwood", self.f_site, COL_BENZ_CORE_LINE, halo_w=4, anchor="rm")

        # Mogul Excavation Sump (HERO label + dynamic sump badge nudged clear of red plume outline!)
        mx, my = vp.to_px(*MOGUL_LONLAT)
        draw_halo_text(md, (mx + 28, my - 10), "Mogul Site", self.f_site_hero, COL_INK, halo_w=5, anchor="lm")
        if st["gpm"] >= 10.0:
            sub_txt = f"Sump {st['sump_ppb']:.0f} ppb ({st['sump_g_day']:.0f} g/d)"
            sub_col = COL_PHASE_400 if st["gpm"] >= 250.0 else COL_PHASE_150
        else:
            sub_txt = "1,040 ppb smear core"
            sub_col = COL_BENZ_CORE
        draw_halo_text(md, (mx + 28, my + 20), sub_txt, self.f_site, sub_col, halo_w=4, anchor="lm")

        # Town Square (east of plume)
        tx, ty = vp.to_px(*TOWN_SQUARE_LONLAT)
        draw_halo_text(md, (tx + 14, ty), "Town Square", self.f_site, COL_INK_MUTED, halo_w=4, anchor="lm")

        # 50 S. Millward (SE flank)
        ml_x, ml_y = vp.to_px(*MILLWARD_50_LONLAT)
        draw_halo_text(md, (ml_x + 14, ml_y + 12), "50 S. Millward", self.f_site, COL_INK, halo_w=4, anchor="lm")

        # 175 N. Jackson St. (NW flank across Flat Creek)
        jx, jy = vp.to_px(*JACKSON_175_LONLAT)
        draw_halo_text(md, (jx - 14, jy - 4), "175 N. Jackson", self.f_site, COL_DD_BOLD, halo_w=4, anchor="rm")

        # West Snow King Municipal Well (SW receptor)
        wx, wy = vp.to_px(*WSK_WELL_LONLAT)
        draw_halo_text(md, (wx + 16, wy - 6), "West Snow King Well", self.f_site, COL_MOSS, halo_w=5, anchor="lm")
        draw_halo_text(md, (wx + 16, wy + 20), "Municipal (-538 gpm)", self.f_street, COL_INK_MUTED, halo_w=4, anchor="lm")

    def render_frame(self, frame_idx: int, steady_poster_override: bool = False) -> np.ndarray:
        t_sec = frame_idx / FPS
        st = frame_state(t_sec, self.data)
        if steady_poster_override and st["phase"] == "heavy":
            b2 = self.data["meta"]["scenarios"]["S2_400gpm"]["steady_dewater_budget"]
            st["sump_ppb"] = float(b2["sump_raw_ppb"])
            st["sump_g_day"] = float(b2["sump_g_day"])

        map_rgb = self.base_map_rgb.copy()

        # 1. Animated 3D-solved groundwater streamlines (bending into excavation during pumping!)
        draw_streamlines(map_rgb, self.streamlines[st["sl_key"]], t_sec, self.vp, alpha=0.28)

        # 2. High-res 25 m benzene plume (1 / 5 / 50+ ppb crimson-rust)
        ppb_vp = warp_utm25_to_vp(st["ppb_25"], self.data["corners_wgs84"], self.vp)
        composite_benzene_plume(map_rgb, ppb_vp, line_scale=1.0)

        # 3. Real 3D FV water-table drawdown contours (0.25 / 0.5 / 1.0 ft)
        dd_vp = warp_utm25_to_vp(st["dd_25"], self.data["corners_wgs84"], self.vp)
        dd_labels = composite_drawdown_contours(map_rgb, dd_vp, self.vp, line_scale=1.0)

        # 4. Smear outline, pulsing sump & site markers
        draw_sump_and_markers(map_rgb, self.vp, st["gpm"], t_sec, marker_scale=1.0)

        # 5. Crisp phone-readable map labels
        pil_map = Image.fromarray(map_rgb, mode="RGB")
        self._draw_map_labels(pil_map, st, dd_labels)

        # 6. Composite full 1080x1350 phone-first canvas
        canvas = self.static_shell.copy()
        canvas.paste(pil_map, (MAP_X0, MAP_Y0))
        d = ImageDraw.Draw(canvas)

        d.rectangle([MAP_X0, MAP_Y0, MAP_X1 - 1, MAP_Y1 - 1], outline=COL_BORDER_DARK, width=2)
        canvas.paste(self.legend_rgba, (MAP_X0 + 14, MAP_Y0 + 14), self.legend_rgba)
        canvas.paste(self.scalebar_rgba, (MAP_X0 + 14, MAP_Y1 - self.scalebar_rgba.height - 14), self.scalebar_rgba)

        # 7. Header Row 2: Bold Scenario Pill + Live Sump Load KPI
        pill_txt = st["pill_txt"]
        pill_col = st["pill_col"]
        pw = int(d.textlength(pill_txt, font=self.f_pill)) + 30
        d.rounded_rectangle([PAD_X, 92, PAD_X + pw, 142], radius=8, fill=pill_col)
        d.text((PAD_X + pw / 2, 117), pill_txt, font=self.f_pill, fill=(255, 255, 255), anchor="mm")

        kx = PAD_X + pw + 20
        if st["gpm"] >= 10.0:
            k_num = f"{st['sump_ppb']:.0f}"
            k_lbl = f"ppb sump ({st['sump_g_day']:.0f} g/d)"
            k_col = pill_col
        elif st["phase"] == "recovery":
            k_num = "0"
            k_lbl = "ppb · pumps off"
            k_col = COL_PHASE_REC
        else:
            b0 = self.data["meta"]["scenarios"]["S0_0gpm"]["steady_dewater_budget"]
            k_num = f"{b0['wsk_well_ppb']:.1f}"
            k_lbl = "ppb WSK (unmitigated)"
            k_col = COL_BENZ_CORE
        d.text((kx, 117), k_num, font=self.f_kpi_num, fill=k_col, anchor="lm")
        kw = int(d.textlength(k_num, font=self.f_kpi_num))
        d.text((kx + kw + 8, 118), k_lbl, font=self.f_kpi_lbl, fill=COL_INK_MUTED, anchor="lm")

        # 8. Header Right: Bold Phone-Readable GPM Scenario Card
        rx0, ry0, rx1, ry1 = 784, 18, CANVAS_W - PAD_X, 152
        d.rounded_rectangle([rx0, ry0, rx1, ry1], radius=12, fill=COL_CARD, outline=COL_BORDER_DARK, width=2)
        rcx = 0.5 * (rx0 + rx1)
        d.text((rcx, ry0 + 50), st["gpm_str"], font=self.f_rate_big, fill=pill_col, anchor="mm")
        d.text((rcx, ry0 + 109), st["gpm_sub"], font=self.f_rate_sub, fill=pill_col, anchor="mm")

        # 9. Clean Bold Scenario Timeline Bar ONLY in Footer (1192..1350 — ZERO sources/disclaimers!)
        bx0, bx1 = 44, CANVAS_W - 44
        by = 1266
        bw = bx1 - bx0
        x_p1 = bx0 + (7.0 / 24.0) * bw
        x_p2 = bx0 + (14.0 / 24.0) * bw
        x_p3 = bx0 + (22.0 / 24.0) * bw
        x_now = bx0 + clamp(t_sec / DURATION_SEC, 0.0, 1.0) * bw

        # 4 Scenario Phase Segments
        d.rounded_rectangle([bx0, by - 9, int(round(x_p1)), by + 9], radius=4, fill=(228, 226, 220), outline=(180, 178, 172), width=2)
        d.rounded_rectangle([int(round(x_p1)), by - 9, int(round(x_p2)), by + 9], radius=4, fill=(246, 224, 206), outline=(212, 150, 108), width=2)
        d.rounded_rectangle([int(round(x_p2)), by - 9, int(round(x_p3)), by + 9], radius=4, fill=(246, 214, 214), outline=(200, 114, 114), width=2)
        d.rounded_rectangle([int(round(x_p3)), by - 9, bx1, by + 9], radius=4, fill=(218, 236, 224), outline=(136, 178, 150), width=2)

        # Progress fill
        if x_now > bx0 + 2:
            d.rounded_rectangle([bx0, by - 4, int(round(min(x_now, x_p1))), by + 4], radius=3, fill=COL_PHASE_AMB)
            if x_now > x_p1:
                d.rounded_rectangle([int(round(x_p1)), by - 4, int(round(min(x_now, x_p2))), by + 4], radius=3, fill=COL_PHASE_150)
            if x_now > x_p2:
                d.rounded_rectangle([int(round(x_p2)), by - 4, int(round(min(x_now, x_p3))), by + 4], radius=3, fill=COL_PHASE_400)
            if x_now > x_p3:
                d.rounded_rectangle([int(round(x_p3)), by - 4, int(round(x_now)), by + 4], radius=3, fill=COL_PHASE_REC)

        # Bold phase segment titles above bar + rates/metrics below bar (zero collision)
        segs_meta = [
            (0.5 * (bx0 + x_p1), "0 GPM", "Ambient", COL_PHASE_AMB, t_sec < 7.0),
            (0.5 * (x_p1 + x_p2), "150 GPM", "Moderate (L1)", COL_PHASE_150, 7.0 <= t_sec < 14.0),
            (0.5 * (x_p2 + x_p3), "400 GPM", "Heavy (L1+L2)", COL_PHASE_400, 14.0 <= t_sec < 22.0),
            (0.5 * (x_p3 + bx1), "OFF", "Recovery", COL_PHASE_REC, t_sec >= 22.0),
        ]
        for scx, top_lbl, sub_lbl, col, is_act in segs_meta:
            d.text((scx, by - 30), top_lbl, font=self.f_tick_big, fill=col if is_act else COL_INK_MUTED, anchor="mm")
            d.text((scx, by + 32), sub_lbl, font=self.f_tick_sub, fill=col if is_act else COL_INK_LIGHT, anchor="mm")

        # Phase divider ticks
        for tx in (x_p1, x_p2, x_p3):
            d.line([(tx, by - 14), (tx, by + 14)], fill=COL_PAPER, width=4)
            d.line([(tx, by - 13), (tx, by + 13)], fill=COL_INK_MUTED, width=2)

        # Playhead knob
        r_ph = 11
        d.ellipse([x_now - r_ph - 3, by - r_ph - 3, x_now + r_ph + 3, by + r_ph + 3], fill=COL_PAPER)
        d.ellipse([x_now - r_ph, by - r_ph, x_now + r_ph, by + r_ph], fill=pill_col)
        d.ellipse([x_now - 4.0, by - 4.0, x_now + 4.0, by + 4.0], fill=COL_CARD)

        return np.array(canvas, dtype=np.uint8)


# ---------------------------------------------------------------------------
# Crisp 1920x1080 3-Way Comparison Poster (0 GPM | 150 GPM | 400 GPM)
# ---------------------------------------------------------------------------

def render_3way_poster(
    master_basemap: np.ndarray,
    data: dict[str, Any],
    streamlines: dict[str, list[dict[str, Any]]],
    out_path: Path,
) -> None:
    """Render crisp 1920x1080 3-panel comparison: 0 GPM Ambient | 150 GPM Moderate | 400 GPM Heavy."""
    W, H = 1920, 1080
    canvas = Image.new("RGB", (W, H), COL_PAPER)
    d = ImageDraw.Draw(canvas)

    f_title = ImageFont.truetype(FONT_SERIF_BOLD, 37)
    f_sub = ImageFont.truetype(FONT_SANS_SEMI, 18)
    f_caveat = ImageFont.truetype(FONT_SANS_BOLD, 17)
    f_phdr = ImageFont.truetype(FONT_SANS_BOLD, 24)
    f_psub = ImageFont.truetype(FONT_SANS_SEMI, 17)
    f_badge_big = ImageFont.truetype(FONT_SANS_BOLD, 19)
    f_badge_sm = ImageFont.truetype(FONT_SANS_SEMI, 15)
    f_site = ImageFont.truetype(FONT_SANS_BOLD, 17)
    f_site_hero = ImageFont.truetype(FONT_SANS_BOLD, 20)
    f_dd = ImageFont.truetype(FONT_SANS_BOLD, 16)
    f_leg_t = ImageFont.truetype(FONT_SANS_BOLD, 18)
    f_leg_s = ImageFont.truetype(FONT_SANS_SEMI, 16)
    f_butte = ImageFont.truetype(FONT_SERIF_ITALIC, 16)

    lbl_flat_sm = make_rotated_label("Flat Creek", FONT_SERIF_ITALIC, 18, 70.0, (28, 78, 110, 245))

    # Top Editorial Header + Explicit Screening Caveat Pill
    d.text((28, 14), "Downtown Jackson Benzene Plume · Active Construction Dewatering Comparison", font=f_title, fill=COL_INK, anchor="la")
    meta = data["meta"]
    d.text(
        (28, 66),
        "3D GPU Spatial-K Flow (6×490×355, MB 0.0000%) + 2.0M-Particle 25 m Reactive Transport (t½ = 60 d, R = 1.6, 1,040 ppb core)",
        font=f_sub,
        fill=COL_INK_MUTED,
        anchor="la",
    )
    caveat_txt = "Unmitigated continuous-smear screening bound · Real Town of Jackson tap water tests ND"
    cw_pil = int(d.textlength(caveat_txt, font=f_caveat)) + 26
    cx_pil0 = W - 28 - cw_pil
    d.rounded_rectangle(
        [cx_pil0, 57, W - 28, 91],
        radius=6,
        fill=(252, 243, 236),
        outline=(188, 122, 98),
        width=2,
    )
    d.text((cx_pil0 + 13, 74), caveat_txt, font=f_caveat, fill=(130, 44, 24), anchor="lm")

    # Panel geometry (3 equal 612 px panels, 14 px gutters, 28 px side margins)
    P_XS = (28, 654, 1280)
    P_Y0 = 104
    P_SUB_H = 62
    P_MAP_W = 612
    P_MAP_H = 720
    P_MAP_Y0 = P_Y0 + P_SUB_H  # 166
    P_Y1 = P_MAP_Y0 + P_MAP_H  # 886

    vp = Viewport.from_center(P_MAP_W, P_MAP_H, lon_c=-110.7678, lat_c=43.4796, span_lat=0.0238)
    base_panel = crop_basemap(master_basemap, vp)

    sd = data["snap_days"]
    idx365 = int(np.argmin(np.abs(sd - 365)))

    b0 = meta["scenarios"]["S0_0gpm"]["steady_dewater_budget"]
    b1 = meta["scenarios"]["S1_150gpm"]["steady_dewater_budget"]
    b2 = meta["scenarios"]["S2_400gpm"]["steady_dewater_budget"]
    h1 = meta["flow_solves"]["S1_150gpm"]["hydraulics"]
    h2 = meta["flow_solves"]["S2_400gpm"]["hydraulics"]
    d0_365 = meta["scenarios"]["S0_0gpm"]["day365_snapshot"]
    d1_365 = meta["scenarios"]["S1_150gpm"]["day365_snapshot"]
    d2_365 = meta["scenarios"]["S2_400gpm"]["day365_snapshot"]

    def _excl_sinks_line(b: dict[str, Any], include_cap: bool) -> str:
        # Exclusive steady-window sink shares normalized to total sink outflow (= 100%)
        sump_g = float(b["sump_g_day"])
        bio_g = float(b["biodegradation_g_day"])
        fc_g = float(b["flat_creek_gaining_g_day"])
        other_g = float(b["wsk_well_g_day"]) + float(b["domain_exit_g_day"]) + float(b.get("elk_refuge_g_day", 0.0)) + float(b.get("other_gaining_river_g_day", 0.0)) + float(b.get("ring_eviction_g_day", 0.0))
        tot_g = max(sump_g + bio_g + fc_g + other_g, 1e-6)
        p_cap = 100.0 * sump_g / tot_g
        p_bio = 100.0 * bio_g / tot_g
        p_fc = 100.0 * fc_g / tot_g
        p_oth = max(0.0, 100.0 - round(p_cap, 1) - round(p_bio, 1) - round(p_fc, 1))
        if include_cap:
            return f"Sinks (100%): Cap {p_cap:.1f}% + Bio {p_bio:.1f}% + Crk {p_fc:.1f}% + Ex {p_oth:.1f}%"
        return f"Sinks (100%): Bio {p_bio:.1f}% + Crk {p_fc:.1f}% + Exit/WSK {p_oth:.1f}%"

    panels = [
        {
            "title": "1 · 0 GPM Ambient Baseline",
            "sub": "Municipal wells only (WSK -538 gpm, Elk Refuge -2,344 gpm)",
            "accent": COL_PHASE_AMB,
            "gpm": 0.0,
            "ppb": np.maximum(data["c1_s0"][idx365], data["c2_s0"][idx365]),
            "dd": np.zeros_like(data["dd_150"]),
            "sl_key": "s0",
            "kpi_1": f"Sump: 0 g/d (No pump) · >5 ppb: {d0_365['area_gt5_ha']:.1f} ha",
            "kpi_2": _excl_sinks_line(b0, include_cap=False),
            "kpi_3": f"Crossed SW (intermediate): {b0['past_losing_flat_creek_pct']:.0f}% · WSK* {b0['wsk_well_ppb']:.1f} ppb",
        },
        {
            "title": "2 · 150 GPM Moderate (L1 Mogul)",
            "sub": f"Pit DD {h1['peaceman_pit_drawdown_l1_ft']:.2f} ft (sump {h1['peaceman_sump_1m_drawdown_l1_ft']:.2f} ft) · Downtown FC depl {h1['flat_creek_depletion_gpm']:.0f} gpm",
            "accent": COL_PHASE_150,
            "gpm": 150.0,
            "ppb": np.maximum(data["c1_s1"][idx365], data["c2_s1"][idx365]),
            "dd": data["dd_150"],
            "sl_key": "s1",
            "kpi_1": f"Raw Sump: {b1['sump_raw_ppb']:.0f} ppb ({b1['sump_g_day']:.0f} g/d · {b1['sump_x_epa_mcl']:.0f}× MCL)",
            "kpi_2": _excl_sinks_line(b1, include_cap=True),
            "kpi_3": f"Crossed SW (intermediate): {b1['past_losing_flat_creek_pct']:.0f}% · WSK* {b1['wsk_well_ppb']:.1f} ppb",
        },
        {
            "title": "3 · 400 GPM Heavy (65% L1 + 35% L2)",
            "sub": f"Pit DD {h2['peaceman_pit_drawdown_l1_ft']:.2f} ft (sump {h2['peaceman_sump_1m_drawdown_l1_ft']:.2f} ft) · Downtown FC depl {h2['flat_creek_depletion_gpm']:.0f} gpm",
            "accent": COL_PHASE_400,
            "gpm": 400.0,
            "ppb": np.maximum(data["c1_s2"][idx365], data["c2_s2"][idx365]),
            "dd": data["dd_400"],
            "sl_key": "s2",
            "kpi_1": f"Raw Sump: {b2['sump_raw_ppb']:.0f} ppb ({b2['sump_g_day']:.0f} g/d · {b2['sump_x_epa_mcl']:.0f}× MCL)",
            "kpi_2": _excl_sinks_line(b2, include_cap=True),
            "kpi_3": f"Crossed SW (intermediate): {b2['past_losing_flat_creek_pct']:.0f}% · WSK* {b2['wsk_well_ppb']:.1f} ppb",
        },
    ]

    for px0, p in zip(P_XS, panels):
        # Sub-header card
        d.rectangle([px0, P_Y0, px0 + P_MAP_W - 1, P_MAP_Y0], fill=COL_CARD, outline=COL_BORDER_DARK, width=2)
        d.rectangle([px0, P_Y0, px0 + P_MAP_W - 1, P_Y0 + 6], fill=p["accent"])
        d.text((px0 + 14, P_Y0 + 12), p["title"], font=f_phdr, fill=p["accent"], anchor="la")
        d.text((px0 + 14, P_Y0 + 40), p["sub"], font=f_psub, fill=COL_INK_MUTED, anchor="la")

        # Map composite
        m_rgb = base_panel.copy()
        draw_streamlines(m_rgb, streamlines[p["sl_key"]], 3.5, vp, alpha=0.26)
        ppb_vp = warp_utm25_to_vp(p["ppb"], data["corners_wgs84"], vp)
        composite_benzene_plume(m_rgb, ppb_vp, line_scale=0.78)
        dd_vp = warp_utm25_to_vp(p["dd"], data["corners_wgs84"], vp)
        dd_lbls = composite_drawdown_contours(m_rgb, dd_vp, vp, line_scale=0.80)
        draw_sump_and_markers(m_rgb, vp, p["gpm"], 0.35, marker_scale=0.82)

        pil_m = Image.fromarray(m_rgb, mode="RGB")
        md = ImageDraw.Draw(pil_m)

        # Flat Creek rotated label (cleanly along northern gaining Flat Creek above 417 N. Glenwood)
        fx, fy = vp.to_px(-110.7646, 43.4882)
        pil_m.paste(lbl_flat_sm, (int(round(fx - lbl_flat_sm.width / 2)), int(round(fy - lbl_flat_sm.height / 2))), lbl_flat_sm)

        # Inline drawdown labels
        for lx, ly, ltxt, lanc in dd_lbls:
            x_off = 5 if lanc == "lm" else 0
            draw_halo_text(md, (lx + x_off, ly), ltxt, f_dd, COL_DD_BOLD, halo_w=3, anchor=lanc)

        # Key labels inside panel (clean, collision-free)
        bx, by = vp.to_px(-110.7770, 43.4854)
        draw_halo_text(md, (bx, by), "E. Gros Ventre Butte", f_butte, (96, 90, 80), halo_w=3, anchor="mm")

        gx, gy = vp.to_px(*GLENWOOD_417_LONLAT)
        draw_halo_text(md, (gx - 9, gy - 8), "417 N. Glenwood", f_site, COL_BENZ_CORE_LINE, halo_w=3, anchor="rm")

        mx, my = vp.to_px(*MOGUL_LONLAT)
        draw_halo_text(md, (mx + 18, my - 6), "Mogul", f_site_hero, COL_INK, halo_w=4, anchor="lm")

        tx, ty = vp.to_px(*TOWN_SQUARE_LONLAT)
        draw_halo_text(md, (tx + 10, ty), "Town Sq.", f_site, COL_INK_MUTED, halo_w=3, anchor="lm")

        mlx, mly = vp.to_px(*MILLWARD_50_LONLAT)
        draw_halo_text(md, (mlx + 10, mly + 10), "50 S. Millward", f_site, COL_INK, halo_w=3, anchor="lm")

        jx, jy = vp.to_px(*JACKSON_175_LONLAT)
        draw_halo_text(md, (jx - 10, jy - 3), "175 N. Jackson", f_site, COL_DD_BOLD, halo_w=3, anchor="rm")

        wx, wy = vp.to_px(*WSK_WELL_LONLAT)
        draw_halo_text(md, (wx + 12, wy), "West Snow King", f_site, COL_MOSS, halo_w=4, anchor="lm")

        # Compact bottom-right live KPI badge inside map (over empty SE Snow King flank — zero overlap!)
        # Separates exclusive 100% sinks from intermediate SW crossing flux with a clean hairline divider.
        bw_c, bh_c = 408, 96
        bx_c, by_c = P_MAP_W - bw_c - 10, P_MAP_H - bh_c - 10
        badge = Image.new("RGBA", (bw_c, bh_c), (0, 0, 0, 0))
        bd = ImageDraw.Draw(badge)
        bd.rounded_rectangle([0, 0, bw_c - 1, bh_c - 1], radius=8, fill=(255, 255, 255, 242), outline=(*p["accent"], 255), width=2)
        bd.text((12, 10), p["kpi_1"], font=f_badge_big, fill=(*p["accent"], 255), anchor="la")
        bd.text((12, 38), p["kpi_2"], font=f_badge_sm, fill=(*COL_INK, 255), anchor="la")
        bd.line([(12, 62), (bw_c - 12, 62)], fill=(214, 210, 202, 255), width=1)
        bd.text((12, 68), p["kpi_3"], font=f_badge_sm, fill=(*COL_INK_MUTED, 255), anchor="la")
        pil_m.paste(badge, (bx_c, by_c), badge)

        canvas.paste(pil_m, (px0, P_MAP_Y0))
        d.rectangle([px0, P_MAP_Y0, px0 + P_MAP_W - 1, P_Y1 - 1], outline=COL_BORDER_DARK, width=2)

    # Bottom Unified Legend + Quantitative Summary Strip (y = 898..1056)
    ly0, ly1 = 898, 954
    d.rounded_rectangle([28, ly0, W - 28, ly1], radius=8, fill=COL_CARD, outline=COL_BORDER_DARK, width=2)
    cy = 0.5 * (ly0 + ly1)
    x = 48
    d.text((x, cy), "BENZENE:", font=f_leg_t, fill=COL_INK_MUTED, anchor="lm")
    x += 108
    for col_f, col_o, lbl in (
        (COL_BENZ_TRACE, COL_BENZ_TRACE_LINE, "1–5 ppb"),
        (COL_BENZ_MCL, COL_BENZ_MCL_LINE, "5–50 ppb (>EPA MCL)"),
        (COL_BENZ_CORE, COL_BENZ_CORE_LINE, ">50 ppb core"),
    ):
        d.rounded_rectangle([x, cy - 9, x + 32, cy + 9], radius=3, fill=col_f, outline=col_o, width=2)
        d.text((x + 40, cy), lbl, font=f_leg_t, fill=COL_INK, anchor="lm")
        x += int(d.textlength(lbl, font=f_leg_t)) + 68

    d.line([(x, cy), (x + 36, cy)], fill=COL_DD_LINE, width=3)
    d.text((x + 44, cy), "Drawdown (0.25 / 0.5 / 1.0 ft)", font=f_leg_t, fill=COL_DD_BOLD, anchor="lm")
    x += 312
    d.rectangle([x, cy - 8, x + 16, cy + 8], fill=COL_PHASE_400, outline=COL_INK, width=1)
    d.text((x + 24, cy), "Mogul Sump", font=f_leg_t, fill=COL_INK, anchor="lm")
    x += 160
    d.ellipse([x, cy - 9, x + 18, cy + 9], fill=COL_MOSS, outline=COL_INK, width=1)
    d.ellipse([x + 6, cy - 3, x + 12, cy + 3], fill=COL_CARD)
    d.text((x + 26, cy), "West Snow King Well", font=f_leg_t, fill=COL_INK, anchor="lm")

    # Crisp 4-card key findings strip below legend (y = 966..1056)
    s30 = meta["sensitivity"]["biodegradation_half_life"]["t_half_30d"]["S2"]["budget"]
    s90 = meta["sensitivity"]["biodegradation_half_life"]["t_half_90d"]["S2"]["budget"]
    cards = [
        (
            "RAW SUMP EFFLUENT (WITHOUT GAC)",
            f"150 GPM: {b1['sump_raw_ppb']:.0f} ppb ({b1['sump_g_day']:.0f} g/d)",
            f"400 GPM: {b2['sump_raw_ppb']:.0f} ppb ({b2['sump_g_day']:.0f} g/d · {b2['sump_annual_kg']:.0f} kg/yr)",
            COL_PHASE_400,
        ),
        (
            "FLAT CREEK INDUCED DEPLETION",
            f"{h2['flat_creek_depletion_pct_of_pump']:.1f}% from downtown gaining reach ({h2['flat_creek_basin_depletion_pct_of_pump']:.0f}% basin-wide)",
            f"Downtown: {h1['flat_creek_depletion_gpm']:.0f} gpm (150) · {h2['flat_creek_depletion_gpm']:.0f} gpm (400 GPM)",
            COL_DD_BOLD,
        ),
        (
            "BYPASS & MUNICIPAL RECEPTORS (*SCREENING)",
            f"{100.0 - b2['sump_pct']:.1f}% of smear load bypasses 400 GPM sump",
            f"175 N. Jackson {d2_365['receptors_ppb']['jackson_175_l1']:.0f} ppb · WSK {b2['wsk_well_ppb']:.1f} ppb* (real tap ND)",
            COL_MOSS,
        ),
        (
            "BIODEGRADATION SENSITIVITY (t½)",
            f"30–90 d range at 400 GPM Mogul dewatering:",
            f"Sump {s90['sump_raw_ppb']:.0f}–{s30['sump_raw_ppb']:.0f} ppb · WSK {s30['wsk_well_ppb']:.1f}–{s90['wsk_well_ppb']:.1f} ppb",
            COL_INK,
        ),
    ]
    cw = (W - 56 - 36) // 4
    for i, (hdr, l1, l2, col) in enumerate(cards):
        cx0 = 28 + i * (cw + 12)
        d.rounded_rectangle([cx0, 966, cx0 + cw, 1054], radius=8, fill=COL_CARD, outline=COL_BORDER_DARK, width=2)
        d.rectangle([cx0, 966, cx0 + 6, 1054], fill=col)
        d.text((cx0 + 16, 976), hdr, font=f_badge_sm, fill=col, anchor="la")
        d.text((cx0 + 16, 1002), l1, font=f_leg_s, fill=COL_INK, anchor="la")
        d.text((cx0 + 16, 1025), l2, font=f_leg_s, fill=COL_INK_MUTED, anchor="la")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, optimize=True)
    print(f"[3WAY] Saved {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


# ---------------------------------------------------------------------------
# 2-Pass Palette GIF Encoder (<= 10.0 MB)
# ---------------------------------------------------------------------------

def encode_gif_from_mp4(mp4_path: Path, gif_path: Path, palette_path: Path) -> tuple[int, int, int]:
    configs = [
        (540, 8, 64, "none"),
        (500, 8, 48, "none"),
        (480, 6, 64, "none"),
        (460, 6, 48, "none"),
        (420, 6, 48, "none"),
    ]
    for width, fps, max_colors, dither in configs:
        vf_pal = f"fps={fps},scale={width}:-1:flags=lanczos,palettegen=max_colors={max_colors}:stats_mode=diff"
        subprocess.run(
            [FFMPEG_BIN, "-y", "-v", "warning", "-i", str(mp4_path), "-vf", vf_pal, "-frames:v", "1", "-update", "1", str(palette_path)],
            check=True,
        )
        lavfi = f"fps={fps},scale={width}:-1:flags=lanczos[x];[x][1:v]paletteuse=dither={dither}:diff_mode=rectangle"
        subprocess.run(
            [FFMPEG_BIN, "-y", "-v", "warning", "-i", str(mp4_path), "-i", str(palette_path), "-lavfi", lavfi, "-loop", "0", str(gif_path)],
            check=True,
        )
        mb = gif_path.stat().st_size / (1024 * 1024)
        gh = int(round(width * CANVAS_H / CANVAS_W))
        print(f"  [GIF] {width}x{gh} @ {fps}fps ({max_colors} colors): {mb:.2f} MB", flush=True)
        if mb <= 9.6:
            return width, gh, fps
    lw = configs[-1][0]
    return lw, int(round(lw * CANVAS_H / CANVAS_W)), configs[-1][1]


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description="Render Model 3 Downtown Jackson Benzene phone animation & 3-way poster")
    parser.add_argument("--posters-only", action="store_true", help="Render only the 2 PNG posters for fast visual QA")
    args = parser.parse_args()

    t0 = time.perf_counter()
    MEDIA_DIR.mkdir(parents=True, exist_ok=True)

    print("1/5 Loading Model 3 GPU 25 m benzene snapshots & JSON metadata...", flush=True)
    npz = np.load(BENZENE_NPZ_PATH)
    meta = json.loads(BENZENE_JSON_PATH.read_text(encoding="utf-8"))
    tr_utm_wgs = pyproj.Transformer.from_crs("EPSG:26912", "EPSG:4326", always_xy=True)

    corners_utm = [
        (X_MIN_25, Y_MAX_25),
        (X_MAX_25, Y_MAX_25),
        (X_MAX_25, Y_MIN_25),
        (X_MIN_25, Y_MIN_25),
    ]
    corners_wgs84 = [tr_utm_wgs.transform(x, y) for x, y in corners_utm]

    data = {
        "meta": meta,
        "xc_25": npz["xc_25"],
        "yc_25": npz["yc_25"],
        "snap_days": npz["snap_days"],
        "c1_s0": npz["conc_l1_s0"],
        "c1_s1": npz["conc_l1_s1"],
        "c1_s2": npz["conc_l1_s2"],
        "c2_s0": npz["conc_l2_s0"],
        "c2_s1": npz["conc_l2_s1"],
        "c2_s2": npz["conc_l2_s2"],
        "dd_150": npz["drawdown_150_l1_ft_25"],
        "dd_400": npz["drawdown_400_l1_ft_25"],
        "sump_ppb_s1": npz["sump_ppb_s1"],
        "sump_ppb_s2": npz["sump_ppb_s2"],
        "sump_gd_s1": npz["sump_g_day_s1"],
        "sump_gd_s2": npz["sump_g_day_s2"],
        "corners_wgs84": corners_wgs84,
    }

    print("2/5 Building 10 m 3DEP DEM Downtown Jackson basemap + Teton County streets + Flat Creek...", flush=True)
    master_basemap, _ = build_downtown_basemap()
    streamlines = {
        "s0": build_scenario_streamlines(npz["vx_s0_25"], npz["vy_s0_25"], npz["xc_25"], npz["yc_25"], tr_utm_wgs, seed=9001),
        "s1": build_scenario_streamlines(npz["vx_s1_25"], npz["vy_s1_25"], npz["xc_25"], npz["yc_25"], tr_utm_wgs, seed=9001),
        "s2": build_scenario_streamlines(npz["vx_s2_25"], npz["vy_s2_25"], npz["xc_25"], npz["yc_25"], tr_utm_wgs, seed=9001),
    }
    print(f"    Basemap {master_basemap.shape} | Streamlines: s0={len(streamlines['s0'])}, s1={len(streamlines['s1'])}, s2={len(streamlines['s2'])}", flush=True)

    print("3/5 Rendering 1920x1080 3-Way Comparison Poster + 1080x1350 400 GPM Phone Poster...", flush=True)
    render_3way_poster(master_basemap, data, streamlines, OUT_3WAY)
    phone_renderer = PhoneBenzeneRenderer(master_basemap, data, streamlines)
    poster_frame_idx = int(20.0 * FPS)  # steady 400 GPM Heavy Dewatering frame
    poster_rgb = phone_renderer.render_frame(poster_frame_idx, steady_poster_override=True)
    Image.fromarray(poster_rgb, mode="RGB").save(OUT_POSTER, optimize=True)
    print(f"[POSTER] Saved {OUT_POSTER} ({OUT_POSTER.stat().st_size / 1024:.1f} KB)", flush=True)

    if args.posters_only:
        print(f"Posters-only complete in {time.perf_counter() - t0:.1f}s!", flush=True)
        return 0

    print(f"4/5 Rendering {NUM_FRAMES} frames ({CANVAS_W}x{CANVAS_H} @ {FPS} fps, {DURATION_SEC:.0f} s) via h264_nvenc -> {OUT_MP4.name}...", flush=True)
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
    t_enc = time.perf_counter()
    for fidx in range(NUM_FRAMES):
        rgb = phone_renderer.render_frame(fidx)
        proc.stdin.write(rgb.tobytes())
        if (fidx + 1) % 120 == 0 or fidx == NUM_FRAMES - 1:
            print(f"    Rendered {fidx + 1}/{NUM_FRAMES} frames ({time.perf_counter() - t_enc:.1f}s)", flush=True)
    proc.stdin.close()
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg h264_nvenc failed with exit code {ret}")
    print(f"[MP4] Saved {OUT_MP4} ({OUT_MP4.stat().st_size / (1024*1024):.2f} MB) in {time.perf_counter() - t_enc:.1f}s", flush=True)

    print(f"5/5 Encoding <=10 MB 2-pass palette GIF -> {OUT_GIF.name}...", flush=True)
    pal_tmp = GPU_DIR / "palette_jackson_benzene.png"
    encode_gif_from_mp4(OUT_MP4, OUT_GIF, pal_tmp)
    if pal_tmp.exists():
        pal_tmp.unlink()
    assert OUT_GIF.stat().st_size <= 10 * 1024 * 1024, "GIF exceeded 10.0 MB!"

    print(f"[DONE] All Model 3 visuals rendered in {time.perf_counter() - t0:.1f}s!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
