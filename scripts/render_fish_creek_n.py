#!/usr/bin/env python3
"""
Model 1 (Neon M1): Phone-First 1080x1350 Editorial Animation & Posters
for West Bank / Fish Creek Multi-Source Nitrogen (NO3-N) 3D GPU Model.

Visual standard matches scripts/render_pfas_social.py:
  - 1080x1350 (4:5 portrait), HEADER_H=172, MAP_W=1032, MAP_H=1020, FOOTER_Y0=1192
  - Tufte archival paper (#f7f6f2) palette, 22-70 px phone-first typography
  - ZERO explanatory prose callout cards, ZERO footer source/disclaimer text
  - 24.0 s (720 frames @ 30 fps):
      0-12 s: 1995 -> 2026 TODAY full West Bank corridor NO3-N plumes (0.5 / 2.0 / 5.0 mg/L)
              + live WSEO drinking wells + Fish Creek added N source-share bar
     12-24 s: 2026 -> 2036 crisp side-by-side A/B Mitigation Split
              (Left: Scenario A Baseline | Right: Scenario B Sewer + BNR + Turf BMP)
              with live Fish Creek N load reduction & source-share comparison bars

Strict owned outputs:
  - /srv/work/powjh-water-map/static/media/fish_creek_n.mp4
  - /srv/work/powjh-water-map/static/media/fish_creek_n.gif
  - /srv/work/powjh-water-map/static/media/fish_creek_n_2026.png
  - /srv/work/powjh-water-map/static/media/fish_creek_n_2036_ab.png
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
from scipy.ndimage import gaussian_filter
import shapefile

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------
ROOT_DIR = Path("/srv/work/powjh-water-map")
DATA_DIR = ROOT_DIR / "data"
MEDIA_DIR = ROOT_DIR / "static" / "media"
CACHE_DIR = Path("/hd2/cache/powjh-water-map")

GPU_NPZ_PATH = CACHE_DIR / "mf6" / "gpu" / "gpu_fish_creek_n.npz"
GPU_JSON_PATH = DATA_DIR / "gpu_fish_creek_n.json"
FLOW_BIN_PATH = DATA_DIR / "flow_field.bin"
FLOW_META_PATH = DATA_DIR / "flow_field_meta.json"
WELLS_GEOJSON_PATH = DATA_DIR / "wells.geojson"
IMPAIRED_STREAMS_PATH = DATA_DIR / "impaired_streams.geojson"
DEM_PATH = CACHE_DIR / "dem" / "jh_3dep_10m.tif"
NHD_PATH = CACHE_DIR / "nhd_streams_cache.json"
ROADS_ZIP_PATH = CACHE_DIR / "tetonwy" / "roads_shp.zip"

OUT_MP4 = MEDIA_DIR / "fish_creek_n.mp4"
OUT_GIF = MEDIA_DIR / "fish_creek_n.gif"
OUT_POSTER_2026 = MEDIA_DIR / "fish_creek_n_2026.png"
OUT_POSTER_2036_AB = MEDIA_DIR / "fish_creek_n_2036_ab.png"

FFMPEG_BIN = "/usr/bin/ffmpeg"

# Exact phone-first 1080x1350 layout geometry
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
FOOTER_Y0 = MAP_Y1            # 1192..1350 (158 px clean timeline only)

# Split A/B panel dimensions inside MAP_W x MAP_H
SPLIT_DIV_W = 8
HALF_W = (MAP_W - SPLIT_DIV_W) // 2  # 512

# High-resolution West Bank master basemap bounds
MASTER_LAT_MIN = 43.4320
MASTER_LAT_MAX = 43.6180
MASTER_LON_MIN = -110.9550
MASTER_LON_MAX = -110.7400
MASTER_W = 2400
MASTER_H = 2600

SIM_START_YR = 1995.00
SIM_TODAY_YR = 2026.874
SIM_END_YR = 2036.8743

M_TO_FT = 3.280839895013123
LB_TO_KG = 0.45359237

# Editorial Tufte Archival Paper Palette
COL_PAPER = (247, 246, 242)          # #f7f6f2
COL_CARD = (255, 255, 255)           # #ffffff
COL_BORDER = (216, 213, 205)         # #d8d5cd
COL_BORDER_DARK = (188, 183, 173)    # #bcb7ad
COL_INK = (29, 35, 32)               # #1d2320
COL_INK_MUTED = (90, 99, 93)         # #5a635d
COL_INK_LIGHT = (122, 130, 125)      # #7a827d
COL_RIVER = (44, 93, 124)            # #2c5d7c
COL_CREEK = (32, 118, 158)           # #20769e (crisp Fish Creek blue)
COL_MOSS = (47, 107, 71)             # #2f6b47 (Mitigated Scenario B accent)

# Nitrate (NO3-N) Concentration Tier Palette (warm amber -> terracotta -> crimson)
COL_N_ELEV = (238, 184, 72)          # 0.5-2.0 mg/L warm golden amber
COL_N_ELEV_LINE = (168, 114, 24)     # 0.5 mg/L dashed contour
COL_N_IMPACT = (212, 92, 38)         # 2.0-5.0 mg/L burnt terracotta (>2 mg/L POWJH threshold)
COL_N_IMPACT_LINE = (156, 54, 18)    # 2.0 mg/L solid contour
COL_N_HIGH = (138, 28, 24)           # >5.0 mg/L deep brick crimson
COL_N_HIGH_LINE = (84, 14, 12)       # 5.0 mg/L bold contour

COL_WELL_IDLE = (128, 134, 130)
COL_WELL_05 = (196, 98, 28)          # Wells >0.5 mg/L
COL_WELL_20 = (146, 28, 22)          # Wells >2.0 mg/L
COL_ACCENT_RUST = (176, 74, 36)      # TODAY / Baseline A accent

# 6-Source Stacked Bar Colors (ordered visually by Fish Creek impact)
# keys: septic, tvwsd_uic, livestock_bg, lawns, golf, apwsd_uic
SRC_BAR_SPEC = [
    ("septic",       "Septic",    (194, 78, 40)),   # Terracotta
    ("tvwsd_uic",    "TVWSD",     (128, 52, 98)),   # Plum-burgundy
    ("livestock_bg", "Livestock", (166, 132, 68)),  # Ochre
    ("lawns",        "Lawns",     (86, 142, 82)),   # Lawn green
    ("golf",         "Golf",      (44, 118, 114)),  # Teal-pine
    ("apwsd_uic",    "APWSD",     (82, 108, 148)),  # Slate blue
]

# Font paths
FONT_SERIF_BOLD = "/usr/share/fonts/truetype/noto/NotoSerif-Bold.ttf"
FONT_SERIF_ITALIC = "/usr/share/fonts/truetype/noto/NotoSerif-Italic.ttf"
FONT_SANS_REG = "/usr/share/fonts/truetype/lato/Lato-Regular.ttf"
FONT_SANS_SEMI = "/usr/share/fonts/truetype/lato/Lato-Semibold.ttf"
FONT_SANS_BOLD = "/usr/share/fonts/truetype/lato/Lato-Bold.ttf"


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


def smoothstep(edge0: float, edge1: float, x: float) -> float:
    t = clamp((x - edge0) / max(1e-9, edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def smoothstep_arr(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / max(1e-9, edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


@dataclass(frozen=True)
class CameraView:
    lon_c: float
    lat_c: float
    span_lat: float
    span_lon: float
    lon_min: float
    lon_max: float
    lat_min: float
    lat_max: float
    w_px: int
    h_px: int
    m_per_px: float
    mile_px: float

    @classmethod
    def from_center(cls, lon_c: float, lat_c: float, span_lat: float, w_px: int, h_px: int) -> "CameraView":
        m_lat = meters_per_deg_lat(lat_c)
        m_lon = meters_per_deg_lon(lat_c)
        span_lon = span_lat * (w_px / h_px) * (m_lat / m_lon)
        m_per_px = (span_lat * m_lat) / h_px
        mile_px = 1609.344 / m_per_px
        return cls(
            lon_c=lon_c, lat_c=lat_c, span_lat=span_lat, span_lon=span_lon,
            lon_min=lon_c - 0.5 * span_lon, lon_max=lon_c + 0.5 * span_lon,
            lat_min=lat_c - 0.5 * span_lat, lat_max=lat_c + 0.5 * span_lat,
            w_px=w_px, h_px=h_px, m_per_px=m_per_px, mile_px=mile_px,
        )

    def to_px(self, lon: float, lat: float) -> tuple[float, float]:
        x = (lon - self.lon_min) / self.span_lon * self.w_px
        y = (self.lat_max - lat) / self.span_lat * self.h_px
        return x, y

    def arrays_to_px(self, lons: np.ndarray, lats: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        xs = (lons - self.lon_min) / self.span_lon * self.w_px
        ys = (self.lat_max - lats) / self.span_lat * self.h_px
        return xs, ys


def master_lonlat_to_px(lon: float, lat: float) -> tuple[float, float]:
    x = (lon - MASTER_LON_MIN) / (MASTER_LON_MAX - MASTER_LON_MIN) * MASTER_W
    y = (MASTER_LAT_MAX - lat) / (MASTER_LAT_MAX - MASTER_LAT_MIN) * MASTER_H
    return x, y


# Cameras:
# Full corridor (0-12 s & 2026 poster): Teton Village -> Shooting Star -> Teton Pines -> Aspens -> Wilson -> Crescent H
CAM_FULL = CameraView.from_center(lon_c=-110.8480, lat_c=43.5245, span_lat=0.1480, w_px=MAP_W, h_px=MAP_H)
# Half-panel A/B Split (12-24 s & 2036 A/B poster): framed cleanly between top banner and bottom A/B comparison card
CAM_HALF = CameraView.from_center(lon_c=-110.8495, lat_c=43.5180, span_lat=0.1580, w_px=HALF_W, h_px=MAP_H)


# ---------------------------------------------------------------------------
# FlowField Loader (alluvial tint + streamlines)
# ---------------------------------------------------------------------------
class FlowField:
    def __init__(self, meta: dict[str, Any], raw: bytes) -> None:
        self.nx = int(meta["nx"])
        self.ny = int(meta["ny"])
        self.west, self.south, self.east, self.north = [float(x) for x in meta["bbox"]]
        self.dx = float(meta["dx_deg"])
        self.dy = float(meta["dy_deg"])
        self.inv_dx = 1.0 / self.dx
        self.inv_dy = 1.0 / self.dy
        n = self.nx * self.ny
        layers = meta["layers"]
        self.vx_raw = np.frombuffer(raw, dtype="<i2", count=n, offset=layers["vx_cm_day"]["byte_offset"]).reshape(self.ny, self.nx)
        self.vy_raw = np.frombuffer(raw, dtype="<i2", count=n, offset=layers["vy_cm_day"]["byte_offset"]).reshape(self.ny, self.nx)
        self.wt_raw = np.frombuffer(raw, dtype="<u2", count=n, offset=layers["wt_ft_x2"]["byte_offset"]).reshape(self.ny, self.nx)
        self.geol_raw = np.frombuffer(raw, dtype="u1", count=n, offset=layers["geol_class"]["byte_offset"]).reshape(self.ny, self.nx)
        self.vx_mult = 1.0 / float(layers["vx_cm_day"]["scale"])
        self.vy_mult = 1.0 / float(layers["vy_cm_day"]["scale"])

    def sample(self, lon: float, lat: float) -> tuple[bool, float, float, int]:
        if lon < self.west or lon > self.east or lat < self.south or lat > self.north:
            return (False, 0.0, 0.0, 0)
        fx = (lon - self.west) * self.inv_dx - 0.5
        fy = (self.north - lat) * self.inv_dy - 0.5
        c0, r0 = math.floor(fx), math.floor(fy)
        tx, ty = fx - c0, fy - r0
        w_sum = vx_sum = vy_sum = 0.0
        best_w, best_geol = -1.0, 0
        for r, wy in ((r0, 1.0 - ty), (r0 + 1, ty)):
            if 0 <= r < self.ny:
                for c, wx in ((c0, 1.0 - tx), (c0 + 1, tx)):
                    if 0 <= c < self.nx:
                        g = int(self.geol_raw[r, c])
                        wv = int(self.wt_raw[r, c])
                        if g > 0 and wv > 0:
                            w = wx * wy
                            w_sum += w
                            vx_sum += w * int(self.vx_raw[r, c])
                            vy_sum += w * int(self.vy_raw[r, c])
                            if w > best_w:
                                best_w, best_geol = w, g
        if w_sum <= 0.0 or best_geol <= 0:
            return (False, 0.0, 0.0, 0)
        inv_w = 1.0 / w_sum
        return (True, vx_sum * inv_w * self.vx_mult, vy_sum * inv_w * self.vy_mult, best_geol)


# ---------------------------------------------------------------------------
# Basemap & Geographic Feature Builders
# ---------------------------------------------------------------------------
def build_master_basemap(ff: FlowField) -> np.ndarray:
    with rasterio.open(DEM_PATH) as src:
        win = from_bounds(MASTER_LON_MIN, MASTER_LAT_MIN, MASTER_LON_MAX, MASTER_LAT_MAX, src.transform)
        dem = src.read(1, window=win).astype(np.float32)

    dem_rs = cv2.resize(dem, (MASTER_W, MASTER_H), interpolation=cv2.INTER_CUBIC)
    dem_smooth = gaussian_filter(dem_rs, sigma=1.3)

    lat_mid = 0.5 * (MASTER_LAT_MIN + MASTER_LAT_MAX)
    m_per_px_x = (MASTER_LON_MAX - MASTER_LON_MIN) * meters_per_deg_lon(lat_mid) / MASTER_W
    m_per_px_y = (MASTER_LAT_MAX - MASTER_LAT_MIN) * meters_per_deg_lat(lat_mid) / MASTER_H

    dz_dy, dz_dx = np.gradient(dem_smooth, m_per_px_y, m_per_px_x)
    dz_dn = -dz_dy
    slope = np.arctan(np.hypot(dz_dx, dz_dn) * 1.45)
    aspect = np.arctan2(dz_dn, dz_dx)

    def calc_hs(az_deg: float, alt_deg: float) -> np.ndarray:
        sun_ang = math.pi / 2.0 - math.radians(az_deg)
        alt = math.radians(alt_deg)
        return np.clip(math.sin(alt) * np.cos(slope) + math.cos(alt) * np.sin(slope) * np.cos(sun_ang - aspect), 0.0, 1.0)

    hs = 0.72 * calc_hs(315.0, 42.0) + 0.28 * calc_hs(265.0, 35.0)
    flat_val = 0.72 * math.sin(math.radians(42.0)) + 0.28 * math.sin(math.radians(35.0))
    relief = np.clip((hs - flat_val) * 1.08, -0.42, 0.32)

    elev_ft = dem_smooth * M_TO_FT
    upland = np.clip((elev_ft - 6350.0) / 900.0, 0.0, 1.0)
    base_rgb = np.zeros((MASTER_H, MASTER_W, 3), dtype=np.float32)
    base_rgb[:, :, 0] = np.clip(246.0 - 7.0 * upland + 25.0 * relief, 208, 253)
    base_rgb[:, :, 1] = np.clip(244.0 - 10.0 * upland + 24.0 * relief, 204, 252)
    base_rgb[:, :, 2] = np.clip(237.0 - 14.0 * upland + 23.0 * relief, 194, 248)

    # 100 ft topo contours
    contour_mask = np.zeros((MASTER_H, MASTER_W), dtype=np.float32)
    for level in range(6000, 8600, 100):
        diff = elev_ft - float(level)
        contour_mask[:, :-1] = np.maximum(contour_mask[:, :-1], ((diff[:, :-1] * diff[:, 1:]) <= 0).astype(np.float32))
        contour_mask[:-1, :] = np.maximum(contour_mask[:-1, :], ((diff[:-1, :] * diff[1:, :]) <= 0).astype(np.float32))
    contour_mask = gaussian_filter(contour_mask, sigma=0.7) * 0.22
    for ch, col_c in enumerate((162.0, 154.0, 138.0)):
        base_rgb[:, :, ch] = base_rgb[:, :, ch] * (1.0 - contour_mask) + col_c * contour_mask

    # Soft alluvial tint
    lons_arr = np.linspace(MASTER_LON_MIN, MASTER_LON_MAX, MASTER_W)
    lats_arr = np.linspace(MASTER_LAT_MAX, MASTER_LAT_MIN, MASTER_H)
    cols_ff = np.clip(((lons_arr - ff.west) / ff.dx).astype(np.int32), 0, ff.nx - 1)
    rows_ff = np.clip(((ff.north - lats_arr) / ff.dy).astype(np.int32), 0, ff.ny - 1)
    geol_map = ff.geol_raw[rows_ff[:, None], cols_ff[None, :]]
    alluv_mask = gaussian_filter(np.isin(geol_map, [1, 2, 3]).astype(np.float32), sigma=5.0)
    tint = np.array([248.0, 247.0, 242.0], dtype=np.float32)
    base_rgb = base_rgb * (1.0 - 0.16 * alluv_mask[:, :, None]) + tint[None, None, :] * (0.16 * alluv_mask[:, :, None])
    img = np.clip(base_rgb, 0, 255).astype(np.uint8)

    # Real Teton County roads
    highways, collectors, local_roads = [], [], []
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
            if (max(lons) < MASTER_LON_MIN - 0.01 or min(lons) > MASTER_LON_MAX + 0.01
                    or max(lats) < MASTER_LAT_MIN - 0.01 or min(lats) > MASTER_LAT_MAX + 0.01):
                continue
            rec = sr.record.as_dict()
            fn = str(rec.get("fullname") or rec.get("street") or "").upper()
            prio = int(rec.get("priority") or 5)
            parts = list(sr.shape.parts) + [len(pts)]
            for pi in range(len(parts) - 1):
                seg = [(float(lons[k]), float(lats[k])) for k in range(parts[pi], parts[pi + 1])]
                if len(seg) < 2:
                    continue
                if "HWY 390" in fn or "HWY 22" in fn or "MOOSE WILSON" in fn or prio == 1:
                    highways.append(seg)
                elif "FISH CREEK" in fn or "FALL CREEK" in fn or prio == 2:
                    collectors.append(seg)
                else:
                    local_roads.append(seg)

    shift = 4
    scale = 1 << shift

    def draw_segs(segs, color, thick, alpha, inner_col=None, inner_thick=0):
        ov = img.copy()
        for seg in segs:
            pts = np.array(
                [[int(round(master_lonlat_to_px(lo, la)[0] * scale)), int(round(master_lonlat_to_px(lo, la)[1] * scale))]
                 for lo, la in seg],
                dtype=np.int32,
            )
            cv2.polylines(ov, [pts], False, color, thick, lineType=cv2.LINE_AA, shift=shift)
            if inner_col is not None and inner_thick > 0:
                cv2.polylines(ov, [pts], False, inner_col, inner_thick, lineType=cv2.LINE_AA, shift=shift)
        cv2.addWeighted(ov, alpha, img, 1.0 - alpha, 0.0, dst=img)

    draw_segs(local_roads, (200, 195, 184), 2, 0.65)
    draw_segs(collectors, (172, 166, 154), 4, 0.85)
    draw_segs(highways, (152, 145, 132), 8, 0.94, inner_col=(244, 241, 232), inner_thick=4)

    # Real Fish Creek from impaired_streams.geojson (highlighted prominently!)
    fish_segs = []
    if IMPAIRED_STREAMS_PATH.is_file():
        doc = json.loads(IMPAIRED_STREAMS_PATH.read_text(encoding="utf-8"))
        for feat in doc.get("features", []):
            if str(feat.get("properties", {}).get("name") or "") != "Fish Creek":
                continue
            geom = feat.get("geometry") or {}
            lines = [geom["coordinates"]] if geom.get("type") == "LineString" else (geom.get("coordinates") or [])
            for coords in lines:
                if len(coords) >= 2:
                    fish_segs.append([(float(c[0]), float(c[1])) for c in coords])
    draw_segs(fish_segs, (186, 218, 234), 13, 0.72)
    draw_segs(fish_segs, COL_CREEK, 5, 0.96)

    # Real NHD Snake River along eastern border
    nhd = json.loads(NHD_PATH.read_text(encoding="utf-8"))
    snake_segs = []
    for feat in nhd.get("layer4", []):
        name = str(feat.get("properties", {}).get("GNIS_NAME") or "")
        if "Snake" not in name:
            continue
        coords = feat["geometry"]["coordinates"]
        lons = [c[0] for c in coords]
        lats = [c[1] for c in coords]
        if (max(lons) >= MASTER_LON_MIN - 0.02 and min(lons) <= MASTER_LON_MAX + 0.02
                and max(lats) >= MASTER_LAT_MIN - 0.02 and min(lats) <= MASTER_LAT_MAX + 0.02):
            snake_segs.append([(float(c[0]), float(c[1])) for c in coords])
    draw_segs(snake_segs, (214, 229, 238), 24, 0.58)
    draw_segs(snake_segs, (184, 210, 226), 13, 0.70)
    draw_segs(snake_segs, COL_RIVER, 6, 0.94)

    return img


def build_streamlines(ff: FlowField) -> list[dict[str, Any]]:
    rng = np.random.default_rng(7712)
    streamlines = []
    lon_grid = np.linspace(MASTER_LON_MIN + 0.01, MASTER_LON_MAX - 0.01, 20)
    lat_grid = np.linspace(MASTER_LAT_MIN + 0.01, MASTER_LAT_MAX - 0.01, 20)
    lat_mid = 0.5 * (MASTER_LAT_MIN + MASTER_LAT_MAX)
    m_lon = meters_per_deg_lon(lat_mid)
    m_lat = meters_per_deg_lat(lat_mid)

    for lo0 in lon_grid:
        for la0 in lat_grid:
            lon = float(lo0 + rng.uniform(-0.003, 0.003))
            lat = float(la0 + rng.uniform(-0.003, 0.003))
            ok, vx, vy, gcls = ff.sample(lon, lat)
            if not ok or gcls not in (1, 2, 3, 4) or math.hypot(vx, vy) < 0.7:
                continue

            def trace(sign: float, nst: int):
                pts = []
                clo, cla = lon, lat
                for _ in range(nst):
                    ok1, vx1, vy1, _ = ff.sample(clo, cla)
                    if not ok1 or math.hypot(vx1, vy1) < 0.55:
                        break
                    s1 = math.hypot(vx1, vy1)
                    step_m = 45.0
                    mlo = clo + sign * 0.5 * vx1 * (step_m / s1) / m_lon
                    mla = cla + sign * 0.5 * vy1 * (step_m / s1) / m_lat
                    ok2, vx2, vy2, _ = ff.sample(mlo, mla)
                    if not ok2 or math.hypot(vx2, vy2) < 0.55:
                        break
                    s2 = math.hypot(vx2, vy2)
                    nlo = clo + sign * vx2 * (step_m / s2) / m_lon
                    nla = cla + sign * vy2 * (step_m / s2) / m_lat
                    if not (MASTER_LON_MIN <= nlo <= MASTER_LON_MAX and MASTER_LAT_MIN <= nla <= MASTER_LAT_MAX):
                        break
                    pts.append((nlo, nla, s2 * M_TO_FT))
                    clo, cla = nlo, nla
                return pts

            bwd = trace(-1.0, 12)
            fwd = trace(1.0, 22)
            full = list(reversed(bwd)) + [(lon, lat, math.hypot(vx, vy) * M_TO_FT)] + fwd
            if len(full) < 8:
                continue
            lons_s = np.array([p[0] for p in full], dtype=np.float64)
            lats_s = np.array([p[1] for p in full], dtype=np.float64)
            cum_m = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(lons_s) * m_lon, np.diff(lats_s) * m_lat))])
            if float(cum_m[-1]) < 400.0:
                continue
            streamlines.append({
                "lons": lons_s, "lats": lats_s, "cum_m": cum_m, "total_m": float(cum_m[-1]),
                "mean_speed_ft_d": float(np.mean([p[2] for p in full])),
                "phase": float(rng.uniform(0.0, 1.0)),
            })
    return streamlines


# ---------------------------------------------------------------------------
# GPU Model Data Loader
# ---------------------------------------------------------------------------
def load_drinking_wells() -> list[dict[str, Any]]:
    """Load exact same WSEO DOM/MUN/PUB wells as run_gpu_fish_creek_n.py for 100% KPI parity."""
    doc = json.loads(WELLS_GEOJSON_PATH.read_text(encoding="utf-8"))
    wells = []
    for feat in doc["features"]:
        props = feat.get("properties") or {}
        uses = str(props.get("uses") or "").upper()
        if not any(k in uses for k in ("DOM", "MUN", "PUB")):
            continue
        lon, lat = feat["geometry"]["coordinates"][:2]
        if MASTER_LON_MIN <= lon <= MASTER_LON_MAX and MASTER_LAT_MIN <= lat <= MASTER_LAT_MAX:
            wells.append({"lon": float(lon), "lat": float(lat)})
    return wells


def load_gpu_n_data(wells: list[dict[str, Any]]) -> dict[str, Any]:
    z = np.load(GPU_NPZ_PATH)
    meta = json.loads(GPU_JSON_PATH.read_text(encoding="utf-8"))

    ca_raw = z["conc_upper_a"].astype(np.float32)  # (168, 360, 240)
    cb_raw = z["conc_upper_b"].astype(np.float32)  # (44, 360, 240)
    aq_mask = z["aq_mask_50"].astype(bool)
    year_mid = z["year_mid"].astype(np.float64)
    fork_q = int(z["fork_q_local"])
    x_min, x_max = float(z["x_min"]), float(z["x_max"])
    y_min, y_max = float(z["y_min"]), float(z["y_max"])
    dx = float(z["dx"])
    gh, gw = ca_raw.shape[1], ca_raw.shape[2]

    # Mild spatial smoothing (sigma=0.60 cells = 30 m on 50 m grid) strictly inside active aquifer mask
    ca_sm = np.empty_like(ca_raw)
    for qi in range(ca_raw.shape[0]):
        s = gaussian_filter(ca_raw[qi], sigma=0.60)
        ca_sm[qi] = np.where(aq_mask, s, 0.0)
    cb_sm = np.empty_like(cb_raw)
    for qb in range(cb_raw.shape[0]):
        s = gaussian_filter(cb_raw[qb], sigma=0.60)
        cb_sm[qb] = np.where(aq_mask, s, 0.0)

    tf_inv = pyproj.Transformer.from_crs("EPSG:26912", "EPSG:4326", always_xy=True)
    tf_fwd = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:26912", always_xy=True)
    corners_wgs84 = [
        tf_inv.transform(x_min, y_max),  # NW
        tf_inv.transform(x_max, y_max),  # NE
        tf_inv.transform(x_max, y_min),  # SE
        tf_inv.transform(x_min, y_min),  # SW
    ]

    # Load exact per-well screened drinking-water intake concentrations (matching w_scr05 in gpu_fish_creek_n.json!)
    if "w_scr_a" in z and "w_scr_b" in z and "w_lon" in z and "w_lat" in z:
        w_lon = z["w_lon"].astype(np.float64)
        w_lat = z["w_lat"].astype(np.float64)
        w_aq = np.ones(len(w_lon), dtype=bool)
        w_conc_a = z["w_scr_a"].astype(np.float32)
        w_conc_b = z["w_scr_b"].astype(np.float32)
    else:
        cws_a = z["conc_ws_a"].astype(np.float32)
        cws_b = z["conc_ws_b"].astype(np.float32)
        w_lon = np.array([w["lon"] for w in wells], dtype=np.float64)
        w_lat = np.array([w["lat"] for w in wells], dtype=np.float64)
        wx, wy = tf_fwd.transform(w_lon, w_lat)
        w_in = (wx >= x_min) & (wx < x_max) & (wy >= y_min) & (wy < y_max)
        w_c50 = np.clip(np.floor((wx - x_min) / dx).astype(np.int32), 0, gw - 1)
        w_r50 = np.clip(np.floor((y_max - wy) / dx).astype(np.int32), 0, gh - 1)
        w_aq = w_in & aq_mask[w_r50, w_c50]
        n_w = len(wells)
        w_conc_a = np.zeros((cws_a.shape[0], n_w), dtype=np.float32)
        for qi in range(cws_a.shape[0]):
            w_conc_a[qi] = np.where(w_aq, cws_a[qi, w_r50, w_c50], 0.0)
        w_conc_b = np.zeros((cws_b.shape[0], n_w), dtype=np.float32)
        for qb in range(cws_b.shape[0]):
            w_conc_b[qb] = np.where(w_aq, cws_b[qb, w_r50, w_c50], 0.0)

    # Rolling 4-quarter smoothed Fish Creek added load (lb/yr) by source (6) so HUD numbers glide smoothly!
    fc_pa = z["fc_part_a_kgyr"].sum(axis=1) / LB_TO_KG  # (168, 6) lb/yr
    fc_pb = z["fc_part_b_kgyr"].sum(axis=1) / LB_TO_KG  # (44, 6) lb/yr
    fc_pa_sm = np.empty_like(fc_pa)
    for qi in range(len(fc_pa)):
        lo = max(0, qi - 3)
        fc_pa_sm[qi] = fc_pa[lo:qi + 1].mean(axis=0)
    # Concatenate pre-fork A + post-fork B for smooth 4-quarter rolling mean in B
    fc_pb_full = np.vstack([fc_pa[:fork_q], fc_pb])
    fc_pb_sm = np.empty_like(fc_pb)
    for qb in range(len(fc_pb)):
        qi = fork_q + qb
        fc_pb_sm[qb] = fc_pb_full[qi - 3:qi + 1].mean(axis=0)

    return {
        "ca_sm": ca_sm,
        "cb_sm": cb_sm,
        "year_mid": year_mid,
        "fork_q": fork_q,
        "gw": gw,
        "gh": gh,
        "corners_wgs84": corners_wgs84,
        "w_lon": w_lon,
        "w_lat": w_lat,
        "w_aq": w_aq,
        "w_conc_a": w_conc_a,
        "w_conc_b": w_conc_b,
        "fc_pa_sm": fc_pa_sm,
        "fc_pb_sm": fc_pb_sm,
        "meta": meta,
    }


def sample_state_at_year(gpu_data: dict[str, Any], year: float, scenario: str = "A"):
    ym = gpu_data["year_mid"]
    fork_q = gpu_data["fork_q"]
    if scenario == "B" and year >= float(ym[fork_q]):
        ym_b = ym[fork_q:]
        arr = gpu_data["cb_sm"]
        wc = gpu_data["w_conc_b"]
        fc = gpu_data["fc_pb_sm"]
        if year >= float(ym_b[-1]):
            return arr[-1], wc[-1], fc[-1]
        hi = max(1, min(int(np.searchsorted(ym_b, year, side="right")), len(ym_b) - 1))
        lo = hi - 1
        a = clamp((year - float(ym_b[lo])) / max(1e-9, float(ym_b[hi] - ym_b[lo])), 0.0, 1.0)
        return arr[lo] * (1.0 - a) + arr[hi] * a, wc[lo] * (1.0 - a) + wc[hi] * a, fc[lo] * (1.0 - a) + fc[hi] * a

    arr = gpu_data["ca_sm"]
    wc = gpu_data["w_conc_a"]
    fc = gpu_data["fc_pa_sm"]
    if year <= float(ym[0]):
        return arr[0], wc[0], fc[0]
    if year >= float(ym[-1]):
        return arr[-1], wc[-1], fc[-1]
    hi = max(1, min(int(np.searchsorted(ym, year, side="right")), len(ym) - 1))
    lo = hi - 1
    a = clamp((year - float(ym[lo])) / max(1e-9, float(ym[hi] - ym[lo])), 0.0, 1.0)
    return arr[lo] * (1.0 - a) + arr[hi] * a, wc[lo] * (1.0 - a) + wc[hi] * a, fc[lo] * (1.0 - a) + fc[hi] * a


# ---------------------------------------------------------------------------
# Crisp Vector Drawing Helpers
# ---------------------------------------------------------------------------
def clean_contour_mask(mask_u8: np.ndarray, close_ksize: int = 3, max_hole_area: float = 20.0) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_ksize, close_ksize))
    cleaned = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, kernel)
    cnts, hier = cv2.findContours(cleaned, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hier is not None:
        h0 = hier[0]
        for idx, c in enumerate(cnts):
            if h0[idx][3] != -1 and cv2.contourArea(c) < max_hole_area:
                cv2.drawContours(cleaned, [c], -1, 255, thickness=cv2.FILLED)
    return cleaned


def draw_dashed_contours(img: np.ndarray, contours: list[np.ndarray], color_rgb, thickness=1, dash_px=5.0, gap_px=4.0, alpha=0.78):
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
            dx, dy = (x1 - x0) / seg_len, (y1 - y0) / seg_len
            pos = 0.0
            while pos < seg_len:
                phase = (acc + pos) % cycle
                if phase < dash_px:
                    rem = min(dash_px - phase, seg_len - pos)
                    p_pair = np.array(
                        [[int(round((x0 + dx * pos) * 16)), int(round((y0 + dy * pos) * 16))],
                         [int(round((x0 + dx * (pos + rem)) * 16)), int(round((y0 + dy * (pos + rem)) * 16))]],
                        dtype=np.int32,
                    )
                    cv2.polylines(overlay, [p_pair], False, color_rgb, thickness, lineType=cv2.LINE_AA, shift=4)
                    pos += rem
                else:
                    pos += min(cycle - phase, seg_len - pos)
            acc += seg_len
    cv2.addWeighted(overlay, alpha, img, 1.0 - alpha, 0.0, dst=img)


def draw_halo_text(draw: ImageDraw.ImageDraw, pos, text, font, fill, halo_fill=COL_PAPER, halo_w=4, anchor="la"):
    draw.text(pos, text, font=font, fill=fill, anchor=anchor, stroke_width=halo_w, stroke_fill=halo_fill)


def make_rotated_label_img(text: str, font_path: str, font_size: int, angle_deg: float, fill_rgba, halo_rgba=(247, 246, 242, 230)) -> Image.Image:
    scale = 2
    f = ImageFont.truetype(font_path, font_size * scale)
    tmp = ImageDraw.Draw(Image.new("RGBA", (10, 10)))
    bbox = tmp.textbbox((0, 0), text, font=f, stroke_width=3 * scale)
    tw, th = bbox[2] - bbox[0] + 16 * scale, bbox[3] - bbox[1] + 16 * scale
    strip = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    d = ImageDraw.Draw(strip)
    d.text((tw // 2, th // 2), text, font=f, fill=fill_rgba, anchor="mm", stroke_width=2 * scale, stroke_fill=halo_rgba)
    rot = strip.rotate(angle_deg, resample=Image.Resampling.BICUBIC, expand=True)
    return rot.resize((rot.width // scale, rot.height // scale), resample=Image.Resampling.LANCZOS)


def composite_nitrate_plume(map_rgb: np.ndarray, field_utm: np.ndarray, gpu_data: dict[str, Any], cam: CameraView) -> None:
    """Warp 50 m NO3-N grid into camera viewport & composite 3 editorial bands (0.5 / 2.0 / 5.0 mg/L)."""
    if float(field_utm.max()) < 0.40:
        return
    gw, gh = gpu_data["gw"], gpu_data["gh"]
    src_pts = np.array([[0.0, 0.0], [float(gw), 0.0], [float(gw), float(gh)], [0.0, float(gh)]], dtype=np.float32)
    dst_pts = np.array([cam.to_px(lo, la) for lo, la in gpu_data["corners_wgs84"]], dtype=np.float32)
    H = cv2.getPerspectiveTransform(src_pts, dst_pts)
    n_px = cv2.warpPerspective(field_utm, H, (cam.w_px, cam.h_px), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    np.maximum(n_px, 0.0, out=n_px)
    if float(n_px.max()) < 0.45:
        return

    w_05 = smoothstep_arr(0.42, 0.58, n_px)
    w_20 = smoothstep_arr(1.80, 2.20, n_px)
    w_50 = smoothstep_arr(4.60, 5.40, n_px)

    u_05 = np.clip((n_px - 0.5) / 1.5, 0.0, 1.0)
    u_20 = np.clip((n_px - 2.0) / 3.0, 0.0, 1.0)

    a1 = (0.42 + 0.18 * u_05) * w_05
    a2 = (0.64 + 0.14 * u_20) * w_20
    a3 = 0.86 * w_50

    base_f = map_rgb.astype(np.float32)
    c1 = np.array(COL_N_ELEV, dtype=np.float32)[None, None, :]
    blended = base_f * (1.0 - a1[:, :, None]) + c1 * a1[:, :, None]

    c2 = np.array(COL_N_IMPACT, dtype=np.float32)[None, None, :]
    blended = blended * (1.0 - a2[:, :, None]) + c2 * a2[:, :, None]

    if float(n_px.max()) >= 4.6:
        c3 = np.array(COL_N_HIGH, dtype=np.float32)[None, None, :]
        blended = blended * (1.0 - a3[:, :, None]) + c3 * a3[:, :, None]

    map_rgb[:] = np.clip(blended, 0, 255).astype(np.uint8)

    # 1) 0.5 mg/L dashed contour
    m05 = clean_contour_mask((n_px >= 0.5).astype(np.uint8) * 255, close_ksize=3, max_hole_area=20.0)
    cnts05, _ = cv2.findContours(m05, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnts05 = [c for c in cnts05 if cv2.contourArea(c) >= 16.0]
    if cnts05:
        draw_dashed_contours(map_rgb, cnts05, COL_N_ELEV_LINE, thickness=1, dash_px=5.0, gap_px=4.0, alpha=0.80)

    # 2) 2.0 mg/L (POWJH human-impact threshold) solid contour
    if float(n_px.max()) >= 2.0:
        m20 = clean_contour_mask((n_px >= 2.0).astype(np.uint8) * 255, close_ksize=3, max_hole_area=14.0)
        cnts20, _ = cv2.findContours(m20, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        cnts20 = [c for c in cnts20 if cv2.contourArea(c) >= 10.0]
        if cnts20:
            ov = map_rgb.copy()
            cv2.drawContours(ov, cnts20, -1, COL_N_IMPACT_LINE, 2, lineType=cv2.LINE_AA)
            cv2.addWeighted(ov, 0.88, map_rgb, 0.12, 0.0, dst=map_rgb)

    # 3) 5.0 mg/L bold contour
    if float(n_px.max()) >= 5.0:
        m50 = (n_px >= 5.0).astype(np.uint8) * 255
        cnts50, _ = cv2.findContours(m50, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        cnts50 = [c for c in cnts50 if cv2.contourArea(c) >= 6.0]
        if cnts50:
            ov = map_rgb.copy()
            cv2.drawContours(ov, cnts50, -1, COL_N_HIGH_LINE, 2, lineType=cv2.LINE_AA)
            cv2.addWeighted(ov, 0.94, map_rgb, 0.06, 0.0, dst=map_rgb)


def draw_streamlines(map_rgb: np.ndarray, streamlines: list[dict[str, Any]], time_sec: float, cam: CameraView) -> None:
    overlay = map_rgb.copy()
    pulse_spacing_m = cam.m_per_px * 135.0
    tail_len_m = cam.m_per_px * 48.0
    for sl in streamlines:
        cum = sl["cum_m"]
        tlen = sl["total_m"]
        v_vis_m = cam.m_per_px * (16.0 + 0.65 * clamp(sl["mean_speed_ft_d"], 5.0, 40.0))
        s_head = (sl["phase"] * pulse_spacing_m + time_sec * v_vis_m) % pulse_spacing_m
        while s_head < tlen + tail_len_m:
            s0, s1 = max(0.0, s_head - tail_len_m), min(tlen, s_head)
            if (s1 - s0) >= cam.m_per_px * 8.0:
                s_s = np.linspace(s0, s1, 6)
                xs, ys = cam.arrays_to_px(np.interp(s_s, cum, sl["lons"]), np.interp(s_s, cum, sl["lats"]))
                if xs.max() >= -8 and xs.min() <= cam.w_px + 8 and ys.max() >= -8 and ys.min() <= cam.h_px + 8:
                    for k in range(5):
                        frac = (k + 1) / 5.0
                        seg = np.array([[int(round(xs[k] * 16)), int(round(ys[k] * 16))],
                                        [int(round(xs[k + 1] * 16)), int(round(ys[k + 1] * 16))]], dtype=np.int32)
                        col = (int(174 * (1 - frac) + 44 * frac), int(198 * (1 - frac) + 93 * frac), int(210 * (1 - frac) + 124 * frac))
                        cv2.polylines(overlay, [seg], False, col, 1 if k < 3 else 2, lineType=cv2.LINE_AA, shift=4)
            s_head += pulse_spacing_m
    cv2.addWeighted(overlay, 0.24, map_rgb, 0.76, 0.0, dst=map_rgb)


# ---------------------------------------------------------------------------
# Timeline Mapping (24.0 s = 720 frames)
#   0.0 - 10.8 s: 1995.0 -> 2026.87 (Historical Growth & Multi-Source Plumes)
#  10.8 - 12.0 s: Hold at 2026 TODAY (Full corridor + Source-Share Bar)
#  12.0 - 21.8 s: 2026.87 -> 2036.87 (Side-by-Side A Baseline vs B Mitigated Split)
#  21.8 - 24.0 s: Hold at 2036 A vs B Final Comparison
# ---------------------------------------------------------------------------
SPLIT_T_START = 12.0


def frame_to_year_and_mode(frame_idx: int) -> tuple[float, float]:
    """Return (calendar_year, split_alpha in [0,1])."""
    t = frame_idx / FPS
    if t <= 10.8:
        u = t / 10.8
        yr = SIM_START_YR + u * (SIM_TODAY_YR - SIM_START_YR)
        return yr, 0.0
    if t < SPLIT_T_START:
        return SIM_TODAY_YR, 0.0
    # Smooth 0.6 s transition into A/B split view
    split_a = smoothstep(SPLIT_T_START, SPLIT_T_START + 0.6, t)
    if t <= 21.8:
        u = (t - SPLIT_T_START) / (21.8 - SPLIT_T_START)
        yr = SIM_TODAY_YR + u * (SIM_END_YR - SIM_TODAY_YR)
        return yr, split_a
    return SIM_END_YR, 1.0


def year_to_bar_u(year: float) -> float:
    """Piecewise bar mapping: 1995->2026 spans [0.00, 0.56], 2026->2036 spans [0.56, 1.00]
    so the 10-year A/B mitigation era gets generous visual clarity on phone screens."""
    if year <= SIM_TODAY_YR:
        return 0.56 * clamp((year - SIM_START_YR) / (SIM_TODAY_YR - SIM_START_YR), 0.0, 1.0)
    return 0.56 + 0.44 * clamp((year - SIM_TODAY_YR) / (SIM_END_YR - SIM_TODAY_YR), 0.0, 1.0)


def largest_remainder_pct(values: list[float]) -> list[int]:
    """Hamilton largest-remainder integer percentages summing strictly to 100%."""
    tot = float(sum(max(0.0, v) for v in values))
    if tot <= 0.0:
        return [0] * len(values)
    raw = [max(0.0, v) / tot * 100.0 for v in values]
    floors = [int(math.floor(x)) for x in raw]
    rem = 100 - sum(floors)
    order = sorted(range(len(values)), key=lambda i: (-(raw[i] - floors[i]), -values[i], i))
    for i in order[:rem]:
        floors[i] += 1
    return floors


# ---------------------------------------------------------------------------
# Phone-First Frame Renderer (1080 x 1350)
# ---------------------------------------------------------------------------
class FishCreekFrameRenderer:
    def __init__(self, master_basemap: np.ndarray, streamlines: list[dict[str, Any]], gpu_data: dict[str, Any]) -> None:
        self.master_basemap = master_basemap
        self.streamlines = streamlines
        self.gpu_data = gpu_data

        # Pre-crop static basemaps once for ultra-fast rendering!
        self.base_full = self._crop_basemap(CAM_FULL)
        self.base_half = self._crop_basemap(CAM_HALF)

        # Phone-first large typography (20-70 px)
        self.f_title = ImageFont.truetype(FONT_SERIF_BOLD, 40)
        self.f_pill = ImageFont.truetype(FONT_SANS_BOLD, 24)
        self.f_year_big = ImageFont.truetype(FONT_SANS_BOLD, 70)
        self.f_year_sub = ImageFont.truetype(FONT_SANS_BOLD, 22)
        self.f_kpi_num = ImageFont.truetype(FONT_SANS_BOLD, 34)
        self.f_kpi_lbl = ImageFont.truetype(FONT_SANS_SEMI, 23)
        self.f_leg_hdr = ImageFont.truetype(FONT_SANS_BOLD, 21)
        self.f_leg_txt = ImageFont.truetype(FONT_SANS_BOLD, 21)
        self.f_tick_yr = ImageFont.truetype(FONT_SANS_BOLD, 28)
        self.f_tick_sub = ImageFont.truetype(FONT_SANS_SEMI, 20)
        self.f_bar_hdr = ImageFont.truetype(FONT_SANS_BOLD, 22)
        self.f_micro = ImageFont.truetype(FONT_SANS_BOLD, 20)
        self.f_micro_sm = ImageFont.truetype(FONT_SANS_BOLD, 18)

        # Map labels
        self.f_town = ImageFont.truetype(FONT_SERIF_BOLD, 30)
        self.f_major = ImageFont.truetype(FONT_SANS_BOLD, 24)
        self.f_sub = ImageFont.truetype(FONT_SANS_BOLD, 21)
        self.f_half_town = ImageFont.truetype(FONT_SERIF_BOLD, 25)
        self.f_half_sub = ImageFont.truetype(FONT_SANS_BOLD, 20)
        self.f_hwy = ImageFont.truetype(FONT_SANS_BOLD, 20)
        self.f_panel_hdr = ImageFont.truetype(FONT_SANS_BOLD, 24)
        self.f_panel_sub = ImageFont.truetype(FONT_SANS_BOLD, 20)

        # Rotated water labels
        self.lbl_fish = make_rotated_label_img("Fish Creek", FONT_SERIF_ITALIC, 24, 72.0, (*COL_CREEK, 250))
        self.lbl_snake = make_rotated_label_img("Snake River", FONT_SERIF_ITALIC, 25, 65.0, (30, 74, 102, 248))

        self.static_shell = self._build_static_shell()
        self.legend_rgba = self._build_legend_card()
        self.scalebar_rgba = self._build_scalebar(CAM_FULL)

    def _crop_basemap(self, cam: CameraView) -> np.ndarray:
        mx0, my0 = master_lonlat_to_px(cam.lon_min, cam.lat_max)
        mx1, my1 = master_lonlat_to_px(cam.lon_max, cam.lat_min)
        sx = cam.w_px / max(1e-6, mx1 - mx0)
        sy = cam.h_px / max(1e-6, my1 - my0)
        M = np.array([[sx, 0.0, -mx0 * sx], [0.0, sy, -my0 * sy]], dtype=np.float32)
        interp = cv2.INTER_AREA if sx < 0.85 else cv2.INTER_LANCZOS4
        return cv2.warpAffine(self.master_basemap, M, (cam.w_px, cam.h_px), flags=interp, borderMode=cv2.BORDER_REPLICATE)

    def _build_static_shell(self) -> Image.Image:
        img = Image.new("RGB", (CANVAS_W, CANVAS_H), COL_PAPER)
        d = ImageDraw.Draw(img)
        d.text((PAD_X, 20), "Fish Creek & West Bank Nitrate", font=self.f_title, fill=COL_INK, anchor="la")
        return img

    def _build_legend_card(self) -> Image.Image:
        w, h = 334, 194
        card = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(card)
        d.rounded_rectangle([0, 0, w - 1, h - 1], radius=10, fill=(247, 246, 242, 242), outline=(192, 187, 177, 255), width=2)
        d.text((16, 13), "GROUNDWATER NO₃-N", font=self.f_leg_hdr, fill=(76, 84, 79, 255), anchor="la")

        y = 50
        d.rounded_rectangle([16, y, 54, y + 20], radius=3, fill=(*COL_N_HIGH, 235), outline=(*COL_N_HIGH_LINE, 255), width=2)
        d.text((66, y + 10), ">5.0 mg/L (high)", font=self.f_leg_txt, fill=(29, 35, 32, 255), anchor="lm")

        y += 35
        d.rounded_rectangle([16, y, 54, y + 20], radius=3, fill=(*COL_N_IMPACT, 205), outline=(*COL_N_IMPACT_LINE, 250), width=2)
        d.text((66, y + 10), "2–5 mg/L (POWJH >2)", font=self.f_leg_txt, fill=(29, 35, 32, 255), anchor="lm")

        y += 35
        d.rectangle([16, y, 54, y + 20], fill=(*COL_N_ELEV, 165))
        for dx0 in (16, 28, 40, 49):
            d.line([(dx0, y), (min(54, dx0 + 6), y)], fill=(*COL_N_ELEV_LINE, 245), width=2)
            d.line([(dx0, y + 20), (min(54, dx0 + 6), y + 20)], fill=(*COL_N_ELEV_LINE, 245), width=2)
        d.text((66, y + 10), "0.5–2 mg/L (elevated)", font=self.f_leg_txt, fill=(29, 35, 32, 255), anchor="lm")

        y += 35
        d.ellipse([26, y + 1, 44, y + 19], fill=(*COL_WELL_05, 255), outline=(255, 255, 255, 255), width=2)
        d.text((66, y + 10), "Screened wells >0.5 mg/L", font=self.f_leg_txt, fill=(29, 35, 32, 255), anchor="lm")
        return card

    def _build_scalebar(self, cam: CameraView) -> Image.Image:
        miles_total = 2.0
        bar_px = int(round(cam.mile_px * miles_total))
        bar_px = max(130, min(220, bar_px))
        w, h = bar_px + 74, 56
        card = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(card)
        d.rounded_rectangle([0, 0, w - 1, h - 1], radius=8, fill=(247, 246, 242, 236), outline=(192, 187, 177, 245), width=2)
        bx0, by0 = 16, 35
        half = bar_px // 2
        d.rectangle([bx0, by0, bx0 + half, by0 + 8], fill=(29, 35, 32, 255))
        d.rectangle([bx0 + half, by0, bx0 + bar_px, by0 + 8], fill=(247, 246, 242, 255), outline=(29, 35, 32, 255), width=2)
        d.text((bx0, 17), "0", font=self.f_micro, fill=(29, 35, 32, 255), anchor="lm")
        d.text((bx0 + bar_px, 17), "2 mi", font=self.f_micro, fill=(29, 35, 32, 255), anchor="rm")
        nx = bx0 + bar_px + 32
        d.polygon([(nx, 8), (nx - 8, 27), (nx, 22), (nx + 8, 27)], fill=(29, 35, 32, 255))
        d.text((nx, 42), "N", font=self.f_hwy, fill=(29, 35, 32, 255), anchor="mm")
        return card

    def _build_source_share_card(self, fc_src_lb: np.ndarray) -> Image.Image:
        """Compact quantitative Fish Creek Added N source-share stacked bar (bottom-right of full map)."""
        w, h = 448, 126
        card = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(card)
        d.rounded_rectangle([0, 0, w - 1, h - 1], radius=10, fill=(247, 246, 242, 244), outline=(188, 183, 173, 255), width=2)

        # Map source key index in fc_src_lb (0=tvwsd, 1=apwsd, 2=septic, 3=golf, 4=lawns, 5=livestock)
        idx_map = {"tvwsd_uic": 0, "apwsd_uic": 1, "septic": 2, "golf": 3, "lawns": 4, "livestock_bg": 5}
        tot = max(float(fc_src_lb.sum()), 1.0)
        d.text((14, 13), f"FISH CREEK ADDED N  (+{tot/1000.0:.1f}k lb/yr)", font=self.f_micro, fill=(45, 52, 48, 255), anchor="la")

        # Horizontal stacked bar + largest-remainder integer percentages summing strictly to 100%
        bx0, by0, bx1, by1 = 14, 42, w - 14, 68
        bw = bx1 - bx0
        cur_x = float(bx0)
        vals = [float(fc_src_lb[idx_map[skey]]) for skey, _, _ in SRC_BAR_SPEC]
        int_pcts = largest_remainder_pct(vals)
        pcts = []
        for (skey, lbl, col), val, ipct in zip(SRC_BAR_SPEC, vals, int_pcts):
            frac = val / tot
            pcts.append((lbl, col, ipct))
            seg_w = frac * bw
            if seg_w >= 1.0:
                d.rectangle([int(round(cur_x)), by0, int(round(cur_x + seg_w)), by1], fill=(*col, 245))
            cur_x += seg_w
        d.rectangle([bx0, by0, bx1, by1], outline=(110, 106, 98, 255), width=1)

        # 2-row compact legend (3 items per row, crisp 18 px font)
        for i, (lbl, col, ipct) in enumerate(pcts):
            row = i // 3
            col_i = i % 3
            lx = 14 + col_i * 144
            ly = 82 + row * 22
            d.rounded_rectangle([lx, ly, lx + 12, ly + 12], radius=2, fill=(*col, 255))
            d.text((lx + 18, ly + 6), f"{lbl} {ipct}%", font=self.f_micro_sm, fill=(35, 41, 38, 255), anchor="lm")

        return card

    def _build_ab_compare_bar(self, fc_a_lb: np.ndarray, fc_b_lb: np.ndarray, w05_a: int, w05_b: int) -> Image.Image:
        """Compact A vs B quantitative comparison card flush across bottom of split view."""
        w, h = MAP_W, 128
        card = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(card)
        d.rounded_rectangle([0, 0, w - 1, h - 1], radius=10, fill=(247, 246, 242, 255), outline=(176, 171, 160, 255), width=2)

        idx_map = {"tvwsd_uic": 0, "apwsd_uic": 1, "septic": 2, "golf": 3, "lawns": 4, "livestock_bg": 5}
        tot_a = max(float(fc_a_lb.sum()), 1.0)
        tot_b = max(float(fc_b_lb.sum()), 1.0)
        drop_pct = (1.0 - tot_b / tot_a) * 100.0
        scale_max = max(32500.0, tot_a * 1.02)

        # Title + inline NO3-N tier swatches on right
        d.text((16, 12), "FISH CREEK ADDED N LOAD (lb/yr)", font=self.f_micro, fill=(45, 52, 48, 255), anchor="la")
        # Inline compact key right side of header
        kx = 535
        for col, txt in ((COL_N_ELEV, "0.5–2"), (COL_N_IMPACT, "2–5 (>2 POWJH)"), (COL_N_HIGH, ">5 mg/L")):
            d.rounded_rectangle([kx, 15, kx + 20, 31], radius=3, fill=(*col, 240))
            d.text((kx + 26, 23), txt, font=self.f_micro_sm, fill=(45, 52, 48, 255), anchor="lm")
            kx += int(d.textlength(txt, font=self.f_micro_sm)) + 44

        bar_x0 = 166
        bar_max_w = 590

        # Row A: Baseline
        y_a = 44
        d.text((16, y_a + 12), "A · Baseline", font=self.f_micro, fill=(*COL_ACCENT_RUST, 255), anchor="lm")
        d.rounded_rectangle([bar_x0, y_a, bar_x0 + bar_max_w, y_a + 24], radius=4, fill=(232, 229, 222, 255))
        cx = float(bar_x0)
        for skey, _, col in SRC_BAR_SPEC:
            sw = (float(fc_a_lb[idx_map[skey]]) / scale_max) * bar_max_w
            if sw >= 1.0:
                d.rectangle([int(round(cx)), y_a, int(round(cx + sw)), y_a + 24], fill=(*col, 240))
            cx += sw
        d.text((int(round(cx)) + 10, y_a + 12), f"+{tot_a/1000.0:.1f}k lb/yr", font=self.f_micro, fill=(*COL_ACCENT_RUST, 255), anchor="lm")

        # Row B: Mitigated
        y_b = 76
        d.text((16, y_b + 12), "B · Mitigated", font=self.f_micro, fill=(*COL_MOSS, 255), anchor="lm")
        d.rounded_rectangle([bar_x0, y_b, bar_x0 + bar_max_w, y_b + 24], radius=4, fill=(232, 229, 222, 255))
        cx = float(bar_x0)
        for skey, _, col in SRC_BAR_SPEC:
            sw = (float(fc_b_lb[idx_map[skey]]) / scale_max) * bar_max_w
            if sw >= 1.0:
                d.rectangle([int(round(cx)), y_b, int(round(cx + sw)), y_b + 24], fill=(*col, 240))
            cx += sw
        d.text((int(round(cx)) + 10, y_b + 12), f"+{tot_b/1000.0:.1f}k lb/yr", font=self.f_micro, fill=(*COL_MOSS, 255), anchor="lm")

        # Bold reduction pill on far right
        pill_x0, pill_y0, pill_x1, pill_y1 = w - 126, 44, w - 14, 100
        d.rounded_rectangle([pill_x0, pill_y0, pill_x1, pill_y1], radius=8, fill=(*COL_MOSS, 255))
        d.text(((pill_x0 + pill_x1) / 2, pill_y0 + 21), f"-{drop_pct:.0f}%", font=self.f_kpi_num, fill=(255, 255, 255, 255), anchor="mm")
        d.text(((pill_x0 + pill_x1) / 2, pill_y0 + 46), "ADDED N", font=self.f_micro_sm, fill=(232, 246, 236, 255), anchor="mm")

        # Micro source swatch strip at very bottom
        sx = 16
        for _, lbl, col in SRC_BAR_SPEC:
            d.rounded_rectangle([sx, 109, sx + 11, 120], radius=2, fill=(*col, 255))
            d.text((sx + 16, 114), lbl, font=self.f_micro_sm, fill=(72, 78, 74, 255), anchor="lm")
            sx += int(d.textlength(lbl, font=self.f_micro_sm)) + 34

        return card

    def _render_map_panel(
        self,
        base_img: np.ndarray,
        cam: CameraView,
        field_utm: np.ndarray,
        w_vals: np.ndarray,
        time_sec: float,
        is_half: bool,
    ) -> Image.Image:
        map_rgb = base_img.copy()

        # 1. Idle WSEO drinking-water wells
        w_lon = self.gpu_data["w_lon"]
        w_lat = self.gpu_data["w_lat"]
        w_aq = self.gpu_data["w_aq"]
        wx, wy = cam.arrays_to_px(w_lon, w_lat)
        in_v = w_aq & (wx >= 4) & (wx <= cam.w_px - 4) & (wy >= 4) & (wy <= cam.h_px - 4)
        if np.any(in_v):
            ov = map_rgb.copy()
            r_id = int(round((2.1 if is_half else 2.5) * 16))
            for x0, y0 in zip(wx[in_v], wy[in_v]):
                cv2.circle(ov, (int(round(float(x0) * 16)), int(round(float(y0) * 16))), r_id, COL_WELL_IDLE, -1, lineType=cv2.LINE_AA, shift=4)
            cv2.addWeighted(ov, 0.34, map_rgb, 0.66, 0.0, dst=map_rgb)

        # 2. Animated groundwater streamlines
        draw_streamlines(map_rgb, self.streamlines, time_sec, cam)

        # 3. Calibrated NO3-N plume tiers & contours
        composite_nitrate_plume(map_rgb, field_utm, self.gpu_data, cam)

        # 4. Impacted WSEO wells (>0.5 mg/L amber-rust; >2.0 mg/L bold crimson)
        hit_05 = np.nonzero(in_v & (w_vals >= 0.5) & (w_vals < 2.0))[0]
        if len(hit_05):
            r1 = int(round((3.6 if is_half else 4.2) * 16))
            r2 = int(round((2.4 if is_half else 2.9) * 16))
            for wi in hit_05:
                cv2.circle(map_rgb, (int(round(float(wx[wi]) * 16)), int(round(float(wy[wi]) * 16))), r1, (255, 255, 255), -1, lineType=cv2.LINE_AA, shift=4)
                cv2.circle(map_rgb, (int(round(float(wx[wi]) * 16)), int(round(float(wy[wi]) * 16))), r2, COL_WELL_05, -1, lineType=cv2.LINE_AA, shift=4)

        hit_20 = np.nonzero(in_v & (w_vals >= 2.0))[0]
        if len(hit_20):
            r1 = int(round((5.0 if is_half else 5.8) * 16))
            r2 = int(round((3.4 if is_half else 4.0) * 16))
            for wi in hit_20:
                cv2.circle(map_rgb, (int(round(float(wx[wi]) * 16)), int(round(float(wy[wi]) * 16))), r1, (255, 255, 255), -1, lineType=cv2.LINE_AA, shift=4)
                cv2.circle(map_rgb, (int(round(float(wx[wi]) * 16)), int(round(float(wy[wi]) * 16))), r2, COL_WELL_20, -1, lineType=cv2.LINE_AA, shift=4)

        # 5. UIC Source Diamond Markers (TVWSD & APWSD)
        for lo, la, col in ((-110.8279, 43.5828, (128, 52, 98)), (-110.83946, 43.52522, (82, 108, 148))):
            px0, py0 = cam.to_px(lo, la)
            rad = 8 if not is_half else 7
            diam = np.array([[int(px0), int(py0 - rad)], [int(px0 + rad), int(py0)], [int(px0), int(py0 + rad)], [int(px0 - rad), int(py0)]], dtype=np.int32)
            cv2.fillPoly(map_rgb, [diam], col, lineType=cv2.LINE_AA)
            cv2.polylines(map_rgb, [diam], True, (255, 255, 255), 2, lineType=cv2.LINE_AA)

        pil_map = Image.fromarray(map_rgb, mode="RGB")
        md = ImageDraw.Draw(pil_map)

        # 6. Crisp collision-free geographic labels
        if not is_half:
            # Rotated water labels
            fx, fy = cam.to_px(-110.8580, 43.5480)
            pil_map.paste(self.lbl_fish, (int(fx - self.lbl_fish.width // 2), int(fy - self.lbl_fish.height // 2)), self.lbl_fish)
            sx, sy = cam.to_px(-110.7935, 43.5535)
            pil_map.paste(self.lbl_snake, (int(sx - self.lbl_snake.width // 2), int(sy - self.lbl_snake.height // 2)), self.lbl_snake)

            # Teton Village / TVWSD UIC (right of marker)
            x, y = cam.to_px(-110.8279, 43.5828)
            draw_halo_text(md, (x + 14, y - 4), "Teton Village", self.f_town, COL_INK, halo_w=5, anchor="lm")
            draw_halo_text(md, (x + 14, y + 23), "TVWSD UIC", self.f_sub, (128, 52, 98), halo_w=4, anchor="lm")

            # Shooting Star (cleanly left of Snake River, right next to fairway)
            x, y = cam.to_px(-110.8260, 43.5685)
            draw_halo_text(md, (x + 6, y), "Shooting Star", self.f_sub, (44, 118, 114), halo_w=4, anchor="lm")

            # Teton Pines (left of fairway, clean open space)
            x, y = cam.to_px(-110.8585, 43.5355)
            draw_halo_text(md, (x - 8, y), "Teton Pines", self.f_sub, (44, 118, 114), halo_w=4, anchor="rm")

            # Aspens / APWSD UIC (right of marker)
            x, y = cam.to_px(-110.8395, 43.5252)
            draw_halo_text(md, (x + 14, y - 2), "Aspens", self.f_major, COL_INK, halo_w=5, anchor="lm")
            draw_halo_text(md, (x + 14, y + 21), "APWSD UIC", self.f_sub, (82, 108, 148), halo_w=4, anchor="lm")

            # Wilson (prominent left of dot)
            x, y = cam.to_px(-110.8755, 43.4998)
            md.ellipse([x - 7.5, y - 7.5, x + 7.5, y + 7.5], fill=COL_PAPER)
            md.ellipse([x - 5.2, y - 5.2, x + 5.2, y + 5.2], fill=COL_INK)
            draw_halo_text(md, (x - 14, y + 2), "Wilson", self.f_town, COL_INK, halo_w=5, anchor="rm")

            # WY-22 highway shield east of Wilson
            hx, hy = cam.to_px(-110.8160, 43.4975)
            md.rounded_rectangle([hx - 40, hy - 14, hx + 40, hy + 14], radius=5, fill=(252, 251, 248), outline=(140, 134, 123), width=2)
            md.text((hx, hy), "WY-22", font=self.f_hwy, fill=(64, 62, 56), anchor="mm")

            # WY-390 shield north of Aspens
            hx, hy = cam.to_px(-110.8185, 43.5470)
            md.rounded_rectangle([hx - 44, hy - 14, hx + 44, hy + 14], radius=5, fill=(252, 251, 248), outline=(140, 134, 123), width=2)
            md.text((hx, hy), "WY-390", font=self.f_hwy, fill=(64, 62, 56), anchor="mm")

            # Crescent H (left of creek, cleanly above bottom-left scalebar)
            x, y = cam.to_px(-110.8648, 43.4650)
            md.ellipse([x - 6, y - 6, x + 6, y + 6], fill=COL_PAPER)
            md.ellipse([x - 4, y - 4, x + 4, y + 4], fill=COL_INK)
            draw_halo_text(md, (x - 12, y), "Crescent H", self.f_major, COL_INK, halo_w=5, anchor="rm")

        else:
            # Clean compact labels for 512x1020 A/B half-panels (strictly clear of top banner y<78 & bottom card y>875)
            x, y = cam.to_px(-110.8279, 43.5828)
            draw_halo_text(md, (x - 12, y - 4), "Teton Village", self.f_half_town, COL_INK, halo_w=4, anchor="rm")

            # Shooting Star: cleanly tucked inside right margin (x <= 496)
            x, y = cam.to_px(-110.8295, 43.5665)
            draw_halo_text(md, (x + 4, y), "Shooting Star", self.f_half_sub, (44, 118, 114), halo_w=4, anchor="lm")

            x, y = cam.to_px(-110.8580, 43.5365)
            draw_halo_text(md, (x - 6, y), "Teton Pines", self.f_half_sub, (44, 118, 114), halo_w=4, anchor="rm")

            x, y = cam.to_px(-110.8395, 43.5252)
            draw_halo_text(md, (x + 11, y), "Aspens", self.f_half_sub, COL_INK, halo_w=4, anchor="lm")

            x, y = cam.to_px(-110.8755, 43.4998)
            md.ellipse([x - 6, y - 6, x + 6, y + 6], fill=COL_PAPER)
            md.ellipse([x - 4, y - 4, x + 4, y + 4], fill=COL_INK)
            draw_halo_text(md, (x - 10, y), "Wilson", self.f_half_town, COL_INK, halo_w=4, anchor="rm")

            # Crescent H: cleanly 20+ px above bottom comparison bar
            x, y = cam.to_px(-110.8648, 43.4745)
            md.ellipse([x - 5, y - 5, x + 5, y + 5], fill=COL_PAPER)
            md.ellipse([x - 3.5, y - 3.5, x + 3.5, y + 3.5], fill=COL_INK)
            draw_halo_text(md, (x - 9, y), "Crescent H", self.f_half_sub, COL_INK, halo_w=4, anchor="rm")

        return pil_map

    def _draw_timeline_footer(self, canvas: Image.Image, year: float, time_sec: float, is_split: bool) -> Image.Image:
        draw = ImageDraw.Draw(canvas)
        bx0, bx1 = 56, CANVAS_W - 56
        by = 1268
        bar_w = bx1 - bx0

        x_today = bx0 + year_to_bar_u(SIM_TODAY_YR) * bar_w
        x_now = bx0 + year_to_bar_u(year) * bar_w

        # Pre-2026 growth track
        draw.rounded_rectangle([bx0, by - 8, int(round(x_today)), by + 8], radius=4, fill=(244, 228, 212), outline=(212, 166, 134), width=2)
        draw.text((bx0, by - 32), "Historical growth (1995–2026)", font=self.f_bar_hdr, fill=COL_ACCENT_RUST, anchor="lm")

        # Post-2026 A/B mitigation track
        draw.rounded_rectangle([int(round(x_today)), by - 8, bx1, by + 8], radius=4, fill=(220, 238, 226), outline=(144, 186, 158), width=2)
        draw.text((bx1, by - 32), "A vs B Mitigation →", font=self.f_bar_hdr, fill=COL_MOSS, anchor="rm")

        # Filled progress bar
        if x_now > bx0 + 2:
            x_s1 = min(x_now, x_today)
            draw.rounded_rectangle([bx0, by - 4, int(round(x_s1)), by + 4], radius=3, fill=COL_ACCENT_RUST)
            if x_now > x_today:
                draw.rounded_rectangle([int(round(x_today)), by - 4, int(round(x_now)), by + 4], radius=3, fill=COL_MOSS)

        # TODAY marker + bold badge
        draw.line([(x_today, by - 16), (x_today, by + 16)], fill=COL_ACCENT_RUST, width=4)
        tb_w = int(draw.textlength("TODAY", font=self.f_bar_hdr)) + 24
        tb_x0, tb_y0 = int(round(x_today - tb_w / 2)), by - 56
        tb_x1, tb_y1 = tb_x0 + tb_w, by - 22
        draw.rounded_rectangle([tb_x0, tb_y0, tb_x1, tb_y1], radius=6, fill=COL_ACCENT_RUST)
        draw.polygon([(x_today, by - 14), (x_today - 7, tb_y1), (x_today + 7, tb_y1)], fill=COL_ACCENT_RUST)
        draw.text((x_today, (tb_y0 + tb_y1) * 0.5), "TODAY", font=self.f_bar_hdr, fill=(255, 255, 255), anchor="mm")

        # Pulse ring at TODAY hold
        if 10.7 <= time_sec <= 12.1:
            u_t = (time_sec - 10.7) / 1.4
            ring_r = 14.0 + 18.0 * u_t
            ring_a = math.sin(u_t * math.pi)
            if ring_a > 0.05:
                ov_t = Image.new("RGBA", (CANVAS_W, CANVAS_H), (0, 0, 0, 0))
                od = ImageDraw.Draw(ov_t)
                od.ellipse([x_today - ring_r, by - ring_r, x_today + ring_r, by + ring_r],
                           outline=(*COL_ACCENT_RUST, int(round(210 * ring_a))), width=3)
                canvas = Image.alpha_composite(canvas.convert("RGBA"), ov_t).convert("RGB")
                draw = ImageDraw.Draw(canvas)

        # Collision-free 28 px year ticks
        ticks = [
            (SIM_START_YR, "1995", "Start", "la", 0.0, COL_ACCENT_RUST),
            (2010.50,      "2010", "USGS SIR", "ma", 0.0, COL_INK),
            (SIM_TODAY_YR, "2026", "TODAY", "ma", 0.0, COL_ACCENT_RUST),
            (SIM_END_YR,   "2036", "+10 yr", "ra", 0.0, COL_MOSS),
        ]
        for t_yr, yr_lbl, sub_lbl, anc, x_nudge, acc_c in ticks:
            tx = bx0 + year_to_bar_u(t_yr) * bar_w
            is_today = abs(t_yr - SIM_TODAY_YR) < 0.05
            reached = year >= t_yr - 0.05
            if not is_today:
                draw.line([(tx, by - 11), (tx, by + 11)], fill=acc_c if reached else (155, 150, 140), width=3 if reached else 2)
            yr_fill = COL_ACCENT_RUST if is_today else (COL_INK if reached else COL_INK_MUTED)
            sub_fill = COL_ACCENT_RUST if is_today else (COL_INK_MUTED if reached else COL_INK_LIGHT)
            draw.text((tx + x_nudge, by + 20), yr_lbl, font=self.f_tick_yr, fill=yr_fill, anchor=anc)
            if sub_lbl:
                draw.text((tx + x_nudge, by + 51), sub_lbl, font=self.f_tick_sub, fill=sub_fill, anchor=anc)

        # Playhead knob
        ph_col = COL_MOSS if is_split else COL_ACCENT_RUST
        r_ph = 11
        draw.ellipse([x_now - r_ph - 3, by - r_ph - 3, x_now + r_ph + 3, by + r_ph + 3], fill=COL_PAPER)
        draw.ellipse([x_now - r_ph, by - r_ph, x_now + r_ph, by + r_ph], fill=ph_col)
        draw.ellipse([x_now - 4, by - 4, x_now + 4, by + 4], fill=COL_CARD)
        return canvas

    def render_full_corridor_frame(self, year: float, time_sec: float) -> Image.Image:
        field_a, w_a, fc_a = sample_state_at_year(self.gpu_data, year, "A")
        pil_map = self._render_map_panel(self.base_full, CAM_FULL, field_a, w_a, time_sec, is_half=False)

        canvas = self.static_shell.copy()
        canvas.paste(pil_map, (MAP_X0, MAP_Y0))
        draw = ImageDraw.Draw(canvas)
        draw.rectangle([MAP_X0, MAP_Y0, MAP_X1 - 1, MAP_Y1 - 1], outline=COL_BORDER_DARK, width=2)

        # Overlays inside map frame: Key (top-left), Scalebar (bottom-left), Source-Share Bar (bottom-right)
        canvas.paste(self.legend_rgba, (MAP_X0 + 14, MAP_Y0 + 14), self.legend_rgba)
        canvas.paste(self.scalebar_rgba, (MAP_X0 + 14, MAP_Y1 - self.scalebar_rgba.height - 14), self.scalebar_rgba)
        src_card = self._build_source_share_card(fc_a)
        canvas.paste(src_card, (MAP_X1 - src_card.width - 14, MAP_Y1 - src_card.height - 14), src_card)

        # Header Left Row 2: Phase Pill + Wells >0.5 mg/L KPI
        is_today = abs(year - SIM_TODAY_YR) < 0.35
        pill_txt = "TODAY · 2026" if is_today else "6-SOURCE GROWTH"
        pill_col = COL_ACCENT_RUST if is_today else (182, 102, 34)
        pw = int(draw.textlength(pill_txt, font=self.f_pill)) + 30
        draw.rounded_rectangle([PAD_X, 92, PAD_X + pw, 142], radius=8, fill=pill_col)
        draw.text((PAD_X + pw / 2, 117), pill_txt, font=self.f_pill, fill=(255, 255, 255), anchor="mm")

        w05_cnt = int((self.gpu_data["w_aq"] & (w_a >= 0.5)).sum())
        wx0 = PAD_X + pw + 22
        cnt_s = str(w05_cnt)
        draw.text((wx0, 117), cnt_s, font=self.f_kpi_num, fill=COL_WELL_05 if w05_cnt > 0 else COL_INK_MUTED, anchor="lm")
        cw = int(draw.textlength(cnt_s, font=self.f_kpi_num))
        draw.text((wx0 + cw + 10, 118), "screened wells >0.5 mg/L", font=self.f_kpi_lbl, fill=COL_INK_MUTED, anchor="lm")

        # Header Right: Bold 70 px YEAR Card
        kpi_x0, kpi_y0, kpi_x1, kpi_y1 = 790, 18, CANVAS_W - PAD_X, 152
        draw.rounded_rectangle([kpi_x0, kpi_y0, kpi_x1, kpi_y1], radius=12, fill=COL_CARD, outline=COL_BORDER_DARK, width=2)
        cx_yr = 0.5 * (kpi_x0 + kpi_x1)
        yr_int = min(2026, max(1995, int(math.floor(year + 0.05))))
        yr_col = COL_ACCENT_RUST if is_today else COL_INK
        sub_txt = "TODAY" if is_today else "HISTORICAL"
        sub_col = COL_ACCENT_RUST if is_today else COL_INK_LIGHT
        draw.text((cx_yr, kpi_y0 + 52), str(yr_int), font=self.f_year_big, fill=yr_col, anchor="mm")
        draw.text((cx_yr, kpi_y0 + 109), sub_txt, font=self.f_year_sub, fill=sub_col, anchor="mm")

        return self._draw_timeline_footer(canvas, year, time_sec, is_split=False)

    def render_ab_split_frame(self, year: float, time_sec: float) -> Image.Image:
        field_a, w_a, fc_a = sample_state_at_year(self.gpu_data, year, "A")
        field_b, w_b, fc_b = sample_state_at_year(self.gpu_data, year, "B")

        left_map = self._render_map_panel(self.base_half, CAM_HALF, field_a, w_a, time_sec, is_half=True)
        right_map = self._render_map_panel(self.base_half, CAM_HALF, field_b, w_b, time_sec, is_half=True)

        w05_a = int((self.gpu_data["w_aq"] & (w_a >= 0.5)).sum())
        w05_b = int((self.gpu_data["w_aq"] & (w_b >= 0.5)).sum())
        tot_a = max(float(fc_a.sum()), 1.0)
        tot_b = max(float(fc_b.sum()), 1.0)
        drop_pct = max(0.0, (1.0 - tot_b / tot_a) * 100.0)

        ab_card = self._build_ab_compare_bar(fc_a, fc_b, w05_a, w05_b)
        split_y1 = MAP_Y1 - ab_card.height - 8
        split_h = split_y1 - MAP_Y0

        canvas = self.static_shell.copy()
        canvas.paste(left_map.crop((0, 0, HALF_W, split_h)), (MAP_X0, MAP_Y0))
        canvas.paste(right_map.crop((0, 0, HALF_W, split_h)), (MAP_X0 + HALF_W + SPLIT_DIV_W, MAP_Y0))
        draw = ImageDraw.Draw(canvas)

        # Clean archival divider + outer borders terminating cleanly above ab_card (zero peeking river slivers)
        div_x0 = MAP_X0 + HALF_W
        draw.rectangle([div_x0, MAP_Y0, div_x0 + SPLIT_DIV_W - 1, split_y1 - 1], fill=COL_PAPER)
        draw.rectangle([MAP_X0, MAP_Y0, div_x0 - 1, split_y1 - 1], outline=COL_BORDER_DARK, width=2)
        draw.rectangle([div_x0 + SPLIT_DIV_W, MAP_Y0, MAP_X1 - 1, split_y1 - 1], outline=COL_BORDER_DARK, width=2)

        # Crisp Top Panel Header Banners (Left: Baseline A | Right: Mitigated B)
        for px0, title, sub, bg_col in (
            (MAP_X0 + 10, "A · BASELINE GROWTH", f"{w05_a} screened wells >0.5 mg/L", COL_ACCENT_RUST),
            (div_x0 + SPLIT_DIV_W + 10, "B · SEWER + BNR + BMP", f"{w05_b} screened wells >0.5 mg/L", COL_MOSS),
        ):
            bw, bh = HALF_W - 20, 62
            ov = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
            od = ImageDraw.Draw(ov)
            od.rounded_rectangle([0, 0, bw - 1, bh - 1], radius=8, fill=(*bg_col, 238))
            od.text((bw // 2, 20), title, font=self.f_panel_hdr, fill=(255, 255, 255, 255), anchor="mm")
            od.text((bw // 2, 46), sub, font=self.f_panel_sub, fill=(244, 246, 244, 255), anchor="mm")
            canvas.paste(ov, (px0, MAP_Y0 + 10), ov)

        # Bottom A vs B Comparison Bar Card (flush at bottom of map area on solid archival paper)
        canvas.paste(ab_card, (MAP_X0, MAP_Y1 - ab_card.height), ab_card)

        # Header Left Row 2: A/B Pill + Live % Creek N Reduction
        pill_txt = "A vs B MITIGATION"
        pw = int(draw.textlength(pill_txt, font=self.f_pill)) + 30
        draw.rounded_rectangle([PAD_X, 92, PAD_X + pw, 142], radius=8, fill=COL_MOSS)
        draw.text((PAD_X + pw / 2, 117), pill_txt, font=self.f_pill, fill=(255, 255, 255), anchor="mm")

        wx0 = PAD_X + pw + 22
        drop_s = f"-{drop_pct:.0f}%"
        draw.text((wx0, 117), drop_s, font=self.f_kpi_num, fill=COL_MOSS, anchor="lm")
        dw = int(draw.textlength(drop_s, font=self.f_kpi_num))
        draw.text((wx0 + dw + 10, 118), "Fish Cr added N", font=self.f_kpi_lbl, fill=COL_INK_MUTED, anchor="lm")

        # Header Right: Bold 70 px YEAR Card
        kpi_x0, kpi_y0, kpi_x1, kpi_y1 = 790, 18, CANVAS_W - PAD_X, 152
        draw.rounded_rectangle([kpi_x0, kpi_y0, kpi_x1, kpi_y1], radius=12, fill=COL_CARD, outline=COL_BORDER_DARK, width=2)
        cx_yr = 0.5 * (kpi_x0 + kpi_x1)
        yr_int = min(2036, max(2026, int(math.floor(year + 0.05))))
        draw.text((cx_yr, kpi_y0 + 52), str(yr_int), font=self.f_year_big, fill=COL_MOSS, anchor="mm")
        draw.text((cx_yr, kpi_y0 + 109), "A vs B", font=self.f_year_sub, fill=COL_MOSS, anchor="mm")

        return self._draw_timeline_footer(canvas, year, time_sec, is_split=True)

    def render_frame(self, frame_idx: int) -> np.ndarray:
        time_sec = frame_idx / FPS
        year, split_a = frame_to_year_and_mode(frame_idx)
        if split_a <= 0.01:
            return np.array(self.render_full_corridor_frame(year, time_sec), dtype=np.uint8)
        if split_a >= 0.99:
            return np.array(self.render_ab_split_frame(year, time_sec), dtype=np.uint8)
        # Smooth cross-dissolve during 12.0..12.6 s transition
        img_a = np.array(self.render_full_corridor_frame(year, time_sec), dtype=np.float32)
        img_b = np.array(self.render_ab_split_frame(year, time_sec), dtype=np.float32)
        return np.clip(img_a * (1.0 - split_a) + img_b * split_a, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# 2-Pass Palette GIF Encoder (<= 10.0 MB)
# ---------------------------------------------------------------------------
def encode_gif_from_mp4(mp4_path: Path, gif_path: Path) -> tuple[int, int, int]:
    configs = [
        (600, 8, 64, "none"),
        (560, 8, 48, "none"),
        (540, 6, 64, "none"),
        (520, 6, 48, "none"),
        (480, 6, 48, "none"),
    ]
    with tempfile.TemporaryDirectory() as tmpd:
        palette_path = Path(tmpd) / "palette.png"
        for width, fps, max_colors, dither in configs:
            vf_pal = f"fps={fps},scale={width}:-1:flags=lanczos,palettegen=max_colors={max_colors}:stats_mode=diff"
            subprocess.run([
                FFMPEG_BIN, "-y", "-v", "warning", "-i", str(mp4_path),
                "-vf", vf_pal, "-frames:v", "1", "-update", "1", str(palette_path),
            ], check=True)
            lavfi = f"fps={fps},scale={width}:-1:flags=lanczos[x];[x][1:v]paletteuse=dither={dither}:diff_mode=rectangle"
            subprocess.run([
                FFMPEG_BIN, "-y", "-v", "warning", "-i", str(mp4_path), "-i", str(palette_path),
                "-lavfi", lavfi, "-loop", "0", str(gif_path),
            ], check=True)
            size_mb = gif_path.stat().st_size / (1024 * 1024)
            gif_h = int(round(width * CANVAS_H / CANVAS_W))
            print(f"  GIF pass ({width}x{gif_h}px, {fps}fps, {max_colors} colors): {size_mb:.2f} MB", flush=True)
            if size_mb <= 9.6:
                return width, gif_h, fps
    last_w = configs[-1][0]
    return last_w, int(round(last_w * CANVAS_H / CANVAS_W)), configs[-1][1]


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Render phone-first 1080x1350 Fish Creek NO3-N video & posters")
    parser.add_argument("--posters-only", action="store_true", help="Render only 2026 & 2036 A/B posters for visual QA")
    args = parser.parse_args()

    t0 = time.time()
    MEDIA_DIR.mkdir(parents=True, exist_ok=True)

    print("1/4 Loading GPU 3D Fish Creek NO3-N grids & WSEO drinking wells...", flush=True)
    wells = load_drinking_wells()
    gpu_data = load_gpu_n_data(wells)

    print(f"2/4 Building {MASTER_W}x{MASTER_H} 10m DEM West Bank master basemap + streamlines...", flush=True)
    ff = FlowField(json.loads(FLOW_META_PATH.read_text(encoding="utf-8")), FLOW_BIN_PATH.read_bytes())
    master_basemap = build_master_basemap(ff)
    streamlines = build_streamlines(ff)

    renderer = FishCreekFrameRenderer(master_basemap, streamlines, gpu_data)

    # Render & save both crisp 1080x1350 posters immediately
    poster_2026 = renderer.render_full_corridor_frame(SIM_TODAY_YR, 11.4)
    poster_2026.save(OUT_POSTER_2026, optimize=True)
    poster_2036_ab = renderer.render_ab_split_frame(SIM_END_YR, 23.0)
    poster_2036_ab.save(OUT_POSTER_2036_AB, optimize=True)
    print(f"    Saved {OUT_POSTER_2026.name} ({OUT_POSTER_2026.stat().st_size/1024:.1f} KB)", flush=True)
    print(f"    Saved {OUT_POSTER_2036_AB.name} ({OUT_POSTER_2036_AB.stat().st_size/1024:.1f} KB)", flush=True)

    if args.posters_only:
        print(f"Posters-only done in {time.time() - t0:.1f}s!", flush=True)
        return

    print(f"3/4 Rendering {NUM_FRAMES} frames ({CANVAS_W}x{CANVAS_H} @ {FPS} fps, {DURATION_SEC:.1f}s) via h264_nvenc...", flush=True)
    ffmpeg_cmd = [
        FFMPEG_BIN, "-y", "-v", "warning",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{CANVAS_W}x{CANVAS_H}", "-r", str(FPS), "-i", "-",
        "-c:v", "h264_nvenc", "-preset", "p6", "-cq", "25", "-g", "60",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(OUT_MP4),
    ]
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    t_ren = time.time()
    for fidx in range(NUM_FRAMES):
        frame_rgb = renderer.render_frame(fidx)
        proc.stdin.write(frame_rgb.tobytes())
        if (fidx + 1) % 120 == 0 or fidx == NUM_FRAMES - 1:
            print(f"    Rendered {fidx+1}/{NUM_FRAMES} frames ({time.time()-t_ren:.1f}s)", flush=True)
    proc.stdin.close()
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg h264_nvenc failed with exit code {ret}")
    print(f"    MP4 written: {OUT_MP4} ({OUT_MP4.stat().st_size/(1024*1024):.2f} MB) in {time.time()-t_ren:.1f}s", flush=True)

    print("4/4 Encoding 2-pass palette GIF (<= 10.0 MB)...", flush=True)
    encode_gif_from_mp4(OUT_MP4, OUT_GIF)
    print(f"    GIF written: {OUT_GIF} ({OUT_GIF.stat().st_size/(1024*1024):.2f} MB)", flush=True)
    print(f"All renders complete in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
