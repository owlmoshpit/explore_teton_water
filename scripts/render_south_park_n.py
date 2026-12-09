#!/usr/bin/env python3
"""Render phone-first 1080x1350 animation, GIF, 2026 TODAY poster, and 2036 A/B
side-by-side mitigation poster for Model 2: South Park / Flat Creek Nitrate & Ammonia
(NH3 -> NO3-) 3D GPU RWPT Model.

Exact phone-first 1080x1350 visual standard (matching render_pfas_social.py):
  - HEADER_H = 172, MAP_W = 1032, MAP_H = 1020, FOOTER_Y0 = 1192
  - 22-70 px phone-readable typography, Tufte archival paper (#f7f6f2)
  - ZERO explanatory callout cards, ZERO footer source/disclaimer text
  - Dual-color editorial plume palette:
      * Amber-Gold (#c89236 -> #6e4714) for shallow NH3-N (>0.5 WY Class I / >2.0 mg/L)
      * Terracotta (#d99570 -> #a84a28 -> #7a2810) for well-screen NO3-N (>2 / >5 / >10 EPA MCL)
  - Timeline (24.0 s @ 30 fps = 720 frames):
      * 0-14 s: 1995 -> 2026 TODAY (Pub Place climbs past 10 mg/L to ~15 mg/L; WWTP bleeds NH3 -> NO3 SE)
      * 14-24 s: 2026 -> 2036 Mitigated Scenario B (2027 Town sewer + 95% WWTP upgrade flushing recovery)

Strict owned outputs:
  - /srv/work/powjh-water-map/static/media/south_park_n.mp4
  - /srv/work/powjh-water-map/static/media/south_park_n.gif
  - /srv/work/powjh-water-map/static/media/south_park_n_2026.png
  - /srv/work/powjh-water-map/static/media/south_park_n_2036_ab.png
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
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter
import shapefile

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------
ROOT_DIR = Path("/srv/work/powjh-water-map")
DATA_DIR = ROOT_DIR / "data"
MEDIA_DIR = ROOT_DIR / "static" / "media"
CACHE_DIR = Path("/hd2/cache/powjh-water-map")

GPU_NPZ_PATH = CACHE_DIR / "mf6" / "gpu" / "gpu_south_park_n.npz"
GPU_JSON_PATH = DATA_DIR / "gpu_south_park_n.json"
FLOW_BIN_PATH = DATA_DIR / "flow_field.bin"
FLOW_META_PATH = DATA_DIR / "flow_field_meta.json"
WELLS_3D_PATH = DATA_DIR / "wells_3d.json"
IMPAIRED_STREAMS_PATH = DATA_DIR / "impaired_streams.geojson"
DEM_PATH = CACHE_DIR / "dem" / "jh_3dep_10m.tif"
NHD_PATH = CACHE_DIR / "nhd_streams_cache.json"
ROADS_ZIP_PATH = CACHE_DIR / "tetonwy" / "roads_shp.zip"

OUT_MP4 = MEDIA_DIR / "south_park_n.mp4"
OUT_GIF = MEDIA_DIR / "south_park_n.gif"
OUT_POSTER_2026 = MEDIA_DIR / "south_park_n_2026.png"
OUT_POSTER_AB = MEDIA_DIR / "south_park_n_2036_ab.png"

FFMPEG_BIN = "/usr/bin/ffmpeg"

# Phone-first 4:5 portrait geometry (exact match to render_pfas_social.py)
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
FOOTER_Y0 = MAP_Y1            # 1192..1350

# High-res master basemap bounds covering South Park / Flat Creek / WWTP / Snake confluence
MASTER_LAT_MIN = 43.3680
MASTER_LAT_MAX = 43.4750
MASTER_LON_MIN = -110.8420
MASTER_LON_MAX = -110.7250
MASTER_W = 2800
MASTER_H = 3400

# Calendar timeline for video (1995.0 -> 2026.9 TODAY -> 2027.0 Mitigated -> 2036.9)
VID_START_YR = 1995.00
VID_TODAY_YR = 2026.87
VID_MIT_YR = 2027.00
VID_END_YR = 2036.87

M_TO_FT = 3.280839895013123

# Editorial Palette (Tufte archival paper + Amber-Gold NH3 + Terracotta NO3)
COL_PAPER = (247, 246, 242)         # #f7f6f2
COL_CARD = (255, 255, 255)          # #ffffff
COL_BORDER_DARK = (188, 183, 173)   # #bcb7ad
COL_INK = (29, 35, 32)              # #1d2320
COL_INK_MUTED = (90, 99, 93)        # #5a635d
COL_INK_LIGHT = (122, 130, 125)     # #7a827d
COL_RIVER = (44, 93, 124)           # #2c5d7c
COL_MOSS = (58, 102, 72)            # #3a6648

# Terracotta NO3-N tiers (>2 / >5 / >10 mg/L EPA MCL)
COL_NO3_LOW = (222, 152, 114)       # 2-5 mg/L warm peach-terracotta
COL_NO3_LOW_LINE = (176, 98, 60)    # 2 mg/L dashed contour
COL_NO3_MID = (168, 74, 40)         # #a84a28 5-10 mg/L terracotta
COL_NO3_MID_LINE = (132, 50, 22)    # 5 mg/L solid contour
COL_NO3_MCL = (122, 40, 16)         # #7a2810 >10 mg/L EPA MCL core
COL_NO3_MCL_LINE = (72, 18, 6)      # 10 mg/L bold contour

# Amber-Gold NH3-N tiers (>0.5 WY Class I / >2.0 mg/L)
COL_NH3_MID = (212, 152, 52)        # warm amber-gold fill (0.5-2.0 mg/L)
COL_NH3_MID_LINE = (158, 107, 36)   # #9e6b24 0.5 mg/L Class I contour
COL_NH3_HIGH = (110, 71, 20)        # #6e4714 >2.0 mg/L deep ochre-amber core
COL_NH3_HIGH_LINE = (72, 44, 10)    # 2.0 mg/L bold contour

COL_WELL_IDLE = (122, 130, 125)
COL_WELL_HIT = (168, 74, 40)

# Fonts
FONT_SERIF_BOLD = "/usr/share/fonts/truetype/noto/NotoSerif-Bold.ttf"
FONT_SERIF_ITALIC = "/usr/share/fonts/truetype/noto/NotoSerif-Italic.ttf"
FONT_SANS_REG = "/usr/share/fonts/truetype/lato/Lato-Regular.ttf"
FONT_SANS_SEMI = "/usr/share/fonts/truetype/lato/Lato-Semibold.ttf"
FONT_SANS_BOLD = "/usr/share/fonts/truetype/lato/Lato-Bold.ttf"

# Town of Jackson WWTP Lagoons footprint polygon (WGS84, Cells 1-5)
WWTP_LAGOON_POLY = [
    (-110.7826, 43.3983),
    (-110.7826, 43.4002),
    (-110.7780, 43.4004),
    (-110.7755, 43.3999),
    (-110.7724, 43.3990),
    (-110.7724, 43.3981),
]

# S. Hwy 89 / Pub Place Septic Cluster outline (east of Flat Creek, excluding Rafter J)
SEPTIC_ZONE_POLY = [
    (-110.7812, 43.4245),
    (-110.7780, 43.4278),
    (-110.7748, 43.4276),
    (-110.7746, 43.4192),
    (-110.7768, 43.4132),
    (-110.7805, 43.4135),
    (-110.7814, 43.4198),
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
    m_per_px: float
    mile_px: float
    w_px: int
    h_px: int

    @classmethod
    def from_center(cls, lon_c: float, lat_c: float, span_lat: float, w_px: int = MAP_W, h_px: int = MAP_H) -> "CameraView":
        m_lat = meters_per_deg_lat(lat_c)
        m_lon = meters_per_deg_lon(lat_c)
        span_lon = span_lat * (w_px / h_px) * (m_lat / m_lon)
        m_per_px = (span_lat * m_lat) / h_px
        mile_px = 1609.344 / m_per_px
        return cls(
            lon_c=lon_c, lat_c=lat_c, span_lat=span_lat, span_lon=span_lon,
            lon_min=lon_c - 0.5 * span_lon, lon_max=lon_c + 0.5 * span_lon,
            lat_min=lat_c - 0.5 * span_lat, lat_max=lat_c + 0.5 * span_lat,
            m_per_px=m_per_px, mile_px=mile_px, w_px=w_px, h_px=h_px,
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


# Smooth gentle camera framing Pub Place + O Bar B + Valley View + Rafter J + WWTP Lagoons + Snake Confluence
CAM_KEYFRAMES = [
    (0.0,  -110.7775, 43.4110, 0.0520),
    (5.0,  -110.7770, 43.4095, 0.0550),
    (13.2, -110.7765, 43.4085, 0.0585),
    (14.0, -110.7765, 43.4085, 0.0585),
    (24.0, -110.7765, 43.4085, 0.0585),
]
_CAM_T = np.array([k[0] for k in CAM_KEYFRAMES], dtype=np.float64)
_CAM_LON = PchipInterpolator(_CAM_T, np.array([k[1] for k in CAM_KEYFRAMES], dtype=np.float64))
_CAM_LAT = PchipInterpolator(_CAM_T, np.array([k[2] for k in CAM_KEYFRAMES], dtype=np.float64))
_CAM_SPAN = PchipInterpolator(_CAM_T, np.array([k[3] for k in CAM_KEYFRAMES], dtype=np.float64))


def camera_for_time(t_sec: float) -> CameraView:
    tc = clamp(t_sec, 0.0, DURATION_SEC)
    return CameraView.from_center(float(_CAM_LON(tc)), float(_CAM_LAT(tc)), float(_CAM_SPAN(tc)))


# ---------------------------------------------------------------------------
# FlowField & Basemap Loaders (reusing exact cartographic standard)
# ---------------------------------------------------------------------------
class FlowField:
    def __init__(self, meta: dict[str, Any], raw: bytes) -> None:
        self.nx = int(meta["nx"])
        self.ny = int(meta["ny"])
        self.west, self.south, self.east, self.north = [float(x) for x in meta["bbox"]]
        self.dx = float(meta["dx_deg"])
        self.dy = float(meta["dy_deg"])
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
        fx = (lon - self.west) / self.dx - 0.5
        fy = (self.north - lat) / self.dy - 0.5
        c0, r0 = math.floor(fx), math.floor(fy)
        tx, ty = fx - c0, fy - r0
        w_sum = vx_sum = vy_sum = 0.0
        best_w, best_g = -1.0, 0
        for r, wy in ((r0, 1.0 - ty), (r0 + 1, ty)):
            if 0 <= r < self.ny:
                for c, wx in ((c0, 1.0 - tx), (c0 + 1, tx)):
                    if 0 <= c < self.nx:
                        g = int(self.geol_raw[r, c])
                        if g > 0 and int(self.wt_raw[r, c]) > 0:
                            w = wx * wy
                            w_sum += w
                            vx_sum += w * int(self.vx_raw[r, c])
                            vy_sum += w * int(self.vy_raw[r, c])
                            if w > best_w:
                                best_w, best_g = w, g
        if w_sum <= 0.0 or best_g <= 0:
            return (False, 0.0, 0.0, 0)
        return (True, vx_sum / w_sum * self.vx_mult, vy_sum / w_sum * self.vy_mult, best_g)


def build_master_basemap(ff: FlowField) -> np.ndarray:
    """Render 2800x3400 10 m DEM hillshade + contours + Teton County roads + Flat Creek + Snake River."""
    with rasterio.open(DEM_PATH) as src:
        win = from_bounds(MASTER_LON_MIN, MASTER_LAT_MIN, MASTER_LON_MAX, MASTER_LAT_MAX, src.transform)
        dem = src.read(1, window=win).astype(np.float32)

    dem_rs = cv2.resize(dem, (MASTER_W, MASTER_H), interpolation=cv2.INTER_CUBIC)
    dem_smooth = gaussian_filter(dem_rs, sigma=1.4)

    lat_mid = 0.5 * (MASTER_LAT_MIN + MASTER_LAT_MAX)
    m_per_px_x = (MASTER_LON_MAX - MASTER_LON_MIN) * meters_per_deg_lon(lat_mid) / MASTER_W
    m_per_px_y = (MASTER_LAT_MAX - MASTER_LAT_MIN) * meters_per_deg_lat(lat_mid) / MASTER_H

    dz_dy, dz_dx = np.gradient(dem_smooth, m_per_px_y, m_per_px_x)
    dz_dn = -dz_dy
    slope = np.arctan(np.hypot(dz_dx, dz_dn) * 1.65)
    aspect = np.arctan2(dz_dn, dz_dx)

    def calc_hs(az_deg: float, alt_deg: float) -> np.ndarray:
        sun_ang = math.pi / 2.0 - math.radians(az_deg)
        alt = math.radians(alt_deg)
        return np.clip(math.sin(alt) * np.cos(slope) + math.cos(alt) * np.sin(slope) * np.cos(sun_ang - aspect), 0.0, 1.0)

    hs = 0.72 * calc_hs(315.0, 42.0) + 0.28 * calc_hs(265.0, 35.0)
    flat_val = 0.72 * math.sin(math.radians(42.0)) + 0.28 * math.sin(math.radians(35.0))
    relief = np.clip((hs - flat_val) * 1.15, -0.45, 0.35)

    elev_ft = dem_smooth * M_TO_FT
    upland = np.clip((elev_ft - 6150.0) / 800.0, 0.0, 1.0)
    base_rgb = np.zeros((MASTER_H, MASTER_W, 3), dtype=np.float32)
    base_rgb[:, :, 0] = np.clip(245.0 - 6.0 * upland + 26.0 * relief, 210, 253)
    base_rgb[:, :, 1] = np.clip(243.0 - 9.0 * upland + 25.0 * relief, 206, 252)
    base_rgb[:, :, 2] = np.clip(236.0 - 13.0 * upland + 24.0 * relief, 196, 248)

    # Topographic contours (every 50 ft for South Park bench relief)
    contour_mask = np.zeros((MASTER_H, MASTER_W), dtype=np.float32)
    for level in range(5950, 7800, 50):
        diff = elev_ft - float(level)
        contour_mask[:, :-1] = np.maximum(contour_mask[:, :-1], ((diff[:, :-1] * diff[:, 1:]) <= 0).astype(np.float32))
        contour_mask[:-1, :] = np.maximum(contour_mask[:-1, :], ((diff[:-1, :] * diff[1:, :]) <= 0).astype(np.float32))
    contour_mask = gaussian_filter(contour_mask, sigma=0.7) * 0.20
    for ch, col_c in enumerate((162.0, 154.0, 138.0)):
        base_rgb[:, :, ch] = base_rgb[:, :, ch] * (1.0 - contour_mask) + col_c * contour_mask

    # Soft alluvial tint
    lons_arr = np.linspace(MASTER_LON_MIN, MASTER_LON_MAX, MASTER_W)
    lats_arr = np.linspace(MASTER_LAT_MAX, MASTER_LAT_MIN, MASTER_H)
    cols_ff = np.clip(((lons_arr - ff.west) / ff.dx).astype(np.int32), 0, ff.nx - 1)
    rows_ff = np.clip(((ff.north - lats_arr) / ff.dy).astype(np.int32), 0, ff.ny - 1)
    geol_map = ff.geol_raw[rows_ff[:, None], cols_ff[None, :]]
    alluv_mask = gaussian_filter(np.isin(geol_map, [1, 2, 3]).astype(np.float32), sigma=6.0)
    tint = np.array([247.0, 246.0, 241.0], dtype=np.float32)
    base_rgb = base_rgb * (1.0 - 0.16 * alluv_mask[:, :, None]) + tint[None, None, :] * (0.16 * alluv_mask[:, :, None])
    img = np.clip(base_rgb, 0, 255).astype(np.uint8)

    # Roads from Teton County shapefile
    shift = 4
    scale = 1 << shift
    highways, collectors, local_roads = [], [], []
    with zipfile.ZipFile(ROADS_ZIP_PATH) as zf:
        prj = zf.read("roads/roads.prj").decode("utf-8", errors="ignore")
        sf = shapefile.Reader(
            shp=io.BytesIO(zf.read("roads/roads.shp")),
            dbf=io.BytesIO(zf.read("roads/roads.dbf")),
            shx=io.BytesIO(zf.read("roads/roads.shx")),
        )
        tr = pyproj.Transformer.from_crs(prj, "EPSG:4326", always_xy=True)
        for sr in sf.iterShapeRecords():
            pts = sr.shape.points
            if len(pts) < 2:
                continue
            xs, ys = zip(*pts)
            lons, lats = tr.transform(xs, ys)
            if max(lons) < MASTER_LON_MIN - 0.01 or min(lons) > MASTER_LON_MAX + 0.01 or max(lats) < MASTER_LAT_MIN - 0.01 or min(lats) > MASTER_LAT_MAX + 0.01:
                continue
            rec = sr.record.as_dict()
            fn = str(rec.get("fullname") or rec.get("street") or "").upper()
            prio = int(rec.get("priority") or 5)
            parts = list(sr.shape.parts) + [len(pts)]
            for pi in range(len(parts) - 1):
                seg = [(float(lons[k]), float(lats[k])) for k in range(parts[pi], parts[pi + 1])]
                if len(seg) < 2:
                    continue
                if "HWY 89" in fn or "HWY 191" in fn or prio == 1:
                    highways.append(seg)
                elif "SOUTH PARK" in fn or "HIGH SCHOOL" in fn or "RICKS" in fn or "PUB" in fn or "ELK" in fn or prio == 2:
                    collectors.append(seg)
                else:
                    local_roads.append(seg)

    def draw_segs(segs, col, thick, alpha):
        ov = img.copy()
        for seg in segs:
            pts = np.array(
                [[int(round(master_lonlat_to_px(lo, la)[0] * scale)), int(round(master_lonlat_to_px(lo, la)[1] * scale))] for lo, la in seg],
                dtype=np.int32,
            )
            cv2.polylines(ov, [pts], False, col, thick, lineType=cv2.LINE_AA, shift=shift)
        cv2.addWeighted(ov, alpha, img, 1.0 - alpha, 0.0, dst=img)

    draw_segs(local_roads, (194, 189, 178), 3, 0.72)
    draw_segs(collectors, (170, 164, 152), 5, 0.85)
    draw_segs(highways, (148, 141, 128), 11, 0.94)
    draw_segs(highways, (244, 241, 232), 6, 0.94)

    # Flat Creek (impaired_streams.geojson)
    doc = json.loads(IMPAIRED_STREAMS_PATH.read_text(encoding="utf-8"))
    flat_segs = []
    for feat in doc.get("features", []):
        if str(feat.get("properties", {}).get("name") or "") != "Flat Creek":
            continue
        g = feat["geometry"]
        lines = [g["coordinates"]] if g["type"] == "LineString" else g["coordinates"]
        for line in lines:
            if len(line) >= 2:
                flat_segs.append([(float(c[0]), float(c[1])) for c in line])
    draw_segs(flat_segs, (194, 215, 228), 12, 0.78)
    draw_segs(flat_segs, (64, 114, 144), 5, 0.92)

    # Snake River (NHD)
    nhd = json.loads(NHD_PATH.read_text(encoding="utf-8"))
    snake_segs = []
    for feat in nhd.get("layer4", []):
        if "Snake" not in str(feat.get("properties", {}).get("GNIS_NAME") or ""):
            continue
        coords = feat["geometry"]["coordinates"]
        lons = [c[0] for c in coords]
        lats = [c[1] for c in coords]
        if max(lons) >= MASTER_LON_MIN - 0.02 and min(lons) <= MASTER_LON_MAX + 0.02 and max(lats) >= MASTER_LAT_MIN - 0.02 and min(lats) <= MASTER_LAT_MAX + 0.02:
            snake_segs.append([(float(c[0]), float(c[1])) for c in coords])
    for thick, col, alp in ((34, (214, 229, 238), 0.58), (18, (184, 210, 226), 0.72), (8, COL_RIVER, 0.95)):
        draw_segs(snake_segs, col, thick, alp)

    return img


def build_streamlines(ff: FlowField) -> list[dict[str, Any]]:
    rng = np.random.default_rng(7712)
    streamlines = []
    lat_mid = 0.5 * (MASTER_LAT_MIN + MASTER_LAT_MAX)
    m_lon = meters_per_deg_lon(lat_mid)
    m_lat = meters_per_deg_lat(lat_mid)
    for lo0 in np.linspace(MASTER_LON_MIN + 0.008, MASTER_LON_MAX - 0.008, 16):
        for la0 in np.linspace(MASTER_LAT_MIN + 0.006, MASTER_LAT_MAX - 0.006, 18):
            lon = float(lo0 + rng.uniform(-0.002, 0.002))
            lat = float(la0 + rng.uniform(-0.002, 0.002))
            ok, vx, vy, gcls = ff.sample(lon, lat)
            if not ok or gcls not in (1, 2, 3, 4):
                continue
            spd = math.hypot(vx, vy)
            if spd < 0.4:
                continue

            def trace(sgn: float, nst: int):
                out = []
                clon, clat = lon, lat
                for _ in range(nst):
                    ok1, vx1, vy1, _ = ff.sample(clon, clat)
                    if not ok1:
                        break
                    s1 = math.hypot(vx1, vy1)
                    if s1 < 0.35:
                        break
                    step_m = 30.0
                    dt_s = step_m / s1
                    mlo = clon + sgn * 0.5 * vx1 * dt_s / m_lon
                    mla = clat + sgn * 0.5 * vy1 * dt_s / m_lat
                    ok2, vx2, vy2, _ = ff.sample(mlo, mla)
                    if not ok2:
                        break
                    s2 = math.hypot(vx2, vy2)
                    if s2 < 0.35:
                        break
                    nlo = clon + sgn * vx2 * (step_m / s2) / m_lon
                    nla = clat + sgn * vy2 * (step_m / s2) / m_lat
                    if not (MASTER_LON_MIN <= nlo <= MASTER_LON_MAX and MASTER_LAT_MIN <= nla <= MASTER_LAT_MAX):
                        break
                    out.append((nlo, nla, s2 * M_TO_FT))
                    clon, clat = nlo, nla
                return out

            full = list(reversed(trace(-1.0, 12))) + [(lon, lat, spd * M_TO_FT)] + trace(1.0, 22)
            if len(full) < 8:
                continue
            lons_s = np.array([p[0] for p in full], dtype=np.float64)
            lats_s = np.array([p[1] for p in full], dtype=np.float64)
            cum_m = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(lons_s) * m_lon, np.diff(lats_s) * m_lat))])
            if cum_m[-1] < 250.0:
                continue
            streamlines.append({
                "lons": lons_s, "lats": lats_s,
                "lon_min": float(lons_s.min()), "lon_max": float(lons_s.max()),
                "lat_min": float(lats_s.min()), "lat_max": float(lats_s.max()),
                "cum_m": cum_m, "total_m": float(cum_m[-1]),
                "mean_speed_ft_d": float(np.mean([p[2] for p in full])),
                "phase": float(rng.uniform(0.0, 1.0)),
            })
    return streamlines


def load_wseo_wells() -> tuple[np.ndarray, np.ndarray]:
    raw = json.loads(WELLS_3D_PATH.read_text(encoding="utf-8"))
    cols = {name: idx for idx, name in enumerate(raw["columns"])}
    lons, lats = [], []
    for row in raw["rows"]:
        uses = str(row[cols["uses"]] or "").upper()
        if not ("DOM" in uses or "MUN" in uses or "PUB" in uses):
            continue
        lo, la = row[cols["lon"]], row[cols["lat"]]
        if lo is None or la is None:
            continue
        lo, la = float(lo), float(la)
        if MASTER_LON_MIN <= lo <= MASTER_LON_MAX and MASTER_LAT_MIN <= la <= MASTER_LAT_MAX:
            lons.append(lo)
            lats.append(la)
    return np.array(lons, dtype=np.float64), np.array(lats, dtype=np.float64)


def load_gpu_n_data() -> dict[str, Any]:
    z = np.load(GPU_NPZ_PATH)
    meta = json.loads(GPU_JSON_PATH.read_text(encoding="utf-8"))
    ym = z["year_mid"].astype(np.float64)
    x_min, x_max = float(z["x_min"]), float(z["x_max"])
    y_min, y_max = float(z["y_min"]), float(z["y_max"])
    no3_a = z["conc_no3_ws_a"].astype(np.float32)
    no3_b = z["conc_no3_ws_b"].astype(np.float32)
    nh3_a = z["conc_nh3_l1_a"].astype(np.float32)
    nh3_b = z["conc_nh3_l1_b"].astype(np.float32)
    gh, gw = no3_a.shape[1], no3_a.shape[2]

    tf_inv = pyproj.Transformer.from_crs("EPSG:26912", "EPSG:4326", always_xy=True)
    # Clip off-frame northern Gregory Ln fringe (lat > 43.4345°N or NW of -110.788°W above 43.426°N)
    # so no awkward clipped orange edge peeks above the top-left legend card or Panel A border
    xc_50 = z["xc_50"].astype(np.float64)
    yc_50 = z["yc_50"].astype(np.float64)
    xx50, yy50 = np.meshgrid(xc_50, yc_50)
    lon50, lat50 = tf_inv.transform(xx50, yy50)
    north_fringe = (lat50 >= 43.4345) | ((lat50 >= 43.4260) & (lon50 <= -110.7880))
    no3_a[:, north_fringe] = 0.0
    no3_b[:, north_fringe] = 0.0

    # Gentle spatial smoothing (sigma=0.60 cells = 30 m) for silky vector contours
    for arr in (no3_a, no3_b, nh3_a, nh3_b):
        for qi in range(len(ym)):
            arr[qi] = gaussian_filter(arr[qi], sigma=0.60)

    corners_wgs84 = [
        tf_inv.transform(x_min, y_max),
        tf_inv.transform(x_max, y_max),
        tf_inv.transform(x_max, y_min),
        tf_inv.transform(x_min, y_min),
    ]

    qs = meta["quarterly_summary"]
    pub_a = np.array([q["pub_no3_a"] for q in qs], dtype=np.float64)
    pub_b = np.array([q["pub_no3_b"] for q in qs], dtype=np.float64)
    wwtp_a = np.array([q["wwtp_nh3_max_a"] for q in qs], dtype=np.float64)
    wwtp_b = np.array([q["wwtp_nh3_max_b"] for q in qs], dtype=np.float64)

    return {
        "year_mid": ym, "gw": gw, "gh": gh, "corners_wgs84": corners_wgs84,
        "no3_a": no3_a, "no3_b": no3_b, "nh3_a": nh3_a, "nh3_b": nh3_b,
        "pub_a": pub_a, "pub_b": pub_b, "wwtp_a": wwtp_a, "wwtp_b": wwtp_b,
        "meta": meta,
    }


def sample_fields(gpu: dict[str, Any], year: float, scenario: str = "B") -> tuple[np.ndarray, np.ndarray, float, float]:
    ym = gpu["year_mid"]
    no3 = gpu["no3_a"] if scenario == "A" else gpu["no3_b"]
    nh3 = gpu["nh3_a"] if scenario == "A" else gpu["nh3_b"]
    pub = gpu["pub_a"] if scenario == "A" else gpu["pub_b"]
    wwtp = gpu["wwtp_a"] if scenario == "A" else gpu["wwtp_b"]

    if year <= float(ym[0]):
        return no3[0], nh3[0], float(pub[0]), float(wwtp[0])
    if year >= float(ym[-1]):
        return no3[-1], nh3[-1], float(pub[-1]), float(wwtp[-1])
    hi = max(1, min(int(np.searchsorted(ym, year, side="right")), len(ym) - 1))
    lo = hi - 1
    a = clamp((year - float(ym[lo])) / max(1e-9, float(ym[hi] - ym[lo])), 0.0, 1.0)
    return (
        no3[lo] * (1.0 - a) + no3[hi] * a,
        nh3[lo] * (1.0 - a) + nh3[hi] * a,
        float(pub[lo] * (1.0 - a) + pub[hi] * a),
        float(wwtp[lo] * (1.0 - a) + wwtp[hi] * a),
    )


# ---------------------------------------------------------------------------
# Crisp Drawing & Plume Compositing Helpers
# ---------------------------------------------------------------------------
def draw_dashed_contours(img: np.ndarray, contours: list[np.ndarray], color: tuple[int, int, int], thickness: int = 2, dash_px: float = 6.0, gap_px: float = 5.0, alpha: float = 0.85) -> None:
    if not contours:
        return
    ov = img.copy()
    cycle = dash_px + gap_px
    for cnt in contours:
        if len(cnt) < 4:
            continue
        pts = cv2.approxPolyDP(cnt, epsilon=1.0, closed=True).reshape(-1, 2)
        n = len(pts)
        if n < 3:
            continue
        acc = 0.0
        for i in range(n):
            x0, y0 = float(pts[i, 0]), float(pts[i, 1])
            x1, y1 = float(pts[(i + 1) % n, 0]), float(pts[(i + 1) % n, 1])
            slen = math.hypot(x1 - x0, y1 - y0)
            if slen < 0.5:
                continue
            dx, dy = (x1 - x0) / slen, (y1 - y0) / slen
            pos = 0.0
            while pos < slen:
                ph = (acc + pos) % cycle
                if ph < dash_px:
                    rem = min(dash_px - ph, slen - pos)
                    p = np.array([[int(round((x0 + dx * pos) * 16)), int(round((y0 + dy * pos) * 16))],
                                  [int(round((x0 + dx * (pos + rem)) * 16)), int(round((y0 + dy * (pos + rem)) * 16))]], dtype=np.int32)
                    cv2.polylines(ov, [p], False, color, thickness, lineType=cv2.LINE_AA, shift=4)
                    pos += rem
                else:
                    pos += min(cycle - ph, slen - pos)
            acc += slen
    cv2.addWeighted(ov, alpha, img, 1.0 - alpha, 0.0, dst=img)


def draw_dashed_polygon(img: np.ndarray, px_pts: list[tuple[float, float]], color: tuple[int, int, int], thickness: int = 2, dash_px: float = 8.0, gap_px: float = 6.0, alpha: float = 0.78) -> None:
    arr = np.array([[[int(round(p[0])), int(round(p[1]))]] for p in px_pts], dtype=np.int32)
    draw_dashed_contours(img, [arr], color, thickness=thickness, dash_px=dash_px, gap_px=gap_px, alpha=alpha)


def clean_mask(mask_u8: np.ndarray, ksize: int = 5) -> np.ndarray:
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    cl = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, k)
    cnts, hier = cv2.findContours(cl, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hier is not None:
        h0 = hier[0]
        for idx, c in enumerate(cnts):
            if h0[idx][3] != -1 and cv2.contourArea(c) < 28.0:
                cv2.drawContours(cl, [c], -1, 255, thickness=cv2.FILLED)
    return cl


def draw_halo_text(draw: ImageDraw.ImageDraw, pos: tuple[float, float], text: str, font: ImageFont.FreeTypeFont, fill, halo_fill=COL_PAPER, halo_w: int = 4, anchor: str = "la") -> None:
    draw.text(pos, text, font=font, fill=fill, anchor=anchor, stroke_width=halo_w, stroke_fill=halo_fill)


def make_rotated_label_img(text: str, font_path: str, font_size: int, angle_deg: float, fill_rgba: tuple[int, int, int, int]) -> Image.Image:
    sc = 2
    f = ImageFont.truetype(font_path, font_size * sc)
    tmp = ImageDraw.Draw(Image.new("RGBA", (10, 10)))
    bb = tmp.textbbox((0, 0), text, font=f, stroke_width=3 * sc)
    tw, th = bb[2] - bb[0] + 18 * sc, bb[3] - bb[1] + 18 * sc
    strip = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    d = ImageDraw.Draw(strip)
    d.text((tw // 2, th // 2), text, font=f, fill=fill_rgba, anchor="mm", stroke_width=2 * sc, stroke_fill=(247, 246, 242, 230))
    rot = strip.rotate(angle_deg, resample=Image.Resampling.BICUBIC, expand=True)
    return rot.resize((rot.width // sc, rot.height // sc), resample=Image.Resampling.LANCZOS)


def composite_dual_plumes(
    map_rgb: np.ndarray,
    gpu: dict[str, Any],
    no3_utm: np.ndarray,
    nh3_utm: np.ndarray,
    cam: CameraView,
) -> None:
    """Warp 50 m UTM NO3-N and NH3-N fields to camera viewport and composite dual-color editorial bands."""
    gw, gh = gpu["gw"], gpu["gh"]
    src_pts = np.array([[0.0, 0.0], [float(gw), 0.0], [float(gw), float(gh)], [0.0, float(gh)]], dtype=np.float32)
    dst_pts = np.array([cam.to_px(lo, la) for lo, la in gpu["corners_wgs84"]], dtype=np.float32)
    H = cv2.getPerspectiveTransform(src_pts, dst_pts)

    no3_vp = np.maximum(cv2.warpPerspective(no3_utm, H, (cam.w_px, cam.h_px), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0), 0.0)
    nh3_vp = np.maximum(cv2.warpPerspective(nh3_utm, H, (cam.w_px, cam.h_px), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0), 0.0)

    blended = map_rgb.astype(np.float32)

    # 1. Terracotta NO3-N tiers: subtle 1.2-2.0 wash + crisp >2 / >5 / >10 mg/L EPA MCL
    if float(no3_vp.max()) >= 1.1:
        w1 = smoothstep_arr(1.05, 1.45, no3_vp)
        w2 = smoothstep_arr(1.75, 2.25, no3_vp)
        w5 = smoothstep_arr(4.65, 5.35, no3_vp)
        w10 = smoothstep_arr(9.40, 10.60, no3_vp)

        a1 = 0.16 * w1
        a2 = 0.36 * w2
        a5 = 0.62 * w5
        a10 = 0.84 * w10

        blended = blended * (1.0 - a1[:, :, None]) + np.array(COL_NO3_LOW, dtype=np.float32)[None, None, :] * a1[:, :, None]
        blended = blended * (1.0 - a2[:, :, None]) + np.array(COL_NO3_LOW, dtype=np.float32)[None, None, :] * a2[:, :, None]
        blended = blended * (1.0 - a5[:, :, None]) + np.array(COL_NO3_MID, dtype=np.float32)[None, None, :] * a5[:, :, None]
        if float(no3_vp.max()) >= 9.4:
            blended = blended * (1.0 - a10[:, :, None]) + np.array(COL_NO3_MCL, dtype=np.float32)[None, None, :] * a10[:, :, None]

    # 2. Amber-Gold NH3-N tiers: >0.5 WY Class I / >2.0 mg/L core (overlaid cleanly around WWTP & WGF!)
    if float(nh3_vp.max()) >= 0.42:
        wa05 = smoothstep_arr(0.42, 0.58, nh3_vp)
        wa20 = smoothstep_arr(1.80, 2.20, nh3_vp)
        aa1 = 0.60 * wa05
        aa2 = 0.86 * wa20
        blended = blended * (1.0 - aa1[:, :, None]) + np.array(COL_NH3_MID, dtype=np.float32)[None, None, :] * aa1[:, :, None]
        if float(nh3_vp.max()) >= 1.8:
            blended = blended * (1.0 - aa2[:, :, None]) + np.array(COL_NH3_HIGH, dtype=np.float32)[None, None, :] * aa2[:, :, None]

    map_rgb[:] = np.clip(blended, 0, 255).astype(np.uint8)

    # Crisp vector contours: NO3-N (2 dashed, 5 solid, 10 bold)
    if float(no3_vp.max()) >= 2.0:
        m2 = clean_mask((no3_vp >= 2.0).astype(np.uint8) * 255)
        c2, _ = cv2.findContours(m2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c2 = [c for c in c2 if cv2.contourArea(c) >= 16.0]
        draw_dashed_contours(map_rgb, c2, COL_NO3_LOW_LINE, thickness=2, dash_px=6.0, gap_px=4.5, alpha=0.80)
    if float(no3_vp.max()) >= 5.0:
        m5 = clean_mask((no3_vp >= 5.0).astype(np.uint8) * 255)
        c5, _ = cv2.findContours(m5, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        c5 = [c for c in c5 if cv2.contourArea(c) >= 12.0]
        if c5:
            ov = map_rgb.copy()
            cv2.drawContours(ov, c5, -1, COL_NO3_MID_LINE, 2, lineType=cv2.LINE_AA)
            cv2.addWeighted(ov, 0.86, map_rgb, 0.14, 0.0, dst=map_rgb)
    if float(no3_vp.max()) >= 10.0:
        m10 = clean_mask((no3_vp >= 10.0).astype(np.uint8) * 255)
        c10, _ = cv2.findContours(m10, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        c10 = [c for c in c10 if cv2.contourArea(c) >= 8.0]
        if c10:
            ov = map_rgb.copy()
            cv2.drawContours(ov, c10, -1, COL_NO3_MCL_LINE, 2, lineType=cv2.LINE_AA)
            cv2.addWeighted(ov, 0.94, map_rgb, 0.06, 0.0, dst=map_rgb)

    # Crisp vector contours: NH3-N (0.5 dashed amber, 2.0 bold ochre)
    if float(nh3_vp.max()) >= 0.5:
        ma05 = clean_mask((nh3_vp >= 0.5).astype(np.uint8) * 255, ksize=3)
        ca05, _ = cv2.findContours(ma05, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        ca05 = [c for c in ca05 if cv2.contourArea(c) >= 10.0]
        draw_dashed_contours(map_rgb, ca05, COL_NH3_MID_LINE, thickness=2, dash_px=5.5, gap_px=4.0, alpha=0.90)
    if float(nh3_vp.max()) >= 2.0:
        ma20 = clean_mask((nh3_vp >= 2.0).astype(np.uint8) * 255, ksize=3)
        ca20, _ = cv2.findContours(ma20, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        ca20 = [c for c in ca20 if cv2.contourArea(c) >= 6.0]
        if ca20:
            ov = map_rgb.copy()
            cv2.drawContours(ov, ca20, -1, COL_NH3_HIGH_LINE, 2, lineType=cv2.LINE_AA)
            cv2.addWeighted(ov, 0.95, map_rgb, 0.05, 0.0, dst=map_rgb)


def draw_animated_streamlines(map_rgb: np.ndarray, streamlines: list[dict[str, Any]], time_sec: float, cam: CameraView) -> None:
    ov = map_rgb.copy()
    pulse_spacing_m = cam.m_per_px * 130.0
    tail_len_m = cam.m_per_px * 48.0
    for sl in streamlines:
        if sl["lon_max"] < cam.lon_min - 0.004 or sl["lon_min"] > cam.lon_max + 0.004 or sl["lat_max"] < cam.lat_min - 0.004 or sl["lat_min"] > cam.lat_max + 0.004:
            continue
        cum, tlen = sl["cum_m"], sl["total_m"]
        v_vis = cam.m_per_px * (16.0 + 0.70 * clamp(sl["mean_speed_ft_d"], 4.0, 35.0))
        s_head = (sl["phase"] * pulse_spacing_m + time_sec * v_vis) % pulse_spacing_m
        while s_head < tlen + tail_len_m:
            s0, s1 = max(0.0, s_head - tail_len_m), min(tlen, s_head)
            if (s1 - s0) >= cam.m_per_px * 7.0:
                ss = np.linspace(s0, s1, 7)
                xs, ys = cam.arrays_to_px(np.interp(ss, cum, sl["lons"]), np.interp(ss, cum, sl["lats"]))
                if xs.max() >= -8 and xs.min() <= cam.w_px + 8 and ys.max() >= -8 and ys.min() <= cam.h_px + 8:
                    for k in range(6):
                        frac = (k + 1) / 6.0
                        seg = np.array([[int(round(xs[k] * 16)), int(round(ys[k] * 16))],
                                        [int(round(xs[k + 1] * 16)), int(round(ys[k + 1] * 16))]], dtype=np.int32)
                        col = (int(round(170 * (1 - frac) + 44 * frac)), int(round(196 * (1 - frac) + 93 * frac)), int(round(208 * (1 - frac) + 124 * frac)))
                        cv2.polylines(ov, [seg], False, col, 1 if k < 3 else 2, lineType=cv2.LINE_AA, shift=4)
            s_head += pulse_spacing_m
    cv2.addWeighted(ov, 0.28, map_rgb, 0.72, 0.0, dst=map_rgb)


# ---------------------------------------------------------------------------
# Video Time Mapping (0-14 s: 1995->2026 TODAY | 14-24 s: 2026->2036 Scen B)
# ---------------------------------------------------------------------------
def frame_to_year_and_scenario(frame_idx: int) -> tuple[float, str]:
    t = frame_idx / FPS
    if t <= 13.2:
        # Smooth ease with extra readability across 2014-2026 surge
        u = t / 13.2
        if u <= 0.55:
            return VID_START_YR + (u / 0.55) * (2015.0 - VID_START_YR), "A"
        return 2015.0 + ((u - 0.55) / 0.45) * (VID_TODAY_YR - 2015.0), "A"
    if t <= 14.0:
        return VID_TODAY_YR, "A"
    if t <= 22.5:
        u = (t - 14.0) / 8.5
        return VID_TODAY_YR + u * (VID_END_YR - VID_TODAY_YR), "B"
    return VID_END_YR, "B"


def year_to_bar_u(year: float) -> float:
    return clamp((year - VID_START_YR) / (VID_END_YR - VID_START_YR), 0.0, 1.0)


def format_year_kpi(year: float, scenario: str) -> tuple[str, str, tuple[int, int, int], tuple[int, int, int]]:
    if abs(year - VID_TODAY_YR) <= 0.28 and scenario == "A":
        return "2026", "TODAY", COL_NO3_MID, COL_NO3_MID
    yr_int = max(1995, min(2036, int(math.floor(year + 0.05))))
    if yr_int == 2026:
        return "2026", "TODAY", COL_NO3_MID, COL_NO3_MID
    if yr_int >= 2027:
        return str(yr_int), "MITIGATED" if scenario == "B" else "STATUS QUO", (COL_MOSS if scenario == "B" else COL_NO3_MCL), (COL_MOSS if scenario == "B" else COL_NO3_MCL)
    return str(yr_int), "HISTORICAL", COL_INK, COL_INK_LIGHT


def get_phase_pill(year: float, scenario: str) -> tuple[str, tuple[int, int, int]]:
    if year < 2023.5:
        return "SEPTICS + WWTP ACTIVE", COL_NO3_MID
    if year <= VID_TODAY_YR + 0.15 and scenario == "A":
        return "TODAY · MCL EXCEEDED", COL_NO3_MCL
    if scenario == "B":
        return "2027 SEWER + WWTP FIX", COL_MOSS
    return "STATUS QUO (NO FIX)", COL_NO3_MCL


# ---------------------------------------------------------------------------
# Phone-First Frame & A/B Poster Renderer
# ---------------------------------------------------------------------------
class SouthParkRenderer:
    def __init__(self, master_basemap: np.ndarray, streamlines: list[dict[str, Any]], gpu: dict[str, Any], well_lons: np.ndarray, well_lats: np.ndarray) -> None:
        self.master_basemap = master_basemap
        self.streamlines = streamlines
        self.gpu = gpu
        self.well_lons = well_lons
        self.well_lats = well_lats

        # Exact phone-first font hierarchy (20-70 px)
        self.f_title = ImageFont.truetype(FONT_SERIF_BOLD, 42)
        self.f_title_sm = ImageFont.truetype(FONT_SERIF_BOLD, 38)
        self.f_pill = ImageFont.truetype(FONT_SANS_BOLD, 24)
        self.f_pill_sm = ImageFont.truetype(FONT_SANS_BOLD, 21)
        self.f_year_big = ImageFont.truetype(FONT_SANS_BOLD, 70)
        self.f_year_sub = ImageFont.truetype(FONT_SANS_BOLD, 22)
        self.f_kpi_num = ImageFont.truetype(FONT_SANS_BOLD, 34)
        self.f_kpi_lbl = ImageFont.truetype(FONT_SANS_SEMI, 23)
        self.f_leg_hdr = ImageFont.truetype(FONT_SANS_BOLD, 21)
        self.f_leg_txt = ImageFont.truetype(FONT_SANS_BOLD, 20)
        self.f_tick_yr = ImageFont.truetype(FONT_SANS_BOLD, 28)
        self.f_tick_sub = ImageFont.truetype(FONT_SANS_SEMI, 20)
        self.f_bar_hdr = ImageFont.truetype(FONT_SANS_BOLD, 22)
        self.f_micro = ImageFont.truetype(FONT_SANS_BOLD, 21)

        # Map labels
        self.f_major = ImageFont.truetype(FONT_SANS_BOLD, 28)
        self.f_sub = ImageFont.truetype(FONT_SANS_BOLD, 23)
        self.f_sub_sm = ImageFont.truetype(FONT_SANS_BOLD, 20)
        self.f_hwy = ImageFont.truetype(FONT_SANS_BOLD, 21)

        # Rotated river labels
        self.lbl_snake = make_rotated_label_img("Snake River", FONT_SERIF_ITALIC, 26, -15.0, (30, 74, 102, 248))
        self.lbl_flat = make_rotated_label_img("Flat Creek", FONT_SERIF_ITALIC, 23, -84.0, (46, 94, 124, 240))

        self.legend_rgba = self._build_legend_card()

    def _build_legend_card(self) -> Image.Image:
        """Compact phone-readable dual-species Map Key: NO3-N terracotta + NH3-N amber-gold."""
        w, h = 342, 246
        card = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(card)
        d.rounded_rectangle([0, 0, w - 1, h - 1], radius=10, fill=(247, 246, 242, 242), outline=(192, 187, 177, 255), width=2)

        d.text((16, 12), "NITRATE (NO3-N · WELLS)", font=self.f_leg_hdr, fill=(76, 84, 79, 255), anchor="la")
        rows_no3 = [
            (COL_NO3_MCL, COL_NO3_MCL_LINE, ">10 mg/L (EPA MCL)", False),
            (COL_NO3_MID, COL_NO3_MID_LINE, "5–10 mg/L", False),
            (COL_NO3_LOW, COL_NO3_LOW_LINE, "2–5 mg/L (advisory)", True),
        ]
        y = 44
        for fill_c, line_c, txt, dashed in rows_no3:
            if dashed:
                d.rectangle([16, y, 54, y + 18], fill=(*fill_c, 155))
                for dx0 in (16, 28, 40, 49):
                    d.line([(dx0, y), (min(54, dx0 + 6), y)], fill=(*line_c, 245), width=2)
                    d.line([(dx0, y + 18), (min(54, dx0 + 6), y + 18)], fill=(*line_c, 245), width=2)
            else:
                d.rounded_rectangle([16, y, 54, y + 18], radius=3, fill=(*fill_c, 225), outline=(*line_c, 255), width=2)
            d.text((66, y + 9), txt, font=self.f_leg_txt, fill=(29, 35, 32, 255), anchor="lm")
            y += 30

        d.line([(16, y + 4), (w - 16, y + 4)], fill=(208, 204, 194, 255), width=1)
        y += 12
        d.text((16, y), "AMMONIA (NH3-N · WWTP)", font=self.f_leg_hdr, fill=(110, 71, 20, 255), anchor="la")
        y += 31
        d.rounded_rectangle([16, y, 54, y + 18], radius=3, fill=(*COL_NH3_HIGH, 235), outline=(*COL_NH3_HIGH_LINE, 255), width=2)
        d.text((66, y + 9), ">2.0 mg/L (core)", font=self.f_leg_txt, fill=(29, 35, 32, 255), anchor="lm")
        y += 30
        d.rectangle([16, y, 54, y + 18], fill=(*COL_NH3_MID, 175))
        for dx0 in (16, 28, 40, 49):
            d.line([(dx0, y), (min(54, dx0 + 6), y)], fill=(*COL_NH3_MID_LINE, 250), width=2)
            d.line([(dx0, y + 18), (min(54, dx0 + 6), y + 18)], fill=(*COL_NH3_MID_LINE, 250), width=2)
        d.text((66, y + 9), "0.5–2.0 (WY Class I)", font=self.f_leg_txt, fill=(29, 35, 32, 255), anchor="lm")
        return card

    def _build_scalebar(self, cam: CameraView) -> Image.Image:
        miles_total = 1.0 if cam.mile_px >= 145.0 else 2.0
        end_lbl = "1 mi" if miles_total == 1.0 else "2 mi"
        bar_px = max(130, min(225, int(round(cam.mile_px * miles_total))))
        w, h = bar_px + 76, 56
        card = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(card)
        d.rounded_rectangle([0, 0, w - 1, h - 1], radius=8, fill=(247, 246, 242, 236), outline=(192, 187, 177, 245), width=2)
        bx0, by0 = 16, 35
        half = bar_px // 2
        d.rectangle([bx0, by0, bx0 + half, by0 + 8], fill=(29, 35, 32, 255))
        d.rectangle([bx0 + half, by0, bx0 + bar_px, by0 + 8], fill=(247, 246, 242, 255), outline=(29, 35, 32, 255), width=2)
        d.text((bx0, 17), "0", font=self.f_micro, fill=(29, 35, 32, 255), anchor="lm")
        d.text((bx0 + bar_px, 17), end_lbl, font=self.f_micro, fill=(29, 35, 32, 255), anchor="rm")
        nx = bx0 + bar_px + 34
        d.polygon([(nx, 7), (nx - 8, 27), (nx, 22), (nx + 8, 27)], fill=(29, 35, 32, 255))
        d.text((nx, 42), "N", font=self.f_hwy, fill=(29, 35, 32, 255), anchor="mm")
        return card

    def _crop_basemap(self, cam: CameraView) -> np.ndarray:
        mx0, my0 = master_lonlat_to_px(cam.lon_min, cam.lat_max)
        mx1, my1 = master_lonlat_to_px(cam.lon_max, cam.lat_min)
        sx = cam.w_px / max(1e-6, mx1 - mx0)
        sy = cam.h_px / max(1e-6, my1 - my0)
        M = np.array([[sx, 0.0, -mx0 * sx], [0.0, sy, -my0 * sy]], dtype=np.float32)
        interp = cv2.INTER_AREA if sx < 0.85 else cv2.INTER_LANCZOS4
        return cv2.warpAffine(self.master_basemap, M, (cam.w_px, cam.h_px), flags=interp, borderMode=cv2.BORDER_REPLICATE)

    def _render_map_panel(
        self,
        cam: CameraView,
        year: float,
        scenario: str,
        time_sec: float,
        compact: bool = False,
    ) -> tuple[Image.Image, float, float]:
        no3_utm, nh3_utm, pub_val, wwtp_val = sample_fields(self.gpu, year, scenario)
        mitigated_active = (scenario == "B") and (year >= VID_MIT_YR)

        map_rgb = self._crop_basemap(cam)

        # WSEO drinking wells (subtle baseline dots)
        wx, wy = cam.arrays_to_px(self.well_lons, self.well_lats)
        in_w = (wx >= 4) & (wx <= cam.w_px - 4) & (wy >= 4) & (wy <= cam.h_px - 4)
        if np.any(in_w):
            ov = map_rgb.copy()
            r_px = 36 if not compact else 28
            for xw, yw in zip(wx[in_w], wy[in_w]):
                cv2.circle(ov, (int(round(float(xw) * 16)), int(round(float(yw) * 16))), r_px, COL_WELL_IDLE, -1, lineType=cv2.LINE_AA, shift=4)
            cv2.addWeighted(ov, 0.34, map_rgb, 0.66, 0.0, dst=map_rgb)

        # Background streamlines
        draw_animated_streamlines(map_rgb, self.streamlines, time_sec, cam)

        # Dual-species plumes (NO3 terracotta + NH3 amber-gold)
        composite_dual_plumes(map_rgb, self.gpu, no3_utm, nh3_utm, cam)

        # S. Hwy 89 Septic Corridor dashed outline (turns moss green when sewered in 2027)
        sep_pts = [cam.to_px(lo, la) for lo, la in SEPTIC_ZONE_POLY]
        sep_col = COL_MOSS if mitigated_active else COL_NO3_MCL_LINE
        draw_dashed_polygon(map_rgb, sep_pts, sep_col, thickness=2, dash_px=8.0, gap_px=6.0, alpha=0.82)

        # WWTP Lagoons footprint polygon (amber-gold active -> moss green upgraded in 2027)
        lag_px = np.array([[int(round(cam.to_px(lo, la)[0])), int(round(cam.to_px(lo, la)[1]))] for lo, la in WWTP_LAGOON_POLY], dtype=np.int32)
        lag_col = COL_MOSS if mitigated_active else COL_NH3_HIGH
        ov = map_rgb.copy()
        cv2.fillPoly(ov, [lag_px], lag_col, lineType=cv2.LINE_AA)
        cv2.addWeighted(ov, 0.32 if not mitigated_active else 0.22, map_rgb, 0.68 if not mitigated_active else 0.78, 0.0, dst=map_rgb)
        cv2.polylines(map_rgb, [lag_px], True, (255, 255, 255), 3, lineType=cv2.LINE_AA)
        cv2.polylines(map_rgb, [lag_px], True, lag_col, 2, lineType=cv2.LINE_AA)

        # Key monitoring well markers (Pub Place, Valley View, O Bar B, Old West Cabins, WWTP #5/#7, WGF #2)
        key_dots = [
            (-110.77593, 43.42017, COL_NO3_MCL if pub_val >= 10.0 else (COL_NO3_MID if pub_val >= 2.0 else COL_MOSS), 7 if not compact else 6),
            (-110.77600, 43.42380, COL_NO3_MID if not mitigated_active else COL_MOSS, 5),
            (-110.77750, 43.42150, COL_NO3_MID if not mitigated_active else COL_MOSS, 5),
            (-110.77950, 43.42200, COL_NO3_MID if not mitigated_active else COL_MOSS, 5),
            (-110.77840, 43.39780, COL_NH3_HIGH if wwtp_val >= 0.5 else COL_MOSS, 5),
            (-110.77580, 43.39770, COL_NH3_HIGH if wwtp_val >= 0.5 else COL_MOSS, 5),
            (-110.77520, 43.39680, COL_NH3_MID_LINE if wwtp_val >= 0.5 else COL_MOSS, 5),
        ]
        for lo, la, col_d, r_d in key_dots:
            dxp, dyp = cam.to_px(lo, la)
            if 4 <= dxp <= cam.w_px - 4 and 4 <= dyp <= cam.h_px - 4:
                cv2.circle(map_rgb, (int(round(dxp * 16)), int(round(dyp * 16))), (r_d + 2) * 16, (255, 255, 255), -1, lineType=cv2.LINE_AA, shift=4)
                cv2.circle(map_rgb, (int(round(dxp * 16)), int(round(dyp * 16))), r_d * 16, col_d, -1, lineType=cv2.LINE_AA, shift=4)

        pil_map = Image.fromarray(map_rgb, mode="RGB")
        md = ImageDraw.Draw(pil_map)
        f_lbl_big = self.f_sub if compact else self.f_major
        f_lbl_med = self.f_sub_sm if compact else self.f_sub

        def in_box(px_v: float, py_v: float, mx: float = 16.0, my: float = 16.0) -> bool:
            return mx <= px_v <= cam.w_px - mx and my <= py_v <= cam.h_px - my

        # Crisp phone-readable cartographic labels (zero overlaps!)
        # 1. Pub Place PWS + live value tag right of S. Hwy 89
        ppx, ppy = cam.to_px(-110.7740, 43.4202)
        if in_box(ppx, ppy):
            draw_halo_text(md, (ppx + 8, ppy - 12), "Pub Place", f_lbl_big, COL_INK, halo_w=5, anchor="lm")
            pv_txt = f"{pub_val:.1f} mg/L NO3" if pub_val >= 0.1 else "<0.1 mg/L (Clean)"
            pv_col = COL_NO3_MCL if pub_val >= 10.0 else (COL_NO3_MID if pub_val >= 2.0 else COL_MOSS)
            draw_halo_text(md, (ppx + 8, ppy + (14 if compact else 18)), pv_txt, f_lbl_med, pv_col, halo_w=4, anchor="lm")

        # 2. Valley View / 55 Septics label (top-right of cluster)
        if not compact:
            vvx, vvy = cam.to_px(-110.7740, 43.4256)
            if in_box(vvx, vvy):
                draw_halo_text(md, (vvx + 8, vvy), "Valley View · 55 Septics", self.f_sub, COL_INK_MUTED, halo_w=4, anchor="lm")
            # Hwy 89 shield
            hx, hy = cam.to_px(-110.7715, 43.4322)
            if in_box(hx, hy, 44, 24):
                md.rounded_rectangle([hx - 42, hy - 15, hx + 42, hy + 15], radius=5, fill=(252, 251, 248), outline=(140, 134, 123), width=2)
                md.text((hx, hy), "US-89", font=self.f_hwy, fill=(64, 62, 56), anchor="mm")

        # 3. Rafter J Ranch (Sewered — Clean!) west of Flat Creek
        if compact:
            rjx, rjy = cam.to_px(-110.7935, 43.4215)
            rjx = max(14.0, rjx)
            draw_halo_text(md, (rjx, rjy - 10), "Rafter J", f_lbl_med, COL_INK, halo_w=4, anchor="lm")
            draw_halo_text(md, (rjx, rjy + 14), "(Sewered)", self.f_sub_sm, COL_MOSS, halo_w=4, anchor="lm")
        else:
            rjx, rjy = cam.to_px(-110.7905, 43.4212)
            if in_box(rjx, rjy, 20, 20):
                draw_halo_text(md, (rjx, rjy - 10), "Rafter J", f_lbl_med, COL_INK, halo_w=4, anchor="rm")
                draw_halo_text(md, (rjx, rjy + 14), "(Sewered)", self.f_sub_sm, COL_MOSS, halo_w=4, anchor="rm")

        # 4. Jackson WWTP Lagoons + WGFD Wetlands label
        if compact:
            wx_l, wy_l = cam.to_px(-110.7855, 43.4028)
            wx_l = max(14.0, wx_l)
            draw_halo_text(md, (wx_l, wy_l - 11), "Jackson WWTP", f_lbl_big, COL_INK, halo_w=5, anchor="lm")
            w_sub = "Upgraded 2027" if mitigated_active else f"NH3 {wwtp_val:.1f} mg/L"
            w_scol = COL_MOSS if mitigated_active else COL_NH3_HIGH
            draw_halo_text(md, (wx_l, wy_l + 15), w_sub, f_lbl_med, w_scol, halo_w=4, anchor="lm")
        else:
            wx_l, wy_l = cam.to_px(-110.7838, 43.4002)
            if in_box(wx_l, wy_l, 20, 20):
                draw_halo_text(md, (wx_l - 8, wy_l - 12), "Jackson WWTP", f_lbl_big, COL_INK, halo_w=5, anchor="rm")
                w_sub = "Upgraded 2027" if mitigated_active else f"NH3 {wwtp_val:.1f} mg/L"
                w_scol = COL_MOSS if mitigated_active else COL_NH3_HIGH
                draw_halo_text(md, (wx_l - 8, wy_l + 18), w_sub, f_lbl_med, w_scol, halo_w=4, anchor="rm")

        if not compact:
            # Rotated Flat Creek & Snake River labels
            fx, fy = cam.to_px(-110.7878, 43.4100)
            if in_box(fx, fy, 40, 40):
                pil_map.paste(self.lbl_flat, (int(round(fx - self.lbl_flat.width / 2)), int(round(fy - self.lbl_flat.height / 2))), self.lbl_flat)
            sx, sy = cam.to_px(-110.7955, 43.3905)
            if in_box(sx, sy, 60, 30):
                pil_map.paste(self.lbl_snake, (int(round(sx - self.lbl_snake.width / 2)), int(round(sy - self.lbl_snake.height / 2))), self.lbl_snake)
            # Confluence marker (cleanly above-left of Snake/Flat Creek bend)
            cx, cy = cam.to_px(-110.7505, 43.3865)
            if in_box(cx, cy, 40, 24):
                draw_halo_text(md, (cx, cy), "Snake + Flat Ck", self.f_sub_sm, COL_RIVER, halo_w=4, anchor="rm")

        return pil_map, pub_val, wwtp_val

    def render_frame(self, frame_idx: int) -> np.ndarray:
        t_sec = frame_idx / FPS
        year, scenario = frame_to_year_and_scenario(frame_idx)
        cam = camera_for_time(t_sec)

        pil_map, pub_val, wwtp_val = self._render_map_panel(cam, year, scenario, t_sec, compact=False)

        canvas = Image.new("RGB", (CANVAS_W, CANVAS_H), COL_PAPER)
        canvas.paste(pil_map, (MAP_X0, MAP_Y0))
        draw = ImageDraw.Draw(canvas)

        # Header Title
        draw.text((PAD_X, 20), "South Park Nitrate & Ammonia", font=self.f_title, fill=COL_INK, anchor="la")

        # Map frame + Legend (top-left) + Scale Bar (bottom-left)
        draw.rectangle([MAP_X0, MAP_Y0, MAP_X1 - 1, MAP_Y1 - 1], outline=COL_BORDER_DARK, width=2)
        canvas.paste(self.legend_rgba, (MAP_X0 + 14, MAP_Y0 + 14), self.legend_rgba)
        sb = self._build_scalebar(cam)
        canvas.paste(sb, (MAP_X0 + 14, MAP_Y1 - sb.height - 14), sb)

        # Header Row 2 Left: Phase Pill + Live Pub Place NO3 KPI
        pill_txt, pill_col = get_phase_pill(year, scenario)
        pill_w = int(draw.textlength(pill_txt, font=self.f_pill)) + 28
        px0, py0, px1, py1 = PAD_X, 92, PAD_X + pill_w, 142
        draw.rounded_rectangle([px0, py0, px1, py1], radius=8, fill=pill_col)
        draw.text(((px0 + px1) / 2, (py0 + py1) / 2), pill_txt, font=self.f_pill, fill=(255, 255, 255), anchor="mm")

        kx = px1 + 20
        val_str = f"{pub_val:.1f}" if pub_val >= 0.1 else "<0.1"
        val_col = COL_NO3_MCL if pub_val >= 10.0 else (COL_NO3_MID if pub_val >= 2.0 else COL_MOSS)
        draw.text((kx, 117), val_str, font=self.f_kpi_num, fill=val_col, anchor="lm")
        vw = int(draw.textlength(val_str, font=self.f_kpi_num))
        draw.text((kx + vw + 8, 118), "mg/L Pub Place", font=self.f_kpi_lbl, fill=COL_INK_MUTED, anchor="lm")

        # Header Right: Bold YEAR Card
        kpi_x0, kpi_y0, kpi_x1, kpi_y1 = 790, 18, CANVAS_W - PAD_X, 152
        draw.rounded_rectangle([kpi_x0, kpi_y0, kpi_x1, kpi_y1], radius=12, fill=COL_CARD, outline=COL_BORDER_DARK, width=2)
        cx_yr = 0.5 * (kpi_x0 + kpi_x1)
        yr_str, yr_sub, yr_col, yr_sub_col = format_year_kpi(year, scenario)
        draw.text((cx_yr, kpi_y0 + 52), yr_str, font=self.f_year_big, fill=yr_col, anchor="mm")
        draw.text((cx_yr, kpi_y0 + 109), yr_sub, font=self.f_year_sub, fill=yr_sub_col, anchor="mm")

        # Footer: Clean Bold Calendar Timeline ONLY (zero clutter/sources!)
        bx0, bx1 = 56, CANVAS_W - 56
        by = 1268
        bar_w = bx1 - bx0

        x_today = bx0 + year_to_bar_u(VID_TODAY_YR) * bar_w
        x_now = bx0 + year_to_bar_u(year) * bar_w

        # Historical septic+WWTP era track (1995-2026)
        draw.rounded_rectangle([bx0, by - 9, int(round(x_today)), by + 9], radius=5, fill=(244, 224, 214), outline=(196, 132, 104), width=2)
        draw.text((bx0, by - 32), "Septics + unlined WWTP (1995–2026)", font=self.f_bar_hdr, fill=COL_NO3_MCL, anchor="lm")

        # Mitigated recovery track (2027-2036)
        draw.rounded_rectangle([int(round(x_today)), by - 8, bx1, by + 8], radius=5, fill=(220, 236, 224), outline=(120, 162, 132), width=2)
        draw.text((bx1, by - 32), "2027 Fix → 2036", font=self.f_bar_hdr, fill=COL_MOSS, anchor="rm")

        # Progress fill
        if x_now > bx0 + 2:
            x1 = min(x_now, x_today)
            draw.rounded_rectangle([bx0, by - 4, int(round(x1)), by + 4], radius=3, fill=COL_NO3_MID)
            if x_now > x_today:
                draw.rounded_rectangle([int(round(x_today)), by - 4, int(round(x_now)), by + 4], radius=3, fill=COL_MOSS)

        # TODAY marker + badge
        draw.line([(x_today, by - 16), (x_today, by + 16)], fill=COL_NO3_MCL, width=4)
        tb_w = int(draw.textlength("TODAY", font=self.f_bar_hdr)) + 24
        tb_x0 = int(round(x_today - tb_w / 2))
        tb_y0, tb_y1 = by - 56, by - 22
        draw.rounded_rectangle([tb_x0, tb_y0, tb_x0 + tb_w, tb_y1], radius=6, fill=COL_NO3_MCL)
        draw.polygon([(x_today, by - 14), (x_today - 7, tb_y1), (x_today + 7, tb_y1)], fill=COL_NO3_MCL)
        draw.text((x_today, 0.5 * (tb_y0 + tb_y1)), "TODAY", font=self.f_bar_hdr, fill=(255, 255, 255), anchor="mm")

        # 4-digit year ticks (collision-free)
        ticks = [
            (1995.0, "1995", "2.5 mg/L", "la", 0.0, COL_NO3_MID),
            (2014.0, "2014", "6.9 mg/L", "ma", 0.0, COL_NO3_MID),
            (VID_TODAY_YR, "2026", "TODAY", "ma", 0.0, COL_NO3_MCL),
            (VID_END_YR, "2036", "Mitigated", "ra", 0.0, COL_MOSS),
        ]
        for t_yr, yr_lbl, sub_lbl, anc, xn, acc in ticks:
            tx = bx0 + year_to_bar_u(t_yr) * bar_w
            is_td = abs(t_yr - VID_TODAY_YR) < 0.05
            reached = year >= t_yr - 0.05
            if not is_td:
                draw.line([(tx, by - 11), (tx, by + 11)], fill=acc if reached else (155, 150, 140), width=3 if reached else 2)
            draw.text((tx + xn, by + 20), yr_lbl, font=self.f_tick_yr, fill=COL_NO3_MCL if is_td else (COL_INK if reached else COL_INK_MUTED), anchor=anc)
            draw.text((tx + xn, by + 51), sub_lbl, font=self.f_tick_sub, fill=COL_NO3_MCL if is_td else (COL_INK_MUTED if reached else COL_INK_LIGHT), anchor=anc)

        # Playhead knob
        r_ph = 11
        draw.ellipse([x_now - r_ph - 3, by - r_ph - 3, x_now + r_ph + 3, by + r_ph + 3], fill=COL_PAPER)
        draw.ellipse([x_now - r_ph, by - r_ph, x_now + r_ph, by + r_ph], fill=pill_col)
        draw.ellipse([x_now - 4.0, by - 4.0, x_now + 4.0, by + 4.0], fill=COL_CARD)

        return np.array(canvas, dtype=np.uint8)

    def render_2036_ab_poster(self) -> np.ndarray:
        """Render crisp 1080x1350 side-by-side 2036 Baseline (Scen A) vs Mitigated (Scen B) poster."""
        canvas = Image.new("RGB", (CANVAS_W, CANVAS_H), COL_PAPER)
        draw = ImageDraw.Draw(canvas)

        # Header
        draw.text((PAD_X, 20), "South Park Nitrogen: 2036 Outlook", font=self.f_title_sm, fill=COL_INK, anchor="la")

        # Right-side 2036 badge
        kpi_x0, kpi_y0, kpi_x1, kpi_y1 = 830, 18, CANVAS_W - PAD_X, 134
        draw.rounded_rectangle([kpi_x0, kpi_y0, kpi_x1, kpi_y1], radius=12, fill=COL_CARD, outline=COL_BORDER_DARK, width=2)
        cx_yr = 0.5 * (kpi_x0 + kpi_x1)
        draw.text((cx_yr, kpi_y0 + 44), "2036", font=ImageFont.truetype(FONT_SANS_BOLD, 60), fill=COL_INK, anchor="mm")
        draw.text((cx_yr, kpi_y0 + 94), "A/B COMPARE", font=ImageFont.truetype(FONT_SANS_BOLD, 20), fill=COL_INK_MUTED, anchor="mm")

        # Subtitle row
        rec = self.gpu["meta"]["model_info"]["scenario_b_recovery"]
        draw.text((PAD_X, 82), "Status Quo vs. 2027 Sewer + WWTP Upgrade", font=self.f_kpi_lbl, fill=COL_INK_MUTED, anchor="la")

        # Two side-by-side tall map panels
        gap = 16
        pw = (MAP_W - gap) // 2  # 508 px each
        ph = 900
        py0 = 196
        lx0 = MAP_X0
        rx0 = MAP_X0 + pw + gap

        cam_ab = CameraView.from_center(-110.7765, 43.4070, 0.0620, w_px=pw, h_px=ph)
        pil_a, pub_a, wwtp_a = self._render_map_panel(cam_ab, VID_END_YR, "A", 14.0, compact=True)
        pil_b, pub_b, wwtp_b = self._render_map_panel(cam_ab, VID_END_YR, "B", 23.0, compact=True)

        # Column headers right above each map
        draw.rounded_rectangle([lx0, 138, lx0 + pw, 188], radius=8, fill=COL_NO3_MCL)
        draw.text((lx0 + pw / 2, 163), "A · STATUS QUO (NO FIX)", font=self.f_pill, fill=(255, 255, 255), anchor="mm")

        draw.rounded_rectangle([rx0, 138, rx0 + pw, 188], radius=8, fill=COL_MOSS)
        draw.text((rx0 + pw / 2, 163), "B · SEWER + WWTP FIX (2027)", font=self.f_pill, fill=(255, 255, 255), anchor="mm")

        canvas.paste(pil_a, (lx0, py0))
        canvas.paste(pil_b, (rx0, py0))
        draw.rectangle([lx0, py0, lx0 + pw - 1, py0 + ph - 1], outline=COL_BORDER_DARK, width=2)
        draw.rectangle([rx0, py0, rx0 + pw - 1, py0 + ph - 1], outline=COL_BORDER_DARK, width=2)

        # Panel KPI stat cards right below each map (y=1106..1210)
        q36 = self.gpu["meta"]["quarterly_summary"][-1]
        cy0, cy1 = py0 + ph + 10, py0 + ph + 114
        # Left card (Scen A)
        draw.rounded_rectangle([lx0, cy0, lx0 + pw, cy1], radius=10, fill=COL_CARD, outline=COL_BORDER_DARK, width=2)
        draw.text((lx0 + 18, cy0 + 28), f"Pub Place: {pub_a:.1f} mg/L NO3", font=self.f_pill, fill=COL_NO3_MCL, anchor="lm")
        draw.text((lx0 + 18, cy0 + 62), f"WWTP Peak: {wwtp_a:.1f} mg/L NH3", font=self.f_pill_sm, fill=COL_NH3_HIGH, anchor="lm")
        draw.text((lx0 + 18, cy0 + 90), f"Plume >2 mg/L: {q36['no3_gt2_km2_a']:.2f} km² · NH3: {q36['nh3_gt05_km2_a']:.2f} km²", font=self.f_sub_sm, fill=COL_INK_MUTED, anchor="lm")

        # Right card (Scen B)
        draw.rounded_rectangle([rx0, cy0, rx0 + pw, cy1], radius=10, fill=COL_CARD, outline=COL_MOSS, width=2)
        p_b_str = f"{pub_b:.1f} mg/L NO3" if pub_b >= 0.1 else "<0.1 mg/L (Clean)"
        draw.text((rx0 + 18, cy0 + 28), f"Pub Place: {p_b_str}", font=self.f_pill, fill=COL_MOSS, anchor="lm")
        draw.text((rx0 + 18, cy0 + 62), f"WWTP Peak: {wwtp_b:.2f} mg/L (<0.5 in {int(rec['wwtp_wgf_below_050mgl_nh3_year'])})", font=self.f_pill_sm, fill=COL_MOSS, anchor="lm")
        red_pct = 100.0 * (1.0 - q36["no3_gt2_km2_b"] / max(q36["no3_gt2_km2_a"], 1e-6))
        draw.text((rx0 + 18, cy0 + 90), f"Plume >2 mg/L: {q36['no3_gt2_km2_b']:.2f} km² (-{red_pct:.0f}%) · NH3: {q36['nh3_gt05_km2_b']:.2f} km²", font=self.f_sub_sm, fill=COL_INK_MUTED, anchor="lm")

        # Clean compact horizontal dual-color legend bar (y=1226..1326)
        ly0, ly1 = cy1 + 16, CANVAS_H - 22
        draw.rounded_rectangle([MAP_X0, ly0, MAP_X1, ly1], radius=10, fill=COL_CARD, outline=COL_BORDER_DARK, width=2)
        items = [
            (COL_NO3_MCL, COL_NO3_MCL_LINE, ">10 NO3 (MCL)", 236),
            (COL_NO3_MID, COL_NO3_MID_LINE, "5–10 NO3", 184),
            (COL_NO3_LOW, COL_NO3_LOW_LINE, "2–5 NO3", 176),
            (COL_NH3_HIGH, COL_NH3_HIGH_LINE, ">2.0 NH3", 186),
            (COL_NH3_MID, COL_NH3_MID_LINE, "0.5–2.0 NH3", 210),
        ]
        ym_l = 0.5 * (ly0 + ly1)
        cur_x = MAP_X0 + 24
        for fc, lc, lbl, col_w in items:
            draw.rounded_rectangle([cur_x, ym_l - 12, cur_x + 28, ym_l + 12], radius=4, fill=fc, outline=lc, width=2)
            draw.text((cur_x + 36, ym_l), lbl, font=self.f_sub_sm, fill=COL_INK, anchor="lm")
            cur_x += col_w

        return np.array(canvas, dtype=np.uint8)


def encode_gif_from_mp4(mp4_path: Path, gif_path: Path, palette_path: Path) -> tuple[int, int, int]:
    """Encode 2-pass palette GIF from MP4; auto-tune to stay <= 10.0 MB."""
    configs = [
        (600, 8, 64, "none"),
        (560, 8, 48, "none"),
        (540, 6, 64, "none"),
        (500, 6, 48, "none"),
    ]
    for width, fps, max_colors, dither in configs:
        vf_pal = f"fps={fps},scale={width}:-1:flags=lanczos,palettegen=max_colors={max_colors}:stats_mode=diff"
        subprocess.run([FFMPEG_BIN, "-y", "-v", "warning", "-i", str(mp4_path), "-vf", vf_pal, "-frames:v", "1", "-update", "1", str(palette_path)], check=True)
        lavfi = f"fps={fps},scale={width}:-1:flags=lanczos[x];[x][1:v]paletteuse=dither={dither}:diff_mode=rectangle"
        subprocess.run([FFMPEG_BIN, "-y", "-v", "warning", "-i", str(mp4_path), "-i", str(palette_path), "-lavfi", lavfi, "-loop", "0", str(gif_path)], check=True)
        size_mb = gif_path.stat().st_size / (1024 * 1024)
        gif_h = int(round(width * CANVAS_H / CANVAS_W))
        print(f"  GIF pass ({width}x{gif_h}px, {fps}fps, {max_colors} colors): {size_mb:.2f} MB", flush=True)
        if size_mb <= 9.6:
            return width, gif_h, fps
    return configs[-1][0], int(round(configs[-1][0] * CANVAS_H / CANVAS_W)), configs[-1][1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Render Model 2 South Park N phone-first video & posters")
    parser.add_argument("--qa-only", action="store_true", help="Render only the 2026 & 2036 A/B posters for visual inspection")
    args = parser.parse_args()

    t0 = time.perf_counter()
    MEDIA_DIR.mkdir(parents=True, exist_ok=True)

    print("1/4 Loading GPU South Park N grids & WSEO wells...", flush=True)
    gpu = load_gpu_n_data()
    w_lons, w_lats = load_wseo_wells()

    print(f"2/4 Building {MASTER_W}x{MASTER_H} 10m DEM South Park master basemap + streamlines...", flush=True)
    ff = FlowField(json.loads(FLOW_META_PATH.read_text(encoding="utf-8")), FLOW_BIN_PATH.read_bytes())
    basemap = build_master_basemap(ff)
    streamlines = build_streamlines(ff)

    renderer = SouthParkRenderer(basemap, streamlines, gpu, w_lons, w_lats)

    # Render posters
    poster_2026_fidx = 408  # 13.6 s -> crisp 2026 TODAY hold
    f_2026 = renderer.render_frame(poster_2026_fidx)
    Image.fromarray(f_2026, mode="RGB").save(OUT_POSTER_2026, optimize=True)
    print(f"    Saved {OUT_POSTER_2026} ({OUT_POSTER_2026.stat().st_size / 1024:.1f} KB)", flush=True)

    f_ab = renderer.render_2036_ab_poster()
    Image.fromarray(f_ab, mode="RGB").save(OUT_POSTER_AB, optimize=True)
    print(f"    Saved {OUT_POSTER_AB} ({OUT_POSTER_AB.stat().st_size / 1024:.1f} KB)", flush=True)

    if args.qa_only:
        print(f"QA-only posters done in {time.perf_counter() - t0:.1f}s!", flush=True)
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
    t_ren = time.perf_counter()
    for fidx in range(NUM_FRAMES):
        frame_rgb = renderer.render_frame(fidx)
        proc.stdin.write(frame_rgb.tobytes())
        if (fidx + 1) % 120 == 0 or fidx == NUM_FRAMES - 1:
            print(f"    Rendered {fidx + 1}/{NUM_FRAMES} frames ({time.perf_counter() - t_ren:.1f}s)", flush=True)
    proc.stdin.close()
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg h264_nvenc failed with exit code {ret}")
    mp4_mb = OUT_MP4.stat().st_size / (1024 * 1024)
    print(f"    Saved {OUT_MP4} ({mp4_mb:.2f} MB in {time.perf_counter() - t_ren:.1f}s)", flush=True)

    print(f"4/4 Encoding optimized 2-pass palette GIF -> {OUT_GIF.name}...", flush=True)
    pal_path = CACHE_DIR / "mf6" / "gpu" / "palette_south_park_n.png"
    encode_gif_from_mp4(OUT_MP4, OUT_GIF, pal_path)
    if pal_path.exists():
        pal_path.unlink()
    gif_mb = OUT_GIF.stat().st_size / (1024 * 1024)
    print(f"    Saved {OUT_GIF} ({gif_mb:.2f} MB) | Total wall time = {time.perf_counter() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
