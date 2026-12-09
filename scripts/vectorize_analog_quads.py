#!/usr/bin/env python3
"""CV vectorization of USGS NGMDB 1:24,000 scanned analog geologic maps (mvCache24K)
for the gaps outside digital 1:24k/62.5k coverage in /srv/work/powjh-water-map.

Pipeline:
  1. Fetch & disk-cache z14 NGMDB mvCache24K tiles covering study BBOX
     [-111.06, 43.25, -110.50, 43.68] in /hd2/cache/powjh-water-map/cv_tiles/z14/.
  2. Partition study BBOX along exact 7.5' (0.125 deg) USGS quadrangle boundaries,
     skip cells >98% covered by data/geology_detailed.geojson, and apply a
     Monochrome Gate (pct_colored < 0.25 or mean_sat < 22) to skip uncolored/blank
     topo sheets (e.g. Turquoise Lake, Pine Creek, Mount Bannon).
  3. Per active colored quad, stitch an exact EPSG:3857 z14 mosaic, remove black
     ink/text/contacts, brown/sepia contours & stipples, and thin cyan/blue streams
     (protecting broad blue Paleozoic limestone & dark brown/slate bedrock units),
     inpaint + median/bilateral smooth, cluster with MiniBatchKMeans (k=28) in
     chroma-weighted CIE Lab [0.55*L, 1.35*a, 1.35*b], hierarchically merge cluster
     centers (< 6.8), and remove speckle components (< 120 px) with EDT hole-fill.
  4. Vectorize with rasterio.features.shapes, reproject EPSG:3857 -> EPSG:4326,
     make_valid, simplify (0.000045 deg, preserve_topology=True), drop slivers
     (< 2e-8 deg^2), and clip strictly to (quad_box ∩ BBOX) - detailed_union.
  5. Identify geologic units via 3 signals:
       A) Seam adjacency with data/geology_detailed.geojson (LMS / I-2031)
       B) Spatial overlap with data/geology_surficial_100k.geojson,
          data/geology_bedrock.geojson, and data/landslides.geojson
       C) Color-family guard + harmonized Tufte earth-tone palette matching
          data/geology_legend.json (preserving scan_color_hex).
  6. Write compact 5-decimal GeoJSON to data/geology_analog_vectorized.geojson and
     render 3 side-by-side visual QA PNGs to /hd2/cache/powjh-water-map/cv_qa/.

Run with ~/.venv/bin/python:
  ~/.venv/bin/python /srv/work/powjh-water-map/scripts/vectorize_analog_quads.py
"""

from __future__ import annotations

import argparse
import concurrent.futures
import io
import json
import math
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFont
from pyproj import Transformer
from rasterio.features import rasterize, shapes
from rasterio.transform import Affine
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.ndimage import distance_transform_edt
from shapely import STRtree, set_precision
from shapely import transform as shapely_vec_transform
from shapely.geometry import Polygon, box, mapping, shape
from shapely.ops import unary_union
from shapely.validation import make_valid
from sklearn.cluster import MiniBatchKMeans

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------

ROOT_DIR = Path("/srv/work/powjh-water-map")
DATA_DIR = ROOT_DIR / "data"
OUTPUT_GEOJSON = DATA_DIR / "geology_analog_vectorized.geojson"
TILE_CACHE_DIR = Path("/hd2/cache/powjh-water-map/cv_tiles/z14")
QA_DIR = Path("/hd2/cache/powjh-water-map/cv_qa")

BBOX = (-111.06, 43.25, -110.50, 43.68)
BBOX_POLY = box(*BBOX)

ZOOM = 14
TILE_SIZE = 256
ORIGIN_SHIFT = math.pi * 6378137.0  # 20037508.342789244
Z14_RES = (2.0 * ORIGIN_SHIFT) / (TILE_SIZE * (2 ** ZOOM))

TILE_URL_TMPL = (
    "https://ngmdb.usgs.gov/imagery/rest/services/mvCaches/"
    "mvCache24K/ImageServer/tile/14/{y}/{x}"
)
CHROME_UA = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)

COORD_DECIMALS = 5
SIMPLIFY_TOL_DEG = 0.000045
MIN_SLIVER_AREA_DEG2 = 2e-8
SPECKLE_MIN_PX = 120
KMEANS_CLUSTERS = 28
CLUSTER_MERGE_DIST = 6.8

# Quad grid boundaries inside study BBOX
LON_EDGES = [-111.06, -111.00, -110.875, -110.75, -110.625, -110.50]
LAT_EDGES = [43.25, 43.375, 43.50, 43.625, 43.68]

# Metadata keyed by (lon_idx, lat_idx) where lon_idx in 0..4, lat_idx in 0..3
QUAD_CATALOG: dict[tuple[int, int], dict[str, str]] = {
    # Row 0: 43.250 .. 43.375
    (0, 0): {"quad_id": "Pine Creek / Palisades Peak", "citation": "USGS 7.5' Pine Creek / Palisades Peak"},
    (1, 0): {"quad_id": "GQ-1081 Observation Peak", "citation": "GQ-1081 Observation Peak, Albee 1973"},
    (2, 0): {"quad_id": "GQ-705 Munger Mountain", "citation": "GQ-705 Munger Mountain, Albee 1968"},
    (3, 0): {"quad_id": "GQ-1160 Camp Davis", "citation": "GQ-1160 Camp Davis, Schroeder 1974"},
    (4, 0): {"quad_id": "GQ-1300 Bull Creek", "citation": "GQ-1300 Bull Creek, Schroeder 1976"},
    # Row 1: 43.375 .. 43.500
    (0, 1): {"quad_id": "Victor SE / Palisades", "citation": "Victor SE / Palisades 7.5' (USGS mvCache24K)"},
    (1, 1): {"quad_id": "GQ-793 Teton Pass", "citation": "GQ-793 Teton Pass, Schroeder 1969"},
    (2, 1): {"quad_id": "LMS-9 Jackson", "citation": "WSGS LMS-9 Jackson"},
    (3, 1): {"quad_id": "LMS-1 Cache Creek", "citation": "WSGS LMS-1 Cache Creek"},
    (4, 1): {"quad_id": "Turquoise Lake", "citation": "Turquoise Lake 7.5' (monochrome)"},
    # Row 2: 43.500 .. 43.625
    (0, 2): {"quad_id": "Victor NE", "citation": "Victor NE 7.5'"},
    (1, 2): {"quad_id": "GQ-980 Rendezvous Peak", "citation": "GQ-980 Rendezvous Peak, Schroeder 1972"},
    (2, 2): {"quad_id": "LMS-2 Teton Village", "citation": "WSGS LMS-2 Teton Village"},
    (3, 2): {"quad_id": "LMS-4 Gros Ventre Jct", "citation": "WSGS LMS-4 Gros Ventre Jct"},
    (4, 2): {"quad_id": "LMS-6 Blue Miner Lake", "citation": "WSGS LMS-6 Blue Miner Lake"},
    # Row 3: 43.625 .. 43.680
    (0, 3): {"quad_id": "Driggs SE", "citation": "Driggs SE 7.5'"},
    (1, 3): {"quad_id": "Mount Bannon / Grand Teton W", "citation": "Mount Bannon 7.5' (monochrome)"},
    (2, 3): {"quad_id": "Grand Teton / LMS-3 Moose W", "citation": "USGS I-2031 / LMS-3"},
    (3, 3): {"quad_id": "LMS-3 Moose", "citation": "WSGS LMS-3 Moose"},
    (4, 3): {"quad_id": "LMS-7 Shadow Mountain", "citation": "WSGS LMS-7 Shadow Mountain"},
}

TO_3857 = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
TO_4326 = Transformer.from_crs("EPSG:3857", "EPSG:4326", always_xy=True)

_THREAD_LOCAL = threading.local()


def _get_session() -> requests.Session:
    sess = getattr(_THREAD_LOCAL, "session", None)
    if sess is None:
        sess = requests.Session()
        sess.headers.update(
            {
                "User-Agent": CHROME_UA,
                "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
                "Referer": "https://ngmdb.usgs.gov/mapview/",
            }
        )
        _THREAD_LOCAL.session = sess
    return sess


# ---------------------------------------------------------------------------
# Stage 1: Tile Math, Fetching & Caching
# ---------------------------------------------------------------------------

def lonlat_to_tile(lon: float, lat: float, z: int = ZOOM) -> tuple[int, int]:
    n = 2 ** z
    x = int((lon + 180.0) / 360.0 * n)
    lat_r = math.radians(lat)
    y = int((1.0 - math.asinh(math.tan(lat_r)) / math.pi) / 2.0 * n)
    return x, y


def tile_cache_path(tx: int, ty: int) -> Path:
    return TILE_CACHE_DIR / f"14_{ty}_{tx}.tile"


def _make_transparent_tile_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGBA", (TILE_SIZE, TILE_SIZE), (0, 0, 0, 0)).save(buf, format="PNG")
    return buf.getvalue()


_TRANSPARENT_TILE_BYTES = _make_transparent_tile_bytes()


def fetch_one_tile(tx: int, ty: int) -> tuple[int, int, str]:
    path = tile_cache_path(tx, ty)
    if path.exists() and path.stat().st_size > 0:
        return tx, ty, "cached"

    url = TILE_URL_TMPL.format(x=tx, y=ty)
    sess = _get_session()
    last_err = None
    for attempt in range(4):
        try:
            resp = sess.get(url, timeout=25)
            if resp.status_code == 200:
                data = resp.content
                # Validate image decodes cleanly
                with Image.open(io.BytesIO(data)) as im:
                    im.verify()
                tmp = path.with_suffix(".tmp")
                tmp.write_bytes(data)
                tmp.replace(path)
                return tx, ty, "fetched"
            if resp.status_code == 404:
                tmp = path.with_suffix(".tmp")
                tmp.write_bytes(_TRANSPARENT_TILE_BYTES)
                tmp.replace(path)
                return tx, ty, "404_empty"
            last_err = f"HTTP {resp.status_code}"
        except Exception as exc:
            last_err = str(exc)
        time.sleep(0.5 * (attempt + 1))

    raise RuntimeError(f"Failed to fetch tile z14/{ty}/{tx} ({url}): {last_err}")


def fetch_all_bbox_tiles(bbox: tuple[float, float, float, float] = BBOX, workers: int = 6) -> None:
    TILE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    x0, y1 = lonlat_to_tile(bbox[0], bbox[1], ZOOM)
    x1, y0 = lonlat_to_tile(bbox[2], bbox[3], ZOOM)
    coords = [(tx, ty) for ty in range(y0, y1 + 1) for tx in range(x0, x1 + 1)]
    missing = [(tx, ty) for tx, ty in coords if not tile_cache_path(tx, ty).exists()]
    print(f"[tiles] z14 bbox x={x0}..{x1}, y={y0}..{y1}: {len(coords)} total, {len(missing)} to fetch")
    if not missing:
        return

    counts = Counter()
    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(fetch_one_tile, tx, ty) for tx, ty in missing]
        for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            _, _, status = fut.result()
            counts[status] += 1
            if idx % 100 == 0 or idx == len(missing):
                print(
                    f"  [tiles] {idx}/{len(missing)} ({time.time() - t0:.1f}s) "
                    f"fetched={counts['fetched']} 404={counts['404_empty']}"
                )


def stitch_quad_rgba(
    cell_bounds: tuple[float, float, float, float],
) -> tuple[np.ndarray, Affine, tuple[int, int, int, int]]:
    """Stitch exact EPSG:3857 z14 RGBA mosaic covering cell_bounds (lon0, lat0, lon1, lat1)."""
    lon0, lat0, lon1, lat1 = cell_bounds
    mx0, my0 = TO_3857.transform(lon0, lat0)
    mx1, my1 = TO_3857.transform(lon1, lat1)

    px0 = int(math.floor((mx0 + ORIGIN_SHIFT) / Z14_RES))
    px1 = int(math.ceil((mx1 + ORIGIN_SHIFT) / Z14_RES))
    py0 = int(math.floor((ORIGIN_SHIFT - my1) / Z14_RES))
    py1 = int(math.ceil((ORIGIN_SHIFT - my0) / Z14_RES))

    w = px1 - px0
    h = py1 - py0
    canvas = np.zeros((h, w, 4), dtype=np.uint8)

    tx0 = px0 // TILE_SIZE
    tx1 = (px1 - 1) // TILE_SIZE
    ty0 = py0 // TILE_SIZE
    ty1 = (py1 - 1) // TILE_SIZE

    for ty in range(ty0, ty1 + 1):
        for tx in range(tx0, tx1 + 1):
            p = tile_cache_path(tx, ty)
            if not p.exists():
                fetch_one_tile(tx, ty)
            with Image.open(p) as im:
                arr = np.asarray(im.convert("RGBA"), dtype=np.uint8)
            # Tile global pixel rect
            gx0, gy0 = tx * TILE_SIZE, ty * TILE_SIZE
            gx1, gy1 = gx0 + TILE_SIZE, gy0 + TILE_SIZE
            # Intersection with canvas global pixel rect
            ix0, iy0 = max(px0, gx0), max(py0, gy0)
            ix1, iy1 = min(px1, gx1), min(py1, gy1)
            if ix1 <= ix0 or iy1 <= iy0:
                continue
            canvas[iy0 - py0 : iy1 - py0, ix0 - px0 : ix1 - px0] = arr[
                iy0 - gy0 : iy1 - gy0, ix0 - gx0 : ix1 - gx0
            ]

    transform = Affine(
        Z14_RES,
        0.0,
        -ORIGIN_SHIFT + px0 * Z14_RES,
        0.0,
        -Z14_RES,
        ORIGIN_SHIFT - py0 * Z14_RES,
    )
    return canvas, transform, (px0, py0, px1, py1)


# ---------------------------------------------------------------------------
# Stage 2 & 3: Ink Removal, Color Clustering & Morphological Cleanup
# ---------------------------------------------------------------------------

def geom_to_3857(g):
    return shapely_vec_transform(
        g, lambda coords: np.column_stack(TO_3857.transform(coords[:, 0], coords[:, 1]))
    )


def geom_to_4326(g):
    return shapely_vec_transform(
        g, lambda coords: np.column_stack(TO_4326.transform(coords[:, 0], coords[:, 1]))
    )


def check_monochrome_gate(
    rgba: np.ndarray,
    uncovered_geom_wgs84,
    transform: Affine,
) -> tuple[bool, bool, float, float, float, int]:
    """Return (is_blank, passes_color_gate, pct_colored, mean_sat, chroma_p90, valid_uncov_px)."""
    h, w = rgba.shape[:2]
    alpha_valid = rgba[:, :, 3] > 128
    uncov_3857 = geom_to_3857(uncovered_geom_wgs84)
    uncov_mask = rasterize(
        [(uncov_3857, 1)],
        out_shape=(h, w),
        transform=transform,
        fill=0,
        dtype=np.uint8,
    ) > 0
    n_uncov = int(uncov_mask.sum())
    valid_uncov = alpha_valid & uncov_mask
    n_valid = int(valid_uncov.sum())
    if n_uncov == 0 or n_valid < 2000 or (n_valid / n_uncov) < 0.05:
        return True, False, 0.0, 0.0, 0.0, n_valid

    hsv = cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_RGB2HSV)
    s_vals = hsv[:, :, 1][valid_uncov]
    v_vals = hsv[:, :, 2][valid_uncov]
    pct_colored = float(np.mean((s_vals >= 28) & (v_vals >= 50)))
    pct_strong_sat = float(np.mean((s_vals >= 40) & (v_vals >= 50)))
    mean_sat = float(np.mean(s_vals))

    lab = cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_RGB2LAB).astype(np.float32)
    chroma = np.hypot(lab[:, :, 1][valid_uncov] - 128.0, lab[:, :, 2][valid_uncov] - 128.0)
    chroma_p90 = float(np.percentile(chroma, 90))

    # Reject grayscale AND sepia-paper monochrome topo sheets (e.g. Mount Bannon: pct_strong_sat=0.03, chroma_p90=12.2)
    passes = (
        (pct_colored >= 0.25)
        and (mean_sat >= 22.0)
        and (pct_strong_sat >= 0.10)
        and (chroma_p90 >= 16.0)
    )
    return False, passes, pct_colored, mean_sat, chroma_p90, n_valid


def clean_and_segment_quad(
    rgba: np.ndarray,
    uncovered_geom_wgs84,
    transform: Affine,
    covered_frac: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[int, tuple[int, int, int]]]:
    """Perform ink/contour removal, weighted-Lab KMeans, hierarchical merge, and speckle cleanup.

    Returns:
      clean_rgb: (H, W, 3) uint8 smoothed/inpainted scan RGB
      label_map: (H, W) int32 merged cluster IDs (0 = invalid, 1..K = clusters)
      seg_rgb:   (H, W, 3) uint8 segmented fill visualization using median scan RGB per cluster
      cluster_rgb: {cluster_id: (R, G, B)}
    """
    h, w = rgba.shape[:2]
    rgb = rgba[:, :, :3].copy()
    valid_mask = rgba[:, :, 3] > 128

    # Convert to OpenCV CIE Lab (0..255) and HSV (H:0..179, S:0..255, V:0..255)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    L = lab[:, :, 0]
    H, S = hsv[:, :, 0], hsv[:, :, 1]

    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    k13 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))

    # (a) Dark black/charcoal contacts, text labels, faults, hachures, grid ticks (L < 118)
    # Protect broad solid dark-brown / dark-slate geologic polygons (e.g. Camp Davis dark brown,
    # Rendezvous Peak dark slate) using morphological opening so broad units are NOT erased,
    # while still catching ultra-dark black text/contacts (L < 58) even inside dark polygons!
    dark_raw = (L < 118) & valid_mask
    broad_dark_seed = ((L < 118) & (L >= 58) & valid_mask).astype(np.uint8)
    broad_dark = cv2.morphologyEx(broad_dark_seed, cv2.MORPH_OPEN, k13)
    broad_dark_prot = cv2.dilate(broad_dark, k3) > 0
    thin_dark = (dark_raw & (~broad_dark_prot)) | ((L < 58) & valid_mask)

    # (b) Local dark linear strokes (brown/sepia topo contour lines & stipples):
    # Use morphological BLACKHAT (closing(L) - L > 18) which isolates dark linear strokes/dots
    # surrounded by lighter fill WITHOUT shifting clean step edges at geologic contacts!
    blackhat = cv2.morphologyEx(L, cv2.MORPH_BLACKHAT, k9)
    contour_dark = (blackhat > 18) & valid_mask

    # Also catch slightly fainter dark-on-light strokes right next to high-contrast lines
    # where local max - L > 22 AND not part of a broad dark unit
    dilated_L = cv2.dilate(L, k9)
    local_drop = ((dilated_L.astype(np.int16) - L.astype(np.int16)) > 22) & valid_mask
    # Restrict local_drop to thin features (not broad dark interior) via opening check
    local_drop_broad = cv2.morphologyEx(local_drop.astype(np.uint8), cv2.MORPH_OPEN, k9) > 0
    local_thin = local_drop & (~local_drop_broad) & (~broad_dark_prot)

    # (c) Thin cyan/blue hydrography lines (H in 85..132, S > 70)
    # Protect broad blue Paleozoic limestone units (Madison Mm, Bighorn Ob, Wells, etc.)!
    blue_raw = (H >= 85) & (H <= 132) & (S > 70) & valid_mask
    broad_blue = cv2.morphologyEx(blue_raw.astype(np.uint8), cv2.MORPH_OPEN, k9)
    broad_blue_prot = cv2.dilate(broad_blue, k5) > 0
    thin_blue = blue_raw & (~broad_blue_prot)

    # Combine ink mask & dilate with 3x3 ellipse
    ink_mask = (thin_dark | contour_dark | local_thin | thin_blue).astype(np.uint8) * 255
    ink_mask = cv2.dilate(ink_mask, k3)
    ink_mask[~valid_mask] = 0

    # Inpaint masked pixels, then median + bilateral filter for flat fills & crisp contacts
    inpainted = cv2.inpaint(rgb, ink_mask, 3, cv2.INPAINT_TELEA)
    clean_rgb = cv2.medianBlur(inpainted, 7)
    clean_rgb = cv2.bilateralFilter(clean_rgb, 7, 25, 25)

    # Weighted Lab features: [0.55*L, 1.35*a, 1.35*b]
    clean_lab = cv2.cvtColor(clean_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    w_lab = np.empty_like(clean_lab, dtype=np.float32)
    w_lab[:, :, 0] = 0.55 * clean_lab[:, :, 0]
    w_lab[:, :, 1] = 1.35 * clean_lab[:, :, 1]
    w_lab[:, :, 2] = 1.35 * clean_lab[:, :, 2]

    # Fit mask: inset 4 px from canvas edges so adjacent quad border bleed doesn't add noise clusters.
    # For quads heavily covered by detailed geology (e.g. GQ-980), focus clustering on the uncovered region
    # (buffered slightly) so all 28 clusters serve the actual uncovered geology.
    fit_mask = valid_mask.copy()
    if h > 16 and w > 16:
        fit_mask[:4, :] = False
        fit_mask[-4:, :] = False
        fit_mask[:, :4] = False
        fit_mask[:, -4:] = False

    if covered_frac > 0.45:
        uncov_3857 = geom_to_3857(uncovered_geom_wgs84)
        uncov_mask = rasterize(
            [(uncov_3857, 1)],
            out_shape=(h, w),
            transform=transform,
            fill=0,
            dtype=np.uint8,
        )
        uncov_dil = cv2.dilate(uncov_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))) > 0
        if (fit_mask & uncov_dil).sum() >= 5000:
            fit_mask = fit_mask & uncov_dil

    fit_pixels = w_lab[fit_mask]
    rng = np.random.default_rng(42)
    max_samples = 300_000
    if len(fit_pixels) > max_samples:
        idx = rng.choice(len(fit_pixels), size=max_samples, replace=False)
        sample_pixels = fit_pixels[idx]
    else:
        sample_pixels = fit_pixels

    n_k = min(KMEANS_CLUSTERS, max(4, len(sample_pixels) // 500))
    km = MiniBatchKMeans(
        n_clusters=n_k,
        random_state=42,
        batch_size=4096,
        n_init=5,
    )
    km.fit(sample_pixels)

    # Predict on all valid pixels
    raw_labels = np.full((h, w), -1, dtype=np.int32)
    valid_feats = w_lab[valid_mask]
    raw_labels[valid_mask] = km.predict(valid_feats)

    # Hierarchically merge cluster centers whose chroma-weighted Lab Euclidean distance < 6.8
    centers = km.cluster_centers_
    if len(centers) > 1:
        Z = linkage(centers, method="average", metric="euclidean")
        merged_ids = fcluster(Z, t=CLUSTER_MERGE_DIST, criterion="distance")  # 1..M
    else:
        merged_ids = np.array([1], dtype=np.int32)

    remap = np.zeros(n_k + 1, dtype=np.int32)
    # raw_labels has -1 for invalid -> shift by +1
    remap[0] = 0
    remap[1:] = merged_ids
    label_map = remap[raw_labels + 1]

    # Speckle removal: remove connected components < SPECKLE_MIN_PX and fill via EDT
    surviving = np.zeros((h, w), dtype=bool)
    unique_labels = [int(c) for c in np.unique(label_map) if c > 0]
    for cid in unique_labels:
        cmask = (label_map == cid).astype(np.uint8)
        n_cc, cc_labels, stats, _ = cv2.connectedComponentsWithStats(cmask, connectivity=4)
        if n_cc <= 1:
            continue
        areas = stats[:, cv2.CC_STAT_AREA]
        keep_cc = np.where(areas >= SPECKLE_MIN_PX)[0]
        keep_cc = keep_cc[keep_cc > 0]
        if len(keep_cc) > 0:
            keep_lut = np.zeros(n_cc, dtype=bool)
            keep_lut[keep_cc] = True
            surviving |= keep_lut[cc_labels]

    # Fill removed speckles from nearest surviving valid pixel (zero holes!)
    if surviving.any():
        need_fill = valid_mask & (~surviving)
        if need_fill.any():
            nearest_idx = distance_transform_edt(
                ~surviving, return_distances=False, return_indices=True
            )
            label_map[need_fill] = label_map[
                nearest_idx[0][need_fill], nearest_idx[1][need_fill]
            ]
    label_map[~valid_mask] = 0

    # Light 3x3 majority filter to smooth single-pixel staircase spikes without mixing arbitrary label IDs
    padded = np.pad(label_map, 1, mode="edge")
    nbrs = np.stack(
        [
            padded[0:h, 0:w], padded[0:h, 1:w+1], padded[0:h, 2:w+2],
            padded[1:h+1, 0:w],                   padded[1:h+1, 2:w+2],
            padded[2:h+2, 0:w], padded[2:h+2, 1:w+1], padded[2:h+2, 2:w+2],
        ],
        axis=0,
    )
    same_as_center = np.sum(nbrs == label_map[None, :, :], axis=0)
    # Only consider smoothing pixels where <= 2 of 8 neighbors agree with the center pixel
    isolated = (label_map > 0) & (same_as_center <= 2)
    if isolated.any():
        ys, xs = np.where(isolated)
        for y, x in zip(ys, xs):
            vals = nbrs[:, y, x]
            vals = vals[vals > 0]
            if len(vals) > 0:
                u, c = np.unique(vals, return_counts=True)
                best = int(u[np.argmax(c)])
                if c.max() >= 5:
                    label_map[y, x] = best

    # Compute median scan RGB per surviving cluster
    cluster_rgb: dict[int, tuple[int, int, int]] = {}
    seg_rgb = np.zeros((h, w, 3), dtype=np.uint8)
    for cid in [int(c) for c in np.unique(label_map) if c > 0]:
        m = label_map == cid
        med = np.median(clean_rgb[m], axis=0)
        rgb_t = (int(round(med[0])), int(round(med[1])), int(round(med[2])))
        cluster_rgb[cid] = rgb_t
        seg_rgb[m] = rgb_t

    return clean_rgb, label_map, seg_rgb, cluster_rgb


# ---------------------------------------------------------------------------
# Stage 4: Harmonized Palette, Color Families & Unit Metadata
# ---------------------------------------------------------------------------

def rgb_to_hex(rgb: tuple[int, int, int]) -> str:
    return f"#{rgb[0]:02X}{rgb[1]:02X}{rgb[2]:02X}"


def hex_to_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def rgb_to_hsv_lab(rgb: tuple[int, int, int]) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    arr = np.uint8([[[rgb[0], rgb[1], rgb[2]]]])
    hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)[0, 0]
    lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)[0, 0]
    return (int(hsv[0]), int(hsv[1]), int(hsv[2])), (int(lab[0]), int(lab[1]), int(lab[2]))


def classify_scan_color(rgb: tuple[int, int, int]) -> str:
    """Classify a scanned map RGB into a coarse geologic color family."""
    (H, S, V), (L, a, b) = rgb_to_hsv_lab(rgb)

    # Dark / medium-dark brown, charcoal, dark olive-brown, slate
    if L < 125:
        if S < 24:
            return "neutral_gray"
        if 82 <= H <= 130:
            return "blue"
        if 128 < H <= 165:
            return "purple_magenta"
        if 36 <= H < 82 and S >= 35:
            return "green"
        return "brown_dark"

    # Blue Paleozoic carbonates / limestones (Madison, Darby, Bighorn, Wells, Thaynes, etc.)
    if 82 <= H <= 128 and S >= 24:
        return "blue"

    # Purple / violet / lavender (Paleozoic / Triassic / Jurassic / Precambrian)
    if 128 < H <= 166 and S >= 20:
        return "purple_magenta"

    # Green (Cretaceous Aspen / Bear River / Gannett / Frontier / etc.)
    # Note: H >= 34 (e.g. pale mint Kbr H=44, yellow-green Kbr H=35 with Lab a < 118) is GREEN,
    # whereas pale cream/yellow Quaternary (Qpb H=32, Qal H=24..28) has H <= 33!
    if 34 <= H < 82 and S >= 26:
        if L >= 230 and S < 42 and a >= 117:
            return "quaternary_pale"
        return "green"

    # Warm earth-brown bedrock (e.g. Aspen Shale Ka on GQ-793 & GQ-705: L=148..164, H=15..22)
    if 8 <= H <= 24 and L < 166 and S >= 30:
        return "brown_dark"

    # Pale Quaternary cream / pale yellow (Qal, Qpb, Qtg, Qf, Qls)
    if L >= 188 and (S < 55 or (14 <= H <= 33 and L >= 195)):
        return "quaternary_pale"
    if L >= 180 and 16 <= H <= 33 and S >= 55:
        # Bright yellow / golden yellow (Qtg, Qa, Qls on Camp Davis / Teton Pass / Bull Creek)
        return "yellow_ochre"

    # Warm red / pink / salmon / terracotta (Triassic / Jurassic / volcanics / Camp Davis Tcd)
    if (H <= 13 or H > 166) and S >= 26:
        if L >= 190 and S < 65:
            return "quaternary_pale"
        return "red_pink"

    # Warm yellow-ochre / olive-mustard / tan
    if 13 < H < 34 and S >= 26:
        if L < 155:
            return "brown_dark"
        return "yellow_ochre"

    if S < 26:
        return "quaternary_pale" if L >= 185 else "neutral_gray"

    return "brown_dark" if L < 160 else "yellow_ochre"


def unit_era_class(symbol: str, unit_name: str = "") -> str:
    s = (symbol or "").strip()
    nl = (unit_name or "").lower()
    if s in ("Water", "H2O") or nl == "water":
        return "water"
    if s == "Ice":
        return "ice"
    if s.startswith("QT"):
        return "tertiary_sed"
    if s.startswith("Q"):
        if any(k in nl for k in ("rhyolite", "tuff", "basalt", "obsidian")):
            return "tertiary_volc"
        return "quaternary"
    if s.startswith("Tr"):
        return "mesozoic_red"
    if s.startswith("TK"):
        return "tertiary_sed"
    if s.startswith("T"):
        if (
            s in ("Thr", "Tii", "Tb", "Ta", "Tbc", "Tyh", "Tpp", "Td", "Tm")
            or any(k in nl for k in ("tuff", "basalt", "rhyolite", "andesite", "volcanic", "intrusive", "igneous"))
        ):
            return "tertiary_volc"
        return "tertiary_sed"
    if s.startswith(("KJ", "K")):
        return "cretaceous"
    if s.startswith(("JTr", "J")):
        return "mesozoic_red"
    if s.startswith(("PIP", "PPN", "IP", "PN", "P", "M", "D", "O", "C")):
        return "paleozoic"
    if s.startswith(("W", "X", "pC", "PC")):
        return "precambrian"
    return "other"


# Compatibility matrix: unit_era_class -> allowed scan color families
ERA_ALLOWED_COLORS: dict[str, set[str]] = {
    "water": {"blue", "quaternary_pale", "neutral_gray"},
    "ice": {"quaternary_pale", "neutral_gray", "blue"},
    "quaternary": {"quaternary_pale", "yellow_ochre", "neutral_gray"},
    "tertiary_sed": {"yellow_ochre", "brown_dark", "red_pink", "quaternary_pale", "neutral_gray"},
    "tertiary_volc": {"red_pink", "purple_magenta", "brown_dark", "yellow_ochre", "neutral_gray"},
    "cretaceous": {"green", "brown_dark", "yellow_ochre", "neutral_gray"},
    "mesozoic_red": {"red_pink", "purple_magenta", "brown_dark", "blue", "green", "yellow_ochre", "neutral_gray"},
    "paleozoic": {"blue", "purple_magenta", "brown_dark", "red_pink", "neutral_gray", "green"},
    "precambrian": {"red_pink", "purple_magenta", "brown_dark", "neutral_gray"},
    "other": {
        "quaternary_pale", "yellow_ochre", "green", "blue",
        "purple_magenta", "red_pink", "brown_dark", "neutral_gray",
    },
}


def is_color_compatible(symbol: str, unit_name: str, scan_rgb: tuple[int, int, int], family: str) -> bool:
    """Strict Color-Family Guard preventing gross cross-era mislabeling."""
    era = unit_era_class(symbol, unit_name)
    (H, S, V), (L, _, _) = rgb_to_hsv_lab(scan_rgb)

    # Hard guards:
    # 1. Never label a solid green Cretaceous polygon as Quaternary alluvium/glacial/landslide
    if era == "quaternary":
        if family in ("blue", "purple_magenta"):
            return False
        if family == "green":
            return False
        if family == "brown_dark":
            return False
        # Pale peach/salmon Qc/Qf/Qls is allowed ONLY if light/warm (L >= 155)
        if family == "red_pink":
            return L >= 155 and S < 110
        return True

    # 2. Never label pale cream Quaternary alluvium (L >= 200, S < 55) as Cretaceous/Paleozoic/Mesozoic bedrock
    if era in ("cretaceous", "paleozoic", "mesozoic_red", "precambrian"):
        if family == "quaternary_pale":
            return False

    # 3. Never label saturated green as Paleozoic blue carbonate (unless teal-green Phosphoria)
    if era == "paleozoic" and family == "green":
        return symbol.startswith(("Pp", "PIP")) and H >= 62

    # 4. Never label bright blue limestone as Cretaceous shale/sandstone
    if era == "cretaceous" and family == "blue":
        return False

    # 5. Cretaceous yellow_ochre is olive/mustard/tan (L < 185), never bright lemon yellow (L >= 195)
    if era == "cretaceous" and family == "yellow_ochre":
        return H >= 15 and L < 185

    # 6. Mesozoic redbeds vs bright yellow Quaternary
    if era == "mesozoic_red" and family == "yellow_ochre":
        return L < 180

    return family in ERA_ALLOWED_COLORS.get(era, set())


def unit_subtype(symbol: str, unit_name: str = "") -> str:
    """Fine-grained geologic sub-type so seam propagation refines without cross-unit hijacking."""
    s = (symbol or "").strip()
    nl = (unit_name or "").lower()
    if s.startswith("QT"):
        return "t_conglom"
    if s.startswith("Q"):
        if s.startswith(("Qls", "Qlg", "Qsb")) or "landslide" in nl or "slump" in nl:
            return "q_landslide"
        if s.startswith("Qg") or s in ("Qbrm", "Qgt") or "glacial" in nl or "moraine" in nl or "till" in nl:
            return "q_glacial"
        if s in ("Qa", "Qal", "Qfp", "Qag", "Qob") or "flood-plain" in nl or "alluvium" in nl:
            return "q_alluvium"
        if s in ("Qf", "Qtg", "Qog", "Qbog", "Qbro", "Qjlo", "Qt", "Ql", "Qlb") or s.startswith("Qo") or "terrace" in nl or "fan" in nl or "outwash" in nl or "loess" in nl:
            return "q_terrace_fan"
        if s in ("Qc", "Qta", "Qtf", "Qlt", "Qb") or "talus" in nl or "colluvium" in nl:
            return "q_colluvium"
        return "q_other"
    if s == "Ka":
        return "k_aspen"
    if s in ("Kbr", "Kbl"):
        return "k_bear_river"
    if s in ("Kg", "Kgu", "KJg"):
        return "k_gannett"
    if s in ("Kf", "Kb", "Ks", "Kso", "Ksb", "Kmv"):
        return "k_frontier"
    if s in ("Kmt", "Kmr", "Kt", "Kc"):
        return "k_mowry"
    if s.startswith(("K", "KJ")):
        return "k_other"
    if s.startswith("Tcd"):
        return "t_camp_davis"
    if s.startswith(("Tte", "Tsi")):
        return "t_teewinot"
    if s in ("Th", "Tr"):
        return "t_hoback"
    if s.startswith(("Tr", "JTr")):
        return "tr_redbeds"
    if s.startswith("J"):
        return "j_marine"
    if s.startswith("T"):
        return "t_other"
    if s.startswith(("PIP", "PPN", "IP", "PN", "PM", "Pp")):
        return "pz_perm_penn"
    if s.startswith(("M", "D")):
        return "pz_miss_dev"
    if s.startswith(("O", "C")):
        return "pz_ord_camb"
    if s.startswith(("W", "X", "pC", "PC")):
        return "precambrian"
    return "other"


def color_for_unit(symbol: str, unit_name: str, unit_age: str, legend_colors: dict[str, str]) -> str:
    """Harmonized Tufte earth-tone hex color matching data/geology_legend.json."""
    s = (symbol or "").strip()
    if s in legend_colors:
        return legend_colors[s]

    nl = (unit_name or "").lower()
    al = (unit_age or "").lower()

    if s in ("Water", "H2O") or nl == "water":
        return "#B7CEDB"
    if s == "Ice":
        return "#D8E4EA"
    if s.startswith("QT"):
        return "#CED4BE" if ("glacial" in nl or "drift" in nl) else "#D5C5A3"
    if s.startswith("Q"):
        if s.startswith(("Qls", "Qlg", "Qsb")) or "landslide" in nl or "slump" in nl:
            return "#D6B59C"
        if s in ("Qlt", "Qc", "Qt", "Qta", "Qtf", "Qb") or "talus" in nl or "colluvium" in nl:
            return "#CFC4AE"
        if s.startswith("Qg") or s in ("Qbrm", "Qgt") or "moraine" in nl or "till" in nl or "glacial" in nl:
            return "#D4DAC7"
        if s in ("Qa", "Qal", "Qfp", "Qag", "Qob") or "flood-plain" in nl or "alluvium" in nl:
            return "#E5DFC8"
        if s in ("Qf", "Qtg", "Qog", "Qbog", "Qbro", "Qjlo") or s.startswith("Qo") or "fan" in nl or "outwash" in nl or "terrace" in nl:
            return "#DDD3B4"
        if s in ("Qs", "Qla", "Qtr") or "swamp" in nl or "lacustrine" in nl:
            return "#BFD0C8"
        if s in ("Ql", "Qlb") or "loess" in nl:
            return "#E4D9BE"
        return "#DFD9C3"
    if s.startswith("TK"):
        return "#C4AE84"
    if s.startswith("Tr"):
        return "#BC8774" if s in ("Trc", "Tra", "Trcd") else "#C5937B"
    if s.startswith("T"):
        if s in ("Thr", "Tii") or any(k in nl for k in ("tuff", "basalt", "rhyolite", "volcanic", "intrusive", "igneous")):
            return "#B6918B" if ("basalt" in nl or "intrusive" in nl) else "#CCA49B"
        if s.startswith("Tte"):
            return "#DFC99B"
        if s.startswith("Tsi"):
            return "#D9C39E"
        if s.startswith("Tcd"):
            return "#D6BA8A"
        return "#CBB286"
    if s.startswith("KJ"):
        return "#AAB89E"
    if s.startswith("K"):
        if s == "Ka":
            return "#A8B59B"
        if s == "Kbr":
            return "#9AA98E"
        if s in ("Kmt", "Kmr", "Kt"):
            return "#8F9F8A"
        if s in ("Kf", "Kb", "Ks", "Kso", "Ksb"):
            return "#B8BE98"
        if s == "Kg":
            return "#B5BC9E"
        return "#B2BFA8"
    if s.startswith("JTr"):
        return "#D19E82" if s == "JTrn" else "#C5937B"
    if s.startswith("J"):
        return "#C8A992"
    if s.startswith(("Pp", "PIP", "PPN")):
        return "#95A8B5" if s == "Pp" else "#8FA6B8"
    if s.startswith(("IP", "PN", "PM")):
        return "#9FB3C0"
    if s.startswith(("M", "D")):
        return "#8CA5B5"
    if s.startswith("O"):
        return "#7D95A8"
    if s.startswith("C"):
        return "#758EA1"
    if s.startswith(("W", "X", "pC", "PC")) or "archean" in al or "precambrian" in al:
        return "#AC9BA0" if s in ("Wg", "Xg") else "#9F9398"
    return "#C2BEB6"


# Map WSGS 1:100k true Quaternary surficial codes to standard 1:24k symbols
def is_surficial_bedrock_pointer(code: str) -> bool:
    """Return True if 1:100k surficial code indicates exposed/thinly-mantled bedrock (R* / Ggsc)."""
    c = (code or "").strip()
    if not c:
        return True
    # Uppercase R or G in WSGS surficial nomenclature denotes Bedrock / Glaciated bedrock
    if "R" in c:
        return True
    if c.startswith("G"):
        return True
    return False


SURFICIAL_100K_TO_Q_UNIT: dict[str, dict[str, str]] = {
    "Qal": {
        "symbol": "Qal",
        "unit_name": "Alluvium and flood-plain deposits",
        "unit_age": "Quaternary · Holocene",
        "unit_description": "Unconsolidated sand, gravel, silt, and clay in active stream channels, modern flood plains, and low alluvial benches.",
    },
    "Qtg": {
        "symbol": "Qtg",
        "unit_name": "Terrace gravel and glacial outwash deposits",
        "unit_age": "Quaternary · Pleistocene and Holocene",
        "unit_description": "Stratified cobble-to-pebble gravel, sand, and minor silt forming elevated stream terraces and glaciofluvial outwash benches.",
    },
    "Qf": {
        "symbol": "Qf",
        "unit_name": "Alluvial-fan and slopewash deposits",
        "unit_age": "Quaternary · Holocene and Pleistocene",
        "unit_description": "Poorly to moderately sorted sand, gravel, and angular debris deposited in alluvial fans and apron slopes at mountain canyon mouths.",
    },
    "Qg": {
        "symbol": "Qg",
        "unit_name": "Glacial deposits (moraine and till)",
        "unit_age": "Quaternary · Pleistocene",
        "unit_description": "Unsorted boulder-rich glacial till, morainal debris, and ice-marginal outwash deposits of Pinedale and Bull Lake glaciations.",
    },
    "Qls": {
        "symbol": "Qls",
        "unit_name": "Landslide deposits",
        "unit_age": "Quaternary · Pleistocene and Holocene",
        "unit_description": "Chaotically mixed boulders, blocks, and fine debris forming hummocky earthflows, slumps, and deep-seated landslides on steep slopes.",
    },
    "Qc": {
        "symbol": "Qc",
        "unit_name": "Colluvium and talus deposits",
        "unit_age": "Quaternary · Holocene and Pleistocene",
        "unit_description": "Locally derived angular rock fragments, slope-wash detritus, and talus aprons mantling mountain flanks.",
    },
}


def surficial_100k_code_to_q_symbol(code: str, scan_rgb: tuple[int, int, int]) -> str | None:
    c = (code or "").strip()
    if not c or is_surficial_bedrock_pointer(c):
        return None
    cl = c.lower()
    if cl.startswith("l"):
        return "Qls"
    if cl.startswith("g") or cl.startswith("q"):
        return "Qg"
    if cl.startswith("f") or cl in ("afs", "fsa", "fdsa"):
        return "Qf"
    if cl in ("t", "td", "tda", "tobl", "top", "b"):
        return "Qtg"
    if cl in ("a", "at", "ta", "al"):
        # Distinguish pale cream floodplain Qal vs golden-yellow terrace Qtg by lightness/chroma
        (H, S, _), (L, _, _) = rgb_to_hsv_lab(scan_rgb)
        if cl in ("ta", "at") and S >= 58 and L < 215 and 16 <= H <= 36:
            return "Qtg"
        return "Qal"
    if cl.startswith(("c", "s")):
        return "Qc"
    return "Qal"


# Fallback Signal-C inferred units when neither seam nor 100k/500k gives a compatible unit
COLOR_INFERRED_UNITS: dict[str, dict[str, str]] = {
    "quaternary_pale": SURFICIAL_100K_TO_Q_UNIT["Qal"],
    "yellow_ochre": SURFICIAL_100K_TO_Q_UNIT["Qtg"],
    "green": {
        "symbol": "Ku",
        "unit_name": "Cretaceous sedimentary rocks, undivided",
        "unit_age": "Mesozoic · Cretaceous",
        "unit_description": "Cretaceous marine and nonmarine shale, siltstone, and sandstone (Aspen, Bear River, Frontier, or Gannett Group; inferred from 1:24k map color).",
    },
    "blue": {
        "symbol": "Pzu",
        "unit_name": "Paleozoic carbonate and marine strata, undivided",
        "unit_age": "Paleozoic",
        "unit_description": "Paleozoic limestone, dolomite, and marine sandstone (Madison, Darby, Bighorn, Wells, or Phosphoria Formations; inferred from 1:24k map color).",
    },
    "purple_magenta": {
        "symbol": "Mzu",
        "unit_name": "Triassic–Jurassic or Paleozoic marine strata, undivided",
        "unit_age": "Paleozoic–Mesozoic",
        "unit_description": "Marine carbonate, siltstone, or redbed sequence mapped in violet/purple tones on the 1:24k USGS quadrangle.",
    },
    "red_pink": {
        "symbol": "JTr",
        "unit_name": "Triassic–Jurassic redbeds and sandstone, undivided",
        "unit_age": "Mesozoic · Triassic–Jurassic",
        "unit_description": "Red siltstone, sandstone, and shale (Nugget, Ankareh, Chugwater, or Twin Creek/Preuss strata; inferred from 1:24k map color).",
    },
    "brown_dark": {
        "symbol": "Tu",
        "unit_name": "Tertiary or Mesozoic sedimentary strata, undivided",
        "unit_age": "Mesozoic–Cenozoic",
        "unit_description": "Undifferentiated bedrock unit mapped in dark earth/brown tones on the 1:24k USGS quadrangle.",
    },
    "neutral_gray": SURFICIAL_100K_TO_Q_UNIT["Qc"],
}


# ---------------------------------------------------------------------------
# Stage 5: Reference Data Loading & 3-Signal Identification
# ---------------------------------------------------------------------------

class ReferenceContext:
    def __init__(self) -> None:
        legend = json.loads((DATA_DIR / "geology_legend.json").read_text())
        self.legend_colors: dict[str, str] = {}
        for section in ("bedrock", "detailed"):
            for entry in legend.get(section, []):
                sym = entry.get("symbol")
                hx = entry.get("color_hex")
                if sym and hx:
                    self.legend_colors[sym] = hx

        # Load geology_detailed.geojson
        det_fc = json.loads((DATA_DIR / "geology_detailed.geojson").read_text())
        self.det_geoms = []
        self.det_props = []
        self.det_meta_by_sym: dict[str, dict[str, str]] = {}
        for feat in det_fc["features"]:
            g = make_valid(shape(feat["geometry"]))
            if g.is_empty:
                continue
            p = feat["properties"]
            self.det_geoms.append(g)
            self.det_props.append(p)
            sym = p["symbol"]
            if sym not in self.det_meta_by_sym:
                self.det_meta_by_sym[sym] = {
                    "symbol": sym,
                    "unit_name": p.get("unit_name", sym),
                    "unit_age": p.get("unit_age", ""),
                    "unit_description": p.get("unit_description", ""),
                    "color_hex": p.get("color_hex", ""),
                }
        self.det_tree = STRtree(self.det_geoms)
        # Close tiny ~1e-5 deg precision cracks between I-2031 polygons so no hairline slivers leak inside covered area
        self.det_union = unary_union(self.det_geoms).buffer(2e-5).buffer(-2e-5)

        # Load geology_surficial_100k.geojson
        surf_fc = json.loads((DATA_DIR / "geology_surficial_100k.geojson").read_text())
        self.surf_geoms = []
        self.surf_props = []
        for feat in surf_fc["features"]:
            g = make_valid(shape(feat["geometry"]))
            if not g.is_empty:
                self.surf_geoms.append(g)
                self.surf_props.append(feat["properties"])
        self.surf_tree = STRtree(self.surf_geoms)

        # Load geology_bedrock.geojson
        bed_fc = json.loads((DATA_DIR / "geology_bedrock.geojson").read_text())
        self.bed_geoms = []
        self.bed_props = []
        self.bed_meta_by_sym: dict[str, dict[str, str]] = {}
        for feat in bed_fc["features"]:
            g = make_valid(shape(feat["geometry"]))
            if g.is_empty:
                continue
            p = feat["properties"]
            self.bed_geoms.append(g)
            self.bed_props.append(p)
            sym = p["symbol"]
            if sym not in self.bed_meta_by_sym:
                self.bed_meta_by_sym[sym] = {
                    "symbol": sym,
                    "unit_name": p.get("unit_name", sym),
                    "unit_age": p.get("unit_age", ""),
                    "unit_description": p.get("unit_description", ""),
                    "color_hex": p.get("color_hex", ""),
                }
        self.bed_tree = STRtree(self.bed_geoms)

        # Load landslides.geojson
        ls_fc = json.loads((DATA_DIR / "landslides.geojson").read_text())
        self.ls_geoms = []
        self.ls_props = []
        for feat in ls_fc["features"]:
            g = make_valid(shape(feat["geometry"]))
            if not g.is_empty:
                self.ls_geoms.append(g)
                self.ls_props.append(feat["properties"])
        self.ls_tree = STRtree(self.ls_geoms)

    def query_overlaps(self, geom) -> dict[str, Any]:
        """Compute seam touches, 100k surficial, 500k bedrock, and landslide overlaps for a polygon."""
        area = geom.area
        if area <= 0:
            return {
                "seam_lengths": Counter(),
                "surf_areas": Counter(),
                "bed_areas": Counter(),
                "ls_area": 0.0,
            }

        # Signal A: Seam adjacency within 0.0005 deg (~40 m) of geology_detailed.geojson
        seam_lengths: Counter[str] = Counter()
        seam_buf = geom.buffer(0.0005)
        det_hits = self.det_tree.query(seam_buf)
        if len(det_hits) > 0:
            g_bound = geom.boundary
            for idx in det_hits:
                dg = self.det_geoms[idx]
                if not dg.intersects(seam_buf):
                    continue
                shared = g_bound.intersection(dg.buffer(0.0005)).length
                if shared > 1e-5:
                    seam_lengths[self.det_props[idx]["symbol"]] += shared

        # Signal B1: 100k surficial overlap
        surf_areas: Counter[str] = Counter()
        for idx in self.surf_tree.query(geom):
            sg = self.surf_geoms[idx]
            if sg.intersects(geom):
                ia = sg.intersection(geom).area
                if ia > 0:
                    surf_areas[self.surf_props[idx]["map_unit"]] += ia

        # Signal B2: 500k bedrock overlap
        bed_areas: Counter[str] = Counter()
        for idx in self.bed_tree.query(geom):
            bg = self.bed_geoms[idx]
            if bg.intersects(geom):
                ia = bg.intersection(geom).area
                if ia > 0:
                    bed_areas[self.bed_props[idx]["symbol"]] += ia

        # Signal B3: Landslides overlap (union overlapping landslide polygons to avoid double-counting)
        ls_parts = []
        for idx in self.ls_tree.query(geom):
            lg = self.ls_geoms[idx]
            if lg.intersects(geom):
                inter = lg.intersection(geom)
                if not inter.is_empty:
                    ls_parts.append(inter)
        ls_area = unary_union(ls_parts).area if ls_parts else 0.0

        return {
            "seam_lengths": seam_lengths,
            "surf_areas": surf_areas,
            "bed_areas": bed_areas,
            "ls_area": ls_area,
        }

    def nearest_compatible_bedrock(
        self, geom, scan_rgb: tuple[int, int, int], family: str, max_dist: float = 0.008
    ) -> str | None:
        buf = geom.buffer(max_dist)
        best_sym = None
        best_dist = max_dist + 1.0
        for idx in self.bed_tree.query(buf):
            sym = self.bed_props[idx]["symbol"]
            uname = self.bed_props[idx].get("unit_name", "")
            if not is_color_compatible(sym, uname, scan_rgb, family):
                continue
            d = geom.distance(self.bed_geoms[idx])
            if d < best_dist:
                best_dist = d
                best_sym = sym
        return best_sym

    def resolve_unit_dict(self, symbol: str, fallback_meta: dict[str, str] | None = None) -> dict[str, str]:
        if symbol in self.det_meta_by_sym:
            m = dict(self.det_meta_by_sym[symbol])
        elif symbol in self.bed_meta_by_sym:
            m = dict(self.bed_meta_by_sym[symbol])
        elif symbol in SURFICIAL_100K_TO_Q_UNIT:
            m = dict(SURFICIAL_100K_TO_Q_UNIT[symbol])
        elif fallback_meta is not None:
            m = dict(fallback_meta)
        else:
            m = {
                "symbol": symbol,
                "unit_name": symbol,
                "unit_age": "Undifferentiated",
                "unit_description": f"Geologic unit {symbol}.",
            }
        m["color_hex"] = color_for_unit(
            m["symbol"], m.get("unit_name", ""), m.get("unit_age", ""), self.legend_colors
        )
        return m


def _pick_from_bed_and_surf(
    ref: ReferenceContext,
    bed_areas: Counter[str],
    surf_areas: Counter[str],
    ls_frac: float,
    total_area: float,
    scan_rgb: tuple[int, int, int],
    family: str,
) -> tuple[dict[str, str] | None, str]:
    """Choose best unit from Signal B (100k surficial + 500k bedrock + landslides) with Signal C guard."""
    if total_area <= 0:
        return None, "none"

    (H, S, _), (L, _, _) = rgb_to_hsv_lab(scan_rgb)

    # 1. Deep-seated landslide check (>55% overlap + light warm Quaternary tan/yellow/peach color)
    # Do NOT override medium/dark brown bedrock (L < 165) like Aspen Shale Ka with Qls!
    if (
        ls_frac > 0.55
        and L >= 165
        and is_color_compatible("Qls", "Landslide deposits", scan_rgb, family)
    ):
        return ref.resolve_unit_dict("Qls"), "cross_matched"

    # Compute true Quaternary surficial vs bedrock-pointer totals from 100k
    q_surf_by_sym: Counter[str] = Counter()
    q_surf_total = 0.0
    for code, a in surf_areas.items():
        qsym = surficial_100k_code_to_q_symbol(code, scan_rgb)
        if qsym is not None:
            q_surf_by_sym[qsym] += a
            q_surf_total += a
    q_surf_frac = q_surf_total / total_area

    # Compatible 500k bedrock units sorted by area
    compat_bed: list[tuple[str, float]] = []
    for sym, a in bed_areas.most_common():
        meta = ref.bed_meta_by_sym.get(sym, {})
        if is_color_compatible(sym, meta.get("unit_name", ""), scan_rgb, family):
            compat_bed.append((sym, a))

    # Case A: Clearly pale Quaternary color (cream / pale yellow-green / pale peach)
    if family == "quaternary_pale":
        if q_surf_by_sym and q_surf_frac >= 0.18:
            top_q, _ = q_surf_by_sym.most_common(1)[0]
            return ref.resolve_unit_dict(top_q), "cross_matched"
        for sym, a in compat_bed:
            if sym.startswith("Q") and (a / total_area) >= 0.15:
                # Refine Qa -> Qal if pale cream
                out_sym = "Qal" if (sym == "Qa" and L >= 200) else sym
                return ref.resolve_unit_dict(out_sym), "cross_matched"
        if ls_frac > 0.35:
            return ref.resolve_unit_dict("Qls"), "cross_matched"
        return None, "none"

    # Case B: Clearly bedrock color (blue, green, purple_magenta, red_pink, brown_dark)
    if family in ("blue", "green", "purple_magenta", "red_pink", "brown_dark"):
        if compat_bed:
            top_sym, top_a = compat_bed[0]
            # Make sure even a partial compatible overlap wins over incompatible units
            if top_a / total_area >= 0.08:
                return ref.resolve_unit_dict(top_sym), "cross_matched"
        # For pale-ish warm red/pink (e.g. pale salmon Qc/Qf/Qls), allow 100k Q surficial
        if family == "red_pink" and L >= 155 and q_surf_by_sym and q_surf_frac >= 0.25:
            top_q, _ = q_surf_by_sym.most_common(1)[0]
            if is_color_compatible(top_q, "", scan_rgb, family):
                return ref.resolve_unit_dict(top_q), "cross_matched"
        return None, "none"

    # Case C: Warm yellow-ochre or neutral_gray (could be Quaternary Qtg/Qf/Qls/Qg,
    # Tertiary Tcd/Th/Tte, or olive-mustard Cretaceous / Mesozoic bedrock)
    top_bed_sym, top_bed_a = compat_bed[0] if compat_bed else (None, 0.0)
    top_bed_frac = top_bed_a / total_area

    # If bright yellow (L >= 180, H in 18..36), strongly prefer Quaternary surficial
    if family == "yellow_ochre" and L >= 180 and 18 <= H <= 36:
        if q_surf_by_sym and q_surf_frac >= 0.20:
            top_q, _ = q_surf_by_sym.most_common(1)[0]
            return ref.resolve_unit_dict(top_q), "cross_matched"
        if top_bed_sym and top_bed_sym.startswith("Q") and top_bed_frac >= 0.15:
            return ref.resolve_unit_dict(top_bed_sym), "cross_matched"
        if ls_frac > 0.40:
            return ref.resolve_unit_dict("Qls"), "cross_matched"
        if top_bed_sym and top_bed_frac >= 0.35:
            return ref.resolve_unit_dict(top_bed_sym), "cross_matched"
        return None, "none"

    # Otherwise balance 100k true Quaternary surficial vs 500k compatible bedrock
    if top_bed_sym and top_bed_sym.startswith("T") and top_bed_frac >= 0.45 and q_surf_frac < 0.55:
        return ref.resolve_unit_dict(top_bed_sym), "cross_matched"
    if q_surf_by_sym and q_surf_frac >= 0.38:
        top_q, _ = q_surf_by_sym.most_common(1)[0]
        return ref.resolve_unit_dict(top_q), "cross_matched"
    if top_bed_sym and top_bed_frac >= 0.12:
        return ref.resolve_unit_dict(top_bed_sym), "cross_matched"
    if q_surf_by_sym and q_surf_frac >= 0.15:
        top_q, _ = q_surf_by_sym.most_common(1)[0]
        return ref.resolve_unit_dict(top_q), "cross_matched"

    return None, "none"


def identify_quad_polygons(
    ref: ReferenceContext,
    quad_id: str,
    quad_citation: str,
    poly_records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Run 3-Signal Geologic Unit Identification across all polygons of a single quad."""
    # Precompute spatial overlaps for every polygon
    for rec in poly_records:
        rec["overlaps"] = ref.query_overlaps(rec["geom"])
        rec["family"] = classify_scan_color(rec["scan_rgb"])

    # Aggregate signals per cluster_id within this quad
    cluster_seam: dict[int, Counter[str]] = defaultdict(Counter)
    cluster_surf: dict[int, Counter[str]] = defaultdict(Counter)
    cluster_bed: dict[int, Counter[str]] = defaultdict(Counter)
    cluster_ls_area: dict[int, float] = defaultdict(float)
    cluster_total_area: dict[int, float] = defaultdict(float)
    cluster_rgbs: dict[int, list[tuple[float, tuple[int, int, int]]]] = defaultdict(list)

    for rec in poly_records:
        cid = rec["cluster_id"]
        ov = rec["overlaps"]
        cluster_seam[cid].update(ov["seam_lengths"])
        cluster_surf[cid].update(ov["surf_areas"])
        cluster_bed[cid].update(ov["bed_areas"])
        cluster_ls_area[cid] += ov["ls_area"]
        cluster_total_area[cid] += rec["area"]
        cluster_rgbs[cid].append((rec["area"], rec["scan_rgb"]))

    # Compute cluster-level Signal A (seam match) and Signal B (cross-reference)
    cluster_seam_winner: dict[int, dict[str, str] | None] = {}
    cluster_cross_winner: dict[int, dict[str, str] | None] = {}

    for cid, tot_a in cluster_total_area.items():
        # Area-weighted representative RGB for cluster
        ws = np.array([a for a, _ in cluster_rgbs[cid]], dtype=np.float64)
        rgbs = np.array([r for _, r in cluster_rgbs[cid]], dtype=np.float64)
        rep_rgb = tuple(int(round(x)) for x in np.average(rgbs, axis=0, weights=ws))
        c_family = classify_scan_color(rep_rgb)

        # Signal A at cluster level
        seam_total = sum(cluster_seam[cid].values())
        seam_unit = None
        if seam_total >= 0.002:
            compat_seam = Counter()
            for sym, slen in cluster_seam[cid].items():
                meta = ref.det_meta_by_sym.get(sym, {})
                if is_color_compatible(sym, meta.get("unit_name", ""), rep_rgb, c_family):
                    compat_seam[sym] += slen
            if compat_seam:
                top_s, top_len = compat_seam.most_common(1)[0]
                if top_len / seam_total > 0.50:
                    seam_unit = ref.resolve_unit_dict(top_s)
        cluster_seam_winner[cid] = seam_unit

        # Signal B at cluster level
        ls_frac = cluster_ls_area[cid] / tot_a if tot_a > 0 else 0.0
        c_unit, _ = _pick_from_bed_and_surf(
            ref, cluster_bed[cid], cluster_surf[cid], ls_frac, tot_a, rep_rgb, c_family
        )
        cluster_cross_winner[cid] = c_unit

    # Assign final unit per polygon
    source_str = (
        f"CV-vectorized from USGS NGMDB 1:24k scan ({quad_citation}) "
        f"+ WSGS 100k/500k unit cross-reference"
    )
    features: list[dict[str, Any]] = []

    for rec in poly_records:
        cid = rec["cluster_id"]
        geom = rec["geom"]
        area = rec["area"]
        scan_rgb = rec["scan_rgb"]
        family = rec["family"]
        ov = rec["overlaps"]

        cross_ref_100k = ov["surf_areas"].most_common(1)[0][0] if ov["surf_areas"] else None
        cross_ref_500k = ov["bed_areas"].most_common(1)[0][0] if ov["bed_areas"] else None
        ls_frac = ov["ls_area"] / area if area > 0 else 0.0

        chosen_unit: dict[str, str] | None = None
        confidence = "color_inferred"

        # Compute per-polygon Signal B first so we can guard against seam hijacking on large disjoint polygons
        poly_b_unit, _ = _pick_from_bed_and_surf(
            ref, ov["bed_areas"], ov["surf_areas"], ls_frac, area, scan_rgb, family
        )

        # 1. Per-polygon Signal A (direct seam contact with geology_detailed.geojson)
        poly_seam_total = sum(ov["seam_lengths"].values())
        if poly_seam_total >= 0.0012:
            compat_ps = Counter()
            for sym, slen in ov["seam_lengths"].items():
                meta = ref.det_meta_by_sym.get(sym, {})
                if is_color_compatible(sym, meta.get("unit_name", ""), scan_rgb, family):
                    compat_ps[sym] += slen
            if compat_ps:
                top_s, top_len = compat_ps.most_common(1)[0]
                if top_len / poly_seam_total > 0.50:
                    seam_cand = ref.resolve_unit_dict(top_s)
                    # Guard: if this is a large polygon (>2e-4 deg^2) that barely touches the seam
                    # (<15% of its perimeter) and Signal B unambiguously says a different sub-type
                    # (e.g. massive Camp Davis Qls barely touching LMS-1 Qg2 at northern tip), let Signal B win!
                    perim_frac = top_len / max(geom.length, 1e-6)
                    if (
                        poly_b_unit is not None
                        and area >= 2e-4
                        and perim_frac < 0.15
                        and unit_subtype(seam_cand["symbol"], seam_cand["unit_name"])
                        != unit_subtype(poly_b_unit["symbol"], poly_b_unit["unit_name"])
                    ):
                        chosen_unit = poly_b_unit
                        confidence = "cross_matched"
                    else:
                        chosen_unit = seam_cand
                        confidence = "seam_matched"

        # 2. Cluster-level Signal A (only refines when poly_b_unit is None OR agrees in exact sub-type!)
        if chosen_unit is None:
            c_seam = cluster_seam_winner[cid]
            if c_seam is not None and is_color_compatible(
                c_seam["symbol"], c_seam["unit_name"], scan_rgb, family
            ):
                if poly_b_unit is None:
                    chosen_unit = c_seam
                    confidence = "seam_matched"
                elif unit_subtype(c_seam["symbol"], c_seam["unit_name"]) == unit_subtype(
                    poly_b_unit["symbol"], poly_b_unit["unit_name"]
                ):
                    chosen_unit = c_seam
                    confidence = "seam_matched"

        if chosen_unit is None and poly_b_unit is not None:
            chosen_unit = poly_b_unit
            confidence = "cross_matched"

        # 3. Cluster-level Signal B fallback (rescues narrow creeks / small knolls missed by 500k)
        if chosen_unit is None:
            c_cross = cluster_cross_winner[cid]
            if c_cross is not None and is_color_compatible(
                c_cross["symbol"], c_cross["unit_name"], scan_rgb, family
            ):
                chosen_unit = c_cross
                confidence = "cross_matched"

        # 4. Nearby compatible 500k bedrock unit within ~650 m (for narrow bedrock outcrop slices
        #    slightly offset from 1:500k linework)
        if chosen_unit is None and family in ("blue", "green", "purple_magenta", "red_pink", "brown_dark"):
            near_sym = ref.nearest_compatible_bedrock(geom, scan_rgb, family, max_dist=0.006)
            if near_sym is not None:
                chosen_unit = ref.resolve_unit_dict(near_sym)
                confidence = "cross_matched"

        # 5. Signal C pure color-inferred fallback (e.g. thin Idaho sliver outside WSGS)
        if chosen_unit is None:
            fallback_meta = COLOR_INFERRED_UNITS.get(family, COLOR_INFERRED_UNITS["neutral_gray"])
            chosen_unit = ref.resolve_unit_dict(fallback_meta["symbol"], fallback_meta=fallback_meta)
            confidence = "color_inferred"

        props = {
            "symbol": chosen_unit["symbol"],
            "unit_name": chosen_unit["unit_name"],
            "unit_age": chosen_unit["unit_age"],
            "unit_description": chosen_unit["unit_description"],
            "color_hex": chosen_unit["color_hex"],
            "scan_color_hex": rgb_to_hex(scan_rgb),
            "scale": "1:24,000 (vectorized scan)",
            "source_tier": "vectorized_1_24k_scan",
            "quad_id": quad_id,
            "source": source_str,
            "unit_confidence": confidence,
            "cross_ref_100k": cross_ref_100k,
            "cross_ref_500k": cross_ref_500k,
        }
        features.append({"geom": geom, "properties": props})

    return dissolve_adjacent_same_symbol(features)


_CONF_RANK = {"seam_matched": 3, "cross_matched": 2, "color_inferred": 1}


def _drop_tiny_holes(poly: Polygon, min_hole_area: float = MIN_SLIVER_AREA_DEG2) -> Polygon:
    if not poly.interiors:
        return poly
    kept = [ring for ring in poly.interiors if Polygon(ring).area >= min_hole_area]
    if len(kept) == len(poly.interiors):
        return poly
    return Polygon(poly.exterior, kept)


def dissolve_adjacent_same_symbol(features: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Dissolve touching polygons within the same quad that share the exact same symbol,
    eliminating spurious internal paper-shading boundaries while preserving all real contacts."""
    by_sym: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for feat in features:
        by_sym[feat["properties"]["symbol"]].append(feat)

    out: list[dict[str, Any]] = []
    for sym, group in by_sym.items():
        if len(group) == 1:
            g1 = _drop_tiny_holes(group[0]["geom"]).simplify(SIMPLIFY_TOL_DEG, preserve_topology=True)
            if not g1.is_valid:
                g1 = make_valid(g1)
            for p in _extract_polygons(g1):
                if p.area >= MIN_SLIVER_AREA_DEG2:
                    out.append({"geom": p, "properties": group[0]["properties"]})
            continue
        merged = unary_union([item["geom"] for item in group])
        merged_polys = _extract_polygons(make_valid(merged))
        if not merged_polys:
            continue

        tree = STRtree([item["geom"] for item in group])
        for mp in merged_polys:
            mp = _drop_tiny_holes(mp)
            if mp.area < MIN_SLIVER_AREA_DEG2:
                continue
            mp = mp.simplify(SIMPLIFY_TOL_DEG, preserve_topology=True)
            if not mp.is_valid:
                mp = make_valid(mp)
            sub_polys = [
                _drop_tiny_holes(p)
                for p in _extract_polygons(mp)
                if p.area >= MIN_SLIVER_AREA_DEG2
            ]
            for sp in sub_polys:
                # Aggregate properties from constituent polygons overlapping sp
                hits = tree.query(sp)
                weights = []
                rgbs = []
                best_conf = "color_inferred"
                c100_w: Counter[str] = Counter()
                c500_w: Counter[str] = Counter()
                template_props = None
                best_w = -1.0
                for idx in hits:
                    item = group[idx]
                    g_orig = item["geom"]
                    if not g_orig.intersects(sp):
                        continue
                    ia = g_orig.intersection(sp).area
                    if ia <= 0:
                        continue
                    p = item["properties"]
                    weights.append(ia)
                    rgbs.append(hex_to_rgb(p["scan_color_hex"]))
                    if _CONF_RANK.get(p["unit_confidence"], 0) > _CONF_RANK.get(best_conf, 0):
                        best_conf = p["unit_confidence"]
                    if p.get("cross_ref_100k"):
                        c100_w[p["cross_ref_100k"]] += ia
                    if p.get("cross_ref_500k"):
                        c500_w[p["cross_ref_500k"]] += ia
                    if ia > best_w:
                        best_w = ia
                        template_props = p
                if template_props is None:
                    template_props = group[0]["properties"]
                    avg_rgb = hex_to_rgb(template_props["scan_color_hex"])
                else:
                    avg_rgb = tuple(
                        int(round(x))
                        for x in np.average(np.array(rgbs, dtype=np.float64), axis=0, weights=weights)
                    )
                new_props = dict(template_props)
                new_props["scan_color_hex"] = rgb_to_hex(avg_rgb)
                new_props["unit_confidence"] = best_conf
                new_props["cross_ref_100k"] = c100_w.most_common(1)[0][0] if c100_w else None
                new_props["cross_ref_500k"] = c500_w.most_common(1)[0][0] if c500_w else None
                out.append({"geom": sp, "properties": new_props})

    return out


# ---------------------------------------------------------------------------
# Stage 6: Geometry Hygiene & Vectorization
# ---------------------------------------------------------------------------

def _extract_polygons(g) -> list[Polygon]:
    if g is None or g.is_empty:
        return []
    if g.geom_type == "Polygon":
        return [g]
    if g.geom_type == "MultiPolygon":
        return [p for p in g.geoms if not p.is_empty]
    if g.geom_type == "GeometryCollection":
        out: list[Polygon] = []
        for sub in g.geoms:
            out.extend(_extract_polygons(sub))
        return out
    return []


def round_coords(obj: Any, decimals: int = COORD_DECIMALS) -> Any:
    if isinstance(obj, float):
        return round(obj, decimals)
    if isinstance(obj, list):
        return [round_coords(x, decimals) for x in obj]
    if isinstance(obj, tuple):
        return [round_coords(x, decimals) for x in obj]
    return obj


def clean_geojson_geom(g) -> dict[str, Any] | None:
    if g is None or g.is_empty:
        return None
    if not g.is_valid:
        g = make_valid(g)
    polys = _extract_polygons(g)
    if not polys:
        return None
    g = unary_union(polys) if len(polys) > 1 else polys[0]
    g = set_precision(g, 10 ** (-COORD_DECIMALS))
    if not g.is_valid:
        g = make_valid(g)
    polys = [p for p in _extract_polygons(g) if p.area >= MIN_SLIVER_AREA_DEG2]
    if not polys:
        return None
    g = unary_union(polys) if len(polys) > 1 else polys[0]
    m = mapping(g)
    rounded = {"type": m["type"], "coordinates": round_coords(m["coordinates"])}
    g2 = shape(rounded)
    if not g2.is_valid:
        g2 = make_valid(g2)
        polys2 = [p for p in _extract_polygons(g2) if p.area >= MIN_SLIVER_AREA_DEG2]
        if not polys2:
            return None
        g2 = unary_union(polys2) if len(polys2) > 1 else polys2[0]
        m2 = mapping(g2)
        rounded = {"type": m2["type"], "coordinates": round_coords(m2["coordinates"])}
    return rounded


def vectorize_quad_labels(
    label_map: np.ndarray,
    clean_rgb: np.ndarray,
    cluster_rgb: dict[int, tuple[int, int, int]],
    transform: Affine,
    uncovered_poly_wgs84,
) -> list[dict[str, Any]]:
    """Extract, reproject, simplify, clip, and measure scan RGB for every polygon."""
    valid_mask = label_map > 0
    records: list[dict[str, Any]] = []
    inv_transform = ~transform
    h, w = label_map.shape

    for geom_dict, val in shapes(label_map.astype(np.int32), mask=valid_mask, transform=transform):
        cid = int(val)
        if cid <= 0:
            continue
        g3857 = shape(geom_dict)
        if g3857.is_empty:
            continue

        # Reproject EPSG:3857 -> EPSG:4326 (keep exact pixel edges until after same-symbol dissolve!)
        g4326 = geom_to_4326(g3857)
        if not g4326.is_valid:
            g4326 = make_valid(g4326)

        # Clip strictly to (quad_box ∩ BBOX) - existing_detailed_union
        clipped = g4326.intersection(uncovered_poly_wgs84)
        if clipped.is_empty:
            continue

        for poly in _extract_polygons(clipped):
            if not poly.is_valid:
                poly = make_valid(poly)
                sub = _extract_polygons(poly)
                if not sub:
                    continue
                poly = max(sub, key=lambda p: p.area)
            if poly.area < MIN_SLIVER_AREA_DEG2:
                continue

            # Measure actual median scan RGB inside this polygon (fallback to cluster median)
            p3857 = geom_to_3857(poly)
            minx, miny, maxx, maxy = p3857.bounds
            c0, r0 = inv_transform * (minx, maxy)
            c1, r1 = inv_transform * (maxx, miny)
            ic0 = max(0, int(math.floor(c0)))
            ir0 = max(0, int(math.floor(r0)))
            ic1 = min(w, int(math.ceil(c1)))
            ir1 = min(h, int(math.ceil(r1)))
            scan_rgb = cluster_rgb[cid]
            if ic1 > ic0 and ir1 > ir0:
                sub_lbl = label_map[ir0:ir1, ic0:ic1] == cid
                if sub_lbl.sum() >= 60:
                    med = np.median(clean_rgb[ir0:ir1, ic0:ic1][sub_lbl], axis=0)
                    scan_rgb = (int(round(med[0])), int(round(med[1])), int(round(med[2])))

            records.append(
                {
                    "cluster_id": cid,
                    "geom": poly,
                    "area": poly.area,
                    "scan_rgb": scan_rgb,
                }
            )

    return records


# ---------------------------------------------------------------------------
# Stage 7: Visual QA Rendering (Side-by-Side 3-Panel PNGs)
# ---------------------------------------------------------------------------

def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def render_qa_comparison(
    out_path: Path,
    title: str,
    rgba: np.ndarray,
    seg_rgb: np.ndarray,
    features: list[dict[str, Any]],
    transform: Affine,
    crop_lonlat: tuple[float, float, float, float] | None = None,
    ref: ReferenceContext | None = None,
) -> None:
    """Render 3-panel side-by-side QA PNG:
      Left:   Raw z14 NGMDB scan
      Middle: Cleaned & segmented fills (cluster scan RGB)
      Right:  Final vectorized polygons (harmonized color_hex) + contact strokes + unit labels
    """
    QA_DIR.mkdir(parents=True, exist_ok=True)
    h, w = rgba.shape[:2]
    inv_t = ~transform

    if crop_lonlat is not None:
        mx0, my0 = TO_3857.transform(crop_lonlat[0], crop_lonlat[1])
        mx1, my1 = TO_3857.transform(crop_lonlat[2], crop_lonlat[3])
        c0, r0 = inv_t * (mx0, my1)
        c1, r1 = inv_t * (mx1, my0)
        x0 = max(0, int(round(c0)))
        y0 = max(0, int(round(r0)))
        x1 = min(w, int(round(c1)))
        y1 = min(h, int(round(r1)))
    else:
        x0, y0, x1, y1 = 0, 0, w, h

    cw, ch = x1 - x0, y1 - y0
    # Target panel width ~820 px so 3-panel PNG is ~2500 px wide (razor sharp, fast to read)
    scale = min(1.0, 820.0 / max(cw, 1))
    pw = max(1, int(round(cw * scale)))
    ph = max(1, int(round(ch * scale)))

    # Panel 1: Raw scan
    raw_crop = rgba[y0:y1, x0:x1, :3].copy()
    alpha_crop = rgba[y0:y1, x0:x1, 3]
    raw_crop[alpha_crop <= 128] = (242, 240, 234)
    p1 = Image.fromarray(raw_crop).resize((pw, ph), Image.Resampling.LANCZOS)

    # Panel 2: Cleaned & segmented fills
    seg_crop = seg_rgb[y0:y1, x0:x1].copy()
    seg_crop[alpha_crop <= 128] = (242, 240, 234)
    p2 = Image.fromarray(seg_crop).resize((pw, ph), Image.Resampling.LANCZOS)

    # Panel 3: Vectorized polygons + contact strokes + unit code labels
    p3 = Image.new("RGB", (pw, ph), (242, 240, 234))
    draw = ImageDraw.Draw(p3)

    def _to_panel_xy(coords_3857) -> list[tuple[float, float]]:
        pts = []
        for mx, my in coords_3857:
            c, r = inv_t * (mx, my)
            pts.append(((c - x0) * scale, (r - y0) * scale))
        return pts

    # Optionally underlay existing digital geology_detailed (softly faded) inside covered areas
    # so the seam alignment between existing digital & new vectorized polygons is visually verifiable!
    if ref is not None and crop_lonlat is not None:
        crop_box = box(*crop_lonlat)
        for idx in ref.det_tree.query(crop_box):
            dg = ref.det_geoms[idx]
            if not dg.intersects(crop_box):
                continue
            inter = dg.intersection(crop_box)
            base_rgb = hex_to_rgb(ref.det_props[idx].get("color_hex", "#D8D4C8"))
            # Softly lighten by 25% toward paper so existing digital is clearly distinct from vectorized
            faded = tuple(int(round(0.75 * c + 0.25 * 247)) for c in base_rgb)
            for poly in _extract_polygons(inter):
                p3857 = geom_to_3857(poly)
                ext = _to_panel_xy(p3857.exterior.coords)
                if len(ext) >= 3:
                    draw.polygon(ext, fill=faded, outline=(165, 160, 150))

    # Draw fills + contact strokes
    label_candidates: list[tuple[float, float, float, str, str]] = []
    for feat in features:
        g = feat["geom"]
        props = feat["properties"]
        fill_rgb = hex_to_rgb(props["color_hex"])
        for poly in _extract_polygons(g):
            p3857 = geom_to_3857(poly)
            ext = _to_panel_xy(p3857.exterior.coords)
            if len(ext) >= 3:
                draw.polygon(ext, fill=fill_rgb, outline=(48, 44, 38))
            for hole in p3857.interiors:
                h_pts = _to_panel_xy(hole.coords)
                if len(h_pts) >= 3:
                    draw.line(h_pts, fill=(48, 44, 38), width=1)
            # Label placement
            rp = p3857.representative_point()
            c, r = inv_t * (rp.x, rp.y)
            px = (c - x0) * scale
            py = (r - y0) * scale
            if 12 <= px <= pw - 12 and 12 <= py <= ph - 12:
                # Approximate pixel area in panel
                px_area = (p3857.area / (Z14_RES ** 2)) * (scale ** 2)
                if px_area >= 950:
                    label_candidates.append(
                        (px_area, px, py, props["symbol"], props["unit_confidence"])
                    )

    # Draw crisp non-overlapping unit labels (largest polygons first)
    label_candidates.sort(key=lambda t: t[0], reverse=True)
    font_lbl = _load_font(12)
    placed_boxes: list[tuple[float, float, float, float]] = []
    for _, px, py, sym, conf in label_candidates:
        bb = draw.textbbox((0, 0), sym, font=font_lbl)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        bx0, by0 = px - tw / 2 - 2, py - th / 2 - 1
        bx1, by1 = px + tw / 2 + 2, py + th / 2 + 1
        if any(not (bx1 < ox0 or bx0 > ox1 or by1 < oy0 or by0 > oy1) for ox0, oy0, ox1, oy1 in placed_boxes):
            continue
        placed_boxes.append((bx0, by0, bx1, by1))
        # Subtle white halo for readability
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            draw.text((px - tw / 2 + dx, py - th / 2 + dy), sym, fill=(250, 249, 245), font=font_lbl)
        txt_col = (22, 26, 30) if conf != "color_inferred" else (120, 48, 28)
        draw.text((px - tw / 2, py - th / 2), sym, fill=txt_col, font=font_lbl)

    # Assemble 3-panel canvas with header strip
    header_h = 46
    gap = 12
    total_w = pw * 3 + gap * 2 + 24
    total_h = header_h + ph + 16
    out_img = Image.new("RGB", (total_w, total_h), (247, 246, 242))
    out_draw = ImageDraw.Draw(out_img)
    font_hdr = _load_font(16)
    font_sub = _load_font(13)

    out_draw.text((14, 6), title, fill=(28, 30, 34), font=font_hdr)
    panel_titles = [
        "1. Raw z14 USGS NGMDB Scan (mvCache24K)",
        "2. Ink/Contour Removed + Segmented Fills",
        "3. Vectorized Polygons + Harmonized Palette + Units",
    ]
    for i, (panel, ptitle) in enumerate(zip((p1, p2, p3), panel_titles)):
        ox = 12 + i * (pw + gap)
        out_draw.text((ox, 27), ptitle, fill=(72, 74, 78), font=font_sub)
        out_img.paste(panel, (ox, header_h))
        out_draw.rectangle([ox, header_h, ox + pw - 1, header_h + ph - 1], outline=(180, 176, 168), width=1)

    out_img.save(out_path, format="PNG", optimize=True)
    print(f"  [qa] saved {out_path} ({total_w}x{total_h})")


# ---------------------------------------------------------------------------
# Main Driver
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="CV vectorize USGS NGMDB 1:24k analog geologic quads.")
    parser.add_argument("--fetch-only", action="store_true", help="Only fetch & cache z14 tiles.")
    parser.add_argument("--workers", type=int, default=6, help="Concurrent tile fetch workers.")
    args = parser.parse_args()

    t_start = time.time()
    fetch_all_bbox_tiles(BBOX, workers=args.workers)
    if args.fetch_only:
        return

    print("[ref] loading geology_detailed, surficial_100k, bedrock_500k, landslides, legend...")
    ref = ReferenceContext()

    all_geojson_features: list[dict[str, Any]] = []
    quad_summary: list[dict[str, Any]] = []
    skipped_covered: list[str] = []
    skipped_monochrome: list[dict[str, Any]] = []
    skipped_blank: list[str] = []
    confidence_counts: Counter[str] = Counter()

    # QA specs: quad_id -> (filename, title, optional crop_lonlat)
    qa_specs: dict[str, tuple[str, str, tuple[float, float, float, float] | None]] = {
        "GQ-793 Teton Pass": (
            "qa_gq793_wilson_fallcreek.png",
            "GQ-793 Teton Pass — Wilson West & Upper Fall Creek (1:24,000 CV Vectorization QA)",
            (-111.000, 43.375, -110.875, 43.500),
        ),
        "GQ-705 Munger Mountain": (
            "qa_gq705_munger_fallcreek.png",
            "GQ-705 Munger Mountain — Lower Fall Creek Rd & South Park W (1:24,000 CV Vectorization QA)",
            (-110.875, 43.275, -110.750, 43.375),
        ),
        "GQ-1160 Camp Davis": (
            "qa_gq1160_campdavis_hoback.png",
            "GQ-1160 Camp Davis — Hoback Junction & Snake River Canyon (1:24,000 CV Vectorization QA)",
            (-110.750, 43.255, -110.625, 43.370),
        ),
    }

    for j in range(len(LAT_EDGES) - 1):
        lat0, lat1 = LAT_EDGES[j], LAT_EDGES[j + 1]
        for i in range(len(LON_EDGES) - 1):
            lon0, lon1 = LON_EDGES[i], LON_EDGES[i + 1]
            meta = QUAD_CATALOG[(i, j)]
            quad_id = meta["quad_id"]
            citation = meta["citation"]

            cell = box(lon0, lat0, lon1, lat1).intersection(BBOX_POLY)
            covered_area = cell.intersection(ref.det_union).area
            covered_frac = covered_area / cell.area if cell.area > 0 else 1.0

            if covered_frac > 0.98:
                skipped_covered.append(f"{quad_id} ({covered_frac*100:.1f}% covered)")
                continue

            uncovered_poly = make_valid(cell.difference(ref.det_union))
            if uncovered_poly.is_empty or uncovered_poly.area < 1e-6:
                skipped_covered.append(f"{quad_id} (no uncovered area)")
                continue

            rgba, transform, _ = stitch_quad_rgba((lon0, lat0, lon1, lat1))
            is_blank, passes, pct_col, mean_sat, chroma_p90, n_valid = check_monochrome_gate(
                rgba, uncovered_poly, transform
            )
            if is_blank:
                print(f"[skip-blank] {quad_id}: valid_uncov_px={n_valid}")
                skipped_blank.append(quad_id)
                continue
            if not passes:
                print(
                    f"[skip-mono]  {quad_id}: pct_colored={pct_col:.3f}, mean_sat={mean_sat:.1f}, "
                    f"chroma_p90={chroma_p90:.1f} (monochrome gate)"
                )
                skipped_monochrome.append(
                    {
                        "quad_id": quad_id,
                        "pct_colored": round(pct_col, 3),
                        "mean_sat": round(mean_sat, 1),
                        "chroma_p90": round(chroma_p90, 1),
                    }
                )
                continue

            t_q = time.time()
            print(
                f"[process]    {quad_id}: uncovered={(1-covered_frac)*100:.1f}%, "
                f"pct_colored={pct_col:.3f}, mean_sat={mean_sat:.1f}, shape={rgba.shape[1]}x{rgba.shape[0]}"
            )
            clean_rgb, label_map, seg_rgb, cluster_rgb = clean_and_segment_quad(
                rgba, uncovered_poly, transform, covered_frac
            )
            poly_records = vectorize_quad_labels(
                label_map, clean_rgb, cluster_rgb, transform, uncovered_poly
            )
            identified = identify_quad_polygons(ref, quad_id, citation, poly_records)

            # Serialize & verify geometry hygiene
            kept = 0
            q_conf: Counter[str] = Counter()
            q_syms: Counter[str] = Counter()
            for item in identified:
                g_json = clean_geojson_geom(item["geom"])
                if g_json is None:
                    continue
                props = item["properties"]
                all_geojson_features.append(
                    {
                        "type": "Feature",
                        "properties": props,
                        "geometry": g_json,
                    }
                )
                kept += 1
                q_conf[props["unit_confidence"]] += 1
                confidence_counts[props["unit_confidence"]] += 1
                q_syms[props["symbol"]] += 1

            print(
                f"  -> {kept} polygons, {len(cluster_rgb)} merged clusters, "
                f"conf={dict(q_conf)}, top_syms={q_syms.most_common(6)} ({time.time()-t_q:.1f}s)"
            )
            quad_summary.append(
                {
                    "quad_id": quad_id,
                    "polygons": kept,
                    "clusters": len(cluster_rgb),
                    "pct_colored": round(pct_col, 3),
                    "mean_sat": round(mean_sat, 1),
                    "confidence": dict(q_conf),
                    "top_symbols": [s for s, _ in q_syms.most_common(6)],
                }
            )

            if quad_id in qa_specs:
                fname, title, crop_ll = qa_specs[quad_id]
                render_qa_comparison(
                    QA_DIR / fname,
                    title,
                    rgba,
                    seg_rgb,
                    identified,
                    transform,
                    crop_lonlat=crop_ll,
                    ref=ref,
                )

    fc = {
        "type": "FeatureCollection",
        "name": "geology_analog_vectorized",
        "metadata": {
            "bbox": list(BBOX),
            "source_service": "USGS NGMDB mvCache24K (z14)",
            "scale": "1:24,000 (vectorized scan)",
            "total_features": len(all_geojson_features),
            "quads_processed": quad_summary,
            "skipped_monochrome": skipped_monochrome,
            "skipped_blank": skipped_blank,
            "confidence_breakdown": dict(confidence_counts),
        },
        "features": all_geojson_features,
    }

    OUTPUT_GEOJSON.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = OUTPUT_GEOJSON.with_suffix(".tmp")
    tmp_out.write_text(json.dumps(fc, separators=(",", ":")))
    tmp_out.replace(OUTPUT_GEOJSON)
    size_bytes = OUTPUT_GEOJSON.stat().st_size

    print("\n================ SUMMARY ================")
    print(f"Output: {OUTPUT_GEOJSON} ({size_bytes / 1024 / 1024:.2f} MB, {len(all_geojson_features)} polygons)")
    print(f"Confidence breakdown: {dict(confidence_counts)}")
    print(f"Skipped covered (>98%): {len(skipped_covered)}")
    print(f"Skipped blank: {skipped_blank}")
    print(f"Skipped monochrome: {skipped_monochrome}")
    for qs in quad_summary:
        print(
            f"  {qs['quad_id']:26s} polys={qs['polygons']:4d} clusters={qs['clusters']:2d} "
            f"conf={qs['confidence']} top={qs['top_symbols']}"
        )
    print(f"Total elapsed: {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
