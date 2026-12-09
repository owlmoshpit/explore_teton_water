#!/usr/bin/env python3
"""
112-Year Holistic Jackson Hole Valley 3D GPU Contaminant Transport Model
(1915-2026 Historical + 2027-2036 Scenario A/B + Downtown Dewatering 150/400 GPM)

Runs on NVIDIA RTX PRO 5000 Blackwell (CUDA PyTorch) using 2-Half VRAM streaming
(< 4.1 GiB peak VRAM):
  - Half 1 (1915 Q1 .. 1978 Q4, 256 SPs): gpu_flow_1915_1978_256sp.npz
  - Half 2 (1979 Q1 .. 2036 Q4, 232 SPs): gpu_flow_233sp.npz[1:233]

Architecture (Carbon Approved 112-Year Contract):
  1. Zero-Dilution Peak-Preserving Sub-Model Fusion (np.maximum.at) onto
     360x480 EPSG:3857 grid (dx=dy=142.0 m):
       - gpu_pfas_3d.npz         (1979-2036; strictly 0.0 for 1915-1978; -30% Scen B)
       - gpu_south_park_n.npz    (1990-2036 NO3 L1/L2/alg-L3/WS & NH3 L1=WS)
       - gpu_fish_creek_n.npz    (1995-2036 strip 0.14 mg/L bg; L1=max(l1a,l1b), L2, L3, WS)
       - gpu_jackson_benzene.npz (collinear ramp 1986..2000: clamp(0.02+0.07*(yr-1986),0,1),
                                  S0 1,040 ppb + S1 150 GPM + S2 400 GPM + Scen B -90%)
  2. Single-Pass Multi-Species 2-Half 3D GPU RWPT (1915-2036 A/B) with per-particle
     mass weights (pw), fixed-lifetime FIFO ring-pools for decaying species, mass-weighted
     multi-era stratification for conservative species, k_wet dry-L1 terrace fix
     (asserting dry_stalled_max == 0), and pre-submodel bridge fade-out to 0.0 by 1996
     for 100.0% calibrated 1996-2036 zero-dilution parity.
  3. Exact Raw Uncompressed Binary Export:
       - Tier 1: data/valley_plumes_2026_init.bin (VPL1, snapshot step 111 = 2026)
       - Tier 2: data/plumes/hist_<name>.bin (VPH1, 132 steps std / 134 benzene, t_fork=112)
       - Summary: data/valley_30yr_summary.json (backward-compatible + 112-yr fields)
"""

from __future__ import annotations

import argparse
import gc
import gzip
import json
import math
import struct
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from build_compact_valley_plumes import (  # noqa: E402
    VPH2_N_STEPS_BZ,
    VPH2_N_STEPS_STD,
    VPH2_T_2026_IDX,
    VPH2_T_FORK_IDX,
    write_tier2_vph2,
)

import numpy as np
from pyproj import Transformer
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from shapely.geometry import Point, Polygon
import torch

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
VALLEY1915_DIR = Path("/hd2/cache/powjh-water-map/valley1915")
MF6_DIR = Path("/hd2/cache/powjh-water-map/mf6")
GPU_DIR = MF6_DIR / "gpu"
DATA_DIR = Path("/srv/work/powjh-water-map/data")
PLUMES_DIR = DATA_DIR / "plumes"

CATALOG_1915_JSON = VALLEY1915_DIR / "sources_catalog_1915.json"
RESEARCH_1915_JSON = VALLEY1915_DIR / "historical_research_1915_2026.json"
GRID_NPZ = MF6_DIR / "grid_3d.npz"
FLOW_HALF1_NPZ = GPU_DIR / "gpu_flow_1915_1978_256sp.npz"
FLOW_HALF1_QA_JSON = GPU_DIR / "gpu_flow_1915_1978_qa.json"
FLOW_HALF2_NPZ = GPU_DIR / "gpu_flow_233sp.npz"

FC_NPZ = GPU_DIR / "gpu_fish_creek_n.npz"
SP_NPZ = GPU_DIR / "gpu_south_park_n.npz"
PF_NPZ = GPU_DIR / "gpu_pfas_3d.npz"
BZ_NPZ = GPU_DIR / "gpu_jackson_benzene.npz"

FC_JSON = DATA_DIR / "gpu_fish_creek_n.json"
SP_JSON = DATA_DIR / "gpu_south_park_n.json"
PF_JSON = DATA_DIR / "gpu_pfas_3d.json"
BZ_JSON = DATA_DIR / "gpu_jackson_benzene.json"

WELLS_GEOJSON = DATA_DIR / "wells.geojson"
WQ_GEOJSON = DATA_DIR / "wq_stations.geojson"
IMPAIRED_GEOJSON = DATA_DIR / "impaired_streams.geojson"

OUT_INIT_BIN = DATA_DIR / "valley_plumes_2026_init.bin"
OUT_SUMMARY_JSON = DATA_DIR / "valley_30yr_summary.json"

# ---------------------------------------------------------------------------
# Shared Contract Constants (MUST MATCH TO THE BYTE)
# ---------------------------------------------------------------------------
NX = 360
NY = 480
N_PIX = NX * NY  # 172,800
DX = 142.0
DY = 142.0
X_MIN_3857 = -12351360.0
X_MAX_3857 = -12300240.0
Y_MIN_3857 = 5349000.0
Y_MAX_3857 = 5417160.0
WGS84_BOUNDS = [[43.2427882, -110.9541547], [43.6871832, -110.4949359]]

MEAN_LAT_RAD = math.radians(43.465)
PIXEL_GROUND_M = DX * math.cos(MEAN_LAT_RAD)  # ~103.05 m
PIXEL_AREA_KM2 = (PIXEL_GROUND_M ** 2) / 1e6  # ~0.010620 km^2
M_TO_FT = 3.280839895

# Exact cid order (0..5)
CONTAMINANTS: list[dict[str, Any]] = [
    {"cid": 0, "id": "nitrate",    "label": "Nitrate (NO3-N excess)", "unit": "mg/L NO3-N", "c_min": 0.05, "c_max": 100.0,  "c_adv": 2.0,  "c_mcl": 10.0},
    {"cid": 1, "id": "pfas",       "label": "PFAS (PFOS+PFOA)",       "unit": "ppt",        "c_min": 0.10, "c_max": 1000.0, "c_adv": 0.5,  "c_mcl": 4.0},
    {"cid": 2, "id": "ammonia",    "label": "Ammonia (NH3-N)",        "unit": "mg/L NH3-N", "c_min": 0.02, "c_max": 50.0,   "c_adv": 0.10, "c_mcl": 0.50},
    {"cid": 3, "id": "benzene",    "label": "Benzene (BTEX)",         "unit": "ppb",        "c_min": 0.10, "c_max": 2500.0, "c_adv": 1.0,  "c_mcl": 5.0},
    {"cid": 4, "id": "pesticides", "label": "Pesticides / Turf",      "unit": "ppb",        "c_min": 0.01, "c_max": 200.0,  "c_adv": 0.20, "c_mcl": 1.0},
    {"cid": 5, "id": "ecoli",      "label": "E. coli / Pathogens",    "unit": "CFU/100mL",  "c_min": 0.10, "c_max": 1000.0, "c_adv": 1.0,  "c_mcl": 126.0},
]

# 112-Year Timeline Contract:
#   0..111 = 1915..2026 (tag=0)
# 112..121 = 2027..2036 Baseline A (tag=1)
# 122..131 = 2027..2036 Mitigated B (tag=2)
# Benzene only: 132 = 2026 Dewatering 150 GPM (tag=3), 133 = 2026 Dewatering 400 GPM (tag=4)
START_YEAR = 1915
END_YEAR = 2026
PROJ_END_YEAR = 2036
N_STEPS_STD = 132
N_STEPS_BZ = 134
T_FORK_IDX = 112
T_2026_IDX = 111
HIST_YEARS = list(range(START_YEAR, END_YEAR + 1))    # 112 years (slots 0..111)
PROJ_YEARS = list(range(END_YEAR + 1, PROJ_END_YEAR + 1))  # 10 years (112..121 A, 122..131 B)

# Global RWPT step grid (dt = 10.0 d, 9 steps/quarter)
DT_STD = 10.0
STEPS_PER_Q = 9
N_Q_HALF1 = 256  # 1915 Q1 .. 1978 Q4
N_Q_HALF2 = 232  # 1979 Q1 .. 2036 Q4
N_Q_TOTAL = N_Q_HALF1 + N_Q_HALF2  # 488
N_STEPS_HALF1 = N_Q_HALF1 * STEPS_PER_Q  # 2,304
N_STEPS_HALF2 = N_Q_HALF2 * STEPS_PER_Q  # 2,088
N_STEPS_TOTAL = N_Q_TOTAL * STEPS_PER_Q  # 4,392
FORK_QI_GLOBAL = (2027 - START_YEAR) * 4  # 448 (Half 2 local qi = 192)
FORK_STEP_GLOBAL = FORK_QI_GLOBAL * STEPS_PER_Q  # 4,032

# Hydrogeologic lookup tables by MF6 zone (0..9) matching audited sub-models
ZONE_NE = np.array([0.24, 0.24, 0.24, 0.24, 0.15, 0.10, 0.05, 0.30, 0.24, 0.05], dtype=np.float32)
ZONE_VVAD = np.array([0.80, 0.80, 0.80, 0.80, 0.30, 0.15, 0.15, 1.00, 0.80, 0.15], dtype=np.float32)
D_MOL_M2D = 5.0e-5
SEED = 20261209


def align4(n: int) -> int:
    return (n + 3) & ~3


def quantize_log10(c: np.ndarray, c_min: float, c_max: float, active_mask: np.ndarray) -> np.ndarray:
    """Exact contract log10 uint8 quantization: 0 = < c_min or inactive, 1..255 log10."""
    lmin = math.log10(c_min)
    lspan = math.log10(c_max) - lmin
    out = np.zeros(c.shape, dtype=np.uint8)
    valid = active_mask & np.isfinite(c) & (c >= c_min)
    if np.any(valid):
        lv = np.log10(np.clip(c[valid], c_min, c_max))
        q = np.rint(1.0 + 254.0 * (lv - lmin) / lspan)
        out[valid] = np.clip(q, 1, 255).astype(np.uint8)
    return out


def encode_sparse_rle(q_2d: np.ndarray) -> tuple[bytes, int]:
    """Pack contiguous nonzero runs as uint24_le start_pix + uint8 run_len (<=255) + uint8[run_len]."""
    flat = q_2d.reshape(-1)
    nz = flat > 0
    if not np.any(nz):
        return b"", 0
    padded = np.empty(flat.size + 2, dtype=np.uint8)
    padded[0] = 0
    padded[1:-1] = nz
    padded[-1] = 0
    diff = np.diff(padded.astype(np.int8))
    starts = np.nonzero(diff == 1)[0]
    ends = np.nonzero(diff == -1)[0]

    parts: list[bytes] = []
    n_runs = 0
    for s, e in zip(starts.tolist(), ends.tolist()):
        cur = s
        while cur < e:
            rlen = min(255, e - cur)
            parts.append(bytes((cur & 0xFF, (cur >> 8) & 0xFF, (cur >> 16) & 0xFF, rlen)))
            parts.append(flat[cur:cur + rlen].tobytes())
            cur += rlen
            n_runs += 1
    return b"".join(parts), n_runs


# ---------------------------------------------------------------------------
# Grid Mapping & Sub-Model Zero-Dilution Helpers
# ---------------------------------------------------------------------------
def compute_valley_well_screen_weights(
    UX: np.ndarray,
    UY: np.ndarray,
    active: np.ndarray,
    tr_wgs_utm: Transformer,
) -> np.ndarray:
    """Compute local (w0, w1, w2) well-screen depth weights across L1/L2/L3 from real WSEO wells."""
    with open(WELLS_GEOJSON) as f:
        wg = json.load(f)
    wx, wy, wlay = [], [], []
    for ft in wg["features"]:
        p = ft["properties"]
        d_ft = p.get("total_depth_ft")
        if d_ft is None or float(d_ft) <= 0:
            continue
        lon, lat = ft["geometry"]["coordinates"][:2]
        ux, uy = tr_wgs_utm.transform(lon, lat)
        wx.append(ux)
        wy.append(uy)
        d_m = float(d_ft) * 0.3048
        if d_m < 22.0:
            wlay.append(0)
        elif d_m < 45.0:
            wlay.append(1)
        else:
            wlay.append(2)
    pts = np.column_stack([wx, wy])
    wlay_arr = np.array(wlay, dtype=np.int32)
    tree = cKDTree(pts)

    w = np.zeros((3, NY, NX), dtype=np.float32)
    w[0] = 0.50
    w[1] = 0.35
    w[2] = 0.15

    act_idx = np.nonzero(active)
    q_pts = np.column_stack([UX[act_idx], UY[act_idx]])
    dists, idxs = tree.query(q_pts, k=16)
    inv_d = 1.0 / np.maximum(dists, 150.0)
    lay_k = wlay_arr[idxs]
    wsum = inv_d.sum(axis=1)
    for k in range(3):
        wk = (inv_d * (lay_k == k)).sum(axis=1) / np.maximum(wsum, 1e-6)
        prior = 0.50 if k == 0 else (0.35 if k == 1 else 0.15)
        w[k][act_idx] = (0.80 * wk + 0.20 * prior).astype(np.float32)
    w /= np.maximum(w.sum(axis=0, keepdims=True), 1e-6)
    return w


def build_grid_mapping(grid: Any) -> dict[str, Any]:
    """Map EPSG:3857 360x480 grid <-> EPSG:26912 MF6 grid & precompute bitset + l1_botm_ft_x2."""
    xc = grid["xc"].astype(np.float64)
    yc = grid["yc"].astype(np.float64)
    dx_mf = float(xc[1] - xc[0])
    dy_mf = float(yc[0] - yc[1])
    idom0 = grid["idomain"][0]
    botm0 = grid["botm_m"][0].astype(np.float32)
    zone0 = grid["zone_id"][0]

    tr_3857_utm = Transformer.from_crs("EPSG:3857", "EPSG:26912", always_xy=True)
    tr_utm_3857 = Transformer.from_crs("EPSG:26912", "EPSG:3857", always_xy=True)
    tr_wgs_utm = Transformer.from_crs("EPSG:4326", "EPSG:26912", always_xy=True)
    tr_wgs_3857 = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
    tr_3857_wgs = Transformer.from_crs("EPSG:3857", "EPSG:4326", always_xy=True)

    mx = X_MIN_3857 + (np.arange(NX, dtype=np.float64) + 0.5) * DX
    my = Y_MAX_3857 - (np.arange(NY, dtype=np.float64) + 0.5) * DY
    MX, MY = np.meshgrid(mx, my)
    UX, UY = tr_3857_utm.transform(MX, MY)
    LON, LAT = tr_3857_wgs.transform(MX, MY)

    c_mf = np.round((UX - xc[0]) / dx_mf).astype(np.int64)
    r_mf = np.round((yc[0] - UY) / dy_mf).astype(np.int64)
    in_mf = (r_mf >= 0) & (r_mf < len(yc)) & (c_mf >= 0) & (c_mf < len(xc))

    active = np.zeros((NY, NX), dtype=bool)
    active[in_mf] = idom0[r_mf[in_mf], c_mf[in_mf]] > 0

    active_flat = active.reshape(-1)
    bitset = np.packbits(active_flat.astype(np.uint8), bitorder="little").tobytes()
    assert len(bitset) == N_PIX // 8 == 21600

    n_active = int(active_flat.sum())
    act_r_mf = r_mf.reshape(-1)[active_flat]
    act_c_mf = c_mf.reshape(-1)[active_flat]
    botm_act_m = botm0[act_r_mf, act_c_mf]
    l1_botm_ft_x2 = np.clip(np.rint(botm_act_m * M_TO_FT * 2.0), 0, 65535).astype("<u2")

    UX_mf, UY_mf = np.meshgrid(xc, yc)
    MX_mf, MY_mf = tr_utm_3857.transform(UX_mf, UY_mf)
    c38 = np.floor((MX_mf - X_MIN_3857) / DX).astype(np.int64)
    r38 = np.floor((Y_MAX_3857 - MY_mf) / DY).astype(np.int64)
    ok_mf238 = (r38 >= 0) & (r38 < NY) & (c38 >= 0) & (c38 < NX)
    mf_to_p38 = np.full(UX_mf.shape, -1, dtype=np.int64)
    p_cand = r38[ok_mf238] * NX + c38[ok_mf238]
    mf_to_p38[ok_mf238] = np.where(active_flat[p_cand], p_cand, -1)

    zone_38 = np.zeros((NY, NX), dtype=np.int16)
    zone_38[in_mf] = zone0[r_mf[in_mf], c_mf[in_mf]]
    alluv_38 = active & np.isin(zone_38, [1, 2, 3, 7, 8])

    ws_weights = compute_valley_well_screen_weights(UX, UY, active, tr_wgs_utm)

    return {
        "active": active,
        "active_flat": active_flat,
        "n_active": n_active,
        "bitset": bitset,
        "l1_botm_ft_x2": l1_botm_ft_x2,
        "r_mf": r_mf,
        "c_mf": c_mf,
        "in_mf": in_mf,
        "UX": UX,
        "UY": UY,
        "LON": LON,
        "LAT": LAT,
        "mf_to_p38": mf_to_p38,
        "zone_38": zone_38,
        "alluv_38": alluv_38,
        "ws_weights": ws_weights,
        "tr_3857_utm": tr_3857_utm,
        "tr_utm_3857": tr_utm_3857,
        "tr_wgs_utm": tr_wgs_utm,
        "tr_wgs_3857": tr_wgs_3857,
    }


def compute_invariant_reference_wt(grid: Any, gmap: dict[str, Any]) -> dict[str, np.ndarray]:
    """
    Compute d_vad_ft_2d and v_pore_38 from gpu_flow_233sp.npz['h_l1'][168:192]
    strictly identically to run_gpu_valley_30yr.py so 1996-2036 concentration
    denominators and E. coli vadose attenuation are 100.0% invariant!
    """
    top_m = grid["top_m"].astype(np.float32)
    botm_m = grid["botm_m"].astype(np.float32)
    zone_id = grid["zone_id"].astype(np.int64)
    nrow, ncol = top_m.shape

    with np.load(FLOW_HALF2_NPZ) as f2:
        h_recent_raw = f2["h_l1"][168:192].astype(np.float32)

    fin_mask = np.isfinite(h_recent_raw)
    fin_cnt = fin_mask.sum(axis=0)
    h_sum = np.where(fin_mask, h_recent_raw, 0.0).sum(axis=0)
    h_recent = np.where(fin_cnt > 0, h_sum / np.maximum(fin_cnt, 1), botm_m[0] + 8.0).astype(np.float32)

    d_vad_m_2d = np.clip(top_m - h_recent, 0.0, 200.0)
    d_vad_ft_2d = (d_vad_m_2d * M_TO_FT).astype(np.float32)

    r_mf = np.clip(gmap["r_mf"], 0, nrow - 1)
    c_mf = np.clip(gmap["c_mf"], 0, ncol - 1)
    ne_rep = np.maximum(ZONE_NE[np.clip(zone_id[:3], 0, 9)], 0.15)
    dz1 = np.clip(np.minimum(top_m, h_recent) - botm_m[0], 6.0, 60.0)
    dz2 = np.clip(botm_m[0] - botm_m[1], 8.0, 60.0)
    dz3 = np.clip(botm_m[1] - botm_m[2], 10.0, 80.0)
    area_pix_m2 = PIXEL_GROUND_M ** 2
    v_pore_38 = np.zeros((3, NY, NX), dtype=np.float32)
    v_pore_38[0] = area_pix_m2 * dz1[r_mf, c_mf] * ne_rep[0, r_mf, c_mf]
    v_pore_38[1] = area_pix_m2 * dz2[r_mf, c_mf] * ne_rep[1, r_mf, c_mf]
    v_pore_38[2] = area_pix_m2 * dz3[r_mf, c_mf] * ne_rep[2, r_mf, c_mf]
    assert np.isfinite(v_pore_38).all() and (v_pore_38 > 0).all()

    riv_cells = grid["riv_cells"]
    riv_mask_2d = np.zeros((nrow, ncol), dtype=bool)
    riv_mask_2d[riv_cells[:, 0].astype(np.int64), riv_cells[:, 1].astype(np.int64)] = True

    return {
        "d_vad_ft_2d": d_vad_ft_2d,
        "v_pore_38": v_pore_38,
        "riv_mask_2d": riv_mask_2d,
    }


def build_submodel_p38_map(
    xc_sub: np.ndarray,
    yc_sub: np.ndarray,
    tr_utm_3857: Transformer,
    active_flat: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (valid_sub_flat_idx, target_p38_idx) for zero-dilution np.maximum.at fusion."""
    UX, UY = np.meshgrid(xc_sub, yc_sub)
    MX, MY = tr_utm_3857.transform(UX, UY)
    c38 = np.floor((MX - X_MIN_3857) / DX).astype(np.int64)
    r38 = np.floor((Y_MAX_3857 - MY) / DY).astype(np.int64)
    ok = (r38 >= 0) & (r38 < NY) & (c38 >= 0) & (c38 < NX)
    p38 = np.full(UX.shape, -1, dtype=np.int64)
    p_cand = r38[ok] * NX + c38[ok]
    p38[ok] = np.where(active_flat[p_cand], p_cand, -1)
    flat_p = p38.reshape(-1)
    valid = np.nonzero(flat_p >= 0)[0]
    return valid, flat_p[valid]


def max_pool_sub_to_3857(
    dst_2d: np.ndarray,
    src_2d: np.ndarray,
    valid_sub: np.ndarray,
    target_p38: np.ndarray,
) -> None:
    """In-place peak-preserving max-pool of a sub-model 2D grid onto 360x480 EPSG:3857."""
    dst_flat = dst_2d.reshape(-1)
    src_vals = src_2d.reshape(-1)[valid_sub].astype(np.float32)
    np.maximum.at(dst_flat, target_p38, src_vals)


def sample_polygon_utm_cells(
    coords_lonlat: list[list[float]],
    tr_wgs_utm: Transformer,
    xc: np.ndarray,
    yc: np.ndarray,
    idom0: np.ndarray,
    extra_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Return active MF6 UTM (x, y) coordinates inside a WGS84 polygon."""
    poly_utm = Polygon([tr_wgs_utm.transform(lon, lat) for lon, lat in coords_lonlat])
    minx, miny, maxx, maxy = poly_utm.bounds
    c0 = max(0, int(np.floor((minx - xc[0]) / 100.0)))
    c1 = min(len(xc) - 1, int(np.ceil((maxx - xc[0]) / 100.0)))
    r0 = max(0, int(np.floor((yc[0] - maxy) / 100.0)))
    r1 = min(len(yc) - 1, int(np.ceil((yc[0] - miny) / 100.0)))
    pts = []
    for r in range(r0, r1 + 1):
        for c in range(c0, c1 + 1):
            if idom0[r, c] > 0 and (extra_mask is None or extra_mask[r, c]):
                if poly_utm.contains(Point(xc[c], yc[r])):
                    pts.append((xc[c], yc[r]))
    if not pts:
        # Fallback without extra_mask if restricted mask was empty
        if extra_mask is not None:
            return sample_polygon_utm_cells(coords_lonlat, tr_wgs_utm, xc, yc, idom0, None)
        cx, cy = poly_utm.centroid.x, poly_utm.centroid.y
        pts.append((cx, cy))
    return np.array(pts, dtype=np.float64)


# ---------------------------------------------------------------------------
# GPU Trilinear Velocity & Wet-Layer Helpers
# ---------------------------------------------------------------------------
def trilinear_vel_4(
    vel_sp: torch.Tensor,
    cf: torch.Tensor,
    rf: torch.Tensor,
    kf: torch.Tensor,
    nrow: int,
    ncol: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """8-corner trilinear velocity interpolation with dry/inactive corner masking."""
    c0 = torch.floor(cf).clamp(0, ncol - 2).to(torch.int64)
    r0 = torch.floor(rf).clamp(0, nrow - 2).to(torch.int64)
    k0 = torch.floor(kf).clamp(0, 4).to(torch.int64)
    fc = (cf - c0.float()).clamp(0.0, 1.0)
    fr = (rf - r0.float()).clamp(0.0, 1.0)
    fk = (kf - k0.float()).clamp(0.0, 1.0)

    stride_k = nrow * ncol
    base = k0 * stride_k + r0 * ncol + c0
    v_sum = torch.zeros((cf.shape[0], 3), dtype=torch.float32, device=cf.device)
    w_sum = torch.zeros(cf.shape[0], dtype=torch.float32, device=cf.device)

    for dk, wk in ((0, 1.0 - fk), (1, fk)):
        off_k = base + dk * stride_k
        for dr, wr in ((0, 1.0 - fr), (1, fr)):
            off_kr = off_k + dr * ncol
            wkr = wk * wr
            for dc, wc in ((0, 1.0 - fc), (1, fc)):
                v4 = vel_sp[off_kr + dc]
                w = wkr * wc * v4[:, 3]
                v_sum.addcmul_(v4[:, :3], w.unsqueeze(1))
                w_sum.add_(w)

    inv_w = 1.0 / w_sum.clamp(min=1e-8)
    return v_sum[:, 0] * inv_w, v_sum[:, 1] * inv_w, v_sum[:, 2] * inv_w


def compute_kf(
    pz: torch.Tensor,
    rc_flat: torch.Tensor,
    z_mid_sp: torch.Tensor,
    botm_t: torch.Tensor,
    k_wet_sp: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute continuous vertical index kf in [0, 5] and true physical wet layer k_idx."""
    zm = z_mid_sp[rc_flat]
    k_below = (pz.unsqueeze(1) < zm).sum(dim=1)
    k0 = (k_below - 1).clamp(0, 4)
    z_hi = zm.gather(1, k0.unsqueeze(1)).squeeze(1)
    z_lo = zm.gather(1, (k0 + 1).unsqueeze(1)).squeeze(1)
    fz = ((z_hi - pz) / (z_hi - z_lo).clamp(min=0.1)).clamp(0.0, 1.0)
    kf = k0.float() + fz
    k_idx = (pz.unsqueeze(0) < botm_t[:5, rc_flat]).sum(dim=0).to(torch.int64)
    kw = k_wet_sp[rc_flat]
    k_idx = torch.maximum(k_idx, kw).clamp(0, 5)
    kf = torch.maximum(kf, kw.float())
    return kf, k_idx


class ValleyHalfGPUFlowContext:
    """
    Holds ONE half of the 112+10 year 3D flow field in GPU VRAM (< 3.5 GiB base VRAM):
      - Half 1: gpu_flow_1915_1978_256sp.npz [0:256] (1915 Q1 .. 1978 Q4)
      - Half 2: gpu_flow_233sp.npz           [1:233] (1979 Q1 .. 2036 Q4)

    Memory-lean optimizations (bit-exact with run_gpu_valley_30yr.py):
      - Converts qx/qy/qz -> vx/vy/vz in-place one array at a time, del'ing numpy staging arrays
      - Stores sat_wet_l1_3_all as bool (sat > 1e-3) saving ~400 MB VRAM
      - Stores compact q_riv_raw (n_q, 2401) and scatters into reusable q_riv_sp buffer saving ~175 MB VRAM
    """

    def __init__(
        self,
        device: torch.device,
        grid: Any,
        gmap: dict[str, Any],
        ref_wt: dict[str, np.ndarray],
        flow_npz_path: Path,
        sp_slice: slice,
        label: str,
    ) -> None:
        t0 = time.perf_counter()
        self.device = device
        self.label = label
        self.xc = grid["xc"].astype(np.float64)
        self.yc = grid["yc"].astype(np.float64)
        self.x0 = float(self.xc[0])
        self.y0 = float(self.yc[0])
        self.dx = float(self.xc[1] - self.xc[0])
        self.dy = float(self.yc[0] - self.yc[1])
        self.top_m = grid["top_m"].astype(np.float32)
        self.botm_m = grid["botm_m"].astype(np.float32)
        self.idomain = grid["idomain"].astype(np.int32)
        self.zone_id = grid["zone_id"].astype(np.int64)
        self.irrig_mask = grid["irrig_mask"].astype(bool)
        self.nlay, self.nrow, self.ncol = self.botm_m.shape
        self.stride_k = self.nrow * self.ncol

        self.d_vad_ft_2d = ref_wt["d_vad_ft_2d"]
        self.v_pore_38 = ref_wt["v_pore_38"]
        self.riv_mask_2d = ref_wt["riv_mask_2d"]

        act_3d = (self.idomain > 0)
        ne_3d = np.where(act_3d, ZONE_NE[np.clip(self.zone_id, 0, 9)], 0.0).astype(np.float32)
        vvad_2d = ZONE_VVAD[np.clip(self.zone_id[0], 0, 9)].astype(np.float32)
        inv_ne = np.zeros_like(ne_3d)
        np.divide(1.0, ne_3d, out=inv_ne, where=ne_3d > 0.0)
        inv_ne_t = torch.from_numpy(inv_ne).to(device)

        with np.load(flow_npz_path) as flow:
            arr = flow["qx"][sp_slice].astype(np.float32, copy=False)
            self.n_quarters = int(arr.shape[0])
            self.vx_all = torch.from_numpy(arr).to(device)
            del arr
            self.vx_all.mul_(inv_ne_t.unsqueeze(0))

            arr = flow["qy"][sp_slice].astype(np.float32, copy=False)
            self.vy_all = torch.from_numpy(arr).to(device)
            del arr
            self.vy_all.mul_(inv_ne_t.unsqueeze(0))

            arr = flow["qz"][sp_slice].astype(np.float32, copy=False)
            self.vz_all = torch.from_numpy(arr).to(device)
            del arr
            self.vz_all.mul_(inv_ne_t.unsqueeze(0))

            h_l1_np = flow["h_l1"][sp_slice].astype(np.float32)
            h_fallback = (self.botm_m[5] + 1.0)[None, :, :]
            h_l1_np = np.where(np.isfinite(h_l1_np), h_l1_np, h_fallback).astype(np.float32)
            self.h_l1_all = torch.from_numpy(h_l1_np).to(device)
            del h_l1_np

            sat_raw = flow["sat_l1_3"][sp_slice]
            sat_wet_np = np.isfinite(sat_raw) & (sat_raw > 1e-3)
            self.sat_wet_all = torch.from_numpy(sat_wet_np).to(device)  # bool (n_q, 3, nrow, ncol)
            del sat_raw, sat_wet_np

            q_riv_np = np.nan_to_num(flow["q_riv"][sp_slice], nan=0.0).astype(np.float32)
            self.q_riv_raw = torch.from_numpy(q_riv_np).to(device)  # (n_q, n_riv)
            del q_riv_np

        del inv_ne_t, inv_ne
        gc.collect()

        riv_cells = grid["riv_cells"]
        riv_rc = riv_cells[:, 0].astype(np.int64) * self.ncol + riv_cells[:, 1].astype(np.int64)
        self.riv_rc_t = torch.from_numpy(riv_rc).to(device)

        self.top_t = torch.from_numpy(self.top_m).to(device).reshape(-1)
        self.botm_t = torch.from_numpy(self.botm_m).to(device).reshape(self.nlay, -1)
        self.act_f_t = torch.from_numpy(act_3d.astype(np.float32)).to(device)
        self.act_flat = self.act_f_t.reshape(-1) > 0.5
        self.zone_flat = torch.from_numpy(self.zone_id).to(device).reshape(-1)
        self.is_bedrock_flat = (self.zone_flat == 6) | (self.zone_flat == 9)
        self.vvad_flat = torch.from_numpy(vvad_2d).to(device).reshape(-1)

        self.z_mid_static = torch.empty((self.stride_k, self.nlay), dtype=torch.float32, device=device)
        for k in range(1, self.nlay):
            self.z_mid_static[:, k] = 0.5 * (self.botm_t[k - 1] + self.botm_t[k])

        self.vel_sp = torch.empty((self.nlay * self.stride_k, 4), dtype=torch.float32, device=device)
        self.z_mid_sp = self.z_mid_static.clone()
        self.q_riv_sp = torch.zeros(self.stride_k, dtype=torch.float32, device=device)

        self.v_pore_38_t = torch.from_numpy(self.v_pore_38.reshape(3, -1)).to(device)
        self.mf_to_p38_t = torch.from_numpy(gmap["mf_to_p38"].reshape(-1)).to(device)

        self.x_lo = float(self.xc[0] + 50.0)
        self.x_hi = float(self.xc[-1] - 50.0)
        self.y_lo = float(self.yc[-1] + 50.0)
        self.y_hi = float(self.yc[0] - 50.0)

        self.cur_qi = -1
        self.sat0_wet_sp: torch.Tensor | None = None
        self.sat1_wet_sp: torch.Tensor | None = None
        self.sat2_wet_sp: torch.Tensor | None = None
        self.k_wet_sp: torch.Tensor | None = None
        self.z_top_wet_sp: torch.Tensor | None = None

        vram_gib = torch.cuda.memory_allocated(device) / 1024**3
        print(f"Loaded {label} ({self.n_quarters} SPs) to GPU in {time.perf_counter()-t0:.2f}s | VRAM={vram_gib:.2f} GiB")

    def prepare_sp(self, qi: int) -> None:
        if qi == self.cur_qi:
            return
        self.cur_qi = qi
        w0 = self.sat_wet_all[qi, 0].reshape(-1)
        w1 = self.sat_wet_all[qi, 1].reshape(-1)
        w2 = self.sat_wet_all[qi, 2].reshape(-1)
        self.sat0_wet_sp, self.sat1_wet_sp, self.sat2_wet_sp = w0, w1, w2

        act_s = self.act_f_t.clone()
        act_s[0] = act_s[0] * self.sat_wet_all[qi, 0].float()
        act_s[1] = act_s[1] * self.sat_wet_all[qi, 1].float()
        act_s[2] = act_s[2] * self.sat_wet_all[qi, 2].float()

        self.vel_sp[:, 0] = self.vx_all[qi].reshape(-1)
        self.vel_sp[:, 1] = self.vy_all[qi].reshape(-1)
        self.vel_sp[:, 2] = self.vz_all[qi].reshape(-1)
        self.vel_sp[:, 3] = act_s.reshape(-1)

        self.q_riv_sp.zero_()
        self.q_riv_sp[self.riv_rc_t] = self.q_riv_raw[qi]

        h_l1 = self.h_l1_all[qi].reshape(-1)
        z_wt = torch.minimum(self.top_t, torch.maximum(h_l1, self.botm_t[5] + 1.0))

        # CRITICAL DRY-L1 TERRACE FIX: topmost wet elevation & wet layer index k_wet
        self.z_top_wet_sp = torch.where(
            w0,
            z_wt,
            torch.where(
                w1,
                torch.minimum(z_wt, self.botm_t[0] - 0.15),
                torch.where(
                    w2,
                    torch.minimum(z_wt, self.botm_t[1] - 0.15),
                    torch.minimum(z_wt, self.botm_t[2] - 0.15),
                ),
            ),
        )
        self.k_wet_sp = torch.where(
            w0,
            torch.zeros(self.stride_k, dtype=torch.int64, device=self.device),
            torch.where(
                w1,
                torch.ones(self.stride_k, dtype=torch.int64, device=self.device),
                torch.where(
                    w2,
                    torch.full((self.stride_k,), 2, dtype=torch.int64, device=self.device),
                    torch.full((self.stride_k,), 3, dtype=torch.int64, device=self.device),
                ),
            ),
        )
        self.z_mid_sp[:, 0] = 0.5 * (torch.maximum(z_wt, self.botm_t[0] + 0.1) + self.botm_t[0])
        self.z_mid_sp[:, 1] = 0.5 * (torch.minimum(self.botm_t[0], torch.maximum(z_wt, self.botm_t[1] + 0.1)) + self.botm_t[1])


# ---------------------------------------------------------------------------
# Timeline & Source Schedule Builders
# ---------------------------------------------------------------------------
def build_global_step_calendar() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Zero-drift calendar arrays for all 4,392 global steps (1915 Q1 .. 2036 Q4):
      step_q_global: 0..487
      step_yr_frac:  1915.0139 .. 2036.9861
      step_yr_int:   1915 .. 2036
      step_qtr_1_4:  1 .. 4
    """
    step_q_global = np.repeat(np.arange(N_Q_TOTAL, dtype=np.int32), STEPS_PER_Q)
    sub = np.tile(np.arange(STEPS_PER_Q, dtype=np.float64), N_Q_TOTAL)
    step_yr_frac = START_YEAR + (step_q_global.astype(np.float64) + (sub + 0.5) / STEPS_PER_Q) * 0.25
    step_yr_int = START_YEAR + (step_q_global // 4)
    step_qtr_1_4 = (step_q_global % 4) + 1
    return step_q_global, step_yr_frac, step_yr_int, step_qtr_1_4


def evaluate_sources_mass_matrix(
    sources: list[dict[str, Any]],
    step_yr_frac: np.ndarray,
    step_yr_int: np.ndarray,
    step_qtr_1_4: np.ndarray,
    default_b_mult: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Evaluate per-source mass emitted per step (M_step = rate_per_day * DT_STD)
    for Scenario A and Scenario B across all 4,392 global steps.
    """
    n_src = len(sources)
    src_mass_a = np.zeros((n_src, N_STEPS_TOTAL), dtype=np.float64)
    src_mass_b = np.zeros((n_src, N_STEPS_TOTAL), dtype=np.float64)
    post_fork = step_yr_int >= 2027

    for si, src in enumerate(sources):
        s_yr = float(src.get("start_year", START_YEAR))
        e_yr = float(src.get("end_year", 2037.0))
        act_m = (step_yr_frac >= s_yr) & (step_yr_frac < e_yr)
        if not np.any(act_m):
            continue

        if "annual_rate_by_year" in src and src["annual_rate_by_year"] is not None:
            rmap = src["annual_rate_by_year"]
            rate_scale = float(src.get("rate_scale", 1.0))
            rates = np.array([float(rmap.get(str(int(y)), rmap.get(int(y), 0.0))) for y in step_yr_int], dtype=np.float64)
            rates *= rate_scale
        else:
            w = float(src.get("weight", 0.0))
            if w <= 0.0:
                continue
            rates = np.full(N_STEPS_TOTAL, w, dtype=np.float64)
            if "mult_by_year" in src and src["mult_by_year"] is not None:
                mmap = src["mult_by_year"]
                mults = np.array([float(mmap.get(str(int(y)), mmap.get(int(y), 1.0))) for y in step_yr_int], dtype=np.float64)
                rates *= mults

        if "seasonal_weights" in src and src["seasonal_weights"] is not None:
            sw = src["seasonal_weights"]
            q_mult = np.array([float(sw.get(str(int(q)), sw.get(int(q), 1.0))) for q in step_qtr_1_4], dtype=np.float64)
            rates *= q_mult

        ma = np.where(act_m, np.maximum(rates, 0.0) * DT_STD, 0.0)
        mb = ma.copy()
        bm = float(src.get("scen_b_mult", default_b_mult))
        mb[post_fork] *= bm
        src_mass_a[si] = ma
        src_mass_b[si] = mb

    return src_mass_a, src_mass_b, src_mass_a.sum(axis=0), src_mass_b.sum(axis=0)


def sample_step_births(
    sources: list[dict[str, Any]],
    w_st: np.ndarray,
    cnt: int,
    rng: np.random.Generator,
    x_lo: float,
    x_hi: float,
    y_lo: float,
    y_hi: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized sampling of (bx, by, bmix, breg) for `cnt` particles at one step."""
    w_sum = float(w_st.sum())
    probs = w_st / w_sum
    chosen_s = rng.choice(len(sources), size=cnt, p=probs)
    uniq_s, inv_s, counts_s = np.unique(chosen_s, return_inverse=True, return_counts=True)
    out_x = np.empty(cnt, dtype=np.float32)
    out_y = np.empty(cnt, dtype=np.float32)
    out_m = np.empty(cnt, dtype=np.float32)
    out_r = np.empty(cnt, dtype=np.int8)
    for ui, s_idx in enumerate(uniq_s):
        src = sources[int(s_idx)]
        xy = src["xy"]
        c_n = int(counts_s[ui])
        pick = rng.integers(0, len(xy), size=c_n)
        jitter = float(src.get("jitter_m", 35.0))
        mask_u = (inv_s == ui)
        out_x[mask_u] = xy[pick, 0] + rng.normal(0.0, jitter, size=c_n)
        out_y[mask_u] = xy[pick, 1] + rng.normal(0.0, jitter, size=c_n)
        out_m[mask_u] = float(src.get("mix_m", 6.0))
        out_r[mask_u] = int(src.get("src_region", 0))
    np.clip(out_x, x_lo + 10.0, x_hi - 10.0, out=out_x)
    np.clip(out_y, y_lo + 10.0, y_hi - 10.0, out=out_y)
    return out_x, out_y, out_m, out_r


def bridge_region_multipliers(yr: int) -> tuple[float, float]:
    """
    Linear fade weights (w_sp, w_fc) for pre-submodel bridge residuals:
      - SP bridge (src_region==1): 1.0 for yr <= 1989; fades to 0.0 by 1995 (strictly 0.0 for yr >= 1996)
      - FC bridge (src_region==2): 1.0 for yr <= 1994; 0.30 in 1995; strictly 0.0 for yr >= 1996
    Guarantees 100.0% calibrated 1996-2036 zero-dilution parity!
    """
    if yr <= 1989:
        w_sp = 1.0
    elif yr == 1990:
        w_sp = 0.25
    else:
        w_sp = 0.0

    if yr <= 1994:
        w_fc = 1.0
    elif yr == 1995:
        w_fc = 0.25
    else:
        w_fc = 0.0
    return w_sp, w_fc


# ---------------------------------------------------------------------------
# Unified Two-Half GPU RWPT Track Engine (Ring-Pool & Stratified Conservative)
# ---------------------------------------------------------------------------
class RWPTTrackPlan:
    """
    Holds source schedule, particle strategy (ring-pool OR multi-era stratified),
    CPU handoff checkpoint between Half 1 and Half 2, and output concentration tensor.
    """

    def __init__(
        self,
        name: str,
        track_label: str,
        sources: list[dict[str, Any]],
        mode: str,  # "ring" or "stratified"
        n_pool: int,
        ring_steps: int,
        births_per_step: int,
        half1_frac: float,
        half2_only: bool,
        retardation_by_zone: np.ndarray,
        k_decay_day: float,
        ist_beta: float,
        ist_k_im_day: float,
        default_b_mult: float,
        ws_weights_38: np.ndarray,
        step_yr_frac: np.ndarray,
        step_yr_int: np.ndarray,
        step_qtr_1_4: np.ndarray,
        ammonia_ws_eq_l1: bool = False,
        conc_cap: float | None = None,
        conc_cap_early: float | None = None,
        conc_cap_early_before_yr: int = 1990,
        smooth_sigma: float = 0.65,
        rng_seed: int = 100,
    ) -> None:
        self.name = name
        self.track_label = track_label
        self.sources = sources
        self.mode = mode
        self.ring_steps = ring_steps
        self.births_per_step = births_per_step
        self.half2_only = half2_only
        self.retardation_by_zone = retardation_by_zone.astype(np.float32)
        self.k_decay_day = float(k_decay_day)
        self.decay_factor = math.exp(-self.k_decay_day * DT_STD) if self.k_decay_day > 0.0 else 1.0
        self.decay_factor_im = math.exp(-0.3 * self.k_decay_day * DT_STD) if self.k_decay_day > 0.0 else 1.0
        self.use_ist = (ist_beta > 0.0 and ist_k_im_day > 0.0)
        if self.use_ist:
            k_mi = ist_beta * ist_k_im_day
            lam = k_mi + ist_k_im_day
            ome = 1.0 - math.exp(-lam * DT_STD)
            self.p34 = float((k_mi / lam) * ome)
            self.p43 = float((ist_k_im_day / lam) * ome)
        else:
            self.p34, self.p43 = 0.0, 0.0

        self.ws_weights_38 = ws_weights_38
        self.ammonia_ws_eq_l1 = ammonia_ws_eq_l1
        self.conc_cap = conc_cap
        self.conc_cap_early = conc_cap_early
        self.conc_cap_early_before_yr = conc_cap_early_before_yr
        self.smooth_sigma = smooth_sigma
        self.rng = np.random.default_rng(rng_seed)

        self.conc = np.zeros((N_STEPS_STD, 4, NY, NX), dtype=np.float32)
        self.dry_stalled_max = 0
        self.runtime_s = 0.0
        self.checkpoint: dict[str, Any] | None = None

        if not sources or n_pool <= 0:
            self.empty = True
            self.n_buf = 0
            return

        self.src_mass_a, self.src_mass_b, self.mass_a_step, self.mass_b_step = evaluate_sources_mass_matrix(
            sources, step_yr_frac, step_yr_int, step_qtr_1_4, default_b_mult
        )
        if float(self.mass_a_step.sum()) <= 0.0:
            self.empty = True
            self.n_buf = 0
            return

        self.empty = False
        if mode == "ring":
            self.n_buf = int(ring_steps * births_per_step)
            self.emit_a = np.where(self.mass_a_step > 0.0, births_per_step, 0).astype(np.int64)
            self.emit_b = np.where(self.mass_b_step > 0.0, births_per_step, 0).astype(np.int64)
        else:
            # Mass-weighted multi-era stratification (~35% Half 1, ~65% Half 2; or 100% Half 2 if half2_only)
            self.n_buf = int(n_pool)
            emit_a = np.zeros(N_STEPS_TOTAL, dtype=np.int64)
            if half2_only:
                w2 = np.where(self.mass_a_step[N_STEPS_HALF1:] > 0.0, np.power(self.mass_a_step[N_STEPS_HALF1:], 0.55), 0.0)
                if w2.sum() > 0:
                    raw2 = (w2 / w2.sum()) * n_pool
                    e2 = np.floor(raw2).astype(np.int64)
                    # Ensure every active step gets >= 1 particle
                    act2 = w2 > 0
                    e2 = np.where(act2 & (e2 == 0), 1, e2)
                    diff = n_pool - int(e2.sum())
                    if diff > 0:
                        top = np.argsort(raw2 - np.floor(raw2))[-diff:]
                        e2[top] += 1
                    elif diff < 0:
                        # Trim from largest counts
                        order = np.argsort(-e2)
                        for idx in order:
                            if diff == 0:
                                break
                            if e2[idx] > 1:
                                e2[idx] -= 1
                                diff += 1
                    emit_a[N_STEPS_HALF1:] = e2
            else:
                n_h1 = int(round(n_pool * half1_frac))
                n_h2 = n_pool - n_h1
                for sl, budget in ((slice(0, N_STEPS_HALF1), n_h1), (slice(N_STEPS_HALF1, N_STEPS_TOTAL), n_h2)):
                    m_sl = self.mass_a_step[sl]
                    w_sl = np.where(m_sl > 0.0, np.power(m_sl, 0.55), 0.0)
                    if w_sl.sum() <= 0.0:
                        continue
                    raw = (w_sl / w_sl.sum()) * budget
                    e = np.floor(raw).astype(np.int64)
                    act = w_sl > 0
                    e = np.where(act & (e == 0), 1, e)
                    diff = budget - int(e.sum())
                    if diff > 0:
                        top = np.argsort(raw - np.floor(raw))[-diff:]
                        e[top] += 1
                    elif diff < 0:
                        order = np.argsort(-e)
                        for idx in order:
                            if diff == 0:
                                break
                            if e[idx] > 1:
                                e[idx] -= 1
                                diff += 1
                    emit_a[sl] = e
            self.emit_a = emit_a
            self.emit_b = np.where(self.mass_b_step > 0.0, self.emit_a, 0).astype(np.int64)
            # Precompute slice offsets for stratified mode
            self.step_start = np.zeros(N_STEPS_TOTAL, dtype=np.int64)
            cur = 0
            for st_i in range(N_STEPS_TOTAL):
                self.step_start[st_i] = cur
                cur += int(self.emit_a[st_i])
            assert cur <= self.n_buf, f"Stratified overflow {cur} > {self.n_buf}"

    def _run_segment(
        self,
        ctx: ValleyHalfGPUFlowContext,
        step_s: int,
        step_e: int,
        half_q_offset: int,
        src_mass: np.ndarray,
        mass_step: np.ndarray,
        emit_arr: np.ndarray,
        state: dict[str, Any],
        slot_by_local_qi: dict[int, tuple[int, int]],  # local_qi -> (out_slot, year_int)
        r_flat: torch.Tensor,
    ) -> int:
        device = ctx.device
        px: torch.Tensor = state["px"]
        py: torch.Tensor = state["py"]
        pz: torch.Tensor = state["pz"]
        pmix: torch.Tensor = state["pmix"]
        pw: torch.Tensor = state["pw"]
        st: torch.Tensor = state["st"]
        dist: torch.Tensor = state["dist"]
        sreg: torch.Tensor = state["sreg"]

        local_stalled_max = 0
        acc_l1 = torch.zeros(N_PIX, dtype=torch.float32, device=device)
        acc_l2 = torch.zeros(N_PIX, dtype=torch.float32, device=device)
        acc_l3 = torch.zeros(N_PIX, dtype=torch.float32, device=device)
        acc_n = 0
        cur_slot = -1
        cur_yr = -1

        def flush_slot(slot_idx: int, yr_val: int) -> None:
            nonlocal acc_n
            if slot_idx < 0 or acc_n <= 0:
                return
            inv_n = 1.0 / float(acc_n)
            c1_2d = (acc_l1 * inv_n / ctx.v_pore_38_t[0].clamp(min=1.0)).cpu().numpy().reshape(NY, NX)
            c2_2d = (acc_l2 * inv_n / ctx.v_pore_38_t[1].clamp(min=1.0)).cpu().numpy().reshape(NY, NX)
            c3_2d = (acc_l3 * inv_n / ctx.v_pore_38_t[2].clamp(min=1.0)).cpu().numpy().reshape(NY, NX)
            if self.smooth_sigma > 0.0:
                c1_2d = gaussian_filter(c1_2d, sigma=self.smooth_sigma)
                c2_2d = gaussian_filter(c2_2d, sigma=self.smooth_sigma)
                c3_2d = gaussian_filter(c3_2d, sigma=self.smooth_sigma)
            cap = self.conc_cap
            if self.conc_cap_early is not None and yr_val < self.conc_cap_early_before_yr:
                cap = self.conc_cap_early
            if cap is not None:
                c1_2d = np.minimum(c1_2d, cap)
                c2_2d = np.minimum(c2_2d, cap)
                c3_2d = np.minimum(c3_2d, cap)
            self.conc[slot_idx, 0] = c1_2d
            self.conc[slot_idx, 1] = c2_2d
            self.conc[slot_idx, 2] = c3_2d
            if self.ammonia_ws_eq_l1:
                self.conc[slot_idx, 3] = c1_2d
            else:
                self.conc[slot_idx, 3] = (
                    self.ws_weights_38[0] * c1_2d
                    + self.ws_weights_38[1] * c2_2d
                    + self.ws_weights_38[2] * c3_2d
                )

        with torch.no_grad():
            for step in range(step_s, step_e):
                global_qi = step // STEPS_PER_Q
                local_qi = global_qi - half_q_offset
                ctx.prepare_sp(local_qi)

                # Emit new particles
                cnt = int(emit_arr[step])
                m_st = float(mass_step[step])
                if self.mode == "ring":
                    ring_pos = state["ring_cursor"] % self.ring_steps
                    a0 = ring_pos * self.births_per_step
                    a1 = a0 + self.births_per_step
                    state["ring_cursor"] += 1
                    if cnt > 0 and m_st > 0.0:
                        bx, by, bm, br = sample_step_births(
                            self.sources, src_mass[:, step], cnt, self.rng,
                            ctx.x_lo, ctx.x_hi, ctx.y_lo, ctx.y_hi,
                        )
                        bx_t = torch.from_numpy(bx).to(device)
                        by_t = torch.from_numpy(by).to(device)
                        c0 = torch.round((bx_t - ctx.x0) / ctx.dx).clamp(0, ctx.ncol - 1).to(torch.int64)
                        r0 = torch.round((ctx.y0 - by_t) / ctx.dy).clamp(0, ctx.nrow - 1).to(torch.int64)
                        px[a0:a1] = bx_t
                        py[a0:a1] = by_t
                        pz[a0:a1] = ctx.top_t[r0 * ctx.ncol + c0] - 1.2
                        pmix[a0:a1] = torch.from_numpy(bm).to(device)
                        sreg[a0:a1] = torch.from_numpy(br).to(device)
                        pw[a0:a1] = float(m_st / float(cnt))
                        st[a0:a1] = 1
                        dist[a0:a1] = 0.0
                        state["n_hi"] = max(state["n_hi"], a1)
                    else:
                        # Retire expired ring slot cleanly when step has zero emissions
                        if a1 <= state["n_hi"]:
                            st[a0:a1] = 0
                            pw[a0:a1] = 0.0
                else:
                    if cnt > 0 and m_st > 0.0:
                        a0 = int(self.step_start[step])
                        a1 = a0 + cnt
                        bx, by, bm, br = sample_step_births(
                            self.sources, src_mass[:, step], cnt, self.rng,
                            ctx.x_lo, ctx.x_hi, ctx.y_lo, ctx.y_hi,
                        )
                        bx_t = torch.from_numpy(bx).to(device)
                        by_t = torch.from_numpy(by).to(device)
                        c0 = torch.round((bx_t - ctx.x0) / ctx.dx).clamp(0, ctx.ncol - 1).to(torch.int64)
                        r0 = torch.round((ctx.y0 - by_t) / ctx.dy).clamp(0, ctx.nrow - 1).to(torch.int64)
                        px[a0:a1] = bx_t
                        py[a0:a1] = by_t
                        pz[a0:a1] = ctx.top_t[r0 * ctx.ncol + c0] - 1.2
                        pmix[a0:a1] = torch.from_numpy(bm).to(device)
                        sreg[a0:a1] = torch.from_numpy(br).to(device)
                        pw[a0:a1] = float(m_st / float(cnt))
                        st[a0:a1] = 1
                        dist[a0:a1] = 0.0
                        state["n_hi"] = max(state["n_hi"], a1)

                n_hi = state["n_hi"]
                if n_hi > 0:
                    s_sub = st[:n_hi]
                    x_sub = px[:n_hi]
                    y_sub = py[:n_hi]
                    z_sub = pz[:n_hi]
                    L_sub = dist[:n_hi]
                    w_sub = pw[:n_hi]

                    # (A) Vadose percolation (state 1 -> state 3 into TOPMOST WET LAYER k_wet!)
                    m1 = (s_sub == 1)
                    if m1.any():
                        idx1 = torch.nonzero(m1, as_tuple=False).squeeze(1)
                        c1 = torch.round((x_sub[idx1] - ctx.x0) / ctx.dx).clamp(0, ctx.ncol - 1).to(torch.int64)
                        r1 = torch.round((ctx.y0 - y_sub[idx1]) / ctx.dy).clamp(0, ctx.nrow - 1).to(torch.int64)
                        rc1 = r1 * ctx.ncol + c1
                        z_new = z_sub[idx1] - ctx.vvad_flat[rc1] * DT_STD
                        z_cap = ctx.z_top_wet_sp[rc1]
                        hit = z_new <= z_cap
                        if hit.any():
                            hi = idx1[hit]
                            hrc = rc1[hit]
                            htop = z_cap[hit]
                            w0 = ctx.sat0_wet_sp[hrc]
                            w1 = (~w0) & ctx.sat1_wet_sp[hrc]
                            w2 = (~w0) & (~w1) & ctx.sat2_wet_sp[hrc]
                            z_bot = torch.where(
                                w0, ctx.botm_t[0, hrc],
                                torch.where(w1, ctx.botm_t[1, hrc], torch.where(w2, ctx.botm_t[2, hrc], ctx.botm_t[3, hrc])),
                            )
                            dz_av = (htop - z_bot - 0.4).clamp(min=0.8)
                            dz_m = torch.minimum(dz_av, pmix[hi])
                            z_sub[hi] = htop - 0.20 - torch.rand(hi.shape[0], device=device) * (dz_m - 0.20).clamp(min=0.2)
                            s_sub[hi] = 3
                        if (~hit).any():
                            z_sub[idx1[~hit]] = z_new[~hit]

                    # (B) Mobile saturated transport (state 3)
                    idx3 = torch.nonzero(s_sub == 3, as_tuple=False).squeeze(1)
                    n3 = int(idx3.numel())
                    if n3 > 0:
                        x3 = x_sub[idx3]
                        y3 = y_sub[idx3]
                        z3 = z_sub[idx3]
                        L3 = L_sub[idx3]

                        cf1 = ((x3 - ctx.x0) / ctx.dx).clamp(0.0, ctx.ncol - 1.001)
                        rf1 = ((ctx.y0 - y3) / ctx.dy).clamp(0.0, ctx.nrow - 1.001)
                        c1i = torch.round(cf1).clamp(0, ctx.ncol - 1).to(torch.int64)
                        r1i = torch.round(rf1).clamp(0, ctx.nrow - 1).to(torch.int64)
                        rc1i = r1i * ctx.ncol + c1i
                        kf1, k1i = compute_kf(z3, rc1i, ctx.z_mid_sp, ctx.botm_t, ctx.k_wet_sp)
                        flat1 = k1i * ctx.stride_k + rc1i

                        vx1, vy1, vz1 = trilinear_vel_4(ctx.vel_sp, cf1, rf1, kf1, ctx.nrow, ctx.ncol)
                        inv_R1 = 1.0 / r_flat[flat1]
                        half_dt = 0.5 * DT_STD

                        xm = (x3 + vx1 * inv_R1 * half_dt).clamp(ctx.x_lo, ctx.x_hi)
                        ym = (y3 + vy1 * inv_R1 * half_dt).clamp(ctx.y_lo, ctx.y_hi)
                        zm = z3 + vz1 * inv_R1 * half_dt

                        cfm = ((xm - ctx.x0) / ctx.dx).clamp(0.0, ctx.ncol - 1.001)
                        rfm = ((ctx.y0 - ym) / ctx.dy).clamp(0.0, ctx.nrow - 1.001)
                        cmi = torch.round(cfm).clamp(0, ctx.ncol - 1).to(torch.int64)
                        rmi = torch.round(rfm).clamp(0, ctx.nrow - 1).to(torch.int64)
                        rcmi = rmi * ctx.ncol + cmi
                        zm_ev = torch.minimum(zm, ctx.z_top_wet_sp[rcmi] - 0.05)
                        kfm, kmi = compute_kf(zm_ev, rcmi, ctx.z_mid_sp, ctx.botm_t, ctx.k_wet_sp)
                        flatm = kmi * ctx.stride_k + rcmi

                        vx2, vy2, vz2 = trilinear_vel_4(ctx.vel_sp, cfm, rfm, kfm, ctx.nrow, ctx.ncol)
                        inv_R2 = 1.0 / r_flat[flatm]
                        vxe = vx2 * inv_R2
                        vye = vy2 * inv_R2
                        vze = vz2 * inv_R2

                        vmag = torch.sqrt(vxe * vxe + vye * vye + vze * vze)
                        vh = torch.sqrt(vxe * vxe + vye * vye)
                        step_d = vmag * DT_STD
                        L3_n = L3 + step_d

                        logL = torch.log10(L3_n.clamp(min=10.0))
                        alpha_L = (0.83 * torch.pow(logL, 2.414)).clamp(2.5, 22.0)
                        alpha_TH = 0.12 * alpha_L
                        alpha_TV = 0.012 * alpha_L
                        dm2 = 2.0 * D_MOL_M2D * DT_STD
                        sL = torch.sqrt(2.0 * alpha_L * step_d + dm2)
                        sTH = torch.sqrt(2.0 * alpha_TH * step_d + dm2)
                        sTV = torch.sqrt(2.0 * alpha_TV * step_d + dm2)

                        inv_vm = torch.where(vmag > 1e-7, 1.0 / vmag.clamp(min=1e-7), torch.zeros_like(vmag))
                        inv_vh = torch.where(vh > 1e-7, 1.0 / vh.clamp(min=1e-7), torch.zeros_like(vh))
                        e1x = torch.where(vmag > 1e-7, vxe * inv_vm, torch.ones_like(vxe))
                        e1y = torch.where(vmag > 1e-7, vye * inv_vm, torch.zeros_like(vye))
                        e1z = torch.where(vmag > 1e-7, vze * inv_vm, torch.zeros_like(vze))
                        e2x = torch.where(vh > 1e-7, -vye * inv_vh, torch.zeros_like(vxe))
                        e2y = torch.where(vh > 1e-7, vxe * inv_vh, torch.ones_like(vye))
                        e3x = -e1z * e2y
                        e3y = e1z * e2x
                        e3z = e1x * e2y - e1y * e2x

                        z1 = torch.randn(n3, device=device) * sL
                        z2 = torch.randn(n3, device=device) * sTH
                        z3r = torch.randn(n3, device=device) * sTV

                        xn = x3 + vxe * DT_STD + (z1 * e1x + z2 * e2x + z3r * e3x)
                        yn = y3 + vye * DT_STD + (z1 * e1y + z2 * e2y + z3r * e3y)
                        zn = z3 + vze * DT_STD + (z1 * e1z + z3r * e3z)

                        # Open domain outflow boundary: particles exiting the box leave the domain (state 6)
                        oob = (xn < ctx.x_lo) | (xn > ctx.x_hi) | (yn < ctx.y_lo) | (yn > ctx.y_hi)
                        cn2 = torch.round((xn - ctx.x0) / ctx.dx).clamp(0, ctx.ncol - 1).to(torch.int64)
                        rn2 = torch.round((ctx.y0 - yn) / ctx.dy).clamp(0, ctx.nrow - 1).to(torch.int64)
                        rcn2 = rn2 * ctx.ncol + cn2
                        zn_ev2 = torch.minimum(zn, ctx.z_top_wet_sp[rcn2] - 0.05)
                        _, kn2 = compute_kf(zn_ev2, rcn2, ctx.z_mid_sp, ctx.botm_t, ctx.k_wet_sp)
                        flat2 = kn2 * ctx.stride_k + rcn2

                        # Lateral no-flow & bedrock reflection (exclude open-boundary outflow particles)
                        bad_dest = (~oob) & ((~ctx.act_flat[flat2]) | ((~ctx.is_bedrock_flat[flat1]) & ctx.is_bedrock_flat[flat2]))
                        if bad_dest.any():
                            xn = torch.where(bad_dest, x3, xn)
                            yn = torch.where(bad_dest, y3, yn)
                            cn2 = torch.round((xn - ctx.x0) / ctx.dx).clamp(0, ctx.ncol - 1).to(torch.int64)
                            rn2 = torch.round((ctx.y0 - yn) / ctx.dy).clamp(0, ctx.nrow - 1).to(torch.int64)
                            rcn2 = rn2 * ctx.ncol + cn2

                        z_top_cap = ctx.z_top_wet_sp[rcn2]
                        z_bot_cap = ctx.botm_t[5, rcn2] + 0.5
                        zn = torch.where(zn > z_top_cap, (2.0 * z_top_cap - zn).clamp(min=z_bot_cap, max=z_top_cap), zn)
                        zn = torch.where(zn < z_bot_cap, (2.0 * z_bot_cap - zn).clamp(min=z_bot_cap, max=z_top_cap), zn)

                        x_sub[idx3] = xn
                        y_sub[idx3] = yn
                        z_sub[idx3] = zn
                        L_sub[idx3] = L3_n

                        if oob.any():
                            s_sub[idx3[oob]] = 6

                        # Verify ZERO active particles stalled in dry L1!
                        in_dry_l1 = (~oob) & (~ctx.sat0_wet_sp[rcn2]) & (zn >= ctx.botm_t[0, rcn2])
                        n_dry = int(in_dry_l1.sum().item())
                        if n_dry > local_stalled_max:
                            local_stalled_max = n_dry

                        # (C) Continuous first-order mass decay: pw *= exp(-k * dt)
                        if self.k_decay_day > 0.0:
                            w_sub[idx3] = w_sub[idx3] * self.decay_factor

                        # (D) Gaining river capture (Q_riv < 0) in L1 -> state 5
                        qr_p = ctx.q_riv_sp[rcn2]
                        in_l1 = zn >= ctx.botm_t[0, rcn2]
                        gain = (~oob) & (qr_p < -10.0) & in_l1
                        if gain.any():
                            p_cap = (1.0 - torch.exp(-(-qr_p / 30000.0).clamp(0.0, 2.0) * (DT_STD / 10.0))).clamp(0.0, 0.85)
                            cap = gain & (torch.rand(n3, device=device) < p_cap)
                            if cap.any():
                                s_sub[idx3[cap]] = 5

                        # (E) Optional IST mobile <-> immobile (state 3 <-> state 4)
                        if self.use_ist:
                            alive2 = (s_sub[idx3] == 3)
                            to_im = alive2 & (torch.rand(n3, device=device) < self.p34)
                            if to_im.any():
                                s_sub[idx3[to_im]] = 4

                    if self.use_ist:
                        idx4 = torch.nonzero(s_sub == 4, as_tuple=False).squeeze(1)
                        if idx4.numel() > 0:
                            if self.k_decay_day > 0.0:
                                w_sub[idx4] = w_sub[idx4] * self.decay_factor_im
                            to_mob = torch.rand(idx4.shape[0], device=device) < self.p43
                            if to_mob.any():
                                s_sub[idx4[to_mob]] = 3

                # (F) Accumulate concentration on Q4 snapshot quarters
                slot_info = slot_by_local_qi.get(local_qi)
                slot = slot_info[0] if slot_info is not None else -1
                yr_now = slot_info[1] if slot_info is not None else -1
                if slot != cur_slot:
                    flush_slot(cur_slot, cur_yr)
                    acc_l1.zero_()
                    acc_l2.zero_()
                    acc_l3.zero_()
                    acc_n = 0
                    cur_slot = slot
                    cur_yr = yr_now

                if cur_slot >= 0 and n_hi > 0:
                    mob_idx = torch.nonzero(st[:n_hi] == 3, as_tuple=False).squeeze(1)
                    if mob_idx.numel() > 0:
                        xm_b = px[mob_idx]
                        ym_b = py[mob_idx]
                        zm_b = pz[mob_idx]
                        wm_b = pw[mob_idx]
                        # Apply bridge fade multiplier if needed (yr >= 1990 for SP, yr >= 1995 for FC)
                        w_sp, w_fc = bridge_region_multipliers(cur_yr)
                        if w_sp < 1.0 or w_fc < 1.0:
                            reg_b = sreg[mob_idx]
                            if w_sp < 1.0:
                                wm_b = torch.where(reg_b == 1, wm_b * w_sp, wm_b)
                            if w_fc < 1.0:
                                wm_b = torch.where(reg_b == 2, wm_b * w_fc, wm_b)

                        cb = torch.round((xm_b - ctx.x0) / ctx.dx).clamp(0, ctx.ncol - 1).to(torch.int64)
                        rb = torch.round((ctx.y0 - ym_b) / ctx.dy).clamp(0, ctx.nrow - 1).to(torch.int64)
                        rcb = rb * ctx.ncol + cb
                        p38 = ctx.mf_to_p38_t[rcb]
                        ok_p = (p38 >= 0) & (wm_b > 0.0)
                        if ok_p.any():
                            p_ok = p38[ok_p]
                            z_ok = zm_b[ok_p]
                            w_ok = wm_b[ok_p]
                            rc_ok = rcb[ok_p]
                            b0 = ctx.botm_t[0, rc_ok]
                            b1 = ctx.botm_t[1, rc_ok]
                            b2 = ctx.botm_t[2, rc_ok]
                            m_l1 = z_ok >= b0
                            m_l2 = (z_ok < b0) & (z_ok >= b1)
                            m_l3 = (z_ok < b1) & (z_ok >= b2)
                            if m_l1.any():
                                acc_l1.scatter_add_(0, p_ok[m_l1], w_ok[m_l1])
                            if m_l2.any():
                                acc_l2.scatter_add_(0, p_ok[m_l2], w_ok[m_l2])
                            if m_l3.any():
                                acc_l3.scatter_add_(0, p_ok[m_l3], w_ok[m_l3])
                    acc_n += 1

            flush_slot(cur_slot, cur_yr)

        return local_stalled_max

    def run_half1(self, ctx: ValleyHalfGPUFlowContext) -> None:
        if self.empty or self.half2_only:
            return
        t0 = time.perf_counter()
        device = ctx.device

        # Skip Half 1 GPU work entirely if zero mass emitted in 1915..1978
        if float(self.mass_a_step[:N_STEPS_HALF1].sum()) <= 0.0:
            self.checkpoint = None
            return

        r_lut_t = torch.from_numpy(self.retardation_by_zone).to(device)
        r_flat = r_lut_t[ctx.zone_flat.clamp(0, 9)]

        state = {
            "px": torch.zeros(self.n_buf, dtype=torch.float32, device=device),
            "py": torch.zeros(self.n_buf, dtype=torch.float32, device=device),
            "pz": torch.zeros(self.n_buf, dtype=torch.float32, device=device),
            "pmix": torch.full((self.n_buf,), 6.0, dtype=torch.float32, device=device),
            "pw": torch.zeros(self.n_buf, dtype=torch.float32, device=device),
            "st": torch.zeros(self.n_buf, dtype=torch.int8, device=device),
            "dist": torch.zeros(self.n_buf, dtype=torch.float32, device=device),
            "sreg": torch.zeros(self.n_buf, dtype=torch.int8, device=device),
            "n_hi": 0,
            "ring_cursor": 0,
        }
        # Half 1 Q4 snapshot map: yr 1915..1978 -> local_qi = (yr-1915)*4+3, slot = yr-1915
        slots_h1 = {(yr - 1915) * 4 + 3: (yr - 1915, yr) for yr in range(1915, 1979)}
        stalled = self._run_segment(
            ctx, 0, N_STEPS_HALF1, 0,
            self.src_mass_a, self.mass_a_step, self.emit_a,
            state, slots_h1, r_flat,
        )
        self.dry_stalled_max = max(self.dry_stalled_max, stalled)

        # Checkpoint end-of-1978Q4 live particle state to CPU RAM
        n_hi = state["n_hi"]
        self.checkpoint = {
            "n_hi": n_hi,
            "ring_cursor": state["ring_cursor"],
            "px": state["px"][:n_hi].cpu().numpy(),
            "py": state["py"][:n_hi].cpu().numpy(),
            "pz": state["pz"][:n_hi].cpu().numpy(),
            "pmix": state["pmix"][:n_hi].cpu().numpy(),
            "pw": state["pw"][:n_hi].cpu().numpy(),
            "st": state["st"][:n_hi].cpu().numpy(),
            "dist": state["dist"][:n_hi].cpu().numpy(),
            "sreg": state["sreg"][:n_hi].cpu().numpy(),
        }
        del state, r_lut_t, r_flat
        torch.cuda.empty_cache()
        self.runtime_s += time.perf_counter() - t0
        print(
            f"  [H1 {self.name:10s} {self.track_label:3s}] n_hi={n_hi:,}/{self.n_buf:,} | "
            f"1978 L1 peak={self.conc[63,0].max():.2f} | dry_stalled={stalled} | {self.runtime_s:.1f}s"
        )

    def run_half2(self, ctx: ValleyHalfGPUFlowContext) -> None:
        if self.empty:
            return
        t0 = time.perf_counter()
        device = ctx.device
        r_lut_t = torch.from_numpy(self.retardation_by_zone).to(device)
        r_flat = r_lut_t[ctx.zone_flat.clamp(0, 9)]

        state = {
            "px": torch.zeros(self.n_buf, dtype=torch.float32, device=device),
            "py": torch.zeros(self.n_buf, dtype=torch.float32, device=device),
            "pz": torch.zeros(self.n_buf, dtype=torch.float32, device=device),
            "pmix": torch.full((self.n_buf,), 6.0, dtype=torch.float32, device=device),
            "pw": torch.zeros(self.n_buf, dtype=torch.float32, device=device),
            "st": torch.zeros(self.n_buf, dtype=torch.int8, device=device),
            "dist": torch.zeros(self.n_buf, dtype=torch.float32, device=device),
            "sreg": torch.zeros(self.n_buf, dtype=torch.int8, device=device),
            "n_hi": 0,
            "ring_cursor": 0,
        }
        # Restore 1978 Q4 checkpoint seamlessly to GPU
        if self.checkpoint is not None:
            ck = self.checkpoint
            nh = int(ck["n_hi"])
            state["n_hi"] = nh
            state["ring_cursor"] = int(ck["ring_cursor"])
            if nh > 0:
                state["px"][:nh] = torch.from_numpy(ck["px"]).to(device)
                state["py"][:nh] = torch.from_numpy(ck["py"]).to(device)
                state["pz"][:nh] = torch.from_numpy(ck["pz"]).to(device)
                state["pmix"][:nh] = torch.from_numpy(ck["pmix"]).to(device)
                state["pw"][:nh] = torch.from_numpy(ck["pw"]).to(device)
                state["st"][:nh] = torch.from_numpy(ck["st"]).to(device)
                state["dist"][:nh] = torch.from_numpy(ck["dist"]).to(device)
                state["sreg"][:nh] = torch.from_numpy(ck["sreg"]).to(device)
            self.checkpoint = None  # Free CPU checkpoint memory

        # Segment 1: Historical 1979 Q1 .. 2026 Q4 (global steps 2304 .. 4031)
        slots_h2 = {(yr - 1979) * 4 + 3: (yr - 1915, yr) for yr in range(1979, 2027)}
        s1 = self._run_segment(
            ctx, N_STEPS_HALF1, FORK_STEP_GLOBAL, N_Q_HALF1,
            self.src_mass_a, self.mass_a_step, self.emit_a,
            state, slots_h2, r_flat,
        )

        # Clone exact GPU state at 2027 Q1 fork for Scenario B!
        state_b = {
            "px": state["px"].clone(),
            "py": state["py"].clone(),
            "pz": state["pz"].clone(),
            "pmix": state["pmix"].clone(),
            "pw": state["pw"].clone(),
            "st": state["st"].clone(),
            "dist": state["dist"].clone(),
            "sreg": state["sreg"].clone(),
            "n_hi": state["n_hi"],
            "ring_cursor": state["ring_cursor"],
        }

        # Scenario A: 2027..2036 -> slots 112..121
        slots_a = {(yr - 1979) * 4 + 3: (112 + (yr - 2027), yr) for yr in PROJ_YEARS}
        s2 = self._run_segment(
            ctx, FORK_STEP_GLOBAL, N_STEPS_TOTAL, N_Q_HALF1,
            self.src_mass_a, self.mass_a_step, self.emit_a,
            state, slots_a, r_flat,
        )
        del state

        # Scenario B: 2027..2036 -> slots 122..131
        slots_b = {(yr - 1979) * 4 + 3: (122 + (yr - 2027), yr) for yr in PROJ_YEARS}
        s3 = self._run_segment(
            ctx, FORK_STEP_GLOBAL, N_STEPS_TOTAL, N_Q_HALF1,
            self.src_mass_b, self.mass_b_step, self.emit_b,
            state_b, slots_b, r_flat,
        )
        del state_b, r_lut_t, r_flat
        torch.cuda.empty_cache()

        stalled = max(s1, s2, s3)
        self.dry_stalled_max = max(self.dry_stalled_max, stalled)
        assert self.dry_stalled_max == 0, f"DRY-L1 STALL ASSERTION FAILED in {self.name}/{self.track_label}: {self.dry_stalled_max}"
        dt_h2 = time.perf_counter() - t0
        self.runtime_s += dt_h2
        print(
            f"  [H2 {self.name:10s} {self.track_label:3s}] 1979={self.conc[64,0].max():.2f} -> "
            f"2026={self.conc[111,0].max():.2f} -> 2036A={self.conc[121,0].max():.2f} / "
            f"2036B={self.conc[131,0].max():.2f} | dry={self.dry_stalled_max} | {dt_h2:.1f}s"
        )


# ---------------------------------------------------------------------------
# E. coli 2-Half Seasonal Q3 GPU Burst Engine (t_1/2 = 14 d, dt = 2.0 d)
# ---------------------------------------------------------------------------
class EcoliGPUBurstRunner:
    """Runs 72-day Q3 GPU bursts across Half 1 (23 bursts) & Half 2 (35 bursts) + linear interpolation."""

    def __init__(self, grid: Any, gmap: dict[str, Any], ref_wt: dict[str, np.ndarray], catalog: dict[str, Any], rng_seed: int = 106) -> None:
        self.rng = np.random.default_rng(rng_seed)
        self.tr_wgs_utm = gmap["tr_wgs_utm"]
        self.xc = grid["xc"].astype(np.float64)
        self.yc = grid["yc"].astype(np.float64)
        self.x0 = float(self.xc[0])
        self.y0 = float(self.yc[0])
        self.dx = float(self.xc[1] - self.xc[0])
        self.dy = float(self.yc[0] - self.yc[1])
        self.idom0 = grid["idomain"][0]
        self.nrow, self.ncol = self.idom0.shape
        self.x_lo = float(self.xc[0] + 50.0)
        self.x_hi = float(self.xc[-1] - 50.0)
        self.y_lo = float(self.yc[-1] + 50.0)
        self.y_hi = float(self.yc[0] - 50.0)
        self.d_vad_ft_2d = ref_wt["d_vad_ft_2d"]
        self.catalog = catalog

        def vad_atten_at_utm(ux: float, uy: float) -> float:
            c = int(np.clip(round((ux - self.x0) / self.dx), 0, self.ncol - 1))
            r = int(np.clip(round((self.y0 - uy) / self.dy), 0, self.nrow - 1))
            if self.idom0[r, c] <= 0:
                return 0.0
            return float(math.exp(-float(self.d_vad_ft_2d[r, c]) / 4.0))

        # EPA 303(d) pathogen-impaired stream reaches
        with open(IMPAIRED_GEOJSON) as f:
            imp_gj = json.load(f)
        imp_pts = []
        for ft in imp_gj["features"]:
            p = ft["properties"]
            causes = [str(c).lower() for c in (p.get("causes") or [])]
            if not (p.get("on_303d") and any("pathogen" in c for c in causes)):
                continue
            geom = ft["geometry"]
            lines = geom["coordinates"] if geom["type"] == "MultiLineString" else [geom["coordinates"]]
            for line in lines:
                for pt in line:
                    ux, uy = self.tr_wgs_utm.transform(pt[0], pt[1])
                    if self.x_lo < ux < self.x_hi and self.y_lo < uy < self.y_hi:
                        imp_pts.append((ux, uy))
        self.imp_xy = np.array(imp_pts, dtype=np.float64) if imp_pts else np.zeros((0, 2))

        # Shallow-WT unsewered WSEO DOM wells
        self.dom_records = []
        for w in catalog["unsewered_dom_wells"]:
            ux, uy = self.tr_wgs_utm.transform(w["lon"], w["lat"])
            if self.x_lo < ux < self.x_hi and self.y_lo < uy < self.y_hi:
                att = vad_atten_at_utm(ux, uy)
                if att > 0.02:
                    self.dom_records.append((ux, uy, int(w["year"]), w["sewer_cutoff_year"], att))

        # Town of Jackson 2026 wellfield advisory & pre-1978 Flat Creek raw sewage outfall
        anchors_by_id = {a["id"]: a for a in catalog["anchors"]}
        toj26 = anchors_by_id["toj_wellfield_ecoli_2026"]
        self.toj26_ux, self.toj26_uy = self.tr_wgs_utm.transform(toj26["lon"], toj26["lat"])
        sew78 = anchors_by_id["toj_pre1978_sewer"]
        self.sew78_ux, self.sew78_uy = self.tr_wgs_utm.transform(sew78["lon"], sew78["lat"])

        # Estimated floodplain livestock & riparian cells
        rip_mask = (grid["irrig_mask"].astype(bool) | ref_wt["riv_mask_2d"]) & (self.idom0 > 0)
        ir_r, ir_c = np.nonzero(rip_mask)
        ir_att = np.exp(-self.d_vad_ft_2d[ir_r, ir_c] / 4.0)
        keep_ir = ir_att > 0.02
        self.ir_xy = np.column_stack([self.xc[ir_c[keep_ir]], self.yc[ir_r[keep_ir]]])
        ir_w = ir_att[keep_ir]
        self.ir_probs = ir_w / np.maximum(ir_w.sum(), 1e-9)

        # Historic unrecorded settlement shallow-WT cells (1915..1974)
        self.hist_settle_pts: list[dict[str, Any]] = []
        for s in catalog["historic_unrecorded_settlements"]:
            pts = sample_polygon_utm_cells(s["coords"], self.tr_wgs_utm, self.xc, self.yc, self.idom0)
            atts = np.array([vad_atten_at_utm(x, y) for x, y in pts], dtype=np.float64)
            keep = atts > 0.02
            if np.any(keep):
                self.hist_settle_pts.append({
                    "xy": pts[keep],
                    "probs": atts[keep] / atts[keep].sum(),
                    "weight_share": float(s["weight_share"]),
                    "activity": s["activity_by_year"],
                })

        self.census_pop = catalog["census_teton_county"]["by_year"]
        self.ranch_mult = catalog["ranching_irrigation_schedule"]["valley_multiplier_by_year"]

        self.conc_ver = np.zeros((N_STEPS_STD, 4, NY, NX), dtype=np.float32)
        self.conc_est = np.zeros((N_STEPS_STD, 4, NY, NX), dtype=np.float32)
        self.dt_days = 2.0
        self.n_burst_steps = 36
        k_ecoli = math.log(2.0) / 14.0
        self.p_dec = 1.0 - math.exp(-k_ecoli * self.dt_days)
        self.n_p_ver = 140_000
        self.n_p_est = 100_000
        self.dry_stalled_max = 0
        self.n_bursts_run = 0
        self.runtime_s = 0.0
        self.hist_burst_slots: list[int] = []
        self.scen_a_burst_slots: list[int] = []
        self.scen_b_burst_slots: list[int] = []

    def _run_burst(self, ctx: ValleyHalfGPUFlowContext, qi: int, bx_np: np.ndarray, by_np: np.ndarray, w_np: np.ndarray, scale_cfu: float) -> tuple[np.ndarray, np.ndarray, int]:
        device = ctx.device
        ctx.prepare_sp(qi)
        n_p = len(bx_np)
        px = torch.from_numpy(bx_np.astype(np.float32)).to(device)
        py = torch.from_numpy(by_np.astype(np.float32)).to(device)
        pw = torch.from_numpy(w_np.astype(np.float32)).to(device)

        c0 = torch.round((px - ctx.x0) / ctx.dx).clamp(0, ctx.ncol - 1).to(torch.int64)
        r0 = torch.round((ctx.y0 - py) / ctx.dy).clamp(0, ctx.nrow - 1).to(torch.int64)
        rc0 = r0 * ctx.ncol + c0
        z_top0 = ctx.z_top_wet_sp[rc0]
        pz = z_top0 - 0.25 - torch.rand(n_p, device=device) * 2.5
        st = torch.zeros(n_p, dtype=torch.int8, device=device)
        batch_sz = max(1, n_p // self.n_burst_steps)

        acc_l1 = torch.zeros(N_PIX, dtype=torch.float32, device=device)
        acc_l2 = torch.zeros(N_PIX, dtype=torch.float32, device=device)
        stalled = 0

        with torch.no_grad():
            for s in range(self.n_burst_steps):
                a0 = s * batch_sz
                a1 = min(n_p, a0 + batch_sz)
                if a0 < a1:
                    st[a0:a1] = 3
                idx = torch.nonzero(st == 3, as_tuple=False).squeeze(1)
                if idx.numel() == 0:
                    continue
                x3, y3, z3 = px[idx], py[idx], pz[idx]
                cf = ((x3 - ctx.x0) / ctx.dx).clamp(0.0, ctx.ncol - 1.001)
                rf = ((ctx.y0 - y3) / ctx.dy).clamp(0.0, ctx.nrow - 1.001)
                ci = torch.round(cf).clamp(0, ctx.ncol - 1).to(torch.int64)
                ri = torch.round(rf).clamp(0, ctx.nrow - 1).to(torch.int64)
                rci = ri * ctx.ncol + ci
                kf, _ = compute_kf(z3, rci, ctx.z_mid_sp, ctx.botm_t, ctx.k_wet_sp)
                vx, vy, vz = trilinear_vel_4(ctx.vel_sp, cf, rf, kf, ctx.nrow, ctx.ncol)
                vx = vx / 1.2
                vy = vy / 1.2
                vz = vz / 1.2
                vm = torch.sqrt(vx * vx + vy * vy + vz * vz)
                sig = torch.sqrt(2.0 * 3.0 * vm * self.dt_days + 0.05)
                xn = (x3 + vx * self.dt_days + torch.randn_like(x3) * sig).clamp(ctx.x_lo, ctx.x_hi)
                yn = (y3 + vy * self.dt_days + torch.randn_like(y3) * sig).clamp(ctx.y_lo, ctx.y_hi)
                zn = z3 + vz * self.dt_days + torch.randn_like(z3) * (0.15 * sig)
                cn = torch.round((xn - ctx.x0) / ctx.dx).clamp(0, ctx.ncol - 1).to(torch.int64)
                rn = torch.round((ctx.y0 - yn) / ctx.dy).clamp(0, ctx.nrow - 1).to(torch.int64)
                rcn = rn * ctx.ncol + cn
                z_cap = ctx.z_top_wet_sp[rcn]
                z_bot = ctx.botm_t[2, rcn] + 0.5
                zn = zn.clamp(min=z_bot, max=z_cap)

                n_dry = int(((~ctx.sat0_wet_sp[rcn]) & (zn >= ctx.botm_t[0, rcn])).sum().item())
                if n_dry > stalled:
                    stalled = n_dry

                px[idx], py[idx], pz[idx] = xn, yn, zn
                dead = torch.rand(idx.shape[0], device=device) < self.p_dec
                if dead.any():
                    st[idx[dead]] = 7

                if s >= self.n_burst_steps - 6:
                    al = torch.nonzero(st == 3, as_tuple=False).squeeze(1)
                    if al.numel() > 0:
                        ca = torch.round((px[al] - ctx.x0) / ctx.dx).clamp(0, ctx.ncol - 1).to(torch.int64)
                        ra = torch.round((ctx.y0 - py[al]) / ctx.dy).clamp(0, ctx.nrow - 1).to(torch.int64)
                        rca = ra * ctx.ncol + ca
                        p38 = ctx.mf_to_p38_t[rca]
                        ok = p38 >= 0
                        if ok.any():
                            p_ok = p38[ok]
                            z_ok = pz[al[ok]]
                            w_ok = pw[al[ok]]
                            b0 = ctx.botm_t[0, rca[ok]]
                            m1 = z_ok >= b0
                            m2 = ~m1
                            if m1.any():
                                acc_l1.scatter_add_(0, p_ok[m1], w_ok[m1])
                            if m2.any():
                                acc_l2.scatter_add_(0, p_ok[m2], w_ok[m2])

        c1 = (acc_l1 / 6.0 * scale_cfu / ctx.v_pore_38_t[0].clamp(min=1.0)).cpu().numpy().reshape(NY, NX)
        c2 = (acc_l2 / 6.0 * scale_cfu / ctx.v_pore_38_t[1].clamp(min=1.0)).cpu().numpy().reshape(NY, NX)
        c1 = gaussian_filter(c1, sigma=0.55)
        c2 = gaussian_filter(c2, sigma=0.55)
        return c1, c2, stalled

    def _run_year_spec(self, ctx: ValleyHalfGPUFlowContext, slot: int, yr: int, mode: str, local_qi: int) -> None:
        rng = self.rng
        b_mult = 1.0 if mode != "B" else (1.0 - 0.55 * (yr - 2026) / 10.0)
        pop_yr = float(self.census_pop.get(str(min(yr, 2026)), 23600))

        # Pre-1919 Verified E. coli baseline: strictly 0.0 before Jackson's 1919 sewer outfall
        # (historical livestock/ranching & homestead cesspools live on the Holistic/Estimated track only).
        if yr < 1919:
            c1_v = np.zeros((NY, NX), dtype=np.float32)
            c2_v = np.zeros((NY, NX), dtype=np.float32)
            st1 = 0
        else:
            # Smooth 303(d) impaired-stream corridor ramp: 0.15 in 1919 -> 0.35 by 1960 -> 1.00 by 1996 (exact 1.0 for 1996..2036!)
            if yr >= 1996:
                imp_hist_mult = 1.0
            elif yr >= 1960:
                imp_hist_mult = 0.35 + 0.65 * ((yr - 1960.0) / 36.0)
            else:
                imp_hist_mult = 0.15 + 0.20 * ((yr - 1919.0) / 41.0)

            pts_x, pts_y, pts_w = [], [], []
            n_imp = int(self.n_p_ver * 0.55)
            if len(self.imp_xy) > 0:
                pk = rng.integers(0, len(self.imp_xy), size=n_imp)
                pts_x.append(self.imp_xy[pk, 0] + rng.normal(0.0, 55.0, size=n_imp))
                pts_y.append(self.imp_xy[pk, 1] + rng.normal(0.0, 55.0, size=n_imp))
                pts_w.append(np.full(n_imp, imp_hist_mult * b_mult, dtype=np.float32))

            act_dom = [d for d in self.dom_records if d[2] <= yr and (d[3] is None or yr < d[3])]
            n_dom = int(self.n_p_ver * 0.40)
            if act_dom:
                dw = np.array([d[4] for d in act_dom], dtype=np.float64)
                dp = dw / dw.sum()
                pk = rng.choice(len(act_dom), size=n_dom, p=dp)
                arr_d = np.array([[d[0], d[1]] for d in act_dom], dtype=np.float64)
                pts_x.append(arr_d[pk, 0] + rng.normal(0.0, 35.0, size=n_dom))
                pts_y.append(arr_d[pk, 1] + rng.normal(0.0, 35.0, size=n_dom))
                growth_scale = len(act_dom) / max(1.0, len(self.dom_records))
                pts_w.append((0.65 * growth_scale * b_mult * np.ones(n_dom)).astype(np.float32))
            else:
                n_dom = 0

            # Remaining 5%: pre-1978 Flat Creek raw sewage (1919..1977) OR 2026 Town wellfield advisory
            n_rem = self.n_p_ver - n_imp - n_dom
            if 1919 <= yr <= 1977:
                # Peaks in 1977 (EPA EIS raw sewage peak), shuts off completely in 1978 when WWTP starts!
                sew_scale = 0.55 + 1.55 * (pop_yr / 8000.0)
                pts_x.append(self.sew78_ux + rng.normal(0.0, 120.0, size=n_rem))
                pts_y.append(self.sew78_uy + rng.normal(0.0, 120.0, size=n_rem))
                pts_w.append(np.full(n_rem, sew_scale, dtype=np.float32))
            else:
                toj_w = 1.4 if yr == 2026 else (0.35 if (mode == "A" and yr > 2026) else 0.0)
                pts_x.append(self.toj26_ux + rng.normal(0.0, 110.0, size=n_rem))
                pts_y.append(self.toj26_uy + rng.normal(0.0, 110.0, size=n_rem))
                pts_w.append(np.full(n_rem, toj_w, dtype=np.float32))

            bx_v = np.clip(np.concatenate(pts_x), self.x_lo + 10.0, self.x_hi - 10.0)
            by_v = np.clip(np.concatenate(pts_y), self.y_lo + 10.0, self.y_hi - 10.0)
            bw_v = np.concatenate(pts_w)
            c1_v, c2_v, st1 = self._run_burst(ctx, local_qi, bx_v, by_v, bw_v, scale_cfu=2.4e5)

        # Estimated floodplain livestock & riparian + pre-1975 unrecorded settlement cesspools
        rm = float(self.ranch_mult.get(str(min(yr, 2026)), 1.0))
        n_settle_p = int(self.n_p_est * 0.25) if yr < 1975 else 0
        n_rip_p = self.n_p_est - n_settle_p
        ex_list, ey_list, ew_list = [], [], []
        pk_e = rng.choice(len(self.ir_xy), size=n_rip_p, p=self.ir_probs)
        ex_list.append(self.ir_xy[pk_e, 0] + rng.normal(0.0, 50.0, size=n_rip_p))
        ey_list.append(self.ir_xy[pk_e, 1] + rng.normal(0.0, 50.0, size=n_rip_p))
        ew_list.append(np.full(n_rip_p, rm * b_mult * (self.n_p_est / float(n_rip_p)), dtype=np.float32))

        if n_settle_p > 0 and self.hist_settle_pts:
            sw = np.array([
                h["weight_share"] * float(h["activity"].get(str(yr), 0.0))
                for h in self.hist_settle_pts
            ], dtype=np.float64)
            if sw.sum() > 0:
                sp = sw / sw.sum()
                chosen = rng.choice(len(self.hist_settle_pts), size=n_settle_p, p=sp)
                sx = np.empty(n_settle_p, dtype=np.float64)
                sy = np.empty(n_settle_p, dtype=np.float64)
                for hi, h in enumerate(self.hist_settle_pts):
                    m = (chosen == hi)
                    cnt_h = int(m.sum())
                    if cnt_h > 0:
                        pk_h = rng.choice(len(h["xy"]), size=cnt_h, p=h["probs"])
                        sx[m] = h["xy"][pk_h, 0] + rng.normal(0.0, 45.0, size=cnt_h)
                        sy[m] = h["xy"][pk_h, 1] + rng.normal(0.0, 45.0, size=cnt_h)
                ex_list.append(sx)
                ey_list.append(sy)
                ew_list.append(np.full(n_settle_p, 0.85 * float(sw.sum()), dtype=np.float32))

        bx_e = np.clip(np.concatenate(ex_list), self.x_lo + 10.0, self.x_hi - 10.0)
        by_e = np.clip(np.concatenate(ey_list), self.y_lo + 10.0, self.y_hi - 10.0)
        bw_e = np.concatenate(ew_list)
        c1_e, c2_e, st2 = self._run_burst(ctx, local_qi, bx_e, by_e, bw_e, scale_cfu=7.5e4)

        self.dry_stalled_max = max(self.dry_stalled_max, st1, st2)
        self.n_bursts_run += 1
        for arr, c1, c2 in ((self.conc_ver, c1_v, c2_v), (self.conc_est, c1_e, c2_e)):
            arr[slot, 0] = np.minimum(c1, 950.0)
            arr[slot, 1] = np.minimum(c2, 180.0)
            arr[slot, 2] = 0.0
            arr[slot, 3] = np.minimum(0.85 * c1 + 0.15 * c2, 950.0)

    def run_half1(self, ctx: ValleyHalfGPUFlowContext) -> None:
        t0 = time.perf_counter()
        # 24 Q3 bursts: every 3rd yr 1915..1975 (incl. 1915 & 1918 strictly 0 ver) + 1919 (sewer start) + 1977 + 1978
        h1_years = sorted(set(list(range(1915, 1976, 3)) + [1919, 1977, 1978]))
        assert len(h1_years) == 24
        for yr in h1_years:
            slot = yr - START_YEAR
            local_qi = (yr - 1915) * 4 + 2  # Q3 warm-season high-water
            self._run_year_spec(ctx, slot, yr, "H", local_qi)
            self.hist_burst_slots.append(slot)
        dt = time.perf_counter() - t0
        self.runtime_s += dt
        print(
            f"  [H1 {'ecoli':10s}    ] {len(h1_years)} bursts | "
            f"1918 ver={self.conc_ver[3,0].max():.2f}, 1919 ver={self.conc_ver[4,0].max():.1f}, "
            f"1977 peak={self.conc_ver[62,0].max():.1f} -> 1978 peak={self.conc_ver[63,0].max():.1f} CFU/100mL | "
            f"dry={self.dry_stalled_max} | {dt:.1f}s"
        )

    def run_half2(self, ctx: ValleyHalfGPUFlowContext) -> None:
        t0 = time.perf_counter()
        # Half 2 bursts: 1979..1995 every 2nd yr + 1996..2026 every 2nd yr + explicit 2009, 2010 (Wilson cutoff) & 2025 (pre-advisory)!
        h2_hist_years = sorted(set(list(range(1979, 1996, 2)) + list(range(1996, 2027, 2)) + [2009, 2010, 2025]))
        for yr in h2_hist_years:
            slot = yr - START_YEAR
            local_qi = (yr - 1979) * 4 + 2
            self._run_year_spec(ctx, slot, yr, "H", local_qi)
            self.hist_burst_slots.append(slot)
        for yr in (2028, 2030, 2032, 2034, 2036):
            local_qi = (yr - 1979) * 4 + 2
            slot_a = 112 + (yr - 2027)
            slot_b = 122 + (yr - 2027)
            self._run_year_spec(ctx, slot_a, yr, "A", local_qi)
            self._run_year_spec(ctx, slot_b, yr, "B", local_qi)
            self.scen_a_burst_slots.append(slot_a)
            self.scen_b_burst_slots.append(slot_b)

        assert self.dry_stalled_max == 0, f"DRY-L1 STALL ASSERTION FAILED in E. coli: {self.dry_stalled_max}"

        # Linearly interpolate all gap years cleanly across historical (0..111) and A/B (112..121, 122..131)
        hs = sorted(self.hist_burst_slots)
        for i in range(len(hs) - 1):
            s0, s1 = hs[i], hs[i + 1]
            for s in range(s0 + 1, s1):
                w = (s - s0) / float(s1 - s0)
                self.conc_ver[s] = (1.0 - w) * self.conc_ver[s0] + w * self.conc_ver[s1]
                self.conc_est[s] = (1.0 - w) * self.conc_est[s0] + w * self.conc_est[s1]

        for base_off in (112, 122):
            # 2027 blends 2026 (slot 111) and 2028 (base_off + 1)
            self.conc_ver[base_off] = 0.5 * (self.conc_ver[T_2026_IDX] + self.conc_ver[base_off + 1])
            self.conc_est[base_off] = 0.5 * (self.conc_est[T_2026_IDX] + self.conc_est[base_off + 1])
            for k in (2, 4, 6, 8):  # 2029, 2031, 2033, 2035
                self.conc_ver[base_off + k] = 0.5 * (self.conc_ver[base_off + k - 1] + self.conc_ver[base_off + k + 1])
                self.conc_est[base_off + k] = 0.5 * (self.conc_est[base_off + k - 1] + self.conc_est[base_off + k + 1])

        # Explicit temporal-causality assertions:
        # 1) 1915-1918 Verified E. coli strictly 0.0 (pre-sewer / pre-303d)
        # 2) 2025 Town Wellfield (row=221, col=163) < 1.0 CFU/100mL (no 2026 boil-advisory backward leak!)
        # 3) 2026 Town Wellfield (row=221, col=163) >= 800.0 CFU/100mL
        ecoli_pre19_max = float(self.conc_ver[:4].max())
        wf_2025 = float(self.conc_ver[110, 0, 221, 163])
        wf_2026 = float(self.conc_ver[111, 0, 221, 163])
        assert ecoli_pre19_max == 0.0, f"1915-1918 Verified E. coli strict zero violated: {ecoli_pre19_max}"
        assert wf_2025 < 1.0, f"2025 Town Wellfield E. coli backward leak violated: {wf_2025:.3f} >= 1.0"
        assert wf_2026 >= 800.0, f"2026 Town Wellfield E. coli advisory too low: {wf_2026:.1f} < 800.0"

        dt = time.perf_counter() - t0
        self.runtime_s += dt
        print(
            f"  [H2 {'ecoli':10s}    ] {len(h2_hist_years) + 10} bursts (total {self.n_bursts_run}) | "
            f"WF(221,163): 2025={wf_2025:.3f} -> 2026={wf_2026:.1f} | "
            f"2026 ver={self.conc_ver[111,0].max():.1f}, est={self.conc_est[111,0].max():.1f} CFU/100mL | "
            f"dry={self.dry_stalled_max} | {dt:.1f}s"
        )


# ---------------------------------------------------------------------------
# Binary Export Writers (EXACT SHARED CONTRACT: VPL1 + 132/134-step VPH1)
# ---------------------------------------------------------------------------
def write_tier1_vpl1(
    path: Path,
    gmap: dict[str, Any],
    q_init_2026: np.ndarray,
) -> dict[str, Any]:
    """Write Tier 1 data/valley_plumes_2026_init.bin (VPL1, 80-byte header, RAW uncompressed)."""
    n_active = gmap["n_active"]
    bitset = gmap["bitset"]
    l1_botm_bytes = gmap["l1_botm_ft_x2"].tobytes()

    bitset_off = 80
    l1_botm_off = align4(bitset_off + len(bitset))
    contam_meta_off = align4(l1_botm_off + len(l1_botm_bytes))
    toc_off = align4(contam_meta_off + 6 * 32)
    payload_off = align4(toc_off + 48 * 12)

    payload_parts: list[bytes] = []
    toc_entries: list[tuple[int, int, int]] = []
    cur_off = payload_off
    total_runs = 0
    for cid in range(6):
        for h in range(4):
            for tr in range(2):
                chunk, n_runs = encode_sparse_rle(q_init_2026[cid, h, tr])
                if n_runs > 0:
                    toc_entries.append((cur_off, len(chunk), n_runs))
                    payload_parts.append(chunk)
                    cur_off += len(chunk)
                    total_runs += n_runs
                else:
                    toc_entries.append((0, 0, 0))

    header = struct.pack(
        "<4sHHHHBBBBddddIIIIII8s",
        b"VPL1",
        1,
        0,
        NX,
        NY,
        6,
        4,
        2,
        0,
        X_MIN_3857,
        Y_MIN_3857,
        DX,
        DY,
        n_active,
        bitset_off,
        l1_botm_off,
        contam_meta_off,
        toc_off,
        payload_off,
        b"\x00" * 8,
    )
    assert len(header) == 80

    contam_meta = b"".join(
        struct.pack(
            "<12sfffff",
            c["id"].encode("ascii").ljust(12, b"\x00")[:12],
            float(c["c_min"]),
            float(c["c_max"]),
            float(c["c_adv"]),
            float(c["c_mcl"]),
            1.0,
        )
        for c in CONTAMINANTS
    )
    assert len(contam_meta) == 192

    toc_bytes = b"".join(struct.pack("<III", o, l, r) for o, l, r in toc_entries)
    assert len(toc_bytes) == 576

    buf = bytearray()
    buf += header
    buf += bitset
    buf += b"\x00" * (l1_botm_off - len(buf))
    buf += l1_botm_bytes
    buf += b"\x00" * (contam_meta_off - len(buf))
    buf += contam_meta
    buf += b"\x00" * (toc_off - len(buf))
    buf += toc_bytes
    buf += b"\x00" * (payload_off - len(buf))
    for p in payload_parts:
        buf += p

    path.parent.mkdir(parents=True, exist_ok=True)
    raw = bytes(buf)
    path.write_bytes(raw)
    gz_len = len(gzip.compress(raw, compresslevel=6))
    return {"path": str(path), "raw_bytes": len(raw), "gzip_bytes": gz_len, "total_runs": total_runs}


def write_tier2_vph1(
    path: Path,
    cinfo: dict[str, Any],
    q_hist: np.ndarray,
) -> dict[str, Any]:
    """Write Tier 2 data/plumes/hist_<name>.bin (VPH1, 132/134 steps, t_fork_idx=112, RAW uncompressed)."""
    cid = int(cinfo["cid"])
    n_steps = int(q_hist.shape[0])
    steps_meta_off = 80
    toc_off = align4(steps_meta_off + n_steps * 8)
    payload_off = align4(toc_off + n_steps * 4 * 2 * 12)

    smeta_parts: list[bytes] = []
    for s in range(n_steps):
        if s < T_FORK_IDX:
            yr, qtr, tag = float(START_YEAR + s), 4, 0
        elif s < T_FORK_IDX + 10:
            yr, qtr, tag = 2027.0 + (s - T_FORK_IDX), 4, 1
        elif s < T_FORK_IDX + 20:
            yr, qtr, tag = 2027.0 + (s - (T_FORK_IDX + 10)), 4, 2
        elif s == T_FORK_IDX + 20:
            yr, qtr, tag = 2026.0, 4, 3  # 150 GPM dewatering
        else:
            yr, qtr, tag = 2026.0, 4, 4  # 400 GPM dewatering
        smeta_parts.append(struct.pack("<fBBH", yr, qtr, tag, 0))
    steps_meta_bytes = b"".join(smeta_parts)

    payload_parts: list[bytes] = []
    toc_entries: list[tuple[int, int, int]] = []
    cur_off = payload_off
    total_runs = 0
    for s in range(n_steps):
        for h in range(4):
            for tr in range(2):
                chunk, n_runs = encode_sparse_rle(q_hist[s, h, tr])
                if n_runs > 0:
                    toc_entries.append((cur_off, len(chunk), n_runs))
                    payload_parts.append(chunk)
                    cur_off += len(chunk)
                    total_runs += n_runs
                else:
                    toc_entries.append((0, 0, 0))

    header = struct.pack(
        "<4sHBBBBHHHHHffffIII32s",
        b"VPH1",
        1,
        cid,
        4,
        2,
        0,
        n_steps,
        T_FORK_IDX,
        NX,
        NY,
        0,
        float(cinfo["c_min"]),
        float(cinfo["c_max"]),
        float(cinfo["c_adv"]),
        float(cinfo["c_mcl"]),
        steps_meta_off,
        toc_off,
        payload_off,
        b"\x00" * 32,
    )
    assert len(header) == 80

    toc_bytes = b"".join(struct.pack("<III", o, l, r) for o, l, r in toc_entries)

    buf = bytearray()
    buf += header
    buf += steps_meta_bytes
    buf += b"\x00" * (toc_off - len(buf))
    buf += toc_bytes
    buf += b"\x00" * (payload_off - len(buf))
    for p in payload_parts:
        buf += p

    path.parent.mkdir(parents=True, exist_ok=True)
    raw = bytes(buf)
    path.write_bytes(raw)
    gz_len = len(gzip.compress(raw, compresslevel=6))
    return {"path": str(path), "n_steps": n_steps, "raw_bytes": len(raw), "gzip_bytes": gz_len, "total_runs": total_runs}


# ---------------------------------------------------------------------------
# Main 112-Year Pipeline
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="112-Year Holistic Jackson Hole Valley 3D GPU Contaminant Transport Model"
    )
    parser.add_argument(
        "--format",
        choices=("vph2", "vph1"),
        default="vph2",
        help="Tier 2 plume history binary format: compact VPH2-L1WS (default) or legacy VPH1",
    )
    args = parser.parse_args(argv)
    tier2_fmt = args.format.upper()

    t_wall0 = time.perf_counter()
    assert torch.cuda.is_available(), "CUDA GPU required!"
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed(SEED)
    torch.cuda.reset_peak_memory_stats(device)

    print(f"=== Neon-Model (Wave 2): 112-Year Holistic Valley 3D GPU Model 1915-2026+A/B ({gpu_name}) ===")

    with open(CATALOG_1915_JSON) as f:
        catalog = json.load(f)
    with open(RESEARCH_1915_JSON) as f:
        research = json.load(f)
    with open(FLOW_HALF1_QA_JSON) as f:
        hydro_qa_1915 = json.load(f)

    grid = np.load(GRID_NPZ)
    gmap = build_grid_mapping(grid)
    ref_wt = compute_invariant_reference_wt(grid, gmap)

    active = gmap["active"]
    active_flat = gmap["active_flat"]
    tr_utm_3857 = gmap["tr_utm_3857"]
    tr_wgs_utm = gmap["tr_wgs_utm"]
    tr_wgs_3857 = gmap["tr_wgs_3857"]
    ws_weights_38 = gmap["ws_weights"]
    xc = grid["xc"].astype(np.float64)
    yc = grid["yc"].astype(np.float64)
    idom0 = grid["idomain"][0]
    zone0 = grid["zone_id"][0]
    irrig_mask = grid["irrig_mask"].astype(bool)
    x_lo, x_hi = float(xc[0] + 50.0), float(xc[-1] - 50.0)
    y_lo, y_hi = float(yc[-1] + 50.0), float(yc[0] - 50.0)
    alluv_mf = (idom0 > 0) & np.isin(zone0, [1, 2, 3, 7, 8])

    print(f"Grid EPSG:3857 {NX}x{NY} (n_active={gmap['n_active']:,}, pixel={PIXEL_GROUND_M:.2f} m, area={PIXEL_AREA_KM2:.6f} km2)")

    ver_fields: dict[int, np.ndarray] = {}
    est_fields: dict[int, np.ndarray] = {}
    for c in CONTAMINANTS:
        ns = N_STEPS_BZ if c["cid"] == 3 else N_STEPS_STD
        ver_fields[c["cid"]] = np.zeros((ns, 4, NY, NX), dtype=np.float32)
        est_fields[c["cid"]] = np.zeros((ns, 4, NY, NX), dtype=np.float32)

    # -----------------------------------------------------------------------
    # PHASE 1: ZERO-DILUTION SUB-MODEL FUSION (np.maximum.at)
    # -----------------------------------------------------------------------
    t_fus0 = time.perf_counter()
    print("\n--- Phase 1: Zero-Dilution Sub-Model Fusion ---")

    # 1A) Fish Creek Nitrate (gpu_fish_creek_n.npz) — 1995..2036 (slots 80..131), strip 0.14 mg/L bg
    fc = np.load(FC_NPZ)
    fc_valid, fc_p38 = build_submodel_p38_map(fc["xc_50"], fc["yc_50"], tr_utm_3857, active_flat)
    fc_bbox_utm = (float(fc["x_min"]), float(fc["y_min"]), float(fc["x_max"]), float(fc["y_max"]))
    for yr in range(1995, 2027):
        s = yr - START_YEAR
        q = (yr - 1995) * 4 + 3
        l1 = np.maximum(np.maximum(fc["conc_l1a_a"][q].astype(np.float32) - 0.14, 0.0),
                        np.maximum(fc["conc_l1b_a"][q].astype(np.float32) - 0.14, 0.0))
        l2 = np.maximum(fc["conc_l2_a"][q].astype(np.float32) - 0.14, 0.0)
        l3 = np.maximum(fc["conc_l3_a"][q].astype(np.float32) - 0.14, 0.0)
        ws = np.maximum(fc["conc_ws_a"][q].astype(np.float32) - 0.14, 0.0)
        for h, arr in enumerate((l1, l2, l3, ws)):
            max_pool_sub_to_3857(ver_fields[0][s, h], arr, fc_valid, fc_p38)
    for i, yr in enumerate(PROJ_YEARS):
        qa = (yr - 1995) * 4 + 3
        qb = (yr - 2026) * 4 + 3
        for slot, src_sfx, qidx in ((112 + i, "a", qa), (122 + i, "b", qb)):
            l1 = np.maximum(np.maximum(fc[f"conc_l1a_{src_sfx}"][qidx].astype(np.float32) - 0.14, 0.0),
                            np.maximum(fc[f"conc_l1b_{src_sfx}"][qidx].astype(np.float32) - 0.14, 0.0))
            l2 = np.maximum(fc[f"conc_l2_{src_sfx}"][qidx].astype(np.float32) - 0.14, 0.0)
            l3 = np.maximum(fc[f"conc_l3_{src_sfx}"][qidx].astype(np.float32) - 0.14, 0.0)
            ws = np.maximum(fc[f"conc_ws_{src_sfx}"][qidx].astype(np.float32) - 0.14, 0.0)
            for h, arr in enumerate((l1, l2, l3, ws)):
                max_pool_sub_to_3857(ver_fields[0][slot, h], arr, fc_valid, fc_p38)
    print(f"  Fused gpu_fish_creek_n.npz (1995-2036, bg 0.14 stripped) | 1995={ver_fields[0][80,0].max():.2f}, 2026={ver_fields[0][111,0].max():.3f} mg/L")

    # 1B) South Park Nitrate & Ammonia (gpu_south_park_n.npz) — 1990..2036 (slots 75..131)
    sp = np.load(SP_NPZ)
    sp_valid, sp_p38 = build_submodel_p38_map(sp["xc_50"], sp["yc_50"], tr_utm_3857, active_flat)
    sp_bbox_utm = (float(sp["x_min"]), float(sp["y_min"]), float(sp["x_max"]), float(sp["y_max"]))
    sp_w = sp["well_screen_weights"].astype(np.float32)
    w0_sp, w1_sp, w2_sp = sp_w[0], sp_w[1], sp_w[2]
    w2_ok = w2_sp > 0.05

    def sp_fuse_step(slot: int, qidx: int, sfx: str) -> None:
        l1 = sp[f"conc_no3_l1_{sfx}"][qidx].astype(np.float32)
        l2 = sp[f"conc_no3_l2_{sfx}"][qidx].astype(np.float32)
        ws = sp[f"conc_no3_ws_{sfx}"][qidx].astype(np.float32)
        l3 = np.where(w2_ok, np.clip((ws - w0_sp * l1 - w1_sp * l2) / np.maximum(w2_sp, 1e-6), 0.0, np.maximum(l1, l2)), 0.0)
        for h, arr in enumerate((l1, l2, l3, ws)):
            max_pool_sub_to_3857(ver_fields[0][slot, h], arr, sp_valid, sp_p38)
        nh3 = sp[f"conc_nh3_l1_{sfx}"][qidx].astype(np.float32)
        max_pool_sub_to_3857(ver_fields[2][slot, 0], nh3, sp_valid, sp_p38)
        max_pool_sub_to_3857(ver_fields[2][slot, 3], nh3, sp_valid, sp_p38)

    for yr in range(1990, 2027):
        sp_fuse_step(yr - START_YEAR, (yr - 1990) * 4 + 3, "a")
    for i, yr in enumerate(PROJ_YEARS):
        q = (yr - 1990) * 4 + 3
        sp_fuse_step(112 + i, q, "a")
        sp_fuse_step(122 + i, q, "b")
    print(
        f"  Fused gpu_south_park_n.npz (1990-2036) | 1990 NO3={ver_fields[0][75,0].max():.2f}, NH3={ver_fields[2][75,0].max():.2f} | "
        f"2026 NO3={ver_fields[0][111,0].max():.3f}, NH3={ver_fields[2][111,0].max():.3f} mg/L"
    )

    # 1C) JAC PFAS (gpu_pfas_3d.npz) — 1979..2036 (slots 64..131); strictly 0.0 in slots 0..63!
    pf = np.load(PF_NPZ)
    pf_valid, pf_p38 = build_submodel_p38_map(pf["xc_50"], pf["yc_50"], tr_utm_3857, active_flat)
    for yr in range(1979, 2027):
        s = yr - START_YEAR
        q = (yr - 1979) * 4 + 3
        for h, k in enumerate(("conc_l1_ppt", "conc_l2_ppt", "conc_l3_ppt", "conc_well_screen_ppt")):
            max_pool_sub_to_3857(ver_fields[1][s, h], pf[k][q].astype(np.float32), pf_valid, pf_p38)
    for i, yr in enumerate(PROJ_YEARS):
        q = (yr - 1979) * 4 + 3
        b_scale = 1.0 - 0.30 * (yr - 2026) / 10.0
        for h, k in enumerate(("conc_l1_ppt", "conc_l2_ppt", "conc_l3_ppt", "conc_well_screen_ppt")):
            arr = pf[k][q].astype(np.float32)
            max_pool_sub_to_3857(ver_fields[1][112 + i, h], arr, pf_valid, pf_p38)
            max_pool_sub_to_3857(ver_fields[1][122 + i, h], arr * b_scale, pf_valid, pf_p38)
    jac_pfas_core_mask = ver_fields[1][T_2026_IDX, 0] >= 0.5
    print(
        f"  Fused gpu_pfas_3d.npz (1979-2036) | 1978={ver_fields[1][63,0].max():.1f}, "
        f"1979={ver_fields[1][64,0].max():.1f}, 2026={ver_fields[1][111,0].max():.1f} ppt"
    )

    # 1D) Downtown Jackson Benzene (gpu_jackson_benzene.npz) — collinear ramp 1986..2000 + S1/S2 dewatering
    bz = np.load(BZ_NPZ)
    bz_valid, bz_p38 = build_submodel_p38_map(bz["xc_25"], bz["yc_25"], tr_utm_3857, active_flat)
    bz_l1_s0 = bz["conc_l1_s0"][0].astype(np.float32)
    bz_l2_s0 = bz["conc_l2_s0"][0].astype(np.float32)
    bz_l1_s1 = bz["conc_l1_s1"][31].astype(np.float32)
    bz_l2_s1 = bz["conc_l2_s1"][31].astype(np.float32)
    bz_l1_s2 = bz["conc_l1_s2"][31].astype(np.float32)
    bz_l2_s2 = bz["conc_l2_s2"][31].astype(np.float32)

    def fuse_bz_core(slot: int, l1_arr: np.ndarray, l2_arr: np.ndarray, mult: float = 1.0) -> None:
        if mult <= 0.0:
            return
        a1 = l1_arr * mult
        a2 = l2_arr * mult
        ws = 0.85 * a1 + 0.15 * a2
        max_pool_sub_to_3857(ver_fields[3][slot, 0], a1, bz_valid, bz_p38)
        max_pool_sub_to_3857(ver_fields[3][slot, 1], a2, bz_valid, bz_p38)
        max_pool_sub_to_3857(ver_fields[3][slot, 3], ws, bz_valid, bz_p38)

    for yr in HIST_YEARS:
        ramp = max(0.0, min(1.0, 0.02 + 0.07 * (yr - 1986)))
        if ramp > 0.0:
            fuse_bz_core(yr - START_YEAR, bz_l1_s0, bz_l2_s0, ramp)
    for i, yr in enumerate(PROJ_YEARS):
        fuse_bz_core(112 + i, bz_l1_s0, bz_l2_s0, 1.0)
        b_wash = 10.0 ** (-0.1 * (yr - 2026))
        fuse_bz_core(122 + i, bz_l1_s0, bz_l2_s0, b_wash)
    fuse_bz_core(132, bz_l1_s1, bz_l2_s1, 1.0)
    fuse_bz_core(133, bz_l1_s2, bz_l2_s2, 1.0)
    print(
        f"  Fused gpu_jackson_benzene.npz (1986-2036) | 1985={ver_fields[3][70,0].max():.1f}, "
        f"1986={ver_fields[3][71,0].max():.1f}, 2026 S0={ver_fields[3][111,0].max():.1f}, "
        f"S1={ver_fields[3][132,0].max():.1f}, S2={ver_fields[3][133,0].max():.1f} ppb"
    )
    print(f"Phase 1 fusion complete in {time.perf_counter()-t_fus0:.2f}s")

    # Capture sub-model-only fused metrics BEFORE valley complement
    def compute_submodel_parity_metrics() -> dict[str, float]:
        return {
            "fish_creek_no3_max_l1": float(ver_fields[0][T_2026_IDX, 0][gmap["LON"] < -110.805].max()),
            "south_park_no3_max_l1": float(ver_fields[0][T_2026_IDX, 0][(gmap["LAT"] < 43.46) & (gmap["LAT"] > 43.38) & (gmap["LON"] > -110.82)].max()),
            "south_park_no3_area_gt2_ws_km2": float(((ver_fields[0][T_2026_IDX, 3] >= 2.0) & (gmap["LAT"] < 43.46) & (gmap["LAT"] > 43.38) & (gmap["LON"] > -110.82)).sum() * PIXEL_AREA_KM2),
            "south_park_nh3_max_l1": float(ver_fields[2][T_2026_IDX, 0].max()),
            "south_park_nh3_area_gt05_km2": float((ver_fields[2][T_2026_IDX, 0] >= 0.5).sum() * PIXEL_AREA_KM2),
            "jac_pfas_max_l1_ppt": float(ver_fields[1][T_2026_IDX, 0].max()),
            "jac_pfas_area_gt05_km2": float((ver_fields[1][T_2026_IDX, 0] >= 0.5).sum() * PIXEL_AREA_KM2),
            "jac_pfas_area_gt4_km2": float((ver_fields[1][T_2026_IDX, 0] >= 4.0).sum() * PIXEL_AREA_KM2),
            "jackson_benzene_s0_max_l1_ppb": float(ver_fields[3][T_2026_IDX, 0].max()),
            "jackson_benzene_s0_area_gt5_km2": float((ver_fields[3][T_2026_IDX, 0] >= 5.0).sum() * PIXEL_AREA_KM2),
            "jackson_benzene_s1_max_l1_ppb": float(ver_fields[3][132, 0].max()),
            "jackson_benzene_s2_max_l1_ppb": float(ver_fields[3][133, 0].max()),
        }

    sub_parity_pre = compute_submodel_parity_metrics()

    # -----------------------------------------------------------------------
    # PHASE 2: BUILD 112-YEAR SOURCE CATALOGS & TWO-HALF STREAMING GPU RWPT
    # -----------------------------------------------------------------------
    print("\n--- Phase 2: Building 112-Year Historical Source Schedules ---")
    step_q_global, step_yr_frac, step_yr_int, step_qtr_1_4 = build_global_step_calendar()
    census_pop = catalog["census_teton_county"]["by_year"]
    ranch_sched = catalog["ranching_irrigation_schedule"]
    pest_sched = catalog["pesticides_historical_schedule"]
    bridge_sp = catalog["bridge_sources"]["south_park_pre1990"]["sources"]
    bridge_fc = catalog["bridge_sources"]["fish_creek_pre1995"]["sources"]
    anchors_by_id = {a["id"]: a for a in catalog["anchors"]}
    landscape_by_id = {s["id"]: s for s in catalog["historic_landscape_sources"]}

    def in_sp(ux: float, uy: float) -> bool:
        return (sp_bbox_utm[0] <= ux <= sp_bbox_utm[2]) and (sp_bbox_utm[1] <= uy <= sp_bbox_utm[3])

    def in_fc(ux: float, uy: float) -> bool:
        return (fc_bbox_utm[0] <= ux <= fc_bbox_utm[2]) and (fc_bbox_utm[1] <= uy <= fc_bbox_utm[3])

    def in_fc_or_sp(ux: float, uy: float) -> bool:
        return in_fc(ux, uy) or in_sp(ux, uy)

    def region_tag_xy(ux: float, uy: float) -> int:
        if in_sp(ux, uy):
            return 1
        if in_fc(ux, uy):
            return 2
        return 0

    # Helper: sample SP lagoon cells weighted by cell weights
    def build_sp_lagoon_xy_weights(lagoon_cells: list[dict[str, Any]]) -> list[tuple[np.ndarray, float]]:
        w_tot = sum(float(c["weight"]) for c in lagoon_cells)
        out = []
        for lc in lagoon_cells:
            lon0, lon1 = float(lc["lon_min"]), float(lc["lon_max"])
            lat0, lat1 = float(lc["lat_min"]), float(lc["lat_max"])
            coords = [[lon0, lat0], [lon1, lat0], [lon1, lat1], [lon0, lat1], [lon0, lat0]]
            pts = sample_polygon_utm_cells(coords, tr_wgs_utm, xc, yc, idom0)
            out.append((pts, float(lc["weight"]) / w_tot))
        return out

    sp_lagoon_parts = build_sp_lagoon_xy_weights(bridge_sp["wwtp_lagoons"]["lagoon_cells_wgs84"])

    # Precompute FC DOM well coordinates and FC irrigated/livestock cells
    fc_dom_pts = []
    for w in catalog["unsewered_dom_wells"]:
        ux, uy = tr_wgs_utm.transform(w["lon"], w["lat"])
        if in_fc(ux, uy) and x_lo < ux < x_hi and y_lo < uy < y_hi:
            fc_dom_pts.append((ux, uy))
    fc_dom_xy = np.array(fc_dom_pts, dtype=np.float64)

    UX_mf, UY_mf = np.meshgrid(xc, yc)
    fc_mf_mask = (UX_mf >= fc_bbox_utm[0]) & (UX_mf <= fc_bbox_utm[2]) & (UY_mf >= fc_bbox_utm[1]) & (UY_mf <= fc_bbox_utm[3]) & (idom0 > 0)
    fc_live_mask = fc_mf_mask & irrig_mask
    fc_live_mask[:150, :] = False
    fc_live_mask[246:, :] = False
    fl_r, fl_c = np.nonzero(fc_live_mask)
    fc_live_xy = np.column_stack([xc[fl_c], yc[fl_r]])

    fi_r, fi_c = np.nonzero(fc_mf_mask & irrig_mask)
    fc_irrig_xy = np.column_stack([xc[fi_c], yc[fi_r]])

    # Landscape polygons: Elk Refuge & Antelope Flats
    elk_src = landscape_by_id["elk_refuge_feedground"]
    elk_xy = sample_polygon_utm_cells(elk_src["coords"], tr_wgs_utm, xc, yc, idom0, extra_mask=alluv_mf)
    af_src = landscape_by_id["antelope_flats_homesteads"]
    af_xy = sample_polygon_utm_cells(af_src["coords"], tr_wgs_utm, xc, yc, idom0, extra_mask=alluv_mf)

    # Pre-1978 Town of Jackson Flat Creek raw sewer outfall (1919..1977)
    sew78 = anchors_by_id["toj_pre1978_sewer"]
    sew78_ux, sew78_uy = tr_wgs_utm.transform(sew78["lon"], sew78["lat"])
    sew78_xy = np.array([[sew78_ux, sew78_uy]], dtype=np.float64)
    # Census pop ramp 1919..1977 normalized to 1977=1.0
    pop_1977 = float(census_pop["1977"])
    sew78_mult = {
        str(y): (float(census_pop[str(y)]) / pop_1977 if 1919 <= y <= 1977 else 0.0)
        for y in range(1915, 2037)
    }

    # --- 2.1 NITRATE (cid=0) ---
    no3_ver_sources: list[dict[str, Any]] = []
    # 1) Unsewered WSEO DOM wells outside FC & SP (true historical priority date >= 1915!)
    dom_cohorts: dict[tuple[int, int], list[tuple[float, float]]] = {}
    for w in catalog["unsewered_dom_wells"]:
        ux, uy = tr_wgs_utm.transform(w["lon"], w["lat"])
        if not (x_lo < ux < x_hi and y_lo < uy < y_hi):
            continue
        if in_fc_or_sp(ux, uy):
            continue
        sy = max(1915, min(2026, int(w["year"])))
        sy_bin = (sy // 2) * 2
        ey = int(w["sewer_cutoff_year"]) if w["sewer_cutoff_year"] else 2037
        dom_cohorts.setdefault((sy_bin, ey), []).append((ux, uy))
    for (sy_bin, ey), pts in dom_cohorts.items():
        no3_ver_sources.append({
            "xy": np.array(pts, dtype=np.float64),
            "weight": len(pts) * 14.5,
            "start_year": float(sy_bin),
            "end_year": float(ey),
            "scen_b_mult": 0.45,
            "jitter_m": 40.0,
            "mix_m": 8.0,
            "src_region": 0,
        })
    def sample_local_active_footprint(ux: float, uy: float, radius_m: float) -> np.ndarray:
        """Return active MF6 cell centers within radius_m of (ux, uy) for parcel/drainfield spread."""
        c0 = max(0, int(np.floor((ux - radius_m - xc[0]) / 100.0)))
        c1 = min(len(xc) - 1, int(np.ceil((ux + radius_m - xc[0]) / 100.0)))
        r0 = max(0, int(np.floor((yc[0] - (uy + radius_m)) / 100.0)))
        r1 = min(len(yc) - 1, int(np.ceil((yc[0] - (uy - radius_m)) / 100.0)))
        pts_loc = []
        r2 = radius_m * radius_m
        for r_i in range(r0, r1 + 1):
            for c_i in range(c0, c1 + 1):
                if idom0[r_i, c_i] > 0:
                    dx_m = xc[c_i] - ux
                    dy_m = yc[r_i] - uy
                    if dx_m * dx_m + dy_m * dy_m <= r2:
                        pts_loc.append((xc[c_i], yc[r_i]))
        if not pts_loc:
            pts_loc.append((ux, uy))
        return np.array(pts_loc, dtype=np.float64)

    # 2) Valley 5F/5D UICs outside FC & SP (true start_year!; zone-aware drainfield spread & till attenuation)
    for u in catalog["uics"]:
        if "nitrate" not in u["contaminants"] or u["modeled_in"] != "valley_rwpt" or not u["mf6_active"]:
            continue
        ux, uy = tr_wgs_utm.transform(u["lon"], u["lat"])
        if in_fc_or_sp(ux, uy):
            continue
        c_mf = int(np.clip(round((ux - xc[0]) / 100.0), 0, len(xc) - 1))
        r_mf = int(np.clip(round((yc[0] - uy) / 100.0), 0, len(yc) - 1))
        z_uic = int(zone0[r_mf, c_mf])
        base_w = 2600.0 if u["load_tier"] == "high" else 550.0
        if z_uic in (4, 5, 6, 9):
            # Low-K moraine/till/colluvium (ne=0.10-0.15): distribute over ~100 m drainfield footprint
            # and account for fine-grained till denitrification/hydraulic dispersion (prevents single-cell cap pin)
            xy_u = sample_local_active_footprint(ux, uy, 110.0)
            w_scale = 0.06 if z_uic == 5 else 0.15
            jitter_u = 100.0
        else:
            xy_u = np.array([[ux, uy]], dtype=np.float64)
            w_scale = 1.0
            jitter_u = 50.0
        no3_ver_sources.append({
            "xy": xy_u,
            "weight": base_w * w_scale,
            "start_year": float(u["start_year"]),
            "end_year": float(u["end_year"]),
            "scen_b_mult": 0.55,
            "jitter_m": jitter_u,
            "mix_m": 10.0,
            "src_region": 0,
        })
    # 3) WYPDES (SRMHP MBR 2005, Fish Hatchery 1958)
    for wy in catalog["wypdes"]:
        if "nitrate" not in wy["contaminants"] or wy["modeled_in"] != "valley_rwpt" or not wy["mf6_active"]:
            continue
        ux, uy = tr_wgs_utm.transform(wy["lon"], wy["lat"])
        no3_ver_sources.append({
            "xy": np.array([[ux, uy]], dtype=np.float64),
            "weight": 1800.0 if wy["permit_no"] == "WY0095320" else 600.0,
            "start_year": float(wy["start_year"]),
            "end_year": 2037.0,
            "scen_b_mult": 0.60,
            "jitter_m": 45.0,
            "mix_m": 8.0,
            "src_region": 0,
        })
    # 4) 3 Golf Courses outside Fish Creek (true opened_year: 1964 JH Golf, 2004 3 Creek, 2007 Sporting Club)
    for gc_item in catalog["golf_courses"]:
        if gc_item["nitrate_modeled_in"] != "valley_rwpt":
            continue
        pts_gc = sample_polygon_utm_cells(gc_item["coords"], tr_wgs_utm, xc, yc, idom0)
        no3_ver_sources.append({
            "xy": pts_gc,
            "weight": float(gc_item["acres_irrigated"]) * 9.5,
            "start_year": float(gc_item["opened_year"]),
            "end_year": 2037.0,
            "scen_b_mult": 0.50,
            "jitter_m": 45.0,
            "mix_m": 6.0,
            "src_region": 0,
        })
    # 5) Pre-1978 Town of Jackson Flat Creek Sewer Outfall (1919..1977)
    no3_ver_sources.append({
        "xy": sew78_xy,
        "weight": 5800.0,
        "mult_by_year": sew78_mult,
        "start_year": 1919.0,
        "end_year": 1978.0,
        "scen_b_mult": 0.0,
        "jitter_m": 65.0,
        "mix_m": 6.0,
        "src_region": 0,
    })
    # 6) SP Pre-1990 Verified Bridge: WWTP Lagoons (1978..1989.99, src_region=1)
    wwtp_b = bridge_sp["wwtp_lagoons"]
    for pts_cell, cell_frac in sp_lagoon_parts:
        no3_ver_sources.append({
            "xy": pts_cell,
            "annual_rate_by_year": wwtp_b["load_g_n_day_by_year"],
            "rate_scale": 0.85 * cell_frac,
            "start_year": 1978.0,
            "end_year": 1990.0,
            "scen_b_mult": 0.0,
            "jitter_m": 30.0,
            "mix_m": 6.0,
            "src_region": 1,
        })
    # 7) FC Pre-1995 Verified Bridges: TVWSD (1969), APWSD (1972), Teton Pines (1987) (src_region=2)
    for bkey in ("tvwsd_uic", "apwsd_uic"):
        bs = bridge_fc[bkey]
        ux, uy = tr_wgs_utm.transform(bs["center"][0], bs["center"][1])
        no3_ver_sources.append({
            "xy": np.array([[ux, uy]], dtype=np.float64),
            "annual_rate_by_year": bs["load_g_n_day_by_year"],
            "seasonal_weights": bs.get("seasonal_weights"),
            "start_year": float(bs["start_year"]),
            "end_year": 1995.0,
            "scen_b_mult": 0.0,
            "jitter_m": float(bs.get("spread_m", 90.0)),
            "mix_m": 8.0,
            "src_region": 2,
        })
    tp_b = bridge_fc["teton_pines_golf"]
    tp_pts = sample_polygon_utm_cells(tp_b["coords"], tr_wgs_utm, xc, yc, idom0)
    no3_ver_sources.append({
        "xy": tp_pts,
        "annual_rate_by_year": tp_b["load_g_n_day_by_year"],
        "seasonal_weights": tp_b.get("seasonal_weights"),
        "start_year": float(tp_b["start_year"]),
        "end_year": 1995.0,
        "scen_b_mult": 0.0,
        "jitter_m": 45.0,
        "mix_m": 6.0,
        "src_region": 2,
    })

    # Nitrate Estimated sources (C_est only)
    ir_r, ir_c = np.nonzero(irrig_mask & (idom0 > 0))
    ir_pts_out = [(xc[c], yc[r]) for r, c in zip(ir_r, ir_c) if not in_fc_or_sp(xc[c], yc[r])]
    no3_est_sources: list[dict[str, Any]] = []
    if ir_pts_out:
        no3_est_sources.append({
            "xy": np.array(ir_pts_out, dtype=np.float64),
            "weight": len(ir_pts_out) * 72.0,
            "mult_by_year": ranch_sched["valley_multiplier_by_year"],
            "start_year": 1915.0,
            "end_year": 2037.0,
            "scen_b_mult": 0.60,
            "jitter_m": 55.0,
            "mix_m": 6.0,
            "src_region": 0,
        })
    # Antelope Flats / Mormon Row homesteads (1.0x 1915..1950 -> 0.05x post-1950 GTNP expansion)
    no3_est_sources.append({
        "xy": af_xy,
        "weight": 9_000.0,
        "mult_by_year": ranch_sched["antelope_flats_mormon_row"]["multiplier_by_year"],
        "start_year": 1915.0,
        "end_year": 2037.0,
        "scen_b_mult": 0.60,
        "jitter_m": 60.0,
        "mix_m": 6.0,
        "src_region": 0,
    })
    # National Elk Refuge winter feedground (1912 -> 2036, seasonal Q1/Q4 peak)
    no3_est_sources.append({
        "xy": elk_xy,
        "weight": float(elk_src["load_g_n_day"]),
        "seasonal_weights": elk_src["seasonal_weights"],
        "start_year": 1915.0,
        "end_year": 2037.0,
        "scen_b_mult": 1.0,
        "jitter_m": 65.0,
        "mix_m": 6.0,
        "src_region": 0,
    })
    # Historic unrecorded settlement septic/cesspool deficit (tapers to 0 by 1975; Wilson to 2010, tagged FC!)
    for s in catalog["historic_unrecorded_settlements"]:
        pts_s = sample_polygon_utm_cells(s["coords"], tr_wgs_utm, xc, yc, idom0)
        # Split points by region tag so any SP/FC overlap fades strictly to 0.0 by 1996!
        by_reg: dict[int, list[tuple[float, float]]] = {}
        for x, y in pts_s:
            by_reg.setdefault(region_tag_xy(float(x), float(y)), []).append((float(x), float(y)))
        for rtag, rpts in by_reg.items():
            frac_r = len(rpts) / float(len(pts_s))
            no3_est_sources.append({
                "xy": np.array(rpts, dtype=np.float64),
                "weight": 750.0 * float(s["weight_share"]) * frac_r * 14.5,
                "mult_by_year": s["activity_by_year"],
                "start_year": float(s["start_year"]),
                "end_year": float(s["end_year"]) + 1.0,
                "scen_b_mult": 0.0,
                "jitter_m": 50.0,
                "mix_m": 6.0,
                "src_region": rtag,
            })
    # SP Pre-1990 Estimated Bridge: S. Hwy 89 septics (1960..1989.99, src_region=1)
    h89_b = bridge_sp["hwy89_septics"]
    h89_wtot = sum(float(sc["weight"]) for sc in h89_b["subclusters"])
    for sc in h89_b["subclusters"]:
        ux, uy = tr_wgs_utm.transform(sc["center"][0], sc["center"][1])
        no3_est_sources.append({
            "xy": np.array([[ux, uy]], dtype=np.float64),
            "annual_rate_by_year": h89_b["load_g_n_day_by_year"],
            "rate_scale": float(sc["weight"]) / h89_wtot,
            "start_year": float(h89_b["start_year"]),
            "end_year": 1990.0,
            "scen_b_mult": 0.0,
            "jitter_m": float(sc.get("radius_m", 160.0)) * 0.5,
            "mix_m": 6.0,
            "src_region": 1,
        })
    # FC Pre-1995 Estimated Bridges: Livestock (1915..1994), West Bank Septics (1955..1994), Lawns (1965..1994)
    no3_est_sources.append({
        "xy": fc_live_xy,
        "annual_rate_by_year": bridge_fc["livestock"]["load_g_n_day_by_year"],
        "seasonal_weights": bridge_fc["livestock"].get("seasonal_weights"),
        "start_year": 1915.0,
        "end_year": 1995.0,
        "scen_b_mult": 0.0,
        "jitter_m": 55.0,
        "mix_m": 6.0,
        "src_region": 2,
    })
    no3_est_sources.append({
        "xy": fc_dom_xy,
        "annual_rate_by_year": bridge_fc["west_bank_septics"]["load_g_n_day_by_year"],
        "start_year": 1955.0,
        "end_year": 1995.0,
        "scen_b_mult": 0.0,
        "jitter_m": 45.0,
        "mix_m": 6.0,
        "src_region": 2,
    })
    no3_est_sources.append({
        "xy": fc_irrig_xy,
        "annual_rate_by_year": bridge_fc["west_bank_lawns"]["load_g_n_day_by_year"],
        "seasonal_weights": bridge_fc["west_bank_lawns"].get("seasonal_weights"),
        "start_year": 1965.0,
        "end_year": 1995.0,
        "scen_b_mult": 0.0,
        "jitter_m": 55.0,
        "mix_m": 6.0,
        "src_region": 2,
    })

    # --- 2.2 AMMONIA (cid=2) ---
    nh3_ver_sources: list[dict[str, Any]] = []
    for u in catalog["uics"]:
        if "ammonia" not in u["contaminants"] or u["modeled_in"] != "valley_rwpt" or not u["mf6_active"]:
            continue
        ux, uy = tr_wgs_utm.transform(u["lon"], u["lat"])
        if in_sp(ux, uy):
            continue
        nh3_ver_sources.append({
            "xy": np.array([[ux, uy]], dtype=np.float64),
            "weight": 1400.0 if u["load_tier"] == "high" else 320.0,
            "start_year": float(u["start_year"]),
            "end_year": float(u["end_year"]),
            "scen_b_mult": 0.40,
            "jitter_m": 40.0,
            "mix_m": 5.0,
            "src_region": 0,
        })
    for wy in catalog["wypdes"]:
        if wy["permit_no"] == "WY0095320":
            ux, uy = tr_wgs_utm.transform(wy["lon"], wy["lat"])
            nh3_ver_sources.append({
                "xy": np.array([[ux, uy]], dtype=np.float64),
                "weight": 1100.0,
                "start_year": float(wy["start_year"]),
                "end_year": 2037.0,
                "scen_b_mult": 0.45,
                "jitter_m": 40.0,
                "mix_m": 5.0,
                "src_region": 0,
            })
    # Pre-1978 Town Flat Creek raw sewage NH3 (1919..1977 -> shuts off at 1978.0!)
    nh3_ver_sources.append({
        "xy": sew78_xy,
        "weight": 5400.0,
        "mult_by_year": sew78_mult,
        "start_year": 1919.0,
        "end_year": 1978.0,
        "scen_b_mult": 0.0,
        "jitter_m": 55.0,
        "mix_m": 5.0,
        "src_region": 0,
    })
    # SP Pre-1990 WWTP Lagoon NH3 Bridge (1978..1989.99, sub-pixel 50m->103m peak factor for seamless 1989->1990 handoff, src_region=1)
    for pts_cell, cell_frac in sp_lagoon_parts:
        nh3_ver_sources.append({
            "xy": pts_cell,
            "annual_rate_by_year": wwtp_b["load_g_n_day_by_year"],
            "rate_scale": 11.5 * cell_frac,
            "start_year": 1978.0,
            "end_year": 1990.0,
            "scen_b_mult": 0.0,
            "jitter_m": 28.0,
            "mix_m": 4.5,
            "src_region": 1,
        })

    # Estimated ammonia: shallow-WT unsewered WSEO DOM ramped by year + pre-1975 settlements + Elk Refuge
    nh3_est_sources: list[dict[str, Any]] = []
    sh_dom_cohorts: dict[tuple[int, int], list[tuple[float, float]]] = {}
    d_vad_ft_2d = ref_wt["d_vad_ft_2d"]
    for w in catalog["unsewered_dom_wells"]:
        ux, uy = tr_wgs_utm.transform(w["lon"], w["lat"])
        if not (x_lo < ux < x_hi and y_lo < uy < y_hi):
            continue
        c_i = int(np.clip(round((ux - xc[0]) / 100.0), 0, len(xc) - 1))
        r_i = int(np.clip(round((yc[0] - uy) / 100.0), 0, len(yc) - 1))
        if d_vad_ft_2d[r_i, c_i] < 14.0 and idom0[r_i, c_i] > 0:
            sy = max(1915, min(2026, int(w["year"])))
            sy_bin = (sy // 4) * 4
            ey = int(w["sewer_cutoff_year"]) if w["sewer_cutoff_year"] else 2037
            sh_dom_cohorts.setdefault((sy_bin, ey), []).append((ux, uy))
    for (sy_bin, ey), pts in sh_dom_cohorts.items():
        nh3_est_sources.append({
            "xy": np.array(pts, dtype=np.float64),
            "weight": len(pts) * 85.0,
            "start_year": float(sy_bin),
            "end_year": float(ey),
            "scen_b_mult": 0.50,
            "jitter_m": 45.0,
            "mix_m": 4.0,
            "src_region": 0,
        })
    for s in catalog["historic_unrecorded_settlements"]:
        pts_s = sample_polygon_utm_cells(s["coords"], tr_wgs_utm, xc, yc, idom0)
        sh_pts = []
        for x, y in pts_s:
            c_i = int(np.clip(round((x - xc[0]) / 100.0), 0, len(xc) - 1))
            r_i = int(np.clip(round((yc[0] - y) / 100.0), 0, len(yc) - 1))
            if d_vad_ft_2d[r_i, c_i] < 16.0:
                sh_pts.append((float(x), float(y)))
        if sh_pts:
            cx_u, cy_u = tr_wgs_utm.transform(s["center"][0], s["center"][1])
            nh3_est_sources.append({
                "xy": np.array(sh_pts, dtype=np.float64),
                "weight": 750.0 * float(s["weight_share"]) * 18.0,
                "mult_by_year": s["activity_by_year"],
                "start_year": float(s["start_year"]),
                "end_year": float(s["end_year"]) + 1.0,
                "scen_b_mult": 0.0,
                "jitter_m": 45.0,
                "mix_m": 4.0,
                "src_region": 1 if in_sp(cx_u, cy_u) else 0,
            })
    nh3_est_sources.append({
        "xy": elk_xy,
        "weight": 900.0,
        "seasonal_weights": elk_src["seasonal_weights"],
        "start_year": 1915.0,
        "end_year": 2037.0,
        "scen_b_mult": 1.0,
        "jitter_m": 60.0,
        "mix_m": 4.0,
        "src_region": 0,
    })

    # --- 2.3 BENZENE (cid=3) ---
    bz_ver_sources: list[dict[str, Any]] = []
    open_lust_strength_mgday = {
        "0-001453": 380_000.0,  # Hoback Market
        "0-002019": 480_000.0,  # Reynolds Petroleum
        "0-001916": 260_000.0,  # 260 Broadway
        "0-001061": 290_000.0,  # Jackson Red Barn
        "0-004164": 180_000.0,  # Fireside Resort Hwy 390
    }
    for l in catalog["lusts"]:
        if l["modeled_in"] != "valley_rwpt" or not l["mf6_active"]:
            continue
        ux, uy = tr_wgs_utm.transform(l["lon"], l["lat"])
        aid = l["alt_id"]
        if l["status"] == "Open":
            w_mg = open_lust_strength_mgday.get(aid, 220_000.0)
            ey = 2037.0
            bm = 0.12
        else:
            w_mg = 240_000.0 if aid == "0-001098" else 135_000.0
            if l.get("resolved_year_frac") is not None:
                ey = float(l["resolved_year_frac"])
            else:
                ey = float(l["resolved_year"] or 2005) + 0.5
            bm = 0.0
        bz_ver_sources.append({
            "xy": np.array([[ux, uy]], dtype=np.float64),
            "weight": w_mg,
            "start_year": float(l["start_year"]),
            "end_year": ey,
            "scen_b_mult": bm,
            "jitter_m": 25.0,
            "mix_m": 5.0,
            "src_region": 0,
        })
    for v in catalog["vrps"]:
        if "benzene" not in v["contaminants"] or not v["mf6_active"]:
            continue
        ux, uy = tr_wgs_utm.transform(v["lon"], v["lat"])
        bz_ver_sources.append({
            "xy": np.array([[ux, uy]], dtype=np.float64),
            "weight": 150_000.0,
            "start_year": float(v["start_year"]),
            "end_year": float(v["closed_year"] + 0.5) if v["closed_year"] else 2037.0,
            "scen_b_mult": 0.15,
            "jitter_m": 30.0,
            "mix_m": 5.0,
            "src_region": 0,
        })

    # Estimated Benzene: early_fuel_era bare-steel USTs (1919..1998) + modern non-LUST open USTs (1990..2037)
    bz_est_sources: list[dict[str, Any]] = []
    early_fuel = catalog["early_fuel_era"]
    bare_mult = early_fuel["bare_steel_multiplier_by_year"]
    for cl in early_fuel["clusters"]:
        if not cl.get("mf6_active", True):
            continue
        ux, uy = tr_wgs_utm.transform(cl["lon"], cl["lat"])
        bz_est_sources.append({
            "xy": np.array([[ux, uy]], dtype=np.float64),
            "weight": 42_000.0 * float(cl["weight"]),
            "mult_by_year": bare_mult,
            "start_year": float(cl["start_year"]),
            "end_year": float(cl["end_year"]),
            "scen_b_mult": 0.0,
            "jitter_m": min(float(cl.get("radius_m", 120.0)) * 0.45, 140.0),
            "mix_m": 4.0,
            "src_region": 0,
        })
    ust_pts = []
    for u in catalog["usts"]:
        if u["open_usts"] > 0 and not u["has_lust_record"] and u["mf6_active"]:
            ux, uy = tr_wgs_utm.transform(u["lon"], u["lat"])
            ust_pts.append((ux, uy))
    if ust_pts:
        bz_est_sources.append({
            "xy": np.array(ust_pts, dtype=np.float64),
            "weight": len(ust_pts) * 9_500.0,
            "start_year": 1990.0,
            "end_year": 2037.0,
            "scen_b_mult": 0.40,
            "jitter_m": 35.0,
            "mix_m": 4.0,
            "src_region": 0,
        })

    # --- 2.4 PESTICIDES (cid=4) — STRICTLY ZERO BEFORE 1946! ---
    pest_ver_sources: list[dict[str, Any]] = []
    for v in catalog["vrps"]:
        if "pesticides" in v["contaminants"] and v["mf6_active"]:
            ux, uy = tr_wgs_utm.transform(v["lon"], v["lat"])
            c_mf = int(np.clip(round((ux - xc[0]) / 100.0), 0, len(xc) - 1))
            r_mf = int(np.clip(round((yc[0] - uy) / 100.0), 0, len(yc) - 1))
            z_vrp = int(zone0[r_mf, c_mf])
            if z_vrp in (4, 5, 6, 9):
                # Distribute low-K zone_id=5 VRP (e.g. Walton Ranch vrp_58.156) over ~150 m agricultural
                # parcel footprint and calibrate weight for a clear ~4-10 ppb plume without pinning at 25 ppb cap
                xy_vrp = sample_local_active_footprint(ux, uy, 160.0)
                w_vrp = 4_500.0
                jit_vrp = 85.0
                mix_vrp = 6.0
            else:
                xy_vrp = np.array([[ux, uy]], dtype=np.float64)
                w_vrp = 18_000.0
                jit_vrp = 65.0
                mix_vrp = 5.0
            pest_ver_sources.append({
                "xy": xy_vrp,
                "weight": w_vrp,
                "start_year": max(1946.0, float(v["start_year"])),
                "end_year": 2037.0,
                "scen_b_mult": 0.25,
                "jitter_m": jit_vrp,
                "mix_m": mix_vrp,
                "src_region": 0,
            })
    # ALL 5 Golf Courses by exact opened_year (JH Golf & Tennis starts 1964, NOT clamped to 1985!)
    for gc_item in catalog["golf_courses"]:
        pts_gc = sample_polygon_utm_cells(gc_item["coords"], tr_wgs_utm, xc, yc, idom0)
        pest_ver_sources.append({
            "xy": pts_gc,
            "weight": float(gc_item["acres_irrigated"]) * 125.0,
            "start_year": float(gc_item["opened_year"]),
            "end_year": 2037.0,
            "scen_b_mult": 0.50,
            "jitter_m": 45.0,
            "mix_m": 5.0,
            "src_region": 0,
        })
    ir_all_r, ir_all_c = np.nonzero(irrig_mask & (idom0 > 0))
    ir_all_xy = np.column_stack([xc[ir_all_c], yc[ir_all_r]])
    pest_est_sources = [{
        "xy": ir_all_xy,
        "weight": len(ir_all_xy) * 14.0,
        "mult_by_year": pest_sched["ag_mosquito_multiplier_rel_1996"],
        "start_year": 1946.0,
        "end_year": 2037.0,
        "scen_b_mult": 0.60,
        "jitter_m": 55.0,
        "mix_m": 5.0,
        "src_region": 0,
    }]

    # --- 2.5 PFAS ESTIMATED PROXY (cid=1 C_est ONLY, Half 2 ONLY 1979-2036) ---
    # Smooth 1979-1995 ramp (0.15 in 1979 -> 1.00 in 1995; strictly 0.0 for 1915-1978)
    pfas_est_mult = {
        str(y): (0.0 if y < 1979 else (0.15 + 0.85 * ((y - 1979.0) / 16.0) if y < 1995 else 1.0))
        for y in range(1915, 2037)
    }
    pfas_est_pts_raw = []
    for u in catalog["uics"]:
        if u["subtype"] in ("5D", "5F", "5A", "5K") and u["load_tier"] == "high" and u["mf6_active"]:
            pfas_est_pts_raw.append(tr_wgs_utm.transform(u["lon"], u["lat"]))
    for wy in catalog["wypdes"]:
        if wy["permit_no"] in ("WY0021458", "WY0095320") and wy["mf6_active"]:
            pfas_est_pts_raw.append(tr_wgs_utm.transform(wy["lon"], wy["lat"]))
    for lon_p, lat_p in ((-110.793, 43.468), (-110.761, 43.479), (-110.746, 43.374)):
        pfas_est_pts_raw.append(tr_wgs_utm.transform(lon_p, lat_p))

    pfas_alluv_pts, pfas_lowk_pts = [], []
    for ux, uy in pfas_est_pts_raw:
        c_mf = int(np.clip(round((ux - xc[0]) / 100.0), 0, len(xc) - 1))
        r_mf = int(np.clip(round((yc[0] - uy) / 100.0), 0, len(yc) - 1))
        if int(zone0[r_mf, c_mf]) in (4, 5, 6, 9):
            pfas_lowk_pts.append((ux, uy))
        else:
            pfas_alluv_pts.append((ux, uy))

    pfas_est_sources: list[dict[str, Any]] = []
    if pfas_alluv_pts:
        pfas_est_sources.append({
            "xy": np.array(pfas_alluv_pts, dtype=np.float64),
            "weight": len(pfas_alluv_pts) * 700.0,
            "mult_by_year": pfas_est_mult,
            "start_year": 1979.0,
            "end_year": 2037.0,
            "scen_b_mult": 0.70,
            "jitter_m": 100.0,
            "mix_m": 8.0,
            "src_region": 0,
        })
    for ux, uy in pfas_lowk_pts:
        pfas_est_sources.append({
            "xy": sample_local_active_footprint(ux, uy, 110.0),
            "weight": 70.0,
            "mult_by_year": pfas_est_mult,
            "start_year": 1979.0,
            "end_year": 2037.0,
            "scen_b_mult": 0.70,
            "jitter_m": 115.0,
            "mix_m": 8.0,
            "src_region": 0,
        })

    # Retardation LUTs
    r_no3_z = np.ones(10, dtype=np.float32)
    r_nh4_z = np.array([2.2, 2.2, 2.2, 2.2, 3.0, 2.5, 2.5, 2.2, 2.2, 2.5], dtype=np.float32)
    r_bz_z = np.array([1.6, 1.6, 1.6, 1.6, 2.2, 2.2, 2.2, 1.6, 1.6, 2.2], dtype=np.float32)
    r_pest_z = np.full(10, 2.5, dtype=np.float32)
    r_pfas_z = np.array([1.4, 1.4, 1.4, 1.4, 1.8, 2.0, 2.0, 1.4, 1.4, 2.0], dtype=np.float32)

    # Create all 9 RWPT track plans
    plans: dict[str, RWPTTrackPlan] = {
        "no3_ver": RWPTTrackPlan(
            "nitrate", "ver", no3_ver_sources, "stratified",
            n_pool=1_400_000, ring_steps=0, births_per_step=0, half1_frac=0.35, half2_only=False,
            retardation_by_zone=r_no3_z, k_decay_day=0.0, ist_beta=0.08, ist_k_im_day=1.0 / 365.0,
            default_b_mult=0.50, ws_weights_38=ws_weights_38,
            step_yr_frac=step_yr_frac, step_yr_int=step_yr_int, step_qtr_1_4=step_qtr_1_4,
            conc_cap=35.0, rng_seed=101,
        ),
        "no3_est": RWPTTrackPlan(
            "nitrate", "est", no3_est_sources, "stratified",
            n_pool=700_000, ring_steps=0, births_per_step=0, half1_frac=0.35, half2_only=False,
            retardation_by_zone=r_no3_z, k_decay_day=0.0, ist_beta=0.08, ist_k_im_day=1.0 / 365.0,
            default_b_mult=0.60, ws_weights_38=ws_weights_38,
            step_yr_frac=step_yr_frac, step_yr_int=step_yr_int, step_qtr_1_4=step_qtr_1_4,
            conc_cap=3.5, rng_seed=111,
        ),
        "nh3_ver": RWPTTrackPlan(
            "ammonia", "ver", nh3_ver_sources, "ring",
            n_pool=400_000, ring_steps=100, births_per_step=4_000, half1_frac=0.0, half2_only=False,
            retardation_by_zone=r_nh4_z, k_decay_day=0.025, ist_beta=0.0, ist_k_im_day=0.0,
            default_b_mult=0.40, ws_weights_38=ws_weights_38,
            step_yr_frac=step_yr_frac, step_yr_int=step_yr_int, step_qtr_1_4=step_qtr_1_4,
            ammonia_ws_eq_l1=True, conc_cap=4.5, conc_cap_early=7.5, conc_cap_early_before_yr=1990, rng_seed=102,
        ),
        "nh3_est": RWPTTrackPlan(
            "ammonia", "est", nh3_est_sources, "ring",
            n_pool=300_000, ring_steps=100, births_per_step=3_000, half1_frac=0.0, half2_only=False,
            retardation_by_zone=r_nh4_z, k_decay_day=0.025, ist_beta=0.0, ist_k_im_day=0.0,
            default_b_mult=0.50, ws_weights_38=ws_weights_38,
            step_yr_frac=step_yr_frac, step_yr_int=step_yr_int, step_qtr_1_4=step_qtr_1_4,
            ammonia_ws_eq_l1=True, conc_cap=0.45, rng_seed=112,
        ),
        "bz_ver": RWPTTrackPlan(
            "benzene", "ver", bz_ver_sources, "ring",
            n_pool=1_000_000, ring_steps=365, births_per_step=2_700, half1_frac=0.0, half2_only=False,
            retardation_by_zone=r_bz_z, k_decay_day=math.log(2.0) / 240.0, ist_beta=0.0, ist_k_im_day=0.0,
            default_b_mult=0.12, ws_weights_38=ws_weights_38,
            step_yr_frac=step_yr_frac, step_yr_int=step_yr_int, step_qtr_1_4=step_qtr_1_4,
            conc_cap=450.0, rng_seed=103,
        ),
        "bz_est": RWPTTrackPlan(
            "benzene", "est", bz_est_sources, "ring",
            n_pool=350_000, ring_steps=365, births_per_step=950, half1_frac=0.0, half2_only=False,
            retardation_by_zone=r_bz_z, k_decay_day=math.log(2.0) / 240.0, ist_beta=0.0, ist_k_im_day=0.0,
            default_b_mult=0.40, ws_weights_38=ws_weights_38,
            step_yr_frac=step_yr_frac, step_yr_int=step_yr_int, step_qtr_1_4=step_qtr_1_4,
            conc_cap=4.5, rng_seed=113,
        ),
        "pest_ver": RWPTTrackPlan(
            "pesticides", "ver", pest_ver_sources, "ring",
            n_pool=650_000, ring_steps=365, births_per_step=1_750, half1_frac=0.0, half2_only=False,
            retardation_by_zone=r_pest_z, k_decay_day=math.log(2.0) / 180.0, ist_beta=0.0, ist_k_im_day=0.0,
            default_b_mult=0.50, ws_weights_38=ws_weights_38,
            step_yr_frac=step_yr_frac, step_yr_int=step_yr_int, step_qtr_1_4=step_qtr_1_4,
            conc_cap=25.0, rng_seed=104,
        ),
        "pest_est": RWPTTrackPlan(
            "pesticides", "est", pest_est_sources, "ring",
            n_pool=401_500, ring_steps=365, births_per_step=1_100, half1_frac=0.0, half2_only=False,
            retardation_by_zone=r_pest_z, k_decay_day=math.log(2.0) / 180.0, ist_beta=0.0, ist_k_im_day=0.0,
            default_b_mult=0.60, ws_weights_38=ws_weights_38,
            step_yr_frac=step_yr_frac, step_yr_int=step_yr_int, step_qtr_1_4=step_qtr_1_4,
            conc_cap=0.85, conc_cap_early=2.2, conc_cap_early_before_yr=1985, rng_seed=114,
        ),
        "pfas_est": RWPTTrackPlan(
            "pfas_est", "est", pfas_est_sources, "stratified",
            n_pool=300_000, ring_steps=0, births_per_step=0, half1_frac=0.0, half2_only=True,
            retardation_by_zone=r_pfas_z, k_decay_day=0.0, ist_beta=0.18, ist_k_im_day=1.0 / 730.0,
            default_b_mult=0.70, ws_weights_38=ws_weights_38,
            step_yr_frac=step_yr_frac, step_yr_int=step_yr_int, step_qtr_1_4=step_qtr_1_4,
            conc_cap=3.5, rng_seed=105,
        ),
    }

    ecoli_runner = EcoliGPUBurstRunner(grid, gmap, ref_wt, catalog, rng_seed=106)

    # -----------------------------------------------------------------------
    # PHASE 2A: HALF 1 GPU FLOW STREAMING (1915 Q1 .. 1978 Q4, 256 SPs)
    # -----------------------------------------------------------------------
    print("\n--- Phase 2A: Half 1 GPU Streaming (1915 Q1 .. 1978 Q4, 256 SPs) ---")
    ctx_h1 = ValleyHalfGPUFlowContext(device, grid, gmap, ref_wt, FLOW_HALF1_NPZ, slice(0, 256), "Half-1 1915-1978")
    for k in ("no3_ver", "no3_est", "nh3_ver", "nh3_est", "bz_ver", "bz_est", "pest_ver", "pest_est"):
        plans[k].run_half1(ctx_h1)
    ecoli_runner.run_half1(ctx_h1)

    peak_vram_h1_gib = torch.cuda.max_memory_allocated(device) / 1024**3
    print(f"  Half 1 complete | Peak VRAM so far = {peak_vram_h1_gib:.2f} GiB")

    # Explicit GPU memory release before loading Half 2
    del ctx_h1
    gc.collect()
    torch.cuda.empty_cache()
    print(f"  Released Half 1 VRAM -> allocated={torch.cuda.memory_allocated(device)/1024**3:.3f} GiB")

    # -----------------------------------------------------------------------
    # PHASE 2B: HALF 2 GPU FLOW STREAMING (1979 Q1 .. 2036 Q4, 232 SPs)
    # -----------------------------------------------------------------------
    print("\n--- Phase 2B: Half 2 GPU Streaming (1979 Q1 .. 2036 Q4, 232 SPs) ---")
    ctx_h2 = ValleyHalfGPUFlowContext(device, grid, gmap, ref_wt, FLOW_HALF2_NPZ, slice(1, 233), "Half-2 1979-2036")
    for k in ("no3_ver", "no3_est", "nh3_ver", "nh3_est", "bz_ver", "bz_est", "pest_ver", "pest_est", "pfas_est"):
        plans[k].run_half2(ctx_h2)
    ecoli_runner.run_half2(ctx_h2)

    peak_vram_gib = torch.cuda.max_memory_allocated(device) / 1024**3
    print(f"  Half 2 complete | Overall Peak VRAM = {peak_vram_gib:.2f} GiB (budget < 4.10 GiB)")
    assert peak_vram_gib < 4.10, f"Peak VRAM {peak_vram_gib:.2f} GiB exceeded 4.1 GiB contract!"

    del ctx_h2
    gc.collect()
    torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # PHASE 2C: FUSE COMPLEMENT & VERIFY STRICT HISTORICAL + PARITY INVARIANTS
    # -----------------------------------------------------------------------
    # Nitrate (cid=0)
    ver_fields[0] = np.maximum(ver_fields[0], plans["no3_ver"].conc)
    est_fields[0] = plans["no3_est"].conc

    # PFAS (cid=1): strictly 0.0 in 1915..1978, and zero C_est inside verified JAC core
    c_pfas_e = plans["pfas_est"].conc
    c_pfas_e[:64] = 0.0
    c_pfas_e[:, :, jac_pfas_core_mask] = 0.0
    est_fields[1] = c_pfas_e

    # Ammonia (cid=2)
    ver_fields[2] = np.maximum(ver_fields[2], plans["nh3_ver"].conc)
    est_fields[2] = plans["nh3_est"].conc

    # Benzene (cid=3): fuse into 0..131 AND dewatering 132..133 (2026 valley background + S1/S2 downtown!)
    ver_fields[3][:N_STEPS_STD] = np.maximum(ver_fields[3][:N_STEPS_STD], plans["bz_ver"].conc)
    ver_fields[3][132] = np.maximum(ver_fields[3][132], plans["bz_ver"].conc[T_2026_IDX])
    ver_fields[3][133] = np.maximum(ver_fields[3][133], plans["bz_ver"].conc[T_2026_IDX])
    est_fields[3][:N_STEPS_STD] = plans["bz_est"].conc
    est_fields[3][132] = plans["bz_est"].conc[T_2026_IDX]
    est_fields[3][133] = plans["bz_est"].conc[T_2026_IDX]

    # Pesticides (cid=4)
    ver_fields[4] = plans["pest_ver"].conc
    est_fields[4] = plans["pest_est"].conc

    # E. coli (cid=5)
    ver_fields[5] = ecoli_runner.conc_ver
    est_fields[5] = ecoli_runner.conc_est

    # STRICT INVARIANT ASSERTIONS
    pfas_pre79_max = float(max(ver_fields[1][:64].max(), est_fields[1][:64].max()))
    pest_pre46_max = float(max(ver_fields[4][:31].max(), est_fields[4][:31].max()))
    ecoli_pre19_ver_max = float(ver_fields[5][:4].max())
    ecoli_wf_2025 = float(ver_fields[5][110, 0, 221, 163])
    ecoli_wf_2026 = float(ver_fields[5][111, 0, 221, 163])
    dry_stalled_max = max(
        max(p.dry_stalled_max for p in plans.values()),
        ecoli_runner.dry_stalled_max,
    )
    assert pfas_pre79_max == 0.0, f"PFAS 1915-1978 strict zero violated: {pfas_pre79_max}"
    assert pest_pre46_max == 0.0, f"Pesticides 1915-1945 strict zero violated: {pest_pre46_max}"
    assert ecoli_pre19_ver_max == 0.0, f"Verified E. coli 1915-1918 strict zero violated: {ecoli_pre19_ver_max}"
    assert ecoli_wf_2025 < 1.0, f"2025 Town Wellfield E. coli leak violated: {ecoli_wf_2025:.3f}"
    assert ecoli_wf_2026 >= 800.0, f"2026 Town Wellfield E. coli advisory too low: {ecoli_wf_2026:.1f}"
    assert dry_stalled_max == 0, f"Dry-L1 stall invariant violated: {dry_stalled_max}"

    # Verify post-fusion 2026 zero-dilution parity on all 7 calibrated peak anchors!
    sub_parity_post = compute_submodel_parity_metrics()
    for k in (
        "fish_creek_no3_max_l1",
        "south_park_no3_max_l1",
        "south_park_nh3_max_l1",
        "jac_pfas_max_l1_ppt",
        "jackson_benzene_s0_max_l1_ppb",
        "jackson_benzene_s1_max_l1_ppb",
        "jackson_benzene_s2_max_l1_ppb",
    ):
        diff = abs(sub_parity_post[k] - sub_parity_pre[k])
        assert diff < 1e-3, f"Post-fusion parity drift on {k}: pre={sub_parity_pre[k]} post={sub_parity_post[k]}"
    # Use pre-complement sub-model-only areas (matching run_gpu_valley_30yr.py) + verified post-fusion peaks
    sub_parity_2026 = dict(sub_parity_pre)
    for k in (
        "fish_creek_no3_max_l1",
        "south_park_no3_max_l1",
        "south_park_nh3_max_l1",
        "jac_pfas_max_l1_ppt",
        "jackson_benzene_s0_max_l1_ppb",
        "jackson_benzene_s1_max_l1_ppb",
        "jackson_benzene_s2_max_l1_ppb",
    ):
        sub_parity_2026[k] = sub_parity_post[k]

    # Historical seam diagnostics
    sp_mask_38 = (gmap["UX"] >= sp_bbox_utm[0]) & (gmap["UX"] <= sp_bbox_utm[2]) & (gmap["UY"] >= sp_bbox_utm[1]) & (gmap["UY"] <= sp_bbox_utm[3])
    fc_mask_38 = (gmap["UX"] >= fc_bbox_utm[0]) & (gmap["UX"] <= fc_bbox_utm[2]) & (gmap["UY"] >= fc_bbox_utm[1]) & (gmap["UY"] <= fc_bbox_utm[3])
    seam_checks = {
        "half1_to_half2_1978_to_1979": {
            "nitrate_hol_area_gt2_1978_km2": round(float(((ver_fields[0][63, 0] + est_fields[0][63, 0] >= 2.0) & active).sum() * PIXEL_AREA_KM2), 3),
            "nitrate_hol_area_gt2_1979_km2": round(float(((ver_fields[0][64, 0] + est_fields[0][64, 0] >= 2.0) & active).sum() * PIXEL_AREA_KM2), 3),
            "ammonia_ver_peak_1978_mgL": round(float(ver_fields[2][63, 0].max()), 3),
            "ammonia_ver_peak_1979_mgL": round(float(ver_fields[2][64, 0].max()), 3),
            "pfas_ver_peak_1978_ppt": round(float(ver_fields[1][63, 0].max()), 3),
            "pfas_ver_peak_1979_ppt": round(float(ver_fields[1][64, 0].max()), 3),
            "ecoli_ver_peak_1977_pre_wwtp_cfu": round(float(ver_fields[5][62, 0].max()), 2),
            "ecoli_ver_peak_1978_post_wwtp_cfu": round(float(ver_fields[5][63, 0].max()), 2),
            "ecoli_ver_peak_1979_cfu": round(float(ver_fields[5][64, 0].max()), 2),
        },
        "south_park_1989_to_1990": {
            "sp_no3_hol_peak_1989_mgL": round(float((ver_fields[0][74, 0] + est_fields[0][74, 0])[sp_mask_38].max()), 3),
            "sp_no3_ver_peak_1989_mgL": round(float(ver_fields[0][74, 0][sp_mask_38].max()), 3),
            "sp_no3_ver_peak_1990_mgL": round(float(ver_fields[0][75, 0][sp_mask_38].max()), 3),
            "sp_nh3_ver_peak_1989_mgL": round(float(ver_fields[2][74, 0][sp_mask_38].max()), 3),
            "sp_nh3_ver_peak_1990_mgL": round(float(ver_fields[2][75, 0][sp_mask_38].max()), 3),
        },
        "fish_creek_1994_to_1995_to_1996": {
            "fc_no3_ver_peak_1994_mgL": round(float(ver_fields[0][79, 0][fc_mask_38].max()), 3),
            "fc_no3_hol_peak_1994_mgL": round(float((ver_fields[0][79, 0] + est_fields[0][79, 0])[fc_mask_38].max()), 3),
            "fc_no3_ver_peak_1995_mgL": round(float(ver_fields[0][80, 0][fc_mask_38].max()), 3),
            "fc_no3_ver_peak_1996_mgL": round(float(ver_fields[0][81, 0][fc_mask_38].max()), 3),
        },
        "pesticides_1945_1946_1968_1972": {
            "hol_peak_1945_ppb": round(float((ver_fields[4][30, 0] + est_fields[4][30, 0]).max()), 4),
            "hol_peak_1946_ppb": round(float((ver_fields[4][31, 0] + est_fields[4][31, 0]).max()), 4),
            "est_peak_1968_pre_ddt_ban_ppb": round(float(est_fields[4][53, 0].max()), 4),
            "est_peak_1972_ddt_ban_ppb": round(float(est_fields[4][57, 0].max()), 4),
            "ver_peak_1964_jh_golf_ppb": round(float(ver_fields[4][49, 0].max()), 4),
        },
    }

    rwpt_diag = {
        "nitrate": {
            "mode": "stratified_multi_era",
            "n_particles_ver": plans["no3_ver"].n_buf,
            "n_particles_est": plans["no3_est"].n_buf,
            "dt_days": DT_STD,
            "dry_stalled_max": max(plans["no3_ver"].dry_stalled_max, plans["no3_est"].dry_stalled_max),
            "runtime_s": round(plans["no3_ver"].runtime_s + plans["no3_est"].runtime_s, 2),
        },
        "ammonia": {
            "mode": "fifo_ring_pool",
            "ring_steps": 100,
            "n_particles_ver": plans["nh3_ver"].n_buf,
            "n_particles_est": plans["nh3_est"].n_buf,
            "dt_days": DT_STD,
            "dry_stalled_max": max(plans["nh3_ver"].dry_stalled_max, plans["nh3_est"].dry_stalled_max),
            "runtime_s": round(plans["nh3_ver"].runtime_s + plans["nh3_est"].runtime_s, 2),
        },
        "benzene": {
            "mode": "fifo_ring_pool",
            "ring_steps": 365,
            "n_particles_ver": plans["bz_ver"].n_buf,
            "n_particles_est": plans["bz_est"].n_buf,
            "dt_days": DT_STD,
            "dry_stalled_max": max(plans["bz_ver"].dry_stalled_max, plans["bz_est"].dry_stalled_max),
            "runtime_s": round(plans["bz_ver"].runtime_s + plans["bz_est"].runtime_s, 2),
        },
        "pesticides": {
            "mode": "fifo_ring_pool",
            "ring_steps": 365,
            "n_particles_ver": plans["pest_ver"].n_buf,
            "n_particles_est": plans["pest_est"].n_buf,
            "dt_days": DT_STD,
            "dry_stalled_max": max(plans["pest_ver"].dry_stalled_max, plans["pest_est"].dry_stalled_max),
            "runtime_s": round(plans["pest_ver"].runtime_s + plans["pest_est"].runtime_s, 2),
        },
        "pfas_est_proxy": {
            "mode": "stratified_half2_only",
            "n_particles_ver": 0,
            "n_particles_est": plans["pfas_est"].n_buf,
            "dt_days": DT_STD,
            "dry_stalled_max": plans["pfas_est"].dry_stalled_max,
            "runtime_s": round(plans["pfas_est"].runtime_s, 2),
        },
        "ecoli": {
            "n_bursts": ecoli_runner.n_bursts_run,
            "n_particles_per_burst": ecoli_runner.n_p_ver + ecoli_runner.n_p_est,
            "dt_days": ecoli_runner.dt_days,
            "half_life_days": 14.0,
            "dry_stalled_max": ecoli_runner.dry_stalled_max,
            "runtime_s": round(ecoli_runner.runtime_s, 2),
        },
        "peak_vram_gib": round(peak_vram_gib, 3),
    }

    # -----------------------------------------------------------------------
    # PHASE 3: LOG10 QUANTIZATION & EXACT BINARY EXPORT (VPL1 + 6x VPH2/VPH1)
    # -----------------------------------------------------------------------
    t_exp0 = time.perf_counter()
    print(f"\n--- Phase 3: Quantizing & Exporting VPL1 + 6x {tier2_fmt} ---")
    PLUMES_DIR.mkdir(parents=True, exist_ok=True)

    q_init_2026 = np.zeros((6, 4, 2, NY, NX), dtype=np.uint8)
    binary_manifest: dict[str, Any] = {"tier1": None, "tier2_format": tier2_fmt, "tier2": {}}
    vph_2026_checksums: dict[int, bytes] = {}

    for cinfo in CONTAMINANTS:
        cid = cinfo["cid"]
        c_min, c_max = float(cinfo["c_min"]), float(cinfo["c_max"])
        v_arr = ver_fields[cid]
        e_arr = est_fields[cid]
        assert np.isfinite(v_arr).all(), f"Non-finite values in ver_fields[{cinfo['id']}]!"
        assert np.isfinite(e_arr).all(), f"Non-finite values in est_fields[{cinfo['id']}]!"
        ns = v_arr.shape[0]

        q_hist = np.zeros((ns, 4, 2, NY, NX), dtype=np.uint8)
        for s in range(ns):
            for h in range(4):
                cv = v_arr[s, h]
                ct = cv + e_arr[s, h]
                q_hist[s, h, 0] = quantize_log10(cv, c_min, c_max, active)
                q_hist[s, h, 1] = quantize_log10(ct, c_min, c_max, active)

        # Tier 1 snapshot = exact step 111 (yr == 2026), full-res 360x480 8-bit VPL1
        q_init_2026[cid] = q_hist[T_2026_IDX]
        vph_2026_checksums[cid] = q_hist[T_2026_IDX].tobytes()

        out_h = PLUMES_DIR / f"hist_{cinfo['id']}.bin"
        if tier2_fmt == "VPH2":
            meta_h = write_tier2_vph2(out_h, cinfo, q_hist)
        else:
            meta_h = write_tier2_vph1(out_h, cinfo, q_hist)
        binary_manifest["tier2"][cinfo["id"]] = meta_h
        print(
            f"  Wrote {out_h.name:20s} ({tier2_fmt}): n_steps={meta_h['n_steps']} | "
            f"raw={meta_h['raw_bytes']/1024:7.1f} KB ({meta_h['raw_bytes']/1024**2:.2f} MB) | "
            f"gzip={meta_h['gzip_bytes']/1024:7.1f} KB | runs={meta_h['total_runs']:,}"
        )

    # Assert exact match between q_init_2026 and full-res step 111
    for cid in range(6):
        assert q_init_2026[cid].tobytes() == vph_2026_checksums[cid]

    meta_t1 = write_tier1_vpl1(OUT_INIT_BIN, gmap, q_init_2026)
    binary_manifest["tier1"] = meta_t1
    total_tier2_raw = sum(m["raw_bytes"] for m in binary_manifest["tier2"].values())
    total_tier2_gz = sum(m["gzip_bytes"] for m in binary_manifest["tier2"].values())
    est_tablet_ram = total_tier2_raw + 4_000_000

    print(
        f"  Wrote {OUT_INIT_BIN.name}: raw={meta_t1['raw_bytes']/1024:.1f} KB ({meta_t1['raw_bytes']/1024**2:.3f} MB) | "
        f"gzip={meta_t1['gzip_bytes']/1024:.1f} KB | runs={meta_t1['total_runs']:,}"
    )
    print(
        f"  Total {tier2_fmt} raw={total_tier2_raw/1024**2:.2f} MB ({total_tier2_raw:,} B) | "
        f"gzip={total_tier2_gz/1024**2:.2f} MB | tablet RAM est={est_tablet_ram/1024**2:.2f} MB (limit < 35.0 MB)"
    )
    assert meta_t1["raw_bytes"] < 1_500_000, f"Tier 1 raw size {meta_t1['raw_bytes']} exceeds 1.5 MB cap!"
    assert meta_t1["gzip_bytes"] < 550_000, f"Tier 1 gzip size {meta_t1['gzip_bytes']} exceeds 550 KB cap!"
    assert est_tablet_ram < 35_000_000, f"Tablet RAM estimate {est_tablet_ram:,} exceeds 35,000,000 B cap!"
    print(f"Phase 3 export complete in {time.perf_counter()-t_exp0:.2f}s")

    # -----------------------------------------------------------------------
    # PHASE 4: 112-YEAR ANNUAL METRICS, WQP VALIDATION, PARITY & SUMMARY JSON
    # -----------------------------------------------------------------------
    print("\n--- Phase 4: Computing 112-Year Annual Metrics, WQP Validation & Parity ---")

    with open(WELLS_GEOJSON) as f:
        wells_gj = json.load(f)
    w_r38, w_c38, w_yr = [], [], []
    for ft in wells_gj["features"]:
        lon, lat = ft["geometry"]["coordinates"][:2]
        mx, my = tr_wgs_3857.transform(lon, lat)
        c_i = int(math.floor((mx - X_MIN_3857) / DX))
        r_i = int(math.floor((Y_MAX_3857 - my) / DY))
        if 0 <= r_i < NY and 0 <= c_i < NX and active[r_i, c_i]:
            w_r38.append(r_i)
            w_c38.append(c_i)
            pd_s = str(ft["properties"].get("priority_date") or "2000")
            w_yr.append(int(pd_s[:4]) if len(pd_s) >= 4 and pd_s[:4].isdigit() else 2000)
    w_r38_arr = np.array(w_r38, dtype=np.int64)
    w_c38_arr = np.array(w_c38, dtype=np.int64)
    w_yr_arr = np.array(w_yr, dtype=np.int32)

    lusts_cat = catalog["lusts"]

    def count_lusts_year(yr: int) -> tuple[int, int]:
        n_open, n_res = 0, 0
        for l in lusts_cat:
            if l["start_year"] > yr:
                continue
            ry = l.get("resolved_year")
            if l["status"] == "Open" or (ry is not None and yr < ry):
                n_open += 1
            else:
                n_res += 1
        return n_open, n_res

    def compute_step_metrics(slot: int, yr: int) -> dict[str, Any]:
        w_exist = w_yr_arr <= min(yr, 2026)
        wr_y = w_r38_arr[w_exist]
        wc_y = w_c38_arr[w_exist]
        n_open, n_res = count_lusts_year(yr)
        rec: dict[str, Any] = {
            "year": yr,
            "wseo_wells_total": int(catalog["wseo_total_wells_by_year"].get(str(min(yr, 2026)), 5847)),
            "wseo_wells_active_grid": int(w_exist.sum()),
            "lust_open_count": n_open,
            "lust_resolved_count": n_res,
            "contaminants": {},
        }
        for cinfo in CONTAMINANTS:
            cid = cinfo["cid"]
            adv, mcl = float(cinfo["c_adv"]), float(cinfo["c_mcl"])
            v_l1 = ver_fields[cid][slot, 0]
            v_ws = ver_fields[cid][slot, 3]
            h_l1 = v_l1 + est_fields[cid][slot, 0]
            h_ws = v_ws + est_fields[cid][slot, 3]

            v_any = np.maximum(v_l1, v_ws)
            h_any = np.maximum(h_l1, h_ws)
            rec["contaminants"][cinfo["id"]] = {
                "ver_area_gt_adv_km2": round(float(((v_any >= adv) & active).sum() * PIXEL_AREA_KM2), 3),
                "ver_area_gt_mcl_km2": round(float(((v_any >= mcl) & active).sum() * PIXEL_AREA_KM2), 3),
                "hol_area_gt_adv_km2": round(float(((h_any >= adv) & active).sum() * PIXEL_AREA_KM2), 3),
                "hol_area_gt_mcl_km2": round(float(((h_any >= mcl) & active).sum() * PIXEL_AREA_KM2), 3),
                "ver_wells_gt_adv": int((v_ws[wr_y, wc_y] >= adv).sum()),
                "ver_wells_gt_mcl": int((v_ws[wr_y, wc_y] >= mcl).sum()),
                "hol_wells_gt_adv": int((h_ws[wr_y, wc_y] >= adv).sum()),
                "hol_wells_gt_mcl": int((h_ws[wr_y, wc_y] >= mcl).sum()),
                "ver_peak_l1": round(float(v_l1[active].max()), 3),
                "hol_peak_l1": round(float(h_l1[active].max()), 3),
            }
        return rec

    annual_history_1915_2026 = [compute_step_metrics(yr - START_YEAR, yr) for yr in HIST_YEARS]
    annual_history_1996_2026 = annual_history_1915_2026[81:]
    assert len(annual_history_1915_2026) == 112
    assert len(annual_history_1996_2026) == 31 and annual_history_1996_2026[0]["year"] == 1996 and annual_history_1996_2026[-1]["year"] == 2026
    annual_scen_a = [compute_step_metrics(112 + i, yr) for i, yr in enumerate(PROJ_YEARS)]
    annual_scen_b = [compute_step_metrics(122 + i, yr) for i, yr in enumerate(PROJ_YEARS)]

    # Dewatering 2026 Benzene summary
    dewater_summary = {}
    for label, slot in (("ambient_0gpm", T_2026_IDX), ("dewater_150gpm", 132), ("dewater_400gpm", 133)):
        vl1 = ver_fields[3][slot, 0]
        vws = ver_fields[3][slot, 3]
        dewater_summary[label] = {
            "peak_l1_ppb": round(float(vl1[active].max()), 2),
            "area_gt1_ppb_km2": round(float(((vl1 >= 1.0) & active).sum() * PIXEL_AREA_KM2), 3),
            "area_gt5_ppb_km2": round(float(((vl1 >= 5.0) & active).sum() * PIXEL_AREA_KM2), 3),
            "wells_gt1_ppb": int((vws[w_r38_arr, w_c38_arr] >= 1.0).sum()),
            "wells_gt5_ppb": int((vws[w_r38_arr, w_c38_arr] >= 5.0).sum()),
        }

    # WQP Spearman Rank Validation against observed wq_stations.geojson
    with open(WQ_GEOJSON) as f:
        wq_gj = json.load(f)
    wqp_validation: dict[str, Any] = {}
    for wq_key, cid, bg_add in (("nitrate_n", 0, 0.14), ("ammonia", 2, 0.0), ("ecoli", 5, 0.0)):
        obs_vals, mod_ver_vals, mod_hol_vals = [], [], []
        for ft in wq_gj["features"]:
            m = (ft["properties"].get("metrics") or {}).get(wq_key)
            if not m or m.get("median") is None:
                continue
            lon, lat = ft["geometry"]["coordinates"][:2]
            mx, my = tr_wgs_3857.transform(lon, lat)
            c_i = int(math.floor((mx - X_MIN_3857) / DX))
            r_i = int(math.floor((Y_MAX_3857 - my) / DY))
            if not (0 <= r_i < NY and 0 <= c_i < NX and active[r_i, c_i]):
                continue
            r0, r1 = max(0, r_i - 1), min(NY, r_i + 2)
            c0, c1 = max(0, c_i - 1), min(NX, c_i + 2)
            obs_vals.append(float(m["median"]))
            mod_ver_vals.append(float(ver_fields[cid][T_2026_IDX, 0, r0:r1, c0:c1].max()) + bg_add)
            mod_hol_vals.append(float((ver_fields[cid][T_2026_IDX, 0, r0:r1, c0:c1] + est_fields[cid][T_2026_IDX, 0, r0:r1, c0:c1]).max()) + bg_add)
        if len(obs_vals) >= 5:
            rho_v, p_v = spearmanr(obs_vals, mod_ver_vals)
            rho_h, p_h = spearmanr(obs_vals, mod_hol_vals)
            wqp_validation[wq_key] = {
                "n_stations_active_grid": len(obs_vals),
                "spearman_rho_verified": round(float(rho_v) if np.isfinite(rho_v) else 0.0, 4),
                "p_value_verified": round(float(p_v) if np.isfinite(p_v) else 1.0, 4),
                "spearman_rho_holistic": round(float(rho_h) if np.isfinite(rho_h) else 0.0, 4),
                "p_value_holistic": round(float(p_h) if np.isfinite(p_h) else 1.0, 4),
                "obs_median_range": [round(min(obs_vals), 3), round(max(obs_vals), 3)],
                "mod_holistic_range": [round(min(mod_hol_vals), 3), round(max(mod_hol_vals), 3)],
            }

    # Sub-Model Calibration Parity Table (verifying all 6 anchors within <= 0.5%!)
    with open(FC_JSON) as f:
        fc_j = json.load(f)
    with open(SP_JSON) as f:
        sp_j = json.load(f)
    with open(PF_JSON) as f:
        pf_j = json.load(f)

    sp_2026 = [r for r in sp_j["quarterly_summary"] if r["year"] == 2026 and r["quarter"] == 4][0]
    pf_2026 = [r for r in pf_j["quarterly_summary"] if r["year"] == 2026 and r["quarter"] == 4][0]

    fc_ref = float(fc["conc_l1a_a"][127].max() - 0.14)
    sp_no3_ref = float(sp["conc_no3_l1_a"][147].max())
    sp_nh3_ref = float(sp["conc_nh3_l1_a"][147].max())
    pf_ref = float(pf["conc_l1_ppt"][191].max())
    bz_s0_ref = float(bz_l1_s0.max())
    bz_s1_ref = float(bz_l1_s1.max())
    bz_s2_ref = float(bz_l1_s2.max())

    def within_half_pct(val: float, ref: float) -> bool:
        return abs(val - ref) / max(abs(ref), 1e-9) <= 0.005

    fc_ok = within_half_pct(sub_parity_2026["fish_creek_no3_max_l1"], fc_ref)
    sp_ok = within_half_pct(sub_parity_2026["south_park_no3_max_l1"], sp_no3_ref) and within_half_pct(sub_parity_2026["south_park_nh3_max_l1"], sp_nh3_ref)
    pf_ok = within_half_pct(sub_parity_2026["jac_pfas_max_l1_ppt"], pf_ref)
    bz_ok = (
        within_half_pct(sub_parity_2026["jackson_benzene_s0_max_l1_ppb"], bz_s0_ref)
        and within_half_pct(sub_parity_2026["jackson_benzene_s1_max_l1_ppb"], bz_s1_ref)
        and within_half_pct(sub_parity_2026["jackson_benzene_s2_max_l1_ppb"], bz_s2_ref)
    )
    zero_dilution_parity_all = bool(fc_ok and sp_ok and pf_ok and bz_ok)
    assert zero_dilution_parity_all, f"Calibration parity check failed: fc={fc_ok} sp={sp_ok} pf={pf_ok} bz={bz_ok}"

    calibration_parity = {
        "fish_creek_nitrate": {
            "submodel_file": "gpu_fish_creek_n.npz",
            "submodel_2026_l1a_excess_peak_mgL": round(fc_ref, 3),
            "valley_fused_2026_l1_excess_peak_mgL": round(sub_parity_2026["fish_creek_no3_max_l1"], 3),
            "submodel_2036_ab_fc_added_reduction_pct": fc_j["ab_summary_2036"]["fc_added_reduction_pct"],
            "zero_dilution_verified": fc_ok,
        },
        "south_park_nitrate_ammonia": {
            "submodel_file": "gpu_south_park_n.npz",
            "submodel_2026_no3_l1_peak_mgL": round(sp_no3_ref, 3),
            "valley_fused_2026_no3_l1_peak_mgL": round(sub_parity_2026["south_park_no3_max_l1"], 3),
            "submodel_2026_no3_ws_area_gt2_km2": sp_2026["no3_gt2_km2_a"],
            "valley_fused_2026_no3_ws_area_gt2_km2": round(sub_parity_2026["south_park_no3_area_gt2_ws_km2"], 3),
            "submodel_2026_nh3_l1_peak_mgL": round(sp_nh3_ref, 3),
            "valley_fused_2026_nh3_l1_peak_mgL": round(sub_parity_2026["south_park_nh3_max_l1"], 3),
            "submodel_2026_nh3_area_gt05_km2": sp_2026["nh3_gt05_km2_a"],
            "valley_fused_2026_nh3_area_gt05_km2": round(sub_parity_2026["south_park_nh3_area_gt05_km2"], 3),
            "zero_dilution_verified": sp_ok,
        },
        "jac_airport_pfas": {
            "submodel_file": "gpu_pfas_3d.npz",
            "submodel_2026_l1_peak_ppt": round(pf_ref, 2),
            "valley_fused_2026_l1_peak_ppt": round(sub_parity_2026["jac_pfas_max_l1_ppt"], 2),
            "submodel_2026_area_gt05_km2": pf_2026["area_gt05_km2"],
            "valley_fused_2026_l1_area_gt05_km2": round(sub_parity_2026["jac_pfas_area_gt05_km2"], 3),
            "submodel_2026_area_gt4_km2": pf_2026["area_gt4_km2"],
            "valley_fused_2026_l1_area_gt4_km2": round(sub_parity_2026["jac_pfas_area_gt4_km2"], 3),
            "zero_dilution_verified": pf_ok,
        },
        "downtown_jackson_benzene": {
            "submodel_file": "gpu_jackson_benzene.npz",
            "submodel_s0_l1_peak_ppb": round(bz_s0_ref, 1),
            "valley_fused_s0_l1_peak_ppb": round(sub_parity_2026["jackson_benzene_s0_max_l1_ppb"], 1),
            "submodel_s0_area_gt5_km2": round(float((bz_l1_s0 >= 5.0).sum() * 0.000625), 4),
            "valley_fused_s0_area_gt5_km2": round(sub_parity_2026["jackson_benzene_s0_area_gt5_km2"], 4),
            "submodel_s1_150gpm_peak_ppb": round(bz_s1_ref, 1),
            "valley_fused_s1_150gpm_peak_ppb": round(sub_parity_2026["jackson_benzene_s1_max_l1_ppb"], 1),
            "submodel_s2_400gpm_peak_ppb": round(bz_s2_ref, 1),
            "valley_fused_s2_400gpm_peak_ppb": round(sub_parity_2026["jackson_benzene_s2_max_l1_ppb"], 1),
            "zero_dilution_verified": bz_ok,
        },
    }

    quant_table = []
    for c in CONTAMINANTS:
        lmin = math.log10(c["c_min"])
        lspan = math.log10(c["c_max"]) - lmin
        q_adv = int(np.clip(round(1.0 + 254.0 * (math.log10(c["c_adv"]) - lmin) / lspan), 1, 255))
        q_mcl = int(np.clip(round(1.0 + 254.0 * (math.log10(c["c_mcl"]) - lmin) / lspan), 1, 255))
        quant_table.append({**c, "q_adv": q_adv, "q_mcl": q_mcl})

    era_milestones = [
        {
            "year": int(m["year"]),
            "start_year": max(START_YEAR, int(m["year"])),
            "caption": str(m["event"]),
            "event": str(m["event"]),
            "impact": str(m["impact"]),
        }
        for m in research.get("key_historical_milestones", [])
    ]

    hydrology_1915_1978 = {
        "source_qa_file": str(FLOW_HALF1_QA_JSON),
        "period": hydro_qa_1915.get("period"),
        "n_transient_sp": hydro_qa_1915.get("n_transient_sp"),
        "gpu_device": hydro_qa_1915.get("gpu_device"),
        "timing": hydro_qa_1915.get("timing"),
        "mass_balance": hydro_qa_1915.get("mass_balance"),
        "seam_1978q4_to_1979q1": hydro_qa_1915.get("seam_1978q4_to_1979q1"),
        "forcing_regression_r2": hydro_qa_1915.get("forcing_regression_r2"),
        "kelly_flood_1927q2": hydro_qa_1915.get("kelly_flood_1927q2"),
        "levee_regime_diagnostics": hydro_qa_1915.get("levee_regime_diagnostics"),
    }

    historical_invariants = {
        "pfas_1915_1978_max": pfas_pre79_max,
        "pesticides_1915_1945_max": pest_pre46_max,
        "ecoli_ver_1915_1918_max": ecoli_pre19_ver_max,
        "ecoli_wellfield_2025_cfu": round(ecoli_wf_2025, 4),
        "ecoli_wellfield_2026_cfu": round(ecoli_wf_2026, 2),
        "dry_stalled_max": dry_stalled_max,
        "zero_dilution_parity_all": zero_dilution_parity_all,
        "peak_vram_gib": round(peak_vram_gib, 3),
        "vram_budget_gib": 4.1,
        "tier2_format": tier2_fmt,
        "total_vph2_raw_bytes": total_tier2_raw if tier2_fmt == "VPH2" else None,
        "total_vph2_gzip_bytes": total_tier2_gz if tier2_fmt == "VPH2" else None,
        "total_vph1_raw_bytes": total_tier2_raw if tier2_fmt == "VPH1" else None,
        "total_vph1_gzip_bytes": total_tier2_gz if tier2_fmt == "VPH1" else None,
        "estimated_tablet_ram_bytes": est_tablet_ram,
        "tablet_ram_limit_bytes": 35_000_000,
        "seam_checks": seam_checks,
    }

    export_stats = {
        "tier1_raw_bytes": meta_t1["raw_bytes"],
        "tier1_gzip_bytes": meta_t1["gzip_bytes"],
        "tier2_format": tier2_fmt,
        "tier2_total_raw_bytes": total_tier2_raw,
        "tier2_total_gzip_bytes": total_tier2_gz,
        "estimated_tablet_ram_bytes": est_tablet_ram,
    }

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model_id": "valley_112yr_holistic_gpu_v2",
        "tier2_format": tier2_fmt,
        "tier2_n_steps_std": VPH2_N_STEPS_STD if tier2_fmt == "VPH2" else N_STEPS_STD,
        "tier2_n_steps_bz": VPH2_N_STEPS_BZ if tier2_fmt == "VPH2" else N_STEPS_BZ,
        "tier2_t_fork_idx": VPH2_T_FORK_IDX if tier2_fmt == "VPH2" else T_FORK_IDX,
        "tier2_t_2026_idx": VPH2_T_2026_IDX if tier2_fmt == "VPH2" else T_2026_IDX,
        "timeline_start_year": START_YEAR,
        "timeline_end_year": END_YEAR,
        "projection_end_year": PROJ_END_YEAR,
        "t_fork_idx": T_FORK_IDX,
        "t_2026_idx": T_2026_IDX,
        "n_steps_std": N_STEPS_STD,
        "n_steps_bz": N_STEPS_BZ,
        "gpu_device": gpu_name,
        "pytorch_version": torch.__version__,
        "total_runtime_seconds": round(time.perf_counter() - t_wall0, 2),
        "grid": {
            "crs": "EPSG:3857",
            "nx": NX,
            "ny": NY,
            "dx": DX,
            "dy": DY,
            "x_min": X_MIN_3857,
            "x_max": X_MAX_3857,
            "y_min": Y_MIN_3857,
            "y_max": Y_MAX_3857,
            "wgs84_bounds": WGS84_BOUNDS,
            "row_order": "north_to_south",
            "col_order": "west_to_east",
            "registration": "cell_center",
            "n_active_pixels": gmap["n_active"],
            "pixel_ground_m": round(PIXEL_GROUND_M, 2),
            "pixel_area_km2": round(PIXEL_AREA_KM2, 6),
        },
        "tracks": [
            {"id": 0, "key": "verified", "label": "Verified Regulatory Sources (C_ver)"},
            {"id": 1, "key": "holistic", "label": "Holistic Total — Verified + Screening Proxy (C_ver + C_est)"},
        ],
        "horizons": [
            {"id": 0, "key": "L1", "label": "Shallow Alluvium (L1, ~0-60 ft)"},
            {"id": 1, "key": "L2", "label": "Mid Aquifer (L2, ~60-110 ft)"},
            {"id": 2, "key": "L3", "label": "Deep Aquifer (L3, ~110-175 ft)"},
            {"id": 3, "key": "WS", "label": "Well-Screen Weighted (WS)"},
        ],
        "quantization": quant_table,
        "binary_manifest": binary_manifest,
        "export_stats": export_stats,
        "rwpt_diagnostics": rwpt_diag,
        "calibration_parity": calibration_parity,
        "wqp_validation": wqp_validation,
        "dewatering_2026_benzene": dewater_summary,
        "harvest_qa": catalog["harvest_qa"],
        "era_milestones": era_milestones,
        "hydrology_1915_1978": hydrology_1915_1978,
        "historical_invariants": historical_invariants,
        "annual_history_1915_2026": annual_history_1915_2026,
        "annual_history_1996_2026": annual_history_1996_2026,
        "annual_scenario_a_2027_2036": annual_scen_a,
        "annual_scenario_b_2027_2036": annual_scen_b,
    }

    with open(OUT_SUMMARY_JSON, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n=== ALL DONE in {summary['total_runtime_seconds']:.2f}s | Peak VRAM = {peak_vram_gib:.2f} GiB ===")
    print(f"  Summary written: {OUT_SUMMARY_JSON} ({OUT_SUMMARY_JSON.stat().st_size:,} B)")
    print("  Historical Seam Checks:")
    print(json.dumps(seam_checks, indent=2))
    print("  2026 Snapshot Summary (Verified vs Holistic):")
    s2026 = annual_history_1915_2026[-1]["contaminants"]
    for c in CONTAMINANTS:
        m = s2026[c["id"]]
        print(
            f"    {c['id']:11s}: ver >adv={m['ver_area_gt_adv_km2']:6.2f} km2 ({m['ver_wells_gt_adv']:4d} wells), "
            f">mcl={m['ver_area_gt_mcl_km2']:5.2f} km2 ({m['ver_wells_gt_mcl']:3d} wells) | "
            f"hol >adv={m['hol_area_gt_adv_km2']:6.2f} km2 ({m['hol_wells_gt_adv']:4d} wells) | "
            f"peak={m['ver_peak_l1']:.2f}"
        )


if __name__ == "__main__":
    main()
