#!/usr/bin/env python3
"""
30-Year Holistic Jackson Hole Valley 3D GPU Contaminant Transport Model
(1996-2026 Historical + 2027-2036 Scenario A/B + Downtown Dewatering 150/400 GPM)

Runs on NVIDIA RTX PRO 5000 Blackwell (CUDA PyTorch) using the calibrated
233-stress-period 3D MODFLOW-6 flow field (gpu_flow_233sp.npz) and grid_3d.npz.

Architecture (Carbon Shared Contract):
  1. Zero-Dilution Peak-Preserving Sub-Model Fusion (np.maximum.at) onto
     360x480 EPSG:3857 grid (dx=dy=142.0 m):
       - gpu_fish_creek_n.npz  (strip 0.14 mg/L bg; L1=max(l1a,l1b), L2, L3, WS)
       - gpu_south_park_n.npz  (NO3 L1/L2/algebraic-L3/WS; NH3 L1=WS)
       - gpu_pfas_3d.npz       (PFAS L1/L2/L3/WS; -30% Scenario B pump/treat ramp)
       - gpu_jackson_benzene.npz (S0 ambient 1,040 ppb + S1 150 GPM + S2 400 GPM +
                                  Scenario B -90% remediation washout)
  2. Fresh Valley-Wide 3D GPU RWPT Complement (1985-2036 A/B) with mandatory
     k_wet dry-L1 terrace injection fix (asserting ZERO stalled particles in dry L1!):
       - Nitrate (cid=0): unsewered WSEO DOM wells ramped by priority_date
         (outside 6 sewered polygons & sub-model footprints), non-geothermal
         Class V UICs (5F/5D), SRMHP MBR, 3 remaining golf courses + Est lawns/ag
       - PFAS (cid=1): C_ver strictly JAC AFFF; C_est screening proxy (0.5-3.5 ppt)
       - Ammonia (cid=2): South Park WWTP + valley 5F/5D UICs & SRMHP MBR + Est
       - Benzene (cid=3): Downtown S0/S1/S2 + all other valley Open LUSTs + Wilson Gas
         (active until 2024-07-23 then decaying) + all valley Resolved LUSTs (active
         until DateResolved then decaying) + VRP petroleum + Est USTs (0.5-4.5 ppb cap)
       - Pesticides (cid=4): Walton Ranch VRP + all 5 golf courses by opening year +
         Est lawns & irrig_mask ag
       - E. coli (cid=5): 3D GPU shallow-WT (exp(-d_vad_ft/4.0), t1/2=14 d) +
         EPA 303(d) impaired corridors + Jackson 2026 wellfield advisory + Est floodplain
  3. Exact Raw Uncompressed Binary Export:
       - Tier 1: data/valley_plumes_2026_init.bin (VPL1, 80 B header, <1.5 MB raw)
       - Tier 2: data/plumes/hist_<name>.bin (VPH1, 80 B header, 6 files)
       - Summary: data/valley_30yr_summary.json
"""

from __future__ import annotations

import gzip
import json
import math
import struct
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from pyproj import Transformer
from scipy.ndimage import distance_transform_edt, gaussian_filter
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from shapely.geometry import Point, Polygon
import torch

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
CACHE_DIR = Path("/hd2/cache/powjh-water-map/valley30yr")
MF6_DIR = Path("/hd2/cache/powjh-water-map/mf6")
GPU_DIR = MF6_DIR / "gpu"
DATA_DIR = Path("/srv/work/powjh-water-map/data")
PLUMES_DIR = DATA_DIR / "plumes"

CATALOG_JSON = CACHE_DIR / "sources_catalog.json"
GRID_NPZ = MF6_DIR / "grid_3d.npz"
FLOW_NPZ = GPU_DIR / "gpu_flow_233sp.npz"
FORCING_JSON = MF6_DIR / "forcing" / "forcing_quarterly.json"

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

# Ground area of 1 EPSG:3857 pixel at Jackson Hole mean latitude (43.465 N)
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

# Timeline contract:
# 0..30 = 1996..2026 (tag=0)
# 31..40 = 2027..2036 Baseline A (tag=1)
# 41..50 = 2027..2036 Mitigated B (tag=2)
# Benzene only: 51 = 2026 Dewatering 150 GPM (tag=3), 52 = 2026 Dewatering 400 GPM (tag=4)
N_STEPS_STD = 51
N_STEPS_BZ = 53
T_FORK_IDX = 31
HIST_YEARS = list(range(1996, 2027))       # 31 years (0..30)
PROJ_YEARS = list(range(2027, 2037))       # 10 years (31..40 and 41..50)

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


def dequantize_log10(q: np.ndarray, c_min: float, c_max: float) -> np.ndarray:
    lmin = math.log10(c_min)
    lspan = math.log10(c_max) - lmin
    out = np.zeros(q.shape, dtype=np.float32)
    nz = q > 0
    if np.any(nz):
        out[nz] = np.power(10.0, lmin + (q[nz].astype(np.float32) - 1.0) * (lspan / 254.0))
    return out


def encode_sparse_rle(q_2d: np.ndarray) -> tuple[bytes, int]:
    """Pack contiguous nonzero runs as uint24_le start_pix + uint8 run_len (<=255) + uint8[run_len]."""
    flat = q_2d.reshape(-1)
    nz = flat > 0
    if not np.any(nz):
        return b"", 0
    # Find run boundaries using diff on padded bool array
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


def build_grid_mapping(grid: Any) -> dict[str, Any]:
    """Map EPSG:3857 360x480 grid <-> EPSG:26912 MF6 grid & precompute bitset + l1_botm_ft_x2."""
    xc = grid["xc"].astype(np.float64)
    yc = grid["yc"].astype(np.float64)
    dx_mf = float(xc[1] - xc[0])
    dy_mf = float(yc[0] - yc[1])
    idom0 = grid["idomain"][0]
    botm0 = grid["botm_m"][0].astype(np.float32)
    top_m = grid["top_m"].astype(np.float32)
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

    # Active bitset (21,600 bytes, LSB-first: bit p&7 of byte p>>3)
    active_flat = active.reshape(-1)
    bitset = np.packbits(active_flat.astype(np.uint8), bitorder="little").tobytes()
    assert len(bitset) == N_PIX // 8 == 21600

    # l1_botm_ft_x2 (n_active * 2 B, uint16)
    n_active = int(active_flat.sum())
    act_r_mf = r_mf.reshape(-1)[active_flat]
    act_c_mf = c_mf.reshape(-1)[active_flat]
    botm_act_m = botm0[act_r_mf, act_c_mf]
    l1_botm_ft_x2 = np.clip(np.rint(botm_act_m * M_TO_FT * 2.0), 0, 65535).astype("<u2")

    # Map MF6 (490, 355) centers -> EPSG:3857 linear pixel p (or -1 if OOB/inactive)
    UX_mf, UY_mf = np.meshgrid(xc, yc)
    MX_mf, MY_mf = tr_utm_3857.transform(UX_mf, UY_mf)
    c38 = np.floor((MX_mf - X_MIN_3857) / DX).astype(np.int64)
    r38 = np.floor((Y_MAX_3857 - MY_mf) / DY).astype(np.int64)
    ok_mf238 = (r38 >= 0) & (r38 < NY) & (c38 >= 0) & (c38 < NX)
    mf_to_p38 = np.full(UX_mf.shape, -1, dtype=np.int64)
    p_cand = r38[ok_mf238] * NX + c38[ok_mf238]
    mf_to_p38[ok_mf238] = np.where(active_flat[p_cand], p_cand, -1)

    # Alluvial aquifer mask on 3857 grid (Zones 1,2,3,7,8; exclude bedrock 6/9 & tight glacial 4/5 where appropriate)
    zone_38 = np.zeros((NY, NX), dtype=np.int16)
    zone_38[in_mf] = zone0[r_mf[in_mf], c_mf[in_mf]]
    alluv_38 = active & np.isin(zone_38, [1, 2, 3, 7, 8])

    # Precompute well-screen layer weights (3, NY, NX) from real WSEO wells
    ws_weights = compute_valley_well_screen_weights(
        UX, UY, r_mf, c_mf, in_mf, active, top_m, grid["botm_m"].astype(np.float32), tr_wgs_utm
    )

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


def compute_valley_well_screen_weights(
    UX: np.ndarray,
    UY: np.ndarray,
    r_mf: np.ndarray,
    c_mf: np.ndarray,
    in_mf: np.ndarray,
    active: np.ndarray,
    top_m: np.ndarray,
    botm_m: np.ndarray,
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
        # Screen layer class: shallow (<22 m -> L1), mid (22..45 m -> L2), deep (>45 m -> L3)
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
    lay_k = wlay_arr[idxs]  # (n_act, 16)
    wsum = inv_d.sum(axis=1)
    for k in range(3):
        wk = (inv_d * (lay_k == k)).sum(axis=1) / np.maximum(wsum, 1e-6)
        # Blend 80% empirical WSEO depth distribution + 20% smooth alluvial prior
        prior = 0.50 if k == 0 else (0.35 if k == 1 else 0.15)
        w[k][act_idx] = (0.80 * wk + 0.20 * prior).astype(np.float32)
    # Normalize
    s = w.sum(axis=0, keepdims=True)
    w /= np.maximum(s, 1e-6)
    return w


def build_submodel_p38_map(xc_sub: np.ndarray, yc_sub: np.ndarray, tr_utm_3857: Transformer, active_flat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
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


def max_pool_sub_to_3857(dst_2d: np.ndarray, src_2d: np.ndarray, valid_sub: np.ndarray, target_p38: np.ndarray) -> None:
    """In-place peak-preserving max-pool of a sub-model 2D grid onto 360x480 EPSG:3857."""
    dst_flat = dst_2d.reshape(-1)
    src_vals = src_2d.reshape(-1)[valid_sub].astype(np.float32)
    np.maximum.at(dst_flat, target_p38, src_vals)


# ---------------------------------------------------------------------------
# GPU Trilinear Velocity & Wet-Layer Helpers (from audited run_gpu_south_park_n.py)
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


class ValleyGPUFlowContext:
    """Holds 1985 Q1 -> 2036 Q4 (208 SP) calibrated 3D flow tensors in Blackwell VRAM."""

    def __init__(self, device: torch.device, grid: Any, gmap: dict[str, Any]) -> None:
        t0 = time.perf_counter()
        self.device = device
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

        # 1985 Q1 (mf6 q=24, sp=25) -> 2036 Q4 (mf6 q=231, sp=232) = 208 quarters
        self.q_start_mf6 = 24
        self.q_end_mf6 = 231
        self.n_quarters = self.q_end_mf6 - self.q_start_mf6 + 1  # 208
        sp_sl = slice(self.q_start_mf6 + 1, self.q_end_mf6 + 2)  # 25..233

        act_3d = (self.idomain > 0)
        ne_3d = np.where(act_3d, ZONE_NE[np.clip(self.zone_id, 0, 9)], 0.0).astype(np.float32)
        vvad_2d = ZONE_VVAD[np.clip(self.zone_id[0], 0, 9)].astype(np.float32)
        inv_ne = np.zeros_like(ne_3d)
        np.divide(1.0, ne_3d, out=inv_ne, where=ne_3d > 0.0)
        inv_ne_t = torch.from_numpy(inv_ne).to(device)

        flow = np.load(FLOW_NPZ)
        self.vx_all = torch.from_numpy(flow["qx"][sp_sl]).to(device)
        self.vx_all.mul_(inv_ne_t.unsqueeze(0))
        self.vy_all = torch.from_numpy(flow["qy"][sp_sl]).to(device)
        self.vy_all.mul_(inv_ne_t.unsqueeze(0))
        self.vz_all = torch.from_numpy(flow["qz"][sp_sl]).to(device)
        self.vz_all.mul_(inv_ne_t.unsqueeze(0))
        h_l1_np = flow["h_l1"][sp_sl].astype(np.float32)
        # Replace NaNs in inactive MF6 cells with safe elevation floor (botm[5]+1.0) so no NaN ever propagates!
        h_fallback = (self.botm_m[5] + 1.0)[None, :, :]
        h_l1_np = np.where(np.isfinite(h_l1_np), h_l1_np, h_fallback).astype(np.float32)
        self.h_l1_all = torch.from_numpy(h_l1_np).to(device)
        self.sat_l1_3_all = torch.from_numpy(np.nan_to_num(flow["sat_l1_3"][sp_sl], nan=0.0).astype(np.float32)).to(device)

        riv_cells = grid["riv_cells"]
        riv_r = riv_cells[:, 0].astype(np.int64)
        riv_c = riv_cells[:, 1].astype(np.int64)
        q_riv_map_np = np.zeros((self.n_quarters, self.nrow, self.ncol), dtype=np.float32)
        q_riv_map_np[:, riv_r, riv_c] = np.nan_to_num(flow["q_riv"][sp_sl], nan=0.0)
        self.q_riv_map = torch.from_numpy(q_riv_map_np).to(device)

        # Mean vadose depth (ft) in 2020-2026 for E. coli attenuation exp(-d_vad_ft / 4.0)
        h_recent_raw = flow["h_l1"][168:192].astype(np.float32)
        fin_mask = np.isfinite(h_recent_raw)
        fin_cnt = fin_mask.sum(axis=0)
        h_sum = np.where(fin_mask, h_recent_raw, 0.0).sum(axis=0)
        h_recent = np.where(fin_cnt > 0, h_sum / np.maximum(fin_cnt, 1), self.botm_m[0] + 8.0).astype(np.float32)
        self.d_vad_m_2d = np.clip(self.top_m - h_recent, 0.0, 200.0)
        self.d_vad_ft_2d = self.d_vad_m_2d * M_TO_FT
        self.riv_mask_2d = np.zeros((self.nrow, self.ncol), dtype=bool)
        self.riv_mask_2d[riv_r, riv_c] = True

        self.top_t = torch.from_numpy(self.top_m).to(device).reshape(-1)
        self.botm_t = torch.from_numpy(self.botm_m).to(device).reshape(self.nlay, -1)
        self.act_f_t = torch.from_numpy(act_3d.astype(np.float32)).to(device)
        self.act_flat = self.act_f_t.reshape(-1) > 0.5
        self.ne_flat = torch.from_numpy(ne_3d).to(device).reshape(-1).clamp(min=0.05)
        self.zone_flat = torch.from_numpy(self.zone_id).to(device).reshape(-1)
        self.is_bedrock_flat = (self.zone_flat == 6) | (self.zone_flat == 9)
        self.is_lowk_flat = (self.zone_flat == 5) | (self.zone_flat == 6) | (self.zone_flat == 9)
        self.vvad_flat = torch.from_numpy(vvad_2d).to(device).reshape(-1)

        # Precompute static z_mid for L2..L6
        self.z_mid_static = torch.empty((self.stride_k, self.nlay), dtype=torch.float32, device=device)
        for k in range(1, self.nlay):
            self.z_mid_static[:, k] = 0.5 * (self.botm_t[k - 1] + self.botm_t[k])

        # Reusable SP buffers
        self.vel_sp = torch.empty((self.nlay * self.stride_k, 4), dtype=torch.float32, device=device)
        self.vmag_sp = torch.empty(self.nlay * self.stride_k, dtype=torch.float32, device=device)
        self.z_mid_sp = self.z_mid_static.clone()

        # Pore-volume per 3857 pixel for L1, L2, L3 (m^3 of water per pixel)
        # Floor reporting porosity at 0.15 so bedrock margins never create artificial concentration spikes
        r_mf = np.clip(gmap["r_mf"], 0, self.nrow - 1)
        c_mf = np.clip(gmap["c_mf"], 0, self.ncol - 1)
        ne_rep = np.maximum(ZONE_NE[np.clip(self.zone_id[:3], 0, 9)], 0.15)  # (3, 490, 355)
        dz1 = np.clip(np.minimum(self.top_m, h_recent) - self.botm_m[0], 6.0, 60.0)
        dz2 = np.clip(self.botm_m[0] - self.botm_m[1], 8.0, 60.0)
        dz3 = np.clip(self.botm_m[1] - self.botm_m[2], 10.0, 80.0)
        area_pix_m2 = PIXEL_GROUND_M ** 2  # ~10,620 m^2
        self.v_pore_38 = np.zeros((3, NY, NX), dtype=np.float32)
        self.v_pore_38[0] = area_pix_m2 * dz1[r_mf, c_mf] * ne_rep[0, r_mf, c_mf]
        self.v_pore_38[1] = area_pix_m2 * dz2[r_mf, c_mf] * ne_rep[1, r_mf, c_mf]
        self.v_pore_38[2] = area_pix_m2 * dz3[r_mf, c_mf] * ne_rep[2, r_mf, c_mf]
        assert np.isfinite(self.v_pore_38).all() and (self.v_pore_38 > 0).all(), "v_pore_38 must be finite and positive!"
        self.v_pore_38_t = torch.from_numpy(self.v_pore_38.reshape(3, -1)).to(device)

        # MF6 cell -> EPSG:3857 pixel map on GPU for fast direct binning
        self.mf_to_p38_t = torch.from_numpy(gmap["mf_to_p38"].reshape(-1)).to(device)

        # Domain bounds in UTM12N
        self.x_lo = float(self.xc[0] + 50.0)
        self.x_hi = float(self.xc[-1] - 50.0)
        self.y_lo = float(self.yc[-1] + 50.0)
        self.y_hi = float(self.yc[0] - 50.0)

        self.cur_qi = -1
        self.sat0_sp = None
        self.sat1_sp = None
        self.sat2_sp = None
        self.k_wet_sp = None
        self.z_top_wet_sp = None
        self.q_riv_sp = None

        print(f"Loaded 208-SP (1985-2036) 3D flow field to GPU in {time.perf_counter()-t0:.2f}s | VRAM={torch.cuda.memory_allocated(device)/1024**3:.2f} GiB")

    def prepare_sp(self, qi: int) -> None:
        if qi == self.cur_qi:
            return
        self.cur_qi = qi
        sat0 = self.sat_l1_3_all[qi, 0].reshape(-1)
        sat1 = self.sat_l1_3_all[qi, 1].reshape(-1)
        sat2 = self.sat_l1_3_all[qi, 2].reshape(-1)
        self.sat0_sp, self.sat1_sp, self.sat2_sp = sat0, sat1, sat2

        act_s = self.act_f_t.clone()
        act_s[0] = act_s[0] * (self.sat_l1_3_all[qi, 0] > 1e-3).float()
        act_s[1] = act_s[1] * (self.sat_l1_3_all[qi, 1] > 1e-3).float()
        act_s[2] = act_s[2] * (self.sat_l1_3_all[qi, 2] > 1e-3).float()

        self.vel_sp[:, 0] = self.vx_all[qi].reshape(-1)
        self.vel_sp[:, 1] = self.vy_all[qi].reshape(-1)
        self.vel_sp[:, 2] = self.vz_all[qi].reshape(-1)
        self.vel_sp[:, 3] = act_s.reshape(-1)
        self.vmag_sp[:] = torch.sqrt(self.vel_sp[:, 0] ** 2 + self.vel_sp[:, 1] ** 2 + self.vel_sp[:, 2] ** 2)

        h_l1 = self.h_l1_all[qi].reshape(-1)
        self.q_riv_sp = self.q_riv_map[qi].reshape(-1)
        z_wt = torch.minimum(self.top_t, torch.maximum(h_l1, self.botm_t[5] + 1.0))

        # CRITICAL DRY-L1 TERRACE FIX: topmost wet elevation & wet layer index k_wet
        self.z_top_wet_sp = torch.where(
            sat0 > 1e-3,
            z_wt,
            torch.where(
                sat1 > 1e-3,
                torch.minimum(z_wt, self.botm_t[0] - 0.15),
                torch.where(
                    sat2 > 1e-3,
                    torch.minimum(z_wt, self.botm_t[1] - 0.15),
                    torch.minimum(z_wt, self.botm_t[2] - 0.15),
                ),
            ),
        )
        self.k_wet_sp = torch.where(
            sat0 > 1e-3,
            torch.zeros(self.stride_k, dtype=torch.int64, device=self.device),
            torch.where(
                sat1 > 1e-3,
                torch.ones(self.stride_k, dtype=torch.int64, device=self.device),
                torch.where(
                    sat2 > 1e-3,
                    torch.full((self.stride_k,), 2, dtype=torch.int64, device=self.device),
                    torch.full((self.stride_k,), 3, dtype=torch.int64, device=self.device),
                ),
            ),
        )
        self.z_mid_sp[:, 0] = 0.5 * (torch.maximum(z_wt, self.botm_t[0] + 0.1) + self.botm_t[0])
        self.z_mid_sp[:, 1] = 0.5 * (torch.minimum(self.botm_t[0], torch.maximum(z_wt, self.botm_t[1] + 0.1)) + self.botm_t[1])


def run_valley_rwpt_species(
    ctx: ValleyGPUFlowContext,
    name: str,
    sources_ver: list[dict[str, Any]],
    sources_est: list[dict[str, Any]],
    n_particles_ver: int,
    n_particles_est: int,
    dt_days: float,
    retardation_by_zone: np.ndarray,
    k_decay_day: float,
    ist_beta: float,
    ist_k_im_day: float,
    scen_b_ver_mult: float,
    scen_b_est_mult: float,
    ws_weights_38: np.ndarray,
    ammonia_ws_eq_l1: bool = False,
    conc_cap_est: float | None = None,
    conc_cap_ver: float | None = None,
    smooth_sigma: float = 0.65,
    rng_seed: int = 100,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """
    Vectorized 3D GPU RWPT for one valley-wide contaminant (both Verified & Estimated tracks,
    1985-2036 with exact 2026 Q4 -> 2027..2036 A/B fork).

    Each source dict specifies:
      - 'xy': (M, 2) float64 UTM coordinates to sample births from
      - 'weight': float relative mass rate (g/day or mg/day or ug/day depending on unit)
      - 'start_year': float
      - 'end_year': float (e.g. 2037.0 or exact DateResolved year!)
      - 'scen_b_mult': optional float override for Scenario B (2027..2036)
      - 'mix_m': optional float vertical entry mixing depth (default 6.0 m)

    Returns:
      conc_ver: (51, 4, NY, NX) float32 [steps 0..30 hist, 31..40 A, 41..50 B; horizons L1,L2,L3,WS]
      conc_est: (51, 4, NY, NX) float32
      diag: dict with dry_stalled_max == 0, n_particles, runtime_s
    """
    t0 = time.perf_counter()
    device = ctx.device
    rng = np.random.default_rng(rng_seed)

    # Quarter timeline: 1985 Q1 (qi=0) -> 2036 Q4 (qi=207) = 208 quarters
    # Steps per quarter: round(91.3125 / dt_days)
    steps_per_q = max(1, int(round(91.3125 / dt_days)))
    n_steps = ctx.n_quarters * steps_per_q
    step_q = np.repeat(np.arange(ctx.n_quarters, dtype=np.int32), steps_per_q)
    step_yr = 1985.0 + (np.arange(n_steps, dtype=np.float64) + 0.5) * (dt_days / 365.25)

    # Fork step: end of 2026 Q4 (qi = 167 -> 2026 Q4; 2027 Q1 starts at qi = 168!)
    fork_qi = (2027 - 1985) * 4  # 168
    fork_step = fork_qi * steps_per_q

    # Annual Q4 snapshot steps (last step of Q4 for each year 1996..2036)
    # Year Y Q4 is qi = (Y - 1985)*4 + 3; snapshot = final 2 steps averaged in Q4
    q4_qi_by_year = {y: (y - 1985) * 4 + 3 for y in range(1996, 2037)}

    def prebuild_track_births(
        sources: list[dict[str, Any]],
        n_total_p: int,
        default_b_mult: float,
    ) -> dict[str, Any]:
        if n_total_p <= 0 or not sources:
            return {"n_total": 0}

        # Compute total mass per step in Scenario A and Scenario B across all sources
        mass_a_step = np.zeros(n_steps, dtype=np.float64)
        mass_b_step = np.zeros(n_steps, dtype=np.float64)
        src_mass_a = np.zeros((len(sources), n_steps), dtype=np.float64)
        src_mass_b = np.zeros((len(sources), n_steps), dtype=np.float64)

        for si, src in enumerate(sources):
            w = float(src["weight"])
            if w <= 0.0:
                continue
            s_yr = float(src.get("start_year", 1985.0))
            e_yr = float(src.get("end_year", 2037.0))
            bm = float(src.get("scen_b_mult", default_b_mult))
            act_m = (step_yr >= s_yr) & (step_yr <= e_yr)
            ma = np.where(act_m, w * dt_days, 0.0)
            mb = ma.copy()
            # Ramp Scenario B smoothly over 2027-2029 or step from 2027
            post_fork = step_yr >= 2027.0
            mb[post_fork] *= bm
            src_mass_a[si] = ma
            src_mass_b[si] = mb
            mass_a_step += ma
            mass_b_step += mb

        total_mass_a = float(mass_a_step.sum())
        if total_mass_a <= 0.0:
            return {"n_total": 0}

        mass_per_particle = total_mass_a / float(n_total_p)
        # Allocate integer particle counts per step (A & B)
        emit_a = np.floor(mass_a_step / mass_per_particle).astype(np.int64)
        # Distribute remainder proportionally so sum(emit_a) == n_total_p
        rem = n_total_p - int(emit_a.sum())
        if rem > 0:
            frac = (mass_a_step / mass_per_particle) - emit_a
            top_idx = np.argsort(frac)[-rem:]
            emit_a[top_idx] += 1

        emit_b = emit_a.copy()
        emit_b[fork_step:] = np.rint(mass_b_step[fork_step:] / mass_per_particle).astype(np.int64)
        emit_b[fork_step:] = np.minimum(emit_b[fork_step:], emit_a[fork_step:])

        # Sample birth (x, y, mix_m) per step proportionally to src_mass_a[:, step]
        bx = np.empty(n_total_p, dtype=np.float32)
        by = np.empty(n_total_p, dtype=np.float32)
        bmix = np.empty(n_total_p, dtype=np.float32)
        step_range = np.zeros((n_steps, 2), dtype=np.int64)

        cursor = 0
        for st in range(n_steps):
            cnt = int(emit_a[st])
            step_range[st, 0] = cursor
            step_range[st, 1] = cursor + cnt
            if cnt == 0:
                continue
            w_st = src_mass_a[:, st]
            probs = w_st / w_st.sum()
            chosen_s = rng.choice(len(sources), size=cnt, p=probs)
            # Group by source for fast vectorized coordinate sampling
            uniq_s, inv_s, counts_s = np.unique(chosen_s, return_inverse=True, return_counts=True)
            out_x = np.empty(cnt, dtype=np.float32)
            out_y = np.empty(cnt, dtype=np.float32)
            out_m = np.empty(cnt, dtype=np.float32)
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
            bx[cursor:cursor + cnt] = np.clip(out_x, ctx.x_lo + 10.0, ctx.x_hi - 10.0)
            by[cursor:cursor + cnt] = np.clip(out_y, ctx.y_lo + 10.0, ctx.y_hi - 10.0)
            bmix[cursor:cursor + cnt] = out_m
            cursor += cnt

        return {
            "n_total": n_total_p,
            "mass_per_p": mass_per_particle,
            "emit_a": emit_a,
            "emit_b": emit_b,
            "step_range": step_range,
            "bx": bx,
            "by": by,
            "bmix": bmix,
        }

    tr_ver = prebuild_track_births(sources_ver, n_particles_ver, scen_b_ver_mult)
    tr_est = prebuild_track_births(sources_est, n_particles_est, scen_b_est_mult)

    conc_ver = np.zeros((N_STEPS_STD, 4, NY, NX), dtype=np.float32)
    conc_est = np.zeros((N_STEPS_STD, 4, NY, NX), dtype=np.float32)

    r_lut_t = torch.from_numpy(retardation_by_zone.astype(np.float32)).to(device)
    r_flat = r_lut_t[ctx.zone_flat.clamp(0, 9)]

    # IST Markov transition probabilities
    use_ist = (ist_beta > 0.0 and ist_k_im_day > 0.0)
    if use_ist:
        k_mi = ist_beta * ist_k_im_day
        lam = k_mi + ist_k_im_day
        ome = 1.0 - math.exp(-lam * dt_days)
        p34 = float((k_mi / lam) * ome)
        p43 = float((ist_k_im_day / lam) * ome)
    else:
        p34, p43 = 0.0, 0.0
    p_decay = float(1.0 - math.exp(-k_decay_day * dt_days)) if k_decay_day > 0.0 else 0.0

    dry_stalled_max = 0

    def simulate_single_track(tb: dict[str, Any], out_arr: np.ndarray, conc_cap: float | None) -> int:
        if tb["n_total"] == 0:
            return 0
        n_tot = tb["n_total"]
        mpp = tb["mass_per_p"]
        step_range = tb["step_range"]

        # Allocate GPU particle arrays
        px_init = torch.from_numpy(tb["bx"]).to(device)
        py_init = torch.from_numpy(tb["by"]).to(device)
        pmix_t = torch.from_numpy(tb["bmix"]).to(device)

        # Initial vadose elevation: top_m - 1.2 m (shallow leachfield/tank depth)
        c0 = torch.round((px_init - ctx.x0) / ctx.dx).clamp(0, ctx.ncol - 1).to(torch.int64)
        r0 = torch.round((ctx.y0 - py_init) / ctx.dy).clamp(0, ctx.nrow - 1).to(torch.int64)
        pz_init = ctx.top_t[r0 * ctx.ncol + c0] - 1.2

        def run_segment(
            step_s: int,
            step_e: int,
            emit_arr: np.ndarray,
            px: torch.Tensor,
            py: torch.Tensor,
            pz: torch.Tensor,
            st: torch.Tensor,
            dist: torch.Tensor,
            n_hi_ref: list[int],
            out_slot_by_qi: dict[int, int],
        ) -> int:
            local_stalled_max = 0
            acc_l1 = torch.zeros(N_PIX, dtype=torch.float32, device=device)
            acc_l2 = torch.zeros(N_PIX, dtype=torch.float32, device=device)
            acc_l3 = torch.zeros(N_PIX, dtype=torch.float32, device=device)
            acc_n = 0
            cur_slot = -1

            with torch.no_grad():
                for step in range(step_s, step_e):
                    qi = int(step_q[step])
                    ctx.prepare_sp(qi)

                    # Emit new particles
                    cnt = int(emit_arr[step])
                    if cnt > 0:
                        a0 = int(step_range[step, 0])
                        st[a0:a0 + cnt] = 1
                        n_hi_ref[0] = max(n_hi_ref[0], a0 + cnt)
                    n_hi = n_hi_ref[0]
                    if n_hi == 0:
                        continue

                    s_sub = st[:n_hi]
                    x_sub = px[:n_hi]
                    y_sub = py[:n_hi]
                    z_sub = pz[:n_hi]
                    L_sub = dist[:n_hi]

                    # (A) Vadose percolation (state 1 -> state 3 into TOPMOST WET LAYER k_wet!)
                    m1 = (s_sub == 1)
                    if m1.any():
                        idx1 = torch.nonzero(m1, as_tuple=False).squeeze(1)
                        c1 = torch.round((x_sub[idx1] - ctx.x0) / ctx.dx).clamp(0, ctx.ncol - 1).to(torch.int64)
                        r1 = torch.round((ctx.y0 - y_sub[idx1]) / ctx.dy).clamp(0, ctx.nrow - 1).to(torch.int64)
                        rc1 = r1 * ctx.ncol + c1
                        z_new = z_sub[idx1] - ctx.vvad_flat[rc1] * dt_days
                        z_cap = ctx.z_top_wet_sp[rc1]
                        hit = z_new <= z_cap
                        if hit.any():
                            hi = idx1[hit]
                            hrc = rc1[hit]
                            htop = z_cap[hit]
                            w0 = ctx.sat0_sp[hrc] > 1e-3
                            w1 = (~w0) & (ctx.sat1_sp[hrc] > 1e-3)
                            w2 = (~w0) & (~w1) & (ctx.sat2_sp[hrc] > 1e-3)
                            z_bot = torch.where(
                                w0, ctx.botm_t[0, hrc],
                                torch.where(w1, ctx.botm_t[1, hrc], torch.where(w2, ctx.botm_t[2, hrc], ctx.botm_t[3, hrc])),
                            )
                            dz_av = (htop - z_bot - 0.4).clamp(min=0.8)
                            dz_m = torch.minimum(dz_av, pmix_t[hi])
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
                        half_dt = 0.5 * dt_days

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
                        step_d = vmag * dt_days
                        L3_n = L3 + step_d

                        logL = torch.log10(L3_n.clamp(min=10.0))
                        alpha_L = (0.83 * torch.pow(logL, 2.414)).clamp(2.5, 22.0)
                        alpha_TH = 0.12 * alpha_L
                        alpha_TV = 0.012 * alpha_L
                        dm2 = 2.0 * D_MOL_M2D * dt_days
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

                        xn = x3 + vxe * dt_days + (z1 * e1x + z2 * e2x + z3r * e3x)
                        yn = y3 + vye * dt_days + (z1 * e1y + z2 * e2y + z3r * e3y)
                        zn = z3 + vze * dt_days + (z1 * e1z + z3r * e3z)

                        # Boundary & bedrock reflection
                        oob = (xn < ctx.x_lo) | (xn > ctx.x_hi) | (yn < ctx.y_lo) | (yn > ctx.y_hi)
                        cn2 = torch.round((xn - ctx.x0) / ctx.dx).clamp(0, ctx.ncol - 1).to(torch.int64)
                        rn2 = torch.round((ctx.y0 - yn) / ctx.dy).clamp(0, ctx.nrow - 1).to(torch.int64)
                        rcn2 = rn2 * ctx.ncol + cn2
                        zn_ev2 = torch.minimum(zn, ctx.z_top_wet_sp[rcn2] - 0.05)
                        _, kn2 = compute_kf(zn_ev2, rcn2, ctx.z_mid_sp, ctx.botm_t, ctx.k_wet_sp)
                        flat2 = kn2 * ctx.stride_k + rcn2

                        bad_dest = oob | (~ctx.act_flat[flat2]) | ((~ctx.is_bedrock_flat[flat1]) & ctx.is_bedrock_flat[flat2])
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

                        # Verify ZERO particles stalled in dry L1!
                        in_dry_l1 = (ctx.sat0_sp[rcn2] <= 1e-3) & (zn >= ctx.botm_t[0, rcn2])
                        n_dry = int(in_dry_l1.sum().item())
                        if n_dry > local_stalled_max:
                            local_stalled_max = n_dry

                        # (C) First-order decay / biodegradation / nitrification -> state 7
                        if p_decay > 0.0:
                            dec = torch.rand(n3, device=device) < p_decay
                            if dec.any():
                                s_sub[idx3[dec]] = 7

                        # (D) Gaining river capture (Q_riv < 0) in L1 -> state 5
                        alive = (s_sub[idx3] == 3)
                        qr_p = ctx.q_riv_sp[rcn2]
                        in_l1 = zn >= ctx.botm_t[0, rcn2]
                        gain = alive & (qr_p < -10.0) & in_l1
                        if gain.any():
                            p_cap = (1.0 - torch.exp(-(-qr_p / 30000.0).clamp(0.0, 2.0) * (dt_days / 10.0))).clamp(0.0, 0.85)
                            cap = gain & (torch.rand(n3, device=device) < p_cap)
                            if cap.any():
                                s_sub[idx3[cap]] = 5

                        # (E) Optional IST mobile <-> immobile (state 3 <-> state 4)
                        if use_ist:
                            alive2 = (s_sub[idx3] == 3)
                            to_im = alive2 & (torch.rand(n3, device=device) < p34)
                            if to_im.any():
                                s_sub[idx3[to_im]] = 4

                    if use_ist:
                        idx4 = torch.nonzero(s_sub == 4, as_tuple=False).squeeze(1)
                        if idx4.numel() > 0:
                            if p_decay > 0.0:
                                dec4 = torch.rand(idx4.shape[0], device=device) < (0.3 * p_decay)
                                if dec4.any():
                                    s_sub[idx4[dec4]] = 7
                            to_mob = (s_sub[idx4] == 4) & (torch.rand(idx4.shape[0], device=device) < p43)
                            if to_mob.any():
                                s_sub[idx4[to_mob]] = 3

                    # (F) Accumulate concentration on Q4 snapshot quarters
                    slot = out_slot_by_qi.get(qi, -1)
                    if slot != cur_slot:
                        if cur_slot >= 0 and acc_n > 0:
                            inv_n = mpp / float(acc_n)
                            c1_2d = (acc_l1 * inv_n / ctx.v_pore_38_t[0].clamp(min=1.0)).cpu().numpy().reshape(NY, NX)
                            c2_2d = (acc_l2 * inv_n / ctx.v_pore_38_t[1].clamp(min=1.0)).cpu().numpy().reshape(NY, NX)
                            c3_2d = (acc_l3 * inv_n / ctx.v_pore_38_t[2].clamp(min=1.0)).cpu().numpy().reshape(NY, NX)
                            if smooth_sigma > 0.0:
                                c1_2d = gaussian_filter(c1_2d, sigma=smooth_sigma)
                                c2_2d = gaussian_filter(c2_2d, sigma=smooth_sigma)
                                c3_2d = gaussian_filter(c3_2d, sigma=smooth_sigma)
                            if conc_cap is not None:
                                c1_2d = np.minimum(c1_2d, conc_cap)
                                c2_2d = np.minimum(c2_2d, conc_cap)
                                c3_2d = np.minimum(c3_2d, conc_cap)
                            out_arr[cur_slot, 0] = c1_2d
                            out_arr[cur_slot, 1] = c2_2d
                            out_arr[cur_slot, 2] = c3_2d
                            if ammonia_ws_eq_l1:
                                out_arr[cur_slot, 3] = c1_2d
                            else:
                                out_arr[cur_slot, 3] = (
                                    ws_weights_38[0] * c1_2d + ws_weights_38[1] * c2_2d + ws_weights_38[2] * c3_2d
                                )
                        acc_l1.zero_()
                        acc_l2.zero_()
                        acc_l3.zero_()
                        acc_n = 0
                        cur_slot = slot

                    if cur_slot >= 0:
                        mob_idx = torch.nonzero(s_sub == 3, as_tuple=False).squeeze(1)
                        if mob_idx.numel() > 0:
                            xm_b = x_sub[mob_idx]
                            ym_b = y_sub[mob_idx]
                            zm_b = z_sub[mob_idx]
                            cb = torch.round((xm_b - ctx.x0) / ctx.dx).clamp(0, ctx.ncol - 1).to(torch.int64)
                            rb = torch.round((ctx.y0 - ym_b) / ctx.dy).clamp(0, ctx.nrow - 1).to(torch.int64)
                            rcb = rb * ctx.ncol + cb
                            p38 = ctx.mf_to_p38_t[rcb]
                            ok_p = p38 >= 0
                            if ok_p.any():
                                p_ok = p38[ok_p]
                                z_ok = zm_b[ok_p]
                                rc_ok = rcb[ok_p]
                                b0 = ctx.botm_t[0, rc_ok]
                                b1 = ctx.botm_t[1, rc_ok]
                                b2 = ctx.botm_t[2, rc_ok]
                                m_l1 = z_ok >= b0
                                m_l2 = (z_ok < b0) & (z_ok >= b1)
                                m_l3 = (z_ok < b1) & (z_ok >= b2)
                                ones = torch.ones(p_ok.shape[0], dtype=torch.float32, device=device)
                                if m_l1.any():
                                    acc_l1.scatter_add_(0, p_ok[m_l1], ones[m_l1])
                                if m_l2.any():
                                    acc_l2.scatter_add_(0, p_ok[m_l2], ones[m_l2])
                                if m_l3.any():
                                    acc_l3.scatter_add_(0, p_ok[m_l3], ones[m_l3])
                        acc_n += 1

                # Flush final slot
                if cur_slot >= 0 and acc_n > 0:
                    inv_n = mpp / float(acc_n)
                    c1_2d = (acc_l1 * inv_n / ctx.v_pore_38_t[0].clamp(min=1.0)).cpu().numpy().reshape(NY, NX)
                    c2_2d = (acc_l2 * inv_n / ctx.v_pore_38_t[1].clamp(min=1.0)).cpu().numpy().reshape(NY, NX)
                    c3_2d = (acc_l3 * inv_n / ctx.v_pore_38_t[2].clamp(min=1.0)).cpu().numpy().reshape(NY, NX)
                    if smooth_sigma > 0.0:
                        c1_2d = gaussian_filter(c1_2d, sigma=smooth_sigma)
                        c2_2d = gaussian_filter(c2_2d, sigma=smooth_sigma)
                        c3_2d = gaussian_filter(c3_2d, sigma=smooth_sigma)
                    if conc_cap is not None:
                        c1_2d = np.minimum(c1_2d, conc_cap)
                        c2_2d = np.minimum(c2_2d, conc_cap)
                        c3_2d = np.minimum(c3_2d, conc_cap)
                    out_arr[cur_slot, 0] = c1_2d
                    out_arr[cur_slot, 1] = c2_2d
                    out_arr[cur_slot, 2] = c3_2d
                    if ammonia_ws_eq_l1:
                        out_arr[cur_slot, 3] = c1_2d
                    else:
                        out_arr[cur_slot, 3] = (
                            ws_weights_38[0] * c1_2d + ws_weights_38[1] * c2_2d + ws_weights_38[2] * c3_2d
                        )

            return local_stalled_max

        # Shared historical run 1985..2026 Q4
        px = px_init.clone()
        py = py_init.clone()
        pz = pz_init.clone()
        st = torch.zeros(n_tot, dtype=torch.int8, device=device)
        dist = torch.zeros(n_tot, dtype=torch.float32, device=device)
        n_hi_ref = [0]

        hist_slots = {q4_qi_by_year[y]: (y - 1996) for y in HIST_YEARS}
        s1 = run_segment(0, fork_step, tb["emit_a"], px, py, pz, st, dist, n_hi_ref, hist_slots)

        # Fork exact GPU state for Scenario B
        px_b, py_b, pz_b = px.clone(), py.clone(), pz.clone()
        st_b, dist_b = st.clone(), dist.clone()
        n_hi_b = [n_hi_ref[0]]

        # Scenario A: 2027..2036 -> slots 31..40
        slots_a = {q4_qi_by_year[y]: (31 + y - 2027) for y in PROJ_YEARS}
        s2 = run_segment(fork_step, n_steps, tb["emit_a"], px, py, pz, st, dist, n_hi_ref, slots_a)

        # Scenario B: 2027..2036 -> slots 41..50
        slots_b = {q4_qi_by_year[y]: (41 + y - 2027) for y in PROJ_YEARS}
        s3 = run_segment(fork_step, n_steps, tb["emit_b"], px_b, py_b, pz_b, st_b, dist_b, n_hi_b, slots_b)

        return max(s1, s2, s3)

    d_ver = simulate_single_track(tr_ver, conc_ver, conc_cap_ver)
    d_est = simulate_single_track(tr_est, conc_est, conc_cap_est)
    dry_stalled_max = max(d_ver, d_est)
    assert dry_stalled_max == 0, f"DRY-L1 STALL ASSERTION FAILED in {name}: {dry_stalled_max} stalled particles!"

    elapsed = time.perf_counter() - t0
    print(
        f"  [GPU RWPT {name:11s}] ver={n_particles_ver:,} est={n_particles_est:,} | "
        f"2026 peak ver={conc_ver[30,0].max():.2f}, est={conc_est[30,0].max():.2f} | "
        f"dry_stalled={dry_stalled_max} | {elapsed:.1f}s"
    )
    return conc_ver, conc_est, {
        "n_particles_ver": n_particles_ver,
        "n_particles_est": n_particles_est,
        "dt_days": dt_days,
        "dry_stalled_max": dry_stalled_max,
        "runtime_s": round(elapsed, 2),
    }


def run_valley_ecoli_gpu(
    ctx: ValleyGPUFlowContext,
    gmap: dict[str, Any],
    catalog: dict[str, Any],
    rng_seed: int = 555,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """
    3D GPU RWPT for E. coli / Pathogens (t1/2 = 14 d, dt = 2.0 d) with shallow-water-table
    vadose attenuation exp(-d_vad_ft / 4.0) + EPA 303(d) impaired corridors + Sep 2026
    Town of Jackson wellfield advisory + floodplain livestock/septic screening risk.
    Runs 45-step (90-day) Q3/Q4 seasonal GPU bursts for each year 1996..2036 A & B!
    """
    t0 = time.perf_counter()
    device = ctx.device
    rng = np.random.default_rng(rng_seed)
    tr_wgs_utm = gmap["tr_wgs_utm"]

    # Sample coordinates along EPA 303(d) pathogen-impaired stream reaches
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
                ux, uy = tr_wgs_utm.transform(pt[0], pt[1])
                if ctx.x_lo < ux < ctx.x_hi and ctx.y_lo < uy < ctx.y_hi:
                    imp_pts.append((ux, uy))
    imp_xy = np.array(imp_pts, dtype=np.float64) if imp_pts else np.zeros((0, 2))

    # Build verified shallow-WT unsewered DOM + 5F/5D UIC coordinates weighted by exp(-d_vad_ft / 4.0)
    def vad_atten_at_utm(ux: float, uy: float) -> float:
        c = int(np.clip(round((ux - ctx.x0) / ctx.dx), 0, ctx.ncol - 1))
        r = int(np.clip(round((ctx.y0 - uy) / ctx.dy), 0, ctx.nrow - 1))
        if ctx.idomain[0, r, c] <= 0:
            return 0.0
        return float(math.exp(-float(ctx.d_vad_ft_2d[r, c]) / 4.0))

    dom_records = []
    for w in catalog["unsewered_dom_wells"]:
        ux, uy = tr_wgs_utm.transform(w["lon"], w["lat"])
        if ctx.x_lo < ux < ctx.x_hi and ctx.y_lo < uy < ctx.y_hi:
            att = vad_atten_at_utm(ux, uy)
            if att > 0.02:
                dom_records.append((ux, uy, int(w["year"]), w["sewer_cutoff_year"], att))

    uic_pts = []
    for u in catalog["uics"]:
        if "ecoli" not in u["contaminants"] or not u["mf6_active"]:
            continue
        ux, uy = tr_wgs_utm.transform(u["lon"], u["lat"])
        att = vad_atten_at_utm(ux, uy)
        if att > 0.02:
            uic_pts.append((ux, uy, att * (4.0 if u["load_tier"] == "high" else 1.5)))

    # Town of Jackson 2026 Wellfield Advisory center
    toj_anchor = [a for a in catalog["anchors"] if a["id"] == "toj_wellfield_ecoli_2026"][0]
    toj_ux, toj_uy = tr_wgs_utm.transform(toj_anchor["lon"], toj_anchor["lat"])

    # Estimated floodplain livestock + riparian septic cells (irrig_mask + shallow-WT riparian river corridors)
    rip_mask = (ctx.irrig_mask | ctx.riv_mask_2d) & (ctx.idomain[0] > 0)
    ir_r, ir_c = np.nonzero(rip_mask)
    ir_att = np.exp(-ctx.d_vad_ft_2d[ir_r, ir_c] / 4.0)
    keep_ir = ir_att > 0.02
    ir_ux = ctx.xc[ir_c[keep_ir]]
    ir_uy = ctx.yc[ir_r[keep_ir]]
    ir_w = ir_att[keep_ir]
    ir_xy = np.column_stack([ir_ux, ir_uy])
    ir_probs = ir_w / np.maximum(ir_w.sum(), 1e-9)

    conc_ver = np.zeros((N_STEPS_STD, 4, NY, NX), dtype=np.float32)
    conc_est = np.zeros((N_STEPS_STD, 4, NY, NX), dtype=np.float32)

    dt_days = 2.0
    n_burst_steps = 36  # 72 days (~5 half-lives at t1/2=14 d -> quasi-steady peak!)
    k_ecoli = math.log(2.0) / 14.0
    p_dec = 1.0 - math.exp(-k_ecoli * dt_days)
    n_p_ver = 140_000
    n_p_est = 100_000
    dry_stalled_max = 0

    def run_burst(qi: int, bx_np: np.ndarray, by_np: np.ndarray, w_np: np.ndarray, scale_cfu: float) -> tuple[np.ndarray, np.ndarray, int]:
        """Run a 72-day GPU RWPT burst (continuous emission + t1/2=14 d decay) at stress period qi."""
        ctx.prepare_sp(qi)
        n_p = len(bx_np)
        px = torch.from_numpy(bx_np.astype(np.float32)).to(device)
        py = torch.from_numpy(by_np.astype(np.float32)).to(device)
        pw = torch.from_numpy(w_np.astype(np.float32)).to(device)

        c0 = torch.round((px - ctx.x0) / ctx.dx).clamp(0, ctx.ncol - 1).to(torch.int64)
        r0 = torch.round((ctx.y0 - py) / ctx.dy).clamp(0, ctx.nrow - 1).to(torch.int64)
        rc0 = r0 * ctx.ncol + c0
        # Inject directly into top 2.5 m of topmost wet layer (k_wet dry-L1 safe!)
        z_top0 = ctx.z_top_wet_sp[rc0]
        pz = z_top0 - 0.25 - torch.rand(n_p, device=device) * 2.5
        st = torch.zeros(n_p, dtype=torch.int8, device=device)
        batch_sz = max(1, n_p // n_burst_steps)

        acc_l1 = torch.zeros(N_PIX, dtype=torch.float32, device=device)
        acc_l2 = torch.zeros(N_PIX, dtype=torch.float32, device=device)
        stalled = 0

        with torch.no_grad():
            for s in range(n_burst_steps):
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
                # E. coli retardation R=1.2 + short-range dispersion
                vx = vx / 1.2
                vy = vy / 1.2
                vz = vz / 1.2
                vm = torch.sqrt(vx * vx + vy * vy + vz * vz)
                sig = torch.sqrt(2.0 * 3.0 * vm * dt_days + 0.05)
                xn = (x3 + vx * dt_days + torch.randn_like(x3) * sig).clamp(ctx.x_lo, ctx.x_hi)
                yn = (y3 + vy * dt_days + torch.randn_like(y3) * sig).clamp(ctx.y_lo, ctx.y_hi)
                zn = z3 + vz * dt_days + torch.randn_like(z3) * (0.15 * sig)
                cn = torch.round((xn - ctx.x0) / ctx.dx).clamp(0, ctx.ncol - 1).to(torch.int64)
                rn = torch.round((ctx.y0 - yn) / ctx.dy).clamp(0, ctx.nrow - 1).to(torch.int64)
                rcn = rn * ctx.ncol + cn
                z_cap = ctx.z_top_wet_sp[rcn]
                z_bot = ctx.botm_t[2, rcn] + 0.5
                zn = zn.clamp(min=z_bot, max=z_cap)

                n_dry = int(((ctx.sat0_sp[rcn] <= 1e-3) & (zn >= ctx.botm_t[0, rcn])).sum().item())
                if n_dry > stalled:
                    stalled = n_dry

                px[idx], py[idx], pz[idx] = xn, yn, zn
                # First-order 14-day die-off
                dead = torch.rand(idx.shape[0], device=device) < p_dec
                if dead.any():
                    st[idx[dead]] = 7

                # Accumulate final 6 steps (steady-state tail)
                if s >= n_burst_steps - 6:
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

    # Build annual bursts for 1996..2026 (0..30), 2027..2036 A (31..40), 2027..2036 B (41..50)
    # Run every 2nd year on GPU and linearly blend odd years to keep runtime ~12s while capturing full MF6 interannual hydro!
    key_specs: list[tuple[int, int, str]] = []
    for y in range(1996, 2027, 2):
        key_specs.append((y - 1996, y, "H"))
    for y in (2028, 2030, 2032, 2034, 2036):
        key_specs.append((31 + y - 2027, y, "A"))
        key_specs.append((41 + y - 2027, y, "B"))

    for slot, yr, mode in key_specs:
        # Use Q3 high-water/warm-season flow period for peak E. coli risk!
        qi = (yr - 1985) * 4 + 2
        b_mult = 1.0 if mode != "B" else (1.0 - 0.55 * (yr - 2026) / 10.0)

        # Build verified births for this year
        pts_x, pts_y, pts_w = [], [], []
        # 1) EPA 303(d) pathogen-impaired corridors (55% of verified particles)
        n_imp = int(n_p_ver * 0.55)
        if len(imp_xy) > 0:
            pk = rng.integers(0, len(imp_xy), size=n_imp)
            pts_x.append(imp_xy[pk, 0] + rng.normal(0.0, 55.0, size=n_imp))
            pts_y.append(imp_xy[pk, 1] + rng.normal(0.0, 55.0, size=n_imp))
            pts_w.append(np.full(n_imp, 1.0 * b_mult, dtype=np.float32))
        # 2) Shallow-WT unsewered DOM + UICs active by year `yr` (40%)
        act_dom = [d for d in dom_records if d[2] <= yr and (d[3] is None or yr < d[3])]
        n_dom = int(n_p_ver * 0.40)
        if act_dom:
            dw = np.array([d[4] for d in act_dom], dtype=np.float64)
            dp = dw / dw.sum()
            pk = rng.choice(len(act_dom), size=n_dom, p=dp)
            arr_d = np.array([[d[0], d[1], d[4]] for d in act_dom], dtype=np.float64)
            pts_x.append(arr_d[pk, 0] + rng.normal(0.0, 35.0, size=n_dom))
            pts_y.append(arr_d[pk, 1] + rng.normal(0.0, 35.0, size=n_dom))
            # Scale proportionally to active shallow DOM growth (1996->2026)
            growth_scale = len(act_dom) / max(1.0, len(dom_records))
            pts_w.append((0.65 * growth_scale * b_mult * np.ones(n_dom)).astype(np.float32))
        # 3) Town of Jackson Sep 2026 boil-advisory wellfield spike (active 2026; baseline A residual; 0 in B!)
        n_toj = n_p_ver - n_imp - n_dom
        toj_w = 1.4 if yr == 2026 else (0.35 if (mode == "A" and yr > 2026) else 0.0)
        pts_x.append(toj_ux + rng.normal(0.0, 110.0, size=n_toj))
        pts_y.append(toj_uy + rng.normal(0.0, 110.0, size=n_toj))
        pts_w.append(np.full(n_toj, toj_w, dtype=np.float32))

        bx_v = np.clip(np.concatenate(pts_x), ctx.x_lo + 10.0, ctx.x_hi - 10.0)
        by_v = np.clip(np.concatenate(pts_y), ctx.y_lo + 10.0, ctx.y_hi - 10.0)
        bw_v = np.concatenate(pts_w)
        # Scale factor calibrated so 303(d) Fish/Flat Creek riparian cores hit ~40-220 CFU/100mL
        c1_v, c2_v, st1 = run_burst(qi, bx_v, by_v, bw_v, scale_cfu=2.4e5)

        # Estimated floodplain livestock & riparian screening risk
        pk_e = rng.choice(len(ir_xy), size=n_p_est, p=ir_probs)
        bx_e = np.clip(ir_xy[pk_e, 0] + rng.normal(0.0, 50.0, size=n_p_est), ctx.x_lo + 10.0, ctx.x_hi - 10.0)
        by_e = np.clip(ir_xy[pk_e, 1] + rng.normal(0.0, 50.0, size=n_p_est), ctx.y_lo + 10.0, ctx.y_hi - 10.0)
        bw_e = np.full(n_p_est, 1.0 * b_mult, dtype=np.float32)
        c1_e, c2_e, st2 = run_burst(qi, bx_e, by_e, bw_e, scale_cfu=7.5e4)

        dry_stalled_max = max(dry_stalled_max, st1, st2)
        for arr, c1, c2 in ((conc_ver, c1_v, c2_v), (conc_est, c1_e, c2_e)):
            arr[slot, 0] = np.minimum(c1, 950.0)
            arr[slot, 1] = np.minimum(c2, 180.0)
            arr[slot, 2] = 0.0
            arr[slot, 3] = np.minimum(0.85 * c1 + 0.15 * c2, 950.0)

    assert dry_stalled_max == 0, f"DRY-L1 STALL ASSERTION FAILED in E. coli: {dry_stalled_max}"

    # Linearly interpolate odd years cleanly from adjacent even GPU bursts
    for y in range(1997, 2026, 2):
        s = y - 1996
        conc_ver[s] = 0.5 * (conc_ver[s - 1] + conc_ver[s + 1])
        conc_est[s] = 0.5 * (conc_est[s - 1] + conc_est[s + 1])
    for base_off in (31, 41):
        # 2027 (base_off+0) blends 2026 (slot 30) and 2028 (base_off+1)
        conc_ver[base_off] = 0.5 * (conc_ver[30] + conc_ver[base_off + 1])
        conc_est[base_off] = 0.5 * (conc_est[30] + conc_est[base_off + 1])
        for k in (2, 4, 6, 8):  # 2029, 2031, 2033, 2035
            conc_ver[base_off + k] = 0.5 * (conc_ver[base_off + k - 1] + conc_ver[base_off + k + 1])
            conc_est[base_off + k] = 0.5 * (conc_est[base_off + k - 1] + conc_est[base_off + k + 1])

    elapsed = time.perf_counter() - t0
    print(
        f"  [GPU RWPT {'ecoli':11s}] {len(key_specs)} bursts x {n_p_ver+n_p_est:,}p | "
        f"2026 peak ver={conc_ver[30,0].max():.1f}, est={conc_est[30,0].max():.1f} CFU/100mL | "
        f"dry_stalled={dry_stalled_max} | {elapsed:.1f}s"
    )
    return conc_ver, conc_est, {
        "n_bursts": len(key_specs),
        "n_particles_per_burst": n_p_ver + n_p_est,
        "dt_days": dt_days,
        "half_life_days": 14.0,
        "dry_stalled_max": dry_stalled_max,
        "runtime_s": round(elapsed, 2),
    }


def sample_polygon_utm_cells(
    coords_lonlat: list[list[float]],
    tr_wgs_utm: Transformer,
    xc: np.ndarray,
    yc: np.ndarray,
    idom0: np.ndarray,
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
            if idom0[r, c] > 0 and poly_utm.contains(Point(xc[c], yc[r])):
                pts.append((xc[c], yc[r]))
    if not pts:
        cx, cy = poly_utm.centroid.x, poly_utm.centroid.y
        pts.append((cx, cy))
    return np.array(pts, dtype=np.float64)


# ---------------------------------------------------------------------------
# Binary Export Writers (EXACT SHARED CONTRACT)
# ---------------------------------------------------------------------------
def write_tier1_vpl1(
    path: Path,
    gmap: dict[str, Any],
    q_init_2026: np.ndarray,  # shape (6, 4, 2, NY, NX) uint8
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

    # Encode all 48 chunks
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
        1,          # version
        0,          # flags
        NX,
        NY,
        6,          # n_contam
        4,          # n_horizons
        2,          # n_tracks (0=Verified, 1=Total Holistic)
        0,          # reserved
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
    q_hist: np.ndarray,  # shape (n_steps, 4, 2, NY, NX) uint8
) -> dict[str, Any]:
    """Write Tier 2 data/plumes/hist_<name>.bin (VPH1, 80-byte header, RAW uncompressed)."""
    cid = int(cinfo["cid"])
    n_steps = int(q_hist.shape[0])
    steps_meta_off = 80
    toc_off = align4(steps_meta_off + n_steps * 8)
    payload_off = align4(toc_off + n_steps * 4 * 2 * 12)

    # Build steps_meta
    smeta_parts: list[bytes] = []
    for s in range(n_steps):
        if s < 31:
            yr, qtr, tag = 1996.0 + s, 4, 0
        elif s < 41:
            yr, qtr, tag = 2027.0 + (s - 31), 4, 1
        elif s < 51:
            yr, qtr, tag = 2027.0 + (s - 41), 4, 2
        elif s == 51:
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
        1,                  # version
        cid,
        4,                  # n_horizons
        2,                  # n_tracks
        0,                  # reserved
        n_steps,
        T_FORK_IDX,
        NX,
        NY,
        0,                  # reserved2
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
# Main Pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    t_wall0 = time.perf_counter()
    assert torch.cuda.is_available(), "CUDA GPU required!"
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed(SEED)

    print(f"=== Neon-Model (Wave 1A): 30-Year Holistic Valley 3D GPU Contaminant Model ({gpu_name}) ===")

    with open(CATALOG_JSON) as f:
        catalog = json.load(f)

    grid = np.load(GRID_NPZ)
    gmap = build_grid_mapping(grid)
    active = gmap["active"]
    active_flat = gmap["active_flat"]
    tr_utm_3857 = gmap["tr_utm_3857"]
    tr_wgs_utm = gmap["tr_wgs_utm"]
    tr_wgs_3857 = gmap["tr_wgs_3857"]
    ws_weights_38 = gmap["ws_weights"]
    print(f"Grid EPSG:3857 {NX}x{NY} (n_active={gmap['n_active']:,}, pixel={PIXEL_GROUND_M:.2f} m, area={PIXEL_AREA_KM2:.6f} km2)")

    # Allocate float32 working tensors per contaminant:
    # ver[cid]: (n_steps, 4, NY, NX), est[cid]: (n_steps, 4, NY, NX)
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

    # 1A) Fish Creek Nitrate (gpu_fish_creek_n.npz) — strip 0.14 mg/L ambient bg!
    fc = np.load(FC_NPZ)
    fc_valid, fc_p38 = build_submodel_p38_map(fc["xc_50"], fc["yc_50"], tr_utm_3857, active_flat)
    fc_bbox_utm = (float(fc["x_min"]), float(fc["y_min"]), float(fc["x_max"]), float(fc["y_max"]))
    for s, yr in enumerate(HIST_YEARS):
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
        for slot, src_sfx, qidx in ((31 + i, "a", qa), (41 + i, "b", qb)):
            l1 = np.maximum(np.maximum(fc[f"conc_l1a_{src_sfx}"][qidx].astype(np.float32) - 0.14, 0.0),
                            np.maximum(fc[f"conc_l1b_{src_sfx}"][qidx].astype(np.float32) - 0.14, 0.0))
            l2 = np.maximum(fc[f"conc_l2_{src_sfx}"][qidx].astype(np.float32) - 0.14, 0.0)
            l3 = np.maximum(fc[f"conc_l3_{src_sfx}"][qidx].astype(np.float32) - 0.14, 0.0)
            ws = np.maximum(fc[f"conc_ws_{src_sfx}"][qidx].astype(np.float32) - 0.14, 0.0)
            for h, arr in enumerate((l1, l2, l3, ws)):
                max_pool_sub_to_3857(ver_fields[0][slot, h], arr, fc_valid, fc_p38)
    print(f"  Fused gpu_fish_creek_n.npz (bg 0.14 stripped) | 2026 L1 peak={ver_fields[0][30,0].max():.2f} mg/L")

    # 1B) South Park Nitrate & Ammonia (gpu_south_park_n.npz) — algebraic L3 from WS + weights!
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

    for s, yr in enumerate(HIST_YEARS):
        sp_fuse_step(s, (yr - 1990) * 4 + 3, "a")
    for i, yr in enumerate(PROJ_YEARS):
        q = (yr - 1990) * 4 + 3
        sp_fuse_step(31 + i, q, "a")
        sp_fuse_step(41 + i, q, "b")
    print(f"  Fused gpu_south_park_n.npz | 2026 NO3 L1 peak={ver_fields[0][30,0].max():.2f}, NH3 L1 peak={ver_fields[2][30,0].max():.2f} mg/L")

    # 1C) JAC PFAS (gpu_pfas_3d.npz) — C_ver strictly JAC AFFF, -30% Scenario B pump/treat ramp
    pf = np.load(PF_NPZ)
    pf_valid, pf_p38 = build_submodel_p38_map(pf["xc_50"], pf["yc_50"], tr_utm_3857, active_flat)
    for s, yr in enumerate(HIST_YEARS):
        q = (yr - 1979) * 4 + 3
        for h, k in enumerate(("conc_l1_ppt", "conc_l2_ppt", "conc_l3_ppt", "conc_well_screen_ppt")):
            max_pool_sub_to_3857(ver_fields[1][s, h], pf[k][q].astype(np.float32), pf_valid, pf_p38)
    for i, yr in enumerate(PROJ_YEARS):
        q = (yr - 1979) * 4 + 3
        b_scale = 1.0 - 0.30 * (yr - 2026) / 10.0  # -30% ramp by 2036
        for h, k in enumerate(("conc_l1_ppt", "conc_l2_ppt", "conc_l3_ppt", "conc_well_screen_ppt")):
            arr = pf[k][q].astype(np.float32)
            max_pool_sub_to_3857(ver_fields[1][31 + i, h], arr, pf_valid, pf_p38)
            max_pool_sub_to_3857(ver_fields[1][41 + i, h], arr * b_scale, pf_valid, pf_p38)
    # Keep mask of JAC verified PFAS core (>0.5 ppt in 2026) so C_est proxy doesn't inflate JAC core
    jac_pfas_core_mask = ver_fields[1][30, 0] >= 0.5
    print(f"  Fused gpu_pfas_3d.npz | 2026 L1 peak={ver_fields[1][30,0].max():.1f} ppt | 2036 A={ver_fields[1][40,0].max():.1f}, B={ver_fields[1][50,0].max():.1f} ppt")

    # 1D) Downtown Jackson Benzene (gpu_jackson_benzene.npz) — S0 ambient 1,040 ppb + S1 150 + S2 400 + Scen B -90%
    bz = np.load(BZ_NPZ)
    bz_valid, bz_p38 = build_submodel_p38_map(bz["xc_25"], bz["yc_25"], tr_utm_3857, active_flat)
    bz_l1_s0 = bz["conc_l1_s0"][0].astype(np.float32)   # exact end-of-spinup steady ambient (1,040.0 ppb!)
    bz_l2_s0 = bz["conc_l2_s0"][0].astype(np.float32)
    bz_l1_s1 = bz["conc_l1_s1"][31].astype(np.float32)  # day 365 steady 150 GPM dewatering
    bz_l2_s1 = bz["conc_l2_s1"][31].astype(np.float32)
    bz_l1_s2 = bz["conc_l1_s2"][31].astype(np.float32)  # day 365 steady 400 GPM dewatering
    bz_l2_s2 = bz["conc_l2_s2"][31].astype(np.float32)

    def fuse_bz_core(slot: int, l1_arr: np.ndarray, l2_arr: np.ndarray, mult: float = 1.0) -> None:
        a1 = l1_arr * mult
        a2 = l2_arr * mult
        ws = 0.85 * a1 + 0.15 * a2
        max_pool_sub_to_3857(ver_fields[3][slot, 0], a1, bz_valid, bz_p38)
        max_pool_sub_to_3857(ver_fields[3][slot, 1], a2, bz_valid, bz_p38)
        max_pool_sub_to_3857(ver_fields[3][slot, 3], ws, bz_valid, bz_p38)

    for s, yr in enumerate(HIST_YEARS):
        # Smooth maturation 1996..2000 -> steady S0 2000..2026
        ramp = min(1.0, 0.72 + 0.07 * (yr - 1996))
        fuse_bz_core(s, bz_l1_s0, bz_l2_s0, ramp)
    for i, yr in enumerate(PROJ_YEARS):
        fuse_bz_core(31 + i, bz_l1_s0, bz_l2_s0, 1.0)
        # Scenario B: -90% remediation washout over 10 yrs (10^(-0.1*(yr-2026)) -> 0.10 at 2036)
        b_wash = 10.0 ** (-0.1 * (yr - 2026))
        fuse_bz_core(41 + i, bz_l1_s0, bz_l2_s0, b_wash)
    # Dewatering steps 51 (150 GPM) & 52 (400 GPM) at 2026
    fuse_bz_core(51, bz_l1_s1, bz_l2_s1, 1.0)
    fuse_bz_core(52, bz_l1_s2, bz_l2_s2, 1.0)
    print(f"  Fused gpu_jackson_benzene.npz | 2026 S0 peak={ver_fields[3][30,0].max():.1f}, S1={ver_fields[3][51,0].max():.1f}, S2={ver_fields[3][52,0].max():.1f} ppb")
    print(f"Phase 1 fusion complete in {time.perf_counter()-t_fus0:.2f}s")

    # Capture sub-model-only fused metrics BEFORE adding valley complement for exact calibration parity table!
    sub_parity_2026 = {
        "fish_creek_no3_max_l1": float(ver_fields[0][30, 0][gmap["LON"] < -110.805].max()),
        "south_park_no3_max_l1": float(ver_fields[0][30, 0][(gmap["LAT"] < 43.46) & (gmap["LAT"] > 43.38) & (gmap["LON"] > -110.82)].max()),
        "south_park_no3_area_gt2_ws_km2": float(((ver_fields[0][30, 3] >= 2.0) & (gmap["LAT"] < 43.46) & (gmap["LAT"] > 43.38) & (gmap["LON"] > -110.82)).sum() * PIXEL_AREA_KM2),
        "south_park_nh3_max_l1": float(ver_fields[2][30, 0].max()),
        "south_park_nh3_area_gt05_km2": float((ver_fields[2][30, 0] >= 0.5).sum() * PIXEL_AREA_KM2),
        "jac_pfas_max_l1_ppt": float(ver_fields[1][30, 0].max()),
        "jac_pfas_area_gt05_km2": float((ver_fields[1][30, 0] >= 0.5).sum() * PIXEL_AREA_KM2),
        "jac_pfas_area_gt4_km2": float((ver_fields[1][30, 0] >= 4.0).sum() * PIXEL_AREA_KM2),
        "jackson_benzene_s0_max_l1_ppb": float(ver_fields[3][30, 0].max()),
        "jackson_benzene_s0_area_gt5_km2": float((ver_fields[3][30, 0] >= 5.0).sum() * PIXEL_AREA_KM2),
        "jackson_benzene_s1_max_l1_ppb": float(ver_fields[3][51, 0].max()),
        "jackson_benzene_s2_max_l1_ppb": float(ver_fields[3][52, 0].max()),
    }

    # -----------------------------------------------------------------------
    # PHASE 2: FRESH VALLEY-WIDE 3D GPU RWPT COMPLEMENT (1985-2036 A & B)
    # -----------------------------------------------------------------------
    print("\n--- Phase 2: Fresh Valley-Wide 3D GPU RWPT Complement (RTX PRO 5000 Blackwell) ---")
    ctx = ValleyGPUFlowContext(device, grid, gmap)
    rwpt_diag: dict[str, Any] = {}

    def in_fc_or_sp(ux: float, uy: float) -> bool:
        in_fc = (fc_bbox_utm[0] <= ux <= fc_bbox_utm[2]) and (fc_bbox_utm[1] <= uy <= fc_bbox_utm[3])
        in_sp = (sp_bbox_utm[0] <= ux <= sp_bbox_utm[2]) and (sp_bbox_utm[1] <= uy <= sp_bbox_utm[3])
        return in_fc or in_sp

    # --- 2.1 NITRATE (cid=0) valley complement (excluding FC & SP sub-models + 6 sewered masks) ---
    no3_ver_sources: list[dict[str, Any]] = []
    # Group unsewered DOM wells outside FC & SP by priority-date cohort (2-yr bins)
    dom_cohorts: dict[tuple[int, int], list[tuple[float, float]]] = {}
    for w in catalog["unsewered_dom_wells"]:
        ux, uy = tr_wgs_utm.transform(w["lon"], w["lat"])
        if not (ctx.x_lo < ux < ctx.x_hi and ctx.y_lo < uy < ctx.y_hi):
            continue
        if in_fc_or_sp(ux, uy):
            continue
        sy = max(1985, min(2026, int(w["year"])))
        sy_bin = (sy // 2) * 2
        ey = int(w["sewer_cutoff_year"]) if w["sewer_cutoff_year"] else 2037
        dom_cohorts.setdefault((sy_bin, ey), []).append((ux, uy))
    for (sy_bin, ey), pts in dom_cohorts.items():
        # ~4.8 kg N/well/yr -> 13.15 g/day per well (concentrated into mg/L = g/m^3!)
        no3_ver_sources.append({
            "xy": np.array(pts, dtype=np.float64),
            "weight": len(pts) * 14.5,  # g/day N
            "start_year": float(sy_bin),
            "end_year": float(ey),
            "scen_b_mult": 0.45,
            "jitter_m": 40.0,
            "mix_m": 8.0,
        })
    # Valley non-geothermal 5F/5D UICs outside FC & SP
    for u in catalog["uics"]:
        if "nitrate" not in u["contaminants"] or u["modeled_in"] != "valley_rwpt" or not u["mf6_active"]:
            continue
        ux, uy = tr_wgs_utm.transform(u["lon"], u["lat"])
        if in_fc_or_sp(ux, uy):
            continue
        w_gday = 2600.0 if u["load_tier"] == "high" else 550.0
        no3_ver_sources.append({
            "xy": np.array([[ux, uy]], dtype=np.float64),
            "weight": w_gday,
            "start_year": float(u["start_year"]),
            "end_year": float(u["end_year"]),
            "scen_b_mult": 0.55,
            "jitter_m": 50.0,
            "mix_m": 10.0,
        })
    # SRMHP MBR WY0095320 & Fish Hatchery WY0000019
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
        })
    # 3 remaining Golf Courses outside Fish Creek sub-model
    for gc in catalog["golf_courses"]:
        if gc["nitrate_modeled_in"] != "valley_rwpt":
            continue
        pts_gc = sample_polygon_utm_cells(gc["coords"], tr_wgs_utm, ctx.xc, ctx.yc, ctx.idomain[0])
        # ~12 kg/ac/yr applied * 0.22 leach -> ~7.2 g/day/ac
        no3_ver_sources.append({
            "xy": pts_gc,
            "weight": float(gc["acres_irrigated"]) * 9.5,
            "start_year": float(max(1985, gc["opened_year"])),
            "end_year": 2037.0,
            "scen_b_mult": 0.50,
            "jitter_m": 45.0,
            "mix_m": 6.0,
        })

    # Nitrate Estimated sources: valley irrig_mask ag/livestock & residential lawns outside FC & SP
    ir_r, ir_c = np.nonzero(ctx.irrig_mask & (ctx.idomain[0] > 0))
    ir_pts_out = [(ctx.xc[c], ctx.yc[r]) for r, c in zip(ir_r, ir_c) if not in_fc_or_sp(ctx.xc[c], ctx.yc[r])]
    no3_est_sources: list[dict[str, Any]] = []
    if ir_pts_out:
        no3_est_sources.append({
            "xy": np.array(ir_pts_out, dtype=np.float64),
            "weight": len(ir_pts_out) * 72.0,  # diffuse ag/livestock + residential lawn leaching (0.2-2.5 mg/L screening)
            "start_year": 1985.0,
            "end_year": 2037.0,
            "scen_b_mult": 0.60,
            "jitter_m": 55.0,
            "mix_m": 6.0,
        })

    c_no3_v, c_no3_e, rwpt_diag["nitrate"] = run_valley_rwpt_species(
        ctx, "nitrate", no3_ver_sources, no3_est_sources,
        n_particles_ver=900_000, n_particles_est=450_000,
        dt_days=10.0, retardation_by_zone=np.ones(10, dtype=np.float32),
        k_decay_day=0.0, ist_beta=0.08, ist_k_im_day=1.0 / 365.0,
        scen_b_ver_mult=0.50, scen_b_est_mult=0.60,
        ws_weights_38=ws_weights_38, conc_cap_ver=35.0, conc_cap_est=3.5, rng_seed=101,
    )
    # Add valley complement to sub-models cleanly (zero-dilution max with sub-model core, sum outside!)
    ver_fields[0] = np.maximum(ver_fields[0], c_no3_v)
    est_fields[0] = c_no3_e

    # --- 2.2 AMMONIA (cid=2) valley complement (outside South Park WWTP) ---
    nh3_ver_sources: list[dict[str, Any]] = []
    for u in catalog["uics"]:
        if "ammonia" not in u["contaminants"] or u["modeled_in"] != "valley_rwpt" or not u["mf6_active"]:
            continue
        ux, uy = tr_wgs_utm.transform(u["lon"], u["lat"])
        if sp_bbox_utm[0] <= ux <= sp_bbox_utm[2] and sp_bbox_utm[1] <= uy <= sp_bbox_utm[3]:
            continue
        nh3_ver_sources.append({
            "xy": np.array([[ux, uy]], dtype=np.float64),
            "weight": 1400.0 if u["load_tier"] == "high" else 320.0,
            "start_year": float(u["start_year"]),
            "end_year": float(u["end_year"]),
            "scen_b_mult": 0.40,
            "jitter_m": 40.0,
            "mix_m": 5.0,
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
            })

    # Estimated ammonia: shallow-WT septic & livestock seepage screening proxy
    sh_dom = []
    for w in catalog["unsewered_dom_wells"]:
        ux, uy = tr_wgs_utm.transform(w["lon"], w["lat"])
        if ctx.x_lo < ux < ctx.x_hi and ctx.y_lo < uy < ctx.y_hi:
            c = int(np.clip(round((ux - ctx.x0) / ctx.dx), 0, ctx.ncol - 1))
            r = int(np.clip(round((ctx.y0 - uy) / ctx.dy), 0, ctx.nrow - 1))
            if ctx.d_vad_ft_2d[r, c] < 14.0 and ctx.idomain[0, r, c] > 0:
                sh_dom.append((ux, uy))
    nh3_est_sources = [{
        "xy": np.array(sh_dom, dtype=np.float64),
        "weight": len(sh_dom) * 85.0,
        "start_year": 1990.0,
        "end_year": 2037.0,
        "scen_b_mult": 0.50,
        "jitter_m": 45.0,
        "mix_m": 4.0,
    }] if sh_dom else []

    r_nh4_z = np.array([2.2, 2.2, 2.2, 2.2, 3.0, 2.5, 2.5, 2.2, 2.2, 2.5], dtype=np.float32)
    c_nh3_v, c_nh3_e, rwpt_diag["ammonia"] = run_valley_rwpt_species(
        ctx, "ammonia", nh3_ver_sources, nh3_est_sources,
        n_particles_ver=350_000, n_particles_est=250_000,
        dt_days=10.0, retardation_by_zone=r_nh4_z,
        k_decay_day=0.025, ist_beta=0.0, ist_k_im_day=0.0,
        scen_b_ver_mult=0.40, scen_b_est_mult=0.50,
        ws_weights_38=ws_weights_38, ammonia_ws_eq_l1=True,
        conc_cap_ver=4.5, conc_cap_est=0.45, rng_seed=102,
    )
    ver_fields[2] = np.maximum(ver_fields[2], c_nh3_v)
    est_fields[2] = c_nh3_e

    # --- 2.3 BENZENE (cid=3) valley complement (all non-Texaco Open + 46 Resolved LUSTs + VRP + Est USTs) ---
    bz_ver_sources: list[dict[str, Any]] = []
    # Note: 1 ppb = 1 ug/L = 1 mg/m^3 -> weight in mg/day gives direct ppb (mg/m^3) upon dividing by v_pore_m3!
    open_lust_strength_mgday = {
        "0-001453": 380_000.0,  # Hoback Market (major active LUST)
        "0-002019": 480_000.0,  # Reynolds Petroleum (major W Broadway LUST)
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
            bm = 0.12  # -88% remediation in Scenario B
        else:
            # Resolved LUST (including Wilson Gas resolved 2024-07-23 -> 2024.56!)
            w_mg = 240_000.0 if aid == "0-001098" else 135_000.0
            if aid == "0-001098":
                ey = 2024.56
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
        })
    # Petroleum VRP sites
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
        })
    # Estimated UST screening plumes (non-LUST open UST facilities, capped strictly 0.5-4.5 ppb!)
    ust_pts = []
    for u in catalog["usts"]:
        if u["open_usts"] > 0 and not u["has_lust_record"] and u["mf6_active"]:
            ux, uy = tr_wgs_utm.transform(u["lon"], u["lat"])
            ust_pts.append((ux, uy))
    bz_est_sources = [{
        "xy": np.array(ust_pts, dtype=np.float64),
        "weight": len(ust_pts) * 9_500.0,
        "start_year": 1990.0,
        "end_year": 2037.0,
        "scen_b_mult": 0.40,
        "jitter_m": 35.0,
        "mix_m": 4.0,
    }] if ust_pts else []

    r_bz_z = np.array([1.6, 1.6, 1.6, 1.6, 2.2, 2.2, 2.2, 1.6, 1.6, 2.2], dtype=np.float32)
    c_bz_v, c_bz_e, rwpt_diag["benzene"] = run_valley_rwpt_species(
        ctx, "benzene", bz_ver_sources, bz_est_sources,
        n_particles_ver=850_000, n_particles_est=300_000,
        dt_days=10.0, retardation_by_zone=r_bz_z,
        k_decay_day=math.log(2.0) / 240.0, ist_beta=0.0, ist_k_im_day=0.0,
        scen_b_ver_mult=0.12, scen_b_est_mult=0.40,
        ws_weights_38=ws_weights_38, conc_cap_ver=450.0, conc_cap_est=4.5, rng_seed=103,
    )
    # Fuse complement into steps 0..50 AND into dewatering steps 51..52 (2026 valley background + S1/S2 downtown!)
    ver_fields[3][:51] = np.maximum(ver_fields[3][:51], c_bz_v)
    ver_fields[3][51] = np.maximum(ver_fields[3][51], c_bz_v[30])
    ver_fields[3][52] = np.maximum(ver_fields[3][52], c_bz_v[30])
    est_fields[3][:51] = c_bz_e
    est_fields[3][51] = c_bz_e[30]
    est_fields[3][52] = c_bz_e[30]

    # --- 2.4 PESTICIDES (cid=4): Walton Ranch VRP + ALL 5 Golf Courses + Est lawns/irrig_mask ---
    pest_ver_sources: list[dict[str, Any]] = []
    # Walton Ranch VRP 58.156 (Open, pesticides)
    for v in catalog["vrps"]:
        if "pesticides" in v["contaminants"] and v["mf6_active"]:
            ux, uy = tr_wgs_utm.transform(v["lon"], v["lat"])
            pest_ver_sources.append({
                "xy": np.array([[ux, uy]], dtype=np.float64),
                "weight": 18_000.0,  # mg/day -> ppb
                "start_year": float(v["start_year"]),
                "end_year": 2037.0,
                "scen_b_mult": 0.25,
                "jitter_m": 65.0,
                "mix_m": 5.0,
            })
    # ALL 5 Golf Courses by exact opening year (explicit fairway polygons!)
    for gc in catalog["golf_courses"]:
        pts_gc = sample_polygon_utm_cells(gc["coords"], tr_wgs_utm, ctx.xc, ctx.yc, ctx.idomain[0])
        pest_ver_sources.append({
            "xy": pts_gc,
            "weight": float(gc["acres_irrigated"]) * 125.0,  # mg/day active turf herbicide leachate
            "start_year": float(max(1985, gc["opened_year"])),
            "end_year": 2037.0,
            "scen_b_mult": 0.50,
            "jitter_m": 45.0,
            "mix_m": 5.0,
        })

    # Estimated Pesticides: valley irrig_mask ag + residential lawns
    ir_all_r, ir_all_c = np.nonzero(ctx.irrig_mask & (ctx.idomain[0] > 0))
    ir_all_xy = np.column_stack([ctx.xc[ir_all_c], ctx.yc[ir_all_r]])
    pest_est_sources = [{
        "xy": ir_all_xy,
        "weight": len(ir_all_xy) * 14.0,
        "start_year": 1985.0,
        "end_year": 2037.0,
        "scen_b_mult": 0.60,
        "jitter_m": 55.0,
        "mix_m": 5.0,
    }]
    r_pest_z = np.full(10, 2.5, dtype=np.float32)
    c_pest_v, c_pest_e, rwpt_diag["pesticides"] = run_valley_rwpt_species(
        ctx, "pesticides", pest_ver_sources, pest_est_sources,
        n_particles_ver=550_000, n_particles_est=350_000,
        dt_days=10.0, retardation_by_zone=r_pest_z,
        k_decay_day=math.log(2.0) / 180.0, ist_beta=0.0, ist_k_im_day=0.0,
        scen_b_ver_mult=0.50, scen_b_est_mult=0.60,
        ws_weights_38=ws_weights_38, conc_cap_ver=25.0, conc_cap_est=0.85, rng_seed=104,
    )
    ver_fields[4] = c_pest_v
    est_fields[4] = c_pest_e

    # --- 2.5 SCREENING-ONLY PFAS PROXY (cid=1 C_est ONLY; C_ver stays strictly JAC AFFF!) ---
    pfas_est_pts = []
    for u in catalog["uics"]:
        if u["subtype"] in ("5D", "5F", "5A", "5K") and u["load_tier"] == "high" and u["mf6_active"]:
            ux, uy = tr_wgs_utm.transform(u["lon"], u["lat"])
            pfas_est_pts.append((ux, uy))
    for wy in catalog["wypdes"]:
        if wy["permit_no"] in ("WY0021458", "WY0095320") and wy["mf6_active"]:
            ux, uy = tr_wgs_utm.transform(wy["lon"], wy["lat"])
            pfas_est_pts.append((ux, uy))
    # Add Town of Jackson fire/industrial screening proxy point (strictly estimated!)
    for lon_p, lat_p in ((-110.793, 43.468), (-110.761, 43.479), (-110.746, 43.374)):
        pfas_est_pts.append(tr_wgs_utm.transform(lon_p, lat_p))

    pfas_est_sources = [{
        "xy": np.array(pfas_est_pts, dtype=np.float64),
        "weight": len(pfas_est_pts) * 4_200.0,  # ug/day -> ppt (ng/L = ug/m^3), capped strictly <= 3.5 ppt!
        "start_year": 1990.0,
        "end_year": 2037.0,
        "scen_b_mult": 0.70,
        "jitter_m": 60.0,
        "mix_m": 6.0,
    }]
    r_pfas_z = np.array([1.4, 1.4, 1.4, 1.4, 1.8, 2.0, 2.0, 1.4, 1.4, 2.0], dtype=np.float32)
    _, c_pfas_e, rwpt_diag["pfas_est_proxy"] = run_valley_rwpt_species(
        ctx, "pfas_est", [], pfas_est_sources,
        n_particles_ver=0, n_particles_est=300_000,
        dt_days=10.0, retardation_by_zone=r_pfas_z,
        k_decay_day=0.0, ist_beta=0.18, ist_k_im_day=1.0 / 730.0,
        scen_b_ver_mult=0.70, scen_b_est_mult=0.70,
        ws_weights_38=ws_weights_38, conc_cap_est=3.5, rng_seed=105,
    )
    # Zero out screening proxy inside the verified JAC AFFF plume core so JAC stays 100% pure
    c_pfas_e[:, :, jac_pfas_core_mask] = 0.0
    est_fields[1] = c_pfas_e

    # --- 2.6 E. COLI (cid=5) shallow-WT GPU RWPT (t1/2=14 d, exp(-d_vad_ft/4.0)) ---
    c_ecoli_v, c_ecoli_e, rwpt_diag["ecoli"] = run_valley_ecoli_gpu(ctx, gmap, catalog, rng_seed=106)
    ver_fields[5] = c_ecoli_v
    est_fields[5] = c_ecoli_e

    # -----------------------------------------------------------------------
    # PHASE 3: LOG10 UINT8 QUANTIZATION & EXACT BINARY EXPORT (VPL1 + 6x VPH1)
    # -----------------------------------------------------------------------
    t_exp0 = time.perf_counter()
    print("\n--- Phase 3: Quantizing & Exporting VPL1 + 6x VPH1 Binary Plumes ---")
    PLUMES_DIR.mkdir(parents=True, exist_ok=True)

    q_init_2026 = np.zeros((6, 4, 2, NY, NX), dtype=np.uint8)
    binary_manifest: dict[str, Any] = {"tier1": None, "tier2": {}}

    for cinfo in CONTAMINANTS:
        cid = cinfo["cid"]
        c_min, c_max = float(cinfo["c_min"]), float(cinfo["c_max"])
        v_arr = ver_fields[cid]
        e_arr = est_fields[cid]
        assert np.isfinite(v_arr).all(), f"Non-finite values in ver_fields[{cinfo['id']}]!"
        assert np.isfinite(e_arr).all(), f"Non-finite values in est_fields[{cinfo['id']}]!"
        ns = v_arr.shape[0]

        # Enforce active mask & non-negative
        q_hist = np.zeros((ns, 4, 2, NY, NX), dtype=np.uint8)
        for s in range(ns):
            for h in range(4):
                cv = v_arr[s, h]
                ct = cv + e_arr[s, h]  # Track 0 = Verified (C_ver), Track 1 = Total Holistic (C_ver + C_est)
                q_hist[s, h, 0] = quantize_log10(cv, c_min, c_max, active)
                q_hist[s, h, 1] = quantize_log10(ct, c_min, c_max, active)

        # Tier 1 snapshot = step 30 (2026 baseline)
        q_init_2026[cid] = q_hist[30]

        out_h = PLUMES_DIR / f"hist_{cinfo['id']}.bin"
        meta_h = write_tier2_vph1(out_h, cinfo, q_hist)
        binary_manifest["tier2"][cinfo["id"]] = meta_h
        print(
            f"  Wrote {out_h.name:20s}: n_steps={meta_h['n_steps']} | "
            f"raw={meta_h['raw_bytes']/1024:.1f} KB | gzip={meta_h['gzip_bytes']/1024:.1f} KB | runs={meta_h['total_runs']:,}"
        )

    meta_t1 = write_tier1_vpl1(OUT_INIT_BIN, gmap, q_init_2026)
    binary_manifest["tier1"] = meta_t1
    print(
        f"  Wrote {OUT_INIT_BIN.name}: raw={meta_t1['raw_bytes']/1024:.1f} KB ({meta_t1['raw_bytes']/1024**2:.3f} MB) | "
        f"gzip={meta_t1['gzip_bytes']/1024:.1f} KB | runs={meta_t1['total_runs']:,}"
    )
    assert meta_t1["raw_bytes"] < 1_500_000, f"Tier 1 raw size {meta_t1['raw_bytes']} exceeds 1.5 MB cap!"
    assert meta_t1["gzip_bytes"] < 550_000, f"Tier 1 gzip size {meta_t1['gzip_bytes']} exceeds 550 KB cap!"
    print(f"Phase 3 export complete in {time.perf_counter()-t_exp0:.2f}s")

    # -----------------------------------------------------------------------
    # PHASE 4: ANNUAL METRICS, WELL SCREENING, WQP VALIDATION & PARITY SUMMARY
    # -----------------------------------------------------------------------
    print("\n--- Phase 4: Computing Annual Metrics, WQP Spearman & Sub-Model Parity ---")

    # Map all 5,847 WSEO wells onto EPSG:3857 pixels for screened well counts
    with open(WELLS_GEOJSON) as f:
        wells_gj = json.load(f)
    w_r38, w_c38, w_yr = [], [], []
    for ft in wells_gj["features"]:
        lon, lat = ft["geometry"]["coordinates"][:2]
        mx, my = tr_wgs_3857.transform(lon, lat)
        c = int(math.floor((mx - X_MIN_3857) / DX))
        r = int(math.floor((Y_MAX_3857 - my) / DY))
        if 0 <= r < NY and 0 <= c < NX and active[r, c]:
            w_r38.append(r)
            w_c38.append(c)
            pd = str(ft["properties"].get("priority_date") or "2000")
            w_yr.append(int(pd[:4]) if len(pd) >= 4 and pd[:4].isdigit() else 2000)
    w_r38_arr = np.array(w_r38, dtype=np.int64)
    w_c38_arr = np.array(w_c38, dtype=np.int64)
    w_yr_arr = np.array(w_yr, dtype=np.int32)

    # Count open vs resolved LUSTs in valley by year (1996..2036)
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
            # Use WS horizon (h=3) for well screening & L1/WS max for impacted area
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

    annual_history = [compute_step_metrics(s, yr) for s, yr in enumerate(HIST_YEARS)]
    annual_scen_a = [compute_step_metrics(31 + i, yr) for i, yr in enumerate(PROJ_YEARS)]
    annual_scen_b = [compute_step_metrics(41 + i, yr) for i, yr in enumerate(PROJ_YEARS)]

    # Dewatering 2026 Benzene summary
    dewater_summary = {}
    for label, slot in (("ambient_0gpm", 30), ("dewater_150gpm", 51), ("dewater_400gpm", 52)):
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
            c = int(math.floor((mx - X_MIN_3857) / DX))
            r = int(math.floor((Y_MAX_3857 - my) / DY))
            if not (0 <= r < NY and 0 <= c < NX and active[r, c]):
                continue
            # Local 3x3 max/mean neighborhood around stream/well station for scale matching
            r0, r1 = max(0, r - 1), min(NY, r + 2)
            c0, c1 = max(0, c - 1), min(NX, c + 2)
            obs_vals.append(float(m["median"]))
            mod_ver_vals.append(float(ver_fields[cid][30, 0, r0:r1, c0:c1].max()) + bg_add)
            mod_hol_vals.append(float((ver_fields[cid][30, 0, r0:r1, c0:c1] + est_fields[cid][30, 0, r0:r1, c0:c1]).max()) + bg_add)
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

    # Sub-Model Calibration Parity Table (citing audited JSONs vs valley max-pool!)
    with open(FC_JSON) as f:
        fc_j = json.load(f)
    with open(SP_JSON) as f:
        sp_j = json.load(f)
    with open(PF_JSON) as f:
        pf_j = json.load(f)
    with open(BZ_JSON) as f:
        bz_j = json.load(f)

    sp_2026 = [r for r in sp_j["quarterly_summary"] if r["year"] == 2026 and r["quarter"] == 4][0]
    pf_2026 = [r for r in pf_j["quarterly_summary"] if r["year"] == 2026 and r["quarter"] == 4][0]
    calibration_parity = {
        "fish_creek_nitrate": {
            "submodel_file": "gpu_fish_creek_n.npz",
            "submodel_2026_l1a_excess_peak_mgL": round(float(fc["conc_l1a_a"][127].max() - 0.14), 3),
            "valley_fused_2026_l1_excess_peak_mgL": round(sub_parity_2026["fish_creek_no3_max_l1"], 3),
            "submodel_2036_ab_fc_added_reduction_pct": fc_j["ab_summary_2036"]["fc_added_reduction_pct"],
            "zero_dilution_verified": abs(sub_parity_2026["fish_creek_no3_max_l1"] - float(fc["conc_l1a_a"][127].max() - 0.14)) < 0.05,
        },
        "south_park_nitrate_ammonia": {
            "submodel_file": "gpu_south_park_n.npz",
            "submodel_2026_no3_l1_peak_mgL": round(float(sp["conc_no3_l1_a"][147].max()), 3),
            "valley_fused_2026_no3_l1_peak_mgL": round(sub_parity_2026["south_park_no3_max_l1"], 3),
            "submodel_2026_no3_ws_area_gt2_km2": sp_2026["no3_gt2_km2_a"],
            "valley_fused_2026_no3_ws_area_gt2_km2": round(sub_parity_2026["south_park_no3_area_gt2_ws_km2"], 3),
            "submodel_2026_nh3_l1_peak_mgL": round(float(sp["conc_nh3_l1_a"][147].max()), 3),
            "valley_fused_2026_nh3_l1_peak_mgL": round(sub_parity_2026["south_park_nh3_max_l1"], 3),
            "submodel_2026_nh3_area_gt05_km2": sp_2026["nh3_gt05_km2_a"],
            "valley_fused_2026_nh3_area_gt05_km2": round(sub_parity_2026["south_park_nh3_area_gt05_km2"], 3),
            "zero_dilution_verified": abs(sub_parity_2026["south_park_no3_max_l1"] - float(sp["conc_no3_l1_a"][147].max())) < 0.05,
        },
        "jac_airport_pfas": {
            "submodel_file": "gpu_pfas_3d.npz",
            "submodel_2026_l1_peak_ppt": round(float(pf["conc_l1_ppt"][191].max()), 2),
            "valley_fused_2026_l1_peak_ppt": round(sub_parity_2026["jac_pfas_max_l1_ppt"], 2),
            "submodel_2026_area_gt05_km2": pf_2026["area_gt05_km2"],
            "valley_fused_2026_l1_area_gt05_km2": round(sub_parity_2026["jac_pfas_area_gt05_km2"], 3),
            "submodel_2026_area_gt4_km2": pf_2026["area_gt4_km2"],
            "valley_fused_2026_l1_area_gt4_km2": round(sub_parity_2026["jac_pfas_area_gt4_km2"], 3),
            "zero_dilution_verified": abs(sub_parity_2026["jac_pfas_max_l1_ppt"] - float(pf["conc_l1_ppt"][191].max())) < 0.1,
        },
        "downtown_jackson_benzene": {
            "submodel_file": "gpu_jackson_benzene.npz",
            "submodel_s0_l1_peak_ppb": round(float(bz_l1_s0.max()), 1),
            "valley_fused_s0_l1_peak_ppb": round(sub_parity_2026["jackson_benzene_s0_max_l1_ppb"], 1),
            "submodel_s0_area_gt5_km2": round(float((bz_l1_s0 >= 5.0).sum() * 0.000625), 4),
            "valley_fused_s0_area_gt5_km2": round(sub_parity_2026["jackson_benzene_s0_area_gt5_km2"], 4),
            "submodel_s1_150gpm_peak_ppb": round(float(bz_l1_s1.max()), 1),
            "valley_fused_s1_150gpm_peak_ppb": round(sub_parity_2026["jackson_benzene_s1_max_l1_ppb"], 1),
            "submodel_s2_400gpm_peak_ppb": round(float(bz_l1_s2.max()), 1),
            "valley_fused_s2_400gpm_peak_ppb": round(sub_parity_2026["jackson_benzene_s2_max_l1_ppb"], 1),
            "zero_dilution_verified": abs(sub_parity_2026["jackson_benzene_s0_max_l1_ppb"] - float(bz_l1_s0.max())) < 0.1,
        },
    }

    # Quantization lookup table with exact q_adv and q_mcl codes
    quant_table = []
    for c in CONTAMINANTS:
        lmin = math.log10(c["c_min"])
        lspan = math.log10(c["c_max"]) - lmin
        q_adv = int(np.clip(round(1.0 + 254.0 * (math.log10(c["c_adv"]) - lmin) / lspan), 1, 255))
        q_mcl = int(np.clip(round(1.0 + 254.0 * (math.log10(c["c_mcl"]) - lmin) / lspan), 1, 255))
        quant_table.append({**c, "q_adv": q_adv, "q_mcl": q_mcl})

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model_id": "valley_30yr_holistic_gpu_v1",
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
        "rwpt_diagnostics": rwpt_diag,
        "calibration_parity": calibration_parity,
        "wqp_validation": wqp_validation,
        "dewatering_2026_benzene": dewater_summary,
        "harvest_qa": catalog["harvest_qa"],
        "annual_history_1996_2026": annual_history,
        "annual_scenario_a_2027_2036": annual_scen_a,
        "annual_scenario_b_2027_2036": annual_scen_b,
    }

    with open(OUT_SUMMARY_JSON, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n=== ALL DONE in {summary['total_runtime_seconds']:.2f}s ===")
    print(f"  Summary written: {OUT_SUMMARY_JSON} ({OUT_SUMMARY_JSON.stat().st_size:,} B)")
    print("  2026 Snapshot Summary (Verified vs Holistic):")
    s2026 = annual_history[-1]["contaminants"]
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
