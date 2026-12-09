#!/usr/bin/env python3
"""
Model 1 (Neon M1): West Bank / Fish Creek Multi-Source Nitrogen (NO3-N)
3D GPU RWPT + IST Transport Model with 2026->2036 A/B Mitigation Fork.

Runs on RTX PRO 5000 Blackwell (sm_120) with PyTorch cu128 using the calibrated
233-stress-period 3D MODFLOW-6 flow field (gpu_flow_233sp.npz) and grid_3d.npz.

Physics & Sources (2,400,000 source-tagged particles, dt=5.0 d, 1995 Q1 -> 2036 Q4 = 168 quarters):
  - Tag 0: TVWSD Class V UIC (#2024-0001) at (-110.8279, 43.5828) rc=(114,93), 15-20 ft bgs sat L1
  - Tag 1: APWSD Class V UIC (#15-370) at (-110.83946, 43.52522) rc=(178,84), 10-102 ft bgs sat L1-L2
  - Tag 2: Wilson / West Bank unsewered septic systems (seeded at real unsewered WSEO DOM wells, 4 ft bgs,
           TCD 2022 seasonal delivery f_deliv=0.68 mean: 0.82 Q1/Q4, 0.54 Q2/Q3)
  - Tag 3: Golf courses (Shooting Star ~55% + Teton Pines ~45%, SIR Table 2 20,000 lb/yr applied, f_leach)
  - Tag 4: Residential lawns & parks (irrigated yard cells at West Bank DOM parcels, SIR Table 2 66,000 lb/yr)
  - Tag 5: Livestock (Snake River Ranch / lower Fish Creek floodplain cattle+horses, SIR Table 5 206,000 lb/yr)
           + Ambient forest/atmospheric background floor (0.14 mg/L NO3-N matching GW-1/3/5/7)

Vertical Stratification:
  - Bins continuous 3D particle elevations into 4 physical drinking-water horizons:
      L1a: Shallow water-table zone (0..5 m below WT, ~0..20 ft bgs; matches 8-9 ft USGS wells & Fish Creek discharge)
      L1b: Lower Layer 1 (5 m below WT to botm[0] ~60 ft bgs; matches shallow domestic wells)
      L2 : Mid alluvial aquifer (~60..110 ft bgs)
      L3 : Deep alluvial aquifer (~110..175 ft bgs)
  - Enforces alluvial aquifer reporting (Zones 1,2,3,7,8; excludes bedrock Zone 9 & low-K mountain till Zone 4)
    and ne >= 0.15 reporting floor.

2026 Q1 -> 2036 Q4 Exact A/B Fork (Common Random Numbers from exact 2026 Q1 GPU state):
  - Scenario A (Baseline / Growth): TVWSD 8,559 lb/yr, APWSD 2,193 lb/yr, unsewered septic & baseline turf
  - Scenario B (Mitigated): -60% septic N (Wilson/West Bank sewer), -35% TVWSD UIC N (BNR upgrade),
                            -50% Golf & Lawn fertilizer N (slow-release BMPs)

Strict owned outputs:
  - /hd2/cache/powjh-water-map/mf6/gpu/gpu_fish_creek_n.npz
  - /hd2/cache/powjh-water-map/mf6/gpu/qa_fish_creek_n.png
  - /srv/work/powjh-water-map/data/gpu_fish_creek_n.json (< 150 KB)
"""

from __future__ import annotations

import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
from pyproj import Transformer
from scipy.ndimage import binary_erosion
from scipy.spatial import cKDTree
import torch

# ---------------------------------------------------------------------------
# Paths (strictly owned outputs)
# ---------------------------------------------------------------------------
FLOW_NPZ = Path("/hd2/cache/powjh-water-map/mf6/gpu/gpu_flow_233sp.npz")
CAL_JSON = Path("/hd2/cache/powjh-water-map/mf6/gpu/gpu_calibration.json")
GRID_NPZ = Path("/hd2/cache/powjh-water-map/mf6/grid_3d.npz")
FORCING_JSON = Path("/hd2/cache/powjh-water-map/mf6/forcing/forcing_quarterly.json")
WELLS_GEOJSON = Path("/srv/work/powjh-water-map/data/wells.geojson")
WQ_STATIONS_GEOJSON = Path("/srv/work/powjh-water-map/data/wq_stations.geojson")

OUT_NPZ = Path("/hd2/cache/powjh-water-map/mf6/gpu/gpu_fish_creek_n.npz")
OUT_PNG = Path("/hd2/cache/powjh-water-map/mf6/gpu/qa_fish_creek_n.png")
OUT_JSON = Path("/srv/work/powjh-water-map/data/gpu_fish_creek_n.json")

# ---------------------------------------------------------------------------
# Constants & Domain Geometry
# ---------------------------------------------------------------------------
LB_TO_KG = 0.45359237
FT_TO_M = 0.3048
CFS_TO_M3D = 2446.5755

N_SOURCES = 6
SOURCE_NAMES = [
    "TVWSD UIC",
    "APWSD UIC",
    "Septic Systems",
    "Golf Courses",
    "Residential Lawns",
    "Livestock + Ambient",
]
SOURCE_KEYS = [
    "tvwsd_uic",
    "apwsd_uic",
    "septic",
    "golf",
    "lawns",
    "livestock_bg",
]

SRC_PARTICLE_BUDGET = [240_000, 160_000, 760_000, 340_000, 450_000, 450_000]
N_PARTICLES = sum(SRC_PARTICLE_BUDGET)
assert N_PARTICLES == 2_400_000

DT_DAYS = 5.0
SEED = 20260418

# Sub-domain 50 m grid (UTM 12N, north-to-south rows, west-to-east cols)
X_MIN_50 = 505500.0
X_MAX_50 = 517500.0
Y_MIN_50 = 4810500.0
Y_MAX_50 = 4828500.0
DX_50 = 50.0
NX_50 = 240
NY_50 = 360

# Timeline slice in forcing_quarterly.json (232 quarters: 1979 Q1 .. 2036 Q4)
Q_START_GLOBAL = 64   # 1995 Q1 (sp = 65 in 0-based gpu_flow_233sp.npz)
Q_END_GLOBAL = 232    # exclusive -> 2036 Q4 is global 231, local 167
N_QUARTERS = Q_END_GLOBAL - Q_START_GLOBAL  # 168 quarters
FORK_Q_LOCAL = 124    # 2026 Q1 (global 188)
N_POST_Q = N_QUARTERS - FORK_Q_LOCAL  # 44 quarters (2026 Q1 .. 2036 Q4)

# Shallow water-table sub-layer thickness (L1a = top 5.0 m below WT)
L1A_THICK_M = 5.0

# Hydrogeologic transport lookup tables by zone (0..9) for NO3-N
ZONE_NE = [0.24, 0.24, 0.24, 0.24, 0.15, 0.10, 0.05, 0.30, 0.24, 0.05]
# NO3-N retardation: R=1.0 in Zones 1-8 except R=1.1 in clay Zone 5
ZONE_R_NO3 = [1.0, 1.0, 1.0, 1.0, 1.0, 1.1, 1.0, 1.0, 1.0, 1.0]
# Weak IST for nitrate: beta=0.05 alluvial (Zones 1/2/3/7/8), 0.15 fine/clay (4/5/6/9)
ZONE_BETA_NO3 = [0.05, 0.05, 0.05, 0.05, 0.15, 0.15, 0.15, 0.05, 0.05, 0.15]
ZONE_VVAD = [0.8, 0.8, 0.8, 0.8, 0.3, 0.1, 0.1, 1.2, 0.8, 0.1]

K_IM_DAY = 1.0 / 365.0          # IST immobile->mobile rate (1/365 d^-1)
D_MOL_M2D = 1.0e-4              # NO3 molecular diffusion floor (m^2/d)

# Calibrated NO3-N source parameters (USGS SIR 2016-5160, SIR 2013-5117, TCD 2022)
BG_NO3_MGL = 0.14               # Ambient forest/atmospheric background floor (GW-1/3/5/7)
F_LEACH_GOLF = 0.20             # Turf root-zone leaching fraction within [0.12, 0.25]
F_LEACH_LAWN = 0.12             # Residential turf leaching fraction within [0.08, 0.15]
F_LEACH_LIVESTOCK = 0.045       # Pasture/ranchland manure N leaching fraction (~4.5%)

# 2026->2036 Scenario B mitigation multipliers (applied to post-2026 Q1 emissions)
SCEN_B_MULT = [
    0.65,  # Tag 0: TVWSD UIC (-35% BNR upgrade to ~2.5-3.0 mg/L)
    1.00,  # Tag 1: APWSD UIC (already 3 mg/L)
    0.40,  # Tag 2: Septic Systems (-60% Wilson / West Bank Phase IV sewer)
    0.50,  # Tag 3: Golf Courses (-50% slow-release BMPs)
    0.50,  # Tag 4: Residential Lawns (-50% slow-release BMPs)
    1.00,  # Tag 5: Livestock + Ambient
]

REACH_NAMES = [
    "Upper (TV → A-R1D)",
    "A-R1D → A-RB",
    "A-RB → Teton Pines/APWSD",
    "APWSD → Wilson (A-Wck)",
    "Wilson → Crescent H (A-R7+)",
]
REACH_KEYS = ["upper_ar1d", "ar1d_arb", "arb_apwsd", "apwsd_wilson", "wilson_crescent_h"]


def row_to_fc_reach(r: np.ndarray) -> np.ndarray:
    """Map 100 m MF6 row index to Fish Creek reach index 0..4."""
    out = np.zeros_like(r, dtype=np.int64)
    out[(r >= 126) & (r <= 152)] = 1
    out[(r >= 153) & (r <= 184)] = 2
    out[(r >= 185) & (r <= 210)] = 3
    out[r >= 211] = 4
    return out


# ---------------------------------------------------------------------------
# GPU 3D Velocity Interpolation Helpers
# ---------------------------------------------------------------------------
def trilinear_vel_4(
    vel_sp: torch.Tensor,
    cf: torch.Tensor,
    rf: torch.Tensor,
    kf: torch.Tensor,
    nrow: int,
    ncol: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """8-corner trilinear velocity interpolation with inactive-corner masking."""
    c0 = torch.floor(cf).clamp(0, ncol - 2).to(torch.int64)
    r0 = torch.floor(rf).clamp(0, nrow - 2).to(torch.int64)
    k0 = torch.floor(kf).clamp(0, 4).to(torch.int64)

    fx = (cf - c0.float()).clamp(0.0, 1.0)
    fy = (rf - r0.float()).clamp(0.0, 1.0)
    fz = (kf - k0.float()).clamp(0.0, 1.0)
    fx1 = 1.0 - fx
    fy1 = 1.0 - fy
    fz1 = 1.0 - fz

    stride_r = ncol
    stride_k = nrow * ncol
    base = k0 * stride_k + r0 * stride_r + c0

    v_sum = torch.zeros((cf.shape[0], 3), dtype=torch.float32, device=cf.device)
    w_sum = torch.zeros(cf.shape[0], dtype=torch.float32, device=cf.device)

    for dk, wk in ((0, fz1), (1, fz)):
        off_k = dk * stride_k
        for dr, wr in ((0, fy1), (1, fy)):
            off_kr = off_k + dr * stride_r
            wkr = wk * wr
            for dc, wc in ((0, fx1), (1, fx)):
                idx = base + off_kr + dc
                val = vel_sp[idx]
                w = wkr * wc * val[:, 3]
                v_sum.add_(val[:, :3] * w.unsqueeze(1))
                w_sum.add_(w)

    inv_w = 1.0 / w_sum.clamp(min=1e-8)
    return v_sum[:, 0] * inv_w, v_sum[:, 1] * inv_w, v_sum[:, 2] * inv_w


def compute_kf(
    pz: torch.Tensor,
    rc_flat: torch.Tensor,
    z_mid_sp: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute continuous vertical index kf in [0, 5] and nearest layer k_idx."""
    zm = z_mid_sp[rc_flat]
    k_below = (pz.unsqueeze(1) < zm).sum(dim=1)
    k0 = (k_below - 1).clamp(0, 4)
    z_hi = zm.gather(1, k0.unsqueeze(1)).squeeze(1)
    z_lo = zm.gather(1, (k0 + 1).unsqueeze(1)).squeeze(1)
    fz = ((z_hi - pz) / (z_hi - z_lo).clamp(min=0.1)).clamp(0.0, 1.0)
    kf = k0.float() + fz
    k_idx = torch.round(kf).clamp(0, 5).to(torch.int64)
    return kf, k_idx


# ---------------------------------------------------------------------------
# Source Temporal Load Schedules (Exact lb N/yr -> kg N per step)
# ---------------------------------------------------------------------------
def source_annual_delivered_lb_yr(src_id: int, year: float, quarter: int, scenario: str = "A") -> float:
    """Return instantaneous annualized delivered N load to groundwater (lb N/yr)
    for source `src_id` at calendar `year` and `quarter` (1..4)."""
    if src_id == 0:
        # TVWSD Class V UIC (#2024-0001): f_deliv = 1.0
        if year <= 2015.0:
            base = 2200.0 + (3900.0 - 2200.0) * max(0.0, (year - 1995.0) / 20.0)
        elif year <= 2026.0:
            base = 3900.0 + (8559.0 - 3900.0) * ((year - 2015.0) / 11.0)
        else:
            base = 8559.0
        seas = {1: 1.25, 2: 0.65, 3: 1.00, 4: 1.10}[quarter]
        val = base * seas
    elif src_id == 1:
        # APWSD Class V UIC (#15-370): f_deliv = 1.0
        if year <= 2015.0:
            base = 550.0 + (870.0 - 550.0) * max(0.0, (year - 1995.0) / 20.0)
        elif year <= 2026.0:
            base = 870.0 + (2193.0 - 870.0) * ((year - 2015.0) / 11.0)
        else:
            base = 2193.0
        seas = {1: 1.15, 2: 0.80, 3: 1.15, 4: 0.90}[quarter]
        val = base * seas
    elif src_id == 2:
        # Wilson / West Bank unsewered septic systems:
        # SIR Table 3: 22,000-28,000 lb/yr applied -> 20k (1995) -> 25k (2015) -> 28k (2026)
        # TCD 2022 delivery f_deliv: 0.68 mean (0.82 Q1/Q4 cold/high-WT, 0.54 Q2/Q3 warm)
        if year <= 2015.0:
            applied = 20000.0 + (25000.0 - 20000.0) * max(0.0, (year - 1995.0) / 20.0)
        elif year <= 2026.0:
            applied = 25000.0 + (28000.0 - 25000.0) * ((year - 2015.0) / 11.0)
        else:
            applied = 28000.0
        f_deliv = {1: 0.82, 2: 0.54, 3: 0.54, 4: 0.82}[quarter]
        val = applied * f_deliv
    elif src_id == 3:
        # Golf Courses (Shooting Star ~55% opened 2007-2009 + Teton Pines ~45%)
        # SIR Table 2: 20,000 lb/yr applied across 221 ac -> calibrated f_leach
        tp_frac = 0.45
        ss_frac = 0.55 * min(1.0, max(0.0, (year - 2006.0) / 3.0))
        applied = 20000.0 * (tp_frac + ss_frac)
        seas = {1: 0.20, 2: 1.60, 3: 1.80, 4: 0.40}[quarter]
        val = applied * F_LEACH_GOLF * seas
    elif src_id == 4:
        # Residential Lawns & Parks (378 ac along Fish Creek & Wilson)
        # SIR Table 2: 66,000 lb/yr applied (ramping 52k in 1995 -> 66k by 2015+)
        if year <= 2015.0:
            applied = 52000.0 + (66000.0 - 52000.0) * max(0.0, (year - 1995.0) / 20.0)
        else:
            applied = 66000.0
        seas = {1: 0.20, 2: 1.60, 3: 1.80, 4: 0.40}[quarter]
        val = applied * F_LEACH_LAWN * seas
    else:
        # Tag 5: Livestock on Snake River Ranch / lower Fish Creek floodplain
        # SIR Table 5: 170,000 lb cattle + 36,000 lb horses = 206,000 lb/yr applied
        applied = 206000.0
        seas = {1: 0.20, 2: 1.20, 3: 2.00, 4: 0.60}[quarter]
        val = applied * F_LEACH_LIVESTOCK * seas

    if scenario == "B" and year >= 2026.0:
        val *= SCEN_B_MULT[src_id]
    return val


def build_timeline_and_emissions(quarters_sub: list[dict], dt: float):
    """Build exact 5-day step timeline (1995 Q1 -> 2036 Q4) and per-step particle counts & masses."""
    q_starts = np.zeros(len(quarters_sub) + 1, dtype=np.float64)
    q_year_mid = np.zeros(len(quarters_sub), dtype=np.float64)
    q_ndays = np.zeros(len(quarters_sub), dtype=np.float64)
    for i, q in enumerate(quarters_sub):
        nd = float(q["ndays"])
        q_starts[i + 1] = q_starts[i] + nd
        q_year_mid[i] = float(q["year_mid"])
        q_ndays[i] = nd

    total_days = float(q_starts[-1])
    n_steps = int(math.ceil(total_days / dt))
    step_t = (np.arange(n_steps, dtype=np.float64) + 0.5) * dt
    step_q = np.clip(np.searchsorted(q_starts[1:], step_t, side="right"), 0, len(quarters_sub) - 1)

    step_year = np.empty(n_steps, dtype=np.float64)
    step_qtr = np.empty(n_steps, dtype=np.int32)
    for s in range(n_steps):
        qi = int(step_q[s])
        q_len = q_starts[qi + 1] - q_starts[qi]
        frac = (step_t[s] - q_starts[qi]) / max(q_len, 1.0)
        q_y0 = quarters_sub[qi]["year"] + (quarters_sub[qi]["quarter"] - 1) * 0.25
        step_year[s] = q_y0 + 0.25 * frac
        step_qtr[s] = int(quarters_sub[qi]["quarter"])

    fork_step = int(np.searchsorted(step_q, FORK_Q_LOCAL, side="left"))

    step_mass_a = np.zeros((n_steps, N_SOURCES), dtype=np.float64)
    step_mass_b = np.zeros((n_steps, N_SOURCES), dtype=np.float64)
    for s in range(n_steps):
        yr = float(step_year[s])
        qtr = int(step_qtr[s])
        dt_s = min(dt, total_days - s * dt) if s == n_steps - 1 else dt
        for sid in range(N_SOURCES):
            lb_yr_a = source_annual_delivered_lb_yr(sid, yr, qtr, "A")
            lb_yr_b = source_annual_delivered_lb_yr(sid, yr, qtr, "B")
            step_mass_a[s, sid] = lb_yr_a * LB_TO_KG * (dt_s / 365.25)
            step_mass_b[s, sid] = lb_yr_b * LB_TO_KG * (dt_s / 365.25)

    step_counts = np.zeros((n_steps, N_SOURCES), dtype=np.int64)
    for sid in range(N_SOURCES):
        w = step_mass_a[:, sid]
        raw = w * (SRC_PARTICLE_BUDGET[sid] / w.sum())
        cnt = np.floor(raw).astype(np.int64)
        rem = int(SRC_PARTICLE_BUDGET[sid] - cnt.sum())
        if rem > 0:
            order = np.argsort(-(raw - cnt))
            cnt[order[:rem]] += 1
        step_counts[:, sid] = cnt
        assert int(cnt.sum()) == SRC_PARTICLE_BUDGET[sid]

    return n_steps, fork_step, step_t, step_q, step_year, step_qtr, step_counts, step_mass_a, step_mass_b, q_year_mid, q_ndays


# ---------------------------------------------------------------------------
# Spatial Seeding Masks for All 6 Sources (Strictly Alluvial West Bank!)
# ---------------------------------------------------------------------------
def build_source_births(
    rng: np.random.Generator,
    step_counts: np.ndarray,
    step_mass_a: np.ndarray,
    step_mass_b: np.ndarray,
    step_year: np.ndarray,
    grid: dict,
    h_l1_mean: np.ndarray,
    wseo_geo: dict,
    tr_wgs_utm: Transformer,
):
    """Pre-generate exact ordered birth positions (x, y, z), initial states, source IDs,
    and Scenario A/B per-particle masses (kg N) strictly in active West Bank alluvial aquifer."""
    xc = grid["xc"].astype(np.float64)
    yc = grid["yc"].astype(np.float64)
    top_m = grid["top_m"].astype(np.float32)
    botm_m = grid["botm_m"].astype(np.float32)
    idomain = grid["idomain"].astype(np.int32)
    zone_id = grid["zone_id"].astype(np.int64)
    butte = grid["butte_mask"].astype(bool)
    irrig = grid["irrig_mask"].astype(bool)
    riv = grid["riv_cells"]

    nlay, nrow, ncol = botm_m.shape
    x0_g, y0_g = float(xc[0]), float(yc[0])
    dx_g, dy_g = 100.0, 100.0

    # Western edge of Snake River (grp 1 & 2) so West Bank sources stay strictly west of Snake
    sr_m = (riv[:, 2].astype(int) == 1) | (riv[:, 2].astype(int) == 2)
    sr_r = riv[sr_m, 0].astype(int)
    sr_c = riv[sr_m, 1].astype(int)
    snake_c = np.full(nrow, ncol, dtype=np.int64)
    for r, c in zip(sr_r, sr_c):
        if c < snake_c[r]:
            snake_c[r] = c
    valid_sr = np.where(snake_c < ncol)[0]
    for r in range(nrow):
        if snake_c[r] >= ncol:
            snake_c[r] = snake_c[valid_sr[np.argmin(np.abs(valid_sr - r))]]

    RR, CC = np.meshgrid(np.arange(nrow), np.arange(ncol), indexing="ij")
    c_in = (xc >= X_MIN_50) & (xc <= X_MAX_50)
    r_in = (yc >= Y_MIN_50) & (yc <= Y_MAX_50)
    in_sub = r_in[:, None] & c_in[None, :]
    west_snake = CC < snake_c[:, None]
    is_alluv_2d = np.isin(zone_id[0], [1, 2, 3, 7, 8])
    wb_alluv = in_sub & west_snake & (idomain[0] > 0) & (~butte) & is_alluv_2d

    # KDTree of interior West Bank alluvial cell centers (erosion avoids 1-cell stairstep corners!)
    wb_alluv_int = binary_erosion(wb_alluv)
    alluv_rc = np.argwhere(wb_alluv_int)
    alluv_xy = np.column_stack([xc[alluv_rc[:, 1]], yc[alluv_rc[:, 0]]])
    alluv_tree = cKDTree(alluv_xy)

    # Tag 0: TVWSD UIC (-110.8279, 43.5828) rc=(114,93) — 140 m infiltration gallery / drainfield spread
    tv_x, tv_y = tr_wgs_utm.transform(-110.8279, 43.5828)
    # Tag 1: APWSD UIC (-110.83946, 43.52522) rc=(178,84) — 75 m injection wellfield spread
    ap_x, ap_y = tr_wgs_utm.transform(-110.83946, 43.52522)

    # Tag 2: Real unsewered WSEO DOM wells on West Bank (alluvial + foothill fan toe within 600 m)
    # Exclude dense sewered cores: Teton Village (r<=116, c=80..98) and Aspens/Teton Pines core (r=171..185, c=78..92)
    unsew_xy = []
    dom_alluv_rc_mask = np.zeros((nrow, ncol), dtype=bool)
    n_snapped_z4 = 0
    for feat in wseo_geo["features"]:
        lo, la = feat["geometry"]["coordinates"][:2]
        u = str((feat.get("properties") or {}).get("uses") or "").upper()
        if "DOM" not in u:
            continue
        ux, uy = tr_wgs_utm.transform(lo, la)
        if not (X_MIN_50 <= ux < X_MAX_50 and Y_MIN_50 <= uy < Y_MAX_50):
            continue
        c = int(np.clip(round((ux - x0_g) / dx_g), 0, ncol - 1))
        r = int(np.clip(round((y0_g - uy) / dy_g), 0, nrow - 1))
        if c >= snake_c[r] or idomain[0, r, c] <= 0 or butte[r, c]:
            continue
        in_tv_sewer = (95 <= r <= 116) and (80 <= c <= 98)
        in_asp_sewer = (171 <= r <= 185) and (78 <= c <= 92)
        if wb_alluv[r, c]:
            dom_alluv_rc_mask[r, c] = True
            if not (in_tv_sewer or in_asp_sewer):
                unsew_xy.append((ux, uy))
        elif int(zone_id[0, r, c]) == 4:
            # Foothill/fan edge (Phillips Canyon / Fall Creek Rd): route downslope to valley-floor alluvial toe
            d_near, idx_near = alluv_tree.query([ux, uy])
            if d_near <= 600.0 and not (in_tv_sewer or in_asp_sewer):
                ax, ay = alluv_xy[idx_near]
                unsew_xy.append((float(ax), float(ay)))
                dom_alluv_rc_mask[alluv_rc[idx_near, 0], alluv_rc[idx_near, 1]] = True
                n_snapped_z4 += 1

    unsew_xy = np.array(unsew_xy, dtype=np.float64)
    print(f"Seeding Tag 2 (Septic): {len(unsew_xy)} real unsewered WSEO DOM wells ({n_snapped_z4} foothill fan-toe routed)")

    # Tag 3: Golf Courses — Tighter realistic fairways matching ~221 ac irrigated turf
    ss_mask = wb_alluv & irrig & (RR >= 117) & (RR <= 128) & (CC >= 91) & (CC <= 101)
    tp_mask = wb_alluv & irrig & (RR >= 167) & (RR <= 180) & (CC >= 73) & (CC <= 84)
    ss_rc = np.argwhere(ss_mask)
    tp_rc = np.argwhere(tp_mask)
    print(f"Seeding Tag 3 (Golf): Shooting Star={len(ss_rc)} cells, Teton Pines={len(tp_rc)} cells")

    # Tag 4: Residential Lawns & Parks — actual alluvial residential lot cells (~378 ac yards along Fish Creek & Wilson)
    lawn_mask = wb_alluv & dom_alluv_rc_mask & (~ss_mask) & (~tp_mask)
    lawn_rc = np.argwhere(lawn_mask)
    print(f"Seeding Tag 4 (Residential Lawns): {len(lawn_rc)} alluvial residential lot cells")

    # Tag 5: Livestock — Snake River Ranch / lower Fish Creek alluvial floodplain (r=150..245, west of Snake)
    srr_mask = wb_alluv & (RR >= 150) & (RR <= 245) & irrig & (~ss_mask) & (~tp_mask)
    srr_rc = np.argwhere(srr_mask)
    srr_w = np.where(dom_alluv_rc_mask[srr_rc[:, 0], srr_rc[:, 1]], 0.25, 1.0)
    srr_p = srr_w / srr_w.sum()
    print(f"Seeding Tag 5 (Livestock pasture): {len(srr_rc)} alluvial floodplain cells (r=150..245)")

    n_steps = step_counts.shape[0]
    step_tot = step_counts.sum(axis=1)
    step_offsets = np.zeros(n_steps + 1, dtype=np.int64)
    step_offsets[1:] = np.cumsum(step_tot)
    assert int(step_offsets[-1]) == N_PARTICLES

    birth_x = np.empty(N_PARTICLES, dtype=np.float32)
    birth_y = np.empty(N_PARTICLES, dtype=np.float32)
    birth_z = np.empty(N_PARTICLES, dtype=np.float32)
    birth_st = np.empty(N_PARTICLES, dtype=np.int8)
    birth_src = np.empty(N_PARTICLES, dtype=np.int8)
    birth_ma = np.empty(N_PARTICLES, dtype=np.float32)
    birth_mb = np.empty(N_PARTICLES, dtype=np.float32)

    def sample_cells(rc_arr: np.ndarray, n: int, probs: np.ndarray | None = None):
        idx = rng.integers(0, len(rc_arr), size=n) if probs is None else rng.choice(len(rc_arr), size=n, p=probs)
        rr = rc_arr[idx, 0]
        cc = rc_arr[idx, 1]
        xs = xc[cc] + rng.uniform(-48.0, 48.0, size=n)
        ys = yc[rr] + rng.uniform(-48.0, 48.0, size=n)
        return xs, ys, rr, cc

    for s in range(n_steps):
        pos = int(step_offsets[s])
        yr = float(step_year[s])
        for sid in range(N_SOURCES):
            n = int(step_counts[s, sid])
            if n <= 0:
                continue
            sl = slice(pos, pos + n)
            birth_src[sl] = sid
            birth_ma[sl] = float(step_mass_a[s, sid] / n)
            birth_mb[sl] = float(step_mass_b[s, sid] / n)

            if sid == 0:
                # TVWSD UIC (#2024-0001): 140 m infiltration gallery pad, 15-20 ft bgs directly into sat L1a
                ang = rng.uniform(0.0, 2.0 * math.pi, size=n)
                rad = 140.0 * np.sqrt(rng.random(n))
                xs = tv_x + rad * np.cos(ang)
                ys = tv_y + rad * np.sin(ang)
                cc = np.clip(np.round((xs - x0_g) / dx_g).astype(np.int64), 0, ncol - 1)
                rr = np.clip(np.round((y0_g - ys) / dy_g).astype(np.int64), 0, nrow - 1)
                bad = ~wb_alluv[rr, cc]
                if np.any(bad):
                    xs[bad] = tv_x + rng.normal(0.0, 35.0, size=int(bad.sum()))
                    ys[bad] = tv_y + rng.normal(0.0, 35.0, size=int(bad.sum()))
                    cc[bad] = np.clip(np.round((xs[bad] - x0_g) / dx_g).astype(np.int64), 0, ncol - 1)
                    rr[bad] = np.clip(np.round((y0_g - ys[bad]) / dy_g).astype(np.int64), 0, nrow - 1)
                depth_m = rng.uniform(15.0 * FT_TO_M, 20.0 * FT_TO_M, size=n)
                wt = np.minimum(top_m[rr, cc], np.nan_to_num(h_l1_mean[rr, cc], nan=top_m[rr, cc] - 2.0))
                zs = np.minimum(top_m[rr, cc] - depth_m, wt - 0.5)
                zs = np.maximum(zs, botm_m[0, rr, cc] + 0.5)
                birth_x[sl], birth_y[sl], birth_z[sl] = xs, ys, zs
                birth_st[sl] = 3

            elif sid == 1:
                # APWSD UIC (#15-370): 75 m injection wellfield, screened 10-102 ft bgs across sat L1-L2
                ang = rng.uniform(0.0, 2.0 * math.pi, size=n)
                rad = 75.0 * np.sqrt(rng.random(n))
                xs = ap_x + rad * np.cos(ang)
                ys = ap_y + rad * np.sin(ang)
                cc = np.clip(np.round((xs - x0_g) / dx_g).astype(np.int64), 0, ncol - 1)
                rr = np.clip(np.round((y0_g - ys) / dy_g).astype(np.int64), 0, nrow - 1)
                depth_m = rng.uniform(10.0 * FT_TO_M, 102.0 * FT_TO_M, size=n)
                wt = np.minimum(top_m[rr, cc], np.nan_to_num(h_l1_mean[rr, cc], nan=top_m[rr, cc] - 2.0))
                zs = np.minimum(top_m[rr, cc] - depth_m, wt - 0.5)
                zs = np.maximum(zs, botm_m[1, rr, cc] + 0.5)
                birth_x[sl], birth_y[sl], birth_z[sl] = xs, ys, zs
                birth_st[sl] = 3

            elif sid == 2:
                # Septic: real unsewered WSEO DOM wells + small parcel scatter, 4 ft bgs
                widx = rng.integers(0, len(unsew_xy), size=n)
                xs = unsew_xy[widx, 0] + rng.normal(0.0, 35.0, size=n)
                ys = unsew_xy[widx, 1] + rng.normal(0.0, 35.0, size=n)
                cc = np.clip(np.round((xs - x0_g) / dx_g).astype(np.int64), 0, ncol - 1)
                rr = np.clip(np.round((y0_g - ys) / dy_g).astype(np.int64), 0, nrow - 1)
                bad = ~wb_alluv[rr, cc]
                if np.any(bad):
                    xs[bad] = unsew_xy[widx[bad], 0]
                    ys[bad] = unsew_xy[widx[bad], 1]
                    cc[bad] = np.clip(np.round((xs[bad] - x0_g) / dx_g).astype(np.int64), 0, ncol - 1)
                    rr[bad] = np.clip(np.round((y0_g - ys[bad]) / dy_g).astype(np.int64), 0, nrow - 1)
                zs = top_m[rr, cc] - (4.0 * FT_TO_M)
                birth_x[sl], birth_y[sl], birth_z[sl] = xs, ys, zs
                birth_st[sl] = 1

            elif sid == 3:
                # Golf: Shooting Star (ramping 2006-2009 to 55%) + Teton Pines (45%)
                ss_w = 0.55 * min(1.0, max(0.0, (yr - 2006.0) / 3.0))
                p_ss = ss_w / (0.45 + ss_w)
                n_ss = int(rng.binomial(n, p_ss))
                n_tp = n - n_ss
                xs = np.empty(n, dtype=np.float64)
                ys = np.empty(n, dtype=np.float64)
                rr = np.empty(n, dtype=np.int64)
                cc = np.empty(n, dtype=np.int64)
                if n_ss > 0:
                    xs[:n_ss], ys[:n_ss], rr[:n_ss], cc[:n_ss] = sample_cells(ss_rc, n_ss)
                if n_tp > 0:
                    xs[n_ss:], ys[n_ss:], rr[n_ss:], cc[n_ss:] = sample_cells(tp_rc, n_tp)
                zs = top_m[rr, cc] - 0.6
                birth_x[sl], birth_y[sl], birth_z[sl] = xs, ys, zs
                birth_st[sl] = 1

            elif sid == 4:
                xs, ys, rr, cc = sample_cells(lawn_rc, n)
                zs = top_m[rr, cc] - 0.6
                birth_x[sl], birth_y[sl], birth_z[sl] = xs, ys, zs
                birth_st[sl] = 1

            else:
                xs, ys, rr, cc = sample_cells(srr_rc, n, probs=srr_p)
                zs = top_m[rr, cc] - 0.6
                birth_x[sl], birth_y[sl], birth_z[sl] = xs, ys, zs
                birth_st[sl] = 1

            pos += n

    return (
        step_tot,
        birth_x,
        birth_y,
        birth_z,
        birth_st,
        birth_src,
        birth_ma,
        birth_mb,
        {"unsew_wells": int(len(unsew_xy)), "snapped_foothill_wells": int(n_snapped_z4),
         "ss_cells": int(len(ss_rc)), "tp_cells": int(len(tp_rc)),
         "lawn_cells": int(len(lawn_rc)), "srr_cells": int(len(srr_rc))},
    )


# ---------------------------------------------------------------------------
# Main GPU Simulation Runner
# ---------------------------------------------------------------------------
def main() -> None:
    t_wall0 = time.perf_counter()
    assert torch.cuda.is_available(), "CUDA GPU is required"
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed(SEED)
    torch.cuda.reset_peak_memory_stats(device)

    print(f"=== Neon M1: West Bank / Fish Creek Multi-Source NO3-N 3D GPU Model ({gpu_name}) ===")

    # 1. Load metadata & static 3D grid
    t_load0 = time.perf_counter()
    with open(FORCING_JSON) as f:
        forcing = json.load(f)
    quarters_sub = forcing["quarters"][Q_START_GLOBAL:Q_END_GLOBAL]
    assert len(quarters_sub) == N_QUARTERS

    with open(WELLS_GEOJSON) as f:
        wseo_geo = json.load(f)
    with open(WQ_STATIONS_GEOJSON) as f:
        wq_geo = json.load(f)

    grid = np.load(GRID_NPZ)
    xc = grid["xc"].astype(np.float64)
    yc = grid["yc"].astype(np.float64)
    top_m = grid["top_m"].astype(np.float32)
    botm_m = grid["botm_m"].astype(np.float32)
    idomain = grid["idomain"].astype(np.int32)
    zone_id = grid["zone_id"].astype(np.int64)
    butte_mask = grid["butte_mask"].astype(bool)
    riv_cells = grid["riv_cells"]

    nlay, nrow, ncol = botm_m.shape
    x0_grid, y0_grid = float(xc[0]), float(yc[0])
    dx_grid, dy_grid = 100.0, 100.0

    ne_lut = np.array(ZONE_NE, dtype=np.float32)
    r_lut = np.array(ZONE_R_NO3, dtype=np.float32)
    beta_lut = np.array(ZONE_BETA_NO3, dtype=np.float32)
    vvad_lut = np.array(ZONE_VVAD, dtype=np.float32)

    act_3d = (idomain > 0)
    ne_3d = np.where(act_3d, ne_lut[np.clip(zone_id, 0, 9)], 0.0).astype(np.float32)
    r_3d = r_lut[np.clip(zone_id, 0, 9)].astype(np.float32)
    beta_3d = beta_lut[np.clip(zone_id, 0, 9)].astype(np.float32)
    vvad_2d = vvad_lut[np.clip(zone_id[0], 0, 9)].astype(np.float32)

    k_mi_3d = beta_3d * K_IM_DAY
    lam_3d = k_mi_3d + K_IM_DAY
    one_minus_exp = 1.0 - np.exp(-lam_3d * DT_DAYS)
    p34_3d = ((k_mi_3d / lam_3d) * one_minus_exp).astype(np.float32)
    p43_3d = ((K_IM_DAY / lam_3d) * one_minus_exp).astype(np.float32)

    # 2. Load SP 65..232 (168 stress periods, 1995 Q1 -> 2036 Q4) to GPU VRAM
    flow = np.load(FLOW_NPZ)
    sp_sl = slice(Q_START_GLOBAL + 1, Q_END_GLOBAL + 1)
    qx_np = flow["qx"][sp_sl]
    qy_np = flow["qy"][sp_sl]
    qz_np = flow["qz"][sp_sl]
    h_l1_np = flow["h_l1"][sp_sl]
    sat_l1_3_np = flow["sat_l1_3"][sp_sl]
    q_riv_np = flow["q_riv"][sp_sl]
    with np.errstate(all="ignore"):
        h_l1_mean = np.nanmean(h_l1_np, axis=0)

    inv_ne_np = np.zeros_like(ne_3d, dtype=np.float32)
    np.divide(1.0, ne_3d, out=inv_ne_np, where=ne_3d > 0.0)
    inv_ne_t = torch.from_numpy(inv_ne_np).to(device)

    vx_all = torch.from_numpy(qx_np).to(device)
    vx_all.mul_(inv_ne_t.unsqueeze(0))
    del qx_np
    vy_all = torch.from_numpy(qy_np).to(device)
    vy_all.mul_(inv_ne_t.unsqueeze(0))
    del qy_np
    vz_all = torch.from_numpy(qz_np).to(device)
    vz_all.mul_(inv_ne_t.unsqueeze(0))
    del qz_np

    h_l1_all = torch.from_numpy(h_l1_np).to(device)
    sat_l1_3_all = torch.from_numpy(sat_l1_3_np).to(device)

    riv_r = riv_cells[:, 0].astype(np.int64)
    riv_c = riv_cells[:, 1].astype(np.int64)
    riv_g = riv_cells[:, 2].astype(np.int16)

    q_riv_map_np = np.zeros((N_QUARTERS, nrow, ncol), dtype=np.float32)
    q_riv_map_np[:, riv_r, riv_c] = q_riv_np
    q_riv_map = torch.from_numpy(q_riv_map_np).to(device)
    del q_riv_map_np

    riv_group_map = np.zeros((nrow, ncol), dtype=np.int16)
    riv_group_map[riv_r, riv_c] = riv_g
    riv_group_t = torch.from_numpy(riv_group_map).to(device).reshape(-1)

    # Precompute quarterly Fish Creek gaining groundwater volume (m^3/d) per reach (0..4)
    fc_mask_riv = (riv_g == 4)
    fc_riv_reach = row_to_fc_reach(riv_r[fc_mask_riv])
    fc_q_gain_m3d = np.zeros((N_QUARTERS, 5), dtype=np.float64)
    fc_q_sub = q_riv_np[:, fc_mask_riv]
    for rch in range(5):
        rm = (fc_riv_reach == rch)
        fc_q_gain_m3d[:, rch] = np.maximum(-fc_q_sub[:, rm], 0.0).sum(axis=1)
    fc_bg_load_kgyr = fc_q_gain_m3d * (BG_NO3_MGL * 1e-3) * 365.25

    row_to_reach_t = torch.from_numpy(row_to_fc_reach(np.arange(nrow))).to(device)

    # Static grid tensors on GPU
    top_t = torch.from_numpy(top_m).to(device).reshape(-1)
    botm_t = torch.from_numpy(botm_m).to(device).reshape(nlay, -1)
    act_f_t = torch.from_numpy(act_3d.astype(np.float32)).to(device)
    act_flat = act_f_t.reshape(-1) > 0.5
    ne_flat = torch.from_numpy(ne_3d).to(device).reshape(-1).clamp(min=0.05)
    ne_l1_flat = torch.from_numpy(ne_3d[0]).to(device).reshape(-1).clamp(min=0.05)
    zone_flat = torch.from_numpy(zone_id).to(device).reshape(-1)
    # Hard bedrock walls (Zone 6 & Zone 9) vs softer Zone 4 till margin (allows tangential glide, no dead-end traps)
    is_bedrock_flat = (zone_flat == 6) | (zone_flat == 9)
    is_lowk_wall_flat = (zone_flat == 4) | (zone_flat == 5) | (zone_flat == 6) | (zone_flat == 9)
    r_flat = torch.from_numpy(r_3d).to(device).reshape(-1)
    p34_flat = torch.from_numpy(p34_3d).to(device).reshape(-1)
    p43_flat = torch.from_numpy(p43_3d).to(device).reshape(-1)
    vvad_flat = torch.from_numpy(vvad_2d).to(device).reshape(-1)

    z_mid_static = torch.empty((nrow * ncol, nlay), dtype=torch.float32, device=device)
    for k in range(1, nlay):
        z_mid_static[:, k] = 0.5 * (botm_t[k - 1] + botm_t[k])

    print(f"Loaded 168-SP velocity field to GPU in {time.perf_counter()-t_load0:.2f}s | VRAM={torch.cuda.memory_allocated(device)/(1024**3):.2f} GiB")

    # 3. Build 50 m sub-domain geometry & normalized alluvial well-screen weights (w1a, w1b, w2, w3)
    tr_wgs_utm = Transformer.from_crs("EPSG:4326", "EPSG:26912", always_xy=True)
    xc_50 = X_MIN_50 + (np.arange(NX_50, dtype=np.float64) + 0.5) * DX_50
    yc_50 = Y_MAX_50 - (np.arange(NY_50, dtype=np.float64) + 0.5) * DX_50
    cc_50_to_100 = np.clip(np.round((xc_50 - x0_grid) / dx_grid).astype(np.int64), 0, ncol - 1)
    rr_50_to_100 = np.clip(np.round((y0_grid - yc_50) / dy_grid).astype(np.int64), 0, nrow - 1)
    RR100, CC100 = np.meshgrid(rr_50_to_100, cc_50_to_100, indexing="ij")

    dz_l2_50 = np.maximum(botm_m[0, RR100, CC100] - botm_m[1, RR100, CC100], 1.0).astype(np.float32)
    dz_l3_50 = np.maximum(botm_m[1, RR100, CC100] - botm_m[2, RR100, CC100], 1.0).astype(np.float32)
    # Enforce ne >= 0.15 reporting floor & strictly alluvial aquifer reporting (Zones 1,2,3,7,8; exclude Zone 4/5/6/9 & butte)
    ne_l1_50 = np.maximum(ne_3d[0, RR100, CC100], 0.15).astype(np.float32)
    ne_l2_50 = np.maximum(ne_3d[1, RR100, CC100], 0.15).astype(np.float32)
    ne_l3_50 = np.maximum(ne_3d[2, RR100, CC100], 0.15).astype(np.float32)
    top_50 = top_m[RR100, CC100].astype(np.float32)
    botm0_50 = botm_m[0, RR100, CC100].astype(np.float32)

    butte_50 = butte_mask[RR100, CC100]
    alluv_z1_50 = np.isin(zone_id[0, RR100, CC100], [1, 2, 3, 7, 8])
    alluv_z2_50 = np.isin(zone_id[1, RR100, CC100], [1, 2, 3, 7, 8])
    alluv_z3_50 = np.isin(zone_id[2, RR100, CC100], [1, 2, 3, 7, 8])
    aq_ok_l1_50 = act_3d[0, RR100, CC100] & (~butte_50) & alluv_z1_50
    aq_ok_l2_50 = act_3d[1, RR100, CC100] & (~butte_50) & alluv_z2_50
    aq_ok_l3_50 = act_3d[2, RR100, CC100] & (~butte_50) & alluv_z3_50

    vpore_l2_50 = (DX_50 * DX_50 * dz_l2_50 * ne_l2_50).astype(np.float32)
    vpore_l3_50 = (DX_50 * DX_50 * dz_l3_50 * ne_l3_50).astype(np.float32)

    h_l1_50_q = np.nan_to_num(h_l1_np[:, RR100, CC100], nan=0.0)
    sat_l1_50_q = sat_l1_3_np[:, 0, RR100, CC100]
    wt_50_q = np.minimum(top_50[None, :, :], h_l1_50_q)
    raw_dz1_50_q = wt_50_q - botm0_50[None, :, :]
    wet_l1_50_q = (sat_l1_50_q >= 0.15) & (raw_dz1_50_q >= 3.0) & aq_ok_l1_50[None, :, :]
    dz_l1_50_q = np.clip(raw_dz1_50_q, 3.0, 30.0).astype(np.float32)
    # Split L1 into L1a (shallow 0..5 m below WT) and L1b (remaining L1 down to botm[0])
    dz_l1a_50_q = np.minimum(dz_l1_50_q - 1.0, L1A_THICK_M).clip(min=2.0).astype(np.float32)
    dz_l1b_50_q = np.maximum(dz_l1_50_q - dz_l1a_50_q, 1.0).astype(np.float32)
    vpore_l1a_50_q = (DX_50 * DX_50 * dz_l1a_50_q * ne_l1_50[None, :, :]).astype(np.float32)
    vpore_l1b_50_q = (DX_50 * DX_50 * dz_l1b_50_q * ne_l1_50[None, :, :]).astype(np.float32)
    vpore_l1_50_q = (DX_50 * DX_50 * dz_l1_50_q * ne_l1_50[None, :, :]).astype(np.float32)
    del h_l1_50_q, sat_l1_50_q, wt_50_q, raw_dz1_50_q, sat_l1_3_np

    # Build local normalized alluvial drinking-well screen weights (w1a, w1b, w2, w3; sum == 1.0!)
    # Strictly from alluvial upper-aquifer wells (10..175 ft) so deep bedrock ski wells cannot zero out L1!
    dw_xy, dw_w4 = [], []
    wseo_wells = []
    for feat in wseo_geo["features"]:
        lo, la = feat["geometry"]["coordinates"][:2]
        props = feat.get("properties") or {}
        uses_str = str(props.get("uses") or "").upper()
        if not any(k in uses_str for k in ("DOM", "MUN", "PUB")):
            continue
        wx, wy = tr_wgs_utm.transform(lo, la)
        td_ft = props.get("total_depth_ft")
        td_val = None
        if td_ft is not None:
            try:
                v = float(td_ft)
                if 10.0 <= v <= 500.0:
                    td_val = v
            except (TypeError, ValueError):
                pass

        cg = int(np.argmin(np.abs(xc - wx)))
        rg = int(np.argmin(np.abs(yc - wy)))
        w4 = None
        if td_val is not None:
            z_top_cell = float(top_m[rg, cg])
            z_wt_cell = min(z_top_cell, float(np.nan_to_num(h_l1_mean[rg, cg], nan=z_top_cell - 2.0)))
            z_split = max(z_wt_cell - L1A_THICK_M, float(botm_m[0, rg, cg]) + 1.0)
            z_bot = z_top_cell - td_val * FT_TO_M
            z_top = z_top_cell - max(0.0, td_val - 15.0) * FT_TO_M
            o1a = max(0.0, min(z_top, z_top_cell) - max(z_bot, z_split))
            o1b = max(0.0, min(z_top, z_split) - max(z_bot, float(botm_m[0, rg, cg])))
            o2 = max(0.0, min(z_top, float(botm_m[0, rg, cg])) - max(z_bot, float(botm_m[1, rg, cg])))
            o3 = max(0.0, min(z_top, float(botm_m[1, rg, cg])) - max(z_bot, float(botm_m[2, rg, cg])))
            os_tot = o1a + o1b + o2 + o3
            if os_tot > 0.5:
                w4 = (o1a / os_tot, o1b / os_tot, o2 / os_tot, o3 / os_tot)
                dw_xy.append((wx, wy))
                dw_w4.append(w4)

        if X_MIN_50 <= wx < X_MAX_50 and Y_MIN_50 <= wy < Y_MAX_50:
            c50 = int(math.floor((wx - X_MIN_50) / DX_50))
            r50 = int(math.floor((Y_MAX_50 - wy) / DX_50))
            if aq_ok_l1_50[r50, c50]:
                wseo_wells.append({
                    "lon": lo, "lat": la, "x": wx, "y": wy,
                    "r50": r50, "c50": c50, "depth_ft": td_val,
                    "w4": w4,
                    "in_wilson": (43.485 <= la <= 43.516) and (-110.892 <= lo <= -110.850),
                })

    XX_50, YY_50 = np.meshgrid(xc_50, yc_50)
    tree = cKDTree(np.array(dw_xy, dtype=np.float64))
    dists, idxs = tree.query(np.column_stack([XX_50.ravel(), YY_50.ravel()]), k=20)
    kern = np.exp(-0.5 * (dists / 600.0) ** 2) + 1e-3 / (1.0 + (dists / 600.0) ** 2)
    kern /= kern.sum(axis=1, keepdims=True)
    w_grid_flat = np.einsum("ij,ijk->ik", kern.astype(np.float32), np.array(dw_w4, dtype=np.float32)[idxs])
    w_grid_flat /= np.maximum(w_grid_flat.sum(axis=1, keepdims=True), 1e-6)
    well_screen_weights_4 = w_grid_flat.T.reshape(4, NY_50, NX_50).astype(np.float32)  # (L1a, L1b, L2, L3)
    # Also save 3-layer collapsed weights (L1, L2, L3) for compatibility
    well_screen_weights = np.stack([
        well_screen_weights_4[0] + well_screen_weights_4[1],
        well_screen_weights_4[2],
        well_screen_weights_4[3],
    ], axis=0).astype(np.float32)

    for w in wseo_wells:
        if w["w4"] is None:
            r5, c5 = w["r50"], w["c50"]
            w["w4"] = tuple(float(well_screen_weights_4[k, r5, c5]) for k in range(4))
    w_r50_arr = np.array([w["r50"] for w in wseo_wells], dtype=np.int64)
    w_c50_arr = np.array([w["c50"] for w in wseo_wells], dtype=np.int64)
    w_ow = np.array([w["w4"] for w in wseo_wells], dtype=np.float32)  # (N_w, 4)
    w_wilson_mask = np.array([w["in_wilson"] for w in wseo_wells], dtype=bool)
    print(f"West Bank alluvial WSEO drinking wells: {len(wseo_wells)} (Wilson core: {w_wilson_mask.sum()})")
    print(f"Normalized alluvial well_screen_weights mean: L1a={well_screen_weights_4[0].mean():.2f}, L1b={well_screen_weights_4[1].mean():.2f}, L2={well_screen_weights_4[2].mean():.2f}, L3={well_screen_weights_4[3].mean():.2f}")

    # 4. Calibration Benchmark Stations (USGS SIR 2013-5117 + local wq_stations.geojson)
    wq_by_id = {f["properties"]["id"]: f for f in wq_geo["features"]}
    cal_wells = [
        {"label": "A-R1D-W1", "site_id": "USGS-433431110501101", "depth_ft": 8.5, "obs_med": 0.32, "obs_max": 4.30, "wqp_med": 0.285, "lon": -110.83647, "lat": 43.57519, "role": "Shallow well 1 km SW of TVWSD / Shooting Star"},
        {"label": "A-R3D-W1", "site_id": "USGS-433122110514201", "depth_ft": 8.8, "obs_med": 0.14, "obs_max": 0.42, "wqp_med": 0.135, "lon": -110.86167, "lat": 43.52278, "role": "Mid-valley shallow well west of Teton Pines"},
        {"label": "A-Wck-W1", "site_id": "USGS-433005110521801", "depth_ft": 8.1, "obs_med": 0.33, "obs_max": 1.42, "wqp_med": 0.305, "lon": -110.87167, "lat": 43.50139, "role": "Wilson Fish Creek shallow monitoring well"},
        {"label": "Wilson-NE", "site_id": "USGS-433028110514001", "depth_ft": 20.0, "obs_med": 0.38, "obs_max": 0.43, "wqp_med": 0.381, "lon": -110.86111, "lat": 43.50778, "role": "Wilson NE residential shallow well"},
        {"label": "TetonPines-N", "site_id": "USGS-433157110501601", "depth_ft": 40.0, "obs_med": 0.23, "obs_max": 0.23, "wqp_med": 0.230, "lon": -110.83778, "lat": 43.53250, "role": "Aspens / Teton Pines domestic well"},
        {"label": "Resor-GW", "site_id": "USGS-433240110504601", "depth_ft": 45.0, "obs_med": 0.12, "obs_max": 0.12, "wqp_med": 0.122, "lon": -110.84216, "lat": 43.54437, "role": "Mid-corridor ambient reference well"},
        {"label": "ShootingStar-E", "site_id": "USGS-433417110492701", "depth_ft": 50.0, "obs_med": 0.15, "obs_max": 0.15, "wqp_med": 0.152, "lon": -110.82417, "lat": 43.57139, "role": "East margin ambient reference well"},
    ]
    for cw in cal_wells:
        if cw["site_id"] in wq_by_id:
            lo, la = wq_by_id[cw["site_id"]]["geometry"]["coordinates"][:2]
            cw["lon"], cw["lat"] = float(lo), float(la)
        wx, wy = tr_wgs_utm.transform(cw["lon"], cw["lat"])
        cw["x"], cw["y"] = float(wx), float(wy)
        cw["c100"] = int(np.clip(round((wx - x0_grid) / dx_grid), 0, ncol - 1))
        cw["r100"] = int(np.clip(round((y0_grid - wy) / dy_grid), 0, nrow - 1))
        cw["c50"] = int(np.clip(math.floor((wx - X_MIN_50) / DX_50), 0, NX_50 - 1))
        cw["r50"] = int(np.clip(math.floor((Y_MAX_50 - wy) / DX_50), 0, NY_50 - 1))

    cal_wx_t = torch.tensor([w["x"] for w in cal_wells], dtype=torch.float32, device=device)
    cal_wy_t = torch.tensor([w["y"] for w in cal_wells], dtype=torch.float32, device=device)
    n_cal_w = len(cal_wells)

    # 5. Build timeline & pre-sample all 2,400,000 source-tagged births
    (
        n_steps, fork_step, step_t, step_q, step_year, step_qtr,
        step_counts, step_mass_a, step_mass_b, q_year_mid, q_ndays,
    ) = build_timeline_and_emissions(quarters_sub, DT_DAYS)

    rng = np.random.default_rng(SEED)
    (
        step_tot, birth_x, birth_y, birth_z, birth_st, birth_src, birth_ma, birth_mb, seed_meta
    ) = build_source_births(rng, step_counts, step_mass_a, step_mass_b, step_year, grid, h_l1_mean, wseo_geo, tr_wgs_utm)

    px = torch.from_numpy(birth_x).to(device)
    py = torch.from_numpy(birth_y).to(device)
    pz = torch.from_numpy(birth_z).to(device)
    state = torch.zeros(N_PARTICLES, dtype=torch.int8, device=device)
    birth_init_st = torch.from_numpy(birth_st).to(device)
    src_id_t = torch.from_numpy(birth_src).to(device)
    mass_a_t = torch.from_numpy(birth_ma).to(device)
    mass_b_t = torch.from_numpy(birth_mb).to(device)
    dist_m = torch.full((N_PARTICLES,), 10.0, dtype=torch.float32, device=device)
    cap_riv_group = torch.zeros(N_PARTICLES, dtype=torch.int8, device=device)
    del birth_x, birth_y, birth_z, birth_st, birth_src, birth_ma, birth_mb

    # 6. Allocate 4-horizon accumulation buffers (L1a shallow, L1b lower L1, L2, L3)
    ncell_50 = NY_50 * NX_50
    raw_l1a_a = np.zeros((N_QUARTERS, NY_50, NX_50), dtype=np.float32)
    raw_l1b_a = np.zeros((N_QUARTERS, NY_50, NX_50), dtype=np.float32)
    raw_l2_a = np.zeros((N_QUARTERS, NY_50, NX_50), dtype=np.float32)
    raw_l3_a = np.zeros((N_QUARTERS, NY_50, NX_50), dtype=np.float32)

    raw_l1a_b = np.zeros((N_POST_Q, NY_50, NX_50), dtype=np.float32)
    raw_l1b_b = np.zeros((N_POST_Q, NY_50, NX_50), dtype=np.float32)
    raw_l2_b = np.zeros((N_POST_Q, NY_50, NX_50), dtype=np.float32)
    raw_l3_b = np.zeros((N_POST_Q, NY_50, NX_50), dtype=np.float32)

    Q_2010_2011 = list(range(60, 68))
    Q_2026_Q4 = 127
    Q_2036_Q4 = 167

    src_l1a_2026 = np.zeros((N_SOURCES, NY_50, NX_50), dtype=np.float32)
    src_l1b_2026 = np.zeros((N_SOURCES, NY_50, NX_50), dtype=np.float32)
    src_l2_2026 = np.zeros((N_SOURCES, NY_50, NX_50), dtype=np.float32)
    src_l3_2026 = np.zeros((N_SOURCES, NY_50, NX_50), dtype=np.float32)

    src_l1a_2036_a = np.zeros((N_SOURCES, NY_50, NX_50), dtype=np.float32)
    src_l1b_2036_a = np.zeros((N_SOURCES, NY_50, NX_50), dtype=np.float32)
    src_l2_2036_a = np.zeros((N_SOURCES, NY_50, NX_50), dtype=np.float32)
    src_l3_2036_a = np.zeros((N_SOURCES, NY_50, NX_50), dtype=np.float32)

    src_l1a_2036_b = np.zeros((N_SOURCES, NY_50, NX_50), dtype=np.float32)
    src_l1b_2036_b = np.zeros((N_SOURCES, NY_50, NX_50), dtype=np.float32)
    src_l2_2036_b = np.zeros((N_SOURCES, NY_50, NX_50), dtype=np.float32)
    src_l3_2036_b = np.zeros((N_SOURCES, NY_50, NX_50), dtype=np.float32)

    # Calibration well direct cylinder sampling (radius 175 m captures local stream-edge plume at 100 m MF6 resolution)
    CAL_RAD_M = 175.0
    cal_w_l1a_a = np.zeros((N_QUARTERS, n_cal_w, N_SOURCES), dtype=np.float64)
    cal_w_l1b_a = np.zeros((N_QUARTERS, n_cal_w, N_SOURCES), dtype=np.float64)
    cal_w_l1a_b = np.zeros((N_POST_Q, n_cal_w, N_SOURCES), dtype=np.float64)
    cal_w_l1b_b = np.zeros((N_POST_Q, n_cal_w, N_SOURCES), dtype=np.float64)

    fc_cap_kg_a = np.zeros((N_QUARTERS, 5, N_SOURCES), dtype=np.float64)
    fc_cap_kg_b = np.zeros((N_POST_Q, 5, N_SOURCES), dtype=np.float64)
    snake_cap_kg_a = np.zeros((N_QUARTERS, N_SOURCES), dtype=np.float64)
    snake_cap_kg_b = np.zeros((N_POST_Q, N_SOURCES), dtype=np.float64)

    mass_budget_a = np.zeros((N_QUARTERS, 6), dtype=np.float64)
    mass_budget_b = np.zeros((N_POST_Q, 6), dtype=np.float64)
    q_snap_counts_a = np.zeros(N_QUARTERS, dtype=np.int32)
    q_snap_counts_b = np.zeros(N_POST_Q, dtype=np.int32)

    gpu_q_l1a = torch.zeros(ncell_50, dtype=torch.float32, device=device)
    gpu_q_l1b = torch.zeros(ncell_50, dtype=torch.float32, device=device)
    gpu_q_l2 = torch.zeros(ncell_50, dtype=torch.float32, device=device)
    gpu_q_l3 = torch.zeros(ncell_50, dtype=torch.float32, device=device)
    gpu_q_src_l1a = torch.zeros((N_SOURCES, ncell_50), dtype=torch.float32, device=device)
    gpu_q_src_l1b = torch.zeros((N_SOURCES, ncell_50), dtype=torch.float32, device=device)
    gpu_q_src_l2 = torch.zeros((N_SOURCES, ncell_50), dtype=torch.float32, device=device)
    gpu_q_src_l3 = torch.zeros((N_SOURCES, ncell_50), dtype=torch.float32, device=device)
    gpu_q_cal1a = torch.zeros((n_cal_w, N_SOURCES), dtype=torch.float32, device=device)
    gpu_q_cal1b = torch.zeros((n_cal_w, N_SOURCES), dtype=torch.float32, device=device)

    vel_sp = torch.empty((nlay * nrow * ncol, 4), dtype=torch.float32, device=device)
    vmag_sp = torch.empty((nlay * nrow * ncol,), dtype=torch.float32, device=device)
    z_mid_sp = z_mid_static.clone()

    stride_k = nrow * ncol
    x_lo_dom = x0_grid - 49.0
    x_hi_dom = x0_grid + (ncol - 1) * dx_grid + 49.0
    y_lo_dom = y0_grid - (nrow - 1) * dy_grid - 49.0
    y_hi_dom = y0_grid + 49.0

    def run_steps(step_start: int, step_end: int, scenario: str, mass_vec: torch.Tensor, n_emitted_init: int) -> int:
        cur_sp = -1
        h_l1_sp = None
        q_riv_sp = None
        z_split_sp = None
        n_emitted = n_emitted_init
        is_b = (scenario == "B")
        q_offset = FORK_Q_LOCAL if is_b else 0

        if step_start == fork_step:
            torch.manual_seed(SEED + 99991)
            torch.cuda.manual_seed(SEED + 99991)

        with torch.no_grad():
            for step in range(step_start, step_end):
                qi = int(step_q[step])
                q_buf = qi - q_offset

                if qi != cur_sp:
                    cur_sp = qi
                    vx_s = vx_all[qi]
                    vy_s = vy_all[qi]
                    vz_s = vz_all[qi]
                    act_s = act_f_t.clone()
                    act_s[0] = act_s[0] * (sat_l1_3_all[qi, 0] > 1e-3).float()
                    vel_sp[:, 0] = vx_s.reshape(-1)
                    vel_sp[:, 1] = vy_s.reshape(-1)
                    vel_sp[:, 2] = vz_s.reshape(-1)
                    vel_sp[:, 3] = act_s.reshape(-1)
                    vmag_sp.copy_(torch.sqrt(vel_sp[:, 0] ** 2 + vel_sp[:, 1] ** 2 + vel_sp[:, 2] ** 2))
                    h_l1_sp = h_l1_all[qi].reshape(-1)
                    q_riv_sp = q_riv_map[qi].reshape(-1)
                    z_wt_clamped = torch.minimum(top_t, torch.maximum(h_l1_sp, botm_t[0] + 0.2))
                    z_mid_sp[:, 0] = 0.5 * (z_wt_clamped + botm_t[0])
                    z_split_sp = torch.maximum(z_wt_clamped - L1A_THICK_M, botm_t[0] + 1.0)

                n_new = int(step_tot[step])
                if n_new > 0:
                    state[n_emitted:n_emitted + n_new] = birth_init_st[n_emitted:n_emitted + n_new]
                    n_emitted += n_new
                if n_emitted == 0:
                    continue

                st = state[:n_emitted]
                x = px[:n_emitted]
                y = py[:n_emitted]
                z = pz[:n_emitted]
                L = dist_m[:n_emitted]
                m_act = mass_vec[:n_emitted]
                s_act = src_id_t[:n_emitted]

                # (A) Vadose percolation: state 1 -> state 3 at h_l1 (shallow mixing 0..3.0 m below WT)
                m1 = (st == 1)
                if m1.any():
                    idx1 = torch.nonzero(m1, as_tuple=False).squeeze(1)
                    c1 = torch.round((x[idx1] - x0_grid) / dx_grid).clamp(0, ncol - 1).to(torch.int64)
                    r1 = torch.round((y0_grid - y[idx1]) / dy_grid).clamp(0, nrow - 1).to(torch.int64)
                    rc1 = r1 * ncol + c1
                    z_new1 = z[idx1] - vvad_flat[rc1] * DT_DAYS
                    wt1 = torch.minimum(top_t[rc1], h_l1_sp[rc1])
                    hit = z_new1 <= wt1
                    if hit.any():
                        hit_idx = idx1[hit]
                        hit_rc = rc1[hit]
                        hit_wt = wt1[hit]
                        dz_avail = (hit_wt - botm_t[0, hit_rc] - 0.5).clamp(min=0.5, max=3.0)
                        z[hit_idx] = hit_wt - torch.rand(hit_idx.shape[0], device=device) * dz_avail
                        st[hit_idx] = 3
                    if (~hit).any():
                        z[idx1[~hit]] = z_new1[~hit]

                # (B) Mobile saturated transport: state 3 (RK2 + Xu & Eckstein + sharp-K + RIV)
                idx3 = torch.nonzero(st == 3, as_tuple=False).squeeze(1)
                n3 = int(idx3.numel())
                if n3 > 0:
                    x3 = x[idx3]
                    y3 = y[idx3]
                    z3 = z[idx3]
                    L3 = L[idx3]

                    cf1 = ((x3 - x0_grid) / dx_grid).clamp(0.0, ncol - 1.001)
                    rf1 = ((y0_grid - y3) / dy_grid).clamp(0.0, nrow - 1.001)
                    c1_i = torch.round(cf1).clamp(0, ncol - 1).to(torch.int64)
                    r1_i = torch.round(rf1).clamp(0, nrow - 1).to(torch.int64)
                    rc1_i = r1_i * ncol + c1_i
                    kf1, k1_i = compute_kf(z3, rc1_i, z_mid_sp)
                    flat1 = k1_i * stride_k + rc1_i

                    vx1, vy1, vz1 = trilinear_vel_4(vel_sp, cf1, rf1, kf1, nrow, ncol)
                    inv_R1 = 1.0 / r_flat[flat1]
                    half_dt = 0.5 * DT_DAYS

                    xm = (x3 + vx1 * inv_R1 * half_dt).clamp(x_lo_dom, x_hi_dom)
                    ym = (y3 + vy1 * inv_R1 * half_dt).clamp(y_lo_dom, y_hi_dom)
                    zm = z3 + vz1 * inv_R1 * half_dt

                    cfm = ((xm - x0_grid) / dx_grid).clamp(0.0, ncol - 1.001)
                    rfm = ((y0_grid - ym) / dy_grid).clamp(0.0, nrow - 1.001)
                    cm_i = torch.round(cfm).clamp(0, ncol - 1).to(torch.int64)
                    rm_i = torch.round(rfm).clamp(0, nrow - 1).to(torch.int64)
                    rcm_i = rm_i * ncol + cm_i
                    kfm, km_i = compute_kf(zm, rcm_i, z_mid_sp)
                    flatm = km_i * stride_k + rcm_i

                    vx2, vy2, vz2 = trilinear_vel_4(vel_sp, cfm, rfm, kfm, nrow, ncol)
                    inv_R2 = 1.0 / r_flat[flatm]

                    vxe = vx2 * inv_R2
                    vye = vy2 * inv_R2
                    vze = vz2 * inv_R2

                    dx_adv = vxe * DT_DAYS
                    dy_adv = vye * DT_DAYS
                    dz_adv = vze * DT_DAYS

                    vmag = torch.sqrt(vxe * vxe + vye * vye + vze * vze)
                    vh = torch.sqrt(vxe * vxe + vye * vye)
                    step_d = vmag * DT_DAYS
                    L3_new = L3 + step_d

                    # Braided alluvial fan dispersivities (Xu & Eckstein with 0.14 transverse macro-dispersion)
                    logL = torch.log10(L3_new.clamp(min=10.0))
                    alpha_L = (0.83 * torch.pow(logL, 2.414)).clamp(4.0, 28.0)
                    alpha_TH = 0.14 * alpha_L
                    alpha_TV = 0.01 * alpha_L

                    dm2 = 2.0 * D_MOL_M2D * DT_DAYS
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
                    z3_r = torch.randn(n3, device=device) * sTV

                    xn = x3 + dx_adv + (z1 * e1x + z2 * e2x + z3_r * e3x)
                    yn = y3 + dy_adv + (z1 * e1y + z2 * e2y + z3_r * e3y)
                    zn = z3 + dz_adv + (z1 * e1z + z3_r * e3z)

                    # Sharp-K / low-K till & bedrock wall reflection (with gentle tangential/eastward glide out of stairstep corners!)
                    cn = torch.round((xn - x0_grid) / dx_grid).clamp(0, ncol - 1).to(torch.int64)
                    rn = torch.round((y0_grid - yn) / dy_grid).clamp(0, nrow - 1).to(torch.int64)
                    rcn = rn * ncol + cn
                    _, kn = compute_kf(zn, rcn, z_mid_sp)
                    flat_n = kn * stride_k + rcn

                    flux_old = vmag_sp[flat1] * ne_flat[flat1]
                    flux_new = vmag_sp[flat_n] * ne_flat[flat_n]
                    flux_ratio = flux_new / flux_old.clamp(min=1e-9)
                    alluv_to_bed = (~is_bedrock_flat[flat1]) & is_bedrock_flat[flat_n]
                    alluv_to_wall = (~is_lowk_wall_flat[flat1]) & is_lowk_wall_flat[flat_n]
                    sharp_drop = alluv_to_wall | (flux_ratio < 0.25)
                    if sharp_drop.any():
                        p_acc = torch.where(alluv_to_bed, torch.zeros_like(flux_ratio), torch.sqrt(flux_ratio.clamp(0.0, 1.0)).clamp(max=1.0))
                        reject = sharp_drop & (torch.rand(n3, device=device) > p_acc)
                        if reject.any():
                            flat_xk = k1_i * stride_k + r1_i * ncol + cn
                            flat_yk = k1_i * stride_k + rn * ncol + c1_i
                            fx_ok = (~is_lowk_wall_flat[flat_xk]) & ((vmag_sp[flat_xk] * ne_flat[flat_xk]) >= 0.25 * flux_old)
                            fy_ok = (~is_lowk_wall_flat[flat_yk]) & ((vmag_sp[flat_yk] * ne_flat[flat_yk]) >= 0.25 * flux_old)
                            # If stuck in a stairstep corner (neither x- nor y-slide open), reflect gently away from wall
                            # (mirror the blocked horizontal step across the cell center) instead of stalling!
                            x_mir = (x3 - (xn - x3)).clamp(x_lo_dom, x_hi_dom)
                            y_mir = (y3 - (yn - y3)).clamp(y_lo_dom, y_hi_dom)
                            c_mir = torch.round((x_mir - x0_grid) / dx_grid).clamp(0, ncol - 1).to(torch.int64)
                            r_mir = torch.round((y0_grid - y_mir) / dy_grid).clamp(0, nrow - 1).to(torch.int64)
                            mir_ok = (~is_lowk_wall_flat[k1_i * stride_k + r_mir * ncol + c_mir]) & act_flat[k1_i * stride_k + r_mir * ncol + c_mir]
                            xn_r = torch.where(fx_ok, xn, torch.where(fy_ok, x3, torch.where(mir_ok, x_mir, x3)))
                            yn_r = torch.where(fx_ok, y3, torch.where(fy_ok, yn, torch.where(mir_ok, y_mir, y3)))
                            stalled = reject & (~fx_ok) & (~fy_ok) & (~mir_ok)
                            xn = torch.where(reject, xn_r, xn)
                            yn = torch.where(reject, yn_r, yn)
                            zn = torch.where(reject, z3, zn)
                            L3_new = torch.where(stalled, L3, L3_new)

                    # Inactive / OOB boundary reflection
                    oob = (xn < x_lo_dom) | (xn > x_hi_dom) | (yn < y_lo_dom) | (yn > y_hi_dom)
                    cn2 = torch.round((xn - x0_grid) / dx_grid).clamp(0, ncol - 1).to(torch.int64)
                    rn2 = torch.round((y0_grid - yn) / dy_grid).clamp(0, nrow - 1).to(torch.int64)
                    rcn2 = rn2 * ncol + cn2
                    _, kn2 = compute_kf(zn, rcn2, z_mid_sp)
                    inact = oob | (~act_flat[kn2 * stride_k + rcn2])
                    if inact.any():
                        ok_x = (xn >= x_lo_dom) & (xn <= x_hi_dom) & act_flat[k1_i * stride_k + r1_i * ncol + cn2]
                        ok_y = (yn >= y_lo_dom) & (yn <= y_hi_dom) & act_flat[k1_i * stride_k + rn2 * ncol + c1_i]
                        xn = torch.where(inact & (~ok_x), x3, xn)
                        yn = torch.where(inact & (~ok_y), y3, yn)
                        cn2 = torch.round((xn - x0_grid) / dx_grid).clamp(0, ncol - 1).to(torch.int64)
                        rn2 = torch.round((y0_grid - yn) / dy_grid).clamp(0, nrow - 1).to(torch.int64)
                        rcn2 = rn2 * ncol + cn2

                    # Vertical reflection
                    z_top_cap = torch.minimum(top_t[rcn2], torch.maximum(h_l1_sp[rcn2], botm_t[0, rcn2] + 0.2))
                    z_bot_cap = botm_t[5, rcn2] + 0.5
                    over_top = zn > z_top_cap
                    if over_top.any():
                        zn = torch.where(over_top, (2.0 * z_top_cap - zn).clamp(min=z_bot_cap, max=z_top_cap), zn)
                    under_bot = zn < z_bot_cap
                    if under_bot.any():
                        zn = torch.where(under_bot, (2.0 * z_bot_cap - zn).clamp(min=z_bot_cap, max=z_top_cap), zn)

                    x[idx3] = xn
                    y[idx3] = yn
                    z[idx3] = zn
                    L[idx3] = L3_new

                    # Exact gaining RIV capture (Q_riv < 0): Fish Creek (grp=4) + Snake River (grp=1,2)
                    qr_p = q_riv_sp[rcn2]
                    b0_p = botm_t[0, rcn2]
                    rg_p = riv_group_t[rcn2]
                    is_gaining_reach = (rg_p == 2) | (rg_p == 4) | (rg_p == 5) | (rg_p == 6)
                    in_gain_riv = (qr_p < -1e-3) & (
                        (is_gaining_reach & (zn >= b0_p - 2.0))
                        | ((~is_gaining_reach) & (zn >= z_top_cap - 3.0))
                    )
                    if in_gain_riv.any():
                        dz_sat1 = (z_top_cap - b0_p).clamp(min=2.0)
                        vpore1 = 10000.0 * dz_sat1 * ne_l1_flat[rcn2]
                        p_cap = 1.0 - torch.exp(qr_p.clamp(max=0.0) * DT_DAYS / vpore1)
                        p_cap = torch.where(is_gaining_reach, torch.where(zn >= b0_p, p_cap, 0.30 * p_cap), 0.25 * p_cap)
                        captured = in_gain_riv & (torch.rand(n3, device=device) < p_cap)
                        if captured.any():
                            cap_idx = idx3[captured]
                            cap_rg = rg_p[captured]
                            cap_rn = rn2[captured]
                            cap_m = mass_vec[cap_idx]
                            cap_s = src_id_t[cap_idx].to(torch.int64)
                            st[cap_idx] = 5
                            cap_riv_group[cap_idx] = cap_rg.to(torch.int8)

                            is_fc = (cap_rg == 4)
                            if is_fc.any():
                                fc_rch = row_to_reach_t[cap_rn[is_fc]]
                                fc_src = cap_s[is_fc]
                                fc_m = cap_m[is_fc]
                                key_rs = fc_rch * N_SOURCES + fc_src
                                inc_fc = torch.bincount(key_rs, weights=fc_m, minlength=5 * N_SOURCES).reshape(5, N_SOURCES).cpu().numpy()
                                if is_b:
                                    fc_cap_kg_b[q_buf] += inc_fc
                                else:
                                    fc_cap_kg_a[q_buf] += inc_fc

                            is_sn = (cap_rg == 1) | (cap_rg == 2)
                            if is_sn.any():
                                inc_sn = torch.bincount(cap_s[is_sn], weights=cap_m[is_sn], minlength=N_SOURCES).cpu().numpy()
                                if is_b:
                                    snake_cap_kg_b[q_buf] += inc_sn
                                else:
                                    snake_cap_kg_a[q_buf] += inc_sn

                    out_s = (rn2 >= 488) & (st[idx3] == 3)
                    if out_s.any():
                        st[idx3[out_s]] = 6

                # (C) Weak Markov IST switching (state 3 <-> state 4)
                m34 = (st == 3) | (st == 4)
                if m34.any():
                    idx34 = torch.nonzero(m34, as_tuple=False).squeeze(1)
                    c34 = torch.round((x[idx34] - x0_grid) / dx_grid).clamp(0, ncol - 1).to(torch.int64)
                    r34 = torch.round((y0_grid - y[idx34]) / dy_grid).clamp(0, nrow - 1).to(torch.int64)
                    rc34 = r34 * ncol + c34
                    _, k34 = compute_kf(z[idx34], rc34, z_mid_sp)
                    flat34 = k34 * stride_k + rc34
                    u34 = torch.rand(idx34.shape[0], device=device)
                    st34 = st[idx34]
                    to_imm = (st34 == 3) & (u34 < p34_flat[flat34])
                    to_mob = (st34 == 4) & (u34 < p43_flat[flat34])
                    if to_imm.any():
                        st[idx34[to_imm]] = 4
                    if to_mob.any():
                        st[idx34[to_mob]] = 3

                # (D) Full-quarter accumulation on 50 m grid (4 vertical horizons: L1a, L1b, L2, L3)
                if is_b:
                    q_snap_counts_b[q_buf] += 1
                else:
                    q_snap_counts_a[q_buf] += 1

                mob_idx = torch.nonzero(st == 3, as_tuple=False).squeeze(1)

                is_q_end = (step == step_end - 1) or (int(step_q[step + 1]) != qi)
                if is_q_end:
                    m_mob = float(m_act[st == 3].sum().item())
                    m_imm = float(m_act[st == 4].sum().item())
                    m_vad = float(m_act[st == 1].sum().item())
                    m_riv = float(m_act[st == 5].sum().item())
                    m_ghb = float(m_act[st == 6].sum().item())
                    m_em = float(m_act.sum().item())
                    if is_b:
                        mass_budget_b[q_buf] = [m_mob, m_imm, m_vad, m_riv, m_ghb, m_em]
                    else:
                        mass_budget_a[q_buf] = [m_mob, m_imm, m_vad, m_riv, m_ghb, m_em]

                if mob_idx.numel() > 0:
                    xm_b = x[mob_idx]
                    ym_b = y[mob_idx]
                    zm_b = z[mob_idx]
                    mm_b = m_act[mob_idx]
                    sm_b = s_act[mob_idx].to(torch.int64)

                    in_box = (
                        (xm_b >= X_MIN_50) & (xm_b < X_MAX_50)
                        & (ym_b >= Y_MIN_50) & (ym_b < Y_MAX_50)
                    )
                    if in_box.any():
                        xm_b = xm_b[in_box]
                        ym_b = ym_b[in_box]
                        zm_b = zm_b[in_box]
                        mm_b = mm_b[in_box]
                        sm_b = sm_b[in_box]

                        c50 = torch.floor((xm_b - X_MIN_50) / DX_50).to(torch.int64).clamp(0, NX_50 - 1)
                        r50 = torch.floor((Y_MAX_50 - ym_b) / DX_50).to(torch.int64).clamp(0, NY_50 - 1)
                        cell50 = r50 * NX_50 + c50

                        c100_b = torch.round((xm_b - x0_grid) / dx_grid).clamp(0, ncol - 1).to(torch.int64)
                        r100_b = torch.round((y0_grid - ym_b) / dy_grid).clamp(0, nrow - 1).to(torch.int64)
                        rc100_b = r100_b * ncol + c100_b
                        zs_b = z_split_sp[rc100_b]
                        b0_b = botm_t[0, rc100_b]
                        b1_b = botm_t[1, rc100_b]
                        b2_b = botm_t[2, rc100_b]

                        is_l1a = (zm_b >= zs_b)
                        is_l1b = (zm_b < zs_b) & (zm_b >= b0_b)
                        is_l2 = (zm_b < b0_b) & (zm_b >= b1_b)
                        is_l3 = (zm_b < b1_b) & (zm_b >= b2_b)

                        if is_l1a.any():
                            gpu_q_l1a.index_add_(0, cell50[is_l1a], mm_b[is_l1a])
                        if is_l1b.any():
                            gpu_q_l1b.index_add_(0, cell50[is_l1b], mm_b[is_l1b])
                        if is_l2.any():
                            gpu_q_l2.index_add_(0, cell50[is_l2], mm_b[is_l2])
                        if is_l3.any():
                            gpu_q_l3.index_add_(0, cell50[is_l3], mm_b[is_l3])

                        if (not is_b and qi in (Q_2026_Q4, Q_2036_Q4)) or (is_b and qi == Q_2036_Q4):
                            for sid in range(N_SOURCES):
                                ms = (sm_b == sid)
                                m1as, m1bs, m2s, m3s = ms & is_l1a, ms & is_l1b, ms & is_l2, ms & is_l3
                                if m1as.any():
                                    gpu_q_src_l1a[sid].index_add_(0, cell50[m1as], mm_b[m1as])
                                if m1bs.any():
                                    gpu_q_src_l1b[sid].index_add_(0, cell50[m1bs], mm_b[m1bs])
                                if m2s.any():
                                    gpu_q_src_l2[sid].index_add_(0, cell50[m2s], mm_b[m2s])
                                if m3s.any():
                                    gpu_q_src_l3[sid].index_add_(0, cell50[m3s], mm_b[m3s])

                        d2_w = (xm_b.unsqueeze(0) - cal_wx_t.unsqueeze(1)) ** 2 + (ym_b.unsqueeze(0) - cal_wy_t.unsqueeze(1)) ** 2
                        in_r = d2_w <= (CAL_RAD_M ** 2)
                        if in_r.any():
                            for wi in range(n_cal_w):
                                mw = in_r[wi]
                                if mw.any():
                                    mw1a = mw & is_l1a
                                    mw1b = mw & is_l1b
                                    if mw1a.any():
                                        gpu_q_cal1a[wi].index_add_(0, sm_b[mw1a], mm_b[mw1a])
                                    if mw1b.any():
                                        gpu_q_cal1b[wi].index_add_(0, sm_b[mw1b], mm_b[mw1b])

                if is_q_end:
                    if is_b:
                        raw_l1a_b[q_buf] = gpu_q_l1a.reshape(NY_50, NX_50).cpu().numpy()
                        raw_l1b_b[q_buf] = gpu_q_l1b.reshape(NY_50, NX_50).cpu().numpy()
                        raw_l2_b[q_buf] = gpu_q_l2.reshape(NY_50, NX_50).cpu().numpy()
                        raw_l3_b[q_buf] = gpu_q_l3.reshape(NY_50, NX_50).cpu().numpy()
                        cal_w_l1a_b[q_buf] = gpu_q_cal1a.cpu().numpy()
                        cal_w_l1b_b[q_buf] = gpu_q_cal1b.cpu().numpy()
                        if qi == Q_2036_Q4:
                            src_l1a_2036_b[:] = gpu_q_src_l1a.reshape(N_SOURCES, NY_50, NX_50).cpu().numpy()
                            src_l1b_2036_b[:] = gpu_q_src_l1b.reshape(N_SOURCES, NY_50, NX_50).cpu().numpy()
                            src_l2_2036_b[:] = gpu_q_src_l2.reshape(N_SOURCES, NY_50, NX_50).cpu().numpy()
                            src_l3_2036_b[:] = gpu_q_src_l3.reshape(N_SOURCES, NY_50, NX_50).cpu().numpy()
                    else:
                        raw_l1a_a[q_buf] = gpu_q_l1a.reshape(NY_50, NX_50).cpu().numpy()
                        raw_l1b_a[q_buf] = gpu_q_l1b.reshape(NY_50, NX_50).cpu().numpy()
                        raw_l2_a[q_buf] = gpu_q_l2.reshape(NY_50, NX_50).cpu().numpy()
                        raw_l3_a[q_buf] = gpu_q_l3.reshape(NY_50, NX_50).cpu().numpy()
                        cal_w_l1a_a[q_buf] = gpu_q_cal1a.cpu().numpy()
                        cal_w_l1b_a[q_buf] = gpu_q_cal1b.cpu().numpy()
                        if qi == Q_2026_Q4:
                            src_l1a_2026[:] = gpu_q_src_l1a.reshape(N_SOURCES, NY_50, NX_50).cpu().numpy()
                            src_l1b_2026[:] = gpu_q_src_l1b.reshape(N_SOURCES, NY_50, NX_50).cpu().numpy()
                            src_l2_2026[:] = gpu_q_src_l2.reshape(N_SOURCES, NY_50, NX_50).cpu().numpy()
                            src_l3_2026[:] = gpu_q_src_l3.reshape(N_SOURCES, NY_50, NX_50).cpu().numpy()
                        elif qi == Q_2036_Q4:
                            src_l1a_2036_a[:] = gpu_q_src_l1a.reshape(N_SOURCES, NY_50, NX_50).cpu().numpy()
                            src_l1b_2036_a[:] = gpu_q_src_l1b.reshape(N_SOURCES, NY_50, NX_50).cpu().numpy()
                            src_l2_2036_a[:] = gpu_q_src_l2.reshape(N_SOURCES, NY_50, NX_50).cpu().numpy()
                            src_l3_2036_a[:] = gpu_q_src_l3.reshape(N_SOURCES, NY_50, NX_50).cpu().numpy()

                    gpu_q_l1a.zero_()
                    gpu_q_l1b.zero_()
                    gpu_q_l2.zero_()
                    gpu_q_l3.zero_()
                    gpu_q_src_l1a.zero_()
                    gpu_q_src_l1b.zero_()
                    gpu_q_src_l2.zero_()
                    gpu_q_src_l3.zero_()
                    gpu_q_cal1a.zero_()
                    gpu_q_cal1b.zero_()

                if (step + 1) % 750 == 0 or step == step_end - 1:
                    torch.cuda.synchronize()
                    el = time.perf_counter() - t_sim0
                    n_mob = int((st == 3).sum().item())
                    n_riv = int((st == 5).sum().item())
                    print(
                        f"  [{scenario}] step {step+1:4d}/{n_steps} (yr {step_year[step]:7.2f}) | "
                        f"emit={n_emitted:7,d} mob={n_mob:7,d} riv={n_riv:7,d} | {el:.2f}s"
                    )

        return n_emitted

    # 7. Run Shared 1995->2025 Q4 + Exact 2026 Q1 A/B Fork
    torch.cuda.synchronize()
    t_sim0 = time.perf_counter()

    print("\n--- Phase 1: Shared Historical Transport (1995 Q1 -> 2025 Q4) ---")
    n_emitted_fork = run_steps(0, fork_step, "A", mass_a_t, 0)

    ckpt = {
        "px": px.clone(), "py": py.clone(), "pz": pz.clone(),
        "state": state.clone(), "dist_m": dist_m.clone(), "cap_riv_group": cap_riv_group.clone(),
    }

    print("\n--- Phase 2A: Scenario A Baseline / Growth (2026 Q1 -> 2036 Q4) ---")
    run_steps(fork_step, n_steps, "A", mass_a_t, n_emitted_fork)

    px.copy_(ckpt["px"]); py.copy_(ckpt["py"]); pz.copy_(ckpt["pz"])
    state.copy_(ckpt["state"]); dist_m.copy_(ckpt["dist_m"]); cap_riv_group.copy_(ckpt["cap_riv_group"])
    del ckpt

    print("\n--- Phase 2B: Scenario B Mitigated (2026 Q1 -> 2036 Q4) ---")
    run_steps(fork_step, n_steps, "B", mass_b_t, n_emitted_fork)

    torch.cuda.synchronize()
    transport_s = time.perf_counter() - t_sim0
    peak_vram_gib = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    print(f"\nGPU 2.4M-particle A+B transport complete in {transport_s:.2f}s | Peak VRAM={peak_vram_gib:.2f} GiB")

    # 8. Exact Mass Conservation Verification (< 0.1%)
    sum_a = mass_budget_a[:, :5].sum(axis=1)
    rel_err_a = np.abs(sum_a - mass_budget_a[:, 5]) / np.maximum(mass_budget_a[:, 5], 1e-6) * 100.0
    sum_b = mass_budget_b[:, :5].sum(axis=1)
    rel_err_b = np.abs(sum_b - mass_budget_b[:, 5]) / np.maximum(mass_budget_b[:, 5], 1e-6) * 100.0
    max_mass_err_pct = float(max(rel_err_a.max(), rel_err_b.max()))
    print(f"Mass conservation check: max_err_A={rel_err_a.max():.5f}%, max_err_B={rel_err_b.max():.5f}% (gate < 0.1%)")
    assert max_mass_err_pct < 0.1

    # 9. Convert accumulated kg N -> exact mg/L NO3-N across all 4 horizons (L1a, L1b, L2, L3)
    q_div_a = np.maximum(q_snap_counts_a, 1).astype(np.float32)
    q_div_b = np.maximum(q_snap_counts_b, 1).astype(np.float32)

    raw_l1a_a /= q_div_a[:, None, None]; raw_l1b_a /= q_div_a[:, None, None]
    raw_l2_a /= q_div_a[:, None, None]; raw_l3_a /= q_div_a[:, None, None]
    raw_l1a_b /= q_div_b[:, None, None]; raw_l1b_b /= q_div_b[:, None, None]
    raw_l2_b /= q_div_b[:, None, None]; raw_l3_b /= q_div_b[:, None, None]

    conc_l1a_a = np.where(wet_l1_50_q, BG_NO3_MGL + raw_l1a_a * 1000.0 / vpore_l1a_50_q, 0.0).astype(np.float32)
    conc_l1b_a = np.where(wet_l1_50_q, BG_NO3_MGL + raw_l1b_a * 1000.0 / vpore_l1b_50_q, 0.0).astype(np.float32)
    conc_l2_a = np.where(aq_ok_l2_50[None, :, :], BG_NO3_MGL + raw_l2_a * 1000.0 / vpore_l2_50[None, :, :], 0.0).astype(np.float32)
    conc_l3_a = np.where(aq_ok_l3_50[None, :, :], BG_NO3_MGL + raw_l3_a * 1000.0 / vpore_l3_50[None, :, :], 0.0).astype(np.float32)

    conc_l1a_b = np.where(wet_l1_50_q[FORK_Q_LOCAL:], BG_NO3_MGL + raw_l1a_b * 1000.0 / vpore_l1a_50_q[FORK_Q_LOCAL:], 0.0).astype(np.float32)
    conc_l1b_b = np.where(wet_l1_50_q[FORK_Q_LOCAL:], BG_NO3_MGL + raw_l1b_b * 1000.0 / vpore_l1b_50_q[FORK_Q_LOCAL:], 0.0).astype(np.float32)
    conc_l2_b = np.where(aq_ok_l2_50[None, :, :], BG_NO3_MGL + raw_l2_b * 1000.0 / vpore_l2_50[None, :, :], 0.0).astype(np.float32)
    conc_l3_b = np.where(aq_ok_l3_50[None, :, :], BG_NO3_MGL + raw_l3_b * 1000.0 / vpore_l3_50[None, :, :], 0.0).astype(np.float32)

    # Full L1 concentration (for compatibility) + Well-screen weighted NO3-N + Shallow Water-Table (L1a)
    conc_l1_a = np.where(wet_l1_50_q, BG_NO3_MGL + (raw_l1a_a + raw_l1b_a) * 1000.0 / vpore_l1_50_q, 0.0).astype(np.float32)
    conc_l1_b = np.where(wet_l1_50_q[FORK_Q_LOCAL:], BG_NO3_MGL + (raw_l1a_b + raw_l1b_b) * 1000.0 / vpore_l1_50_q[FORK_Q_LOCAL:], 0.0).astype(np.float32)

    # Normalized alluvial drinking-well screen concentration (w1a + w1b + w2 + w3 == 1.0)
    conc_ws_a = (
        well_screen_weights_4[0][None, :, :] * conc_l1a_a
        + well_screen_weights_4[1][None, :, :] * conc_l1b_a
        + well_screen_weights_4[2][None, :, :] * conc_l2_a
        + well_screen_weights_4[3][None, :, :] * conc_l3_a
    ).astype(np.float32)
    conc_ws_b = (
        well_screen_weights_4[0][None, :, :] * conc_l1a_b
        + well_screen_weights_4[1][None, :, :] * conc_l1b_b
        + well_screen_weights_4[2][None, :, :] * conc_l2_b
        + well_screen_weights_4[3][None, :, :] * conc_l3_b
    ).astype(np.float32)

    # Upper-aquifer drinking & shallow water-table envelope: max(L1a shallow water-table, local WSEO well-screen)
    # Shows BOTH shallow 8-25 ft water-table plumes (septic/TVWSD/turf feeding Fish Creek) AND deeper APWSD L1-L2 plumes!
    conc_upper_a = np.maximum(conc_l1a_a, conc_ws_a).astype(np.float32)
    conc_upper_b = np.maximum(conc_l1a_b, conc_ws_b).astype(np.float32)

    # Per-source 4-horizon grids at 2026 Q4 and 2036 Q4 (A & B)
    def build_src_4(s1a, s1b, s2, s3, qi_ref, qdiv):
        c1a = np.where(wet_l1_50_q[qi_ref][None, :, :], (s1a / qdiv) * 1000.0 / vpore_l1a_50_q[qi_ref][None, :, :], 0.0)
        c1b = np.where(wet_l1_50_q[qi_ref][None, :, :], (s1b / qdiv) * 1000.0 / vpore_l1b_50_q[qi_ref][None, :, :], 0.0)
        c2 = np.where(aq_ok_l2_50[None, :, :], (s2 / qdiv) * 1000.0 / vpore_l2_50[None, :, :], 0.0)
        c3 = np.where(aq_ok_l3_50[None, :, :], (s3 / qdiv) * 1000.0 / vpore_l3_50[None, :, :], 0.0)
        c1a[5] += np.where(wet_l1_50_q[qi_ref], BG_NO3_MGL, 0.0)
        c1b[5] += np.where(wet_l1_50_q[qi_ref], BG_NO3_MGL, 0.0)
        c2[5] += np.where(aq_ok_l2_50, BG_NO3_MGL, 0.0)
        c3[5] += np.where(aq_ok_l3_50, BG_NO3_MGL, 0.0)
        cws = (
            well_screen_weights_4[0][None, :, :] * c1a
            + well_screen_weights_4[1][None, :, :] * c1b
            + well_screen_weights_4[2][None, :, :] * c2
            + well_screen_weights_4[3][None, :, :] * c3
        ).astype(np.float32)
        return c1a.astype(np.float32), c1b.astype(np.float32), c2.astype(np.float32), c3.astype(np.float32), cws

    s1a_26, s1b_26, s2_26, s3_26, conc_src_2026 = build_src_4(src_l1a_2026, src_l1b_2026, src_l2_2026, src_l3_2026, Q_2026_Q4, q_div_a[Q_2026_Q4])
    s1a_36a, s1b_36a, s2_36a, s3_36a, conc_src_2036_a = build_src_4(src_l1a_2036_a, src_l1b_2036_a, src_l2_2036_a, src_l3_2036_a, Q_2036_Q4, q_div_a[Q_2036_Q4])
    s1a_36b, s1b_36b, s2_36b, s3_36b, conc_src_2036_b = build_src_4(src_l1a_2036_b, src_l1b_2036_b, src_l2_2036_b, src_l3_2036_b, Q_2036_Q4, q_div_b[Q_2036_Q4 - FORK_Q_LOCAL])

    # 10. Calibration Benchmark Verification (USGS SIR 2013-5117 Shallow L1a & Mid-L1 Wells)
    area_cyl = math.pi * (CAL_RAD_M ** 2)
    cal_well_results = []
    print("\n=== USGS SIR 2013-5117 & West Bank Monitoring Well Verification ===")
    for wi, cw in enumerate(cal_wells):
        r100, c100 = cw["r100"], cw["c100"]
        wt_w = np.minimum(top_m[r100, c100], np.nan_to_num(h_l1_np[:, r100, c100], nan=top_m[r100, c100] - 2.0))
        dz1_w = np.clip(wt_w - botm_m[0, r100, c100], 3.0, 30.0)
        dz1a_w = np.minimum(dz1_w - 1.0, L1A_THICK_M).clip(min=2.0)
        dz1b_w = np.maximum(dz1_w - dz1a_w, 1.0)
        ne1_w = max(float(ne_3d[0, r100, c100]), 0.15)
        vp1a_w = area_cyl * dz1a_w * ne1_w
        vp1b_w = area_cyl * dz1b_w * ne1_w

        # Shallow USGS monitoring wells (<= 25 ft bgs) sample L1a (0..5 m below WT); deeper 40-50 ft wells sample L1b
        if cw["depth_ft"] <= 25.0:
            c_src_a = (cal_w_l1a_a[:, wi, :] / q_div_a[:, None]) * 1000.0 / vp1a_w[:, None]
            c_src_b = (cal_w_l1a_b[:, wi, :] / q_div_b[:, None]) * 1000.0 / vp1a_w[FORK_Q_LOCAL:, None]
            horizon_lbl = "L1a (0-16 ft)"
        else:
            c_src_a = (cal_w_l1b_a[:, wi, :] / q_div_a[:, None]) * 1000.0 / vp1b_w[:, None]
            c_src_b = (cal_w_l1b_b[:, wi, :] / q_div_b[:, None]) * 1000.0 / vp1b_w[FORK_Q_LOCAL:, None]
            horizon_lbl = "L1b (16-60 ft)"

        c_tot_a = BG_NO3_MGL + c_src_a.sum(axis=1)
        c_tot_b = BG_NO3_MGL + c_src_b.sum(axis=1)

        mod_2010_med = float(np.median(c_tot_a[Q_2010_2011]))
        mod_2010_max = float(np.max(c_tot_a[Q_2010_2011]))
        mod_2026 = float(np.mean(c_tot_a[124:128]))
        mod_2036_a = float(np.mean(c_tot_a[164:168]))
        mod_2036_b = float(np.mean(c_tot_b[40:44]))

        s_vec_26 = c_src_a[124:128].mean(axis=0).copy()
        s_vec_26[5] += BG_NO3_MGL
        s_pct_26 = (s_vec_26 / max(s_vec_26.sum(), 1e-9)) * 100.0

        print(
            f"  {cw['label']:14s} ({horizon_lbl:13s}) | obs med={cw['obs_med']:.2f} max={cw['obs_max']:.2f} | "
            f"mod 10-11 med={mod_2010_med:.2f} max={mod_2010_max:.2f} | "
            f"2026={mod_2026:.2f} | 2036 A={mod_2036_a:.2f} -> B={mod_2036_b:.2f} mg/L"
        )
        cal_well_results.append({
            "label": cw["label"],
            "site_id": cw["site_id"],
            "role": cw["role"],
            "horizon": horizon_lbl,
            "lat": round(cw["lat"], 5),
            "lon": round(cw["lon"], 5),
            "depth_ft": cw["depth_ft"],
            "obs_med_mgl": cw["obs_med"],
            "obs_max_mgl": cw["obs_max"],
            "wqp_med_mgl": cw["wqp_med"],
            "mod_2010_11_med_mgl": round(mod_2010_med, 3),
            "mod_2010_11_max_mgl": round(mod_2010_max, 3),
            "mod_2026_mgl": round(mod_2026, 3),
            "mod_2036_a_mgl": round(mod_2036_a, 3),
            "mod_2036_b_mgl": round(mod_2036_b, 3),
            "src_pct_2026": {SOURCE_KEYS[k]: round(float(s_pct_26[k]), 2) for k in range(N_SOURCES)},
            "src_pct_sum": round(float(s_pct_26.sum()), 2),
        })

    # 11. Fish Creek Groundwater N Load & Source Attribution
    fc_part_a_kgyr = fc_cap_kg_a * (365.25 / q_ndays[:, None, None])
    fc_part_b_kgyr = fc_cap_kg_b * (365.25 / q_ndays[FORK_Q_LOCAL:, None, None])

    fc_tot_a_kgyr = fc_part_a_kgyr.copy()
    fc_tot_a_kgyr[:, :, 5] += fc_bg_load_kgyr
    fc_tot_b_kgyr = fc_part_b_kgyr.copy()
    fc_tot_b_kgyr[:, :, 5] += fc_bg_load_kgyr[FORK_Q_LOCAL:]

    q26_yr = slice(124, 128)
    q36_yr_a = slice(164, 168)
    q36_yr_b = slice(40, 44)
    q11_yr = slice(60, 68)

    def summarize_fc_loads(tot_slice, part_slice, qgain_slice):
        tot_by_rs = tot_slice.mean(axis=0)
        part_by_rs = part_slice.mean(axis=0)
        qgain_by_r = qgain_slice.mean(axis=0)
        tot_src = tot_by_rs.sum(axis=0)
        part_src = part_by_rs.sum(axis=0)
        tot_all = float(tot_src.sum())
        part_all = float(part_src.sum())
        gw_conc_all = tot_all * 1000.0 / max(float(qgain_by_r.sum()) * 365.25, 1.0)
        reaches = []
        for rch in range(5):
            rtot = float(tot_by_rs[rch].sum())
            rpart = float(part_by_rs[rch].sum())
            qg = float(qgain_by_r[rch])
            c_in = (rtot * 1000.0 / (qg * 365.25)) if qg > 10.0 else 0.0
            pct_6 = (tot_by_rs[rch] / max(rtot, 1e-9)) * 100.0 if rtot > 0 else np.zeros(N_SOURCES)
            pct_add_6 = (part_by_rs[rch] / max(rpart, 1e-9)) * 100.0 if rpart > 0 else np.zeros(N_SOURCES)
            reaches.append({
                "reach": REACH_NAMES[rch],
                "key": REACH_KEYS[rch],
                "q_gain_cfs": round(qg / CFS_TO_M3D, 1),
                "total_load_lb_yr": round(rtot / LB_TO_KG, 1),
                "total_load_kg_yr": round(rtot, 1),
                "added_load_lb_yr": round(rpart / LB_TO_KG, 1),
                "gw_inflow_no3_mgl": round(c_in, 3),
                "source_pct_total": {SOURCE_KEYS[k]: round(float(pct_6[k]), 2) for k in range(N_SOURCES)},
                "source_pct_total_sum": round(float(pct_6.sum()), 2),
                "source_pct_added": {SOURCE_KEYS[k]: round(float(pct_add_6[k]), 2) for k in range(N_SOURCES)},
                "source_pct_added_sum": round(float(pct_add_6.sum()), 2),
            })
        pct_all_6 = (tot_src / max(tot_all, 1e-9)) * 100.0
        pct_added_6 = (part_src / max(part_all, 1e-9)) * 100.0
        return {
            "total_load_kg_yr": round(tot_all, 1),
            "total_load_lb_yr": round(tot_all / LB_TO_KG, 1),
            "added_load_kg_yr": round(part_all, 1),
            "added_load_lb_yr": round(part_all / LB_TO_KG, 1),
            "gw_inflow_no3_mgl": round(gw_conc_all, 3),
            "source_kg_yr_total": {SOURCE_KEYS[k]: round(float(tot_src[k]), 1) for k in range(N_SOURCES)},
            "source_pct_total": {SOURCE_KEYS[k]: round(float(pct_all_6[k]), 2) for k in range(N_SOURCES)},
            "source_pct_total_sum": round(float(pct_all_6.sum()), 2),
            "source_pct_added": {SOURCE_KEYS[k]: round(float(pct_added_6[k]), 2) for k in range(N_SOURCES)},
            "source_pct_added_sum": round(float(pct_added_6.sum()), 2),
            "reaches": reaches,
        }

    fc_2011 = summarize_fc_loads(fc_tot_a_kgyr[q11_yr], fc_part_a_kgyr[q11_yr], fc_q_gain_m3d[q11_yr])
    fc_2026 = summarize_fc_loads(fc_tot_a_kgyr[q26_yr], fc_part_a_kgyr[q26_yr], fc_q_gain_m3d[q26_yr])
    fc_2036_a = summarize_fc_loads(fc_tot_a_kgyr[q36_yr_a], fc_part_a_kgyr[q36_yr_a], fc_q_gain_m3d[q36_yr_a])
    fc_2036_b = summarize_fc_loads(fc_tot_b_kgyr[q36_yr_b], fc_part_b_kgyr[q36_yr_b], fc_q_gain_m3d[q36_yr_a])

    fc_drop_added_pct = (1.0 - fc_2036_b["added_load_kg_yr"] / max(fc_2036_a["added_load_kg_yr"], 1e-6)) * 100.0
    fc_drop_total_pct = (1.0 - fc_2036_b["total_load_kg_yr"] / max(fc_2036_a["total_load_kg_yr"], 1e-6)) * 100.0

    # Evaluate individual WSEO wells at exact screen depth AND shallow water-table L1a exposure
    def eval_wseo_wells_4(c1a, c1b, c2, c3):
        return (
            w_ow[:, 0] * c1a[w_r50_arr, w_c50_arr]
            + w_ow[:, 1] * c1b[w_r50_arr, w_c50_arr]
            + w_ow[:, 2] * c2[w_r50_arr, w_c50_arr]
            + w_ow[:, 3] * c3[w_r50_arr, w_c50_arr]
        )

    def wilson_source_attribution(s1a, s1b, s2, s3):
        wr = w_r50_arr[w_wilson_mask]
        wc = w_c50_arr[w_wilson_mask]
        ow_w = w_ow[w_wilson_mask]
        n_ww = len(wr)
        w_src_scr = np.zeros((N_SOURCES, n_ww), dtype=np.float64)
        w_src_sh = np.zeros((N_SOURCES, n_ww), dtype=np.float64)
        for k in range(N_SOURCES):
            w_src_scr[k] = (
                ow_w[:, 0] * s1a[k, wr, wc] + ow_w[:, 1] * s1b[k, wr, wc]
                + ow_w[:, 2] * s2[k, wr, wc] + ow_w[:, 3] * s3[k, wr, wc]
            )
            w_src_sh[k] = s1a[k, wr, wc]
        tot_scr = w_src_scr.sum(axis=0)
        tot_sh = w_src_sh.sum(axis=0)
        mean_scr = w_src_scr.mean(axis=1)
        mean_sh = w_src_sh.mean(axis=1)
        pct_scr = (mean_scr / max(float(mean_scr.sum()), 1e-9)) * 100.0
        pct_sh = (mean_sh / max(float(mean_sh.sum()), 1e-9)) * 100.0
        # Added (above 0.14 bg) source attribution in Wilson shallow water table
        add_sh = mean_sh.copy()
        add_sh[5] = max(0.0, add_sh[5] - BG_NO3_MGL)
        pct_sh_add = (add_sh / max(float(add_sh.sum()), 1e-9)) * 100.0
        return {
            "n_wilson_wells": int(n_ww),
            "screen_mean_mgl": round(float(mean_scr.sum()), 3),
            "shallow_mean_mgl": round(float(mean_sh.sum()), 3),
            "shallow_p90_mgl": round(float(np.percentile(tot_sh, 90)), 3),
            "shallow_max_mgl": round(float(tot_sh.max()), 3),
            "wells_screen_gt05": int((tot_scr >= 0.5).sum()),
            "wells_shallow_gt05": int((tot_sh >= 0.5).sum()),
            "wells_shallow_gt20": int((tot_sh >= 2.0).sum()),
            "wells_shallow_gt50": int((tot_sh >= 5.0).sum()),
            "source_pct_screen": {SOURCE_KEYS[k]: round(float(pct_scr[k]), 2) for k in range(N_SOURCES)},
            "source_pct_screen_sum": round(float(pct_scr.sum()), 2),
            "source_pct_shallow": {SOURCE_KEYS[k]: round(float(pct_sh[k]), 2) for k in range(N_SOURCES)},
            "source_pct_shallow_sum": round(float(pct_sh.sum()), 2),
            "source_pct_shallow_added": {SOURCE_KEYS[k]: round(float(pct_sh_add[k]), 2) for k in range(N_SOURCES)},
            "source_pct_shallow_added_sum": round(float(pct_sh_add.sum()), 2),
        }

    wilson_2026 = wilson_source_attribution(s1a_26, s1b_26, s2_26, s3_26)
    wilson_2036_a = wilson_source_attribution(s1a_36a, s1b_36a, s2_36a, s3_36a)
    wilson_2036_b = wilson_source_attribution(s1a_36b, s1b_36b, s2_36b, s3_36b)

    print("\n=== Fish Creek Groundwater NO3-N Load & Source Attribution ===")
    print(f"  2026 TODAY : Total={fc_2026['total_load_lb_yr']:,.0f} lb/yr (Added={fc_2026['added_load_lb_yr']:,.0f} lb/yr) | GW inflow={fc_2026['gw_inflow_no3_mgl']:.3f} mg/L")
    print(f"    6-source % (Total) : {fc_2026['source_pct_total']} (sum={fc_2026['source_pct_total_sum']:.2f}%)")
    print(f"    6-source % (Added) : {fc_2026['source_pct_added']} (sum={fc_2026['source_pct_added_sum']:.2f}%)")
    print(f"  2036 Scen A: Total={fc_2036_a['total_load_lb_yr']:,.0f} lb/yr (Added={fc_2036_a['added_load_lb_yr']:,.0f} lb/yr) | GW inflow={fc_2036_a['gw_inflow_no3_mgl']:.3f} mg/L")
    print(f"  2036 Scen B: Total={fc_2036_b['total_load_lb_yr']:,.0f} lb/yr (Added={fc_2036_b['added_load_lb_yr']:,.0f} lb/yr) | GW inflow={fc_2036_b['gw_inflow_no3_mgl']:.3f} mg/L")
    print(f"  2036 B vs A Reduction: -{fc_drop_added_pct:.1f}% anthropogenic/livestock N load | -{fc_drop_total_pct:.1f}% total GW N load")
    print("\n=== Fish Creek By-Reach 2026 Groundwater Inflow ===")
    for r in fc_2026["reaches"]:
        print(f"  {r['reach']:28s}: Q_gain={r['q_gain_cfs']:5.1f} cfs | GW_in={r['gw_inflow_no3_mgl']:.3f} mg/L | {r['total_load_lb_yr']:7.0f} lb/yr | pct_sum={r['source_pct_total_sum']:.2f}%")
    print(f"\n=== Wilson WSEO Wells ({wilson_2026['n_wilson_wells']} alluvial wells) ===")
    print(f"  2026  : shallow mean={wilson_2026['shallow_mean_mgl']:.2f}, p90={wilson_2026['shallow_p90_mgl']:.2f}, max={wilson_2026['shallow_max_mgl']:.2f} | >0.5:{wilson_2026['wells_shallow_gt05']} >2.0:{wilson_2026['wells_shallow_gt20']} >5.0:{wilson_2026['wells_shallow_gt50']}")
    print(f"  2026 % (shallow total): {wilson_2026['source_pct_shallow']} (sum={wilson_2026['source_pct_shallow_sum']:.2f}%)")
    print(f"  2026 % (shallow added): {wilson_2026['source_pct_shallow_added']} (sum={wilson_2026['source_pct_shallow_added_sum']:.2f}%)")
    print(f"  2036 A: shallow mean={wilson_2036_a['shallow_mean_mgl']:.2f}, p90={wilson_2036_a['shallow_p90_mgl']:.2f}, max={wilson_2036_a['shallow_max_mgl']:.2f} | >0.5:{wilson_2036_a['wells_shallow_gt05']} >2.0:{wilson_2036_a['wells_shallow_gt20']} >5.0:{wilson_2036_a['wells_shallow_gt50']}")
    print(f"  2036 B: shallow mean={wilson_2036_b['shallow_mean_mgl']:.2f}, p90={wilson_2036_b['shallow_p90_mgl']:.2f}, max={wilson_2036_b['shallow_max_mgl']:.2f} | >0.5:{wilson_2036_b['wells_shallow_gt05']} >2.0:{wilson_2036_b['wells_shallow_gt20']} >5.0:{wilson_2036_b['wells_shallow_gt50']}")

    # 12. Quarterly Summary (168 quarters for A, 44 post-fork quarters for B)
    cell_km2 = (DX_50 * DX_50) / 1e6
    n_wseo = len(wseo_wells)
    w_lon_arr = np.array([w["lon"] for w in wseo_wells], dtype=np.float64)
    w_lat_arr = np.array([w["lat"] for w in wseo_wells], dtype=np.float64)
    w_scr_a_arr = np.zeros((N_QUARTERS, n_wseo), dtype=np.float32)
    w_scr_b_arr = np.zeros((N_POST_Q, n_wseo), dtype=np.float32)

    quarterly_a = []
    for qi in range(N_QUARTERS):
        cu = conc_upper_a[qi]
        wv_sh = cu[w_r50_arr, w_c50_arr]
        wv_scr = eval_wseo_wells_4(conc_l1a_a[qi], conc_l1b_a[qi], conc_l2_a[qi], conc_l3_a[qi])
        w_scr_a_arr[qi] = wv_scr
        fc_t = float(fc_tot_a_kgyr[qi].sum())
        fc_p = float(fc_part_a_kgyr[qi].sum())
        quarterly_a.append({
            "qi": qi,
            "year": int(quarters_sub[qi]["year"]),
            "q": int(quarters_sub[qi]["quarter"]),
            "ym": round(float(q_year_mid[qi]), 4),
            "max_mgl": round(float(cu.max()), 2),
            "a05_km2": round(float((cu >= 0.5).sum()) * cell_km2, 3),
            "a20_km2": round(float((cu >= 2.0).sum()) * cell_km2, 3),
            "a50_km2": round(float((cu >= 5.0).sum()) * cell_km2, 3),
            "w05": int((wv_sh >= 0.5).sum()),
            "w20": int((wv_sh >= 2.0).sum()),
            "w50": int((wv_sh >= 5.0).sum()),
            "w_scr05": int((wv_scr >= 0.5).sum()),
            "fc_tot_lbyr": round(fc_t / LB_TO_KG, 0),
            "fc_add_lbyr": round(fc_p / LB_TO_KG, 0),
        })

    quarterly_b = []
    for qb in range(N_POST_Q):
        qi = FORK_Q_LOCAL + qb
        cu = conc_upper_b[qb]
        wv_sh = cu[w_r50_arr, w_c50_arr]
        wv_scr = eval_wseo_wells_4(conc_l1a_b[qb], conc_l1b_b[qb], conc_l2_b[qb], conc_l3_b[qb])
        w_scr_b_arr[qb] = wv_scr
        fc_t = float(fc_tot_b_kgyr[qb].sum())
        fc_p = float(fc_part_b_kgyr[qb].sum())
        quarterly_b.append({
            "qi": qi,
            "year": int(quarters_sub[qi]["year"]),
            "q": int(quarters_sub[qi]["quarter"]),
            "ym": round(float(q_year_mid[qi]), 4),
            "max_mgl": round(float(cu.max()), 2),
            "a05_km2": round(float((cu >= 0.5).sum()) * cell_km2, 3),
            "a20_km2": round(float((cu >= 2.0).sum()) * cell_km2, 3),
            "a50_km2": round(float((cu >= 5.0).sum()) * cell_km2, 3),
            "w05": int((wv_sh >= 0.5).sum()),
            "w20": int((wv_sh >= 2.0).sum()),
            "w50": int((wv_sh >= 5.0).sum()),
            "w_scr05": int((wv_scr >= 0.5).sum()),
            "fc_tot_lbyr": round(fc_t / LB_TO_KG, 0),
            "fc_add_lbyr": round(fc_p / LB_TO_KG, 0),
        })

    print(
        f"\nAll West Bank alluvial WSEO wells ({len(wseo_wells)}): "
        f"2026 Q4 shallow>0.5:{quarterly_a[Q_2026_Q4]['w05']} (screened>0.5:{quarterly_a[Q_2026_Q4]['w_scr05']}) | "
        f"2036 A shallow>0.5:{quarterly_a[-1]['w05']} (screened>0.5:{quarterly_a[-1]['w_scr05']}) -> "
        f"2036 B shallow>0.5:{quarterly_b[-1]['w05']} (screened>0.5:{quarterly_b[-1]['w_scr05']})"
    )

    # 13. Save /hd2/cache/powjh-water-map/mf6/gpu/gpu_fish_creek_n.npz
    OUT_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT_NPZ,
        conc_upper_a=np.clip(conc_upper_a, 0.0, 200.0).astype(np.float16),
        conc_upper_b=np.clip(conc_upper_b, 0.0, 200.0).astype(np.float16),
        conc_ws_a=np.clip(conc_ws_a, 0.0, 200.0).astype(np.float16),
        conc_ws_b=np.clip(conc_ws_b, 0.0, 200.0).astype(np.float16),
        conc_l1a_a=np.clip(conc_l1a_a, 0.0, 200.0).astype(np.float16),
        conc_l1a_b=np.clip(conc_l1a_b, 0.0, 200.0).astype(np.float16),
        conc_l1b_a=np.clip(conc_l1b_a, 0.0, 200.0).astype(np.float16),
        conc_l1b_b=np.clip(conc_l1b_b, 0.0, 200.0).astype(np.float16),
        conc_l1_a=np.clip(conc_l1_a, 0.0, 200.0).astype(np.float16),
        conc_l2_a=np.clip(conc_l2_a, 0.0, 200.0).astype(np.float16),
        conc_l3_a=np.clip(conc_l3_a, 0.0, 200.0).astype(np.float16),
        conc_l1_b=np.clip(conc_l1_b, 0.0, 200.0).astype(np.float16),
        conc_l2_b=np.clip(conc_l2_b, 0.0, 200.0).astype(np.float16),
        conc_l3_b=np.clip(conc_l3_b, 0.0, 200.0).astype(np.float16),
        conc_src_2026=np.clip(conc_src_2026, 0.0, 200.0).astype(np.float16),
        conc_src_2036_a=np.clip(conc_src_2036_a, 0.0, 200.0).astype(np.float16),
        conc_src_2036_b=np.clip(conc_src_2036_b, 0.0, 200.0).astype(np.float16),
        conc_src_l1a_2026=np.clip(s1a_26, 0.0, 200.0).astype(np.float16),
        conc_src_l1a_2036_a=np.clip(s1a_36a, 0.0, 200.0).astype(np.float16),
        conc_src_l1a_2036_b=np.clip(s1a_36b, 0.0, 200.0).astype(np.float16),
        well_screen_weights=well_screen_weights.astype(np.float16),
        well_screen_weights_4=well_screen_weights_4.astype(np.float16),
        w_lon=w_lon_arr,
        w_lat=w_lat_arr,
        w_scr_a=np.clip(w_scr_a_arr, 0.0, 200.0).astype(np.float16),
        w_scr_b=np.clip(w_scr_b_arr, 0.0, 200.0).astype(np.float16),
        aq_mask_50=(aq_ok_l1_50 | aq_ok_l2_50 | aq_ok_l3_50),
        fc_tot_a_kgyr=fc_tot_a_kgyr.astype(np.float32),
        fc_tot_b_kgyr=fc_tot_b_kgyr.astype(np.float32),
        fc_part_a_kgyr=fc_part_a_kgyr.astype(np.float32),
        fc_part_b_kgyr=fc_part_b_kgyr.astype(np.float32),
        fc_bg_load_kgyr=fc_bg_load_kgyr.astype(np.float32),
        year_mid=q_year_mid.astype(np.float32),
        fork_q_local=np.int32(FORK_Q_LOCAL),
        xc_50=xc_50.astype(np.float64),
        yc_50=yc_50.astype(np.float64),
        x_min=np.float64(X_MIN_50),
        x_max=np.float64(X_MAX_50),
        y_min=np.float64(Y_MIN_50),
        y_max=np.float64(Y_MAX_50),
        dx=np.float64(DX_50),
        source_names=np.array(SOURCE_NAMES),
        row_order=np.array("north_to_south"),
    )
    npz_mb = OUT_NPZ.stat().st_size / (1024 ** 2)
    print(f"\nSaved {OUT_NPZ} ({npz_mb:.1f} MB)")

    # 14. Save /srv/work/powjh-water-map/data/gpu_fish_creek_n.json (< 150 KB)
    q36_a_rec = quarterly_a[-1]
    q36_b_rec = quarterly_b[-1]
    q26_rec = quarterly_a[Q_2026_Q4]
    w05_drop_pct = (1.0 - q36_b_rec["w05"] / max(q36_a_rec["w05"], 1)) * 100.0 if q36_a_rec["w05"] > 0 else 0.0
    w_scr05_drop_pct = (1.0 - q36_b_rec["w_scr05"] / max(q36_a_rec["w_scr05"], 1)) * 100.0 if q36_a_rec["w_scr05"] > 0 else 0.0
    w20_drop_pct = (1.0 - q36_b_rec["w20"] / max(q36_a_rec["w20"], 1)) * 100.0 if q36_a_rec["w20"] > 0 else 0.0
    a05_drop_pct = (1.0 - q36_b_rec["a05_km2"] / max(q36_a_rec["a05_km2"], 1e-6)) * 100.0 if q36_a_rec["a05_km2"] > 0 else 0.0
    a20_drop_pct = (1.0 - q36_b_rec["a20_km2"] / max(q36_a_rec["a20_km2"], 1e-6)) * 100.0 if q36_a_rec["a20_km2"] > 0 else 0.0

    payload = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "gpu_device": gpu_name,
        "model_info": {
            "title": "West Bank / Fish Creek Multi-Source Nitrogen (NO3-N) 3D GPU Model",
            "method": "3D GPU Source-Tagged RWPT + Weak IST (NO3-N, 4-Horizon L1a/L1b/L2/L3) with Exact 2026->2036 A/B Fork",
            "grid_3d": [nlay, nrow, ncol],
            "n_quarters": N_QUARTERS,
            "timeline": "1995 Q1 -> 2036 Q4",
            "fork_quarter": "2026 Q1",
            "conc_grid_m": DX_50,
            "conc_grid_shape": [NY_50, NX_50],
            "conc_grid_utm_bbox": [X_MIN_50, Y_MIN_50, X_MAX_50, Y_MAX_50],
            "conc_primary_key": "conc_upper_a / conc_upper_b (max of shallow water-table L1a 0-5 m and normalized alluvial well-screen)",
            "n_particles": N_PARTICLES,
            "dt_days": DT_DAYS,
            "n_steps": n_steps,
            "ambient_bg_no3_mgl": BG_NO3_MGL,
            "f_leach_golf": F_LEACH_GOLF,
            "f_leach_lawn": F_LEACH_LAWN,
            "f_leach_livestock": F_LEACH_LIVESTOCK,
            "seeding_counts": seed_meta,
            "mass_conservation_max_err_pct": round(max_mass_err_pct, 5),
            "transport_ab_s": round(transport_s, 2),
            "peak_vram_gib": round(peak_vram_gib, 2),
            "source_names": SOURCE_NAMES,
            "source_keys": SOURCE_KEYS,
            "scenario_b_mitigation": {
                "septic": "-60% (Wilson / West Bank Phase IV sewer)",
                "tvwsd_uic": "-35% (BNR upgrade to 2.5-3.0 mg/L)",
                "golf_lawns": "-50% (slow-release turf BMPs)",
            },
        },
        "ab_summary_2036": {
            "fc_added_load_a_lb_yr": fc_2036_a["added_load_lb_yr"],
            "fc_added_load_b_lb_yr": fc_2036_b["added_load_lb_yr"],
            "fc_added_reduction_pct": round(fc_drop_added_pct, 1),
            "fc_total_load_a_lb_yr": fc_2036_a["total_load_lb_yr"],
            "fc_total_load_b_lb_yr": fc_2036_b["total_load_lb_yr"],
            "fc_total_reduction_pct": round(fc_drop_total_pct, 1),
            "wells_gt05_a": q36_a_rec["w05"],
            "wells_gt05_b": q36_b_rec["w05"],
            "wells_gt05_reduction_pct": round(w05_drop_pct, 1),
            "wells_screen_gt05_2026": q26_rec["w_scr05"],
            "wells_screen_gt05_a": q36_a_rec["w_scr05"],
            "wells_screen_gt05_b": q36_b_rec["w_scr05"],
            "wells_screen_gt05_reduction_pct": round(w_scr05_drop_pct, 1),
            "wells_gt2_a": q36_a_rec["w20"],
            "wells_gt2_b": q36_b_rec["w20"],
            "wells_gt2_reduction_pct": round(w20_drop_pct, 1),
            "area_gt05_a_km2": q36_a_rec["a05_km2"],
            "area_gt05_b_km2": q36_b_rec["a05_km2"],
            "area_gt05_reduction_pct": round(a05_drop_pct, 1),
            "area_gt2_a_km2": q36_a_rec["a20_km2"],
            "area_gt2_b_km2": q36_b_rec["a20_km2"],
            "area_gt2_reduction_pct": round(a20_drop_pct, 1),
            "wilson_wells_gt05_a": wilson_2036_a["wells_shallow_gt05"],
            "wilson_wells_gt05_b": wilson_2036_b["wells_shallow_gt05"],
            "wilson_wells_gt2_a": wilson_2036_a["wells_shallow_gt20"],
            "wilson_wells_gt2_b": wilson_2036_b["wells_shallow_gt20"],
            "wilson_shallow_mean_a_mgl": wilson_2036_a["shallow_mean_mgl"],
            "wilson_shallow_mean_b_mgl": wilson_2036_b["shallow_mean_mgl"],
        },
        "fish_creek_loads": {
            "sir_2010_2011": fc_2011,
            "today_2026": fc_2026,
            "baseline_2036_a": fc_2036_a,
            "mitigated_2036_b": fc_2036_b,
        },
        "wilson_wells": {
            "today_2026": wilson_2026,
            "baseline_2036_a": wilson_2036_a,
            "mitigated_2036_b": wilson_2036_b,
        },
        "calibration_wells": cal_well_results,
        "caveats": [
            (
                f"Calibrated root-zone leaching fractions (f_leach_golf={F_LEACH_GOLF:.2f}, "
                f"f_leach_lawn={F_LEACH_LAWN:.2f}, f_leach_livestock={F_LEACH_LIVESTOCK:.3f}) are "
                "calibrated within literature ranges rather than directly measured at each parcel; "
                "golf, lawn, and livestock source shares carry corresponding leaching-fraction uncertainty."
            ),
            (
                f"Shallow 0-5 m water-table metrics (w05 / conc_upper L1a: {q26_rec['w05']} parcels in 2026 Q4; "
                f"{q36_a_rec['w05']} Baseline A vs {q36_b_rec['w05']} Mitigated B in 2036 Q4) represent "
                "top-of-aquifer nitrate beneath well parcels and are distinct from actual screened WSEO "
                f"drinking-well intake concentrations (w_scr05, depth-weighted across L1a/L1b/L2/L3 screens: "
                f"{q26_rec['w_scr05']} wells in 2026 Q4; {q36_a_rec['w_scr05']} Baseline A vs "
                f"{q36_b_rec['w_scr05']} Mitigated B in 2036 Q4)."
            ),
            (
                f"Measured instream Fish Creek nitrate (0.037-0.46 mg/L) runs lower than modeled groundwater "
                f"inflow concentration ({fc_2026['gw_inflow_no3_mgl']:.3f} mg/L mean in 2026) during the "
                "growing season because in-channel biological uptake by macrophytes and Cladophora removes "
                "dissolved nitrate after groundwater discharge."
            ),
        ],
        "quarterly_a": quarterly_a,
        "quarterly_b": quarterly_b,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(payload, f, separators=(",", ":"))
    json_kb = OUT_JSON.stat().st_size / 1024.0
    print(f"Saved {OUT_JSON} ({json_kb:.1f} KB)")
    assert json_kb < 150.0, f"JSON exceeded 150 KB: {json_kb:.1f} KB"

    # 15. Render 3-Panel QA PNG
    render_qa_png(
        conc_2026=conc_upper_a[Q_2026_Q4],
        conc_2036_a=conc_upper_a[Q_2036_Q4],
        conc_2036_b=conc_upper_b[-1],
        fc_2026=fc_2026,
        fc_2036_a=fc_2036_a,
        fc_2036_b=fc_2036_b,
        q26=quarterly_a[Q_2026_Q4],
        q36a=q36_a_rec,
        q36b=q36_b_rec,
        cal_wells=cal_wells,
        cal_res=cal_well_results,
        xc_50=xc_50,
        yc_50=yc_50,
        grid=grid,
        transport_s=transport_s,
        peak_vram_gib=peak_vram_gib,
        tr_wgs_utm=tr_wgs_utm,
    )
    print(f"Saved {OUT_PNG} | Total wall time={time.perf_counter() - t_wall0:.2f}s")


def render_qa_png(
    conc_2026: np.ndarray,
    conc_2036_a: np.ndarray,
    conc_2036_b: np.ndarray,
    fc_2026: dict,
    fc_2036_a: dict,
    fc_2036_b: dict,
    q26: dict,
    q36a: dict,
    q36b: dict,
    cal_wells: list[dict],
    cal_res: list[dict],
    xc_50: np.ndarray,
    yc_50: np.ndarray,
    grid,
    transport_s: float,
    peak_vram_gib: float,
    tr_wgs_utm: Transformer,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(18.5, 9.5), dpi=150, constrained_layout=True)
    fig.patch.set_facecolor("#0f172a")

    xc100, yc100 = grid["xc"], grid["yc"]
    butte = grid["butte_mask"]
    riv = grid["riv_cells"]
    riv_x = xc100[riv[:, 1].astype(int)] / 1e3
    riv_y = yc100[riv[:, 0].astype(int)] / 1e3
    riv_g = riv[:, 2].astype(int)

    landmarks = [
        ("Teton Village\n(TVWSD)", -110.8279, 43.5828),
        ("Shooting Star", -110.8220, 43.5700),
        ("Teton Pines", -110.8480, 43.5320),
        ("Aspens\n(APWSD)", -110.8395, 43.5252),
        ("Wilson", -110.8755, 43.4998),
        ("Crescent H", -110.8648, 43.4634),
    ]
    lm_utm = [(n, *tr_wgs_utm.transform(lo, la)) for n, lo, la in landmarks]

    extent = [X_MIN_50 / 1e3, X_MAX_50 / 1e3, Y_MIN_50 / 1e3, Y_MAX_50 / 1e3]
    XX, YY = np.meshgrid(xc_50 / 1e3, yc_50 / 1e3)
    cmap = plt.cm.YlOrRd.copy()
    cmap.set_under((0, 0, 0, 0))

    panels = [
        ("2026 TODAY (2026 Q4)", conc_2026, q26, fc_2026),
        ("2036 Scenario A · Baseline Growth", conc_2036_a, q36a, fc_2036_a),
        ("2036 Scenario B · Mitigated (Sewer+BMP)", conc_2036_b, q36b, fc_2036_b),
    ]

    im = None
    for ax, (title, cgrid, qrec, fcrec) in zip(axes, panels):
        ax.set_facecolor("#111827")
        ax.contourf(xc100 / 1e3, yc100 / 1e3, butte.astype(float), levels=[0.5, 1.5], colors=["#27273a"], alpha=0.85, zorder=1)
        for gid, col, sz in [(1, "#38bdf8", 2.0), (2, "#0284c7", 2.2), (4, "#22d3ee", 2.4)]:
            m = (riv_g == gid)
            ax.scatter(riv_x[m], riv_y[m], s=sz, c=col, alpha=0.7, linewidths=0, zorder=2)

        plot_c = np.where(cgrid >= 0.35, cgrid, np.nan)
        im = ax.imshow(
            plot_c, origin="upper", extent=extent,
            cmap=cmap, norm=LogNorm(vmin=0.35, vmax=12.0), alpha=0.92, zorder=3, interpolation="nearest"
        )
        for lvl, lcol, lw in [(0.5, "#fde68a", 0.8), (2.0, "#fb923c", 1.3), (5.0, "#ffffff", 1.5)]:
            if cgrid.max() >= lvl:
                ax.contour(XX, YY, cgrid, levels=[lvl], colors=[lcol], linewidths=lw, zorder=4)

        for cw, cr in zip(cal_wells, cal_res):
            ax.scatter(cw["x"] / 1e3, cw["y"] / 1e3, s=28, c="#38bdf8", edgecolors="#000", linewidths=0.6, zorder=6)

        for nm, lx, ly in lm_utm:
            ax.scatter(lx / 1e3, ly / 1e3, s=22, c="#f8fafc", marker="+", linewidths=0.9, zorder=5)
            ax.text(lx / 1e3 + 0.25, ly / 1e3, nm, color="#f8fafc", fontsize=7.5, fontweight="bold", zorder=7)

        ax.set_xlim(X_MIN_50 / 1e3, X_MAX_50 / 1e3)
        ax.set_ylim(Y_MIN_50 / 1e3, Y_MAX_50 / 1e3)
        ax.set_aspect("equal")
        ax.set_title(
            f"{title}\nmax={qrec['max_mgl']:.1f} mg/L | >0.5: {qrec['a05_km2']:.2f} km² ({qrec['w05']} w) | "
            f">2: {qrec['a20_km2']:.2f} km² ({qrec['w20']} w) | Fish Cr +{fcrec['added_load_lb_yr']:,.0f} lb/yr",
            color="#f8fafc", fontsize=8.8, pad=8,
        )
        ax.set_xlabel("UTM 12N Easting (km)", color="#cbd5e1", fontsize=8.5)
        ax.set_ylabel("UTM 12N Northing (km)", color="#cbd5e1", fontsize=8.5)
        ax.tick_params(colors="#94a3b8", labelsize=8)
        for sp in ax.spines.values():
            sp.set_color("#334155")

    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), orientation="horizontal", fraction=0.035, pad=0.04, aspect=50)
    cbar.set_label("Upper-Aquifer NO₃-N [mg/L] · Contours: 0.5 (yellow), 2.0 POWJH Human-Impact (orange), 5.0 mg/L (white)", color="#f8fafc", fontsize=9.5)
    cbar.ax.tick_params(colors="#cbd5e1", labelsize=8.5)

    fig.suptitle(
        f"Neon M1: West Bank / Fish Creek Multi-Source NO₃-N (2.4M Particles · 50 m · 1995→2036 A/B · {transport_s:.1f}s, {peak_vram_gib:.1f} GiB VRAM)",
        color="#f8fafc", fontsize=12.0, fontweight="bold",
    )
    fig.savefig(OUT_PNG, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    main()
