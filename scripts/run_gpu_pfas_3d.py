#!/usr/bin/env python3
"""
RTX PRO 5000 Blackwell (sm_120) 2M-Particle 3D RWPT + IST PFAS Transport Model
for Jackson Hole Airport (JAC) -> Wilson -> South Park (1979.00 -> 2036.90).

Loads the full 233-stress-period 3D GPU flow field (gpu_flow_233sp.npz) into VRAM,
tracks 2,000,000 particles in PyTorch FP32 with:
  - Distributed ~690 m JAC west-ramp/apron source (0 surface emissions >= Oct 2023)
  - Vadose percolation + 12% air-water interface (AWI) retention (3-yr half-life)
  - 3D 8-corner trilinear velocity interpolation with inactive-corner masking
  - RK2 midpoint advection with zone-dependent PFAS retardation R(zone)
  - Velocity-aligned Xu & Eckstein 3D dispersion + LaBolle sharp-K reflection
  - Exact continuous-time Markov Mobile <-> Immobile (IST) switching
  - Flux-proportional capture on gaining RIV cells (Q_riv < 0) + south GHB outflow
  - 50 m x 50 m sub-cell ppt (ng/L) concentration grid across 232 quarters

Strict owned outputs:
  - /hd2/cache/powjh-water-map/mf6/gpu/gpu_pfas_3d.npz
  - /hd2/cache/powjh-water-map/mf6/gpu/qa_gpu_pfas.png
  - /srv/work/powjh-water-map/data/gpu_pfas_3d.json
"""

from __future__ import annotations

import json
import math
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
from pyproj import Transformer
from scipy.spatial import cKDTree
import torch

# ---------------------------------------------------------------------------
# Paths (strictly owned outputs)
# ---------------------------------------------------------------------------
FLOW_NPZ = Path("/hd2/cache/powjh-water-map/mf6/gpu/gpu_flow_233sp.npz")
CAL_JSON = Path("/hd2/cache/powjh-water-map/mf6/gpu/gpu_calibration.json")
GRID_NPZ = Path("/hd2/cache/powjh-water-map/mf6/grid_3d.npz")
FORCING_JSON = Path("/hd2/cache/powjh-water-map/mf6/forcing/forcing_quarterly.json")
STORY_JSON = Path("/srv/work/powjh-water-map/data/pfas_airport_story.json")
WELLS_GEOJSON = Path("/srv/work/powjh-water-map/data/wells.geojson")

OUT_NPZ = Path("/hd2/cache/powjh-water-map/mf6/gpu/gpu_pfas_3d.npz")
OUT_PNG = Path("/hd2/cache/powjh-water-map/mf6/gpu/qa_gpu_pfas.png")
OUT_JSON = Path("/srv/work/powjh-water-map/data/gpu_pfas_3d.json")

# ---------------------------------------------------------------------------
# Simulation Constants
# ---------------------------------------------------------------------------
N_PARTICLES = 2_000_000
DT_DAYS = 5.0
SEED = 20260417

# 50 m concentration grid (UTM 12N, north-to-south rows, west-to-east cols)
X_MIN_50 = 508000.0
X_MAX_50 = 528000.0
Y_MIN_50 = 4798000.0
Y_MAX_50 = 4832000.0
DX_50 = 50.0
NX_50 = 400
NY_50 = 680

# Distributed JAC west-ramp / apron source (WGS84, clipped to active Zone 7)
# ~690 m N-S x ~345 m E-W: upgradient ENE of full JH-2..JH-4R west fence,
# strictly south of CT (43.60818N) and strictly west of JH-1 (-110.73397W).
APRON_LAT_MIN = 43.6008
APRON_LAT_MAX = 43.6070
APRON_LON_MIN = -110.7398
APRON_LON_MAX = -110.7355

# Hydrogeologic transport lookup tables by zone (index 0..9)
# ne: Zone 7=0.30, Zones 1-3/8=0.24, Zone 4=0.15, Zone 5=0.10, Zones 6/9=0.05
ZONE_NE = [0.24, 0.24, 0.24, 0.24, 0.15, 0.10, 0.05, 0.30, 0.24, 0.05]
# Retardation R: Zones 1/2/3/7/8=1.4, Zone 4=1.8, Zones 5/6/9=2.0
ZONE_R = [1.4, 1.4, 1.4, 1.4, 1.8, 2.0, 2.0, 1.4, 1.4, 2.0]
# Immobile/mobile ratio beta: 0.18 coarse outwash (1/7/8), 0.25 (2/3), 0.35 finer (4/5/6/9)
ZONE_BETA = [0.20, 0.18, 0.25, 0.25, 0.35, 0.35, 0.35, 0.18, 0.18, 0.35]
# Vadose percolation velocity (m/d)
ZONE_VVAD = [0.8, 0.8, 0.8, 0.8, 0.3, 0.1, 0.1, 1.2, 0.8, 0.1]

K_IM_DAY = 1.0 / 730.0          # IST immobile->mobile rate (2-yr characteristic time)
AWI_FRAC = 0.12                 # 12% retained at vadose air-water interface
AWI_HALF_LIFE_DAYS = 3.0 * 365.25
D_MOL_M2D = 5.0e-5              # molecular diffusion floor (m^2/d)


def build_emission_schedule(quarters: list[dict], dt: float, total_particles: int):
    """Build exact step timeline matching forcing_quarterly.json (232 quarters)."""
    q_starts = np.zeros(len(quarters) + 1, dtype=np.float64)
    q_mids = np.zeros(len(quarters), dtype=np.float64)
    q_year_mid = np.zeros(len(quarters), dtype=np.float64)
    for i, q in enumerate(quarters):
        nd = float(q["ndays"])
        q_starts[i + 1] = q_starts[i] + nd
        q_mids[i] = q_starts[i] + 0.5 * nd
        q_year_mid[i] = float(q["year_mid"])

    total_days = float(q_starts[-1])
    n_steps = int(math.ceil(total_days / dt))
    step_t = (np.arange(n_steps, dtype=np.float64) + 0.5) * dt
    step_q = np.clip(np.searchsorted(q_starts[1:], step_t, side="right"), 0, len(quarters) - 1)
    # Continuous decimal year for each step
    step_year = np.empty(n_steps, dtype=np.float64)
    for s in range(n_steps):
        qi = step_q[s]
        q_len = q_starts[qi + 1] - q_starts[qi]
        frac = (step_t[s] - q_starts[qi]) / max(q_len, 1.0)
        q_y0 = quarters[qi]["year"] + (quarters[qi]["quarter"] - 1) * 0.25
        step_year[s] = q_y0 + 0.25 * frac

    # Relative emission weights: 100% < 2022.00, 35% [2022.00, 2023.75), 0% >= 2023.75
    w = np.zeros(n_steps, dtype=np.float64)
    w[step_year < 2022.0] = 1.0
    w[(step_year >= 2022.0) & (step_year < 2023.75)] = 0.35

    raw = w * (total_particles / w.sum())
    counts = np.floor(raw).astype(np.int64)
    rem = int(total_particles - counts.sum())
    if rem > 0:
        # Distribute remainder to highest fractional parts among active emission steps
        active_idx = np.where(w > 0)[0]
        frac_order = active_idx[np.argsort(-(raw[active_idx] - counts[active_idx]))]
        counts[frac_order[:rem]] += 1

    # Accumulate every step belonging to each quarter (~18 steps = ~91 days)
    # Eliminates Monte Carlo speckle noise and noisy interior till rings
    snap_steps: dict[int, list[int]] = {}
    for s in range(n_steps):
        qi = int(step_q[s])
        snap_steps.setdefault(s, []).append(qi)

    return n_steps, step_t, step_q, step_year, counts, snap_steps, q_year_mid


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

    # 8 corners: (dk, dr, dc)
    v_sum = torch.zeros((cf.shape[0], 3), dtype=torch.float32, device=cf.device)
    w_sum = torch.zeros(cf.shape[0], dtype=torch.float32, device=cf.device)

    for dk, wk in ((0, fz1), (1, fz)):
        off_k = dk * stride_k
        for dr, wr in ((0, fy1), (1, fy)):
            off_kr = off_k + dr * stride_r
            wkr = wk * wr
            for dc, wc in ((0, fx1), (1, fx)):
                idx = base + off_kr + dc
                val = vel_sp[idx]  # (N, 4): vx, vy, vz, act_f
                w = wkr * wc * val[:, 3]
                v_sum.add_(val[:, :3] * w.unsqueeze(1))
                w_sum.add_(w)

    inv_w = 1.0 / w_sum.clamp(min=1e-8)
    vx = v_sum[:, 0] * inv_w
    vy = v_sum[:, 1] * inv_w
    vz = v_sum[:, 2] * inv_w
    return vx, vy, vz


def compute_kf(
    pz: torch.Tensor,
    rc_flat: torch.Tensor,
    z_mid_sp: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute continuous vertical index kf in [0, 5] and nearest layer k_idx."""
    zm = z_mid_sp[rc_flat]  # (N, 6), strictly decreasing
    # Number of midpoints above pz
    k_below = (pz.unsqueeze(1) < zm).sum(dim=1)  # 0..6
    k0 = (k_below - 1).clamp(0, 4)
    z_hi = zm.gather(1, k0.unsqueeze(1)).squeeze(1)
    z_lo = zm.gather(1, (k0 + 1).unsqueeze(1)).squeeze(1)
    fz = ((z_hi - pz) / (z_hi - z_lo).clamp(min=0.1)).clamp(0.0, 1.0)
    kf = k0.float() + fz
    k_idx = torch.round(kf).clamp(0, 5).to(torch.int64)
    return kf, k_idx


def main() -> None:
    t_wall0 = time.perf_counter()
    assert torch.cuda.is_available(), "CUDA GPU is required"
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed(SEED)
    torch.cuda.reset_peak_memory_stats(device)

    print(f"=== Neon GPU-2: 2M-Particle 3D RWPT+IST PFAS Transport ({gpu_name}) ===")

    # 1. Load metadata & static 3D grid
    t_load0 = time.perf_counter()
    with open(FORCING_JSON) as f:
        forcing = json.load(f)
    quarters = forcing["quarters"]
    assert len(quarters) == 232

    with open(CAL_JSON) as f:
        cal_meta = json.load(f)

    with open(STORY_JSON) as f:
        story = json.load(f)
    jac_wells = story["well_validation"]["rows"]

    grid = np.load(GRID_NPZ)
    xc = grid["xc"].astype(np.float64)        # (355,)
    yc = grid["yc"].astype(np.float64)        # (490,)
    top_m = grid["top_m"].astype(np.float32)  # (490, 355)
    botm_m = grid["botm_m"].astype(np.float32)  # (6, 490, 355)
    idomain = grid["idomain"].astype(np.int32)  # (6, 490, 355)
    zone_id = grid["zone_id"].astype(np.int64)  # (6, 490, 355)
    butte_mask = grid["butte_mask"].astype(bool)  # (490, 355)
    riv_cells = grid["riv_cells"]               # (2401, 8)

    nlay, nrow, ncol = botm_m.shape
    x0_grid = float(xc[0])
    y0_grid = float(yc[0])
    dx_grid = float(xc[1] - xc[0])      # +100.0
    dy_grid = float(yc[0] - yc[1])      # +100.0 (north-to-south)
    assert abs(dx_grid - 100.0) < 1e-6 and abs(dy_grid - 100.0) < 1e-6

    # Porosity, retardation, IST beta, vadose speed lookup tensors
    ne_lut = np.array(ZONE_NE, dtype=np.float32)
    r_lut = np.array(ZONE_R, dtype=np.float32)
    beta_lut = np.array(ZONE_BETA, dtype=np.float32)
    vvad_lut = np.array(ZONE_VVAD, dtype=np.float32)

    act_3d = (idomain > 0)
    ne_3d = np.where(act_3d, ne_lut[np.clip(zone_id, 0, 9)], 0.0).astype(np.float32)
    r_3d = r_lut[np.clip(zone_id, 0, 9)].astype(np.float32)
    beta_3d = beta_lut[np.clip(zone_id, 0, 9)].astype(np.float32)
    vvad_2d = vvad_lut[np.clip(zone_id[0], 0, 9)].astype(np.float32)

    # Exact continuous-time Markov IST transition probabilities per 3D cell
    k_mi_3d = beta_3d * K_IM_DAY
    lam_3d = k_mi_3d + K_IM_DAY
    one_minus_exp = 1.0 - np.exp(-lam_3d * DT_DAYS)
    p34_3d = ((k_mi_3d / lam_3d) * one_minus_exp).astype(np.float32)
    p43_3d = ((K_IM_DAY / lam_3d) * one_minus_exp).astype(np.float32)

    # 2. Load 233-SP flow field directly into GPU VRAM (~3.8 GiB)
    flow = np.load(FLOW_NPZ)
    qx_np = flow["qx"]           # (233, 6, 490, 355) float32
    qy_np = flow["qy"]
    qz_np = flow["qz"]
    h_l1_np = flow["h_l1"]       # (233, 490, 355)
    sat_l1_3_np = flow["sat_l1_3"]  # (233, 3, 490, 355)
    q_riv_np = flow["q_riv"]     # (233, 2401)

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
    del h_l1_np, sat_l1_3_np

    # Build (233, 490, 355) q_riv_map and (490, 355) riv_group_map
    riv_r = riv_cells[:, 0].astype(np.int64)
    riv_c = riv_cells[:, 1].astype(np.int64)
    riv_g = riv_cells[:, 2].astype(np.int16)
    q_riv_map_np = np.zeros((233, nrow, ncol), dtype=np.float32)
    q_riv_map_np[:, riv_r, riv_c] = q_riv_np
    q_riv_map = torch.from_numpy(q_riv_map_np).to(device)
    del q_riv_map_np, q_riv_np

    riv_group_map = np.zeros((nrow, ncol), dtype=np.int16)
    riv_group_map[riv_r, riv_c] = riv_g
    riv_group_t = torch.from_numpy(riv_group_map).to(device).reshape(-1)

    # Static grid tensors on GPU
    top_t = torch.from_numpy(top_m).to(device).reshape(-1)
    botm_t = torch.from_numpy(botm_m).to(device).reshape(nlay, -1)  # (6, nrow*ncol)
    act_f_t = torch.from_numpy(act_3d.astype(np.float32)).to(device)  # (6, 490, 355)
    act_flat = act_f_t.reshape(-1) > 0.5
    ne_flat = torch.from_numpy(ne_3d).to(device).reshape(-1).clamp(min=0.05)
    ne_l1_flat = torch.from_numpy(ne_3d[0]).to(device).reshape(-1).clamp(min=0.05)
    zone_flat = torch.from_numpy(zone_id).to(device).reshape(-1)
    is_alluv_flat = (
        (zone_flat == 1) | (zone_flat == 2) | (zone_flat == 3)
        | (zone_flat == 7) | (zone_flat == 8)
    )
    is_bedrock_flat = (zone_flat == 6) | (zone_flat == 9)
    r_flat = torch.from_numpy(r_3d).to(device).reshape(-1)
    p34_flat = torch.from_numpy(p34_3d).to(device).reshape(-1)
    p43_flat = torch.from_numpy(p43_3d).to(device).reshape(-1)
    vvad_flat = torch.from_numpy(vvad_2d).to(device).reshape(-1)

    # Static z_mid for layers 1..5 (layer 0 updated per SP from h_l1)
    z_mid_static = torch.empty((nrow * ncol, nlay), dtype=torch.float32, device=device)
    for k in range(1, nlay):
        z_mid_static[:, k] = 0.5 * (botm_t[k - 1] + botm_t[k])

    t_load_s = time.perf_counter() - t_load0
    vram_load_gib = torch.cuda.memory_allocated(device) / (1024 ** 3)
    print(f"Loaded 233-SP velocity field to GPU in {t_load_s:.2f}s | VRAM={vram_load_gib:.2f} GiB")

    # 3. Build emission schedule & distributed JAC apron source coordinates
    n_steps, step_t, step_q, step_year, emit_counts, snap_steps, q_year_mid = build_emission_schedule(
        quarters, DT_DAYS, N_PARTICLES
    )
    assert int(emit_counts.sum()) == N_PARTICLES
    print(
        f"Timeline: {n_steps} steps (dt={DT_DAYS} d), total emitted={emit_counts.sum():,}, "
        f"last emission year={step_year[np.where(emit_counts > 0)[0][-1]]:.3f}"
    )

    # Project JAC apron source polygon to UTM 12N and pre-sample 2,000,000 birth positions
    # clipped strictly to active Zone 7 cells
    tr_wgs_utm = Transformer.from_crs("EPSG:4326", "EPSG:26912", always_xy=True)
    ax0, ay0 = tr_wgs_utm.transform(APRON_LON_MIN, APRON_LAT_MIN)
    ax1, ay1 = tr_wgs_utm.transform(APRON_LON_MAX, APRON_LAT_MAX)
    print(f"JAC apron UTM box: x=[{ax0:.1f}, {ax1:.1f}] ({ax1-ax0:.0f} m), y=[{ay0:.1f}, {ay1:.1f}] ({ay1-ay0:.0f} m)")

    rng = np.random.default_rng(SEED)
    # Oversample & reject any non-Zone-7 cell
    birth_x = np.empty(N_PARTICLES, dtype=np.float32)
    birth_y = np.empty(N_PARTICLES, dtype=np.float32)
    filled = 0
    while filled < N_PARTICLES:
        need = int((N_PARTICLES - filled) * 1.1) + 1024
        cand_x = rng.uniform(ax0, ax1, size=need)
        cand_y = rng.uniform(ay0, ay1, size=need)
        cc = np.clip(np.round((cand_x - x0_grid) / dx_grid).astype(np.int64), 0, ncol - 1)
        rr = np.clip(np.round((y0_grid - cand_y) / dy_grid).astype(np.int64), 0, nrow - 1)
        ok = (zone_id[1, rr, cc] == 7) & (idomain[1, rr, cc] > 0)
        cand_x, cand_y = cand_x[ok], cand_y[ok]
        take = min(len(cand_x), N_PARTICLES - filled)
        birth_x[filled:filled + take] = cand_x[:take]
        birth_y[filled:filled + take] = cand_y[:take]
        filled += take

    birth_c = np.clip(np.round((birth_x - x0_grid) / dx_grid).astype(np.int64), 0, ncol - 1)
    birth_r = np.clip(np.round((y0_grid - birth_y) / dy_grid).astype(np.int64), 0, nrow - 1)
    birth_z = (top_m[birth_r, birth_c] - 1.2).astype(np.float32)
    birth_awi = (rng.random(N_PARTICLES) < AWI_FRAC)

    # Particle state arrays on GPU
    # states: 0=unborn, 1=vadose active, 2=vadose AWI, 3=mobile sat, 4=immobile IST, 5=river captured, 6=GHB outflow
    px = torch.from_numpy(birth_x).to(device)
    py = torch.from_numpy(birth_y).to(device)
    pz = torch.from_numpy(birth_z).to(device)
    state = torch.zeros(N_PARTICLES, dtype=torch.int8, device=device)
    birth_init_state = torch.from_numpy(np.where(birth_awi, 2, 1).astype(np.int8)).to(device)
    dist_m = torch.full((N_PARTICLES,), 10.0, dtype=torch.float32, device=device)
    cap_riv_group = torch.zeros(N_PARTICLES, dtype=torch.int8, device=device)
    del birth_x, birth_y, birth_z, birth_awi

    # 4. Precompute 50 m grid geometry (dz, ne, botm mapped from 100 m MF6 grid)
    xc_50 = X_MIN_50 + (np.arange(NX_50, dtype=np.float64) + 0.5) * DX_50
    yc_50 = Y_MAX_50 - (np.arange(NY_50, dtype=np.float64) + 0.5) * DX_50
    cc_50_to_100 = np.clip(np.round((xc_50 - x0_grid) / dx_grid).astype(np.int64), 0, ncol - 1)
    rr_50_to_100 = np.clip(np.round((y0_grid - yc_50) / dy_grid).astype(np.int64), 0, nrow - 1)
    RR100, CC100 = np.meshgrid(rr_50_to_100, cc_50_to_100, indexing="ij")

    dz_l2_50 = np.maximum(botm_m[0, RR100, CC100] - botm_m[1, RR100, CC100], 1.0).astype(np.float32)
    dz_l3_50 = np.maximum(botm_m[1, RR100, CC100] - botm_m[2, RR100, CC100], 1.0).astype(np.float32)
    # Floor potable-aquifer reporting porosity at 0.15 so bedrock-margin pockets (ne=0.05)
    # cannot artificially amplify aqueous concentrations by 4.8x over the feeding alluvial aquifer.
    ne_l1_50 = np.maximum(ne_3d[0, RR100, CC100], 0.15).astype(np.float32)
    ne_l2_50 = np.maximum(ne_3d[1, RR100, CC100], 0.15).astype(np.float32)
    ne_l3_50 = np.maximum(ne_3d[2, RR100, CC100], 0.15).astype(np.float32)
    top_50 = top_m[RR100, CC100].astype(np.float32)
    botm0_50 = botm_m[0, RR100, CC100].astype(np.float32)

    # Exclude non-aquifer bedrock butte cells (zone == 9 / butte_mask) and inactive cells from potable supply reporting
    butte_50 = butte_mask[RR100, CC100]
    aq_ok_l1_50 = act_3d[0, RR100, CC100] & (~butte_50) & (zone_id[0, RR100, CC100] != 9)
    aq_ok_l2_50 = act_3d[1, RR100, CC100] & (~butte_50) & (zone_id[1, RR100, CC100] != 9)
    aq_ok_l3_50 = act_3d[2, RR100, CC100] & (~butte_50) & (zone_id[2, RR100, CC100] != 9)

    # Porewater volume (m^3) per 50x50 m cell in L2 and L3
    vpore_l2_50 = (DX_50 * DX_50 * dz_l2_50 * ne_l2_50).astype(np.float32)
    vpore_l3_50 = (DX_50 * DX_50 * dz_l3_50 * ne_l3_50).astype(np.float32)
    # Average L1 saturated thickness & wet mask on 50m grid (mask NaNs and nearly-dry <15% sat / <3m L1 slivers)
    h_l1_50_all_np = np.nan_to_num(flow["h_l1"][1:, RR100, CC100], nan=0.0)  # (232, 680, 400)
    sat_l1_50_all_np = flow["sat_l1_3"][1:, 0, RR100, CC100]  # (232, 680, 400)
    raw_dz1_50_q = h_l1_50_all_np - botm0_50[None, :, :]
    wet_l1_50_q = (sat_l1_50_all_np >= 0.15) & (raw_dz1_50_q >= 3.0) & aq_ok_l1_50[None, :, :]
    dz_l1_50_q = np.clip(raw_dz1_50_q, 3.0, 30.0).astype(np.float32)
    del h_l1_50_all_np, sat_l1_50_all_np, raw_dz1_50_q

    # Precompute 11 USGS JAC well positions in UTM and 50 m grid
    well_meta = []
    for w in jac_wells:
        wx, wy = tr_wgs_utm.transform(w["lon"], w["lat"])
        c100 = int(np.clip(round((wx - x0_grid) / dx_grid), 0, ncol - 1))
        r100 = int(np.clip(round((y0_grid - wy) / dy_grid), 0, nrow - 1))
        c50 = int(np.clip(math.floor((wx - X_MIN_50) / DX_50), 0, NX_50 - 1))
        r50 = int(np.clip(math.floor((Y_MAX_50 - wy) / DX_50), 0, NY_50 - 1))
        depth_m = float(w["depth_ft"]) * 0.3048
        z_bot = float(top_m[r100, c100]) - depth_m
        # Determine screened layer (0=L1, 1=L2, 2=L3)
        if z_bot >= float(botm_m[0, r100, c100]) - 0.5:
            screen_layer = 1  # L1 (shallow 55-65 ft)
        elif z_bot >= float(botm_m[1, r100, c100]) - 0.5:
            screen_layer = 2  # L2 (deep 94-100 ft)
        else:
            screen_layer = 3
        well_meta.append({
            "well_id": w["well_id"],
            "role": w["role"],
            "depth_ft": w["depth_ft"],
            "lat": w["lat"],
            "lon": w["lon"],
            "x": wx,
            "y": wy,
            "r50": r50,
            "c50": c50,
            "r100": r100,
            "c100": c100,
            "screen_layer": screen_layer,
            "observed_pfas": w["observed_pfas"],
        })

    # Accumulation buffers on CPU (quarterly mean particle counts per 50m cell across ALL 3 upper aquifer layers)
    # 232 quarters x 680 x 400
    raw_l1_all = np.zeros((232, NY_50, NX_50), dtype=np.float32)
    raw_l2_all = np.zeros((232, NY_50, NX_50), dtype=np.float32)
    raw_l3_all = np.zeros((232, NY_50, NX_50), dtype=np.float32)
    key_quarters = {
        "2020_Q1": 164,  # Feb 2020 peak monitoring
        "2023_Q4": 179,  # Oct 2023 F3 shutoff
        "2025_Q3": 186,  # Sep 2025 Trihydro residential sampling
        "2026_Q4": 191,  # Dec 2026 TODAY
        "2036_Q4": 231,  # Dec 2036 +10 yr outlook
    }

    # Well raw concentrations (particles/m^3 porewater) for all 232 quarters in L1, L2, L3
    well_raw_l1 = np.zeros((232, len(well_meta)), dtype=np.float32)
    well_raw_l2 = np.zeros((232, len(well_meta)), dtype=np.float32)
    well_raw_l3 = np.zeros((232, len(well_meta)), dtype=np.float32)
    well_x_t = torch.tensor([w["x"] for w in well_meta], dtype=torch.float32, device=device)
    well_y_t = torch.tensor([w["y"] for w in well_meta], dtype=torch.float32, device=device)
    q_snap_counts = np.zeros(232, dtype=np.int32)

    # Quarterly particle state partition stats: mobile(3), immobile(4), vadose+awi(1|2), river(5), ghb(6)
    q_state_fracs = np.zeros((232, 5), dtype=np.float64)
    # Accumulate 2036 Q4 river-capture reach breakdown over exact same Q4 steps as quarterly_summary[-1]
    q231_riv_group_counts = np.zeros(8, dtype=np.float64)

    # GPU per-quarter scratch accumulators for 50m binning (flushed to CPU once per quarter!)
    ncell_50 = NY_50 * NX_50
    gpu_q_l1 = torch.zeros(ncell_50, dtype=torch.float32, device=device)
    gpu_q_l2 = torch.zeros(ncell_50, dtype=torch.float32, device=device)
    gpu_q_l3 = torch.zeros(ncell_50, dtype=torch.float32, device=device)
    gpu_q_w1 = torch.zeros(len(well_meta), dtype=torch.float32, device=device)
    gpu_q_w2 = torch.zeros(len(well_meta), dtype=torch.float32, device=device)
    gpu_q_w3 = torch.zeros(len(well_meta), dtype=torch.float32, device=device)
    p_awi_desorb = float(1.0 - math.exp(-math.log(2.0) * DT_DAYS / AWI_HALF_LIFE_DAYS))

    # -----------------------------------------------------------------------
    # 5. Main GPU 2M-Particle Transport Loop (1979.00 -> 2036.90)
    # -----------------------------------------------------------------------
    torch.cuda.synchronize()
    t_sim0 = time.perf_counter()

    cur_sp = -1
    vel_sp = torch.empty((nlay * nrow * ncol, 4), dtype=torch.float32, device=device)
    vmag_sp = torch.empty((nlay * nrow * ncol,), dtype=torch.float32, device=device)
    z_mid_sp = z_mid_static.clone()
    h_l1_sp = None
    q_riv_sp = None

    n_emitted = 0
    stride_r = ncol
    stride_k = nrow * ncol
    x_lo_dom = x0_grid - 49.0
    x_hi_dom = x0_grid + (ncol - 1) * dx_grid + 49.0
    y_lo_dom = y0_grid - (nrow - 1) * dy_grid - 49.0
    y_hi_dom = y0_grid + 49.0

    with torch.no_grad():
        for step in range(n_steps):
            qi = int(step_q[step])
            sp = qi + 1  # SP 1..232 in 0-based gpu_flow_233sp.npz (SP 0 is steady-state)

            # Pack contiguous L2-cache-friendly velocity & z_mid slices on SP change
            if sp != cur_sp:
                cur_sp = sp
                vx_s = vx_all[sp]
                vy_s = vy_all[sp]
                vz_s = vz_all[sp]
                # Mask dry L1 cells from interpolation weight
                act_s = act_f_t.clone()
                act_s[0] = act_s[0] * (sat_l1_3_all[sp, 0] > 1e-3).float()
                vel_sp[:, 0] = vx_s.reshape(-1)
                vel_sp[:, 1] = vy_s.reshape(-1)
                vel_sp[:, 2] = vz_s.reshape(-1)
                vel_sp[:, 3] = act_s.reshape(-1)
                vmag_sp = torch.sqrt(vel_sp[:, 0] ** 2 + vel_sp[:, 1] ** 2 + vel_sp[:, 2] ** 2)

                h_l1_sp = h_l1_all[sp].reshape(-1)
                q_riv_sp = q_riv_map[sp].reshape(-1)
                z_wt_clamped = torch.minimum(top_t, torch.maximum(h_l1_sp, botm_t[0] + 0.2))
                z_mid_sp[:, 0] = 0.5 * (z_wt_clamped + botm_t[0])

            # Emit new particles for this step
            n_new = int(emit_counts[step])
            if n_new > 0:
                state[n_emitted:n_emitted + n_new] = birth_init_state[n_emitted:n_emitted + n_new]
                n_emitted += n_new

            if n_emitted == 0:
                continue

            # Slice active universe [:n_emitted]
            st = state[:n_emitted]
            x = px[:n_emitted]
            y = py[:n_emitted]
            z = pz[:n_emitted]
            L = dist_m[:n_emitted]

            # (A) Vadose AWI desorption: state 2 -> state 1
            m2 = (st == 2)
            if m2.any():
                u2 = torch.rand(int(m2.sum().item()), device=device)
                desorb_idx = torch.nonzero(m2, as_tuple=False).squeeze(1)[u2 < p_awi_desorb]
                if desorb_idx.numel() > 0:
                    st[desorb_idx] = 1

            # (B) Vadose active percolation: state 1 -> moves down at v_vad -> state 3 at h_l1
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
                    # Enter upper saturated gravel mixing zone spanning lower L1 + upper/mid L2
                    # (0..14 m below water table, bounded above botm[1] + 2 m)
                    dz_avail = (hit_wt - botm_t[1, hit_rc] - 2.0).clamp(min=2.0, max=14.0)
                    z_enter = hit_wt - torch.rand(hit_idx.shape[0], device=device) * dz_avail
                    z[hit_idx] = z_enter
                    st[hit_idx] = 3
                if (~hit).any():
                    z[idx1[~hit]] = z_new1[~hit]

            # (C) Mobile saturated transport: state 3 (RK2 + Xu & Eckstein + boundaries + RIV)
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
                R1 = r_flat[flat1]
                inv_R1 = 1.0 / R1
                half_dt = 0.5 * DT_DAYS

                # RK2 Midpoint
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

                # Xu & Eckstein (1995) scale-dependent dispersivities
                logL = torch.log10(L3_new.clamp(min=10.0))
                alpha_L = (0.83 * torch.pow(logL, 2.414)).clamp(3.0, 30.0)
                alpha_TH = 0.10 * alpha_L
                alpha_TV = 0.01 * alpha_L

                dm2 = 2.0 * D_MOL_M2D * DT_DAYS
                sL = torch.sqrt(2.0 * alpha_L * step_d + dm2)
                sTH = torch.sqrt(2.0 * alpha_TH * step_d + dm2)
                sTV = torch.sqrt(2.0 * alpha_TV * step_d + dm2)

                # Orthonormal 3D velocity-aligned frame (e1, e2, e3)
                inv_vm = torch.where(vmag > 1e-7, 1.0 / vmag.clamp(min=1e-7), torch.zeros_like(vmag))
                inv_vh = torch.where(vh > 1e-7, 1.0 / vh.clamp(min=1e-7), torch.zeros_like(vh))
                e1x = torch.where(vmag > 1e-7, vxe * inv_vm, torch.ones_like(vxe))
                e1y = torch.where(vmag > 1e-7, vye * inv_vm, torch.zeros_like(vye))
                e1z = torch.where(vmag > 1e-7, vze * inv_vm, torch.zeros_like(vze))

                e2x = torch.where(vh > 1e-7, -vye * inv_vh, torch.zeros_like(vxe))
                e2y = torch.where(vh > 1e-7, vxe * inv_vh, torch.ones_like(vye))
                # e2z = 0
                e3x = -e1z * e2y
                e3y = e1z * e2x
                e3z = e1x * e2y - e1y * e2x

                z1 = torch.randn(n3, device=device) * sL
                z2 = torch.randn(n3, device=device) * sTH
                z3_r = torch.randn(n3, device=device) * sTV

                dx_disp = z1 * e1x + z2 * e2x + z3_r * e3x
                dy_disp = z1 * e1y + z2 * e2y + z3_r * e3y
                dz_disp = z1 * e1z + z3_r * e3z

                # Proposed advective + dispersive position
                xa = x3 + dx_adv
                ya = y3 + dy_adv
                za = z3 + dz_adv
                xn = xa + dx_disp
                yn = ya + dy_disp
                zn = za + dz_disp

                # Full-step sharp-K / porosity transition rejection (prevents advective & dispersive overshoot into zone 6/9 bedrock walls)
                cn = torch.round((xn - x0_grid) / dx_grid).clamp(0, ncol - 1).to(torch.int64)
                rn = torch.round((y0_grid - yn) / dy_grid).clamp(0, nrow - 1).to(torch.int64)
                rcn = rn * ncol + cn
                _, kn = compute_kf(zn, rcn, z_mid_sp)
                flat_n = kn * stride_k + rcn

                v_old_cell = vmag_sp[flat1]
                v_new_cell = vmag_sp[flat_n]
                flux_old = v_old_cell * ne_flat[flat1]
                flux_new = v_new_cell * ne_flat[flat_n]
                flux_ratio = flux_new / flux_old.clamp(min=1e-9)

                alluv_to_bedrock = (~is_bedrock_flat[flat1]) & is_bedrock_flat[flat_n]
                sharp_drop = alluv_to_bedrock | (flux_ratio < 0.25)
                if sharp_drop.any():
                    p_acc = torch.sqrt(flux_ratio.clamp(0.0, 1.0)).clamp(max=1.0)
                    reject = sharp_drop & (torch.rand(n3, device=device) > p_acc)
                    if reject.any():
                        # Try tangential slide along x-only or y-only on the high-K/non-bedrock side
                        # so particles glide cleanly along oblique bedrock/till walls instead of stalling
                        # in dead-end corners; revert fully to (x3, y3, z3) if neither tangential move is open.
                        cx_k = torch.round((xn - x0_grid) / dx_grid).clamp(0, ncol - 1).to(torch.int64)
                        ry_k = torch.round((y0_grid - yn) / dy_grid).clamp(0, nrow - 1).to(torch.int64)
                        flat_xk = k1_i * stride_k + r1_i * ncol + cx_k
                        flat_yk = k1_i * stride_k + ry_k * ncol + c1_i
                        fx_ok = (
                            (~is_bedrock_flat[flat_xk])
                            & ((vmag_sp[flat_xk] * ne_flat[flat_xk]) >= 0.25 * flux_old)
                        )
                        fy_ok = (
                            (~is_bedrock_flat[flat_yk])
                            & ((vmag_sp[flat_yk] * ne_flat[flat_yk]) >= 0.25 * flux_old)
                        )
                        # Prefer x-slide if valid, else y-slide if valid, else clean full revert to (x3, y3, z3)
                        xn_r = torch.where(fx_ok, xn, x3)
                        yn_r = torch.where(fx_ok, y3, torch.where(fy_ok, yn, y3))
                        zn_r = z3
                        stalled = reject & (~fx_ok) & (~fy_ok)
                        xn = torch.where(reject, xn_r, xn)
                        yn = torch.where(reject, yn_r, yn)
                        zn = torch.where(reject, zn_r, zn)
                        L3_new = torch.where(stalled, L3, L3_new)

                # Inactive / out-of-domain horizontal boundary reflection
                oob = (xn < x_lo_dom) | (xn > x_hi_dom) | (yn < y_lo_dom) | (yn > y_hi_dom)
                cn2 = torch.round((xn - x0_grid) / dx_grid).clamp(0, ncol - 1).to(torch.int64)
                rn2 = torch.round((y0_grid - yn) / dy_grid).clamp(0, nrow - 1).to(torch.int64)
                rcn2 = rn2 * ncol + cn2
                _, kn2 = compute_kf(zn, rcn2, z_mid_sp)
                inact = oob | (~act_flat[kn2 * stride_k + rcn2])
                if inact.any():
                    # Try sliding x-only or y-only before full revert
                    cx_try = torch.round((xn - x0_grid) / dx_grid).clamp(0, ncol - 1).to(torch.int64)
                    rc_x = r1_i * ncol + cx_try
                    ok_x = (xn >= x_lo_dom) & (xn <= x_hi_dom) & act_flat[k1_i * stride_k + rc_x]
                    ry_try = torch.round((y0_grid - yn) / dy_grid).clamp(0, nrow - 1).to(torch.int64)
                    rc_y = ry_try * ncol + c1_i
                    ok_y = (yn >= y_lo_dom) & (yn <= y_hi_dom) & act_flat[k1_i * stride_k + rc_y]

                    xn = torch.where(inact & (~ok_x), x3, xn)
                    yn = torch.where(inact & (~ok_y), y3, yn)
                    # Recompute cell index
                    cn2 = torch.round((xn - x0_grid) / dx_grid).clamp(0, ncol - 1).to(torch.int64)
                    rn2 = torch.round((y0_grid - yn) / dy_grid).clamp(0, nrow - 1).to(torch.int64)
                    rcn2 = rn2 * ncol + cn2

                # Vertical reflection at water table / land surface and bedrock base
                z_top_cap = torch.minimum(top_t[rcn2], torch.maximum(h_l1_sp[rcn2], botm_t[0, rcn2] + 0.2))
                z_bot_cap = botm_t[5, rcn2] + 0.5
                over_top = zn > z_top_cap
                if over_top.any():
                    zn = torch.where(over_top, (2.0 * z_top_cap - zn).clamp(min=z_bot_cap, max=z_top_cap), zn)
                under_bot = zn < z_bot_cap
                if under_bot.any():
                    zn = torch.where(under_bot, (2.0 * z_bot_cap - zn).clamp(min=z_bot_cap, max=z_top_cap), zn)

                # Write updated positions & travel distance
                x[idx3] = xn
                y[idx3] = yn
                z[idx3] = zn
                L[idx3] = L3_new

                # Gaining RIV capture (ONLY Q_riv < 0 in shallow Layer 1):
                # - On net-gaining regional discharge reaches (snake_lower, fish_creek, flat_creek),
                #   capture across saturated Layer 1 (z >= botm[0]) at flux-proportional rate.
                # - On net-losing upper reaches (snake_upper, gros_ventre, hoback), restrict capture
                #   to particles exfiltrating directly into the shallow 3 m riverbed (z >= z_top_cap - 3 m)
                #   so deep L2/L3 plume stays in the aquifer past the losing upper Snake River.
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
                    # Attenuate below Layer 1 base on gaining reaches and on local upper-reach seeps
                    p_cap = torch.where(is_gaining_reach, torch.where(zn >= b0_p, p_cap, 0.30 * p_cap), 0.25 * p_cap)
                    captured = in_gain_riv & (torch.rand(n3, device=device) < p_cap)
                    if captured.any():
                        cap_idx = idx3[captured]
                        st[cap_idx] = 5
                        cap_riv_group[cap_idx] = rg_p[captured].to(torch.int8)

                # South GHB outflow capture (row >= 488)
                out_s = (rn2 >= 488) & (st[idx3] == 3)
                if out_s.any():
                    st[idx3[out_s]] = 6

            # (D) Exact continuous-time Markov IST switching (state 3 <-> state 4)
            # Only switch particles currently in state 3 or 4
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

            # (E) Bin mobile particles (state == 3) onto 50 m x 50 m grid across full quarter (~18 steps)
            if step in snap_steps:
                q_snap = qi
                q_snap_counts[q_snap] += 1
                mob_idx = torch.nonzero(st == 3, as_tuple=False).squeeze(1)
                # Record particle budget fractions (averaged over full quarter)
                inv_em = 1.0 / max(n_emitted, 1)
                q_state_fracs[q_snap, 0] += float(mob_idx.numel()) * inv_em
                q_state_fracs[q_snap, 1] += float((st == 4).sum().item()) * inv_em
                q_state_fracs[q_snap, 2] += float(((st == 1) | (st == 2)).sum().item()) * inv_em
                q_state_fracs[q_snap, 3] += float((st == 5).sum().item()) * inv_em
                q_state_fracs[q_snap, 4] += float((st == 6).sum().item()) * inv_em

                if q_snap == 231:
                    cg_hist = torch.bincount(cap_riv_group[:n_emitted].to(torch.int64), minlength=8).cpu().numpy()
                    q231_riv_group_counts += cg_hist.astype(np.float64) * inv_em

                if mob_idx.numel() > 0:
                    xm_b = x[mob_idx]
                    ym_b = y[mob_idx]
                    zm_b = z[mob_idx]

                    in_box = (
                        (xm_b >= X_MIN_50) & (xm_b < X_MAX_50)
                        & (ym_b >= Y_MIN_50) & (ym_b < Y_MAX_50)
                    )
                    if in_box.any():
                        xm_b = xm_b[in_box]
                        ym_b = ym_b[in_box]
                        zm_b = zm_b[in_box]

                        c50 = torch.floor((xm_b - X_MIN_50) / DX_50).to(torch.int64)
                        r50 = torch.floor((Y_MAX_50 - ym_b) / DX_50).to(torch.int64)
                        cell50 = r50 * NX_50 + c50

                        # Map particle to MF6 layer boundaries at its 100 m cell
                        c100_b = torch.round((xm_b - x0_grid) / dx_grid).clamp(0, ncol - 1).to(torch.int64)
                        r100_b = torch.round((y0_grid - ym_b) / dy_grid).clamp(0, nrow - 1).to(torch.int64)
                        rc100_b = r100_b * ncol + c100_b
                        b0_b = botm_t[0, rc100_b]
                        b1_b = botm_t[1, rc100_b]
                        b2_b = botm_t[2, rc100_b]

                        is_l1 = (zm_b >= b0_b)
                        is_l2 = (zm_b < b0_b) & (zm_b >= b1_b)
                        is_l3 = (zm_b < b1_b) & (zm_b >= b2_b)

                        gpu_q_l1.add_(torch.bincount(cell50[is_l1], minlength=ncell_50).float())
                        gpu_q_l2.add_(torch.bincount(cell50[is_l2], minlength=ncell_50).float())
                        gpu_q_l3.add_(torch.bincount(cell50[is_l3], minlength=ncell_50).float())

                        # Direct 75 m radius cylindrical sampling at all 11 USGS JAC wells (zero grid-alignment bias)
                        in_jac = (xm_b >= 520200.0) & (xm_b <= 522000.0) & (ym_b >= 4826600.0) & (ym_b <= 4829200.0)
                        if in_jac.any():
                            xj = xm_b[in_jac]
                            yj = ym_b[in_jac]
                            l1j = is_l1[in_jac]
                            l2j = is_l2[in_jac]
                            l3j = is_l3[in_jac]
                            d2_w = (xj.unsqueeze(0) - well_x_t.unsqueeze(1)) ** 2 + (yj.unsqueeze(0) - well_y_t.unsqueeze(1)) ** 2
                            in_r = d2_w <= (75.0 ** 2)
                            gpu_q_w1.add_((in_r & l1j.unsqueeze(0)).sum(dim=1).float())
                            gpu_q_w2.add_((in_r & l2j.unsqueeze(0)).sum(dim=1).float())
                            gpu_q_w3.add_((in_r & l3j.unsqueeze(0)).sum(dim=1).float())

                # Flush GPU quarter buffers to CPU once at end of each quarter
                is_q_end = (step == n_steps - 1) or (int(step_q[step + 1]) != q_snap)
                if is_q_end:
                    raw_l1_all[q_snap] = gpu_q_l1.reshape(NY_50, NX_50).cpu().numpy()
                    raw_l2_all[q_snap] = gpu_q_l2.reshape(NY_50, NX_50).cpu().numpy()
                    raw_l3_all[q_snap] = gpu_q_l3.reshape(NY_50, NX_50).cpu().numpy()
                    well_raw_l1[q_snap] = gpu_q_w1.cpu().numpy()
                    well_raw_l2[q_snap] = gpu_q_w2.cpu().numpy()
                    well_raw_l3[q_snap] = gpu_q_w3.cpu().numpy()
                    gpu_q_l1.zero_()
                    gpu_q_l2.zero_()
                    gpu_q_l3.zero_()
                    gpu_q_w1.zero_()
                    gpu_q_w2.zero_()
                    gpu_q_w3.zero_()

            if (step + 1) % 700 == 0 or step == n_steps - 1:
                torch.cuda.synchronize()
                el = time.perf_counter() - t_sim0
                n_mob = int((st == 3).sum().item())
                n_imm = int((st == 4).sum().item())
                n_riv = int((st == 5).sum().item())
                print(
                    f"  step {step+1:4d}/{n_steps} (yr {step_year[step]:7.2f}) | "
                    f"emit={n_emitted:7,d} mob={n_mob:7,d} imm={n_imm:6,d} riv={n_riv:6,d} | {el:.2f}s"
                )

    torch.cuda.synchronize()
    transport_s = time.perf_counter() - t_sim0
    peak_vram_gib = torch.cuda.max_memory_allocated(device) / (1024 ** 3)

    # River capture breakdown by river group averaged over exact 2036 Q4 snapshot steps
    # (matches quarterly_summary[-1]["pct_river_captured"] identically!)
    riv_group_names = {
        1: "snake_upper",
        2: "snake_lower",
        3: "gros_ventre",
        4: "fish_creek",
        5: "flat_creek_upper",
        6: "flat_creek_lower",
        7: "hoback",
    }
    q231_n = max(int(q_snap_counts[231]), 1)
    riv_capture_by_group = {
        name: round(100.0 * float(q231_riv_group_counts[gid]) / q231_n, 3)
        for gid, name in riv_group_names.items()
    }
    ghb_outflow_2036_pct = round(100.0 * float(q_state_fracs[231, 4]) / q231_n, 3)
    print(f"GPU 2M-particle transport complete in {transport_s:.2f}s | Peak VRAM={peak_vram_gib:.2f} GiB")
    print(
        f"2036 Q4 river capture by group (% of 2M): {riv_capture_by_group} "
        f"(sum={sum(riv_capture_by_group.values()):.3f}%, south_ghb={ghb_outflow_2036_pct:.3f}%)"
    )

    # -----------------------------------------------------------------------
    # 6. Normalize quarterly counts -> raw particles / m^3 porewater & calibrate ONE scalar M_part
    # -----------------------------------------------------------------------
    q_div = np.maximum(q_snap_counts, 1).astype(np.float32)
    q_state_fracs /= q_div[:, None]
    raw_l1_all /= q_div[:, None, None]
    raw_l2_all /= q_div[:, None, None]
    raw_l3_all /= q_div[:, None, None]

    # Convert particle count per 50x50 m cell to raw particles / m^3 porewater
    # Mask non-aquifer bedrock butte cells (zone == 9 / butte_mask), inactive cells, and dry L1 cells
    vpore_l1_50_q = (DX_50 * DX_50 * dz_l1_50_q * ne_l1_50[None, :, :]).astype(np.float32)
    conc_l1_raw = np.where(wet_l1_50_q, raw_l1_all / vpore_l1_50_q, 0.0).astype(np.float32)
    conc_l2_raw = np.where(aq_ok_l2_50[None, :, :], raw_l2_all / vpore_l2_50[None, :, :], 0.0).astype(np.float32)
    conc_l3_raw = np.where(aq_ok_l3_50[None, :, :], raw_l3_all / vpore_l3_50[None, :, :], 0.0).astype(np.float32)
    del vpore_l1_50_q, wet_l1_50_q

    # Convert well 75m-radius cylinder counts to raw particles / m^3 porewater
    area_cyl = math.pi * (75.0 ** 2)
    well_raw_l1 /= q_div[:, None]
    well_raw_l2 /= q_div[:, None]
    well_raw_l3 /= q_div[:, None]
    for wi, wm in enumerate(well_meta):
        r100, c100 = wm["r100"], wm["c100"]
        dz1_w = np.clip(flow["h_l1"][1:, r100, c100] - botm_m[0, r100, c100], 2.0, 30.0)
        dz2_w = max(float(botm_m[0, r100, c100] - botm_m[1, r100, c100]), 1.0)
        dz3_w = max(float(botm_m[1, r100, c100] - botm_m[2, r100, c100]), 1.0)
        well_raw_l1[:, wi] /= (area_cyl * dz1_w * max(float(ne_3d[0, r100, c100]), 0.05))
        well_raw_l2[:, wi] /= (area_cyl * dz2_w * max(float(ne_3d[1, r100, c100]), 0.05))
        well_raw_l3[:, wi] /= (area_cyl * dz3_w * max(float(ne_3d[2, r100, c100]), 0.05))

    # Calibrate ONE global historical AFFF source-mass scalar M_part (ug per particle; 1 ug/m^3 = 1 ng/L = 1 ppt)
    # Use Feb 2020 (q=164, 2020 Q1) quantitative USGS/JAC anchors:
    #   JH-3 (L1) = 382 ppt, JH-2 (L1) = 117 ppt, JH-1.5R (L1) = 105 ppt (mid of 21-190), JH-1.5D (L2) = 43 ppt
    q2020 = key_quarters["2020_Q1"]
    q2025 = key_quarters["2025_Q3"]
    q2026 = key_quarters["2026_Q4"]
    q2036 = key_quarters["2036_Q4"]

    idx_by_id = {w["well_id"]: i for i, w in enumerate(well_meta)}
    # Evaluate raw values at quantitative anchors
    def well_raw_at(wid: str, qi: int) -> float:
        i = idx_by_id[wid]
        sl = well_meta[i]["screen_layer"]
        if sl == 1:
            return float(well_raw_l1[qi, i])
        elif sl == 2:
            return float(well_raw_l2[qi, i])
        return float(well_raw_l3[qi, i])

    anchor_pairs = [
        ("JH-3", 382.0, 2.5),
        ("JH-2", 117.0, 1.0),
        ("JH-1.5R", 150.0, 0.8),
        ("JH-1.5D", 43.0, 1.5),
    ]
    log_num = 0.0
    log_den = 0.0
    print("\nRaw 2020 Q1 well particle densities (particles/m^3 porewater):")
    for wi, wm in enumerate(well_meta):
        print(
            f"  {wm['well_id']:20s} (L{wm['screen_layer']}): "
            f"L1={well_raw_l1[q2020, wi]:.5f}  L2={well_raw_l2[q2020, wi]:.5f}  L3={well_raw_l3[q2020, wi]:.5f}"
        )

    for wid, obs_ppt, wt in anchor_pairs:
        rv = well_raw_at(wid, q2020)
        if rv > 1e-8:
            log_num += wt * math.log(obs_ppt / rv)
            log_den += wt
    m_part_ug = math.exp(log_num / max(log_den, 1e-8))
    total_pfos_kg = N_PARTICLES * m_part_ug * 1e-9
    print(f"\nCalibrated global M_part = {m_part_ug:.2f} ug/particle (1 ug/m^3 = 1 ppt)")
    print(f"Implied cumulative 1979-2023 AFFF PFOS mass released = {total_pfos_kg:.2f} kg")

    # Apply global M_part to concentration grids (apples-to-apples L1-L3 upper drinking-water aquifer)
    conc_l1_ppt = conc_l1_raw * m_part_ug
    conc_l2_ppt = conc_l2_raw * m_part_ug
    conc_l3_ppt = conc_l3_raw * m_part_ug
    conc_l2_l3_max_ppt = np.maximum(conc_l2_ppt, conc_l3_ppt)
    conc_l1_l2_l3_max_ppt = np.maximum(conc_l1_ppt, conc_l2_l3_max_ppt)
    conc_l1_key_ppt = {k: conc_l1_ppt[qi] for k, qi in key_quarters.items()}

    # -----------------------------------------------------------------------
    # 7. 11-Well Verification & Sep 2025 Downgradient Residential Corridor
    # -----------------------------------------------------------------------
    well_verification_11 = []
    print("\n=== 11 USGS JAC Verification Wells (Single Global M_part) ===")
    for wi, wm in enumerate(well_meta):
        sl = wm["screen_layer"]
        arr = well_raw_l1[:, wi] if sl == 1 else (well_raw_l2[:, wi] if sl == 2 else well_raw_l3[:, wi])
        c2020 = float(arr[q2020] * m_part_ug)
        c2025 = float(arr[q2025] * m_part_ug)
        c2036 = float(arr[q2036] * m_part_ug)
        # Also compute L2 value at well for reference
        c2020_l2 = float(well_raw_l2[q2020, wi] * m_part_ug)

        obs_str = wm["observed_pfas"]
        is_nd_ctrl = any(tok in wm["well_id"] for tok in ("CT", "JH-1 (", "JH-DI1")) or wm["well_id"] == "JH-1"
        if is_nd_ctrl:
            verdict = "PASS (ND < 0.5 ppt)" if c2020 < 0.5 else f"WARN ({c2020:.1f} ppt)"
        else:
            verdict = "PASS (Direct Hit > 4 ppt)" if c2020 >= 4.0 else f"LOW ({c2020:.1f} ppt)"

        print(
            f"  {wm['well_id']:20s} L{sl} | obs={obs_str:38s} | "
            f"2020={c2020:6.1f} (L2:{c2020_l2:5.1f}) | 2025={c2025:5.1f} | 2036={c2036:4.1f} | {verdict}"
        )
        well_verification_11.append({
            "well_id": wm["well_id"],
            "role": wm["role"],
            "lat": wm["lat"],
            "lon": wm["lon"],
            "depth_ft": wm["depth_ft"],
            "layer": f"L{sl}",
            "observed_ppt": obs_str,
            "gpu_2020_ppt": round(c2020, 2),
            "gpu_2020_l2_ppt": round(c2020_l2, 2),
            "gpu_2025_ppt": round(c2025, 2),
            "gpu_2036_ppt": round(c2036, 2),
            "verdict": verdict,
        })

    # Load WSEO wells inside 50 m grid for quarterly wells_gt4ppt, Sep 2025 corridor check,
    # and local drinking-water well screen-depth layer weights (w1, w2, w3).
    with open(WELLS_GEOJSON) as f:
        wseo_geo = json.load(f)
    w_r50, w_c50, w_x, w_y = [], [], [], []
    dw_xy, dw_w123 = [], []
    xc_100 = grid["xc"].astype(np.float64)
    yc_100 = grid["yc"].astype(np.float64)
    for feat in wseo_geo["features"]:
        lon, lat = feat["geometry"]["coordinates"][:2]
        props = feat.get("properties") or {}
        wx, wy = tr_wgs_utm.transform(lon, lat)
        if X_MIN_50 <= wx < X_MAX_50 and Y_MIN_50 <= wy < Y_MAX_50:
            w_c50.append(int(math.floor((wx - X_MIN_50) / DX_50)))
            w_r50.append(int(math.floor((Y_MAX_50 - wy) / DX_50)))
            w_x.append(wx)
            w_y.append(wy)

        # Collect DOM/MUN/PUB drinking wells with valid reported depth to build the valley-wide
        # expected well-screen layer weight field (L1, L2, L3 overlap over bottom 15 ft screen)
        uses_str = str(props.get("uses") or "").upper()
        td_ft = props.get("total_depth_ft")
        if any(k in uses_str for k in ("DOM", "MUN", "PUB")) and td_ft is not None:
            try:
                td_val = float(td_ft)
            except (TypeError, ValueError):
                td_val = -1.0
            if 10.0 <= td_val <= 500.0:
                cg = int(np.argmin(np.abs(xc_100 - wx)))
                rg = int(np.argmin(np.abs(yc_100 - wy)))
                z_top_cell = float(top_m[rg, cg])
                z_bot = z_top_cell - td_val * 0.3048
                z_top = z_top_cell - max(0.0, td_val - 15.0) * 0.3048
                o1 = max(0.0, min(z_top, z_top_cell) - max(z_bot, float(botm_m[0, rg, cg])))
                o2 = max(0.0, min(z_top, float(botm_m[0, rg, cg])) - max(z_bot, float(botm_m[1, rg, cg])))
                o3 = max(0.0, min(z_top, float(botm_m[1, rg, cg])) - max(z_bot, float(botm_m[2, rg, cg])))
                scr_len = max(1e-6, z_top - z_bot)
                # Fractions of screen in L1, L2, L3 (wells deeper than L3 have sum < 1 -> lower upper-aquifer weight)
                dw_xy.append((wx, wy))
                dw_w123.append((o1 / scr_len, o2 / scr_len, o3 / scr_len))

    w_r50 = np.array(w_r50, dtype=np.int64)
    w_c50 = np.array(w_c50, dtype=np.int64)
    w_x = np.array(w_x, dtype=np.float64)
    w_y = np.array(w_y, dtype=np.float64)

    # Interpolate smooth local drinking-well screen weights (w1, w2, w3) on the 50 m grid
    XX_50, YY_50 = np.meshgrid(xc_50, yc_50)
    dw_xy_arr = np.array(dw_xy, dtype=np.float64)
    dw_w_arr = np.array(dw_w123, dtype=np.float32)
    tree = cKDTree(dw_xy_arr)
    q_pts = np.column_stack([XX_50.ravel(), YY_50.ravel()])
    dists, idxs = tree.query(q_pts, k=20)
    # Gaussian kernel (sigma = 600 m) with mild distance floor so sparse areas keep smooth local depth
    kern = np.exp(-0.5 * (dists / 600.0) ** 2) + 1e-3 / (1.0 + (dists / 600.0) ** 2)
    kern /= kern.sum(axis=1, keepdims=True)
    w_grid_flat = np.einsum("ij,ijk->ik", kern.astype(np.float32), dw_w_arr[idxs])
    well_screen_weights = w_grid_flat.T.reshape(3, NY_50, NX_50).astype(np.float32)  # (3, 680, 400)
    conc_well_screen_ppt = (
        well_screen_weights[0][None, :, :] * conc_l1_ppt
        + well_screen_weights[1][None, :, :] * conc_l2_ppt
        + well_screen_weights[2][None, :, :] * conc_l3_ppt
    ).astype(np.float32)
    print(
        f"Built local well-screen PFAS grid from {len(dw_xy_arr)} drinking wells: "
        f"mean weights L1={well_screen_weights[0].mean():.2f}, "
        f"L2={well_screen_weights[1].mean():.2f}, L3={well_screen_weights[2].mean():.2f}"
    )
    for kname in ("2020_Q1", "2023_Q4", "2026_Q4", "2036_Q4"):
        qi_k = key_quarters[kname]
        ws_k = conc_well_screen_ppt[qi_k]
        print(
            f"  [WELL-SCREEN] {kname}: max={ws_k.max():.1f} ppt | "
            f">0.5:{(ws_k>=0.5).sum()*0.0025:.2f} km² | >4:{(ws_k>=4.0).sum()*0.0025:.2f} km² | "
            f">40:{(ws_k>=40.0).sum()*0.0025:.3f} km²"
        )

    # Residential corridor 0.5..3.5 mi SW of JAC (Trap Club Rd -> JH Golf & Tennis -> GV)
    jx_c, jy_c = tr_wgs_utm.transform(-110.737, 43.603)
    w_dist_mi = np.hypot(w_x - jx_c, w_y - jy_c) / 1609.344
    w_az = (np.degrees(np.arctan2(w_x - jx_c, w_y - jy_c)) + 360.0) % 360.0
    res_mask = (w_dist_mi >= 0.5) & (w_dist_mi <= 3.5) & (w_az >= 200.0) & (w_az <= 245.0)

    c_2025_res = conc_l1_l2_l3_max_ppt[q2025, w_r50[res_mask], w_c50[res_mask]]
    res_gt4 = c_2025_res[c_2025_res >= 4.0]
    res_stats = {
        "n_corridor_wells": int(res_mask.sum()),
        "n_wells_gt4ppt_sep2025": int(len(res_gt4)),
        "median_gt4_ppt": round(float(np.median(res_gt4)), 2) if len(res_gt4) else 0.0,
        "p90_gt4_ppt": round(float(np.percentile(res_gt4, 90)), 2) if len(res_gt4) else 0.0,
        "max_ppt": round(float(c_2025_res.max()), 2) if len(c_2025_res) else 0.0,
        "observed_trihydro_sep2025": "10/15 homes > 4 ppt PFOS (4-43 ppt, max 43 ppt); post-filtration ND",
    }
    print(f"\nSep 2025 residential corridor (0.5-3.5 mi SW): {res_stats}")

    # Downgradient bedrock-bullseye diagnostic (7-10 mi south of JAC, i.e., ~11.3-16.1 km)
    dist_jac_mi_50 = np.hypot(XX_50 - jx_c, YY_50 - jy_c) / 1609.344
    dg_mask_50 = dist_jac_mi_50 >= 5.0
    dg_7_10_mask_50 = (dist_jac_mi_50 >= 7.0) & (dist_jac_mi_50 <= 10.5)
    for kname in ("2020_Q1", "2026_Q4", "2036_Q4"):
        qi_k = key_quarters[kname]
        arr_k = conc_l1_l2_l3_max_ppt[qi_k]
        max_dg5 = float(arr_k[dg_mask_50].max())
        max_dg710 = float(arr_k[dg_7_10_mask_50].max())
        n_gt40_dg5 = int((arr_k[dg_mask_50] >= 40.0).sum())
        print(
            f"  [QA-DOWNGRAD] {kname}: overall_max={float(arr_k.max()):.2f} ppt | "
            f">=5 mi max={max_dg5:.2f} ppt (cells>=40: {n_gt40_dg5}) | 7-10.5 mi max={max_dg710:.2f} ppt"
        )

    # -----------------------------------------------------------------------
    # 8. Quarterly Summary (232 quarters, full upper drinking-water aquifer L1-L3)
    # -----------------------------------------------------------------------
    cell_km2 = (DX_50 * DX_50) / 1e6
    quarterly_summary = []
    for qi in range(232):
        cmax_q = conc_l1_l2_l3_max_ppt[qi]
        w_vals = cmax_q[w_r50, w_c50]
        quarterly_summary.append({
            "quarter_index": qi,
            "year": int(quarters[qi]["year"]),
            "quarter": int(quarters[qi]["quarter"]),
            "year_mid": round(float(q_year_mid[qi]), 4),
            "max_ppt": round(float(cmax_q.max()), 2),
            "area_gt05_km2": round(float((cmax_q >= 0.5).sum()) * cell_km2, 3),
            "area_gt4_km2": round(float((cmax_q >= 4.0).sum()) * cell_km2, 3),
            "area_gt40_km2": round(float((cmax_q >= 40.0).sum()) * cell_km2, 3),
            "wells_gt4ppt": int((w_vals >= 4.0).sum()),
            "pct_mobile": round(float(q_state_fracs[qi, 0]) * 100.0, 2),
            "pct_immobile": round(float(q_state_fracs[qi, 1]) * 100.0, 2),
            "pct_vadose_awi": round(float(q_state_fracs[qi, 2]) * 100.0, 2),
            "pct_river_captured": round(float(q_state_fracs[qi, 3]) * 100.0, 2),
            "pct_ghb_outflow": round(float(q_state_fracs[qi, 4]) * 100.0, 3),
        })

    # -----------------------------------------------------------------------
    # 9. Save /hd2/cache/powjh-water-map/mf6/gpu/gpu_pfas_3d.npz
    # -----------------------------------------------------------------------
    OUT_NPZ.parent.mkdir(parents=True, exist_ok=True)
    key_indices = np.array([key_quarters[k] for k in ("2020_Q1", "2023_Q4", "2025_Q3", "2026_Q4", "2036_Q4")], dtype=np.int32)
    key_names = np.array(["2020_Q1", "2023_Q4", "2025_Q3", "2026_Q4", "2036_Q4"])
    conc_l1_key_arr = np.stack([conc_l1_key_ppt[k] for k in key_names], axis=0).astype(np.float32)
    conc_l2_key_arr = conc_l2_ppt[key_indices].astype(np.float32)
    conc_l3_key_arr = conc_l3_ppt[key_indices].astype(np.float32)

    np.savez_compressed(
        OUT_NPZ,
        conc_l1_l2_l3_max_ppt=np.clip(conc_l1_l2_l3_max_ppt, 0.0, 65000.0).astype(np.float16),
        conc_well_screen_ppt=np.clip(conc_well_screen_ppt, 0.0, 65000.0).astype(np.float16),
        conc_l1_ppt=np.clip(conc_l1_ppt, 0.0, 65000.0).astype(np.float16),
        conc_l2_ppt=np.clip(conc_l2_ppt, 0.0, 65000.0).astype(np.float16),
        conc_l3_ppt=np.clip(conc_l3_ppt, 0.0, 65000.0).astype(np.float16),
        well_screen_weights=well_screen_weights.astype(np.float16),
        conc_l2_l3_max_ppt=np.clip(conc_l2_l3_max_ppt, 0.0, 65000.0).astype(np.float16),
        conc_l1_ppt_key=conc_l1_key_arr,
        conc_l2_ppt_key=conc_l2_key_arr,
        conc_l3_ppt_key=conc_l3_key_arr,
        key_names=key_names,
        key_quarter_indices=key_indices,
        year_mid=q_year_mid.astype(np.float32),
        xc_50=xc_50.astype(np.float64),
        yc_50=yc_50.astype(np.float64),
        x_min=np.float64(X_MIN_50),
        x_max=np.float64(X_MAX_50),
        y_min=np.float64(Y_MIN_50),
        y_max=np.float64(Y_MAX_50),
        dx=np.float64(DX_50),
        m_part_ug=np.float64(m_part_ug),
        row_order=np.array("north_to_south"),
    )
    npz_mb = OUT_NPZ.stat().st_size / (1024 ** 2)
    print(f"Saved {OUT_NPZ} ({npz_mb:.1f} MB)")

    # -----------------------------------------------------------------------
    # 10. Save /srv/work/powjh-water-map/data/gpu_pfas_3d.json (< 150 KB)
    # -----------------------------------------------------------------------
    bef = cal_meta["inversion"]["before_metrics"]
    aft = cal_meta["inversion"]["after_metrics"]
    cal_summary = {
        "step0_parity_all_active_medae_ft": cal_meta["step0_parity"]["vs_cpu_mf6_hds_sp1"]["all_active_medae_ft"],
        "step0_parity_usgs_medae_ft": cal_meta["step0_parity"]["vs_cpu_mf6_hds_sp1"]["usgs_wells_medae_ft"],
        "step0_parity_wseo_medae_ft": cal_meta["step0_parity"]["vs_cpu_mf6_hds_sp1"]["wseo_wells_medae_ft"],
        "ift_max_fd_rel_err_pct": cal_meta["ift_gradient_gate"]["max_fd_rel_err_pct"],
        "ift_passed_lt_2pct": cal_meta["ift_gradient_gate"]["passed_lt_2pct"],
        "adam_steps": cal_meta["inversion"]["adam_steps"],
        "best_cv_step": cal_meta["inversion"]["best_cv_step"],
        "before_after_cv": {
            "usgs_train_medae_ft": [bef["usgs_train"]["medae_ft"], aft["usgs_train"]["medae_ft"]],
            "usgs_val_medae_ft": [bef["usgs_val"]["medae_ft"], aft["usgs_val"]["medae_ft"]],
            "usgs_all_medae_ft": [bef["usgs_all"]["medae_ft"], aft["usgs_all"]["medae_ft"]],
            "wseo_train_medae_ft": [bef["wseo_train"]["medae_ft"], aft["wseo_train"]["medae_ft"]],
            "wseo_val_medae_ft": [bef["wseo_val"]["medae_ft"], aft["wseo_val"]["medae_ft"]],
            "wseo_all_medae_ft": [bef["wseo_all"]["medae_ft"], aft["wseo_all"]["medae_ft"]],
        },
        "jac_grad_jh1_jh3": aft["jac_grad_jh1_jh3"],
        "jac_vel_l2_ft_d": aft["jac_vel_l2_ft_d"],
        "jac_az_l2_deg": aft["jac_az_l2_deg"],
        "stream_flux_cfs": aft["stream_flux_cfs"],
        "mass_balance_max_pct_discrepancy": cal_meta["transient_233sp"]["max_abs_cum_pct_discrepancy"],
    }

    payload = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "gpu_device": gpu_name,
        "model_info": {
            "method": "3D GPU Lagrangian RWPT + Exact Continuous-Time Markov IST (Dual-Domain Mobile/Immobile)",
            "grid_3d": [nlay, nrow, ncol],
            "n_stress_periods": 233,
            "n_quarters": 232,
            "conc_grid_m": 50.0,
            "conc_grid_shape": [NY_50, NX_50],
            "conc_grid_utm_bbox": [X_MIN_50, Y_MIN_50, X_MAX_50, Y_MAX_50],
            "conc_grid_primary_key": "conc_l1_l2_l3_max_ppt",
            "conc_grid_layers_note": (
                "conc_l1_l2_l3_max_ppt represents max(L1, L2, L3) across the full saturated upper "
                "drinking-water aquifer (matching 55-160 ft WSEO domestic wells & JAC monitoring wells), "
                "accumulated across full quarters (~18 steps/quarter) with ne_eff >= 0.15 floor and "
                "non-aquifer bedrock butte (zone 9) exclusion. conc_l2_l3_max_ppt is also retained."
            ),
            "quarterly_accumulation_steps": "full_quarter (~18 steps = ~91 days)",
            "n_particles": N_PARTICLES,
            "dt_days": DT_DAYS,
            "n_steps": n_steps,
            "source_apron_wgs84": [APRON_LON_MIN, APRON_LAT_MIN, APRON_LON_MAX, APRON_LAT_MAX],
            "emission_schedule": {
                "1979_to_2021": "100% AFFF open-ground testing",
                "2022_to_2023_75": "35% closed-loop testing transition",
                "ge_2023_75": "0% surface release (Oct 2023 F3 foam transition)",
            },
            "awi_retention_frac": AWI_FRAC,
            "awi_half_life_yr": 3.0,
            "ist_k_im_inv_day": round(K_IM_DAY, 6),
            "m_part_ug": round(m_part_ug, 3),
            "implied_cumulative_pfos_kg": round(total_pfos_kg, 2),
            "flow_inversion_s": cal_meta["inversion"]["elapsed_s"],
            "flow_233sp_s": cal_meta["transient_233sp"]["gpu_run_seconds"],
            "transport_2m_s": round(transport_s, 2),
            "peak_vram_gib": round(peak_vram_gib, 2),
            "speedup_vs_cpu_note": (
                f"2M particles x {n_steps} steps ({N_PARTICLES*n_steps/1e9:.2f}B particle-steps) "
                f"at 50 m sub-cell resolution with zero numerical dispersion in {transport_s:.1f}s "
                f"on {gpu_name} (vs ~940s CPU MF6 flow alone)."
            ),
            "river_capture_2036_pct_by_reach": riv_capture_by_group,
            "ghb_outflow_2036_pct": ghb_outflow_2036_pct,
            "residential_corridor_sep2025": res_stats,
        },
        "calibration_metrics": cal_summary,
        "well_verification_11": well_verification_11,
        "quarterly_summary": quarterly_summary,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(payload, f, separators=(",", ":"))
    json_kb = OUT_JSON.stat().st_size / 1024.0
    print(f"Saved {OUT_JSON} ({json_kb:.1f} KB)")

    # -----------------------------------------------------------------------
    # 11. Render 3-Panel Visual QA PNG: 2020 Peak | 2026 TODAY | 2036 +10 yr
    # -----------------------------------------------------------------------
    render_qa_png(
        conc_max_ppt=conc_l1_l2_l3_max_ppt,
        conc_l1_key=conc_l1_key_ppt,
        key_quarters=key_quarters,
        xc_50=xc_50,
        yc_50=yc_50,
        grid=grid,
        well_meta=well_meta,
        well_verif=well_verification_11,
        q_summary=quarterly_summary,
        transport_s=transport_s,
        peak_vram_gib=peak_vram_gib,
        tr_wgs_utm=tr_wgs_utm,
    )
    print(f"Saved {OUT_PNG} | Total wall time={time.perf_counter() - t_wall0:.2f}s")


def render_qa_png(
    conc_max_ppt: np.ndarray,
    conc_l1_key: dict[str, np.ndarray],
    key_quarters: dict[str, int],
    xc_50: np.ndarray,
    yc_50: np.ndarray,
    grid,
    well_meta: list[dict],
    well_verif: list[dict],
    q_summary: list[dict],
    transport_s: float,
    peak_vram_gib: float,
    tr_wgs_utm: Transformer,
) -> None:
    """Render 3-panel QA figure + JAC well inset for visual verification."""
    fig, axes = plt.subplots(1, 3, figsize=(18.5, 9.2), dpi=150, constrained_layout=True)
    fig.patch.set_facecolor("#0d131a")

    # Background context: rivers and bedrock buttes from grid_3d.npz
    xc100, yc100 = grid["xc"], grid["yc"]
    butte = grid["butte_mask"]
    riv = grid["riv_cells"]
    riv_x = xc100[riv[:, 1].astype(int)]
    riv_y = yc100[riv[:, 0].astype(int)]
    riv_g = riv[:, 2].astype(int)

    # Landmarks
    landmarks = [
        ("JAC", -110.737, 43.603),
        ("GV Confl.", -110.795, 43.550),
        ("Wilson", -110.875, 43.500),
        ("Wilson Br.", -110.835, 43.497),
        ("Jackson", -110.762, 43.480),
        ("South Park", -110.790, 43.405),
    ]
    lm_utm = [(n, *tr_wgs_utm.transform(lo, la)) for n, lo, la in landmarks]

    panels = [
        ("2020 Peak (2020 Q1 · Feb 2020)", "2020_Q1"),
        ("2026 TODAY (2026 Q4 · 3 yr post-F3)", "2026_Q4"),
        ("2036 +10 yr Outlook (2036 Q4)", "2036_Q4"),
    ]
    extent = [X_MIN_50 / 1e3, X_MAX_50 / 1e3, Y_MIN_50 / 1e3, Y_MAX_50 / 1e3]
    XX, YY = np.meshgrid(xc_50 / 1e3, yc_50 / 1e3)
    B_extent = [xc100[0] / 1e3, xc100[-1] / 1e3, yc100[-1] / 1e3, yc100[0] / 1e3]

    cmap = plt.cm.inferno.copy()
    cmap.set_under((0, 0, 0, 0))

    im = None
    for ax, (title, kname) in zip(axes, panels):
        qi = key_quarters[kname]
        qs = q_summary[qi]
        cgrid = conc_max_ppt[qi]

        ax.set_facecolor("#111923")
        # Bedrock buttes outline
        ax.contourf(
            xc100 / 1e3, yc100 / 1e3, butte.astype(float),
            levels=[0.5, 1.5], colors=["#2c243a"], alpha=0.85, zorder=1
        )
        ax.contour(
            xc100 / 1e3, yc100 / 1e3, butte.astype(float),
            levels=[0.5], colors=["#6e5b8f"], linewidths=0.7, zorder=2
        )

        # Rivers
        for gid, col, sz in [(1, "#38bdf8", 1.8), (2, "#0284c7", 2.0), (3, "#67e8f9", 1.2), (4, "#22d3ee", 1.1), (5, "#60a5fa", 1.0), (6, "#60a5fa", 1.0)]:
            m = (riv_g == gid)
            ax.scatter(riv_x[m] / 1e3, riv_y[m] / 1e3, s=sz, c=col, alpha=0.55, linewidths=0, zorder=2)

        # Plume heatmap
        plot_c = np.where(cgrid >= 0.25, cgrid, np.nan)
        im = ax.imshow(
            plot_c, origin="upper", extent=extent,
            cmap=cmap, norm=LogNorm(vmin=0.5, vmax=400.0), alpha=0.92, zorder=3, interpolation="nearest"
        )

        # 0.5 / 4 / 40 ppt contours
        for lvl, lcol, lw in [(0.5, "#fde68a", 0.7), (4.0, "#fb923c", 1.2), (40.0, "#ffffff", 1.3)]:
            if cgrid.max() >= lvl:
                ax.contour(XX, YY, cgrid, levels=[lvl], colors=[lcol], linewidths=lw, zorder=4)

        # 11 USGS JAC wells
        for wm, wv in zip(well_meta, well_verif):
            is_nd = ("ND" in wv["verdict"])
            ax.scatter(
                wm["x"] / 1e3, wm["y"] / 1e3,
                s=22 if not is_nd else 26,
                c="#22c55e" if is_nd else "#38bdf8",
                edgecolors="#000000", linewidths=0.5,
                marker="^" if is_nd else "o", zorder=6
            )

        # Landmarks
        for nm, lx, ly in lm_utm:
            ax.scatter(lx / 1e3, ly / 1e3, s=18, c="#e2e8f0", marker="+", linewidths=0.8, zorder=5)
            ax.text(lx / 1e3 + 0.35, ly / 1e3, nm, color="#e2e8f0", fontsize=7.5, fontweight="bold", zorder=6)

        ax.set_xlim(X_MIN_50 / 1e3, X_MAX_50 / 1e3)
        ax.set_ylim(Y_MIN_50 / 1e3, Y_MAX_50 / 1e3)
        ax.set_aspect("equal")
        ax.set_title(
            f"{title}\nmax={qs['max_ppt']:.0f} ppt | >4 ppt: {qs['area_gt4_km2']:.2f} km² ({qs['wells_gt4ppt']} WSEO wells) | "
            f"mob {qs['pct_mobile']:.0f}% imm {qs['pct_immobile']:.0f}% riv {qs['pct_river_captured']:.1f}%",
            color="#f8fafc", fontsize=9.5, pad=8
        )
        ax.set_xlabel("UTM 12N Easting (km)", color="#cbd5e1", fontsize=8.5)
        ax.set_ylabel("UTM 12N Northing (km)", color="#cbd5e1", fontsize=8.5)
        ax.tick_params(colors="#94a3b8", labelsize=8)
        for sp in ax.spines.values():
            sp.set_color("#334155")

        # Add zoomed JAC 11-well inset on Panel 1 (2020 Peak)
        if kname == "2020_Q1":
            ins = ax.inset_axes([0.52, 0.03, 0.45, 0.36])
            ins.set_facecolor("#0f172a")
            c_jac_show = np.maximum(conc_l1_key["2020_Q1"], cgrid)
            ins.imshow(
                np.where(c_jac_show >= 0.25, c_jac_show, np.nan),
                origin="upper", extent=extent, cmap=cmap, norm=LogNorm(vmin=0.5, vmax=400.0),
                alpha=0.95, interpolation="nearest"
            )
            ins.contour(XX, YY, c_jac_show, levels=[0.5, 4.0, 40.0], colors=["#fde68a", "#fb923c", "#ffffff"], linewidths=[0.6, 1.0, 1.1])
            label_offsets = {
                "CT": (0.04, 0.03),
                "JH-1": (0.04, 0.02),
                "JH-DI1": (0.04, 0.02),
                "JH-4R": (-0.42, 0.03),
                "JH-3.5": (-0.44, 0.05),
                "JH-3": (-0.42, -0.02),
                "JH-3DR": (-0.48, -0.09),
                "JH-1.5R": (0.05, 0.04),
                "JH-1.5D": (0.05, -0.06),
                "JH-2.5": (-0.44, -0.15),
                "JH-2": (-0.40, -0.03),
            }
            for wm, wv in zip(well_meta, well_verif):
                is_nd = ("ND" in wv["verdict"])
                ins.scatter(
                    wm["x"] / 1e3, wm["y"] / 1e3, s=26,
                    c="#22c55e" if is_nd else "#38bdf8", edgecolors="#000", linewidths=0.5,
                    marker="^" if is_nd else "o", zorder=6
                )
                short = wm["well_id"].split(" ")[0]
                dx_lbl, dy_lbl = label_offsets.get(short, (0.04, 0.02))
                ins.text(
                    wm["x"] / 1e3 + dx_lbl, wm["y"] / 1e3 + dy_lbl,
                    f"{short}:{wv['gpu_2020_ppt']:.0f}", color="#f8fafc", fontsize=5.8, fontweight="bold", zorder=7
                )
            ins.set_xlim(520.2, 521.75)
            ins.set_ylim(4826.9, 4829.0)
            ins.set_title("JAC 11 Wells (2020 Q1, max L1-L3)", color="#f8fafc", fontsize=7.5, pad=3)
            ins.tick_params(colors="#94a3b8", labelsize=6)
            for sp in ins.spines.values():
                sp.set_color("#64748b")

    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), orientation="horizontal", fraction=0.035, pad=0.04, aspect=50)
    cbar.set_label("Modeled PFAS Concentration max(L1, L2, L3) [ppt = ng/L] · Contours: 0.5 (yellow), 4.0 EPA MCL (orange), 40 ppt (white)", color="#f8fafc", fontsize=9.5)
    cbar.ax.tick_params(colors="#cbd5e1", labelsize=8.5)

    fig.suptitle(
        f"GPU 3D RWPT+IST PFAS Transport (2,000,000 Particles · 50 m Grid · 1979→2036 · RTX PRO 5000 Blackwell: {transport_s:.1f}s, {peak_vram_gib:.1f} GiB VRAM)",
        color="#f8fafc", fontsize=12.5, fontweight="bold"
    )
    fig.savefig(OUT_PNG, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    main()
