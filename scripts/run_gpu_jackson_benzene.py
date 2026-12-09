#!/usr/bin/env python3
"""
Model 3 (Neon M3): Downtown Jackson Benzene + Active Construction Dewatering
3D GPU Finite-Volume Flow + 2M-Particle 25 m Reactive Benzene Transport Model.

1. Exact 3D GPU Pumping Solves (reusing GPUFlowModel3D.solve_newton on the
   inverted Spatial-K kh/kv field from gpu_flow_233sp.npz, preserving Town of
   Jackson municipal wells: West Snow King P69746.0W -538.2 gpm & Elk Refuge
   wellfield -2,344 gpm):
     - S0 (0 GPM):   Ambient baseline (municipal wells only)
     - S1 (150 GPM): Moderate excavation dewatering (-817.65 m^3/d) in L1 at
                     Mogul (N. Cache St., rc=(225, 146))
     - S2 (400 GPM): Heavy / uncontained-bathtub excavation dewatering
                     (-2,180.40 m^3/d) split 65% L1 (260 GPM) + 35% L2 (140 GPM)
                     at Mogul (rc=(225, 146))
     - Plus sensitivity 3D solves:
       * S1_millward: 150 GPM L1 at 50 S. Millward (rc=(229, 145))
       * S2_combined: Mogul 400 GPM + 50 S. Millward 150 GPM + 175 N Jackson St 200 GPM
       * S2_q1 / S2_q3: Seasonal winter (Q1) vs summer (Q3) head/drawdown check
   Every solve enforces dh < 1e-5 m and |mass_balance_pct| < 0.01%.

2. High-Res 25 m x 25 m 3D Reactive Benzene Transport (2.0M particles, dt=1.0 d):
   - Domain: UTM 12N x=[517000, 521500] (NX=180, 4.5 km), y=[4812000, 4816000] (NY=160, 4.0 km)
   - Exact divergence-preserving Pollock face-linear 3D velocity interpolation + RK2
   - Retardation R=1.6 (Zones 1-3/8), R=2.0 (Zones 4-6/9)
   - Zero-variance continuous mass decay: t_1/2 = 60 d (lambda = 0.01155 d^-1),
     attenuated 50% to t_1/2 = 120 d inside O2-depleted smear core (C > 200 ppb)
   - Primary source: Mogul / Teton Texaco smear zone (417 N Glenwood to 235 N Cache),
     calibrated to 1,040 ppb (208x EPA 5 ppb MCL) steady-state L1 peak
   - Timeline: 3-yr (1,095 d) S0 spin-up -> branch into 365 d active dewatering
     (S0, S1, S2) + 365 d post-dewatering recovery (62 biweekly snapshots each)
   - Plus secondary 50 S. Millward (~100 ppb) smear source/receptor screening
     and t_1/2 = 30 d / 90 d sensitivity runs.

Owned outputs:
  - /hd2/cache/powjh-water-map/mf6/gpu/gpu_jackson_dewater_flows.npz
  - /hd2/cache/powjh-water-map/mf6/gpu/gpu_jackson_benzene.npz
  - /hd2/cache/powjh-water-map/mf6/gpu/qa_jackson_benzene.png
  - /srv/work/powjh-water-map/data/gpu_jackson_benzene.json (< 150 KB)

Run with /srv/work/powjh-water-map/.venv-gpu/bin/python.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
from pyproj import Transformer
from scipy.ndimage import gaussian_filter
import torch
import torch.nn.functional as F

ROOT_DIR = Path("/srv/work/powjh-water-map")
sys.path.insert(0, str(ROOT_DIR / "scripts"))
import build_mf6_gwf as gwf_mod  # noqa: E402
import build_gpu_flow_3d as gpu_flow_mod  # noqa: E402

# ---------------------------------------------------------------------------
# Paths & Physical Constants
# ---------------------------------------------------------------------------
MF6_ROOT = Path("/hd2/cache/powjh-water-map/mf6")
GPU_DIR = MF6_ROOT / "gpu"
FLOW_233_NPZ = GPU_DIR / "gpu_flow_233sp.npz"
GRID_NPZ = MF6_ROOT / "grid_3d.npz"
BEST_PARAMS_JSON = MF6_ROOT / "gwf" / "gwf_best_params.json"
FORCING_JSON = MF6_ROOT / "forcing" / "forcing_quarterly.json"

OUT_FLOWS_NPZ = GPU_DIR / "gpu_jackson_dewater_flows.npz"
OUT_BENZENE_NPZ = GPU_DIR / "gpu_jackson_benzene.npz"
OUT_QA_PNG = GPU_DIR / "qa_jackson_benzene.png"
OUT_JSON = ROOT_DIR / "data" / "gpu_jackson_benzene.json"

H_REF = gpu_flow_mod.H_REF
CELL_SIZE = 100.0
CELL_AREA = 10000.0
M_TO_FT = gpu_flow_mod.M_TO_FT
FT_TO_M = gpu_flow_mod.FT_TO_M
M3D_TO_CFS = gpu_flow_mod.M3D_TO_CFS
GPM_TO_M3D = 5.450992969  # exact US gal/min -> m^3/day
M3D_TO_GPM = 1.0 / GPM_TO_M3D

# 25 m x 25 m High-Resolution Concentration Grid (UTM 12N)
X_MIN_25 = 517000.0
X_MAX_25 = 521500.0
Y_MIN_25 = 4812000.0
Y_MAX_25 = 4816000.0
DX_25 = 25.0
NX_25 = 180  # 4.5 km
NY_25 = 160  # 4.0 km

# Transport Parameters
N_POOL = 2_000_000
RING_DAYS = 1000            # 2,000 particles/day x 1,000 days = 2,000,000 live pool
N_EMIT_DAY = N_POOL // RING_DAYS  # 2,000 particles/day
DT_DAYS = 1.0
SPINUP_DAYS = 1095          # 3 years ambient equilibrium
DEWATER_DAYS = 365          # 1 year active excavation dewatering
RECOVERY_DAYS = 365         # 1 year post-dewatering recovery
SEED = 20261103

# Snapshot schedule: day 0 + 31 during dewatering (every 12 d + day 365) + 30 during recovery -> 62 snaps
SNAP_DAYS_LIST = sorted(
    set(
        [0]
        + list(range(12, DEWATER_DAYS, 12))
        + [DEWATER_DAYS]
        + list(range(DEWATER_DAYS + 12, DEWATER_DAYS + RECOVERY_DAYS, 12))
        + [DEWATER_DAYS + RECOVERY_DAYS]
    )
)
assert len(SNAP_DAYS_LIST) >= 60

# Hydrogeologic transport tables by zone (index 0..9)
# Porosity matches build_mf6_gwf / run_gpu_pfas_3d
ZONE_NE = [0.24, 0.24, 0.24, 0.24, 0.15, 0.10, 0.05, 0.30, 0.24, 0.05]
# Benzene retardation R: 1.6 in Zones 1-3/7/8, 2.0 in Zones 4-6/9
ZONE_R_BENZENE = [1.6, 1.6, 1.6, 1.6, 2.0, 2.0, 2.0, 1.6, 1.6, 2.0]

HALF_LIFE_NOMINAL_D = 60.0
CORE_CONC_THRESH_PPB = 200.0  # O2-depleted smear core threshold (>200 ppb -> 50% attenuation -> t1/2=120 d)
TARGET_CORE_PEAK_PPB = 1040.0  # 1.04 mg/L = 208x EPA 5 ppb MCL
EPA_MCL_PPB = 5.0
D_MOL_M2D = 8.0e-5  # benzene aqueous molecular diffusion

# Key Downtown Jackson Landmarks & Monitoring/Receptor Coordinates (WGS84)
LANDMARKS = {
    "mogul_sump": {
        "label": "Mogul Site (N. Cache St.)",
        "lon": -110.76298,
        "lat": 43.48271,
        "rc": (225, 146),
    },
    "glenwood_417": {
        "label": "417 N. Glenwood (Teton Texaco)",
        "lon": -110.76490,
        "lat": 43.48520,
        "rc": (222, 145),
    },
    "cache_235": {
        "label": "235 N. Cache St.",
        "lon": -110.76280,
        "lat": 43.48250,
        "rc": (225, 146),
    },
    "millward_50": {
        "label": "50 S. Millward St.",
        "lon": -110.76488,
        "lat": 43.47910,
        "rc": (229, 145),
    },
    "jackson_175": {
        "label": "175 N. Jackson St.",
        "lon": -110.76810,
        "lat": 43.48180,
        "rc": (226, 142),
    },
    "hidden_hollow": {
        "label": "Hidden Hollow",
        "lon": -110.76950,
        "lat": 43.47960,
        "rc": (228, 141),
    },
    "town_square": {
        "label": "Town Square",
        "lon": -110.76240,
        "lat": 43.47990,
        "rc": (228, 147),
    },
    "west_snow_king": {
        "label": "West Snow King Well (P69746.0W)",
        "lon": -110.77492,
        "lat": 43.47435,
        "rc": (234, 137),
    },
    "elk_refuge_wf": {
        "label": "Elk Refuge Municipal Wellfield",
        "lon": -110.74505,
        "lat": 43.48309,
        "rc": (224, 159),
    },
}

# Primary smear zone bounding box (417 N Glenwood to 235 N Cache)
SMEAR_LON_MIN = -110.7649
SMEAR_LON_MAX = -110.7628
SMEAR_LAT_MIN = 43.4825
SMEAR_LAT_MAX = 43.4852

# Peaceman sub-cell excavation radius
R_PIT_M = 18.0
PEACEMAN_R0_M = 0.208 * CELL_SIZE  # 20.8 m


def utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_atomic(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(payload)
    os.replace(tmp, path)


# =============================================================================
# 1. Exact 3D GPU Finite-Volume Pumping Solves
# =============================================================================

def register_extra_wel_cells(
    model: gpu_flow_mod.GPUFlowModel3D,
    extra_krc: list[tuple[int, int, int]],
) -> None:
    """Extend model.wel_cells with candidate dewatering cells (default 0.0 flux when off)."""
    existing = list(model.wel_cells)
    existing_set = set(existing)
    for krc in extra_krc:
        if krc not in existing_set:
            existing.append(krc)
            existing_set.add(krc)
    model.wel_cells = existing
    model.wel_k = torch.tensor([k for k, _, _ in existing], dtype=torch.long, device=model.device)
    model.wel_r = torch.tensor([r for _, r, _ in existing], dtype=torch.long, device=model.device)
    model.wel_c = torch.tensor([c for _, _, c in existing], dtype=torch.long, device=model.device)
    model.wel_flat = model.wel_k * (model.nrow * model.ncol) + model.wel_r * model.ncol + model.wel_c
    model.wel_conv = model.wel_k < 3


def build_pumping_bc(
    model: gpu_flow_mod.GPUFlowModel3D,
    params: dict[str, float],
    extra_pump_m3d: dict[tuple[int, int, int], float],
    stage_anom: dict[str, float] | None = None,
    quarter: int | None = None,
    rch_mult: float = 1.0,
    irrig_mult: float = 0.40,
) -> gpu_flow_mod.PeriodBC:
    """Build PeriodBC preserving baseline municipal wells + adding dewatering pumping."""
    riv_spd = gwf_mod.build_riv_spd_for_period(model.ctx, params, stage_anom)
    riv_stg = np.array([rec[1] for rec in riv_spd], dtype=np.float64)
    riv_cond = np.array([rec[2] for rec in riv_spd], dtype=np.float64)
    riv_rbot = np.array([rec[3] for rec in riv_spd], dtype=np.float64)

    dn = 0.6 * float(stage_anom["13013650"]) if stage_anom is not None else 0.0
    ds = 0.6 * float(stage_anom["13018750"]) if stage_anom is not None else 0.0
    ghb_h_t = model.ghb_h0_t + torch.where(model.ghb_is_north, dn, ds)

    rch_2d = gwf_mod.build_rch_array(model.ctx, params, rch_mult=rch_mult, irrig_mult=irrig_mult)
    rch_q = torch.tensor(rch_2d * CELL_AREA, dtype=torch.float64, device=model.device)

    wel_map = dict(gwf_mod.build_wel_spd_for_quarter(model.ctx, quarter))
    for krc, q_add in extra_pump_m3d.items():
        wel_map[krc] = wel_map.get(krc, 0.0) + float(q_add)
    wel_q = torch.tensor([wel_map.get(krc, 0.0) for krc in model.wel_cells], dtype=torch.float64, device=model.device)

    return gpu_flow_mod.PeriodBC(
        riv_stg_t=torch.tensor(riv_stg - H_REF, dtype=torch.float64, device=model.device),
        riv_cond=torch.tensor(riv_cond, dtype=torch.float64, device=model.device),
        riv_rbot_t=torch.tensor(riv_rbot - H_REF, dtype=torch.float64, device=model.device),
        ghb_h_t=ghb_h_t,
        rch_q_in=rch_q,
        wel_q_in=wel_q,
        dt_days=None,
    )


def compute_face_darcy(
    model: gpu_flow_mod.GPUFlowModel3D,
    h_t: torch.Tensor,
    aux: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact face Darcy velocities (m/d) on interior faces:
    qx_face: (6, 490, 354) +East
    qy_face: (6, 489, 355) +North (note Q_y is +South, so qy_face = -Q_y/(dx*b_up_y))
    qz_face: (5, 490, 355) +Up    (note Q_z is +Down, so qz_face = -Q_z/CELL_AREA)
    """
    Q_x = aux["Q_x"]
    Q_y = aux["Q_y"]
    Q_z = aux["Q_z"]
    s = aux["s"]
    wx = aux["wx"]
    wy = aux["wy"]

    b_cell = s * model.dz
    b_up_x = torch.clamp(wx * b_cell[:, :, :-1] + (1.0 - wx) * b_cell[:, :, 1:], min=1e-4)
    b_up_y = torch.clamp(wy * b_cell[:, :-1, :] + (1.0 - wy) * b_cell[:, 1:, :], min=1e-4)

    qx_face = Q_x / (CELL_SIZE * b_up_x)
    qy_face = -Q_y / (CELL_SIZE * b_up_y)
    qz_face = -Q_z / CELL_AREA
    return qx_face, qy_face, qz_face


def solve_scenario_flow(
    name: str,
    model: gpu_flow_mod.GPUFlowModel3D,
    kh: torch.Tensor,
    kv: torch.Tensor,
    bc: gpu_flow_mod.PeriodBC,
    h_start_t: torch.Tensor,
) -> dict[str, Any]:
    """Solve 3D FV flow on GPU with strict Newton convergence and mass-balance gate."""
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    h_t, J_last, info = model.solve_newton(
        kh, kv, bc, h_start_t,
        smooth_dh=None,
        s_min=1e-4,
        max_newton=40,
        dh_tol=1e-6,
        mb_tol=0.005,
        lin_rtol=1e-10,
        verbose=False,
    )
    # If solve_newton broke early on ||F||_2 < 1e-6 right after a big step (e.g. from float32 warm-start),
    # perform one exact verification Newton step so final max|dh| is directly measured at the root!
    if float(info["final_max_dh_m"]) >= 1e-5:
        F_res, J_chk, aux_chk = model._compute_fluxes_and_residual(
            h_t, kh, kv, bc, smooth_dh=None, s_min=1e-4, build_jacobian=True
        )
        assert J_chk is not None
        model.gmg.setup(J_chk)
        dh_chk, lin_it2, _ = gpu_flow_mod.solve_bicgstab_gmg(J_chk, -F_res, model.gmg, rtol=1e-10, max_iter=80)
        h_try = (h_t + dh_chk) * model.act_f
        F_try, _, aux_try = model._compute_fluxes_and_residual(
            h_try, kh, kv, bc, smooth_dh=None, s_min=1e-4, build_jacobian=False
        )
        if float(torch.linalg.vector_norm(F_try).item()) <= float(torch.linalg.vector_norm(F_res).item()) + 1e-8:
            h_t = h_try
            aux_chk = aux_try
            F_res = F_try
        pct_mb2, tin2, tout2 = model.compute_mass_balance_pct(aux_chk, bc)
        info["final_max_dh_m"] = float(dh_chk.abs().max().item())
        info["final_res_l2"] = float(torch.linalg.vector_norm(F_res).item())
        info["pct_discrepancy"] = pct_mb2
        info["total_in_m3d"] = tin2
        info["total_out_m3d"] = tout2
        info["total_lin_iters"] += lin_it2
        info["newton_iters"] += 1
        info["aux"] = aux_chk
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    max_dh = float(info["final_max_dh_m"])
    mb_pct = float(info["pct_discrepancy"])
    res_l2 = float(info["final_res_l2"])
    print(
        f"  [FLOW {name:14s}] conv={info['converged']} | N={info['newton_iters']:2d} lin={info['total_lin_iters']:3d} "
        f"| max|dh|={max_dh:.2e} m | MB={mb_pct:+.6f}% | ||F||={res_l2:.2e} | {elapsed:.2f}s"
    )
    assert info["converged"], f"{name} did not converge!"
    assert max_dh < 1e-5, f"{name} max|dh|={max_dh:.2e} m >= 1e-5 m!"
    assert abs(mb_pct) < 0.01, f"{name} |MB|={abs(mb_pct):.5f}% >= 0.01%!"

    qx, qy, qz = model.compute_spdis(h_t, info["aux"])
    qxf, qyf, qzf = compute_face_darcy(model, h_t, info["aux"])

    return {
        "name": name,
        "h_t": h_t,
        "h_m": (h_t + H_REF).detach().cpu().numpy().astype(np.float64),
        "sat": info["aux"]["s"].detach().cpu().numpy().astype(np.float32),
        "qx": qx.detach().cpu().numpy().astype(np.float32),
        "qy": qy.detach().cpu().numpy().astype(np.float32),
        "qz": qz.detach().cpu().numpy().astype(np.float32),
        "qxf": qxf.detach().cpu().numpy().astype(np.float32),
        "qyf": qyf.detach().cpu().numpy().astype(np.float32),
        "qzf": qzf.detach().cpu().numpy().astype(np.float32),
        "q_riv": info["aux"]["q_riv_in"].detach().cpu().numpy().astype(np.float32),
        "q_wel_eff": info["aux"]["q_wel_eff"].detach().cpu().numpy().astype(np.float64),
        "info": {
            "converged": bool(info["converged"]),
            "newton_iters": int(info["newton_iters"]),
            "total_lin_iters": int(info["total_lin_iters"]),
            "final_max_dh_m": max_dh,
            "final_res_l2": res_l2,
            "mass_balance_pct": mb_pct,
            "total_in_m3d": float(info["total_in_m3d"]),
            "total_out_m3d": float(info["total_out_m3d"]),
            "elapsed_s": round(elapsed, 3),
        },
    }


def compute_hydraulic_diagnostics(
    s0: dict[str, Any],
    sx: dict[str, Any],
    ctx: dict[str, Any],
    kh_np: np.ndarray,
    xc: np.ndarray,
    yc: np.ndarray,
    pump_rc: tuple[int, int],
    q_l1_m3d: float,
    q_l2_m3d: float,
    q_total_all_sites_m3d: float | None = None,
) -> dict[str, Any]:
    """Compute FV cell drawdown, Peaceman sub-cell pit drawdown, capture half-width,
    hydraulic reversal distance, and Flat Creek exchange shift."""
    r0, c0 = pump_rc
    dd_m = s0["h_m"] - sx["h_m"]
    dd_ft = dd_m * M_TO_FT

    dd_l1_cell_m = float(dd_m[0, r0, c0])
    dd_l2_cell_m = float(dd_m[1, r0, c0])
    dd_l1_cell_ft = dd_l1_cell_m * M_TO_FT
    dd_l2_cell_ft = dd_l2_cell_m * M_TO_FT

    # Local saturated thicknesses & transmissivities at pumping cell
    b0 = float(ctx["botm"][0, r0, c0])
    b1 = float(ctx["botm"][1, r0, c0])
    dz_sat_l1_s0 = max(float(s0["h_m"][0, r0, c0]) - b0, 0.5)
    dz_sat_l1_sx = max(float(sx["h_m"][0, r0, c0]) - b0, 0.5)
    dz_sat_l1_avg = 0.5 * (dz_sat_l1_s0 + dz_sat_l1_sx)
    dz_l2 = max(b0 - b1, 1.0)
    T_l1 = float(kh_np[0, r0, c0]) * dz_sat_l1_avg  # m^2/d
    T_l2 = float(kh_np[1, r0, c0]) * dz_l2          # m^2/d
    T_eff = T_l1 + (T_l2 if q_l2_m3d > 0 else 0.0)
    q_site_tot = q_l1_m3d + q_l2_m3d
    q_sys_tot = q_total_all_sites_m3d if q_total_all_sites_m3d is not None else q_site_tot

    # Peaceman sub-cell pit correction (r_pit = 18 m) and active sump/wellpoint drawdown (r_sump = 1.0 m)
    ln_peaceman_pit = math.log(PEACEMAN_R0_M / R_PIT_M)
    dh_peaceman_l1_m = (q_l1_m3d / (2.0 * math.pi * max(T_l1, 1.0))) * ln_peaceman_pit
    dh_pit_total_l1_m = dd_l1_cell_m + dh_peaceman_l1_m
    dh_pit_total_l1_ft = dh_pit_total_l1_m * M_TO_FT

    dh_sump_1m_l1_m = dd_l1_cell_m + (q_l1_m3d / (2.0 * math.pi * max(T_l1, 1.0))) * math.log(PEACEMAN_R0_M / 1.0)
    dh_sump_1m_l1_ft = dh_sump_1m_l1_m * M_TO_FT

    # Also compute analytical Thiem pit drawdown relative to R=250 m reference
    dh_thiem_250_m = (q_site_tot / (2.0 * math.pi * max(T_eff, 1.0))) * math.log(250.0 / R_PIT_M)

    # Ambient Darcy flux (m/d) & unit flux q_amb * b (m^2/d) at site
    qx0 = float(s0["qx"][0, r0, c0])
    qy0 = float(s0["qy"][0, r0, c0])
    q_amb_mag = math.hypot(qx0, qy0)
    # Unit aquifer flux across screened thickness (m^2/d)
    U_l1 = q_amb_mag * dz_sat_l1_s0
    qx0_l2 = float(s0["qx"][1, r0, c0])
    qy0_l2 = float(s0["qy"][1, r0, c0])
    U_l2 = math.hypot(qx0_l2, qy0_l2) * dz_l2
    U_eff = U_l1 + (U_l2 if q_l2_m3d > 0 else 0.0)

    # Analytical & FV-flux-consistent capture-zone half-width (y_max = Q / (2*U)) and stagnation/reversal distance (x_stag = Q / (2*pi*U))
    capture_half_width_l1_m = q_l1_m3d / max(2.0 * U_l1, 1e-6)
    capture_half_width_combined_m = q_site_tot / max(2.0 * U_eff, 1e-6)
    stagnation_dist_l1_m = q_l1_m3d / max(2.0 * math.pi * U_l1, 1e-6)
    stagnation_dist_combined_m = q_site_tot / max(2.0 * math.pi * U_eff, 1e-6)
    # Fraction of the 100 m FV cell's L1 ambient throughflow captured by the excavation
    cell_throughflow_l1_m3d = CELL_SIZE * U_l1
    cell_capture_frac_l1_pct = min(100.0, 100.0 * q_l1_m3d / max(cell_throughflow_l1_m3d, 1e-6))

    # Measure drawdown contour radii cleanly on a fine 25 m bilinear grid around (r0, c0)
    from scipy.interpolate import RegularGridInterpolator
    r_lo, r_hi = max(0, r0 - 30), min(s0["h_m"].shape[1], r0 + 31)
    c_lo, c_hi = max(0, c0 - 30), min(s0["h_m"].shape[2], c0 + 31)
    dd_sub = np.where((ctx["idomain"][0, r_lo:r_hi, c_lo:c_hi] == 1) & (s0["h_m"][0, r_lo:r_hi, c_lo:c_hi] > ctx["botm"][0, r_lo:r_hi, c_lo:c_hi] + 0.5), dd_ft[0, r_lo:r_hi, c_lo:c_hi], 0.0)
    yc_sub = yc[r_lo:r_hi][::-1]
    xc_sub = xc[c_lo:c_hi]
    itp_dd = RegularGridInterpolator((yc_sub, xc_sub), dd_sub[::-1, :], bounds_error=False, fill_value=0.0)
    px0, py0 = float(xc[c0]), float(yc[r0])
    gx = np.linspace(px0 - 2500.0, px0 + 2500.0, 201)
    gy = np.linspace(py0 - 2500.0, py0 + 2500.0, 201)
    GY, GX = np.meshgrid(gy, gx, indexing="ij")
    dd_fine = itp_dd(np.stack([GY.ravel(), GX.ravel()], axis=-1)).reshape(GY.shape)
    dist_fine = np.hypot(GX - px0, GY - py0)
    # Add Peaceman sub-cell logarithmic cone inside r < 20.8 m (clamped at r_pit = 18 m for pit perimeter)
    r_eff_cone = np.maximum(dist_fine, R_PIT_M)
    subcell_boost_ft = np.where(
        dist_fine < PEACEMAN_R0_M,
        (q_l1_m3d / (2.0 * math.pi * max(T_l1, 1.0))) * np.log(PEACEMAN_R0_M / r_eff_cone) * M_TO_FT,
        0.0,
    )
    dd_fine_pit = dd_fine + subcell_boost_ft
    rad_025_m = float(dist_fine[dd_fine_pit >= 0.25].max()) if np.any(dd_fine_pit >= 0.25) else 0.0
    rad_050_m = float(dist_fine[dd_fine_pit >= 0.50].max()) if np.any(dd_fine_pit >= 0.50) else 0.0
    rad_100_m = float(dist_fine[dd_fine_pit >= 1.00].max()) if np.any(dd_fine_pit >= 1.00) else 0.0

    # Flat Creek RIV flux shift:
    #   - downtown reach r=215..242 (all head-dependent shift occurs on gaining reach r=215..223)
    #   - full Flat Creek basin across all Flat Creek cells (gid in {5, 6})
    riv = ctx["riv_valid"]
    fc_mask = (riv[:, 0] >= 215) & (riv[:, 0] <= 242) & ((riv[:, 2] == 5) | (riv[:, 2] == 6))
    fc_gain_mask = (riv[:, 0] >= 215) & (riv[:, 0] <= 223) & ((riv[:, 2] == 5) | (riv[:, 2] == 6))
    fc_lose_mask = (riv[:, 0] >= 224) & (riv[:, 0] <= 242) & (riv[:, 2] == 6)
    fc_basin_mask = (riv[:, 2] == 5) | (riv[:, 2] == 6)

    # +q_riv = stream losing to aquifer; delta > 0 means dewatering induced extra depletion of Flat Creek!
    dq_fc_total_m3d = float((sx["q_riv"][fc_mask] - s0["q_riv"][fc_mask]).sum())
    dq_fc_gain_m3d = float((sx["q_riv"][fc_gain_mask] - s0["q_riv"][fc_gain_mask]).sum())
    dq_fc_lose_m3d = float((sx["q_riv"][fc_lose_mask] - s0["q_riv"][fc_lose_mask]).sum())
    dq_fc_basin_m3d = float((sx["q_riv"][fc_basin_mask] - s0["q_riv"][fc_basin_mask]).sum())

    # Drawdown at key landmarks (ft)
    landmark_dd_ft = {}
    for k, lm in LANDMARKS.items():
        lr, lc = lm["rc"]
        landmark_dd_ft[k] = {
            "l1_ft": round(float(dd_ft[0, lr, lc]), 4),
            "l2_ft": round(float(dd_ft[1, lr, lc]), 4),
        }

    return {
        "q_l1_gpm": round(q_l1_m3d * M3D_TO_GPM, 1),
        "q_l2_gpm": round(q_l2_m3d * M3D_TO_GPM, 1),
        "q_total_gpm": round(q_sys_tot * M3D_TO_GPM, 1),
        "q_total_m3d": round(q_sys_tot, 2),
        "fv_cell_drawdown_l1_ft": round(dd_l1_cell_ft, 3),
        "fv_cell_drawdown_l2_ft": round(dd_l2_cell_ft, 3),
        "peaceman_subcell_extra_l1_ft": round(dh_peaceman_l1_m * M_TO_FT, 3),
        "peaceman_pit_drawdown_l1_ft": round(dh_pit_total_l1_ft, 3),
        "peaceman_sump_1m_drawdown_l1_ft": round(dh_sump_1m_l1_ft, 3),
        "thiem_250m_pit_drawdown_ft": round(dh_thiem_250_m * M_TO_FT, 3),
        "local_T_l1_m2d": round(T_l1, 1),
        "local_T_l2_m2d": round(T_l2, 1),
        "ambient_darcy_l1_md": round(q_amb_mag, 3),
        "capture_half_width_l1_m": round(capture_half_width_l1_m, 1),
        "capture_half_width_combined_m": round(capture_half_width_combined_m, 1),
        "cell_throughflow_captured_l1_pct": round(cell_capture_frac_l1_pct, 1),
        "hydraulic_reversal_dist_l1_m": round(stagnation_dist_l1_m, 1),
        "hydraulic_reversal_dist_combined_m": round(stagnation_dist_combined_m, 1),
        "drawdown_radius_025ft_m": round(rad_025_m, 0),
        "drawdown_radius_050ft_m": round(rad_050_m, 0),
        "drawdown_radius_100ft_m": round(rad_100_m, 0),
        "flat_creek_reach_scope": "downtown gaining Flat Creek reach (r=215..223, gid in {5,6})",
        "flat_creek_depletion_gpm": round(dq_fc_total_m3d * M3D_TO_GPM, 2),
        "flat_creek_depletion_pct_of_pump": round(100.0 * dq_fc_total_m3d / max(q_sys_tot, 1e-6), 2),
        "flat_creek_gaining_shift_gpm": round(dq_fc_gain_m3d * M3D_TO_GPM, 2),
        "flat_creek_losing_shift_gpm": round(dq_fc_lose_m3d * M3D_TO_GPM, 2),
        "flat_creek_basin_depletion_gpm": round(dq_fc_basin_m3d * M3D_TO_GPM, 2),
        "flat_creek_basin_depletion_pct_of_pump": round(100.0 * dq_fc_basin_m3d / max(q_sys_tot, 1e-6), 2),
        "landmark_drawdown_ft": landmark_dd_ft,
    }


# =============================================================================
# 2. High-Res 25 m 3D Reactive Benzene Transport Engine (PyTorch GPU)
# =============================================================================

class FlowFieldGPU:
    """Packs a solved 3D FV flow field onto GPU for exact Pollock face-linear velocity
    interpolation and continuous sink extraction (sump, municipal wells, gaining rivers)."""

    def __init__(
        self,
        sol: dict[str, Any],
        ctx: dict[str, Any],
        ne_3d: np.ndarray,
        wel_cells: list[tuple[int, int, int]],
        sump_cells: set[tuple[int, int, int]],
        wsk_cells: set[tuple[int, int, int]],
        elk_cells: set[tuple[int, int, int]],
        device: torch.device,
    ) -> None:
        nlay, nrow, ncol = sol["h_m"].shape
        act = (ctx["idomain"] == 1)

        # Face pore velocities (m/d): divide face Darcy flux by harmonic-mean/cell porosity
        ne_safe = np.maximum(ne_3d, 0.05)
        ne_x = 0.5 * (ne_safe[:, :, :-1] + ne_safe[:, :, 1:])
        ne_y = 0.5 * (ne_safe[:, :-1, :] + ne_safe[:, 1:, :])
        ne_z = 0.5 * (ne_safe[:-1, :, :] + ne_safe[1:, :, :])

        # Pad face arrays so cell (k, r, c) has:
        #   vx_w = vx_f[k, r, c],   vx_e = vx_f[k, r, c+1]
        #   vy_n = vy_f[k, r, c],   vy_s = vy_f[k, r+1, c]
        #   vz_t = vz_f[k, r, c],   vz_b = vz_f[k+1, r, c]
        vx_f = np.zeros((nlay, nrow, ncol + 1), dtype=np.float32)
        vx_f[:, :, 1:-1] = sol["qxf"] / ne_x
        vy_f = np.zeros((nlay, nrow + 1, ncol), dtype=np.float32)
        vy_f[:, 1:-1, :] = sol["qyf"] / ne_y
        vz_f = np.zeros((nlay + 1, nrow, ncol), dtype=np.float32)
        vz_f[1:-1, :, :] = sol["qzf"] / ne_z

        # Cell-center speed magnitude for sharp-K guard
        vx_c = sol["qx"] / ne_safe
        vy_c = sol["qy"] / ne_safe
        vz_c = sol["qz"] / ne_safe
        vmag_c = np.sqrt(vx_c * vx_c + vy_c * vy_c + vz_c * vz_c).astype(np.float32)

        self.vx_f = torch.from_numpy(vx_f).to(device)
        self.vy_f = torch.from_numpy(vy_f).to(device)
        self.vz_f = torch.from_numpy(vz_f).to(device)
        self.vmag_flat = torch.from_numpy(vmag_c).to(device).reshape(-1)
        self.h_l1 = torch.from_numpy(sol["h_m"][0].astype(np.float32)).to(device).reshape(-1)

        # Layer thickness and pore volume per 100 m FV cell (m^3)
        top_m = ctx["top"].astype(np.float32)
        botm_m = ctx["botm"].astype(np.float32)
        dz_sat = np.empty((nlay, nrow, ncol), dtype=np.float32)
        h_wt = np.minimum(top_m, np.maximum(sol["h_m"][0].astype(np.float32), botm_m[0] + 0.2))
        dz_sat[0] = np.maximum(h_wt - botm_m[0], 0.5)
        for k in range(1, nlay):
            dz_sat[k] = np.maximum(botm_m[k - 1] - botm_m[k], 1.0)
        vpore_3d = CELL_AREA * dz_sat * ne_safe
        self.vpore_flat = torch.from_numpy(vpore_3d.astype(np.float32)).to(device).reshape(-1)
        self.z_wt_clamped = torch.from_numpy(h_wt).to(device).reshape(-1)

        # Build 3D pumping rate maps (m^3/d, positive = extraction out of aquifer)
        q_sump = np.zeros((nlay, nrow, ncol), dtype=np.float32)
        q_wsk = np.zeros((nlay, nrow, ncol), dtype=np.float32)
        q_elk = np.zeros((nlay, nrow, ncol), dtype=np.float32)
        q_eff = sol["q_wel_eff"]
        for idx, krc in enumerate(wel_cells):
            q_val = float(q_eff[idx])
            if q_val >= -1e-6:
                continue
            q_ext = -q_val
            if krc in sump_cells:
                q_sump[krc] += q_ext
            elif krc in wsk_cells:
                q_wsk[krc] += q_ext
            elif krc in elk_cells:
                q_elk[krc] += q_ext

        self.q_sump_flat = torch.from_numpy(q_sump).to(device).reshape(-1)
        self.q_wsk_flat = torch.from_numpy(q_wsk).to(device).reshape(-1)
        self.q_elk_flat = torch.from_numpy(q_elk).to(device).reshape(-1)
        self.q_sump_total_m3d = float(q_sump.sum())
        self.q_wsk_total_m3d = float(q_wsk.sum())

        # Gaining river extraction on L1 (m^3/d, positive = aquifer discharging to gaining stream)
        q_riv_gain = np.zeros((nrow, ncol), dtype=np.float32)
        q_riv_gain_fc = np.zeros((nrow, ncol), dtype=np.float32)
        riv = ctx["riv_valid"]
        qr = sol["q_riv"]
        for i in range(len(riv)):
            if qr[i] < -1e-3:
                rr, cc, gid = int(riv[i, 0]), int(riv[i, 1]), int(riv[i, 2])
                q_riv_gain[rr, cc] += float(-qr[i])
                if gid in (5, 6):
                    q_riv_gain_fc[rr, cc] += float(-qr[i])
        self.q_riv_gain_l1 = torch.from_numpy(q_riv_gain).to(device).reshape(-1)
        self.q_riv_gain_fc_l1 = torch.from_numpy(q_riv_gain_fc).to(device).reshape(-1)


def sample_primary_smear_births(
    n_samples: int,
    xc: np.ndarray,
    yc: np.ndarray,
    ctx: dict[str, Any],
    tr_wgs_utm: Transformer,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample residual LNAPL/smear birth coordinates along the Mogul (235 N Cache) <->
    Teton Texaco (417 N Glenwood) corridor clipped to [-110.7649..-110.7628, 43.4825..43.4852]."""
    x_min, y_min = tr_wgs_utm.transform(SMEAR_LON_MIN, SMEAR_LAT_MIN)
    x_max, y_max = tr_wgs_utm.transform(SMEAR_LON_MAX, SMEAR_LAT_MAX)
    # Endpoints of the historical petroleum smear corridor
    xm, ym = tr_wgs_utm.transform(-110.76298, 43.48271)   # Mogul / 235 N Cache
    xg, yg = tr_wgs_utm.transform(-110.76490, 43.48520)   # 417 N Glenwood (Teton Texaco)

    x0_g, y0_g = float(xc[0]), float(yc[0])
    nrow, ncol = ctx["top"].shape
    idom0 = ctx["idomain"][0]
    zone0 = ctx["zone"][0]

    bx = np.empty(n_samples, dtype=np.float32)
    by = np.empty(n_samples, dtype=np.float32)
    filled = 0
    while filled < n_samples:
        need = int((n_samples - filled) * 1.25) + 2048
        # 65% concentrated in Mogul / N Cache smear core (sigma=45 m) +
        # 35% distributed along the 417 N Glenwood <-> 235 N Cache historical smear corridor
        u_mix = rng.random(need)
        is_mogul = u_mix < 0.65
        cx = np.empty(need, dtype=np.float64)
        cy = np.empty(need, dtype=np.float64)

        n_m = int(is_mogul.sum())
        cx[is_mogul] = xm + rng.normal(0.0, 42.0, size=n_m)
        cy[is_mogul] = ym + rng.normal(0.0, 42.0, size=n_m)

        n_g = need - n_m
        t_line = rng.uniform(0.0, 1.0, size=n_g)
        cx[~is_mogul] = xm + t_line * (xg - xm) + rng.normal(0.0, 35.0, size=n_g)
        cy[~is_mogul] = ym + t_line * (yg - ym) + rng.normal(0.0, 35.0, size=n_g)

        in_box = (cx >= x_min) & (cx <= x_max) & (cy >= y_min) & (cy <= y_max)
        cc = np.clip(np.floor((cx - (x0_g - 50.0)) / 100.0).astype(np.int64), 0, ncol - 1)
        rr = np.clip(np.floor(((y0_g + 50.0) - cy) / 100.0).astype(np.int64), 0, nrow - 1)
        ok = in_box & (idom0[rr, cc] == 1) & (zone0[rr, cc] != 9)
        cx, cy = cx[ok], cy[ok]
        take = min(len(cx), n_samples - filled)
        bx[filled : filled + take] = cx[:take].astype(np.float32)
        by[filled : filled + take] = cy[:take].astype(np.float32)
        filled += take
    return bx, by


def sample_point_smear_births(
    n_samples: int,
    lon: float,
    lat: float,
    sigma_m: float,
    tr_wgs_utm: Transformer,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample residual smear births around a localized petroleum site (e.g. 50 S. Millward)."""
    x0, y0 = tr_wgs_utm.transform(lon, lat)
    bx = (x0 + rng.normal(0.0, sigma_m, size=n_samples)).astype(np.float32)
    by = (y0 + rng.normal(0.0, sigma_m, size=n_samples)).astype(np.float32)
    return bx, by


class BenzeneTransportEngine:
    """Zero-variance continuous-mass-decay 3D GPU RWPT engine on 25 m grid."""

    def __init__(
        self,
        ctx: dict[str, Any],
        xc: np.ndarray,
        yc: np.ndarray,
        ne_3d: np.ndarray,
        r_3d: np.ndarray,
        device: torch.device,
    ) -> None:
        self.device = device
        self.nlay, self.nrow, self.ncol = ctx["botm"].shape
        self.x0_grid = float(xc[0])
        self.y0_grid = float(yc[0])
        self.x_west_edge = self.x0_grid - 50.0
        self.y_north_edge = self.y0_grid + 50.0
        self.stride_k = self.nrow * self.ncol

        self.x_lo_dom = self.x_west_edge + 1.0
        self.x_hi_dom = self.x_west_edge + self.ncol * 100.0 - 1.0
        self.y_lo_dom = self.y_north_edge - self.nrow * 100.0 + 1.0
        self.y_hi_dom = self.y_north_edge - 1.0

        # Static 100 m grid geometry on GPU
        top_m = ctx["top"].astype(np.float32)
        botm_m = ctx["botm"].astype(np.float32)
        idom = ctx["idomain"]
        zone = ctx["zone"]
        self.top_t = torch.from_numpy(top_m).to(device).reshape(-1)
        self.botm_t = torch.from_numpy(botm_m).to(device).reshape(self.nlay, -1)
        self.act_flat = torch.from_numpy((idom == 1)).to(device).reshape(-1)
        self.is_bedrock_flat = torch.from_numpy(((zone == 6) | (zone == 9))).to(device).reshape(-1)
        self.ne_flat = torch.from_numpy(np.maximum(ne_3d, 0.05).astype(np.float32)).to(device).reshape(-1)
        self.r_flat = torch.from_numpy(r_3d.astype(np.float32)).to(device).reshape(-1)

        # Static layer upper bounds (L1..L5) for Pollock vertical fractional coord
        upper_m = np.empty_like(botm_m)
        upper_m[0] = top_m
        upper_m[1:] = botm_m[:-1]
        self.upper_t = torch.from_numpy(upper_m).to(device).reshape(self.nlay, -1)

        # 25 m concentration grid geometry (NY_25=160 x NX_25=180)
        self.xc_25 = X_MIN_25 + (np.arange(NX_25, dtype=np.float64) + 0.5) * DX_25
        self.yc_25 = Y_MAX_25 - (np.arange(NY_25, dtype=np.float64) + 0.5) * DX_25
        cc_25_to_100 = np.clip(np.floor((self.xc_25 - self.x_west_edge) / 100.0).astype(np.int64), 0, self.ncol - 1)
        rr_25_to_100 = np.clip(np.floor((self.y_north_edge - self.yc_25) / 100.0).astype(np.int64), 0, self.nrow - 1)
        RR100, CC100 = np.meshgrid(rr_25_to_100, cc_25_to_100, indexing="ij")
        self.RR100 = RR100
        self.CC100 = CC100

        # Floor reporting porosity at 0.15 so bedrock edge doesn't spike ppb artificially
        self.ne_l1_25 = np.maximum(ne_3d[0, RR100, CC100], 0.15).astype(np.float32)
        self.ne_l2_25 = np.maximum(ne_3d[1, RR100, CC100], 0.15).astype(np.float32)
        self.r_l1_25 = r_3d[0, RR100, CC100].astype(np.float32)
        self.r_l2_25 = r_3d[1, RR100, CC100].astype(np.float32)
        self.dz_l2_25 = np.maximum(botm_m[0, RR100, CC100] - botm_m[1, RR100, CC100], 1.0).astype(np.float32)
        self.top_25 = top_m[RR100, CC100].astype(np.float32)
        self.botm0_25 = botm_m[0, RR100, CC100].astype(np.float32)
        self.aq_ok_l1_25 = (idom[0, RR100, CC100] == 1) & (zone[0, RR100, CC100] != 9)
        self.aq_ok_l2_25 = (idom[1, RR100, CC100] == 1) & (zone[1, RR100, CC100] != 9)

        # Losing Flat Creek crossing transect (y-line/cells SW of r=224..242)
        # Identify 100m cells west/south of the losing Flat Creek line for migration tracking
        self.fc_losing_line_x = np.full(self.nrow, -1e9, dtype=np.float32)
        riv = ctx["riv_valid"]
        for i in range(len(riv)):
            rr, cc, gid = int(riv[i, 0]), int(riv[i, 1]), int(riv[i, 2])
            if 224 <= rr <= 242 and gid == 6:
                self.fc_losing_line_x[rr] = max(self.fc_losing_line_x[rr], float(xc[cc]))
        self.fc_losing_x_t = torch.from_numpy(self.fc_losing_line_x).to(device)

        # GPU 25 m denominator buffers (computed per FlowFieldGPU)
        self.ncell_25 = NY_25 * NX_25

    def make_25m_denoms(self, ff: FlowFieldGPU, h_l1_np: np.ndarray) -> tuple[torch.Tensor, torch.Tensor, np.ndarray, np.ndarray]:
        """Compute R * V_pore (m^3) per 25 m cell in L1 and L2 so C_aq (g/m^3) = M_total / denom."""
        h_25 = np.nan_to_num(h_l1_np[self.RR100, self.CC100], nan=0.0)
        dz1_25 = np.clip(np.minimum(self.top_25, h_25) - self.botm0_25, 2.0, 30.0).astype(np.float32)
        wet1 = (np.minimum(self.top_25, h_25) - self.botm0_25 >= 1.5) & self.aq_ok_l1_25
        denom1 = (DX_25 * DX_25 * dz1_25 * self.ne_l1_25 * self.r_l1_25).astype(np.float32)
        denom2 = (DX_25 * DX_25 * self.dz_l2_25 * self.ne_l2_25 * self.r_l2_25).astype(np.float32)
        return (
            torch.from_numpy(denom1).to(self.device).reshape(-1),
            torch.from_numpy(denom2).to(self.device).reshape(-1),
            wet1,
            self.aq_ok_l2_25,
        )

    def _pollock_vel(
        self,
        ff: FlowFieldGPU,
        x: torch.Tensor,
        y: torch.Tensor,
        z: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact divergence-preserving Pollock face-linear pore velocity (m/d)."""
        cf = (x - self.x_west_edge) * 0.01
        rf = (self.y_north_edge - y) * 0.01
        ci = torch.floor(cf).clamp(0, self.ncol - 1).to(torch.int64)
        ri = torch.floor(rf).clamp(0, self.nrow - 1).to(torch.int64)
        fx = (cf - ci.float()).clamp(0.0, 1.0)
        # Note: row r runs north-to-south, so y_south = y_north_edge - (r+1)*100 -> fy_from_south = 1 - (rf - ri)
        fy_north = (rf - ri.float()).clamp(0.0, 1.0)
        fy_south = 1.0 - fy_north

        rc = ri * self.ncol + ci
        # Determine layer k in 0..5 from botm_t (6, nrow*ncol)
        b_all = self.botm_t[:, rc]  # (6, N)
        # Count how many layer bottoms are above z -> gives k in 0..5
        ki = (z.unsqueeze(0) < b_all[:5]).sum(dim=0).clamp(0, 5).to(torch.int64)

        # Layer top/bottom elevations for vertical fractional coord fz_from_bot in [0, 1]
        z_bot = b_all.gather(0, ki.unsqueeze(0)).squeeze(0)
        z_top_raw = self.upper_t[:, rc].gather(0, ki.unsqueeze(0)).squeeze(0)
        z_top = torch.where(ki == 0, ff.z_wt_clamped[rc], z_top_raw)
        fz_top = ((z - z_bot) / (z_top - z_bot).clamp(min=0.2)).clamp(0.0, 1.0)

        vx_w = ff.vx_f[ki, ri, ci]
        vx_e = ff.vx_f[ki, ri, ci + 1]
        vy_n = ff.vy_f[ki, ri, ci]
        vy_s = ff.vy_f[ki, ri + 1, ci]
        vz_t = ff.vz_f[ki, ri, ci]
        vz_b = ff.vz_f[ki + 1, ri, ci]

        vx = (1.0 - fx) * vx_w + fx * vx_e
        vy = (1.0 - fy_south) * vy_s + fy_south * vy_n
        vz = (1.0 - fz_top) * vz_b + fz_top * vz_t
        return vx, vy, vz, ki, ri, ci, rc

    def bin_conc_25m(
        self,
        px: torch.Tensor,
        py: torch.Tensor,
        pz: torch.Tensor,
        pmass: torch.Tensor,
        pactive: torch.Tensor,
        denom1: torch.Tensor,
        denom2: torch.Tensor,
        scale_g_per_unit: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Bin active mobile particle mass onto 25 m L1 and L2 grids (ppb = ug/L = 1000 * g/m^3)."""
        in_box = (
            pactive
            & (pmass > 1e-6)
            & (px >= X_MIN_25) & (px < X_MAX_25)
            & (py > Y_MIN_25) & (py <= Y_MAX_25)
        )
        m1 = torch.zeros(self.ncell_25, dtype=torch.float32, device=self.device)
        m2 = torch.zeros(self.ncell_25, dtype=torch.float32, device=self.device)
        if in_box.any():
            xb = px[in_box]
            yb = py[in_box]
            zb = pz[in_box]
            mb = pmass[in_box]

            c25 = torch.floor((xb - X_MIN_25) / DX_25).clamp(0, NX_25 - 1).to(torch.int64)
            r25 = torch.floor((Y_MAX_25 - yb) / DX_25).clamp(0, NY_25 - 1).to(torch.int64)
            idx25 = r25 * NX_25 + c25

            c100 = torch.floor((xb - self.x_west_edge) * 0.01).clamp(0, self.ncol - 1).to(torch.int64)
            r100 = torch.floor((self.y_north_edge - yb) * 0.01).clamp(0, self.nrow - 1).to(torch.int64)
            rc100 = r100 * self.ncol + c100

            b0 = self.botm_t[0, rc100]
            b1 = self.botm_t[1, rc100]
            is_l1 = zb >= b0
            is_l2 = (zb < b0) & (zb >= b1)

            if is_l1.any():
                m1.scatter_add_(0, idx25[is_l1], mb[is_l1])
            if is_l2.any():
                m2.scatter_add_(0, idx25[is_l2], mb[is_l2])

        fac = float(scale_g_per_unit) * 1000.0  # g/m^3 -> ppb (ug/L)
        c1 = (m1 / denom1) * fac
        c2 = (m2 / denom2) * fac
        return c1, c2

    @torch.no_grad()
    def step_particles(
        self,
        ff: FlowFieldGPU,
        px: torch.Tensor,
        py: torch.Tensor,
        pz: torch.Tensor,
        pmass: torch.Tensor,
        pactive: torch.Tensor,
        dist_m: torch.Tensor,
        c_l1_25_flat: torch.Tensor,
        lam_nom: float,
        dt_days: float,
    ) -> dict[str, float]:
        """Advance all active particles by dt_days with RK2 Pollock advection, Xu & Eckstein
        dispersion, sharp-K reflection, continuous O2-aware biodegradation, and continuous
        flux-proportional sink extraction (dewatering sump, Flat Creek, WSK, Elk Refuge)."""
        idx = torch.nonzero(pactive, as_tuple=False).squeeze(1)
        n = int(idx.numel())
        if n == 0:
            return {
                "biodeg_u": 0.0,
                "sump_u": 0.0,
                "fc_u": 0.0,
                "riv_other_u": 0.0,
                "wsk_u": 0.0,
                "elk_u": 0.0,
                "exit_u": 0.0,
                "past_losing_fc_u": 0.0,
            }

        x = px[idx]
        y = py[idx]
        z = pz[idx]
        m = pmass[idx]
        L = dist_m[idx]

        # 1. RK2 Midpoint Advection with exact Pollock face-linear velocity
        vx1, vy1, vz1, k1, r1, c1, rc1 = self._pollock_vel(ff, x, y, z)
        flat1 = k1 * self.stride_k + rc1
        R1 = self.r_flat[flat1]
        inv_R1 = 1.0 / R1
        half_dt = 0.5 * dt_days

        xm = (x + vx1 * inv_R1 * half_dt).clamp(self.x_lo_dom, self.x_hi_dom)
        ym = (y + vy1 * inv_R1 * half_dt).clamp(self.y_lo_dom, self.y_hi_dom)
        zm = z + vz1 * inv_R1 * half_dt

        vx2, vy2, vz2, km, rm, cm, rcm = self._pollock_vel(ff, xm, ym, zm)
        flatm = km * self.stride_k + rcm
        inv_R2 = 1.0 / self.r_flat[flatm]

        vxe = vx2 * inv_R2
        vye = vy2 * inv_R2
        vze = vz2 * inv_R2

        dx_adv = vxe * dt_days
        dy_adv = vye * dt_days
        dz_adv = vze * dt_days

        vmag = torch.sqrt(vxe * vxe + vye * vye + vze * vze)
        vh = torch.sqrt(vxe * vxe + vye * vye)
        step_d = vmag * dt_days
        L_new = L + step_d

        # 2. Xu & Eckstein (1995) scale-dependent 3D velocity-aligned dispersion
        # Slightly bounded for downtown urban plume scale (1.5..12 m)
        logL = torch.log10(L_new.clamp(min=10.0))
        alpha_L = (0.83 * torch.pow(logL, 2.414)).clamp(1.5, 14.0)
        alpha_TH = 0.12 * alpha_L
        alpha_TV = 0.015 * alpha_L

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

        z1 = torch.randn(n, device=self.device) * sL
        z2 = torch.randn(n, device=self.device) * sTH
        z3 = torch.randn(n, device=self.device) * sTV

        xn = x + dx_adv + (z1 * e1x + z2 * e2x + z3 * e3x)
        yn = y + dy_adv + (z1 * e1y + z2 * e2y + z3 * e3y)
        zn = z + dz_adv + (z1 * e1z + z3 * e3z)

        # 3. Sharp-K / Bedrock reflection (keeps plume in alluvial valley along East GV Butte)
        cn = torch.floor((xn - self.x_west_edge) * 0.01).clamp(0, self.ncol - 1).to(torch.int64)
        rn = torch.floor((self.y_north_edge - yn) * 0.01).clamp(0, self.nrow - 1).to(torch.int64)
        rcn = rn * self.ncol + cn
        kn = (zn.unsqueeze(0) < self.botm_t[:5, rcn]).sum(dim=0).clamp(0, 5).to(torch.int64)
        flat_n = kn * self.stride_k + rcn

        flux_old = ff.vmag_flat[flat1] * self.ne_flat[flat1]
        flux_new = ff.vmag_flat[flat_n] * self.ne_flat[flat_n]
        flux_ratio = flux_new / flux_old.clamp(min=1e-9)

        alluv_to_bed = (~self.is_bedrock_flat[flat1]) & self.is_bedrock_flat[flat_n]
        sharp_drop = alluv_to_bed | ((flux_ratio < 0.20) & (ff.q_sump_flat[flat_n] <= 0.0))
        if sharp_drop.any():
            p_acc = torch.sqrt(flux_ratio.clamp(0.0, 1.0)).clamp(max=1.0)
            reject = sharp_drop & (torch.rand(n, device=self.device) > p_acc)
            if reject.any():
                # Tangential slide along alluvial wall
                flat_xk = k1 * self.stride_k + r1 * self.ncol + cn
                flat_yk = k1 * self.stride_k + rn * self.ncol + c1
                fx_ok = (~self.is_bedrock_flat[flat_xk]) & ((ff.vmag_flat[flat_xk] * self.ne_flat[flat_xk]) >= 0.20 * flux_old)
                fy_ok = (~self.is_bedrock_flat[flat_yk]) & ((ff.vmag_flat[flat_yk] * self.ne_flat[flat_yk]) >= 0.20 * flux_old)
                xn_r = torch.where(fx_ok, xn, x)
                yn_r = torch.where(fx_ok, y, torch.where(fy_ok, yn, y))
                xn = torch.where(reject, xn_r, xn)
                yn = torch.where(reject, yn_r, yn)
                zn = torch.where(reject, z, zn)

        # Inactive cell reflection
        oob = (xn < self.x_lo_dom) | (xn > self.x_hi_dom) | (yn < self.y_lo_dom) | (yn > self.y_hi_dom)
        cn2 = torch.floor((xn - self.x_west_edge) * 0.01).clamp(0, self.ncol - 1).to(torch.int64)
        rn2 = torch.floor((self.y_north_edge - yn) * 0.01).clamp(0, self.nrow - 1).to(torch.int64)
        rcn2 = rn2 * self.ncol + cn2
        kn2 = (zn.unsqueeze(0) < self.botm_t[:5, rcn2]).sum(dim=0).clamp(0, 5).to(torch.int64)
        flat2 = kn2 * self.stride_k + rcn2
        inact = oob | (~self.act_flat[flat2])
        if inact.any():
            xn = torch.where(inact, x, xn)
            yn = torch.where(inact, y, yn)
            zn = torch.where(inact, z, zn)
            cn2 = torch.floor((xn - self.x_west_edge) * 0.01).clamp(0, self.ncol - 1).to(torch.int64)
            rn2 = torch.floor((self.y_north_edge - yn) * 0.01).clamp(0, self.nrow - 1).to(torch.int64)
            rcn2 = rn2 * self.ncol + cn2
            kn2 = (zn.unsqueeze(0) < self.botm_t[:5, rcn2]).sum(dim=0).clamp(0, 5).to(torch.int64)
            flat2 = kn2 * self.stride_k + rcn2

        # Vertical reflection at water table & bedrock base
        z_top_cap = ff.z_wt_clamped[rcn2]
        z_bot_cap = self.botm_t[5, rcn2] + 0.5
        over_top = zn > z_top_cap
        if over_top.any():
            zn = torch.where(over_top, (2.0 * z_top_cap - zn).clamp(min=z_bot_cap, max=z_top_cap), zn)
        under_bot = zn < z_bot_cap
        if under_bot.any():
            zn = torch.where(under_bot, (2.0 * z_bot_cap - zn).clamp(min=z_bot_cap, max=z_top_cap), zn)

        # Recompute final cell & layer after vertical reflection
        kn2 = (zn.unsqueeze(0) < self.botm_t[:5, rcn2]).sum(dim=0).clamp(0, 5).to(torch.int64)
        flat2 = kn2 * self.stride_k + rcn2
        R2 = self.r_flat[flat2]
        vp2 = ff.vpore_flat[flat2]

        # 4. Zero-Variance Continuous Mass Decay (O2-depleted core C > 200 ppb -> 50% lambda)
        in_25 = (xn >= X_MIN_25) & (xn < X_MAX_25) & (yn > Y_MIN_25) & (yn <= Y_MAX_25)
        c25_idx = (
            torch.floor((Y_MAX_25 - yn) / DX_25).clamp(0, NY_25 - 1).to(torch.int64) * NX_25
            + torch.floor((xn - X_MIN_25) / DX_25).clamp(0, NX_25 - 1).to(torch.int64)
        )
        c_local = torch.where(in_25 & (kn2 == 0), c_l1_25_flat[c25_idx], torch.zeros_like(m))
        lam_eff = torch.where(c_local > CORE_CONC_THRESH_PPB, 0.5 * lam_nom, lam_nom)
        f_decay = 1.0 - torch.exp(-lam_eff * dt_days)
        dm_bio = m * f_decay
        m = m - dm_bio
        biodeg_u = float(dm_bio.sum(dtype=torch.float64).item())

        # 5. Zero-Variance Continuous Sink Extraction (Dewatering Sump, WSK, Elk Refuge, Gaining Flat Creek)
        # Rate = Q_ext / (R * V_pore) -> exact match to Q_ext * C_aq!
        denom_rv = (R2 * vp2).clamp(min=10.0)

        # (a) Excavation Dewatering Sump
        qs = ff.q_sump_flat[flat2]
        sump_u = 0.0
        if (qs > 0.0).any():
            f_s = 1.0 - torch.exp(-qs * dt_days / denom_rv)
            dm_s = m * f_s
            m = m - dm_s
            sump_u = float(dm_s.sum(dtype=torch.float64).item())

        # (b) West Snow King municipal well (P69746.0W)
        qw = ff.q_wsk_flat[flat2]
        wsk_u = 0.0
        if (qw > 0.0).any():
            f_w = 1.0 - torch.exp(-qw * dt_days / denom_rv)
            dm_w = m * f_w
            m = m - dm_w
            wsk_u = float(dm_w.sum(dtype=torch.float64).item())

        # (c) Elk Refuge municipal wellfield
        qe = ff.q_elk_flat[flat2]
        elk_u = 0.0
        if (qe > 0.0).any():
            f_e = 1.0 - torch.exp(-qe * dt_days / denom_rv)
            dm_e = m * f_e
            m = m - dm_e
            elk_u = float(dm_e.sum(dtype=torch.float64).item())

        # (d) Gaining Flat Creek (L1, Q_riv < 0 -> r=215..223) + any other gaining river
        qfc = torch.where(kn2 == 0, ff.q_riv_gain_fc_l1[rcn2], torch.zeros_like(m))
        fc_u = 0.0
        if (qfc > 0.0).any():
            f_fc = 1.0 - torch.exp(-qfc * dt_days / denom_rv)
            dm_fc = m * f_fc
            m = m - dm_fc
            fc_u = float(dm_fc.sum(dtype=torch.float64).item())

        qro = torch.where(kn2 == 0, (ff.q_riv_gain_l1[rcn2] - ff.q_riv_gain_fc_l1[rcn2]).clamp(min=0.0), torch.zeros_like(m))
        riv_other_u = 0.0
        if (qro > 0.0).any():
            f_ro = 1.0 - torch.exp(-qro * dt_days / denom_rv)
            dm_ro = m * f_ro
            m = m - dm_ro
            riv_other_u = float(dm_ro.sum(dtype=torch.float64).item())

        # Track mass exiting the 25 m local domain or dropping below mass cutoff
        out_25 = ~in_25
        exit_u = float(m[out_25].sum(dtype=torch.float64).item()) if out_25.any() else 0.0
        below_cut = (~out_25) & (m <= 1e-6)
        cutoff_u = float(m[below_cut].sum(dtype=torch.float64).item()) if below_cut.any() else 0.0
        still_alive = (~out_25) & (m > 1e-6)

        # Write back updated particle tensors
        px[idx] = xn
        py[idx] = yn
        pz[idx] = zn
        pmass[idx] = torch.where(still_alive, m, torch.zeros_like(m))
        pactive[idx] = still_alive
        dist_m[idx] = L_new

        return {
            "biodeg_u": biodeg_u,
            "sump_u": sump_u,
            "fc_u": fc_u,
            "riv_other_u": riv_other_u,
            "wsk_u": wsk_u,
            "elk_u": elk_u,
            "exit_u": exit_u,
            "cutoff_u": cutoff_u,
        }


def sample_receptor_ppb(
    c_l1_2d: np.ndarray,
    c_l2_2d: np.ndarray,
    tr_wgs_utm: Transformer,
    lon: float,
    lat: float,
    radius_cells: int = 1,
) -> tuple[float, float]:
    """Sample receptor concentration (ppb) in L1 and L2 (max in small neighborhood)."""
    x, y = tr_wgs_utm.transform(lon, lat)
    c = int(np.clip(math.floor((x - X_MIN_25) / DX_25), 0, NX_25 - 1))
    r = int(np.clip(math.floor((Y_MAX_25 - y) / DX_25), 0, NY_25 - 1))
    r0, r1 = max(0, r - radius_cells), min(NY_25, r + radius_cells + 1)
    c0, c1 = max(0, c - radius_cells), min(NX_25, c + radius_cells + 1)
    return float(c_l1_2d[r0:r1, c0:c1].max()), float(c_l2_2d[r0:r1, c0:c1].max())


def compute_plume_metrics_2d(
    c_l1_2d: np.ndarray,
    c_l2_2d: np.ndarray,
    xc_25: np.ndarray,
    yc_25: np.ndarray,
    mogul_xy: tuple[float, float],
) -> dict[str, float]:
    """Compute plume area (ha) and max SW reach (m) from Mogul."""
    cell_ha = (DX_25 * DX_25) / 10000.0  # 0.0625 ha
    c_max = np.maximum(c_l1_2d, c_l2_2d)
    a1 = float((c_max >= 1.0).sum()) * cell_ha
    a5 = float((c_max >= 5.0).sum()) * cell_ha
    a50 = float((c_max >= 50.0).sum()) * cell_ha

    mx, my = mogul_xy
    YY, XX = np.meshgrid(yc_25, xc_25, indexing="ij")
    dist_sw = np.hypot(XX - mx, YY - my)
    # Only measure downgradient (west or south of Mogul)
    is_dg = (XX <= mx + 100.0) & (YY <= my + 100.0)
    m5 = (c_max >= 5.0) & is_dg
    m1 = (c_max >= 1.0) & is_dg
    reach_5_m = float(dist_sw[m5].max()) if np.any(m5) else 0.0
    reach_1_m = float(dist_sw[m1].max()) if np.any(m1) else 0.0

    return {
        "max_l1_ppb": round(float(c_l1_2d.max()), 1),
        "max_l2_ppb": round(float(c_l2_2d.max()), 1),
        "area_gt1_ha": round(a1, 2),
        "area_gt5_ha": round(a5, 2),
        "area_gt50_ha": round(a50, 2),
        "reach_5ppb_m": round(reach_5_m, 0),
        "reach_1ppb_m": round(reach_1_m, 0),
    }


def run_transport_branch(
    name: str,
    engine: BenzeneTransportEngine,
    ff_dewater: FlowFieldGPU,
    ff_ambient: FlowFieldGPU,
    denom1_dw: torch.Tensor,
    denom2_dw: torch.Tensor,
    wet1_dw: np.ndarray,
    wet2_dw: np.ndarray,
    denom1_amb: torch.Tensor,
    denom2_amb: torch.Tensor,
    wet1_amb: np.ndarray,
    wet2_amb: np.ndarray,
    init_state: dict[str, torch.Tensor],
    birth_x_t: torch.Tensor,
    birth_y_t: torch.Tensor,
    birth_z_off_t: torch.Tensor,
    scale_g_per_unit: float,
    lam_nom: float,
    snap_days: list[int],
    tr_wgs_utm: Transformer,
    mogul_xy: tuple[float, float],
    n_pool: int = N_POOL,
    n_emit_day: int = N_EMIT_DAY,
    ring_days: int = RING_DAYS,
    start_ring_step: int = SPINUP_DAYS,
    record_grids: bool = True,
) -> dict[str, Any]:
    """Run 365 d active dewatering + 365 d recovery from cloned spin-up equilibrium."""
    t0 = time.perf_counter()
    px = init_state["px"].clone()
    py = init_state["py"].clone()
    pz = init_state["pz"].clone()
    pmass = init_state["pmass"].clone()
    pactive = init_state["pactive"].clone()
    dist_m = init_state["dist_m"].clone()
    c_l1_cur = init_state["c_l1_cur"].clone()

    total_days = DEWATER_DAYS + RECOVERY_DAYS
    snap_set = {d: i for i, d in enumerate(snap_days)}
    n_snaps = len(snap_days)

    conc_l1_snaps = np.zeros((n_snaps, NY_25, NX_25), dtype=np.float32) if record_grids else None
    conc_l2_snaps = np.zeros((n_snaps, NY_25, NX_25), dtype=np.float32) if record_grids else None

    ts_records: list[dict[str, Any]] = []
    # Rolling 10-day accumulators for smooth flux rates at snapshots + exact steady dewatering window (day 181..365)
    roll_sump = np.zeros(total_days + 1, dtype=np.float64)
    roll_fc = np.zeros(total_days + 1, dtype=np.float64)
    roll_riv_other = np.zeros(total_days + 1, dtype=np.float64)
    roll_bio = np.zeros(total_days + 1, dtype=np.float64)
    roll_wsk = np.zeros(total_days + 1, dtype=np.float64)
    roll_elk = np.zeros(total_days + 1, dtype=np.float64)
    roll_exit = np.zeros(total_days + 1, dtype=np.float64)
    roll_evict = np.zeros(total_days + 1, dtype=np.float64)
    roll_cutoff = np.zeros(total_days + 1, dtype=np.float64)

    # Mass moving past losing Flat Creek (SW of Flat Creek r=224..242) measured directly on the 25 m grid
    # and by tracking particles entering the corridor toward 175 N Jackson & West Snow King
    x_fc_cut, y_fc_cut = tr_wgs_utm.transform(-110.7675, 43.4810)  # losing Flat Creek mid-downtown line

    def capture_snap(day_idx: int, ff_cur: FlowFieldGPU, d1: torch.Tensor, d2: torch.Tensor, w1: np.ndarray, w2: np.ndarray) -> None:
        c1_flat, c2_flat = engine.bin_conc_25m(px, py, pz, pmass, pactive, d1, d2, scale_g_per_unit)
        c1_2d = np.where(w1, c1_flat.detach().cpu().numpy().reshape(NY_25, NX_25), 0.0).astype(np.float32)
        c2_2d = np.where(w2, c2_flat.detach().cpu().numpy().reshape(NY_25, NX_25), 0.0).astype(np.float32)
        # Very light sub-cell kernel smoothing (sigma=0.45 px = 11 m) for clean contour aesthetics
        c1_sm = np.where(w1, gaussian_filter(c1_2d, sigma=0.45), 0.0).astype(np.float32)
        c2_sm = np.where(w2, gaussian_filter(c2_2d, sigma=0.45), 0.0).astype(np.float32)

        si = snap_set[day_idx]
        if record_grids:
            assert conc_l1_snaps is not None and conc_l2_snaps is not None
            conc_l1_snaps[si] = c1_sm
            conc_l2_snaps[si] = c2_sm

        # 10-day trailing mean fluxes (g/day)
        d0 = max(1, day_idx - 9)
        if day_idx == 0:
            sump_gd = fc_gd = bio_gd = wsk_gd = 0.0
        else:
            sump_gd = float(roll_sump[d0 : day_idx + 1].mean()) * scale_g_per_unit
            fc_gd = float(roll_fc[d0 : day_idx + 1].mean()) * scale_g_per_unit
            bio_gd = float(roll_bio[d0 : day_idx + 1].mean()) * scale_g_per_unit
            wsk_gd = float(roll_wsk[d0 : day_idx + 1].mean()) * scale_g_per_unit

        q_sump_m3d = ff_cur.q_sump_total_m3d
        sump_ppb = (sump_gd / q_sump_m3d * 1000.0) if q_sump_m3d > 1.0 else 0.0
        wsk_ppb_well = (wsk_gd / ff_cur.q_wsk_total_m3d * 1000.0) if ff_cur.q_wsk_total_m3d > 1.0 else 0.0

        pm = compute_plume_metrics_2d(c1_sm, c2_sm, engine.xc_25, engine.yc_25, mogul_xy)
        mog_l1, mog_l2 = sample_receptor_ppb(c1_sm, c2_sm, tr_wgs_utm, LANDMARKS["mogul_sump"]["lon"], LANDMARKS["mogul_sump"]["lat"], 1)
        mil_l1, mil_l2 = sample_receptor_ppb(c1_sm, c2_sm, tr_wgs_utm, LANDMARKS["millward_50"]["lon"], LANDMARKS["millward_50"]["lat"], 1)
        j175_l1, j175_l2 = sample_receptor_ppb(c1_sm, c2_sm, tr_wgs_utm, LANDMARKS["jackson_175"]["lon"], LANDMARKS["jackson_175"]["lat"], 2)
        hh_l1, hh_l2 = sample_receptor_ppb(c1_sm, c2_sm, tr_wgs_utm, LANDMARKS["hidden_hollow"]["lon"], LANDMARKS["hidden_hollow"]["lat"], 1)
        wsk_l1, wsk_l2 = sample_receptor_ppb(c1_sm, c2_sm, tr_wgs_utm, LANDMARKS["west_snow_king"]["lon"], LANDMARKS["west_snow_king"]["lat"], 2)
        tsq_l1, tsq_l2 = sample_receptor_ppb(c1_sm, c2_sm, tr_wgs_utm, LANDMARKS["town_square"]["lon"], LANDMARKS["town_square"]["lat"], 1)

        # Mass currently stored in aquifer (g) & fraction past losing Flat Creek toward 175 N Jackson / WSK
        m_act = pmass[pactive]
        x_act = px[pactive]
        y_act = py[pactive]
        mass_aq_g = float(m_act.sum().item()) * scale_g_per_unit
        past_fc_mask = (x_act < x_fc_cut) | (y_act < y_fc_cut - 200.0)
        mass_past_fc_g = float(m_act[past_fc_mask].sum().item()) * scale_g_per_unit if past_fc_mask.any() else 0.0

        ts_records.append({
            "day": int(day_idx),
            "phase": "baseline" if day_idx == 0 else ("dewatering" if day_idx <= DEWATER_DAYS else "recovery"),
            "sump_ppb": round(sump_ppb, 2),
            "sump_g_day": round(sump_gd, 2),
            "flat_creek_g_day": round(fc_gd, 2),
            "biodeg_g_day": round(bio_gd, 2),
            "wsk_extracted_g_day": round(wsk_gd, 4),
            "wsk_well_ppb": round(wsk_ppb_well, 4),
            "aquifer_mass_g": round(mass_aq_g, 1),
            "past_losing_fc_mass_g": round(mass_past_fc_g, 1),
            "receptors_ppb": {
                "mogul_l1": round(mog_l1, 1),
                "mogul_l2": round(mog_l2, 1),
                "millward_50_l1": round(mil_l1, 2),
                "millward_50_l2": round(mil_l2, 2),
                "jackson_175_l1": round(j175_l1, 2),
                "jackson_175_l2": round(j175_l2, 2),
                "hidden_hollow_l1": round(hh_l1, 2),
                "west_snow_king_l1": round(wsk_l1, 3),
                "west_snow_king_l2": round(wsk_l2, 3),
                "town_square_l1": round(tsq_l1, 2),
            },
            **pm,
        })

    # Day 0 snapshot (end of spinup, still on ambient flow)
    capture_snap(0, ff_ambient, denom1_amb, denom2_amb, wet1_amb, wet2_amb)

    # Track exact mass crossing losing Flat Creek into downgradient corridor during steady dewatering (day 181..365)
    # Using a particle boolean flag `crossed_fc` reset on each new emission!
    crossed_fc = ((px < x_fc_cut) | (py < y_fc_cut - 200.0)) & pactive
    cross_fc_u_daily = np.zeros(total_days + 1, dtype=np.float64)
    m_aq_180_u = 0.0
    m_aq_365_u = 0.0

    for d in range(1, total_days + 1):
        in_dw = d <= DEWATER_DAYS
        ff_cur = ff_dewater if in_dw else ff_ambient
        d1_cur = denom1_dw if in_dw else denom1_amb
        d2_cur = denom2_dw if in_dw else denom2_amb
        w1_cur = wet1_dw if in_dw else wet1_amb
        w2_cur = wet2_dw if in_dw else wet2_amb

        # Emit fresh batch of particles into ring slot (record any active mass evicted from overwritten slot)
        slot = (start_ring_step + d) % ring_days
        i0 = slot * n_emit_day
        i1 = i0 + n_emit_day
        slot_act = pactive[i0:i1]
        if slot_act.any():
            roll_evict[d] = float(pmass[i0:i1][slot_act].sum(dtype=torch.float64).item())
        bx = birth_x_t[i0:i1]
        by = birth_y_t[i0:i1]
        c_b = torch.floor((bx - engine.x_west_edge) * 0.01).clamp(0, engine.ncol - 1).to(torch.int64)
        r_b = torch.floor((engine.y_north_edge - by) * 0.01).clamp(0, engine.nrow - 1).to(torch.int64)
        rc_b = r_b * engine.ncol + c_b
        z_wt_b = ff_cur.z_wt_clamped[rc_b]
        b0_b = engine.botm_t[0, rc_b]
        # Shallow LNAPL smear zone (0.3..4.0 m below water table, bounded above botm[0] + 0.5)
        dz_sm = (z_wt_b - b0_b - 0.5).clamp(min=0.5, max=4.0)
        px[i0:i1] = bx
        py[i0:i1] = by
        pz[i0:i1] = z_wt_b - birth_z_off_t[i0:i1] * dz_sm
        pmass[i0:i1] = 1.0
        pactive[i0:i1] = True
        dist_m[i0:i1] = 10.0
        crossed_fc[i0:i1] = False

        # Refresh L1 25m concentration every 5 days for O2-depleted core check (C > 200 ppb)
        if d % 5 == 1:
            c_l1_cur, _ = engine.bin_conc_25m(px, py, pz, pmass, pactive, d1_cur, d2_cur, scale_g_per_unit)

        stats = engine.step_particles(
            ff_cur, px, py, pz, pmass, pactive, dist_m, c_l1_cur, lam_nom, DT_DAYS
        )
        roll_sump[d] = stats["sump_u"]
        roll_fc[d] = stats["fc_u"]
        roll_riv_other[d] = stats["riv_other_u"]
        roll_bio[d] = stats["biodeg_u"]
        roll_wsk[d] = stats["wsk_u"]
        roll_elk[d] = stats["elk_u"]
        roll_exit[d] = stats["exit_u"]
        roll_cutoff[d] = stats["cutoff_u"]

        # Track exact stored aquifer mass at start (end of day 180) and end (end of day 365) of steady budget window
        if d == 180:
            m_aq_180_u = float(pmass[pactive].sum(dtype=torch.float64).item())
        elif d == DEWATER_DAYS:
            m_aq_365_u = float(pmass[pactive].sum(dtype=torch.float64).item())

        # Track newly-crossing downgradient flux past losing Flat Creek toward 175 N Jackson / WSK
        now_past = pactive & (~crossed_fc) & ((px < x_fc_cut) | (py < y_fc_cut - 200.0))
        if now_past.any():
            cross_fc_u_daily[d] = float(pmass[now_past].sum(dtype=torch.float64).item())
            crossed_fc[now_past] = True

        if d in snap_set:
            capture_snap(d, ff_cur, d1_cur, d2_cur, w1_cur, w2_cur)

    # Steady-state dewatering mass budget averaged over second half of active dewatering (days 181..365)
    win_days = float(DEWATER_DAYS - 180)
    m_in_g_day = float(n_emit_day) * scale_g_per_unit
    sump_ss = float(roll_sump[181 : DEWATER_DAYS + 1].mean()) * scale_g_per_unit
    fc_ss = float(roll_fc[181 : DEWATER_DAYS + 1].mean()) * scale_g_per_unit
    riv_other_ss = float(roll_riv_other[181 : DEWATER_DAYS + 1].mean()) * scale_g_per_unit
    bio_ss = float(roll_bio[181 : DEWATER_DAYS + 1].mean()) * scale_g_per_unit
    wsk_ss = float(roll_wsk[181 : DEWATER_DAYS + 1].mean()) * scale_g_per_unit
    elk_ss = float(roll_elk[181 : DEWATER_DAYS + 1].mean()) * scale_g_per_unit
    exit_ss = float(roll_exit[181 : DEWATER_DAYS + 1].mean()) * scale_g_per_unit
    evict_ss = float(roll_evict[181 : DEWATER_DAYS + 1].mean()) * scale_g_per_unit
    cutoff_ss = float(roll_cutoff[181 : DEWATER_DAYS + 1].mean()) * scale_g_per_unit
    past_losing_fc_ss = float(cross_fc_u_daily[181 : DEWATER_DAYS + 1].mean()) * scale_g_per_unit

    # Exact transient storage-inclusive mass conservation over days 181..365:
    #   M_in + (M_aq_init - M_aq_final) / dt  ==  all sinks + ring-buffer eviction + mass cutoff
    storage_release_g_day = ((m_aq_180_u - m_aq_365_u) / win_days) * scale_g_per_unit
    sink_sum = sump_ss + fc_ss + riv_other_ss + bio_ss + wsk_ss + elk_ss + exit_ss + evict_ss + cutoff_ss
    total_supply_g_day = m_in_g_day + storage_release_g_day
    mass_closure_pct = 100.0 * sink_sum / max(total_supply_g_day, 1e-9)
    q_sump_m3d = ff_dewater.q_sump_total_m3d
    sump_ppb_ss = (sump_ss / q_sump_m3d * 1000.0) if q_sump_m3d > 1.0 else 0.0
    wsk_ppb_ss = (wsk_ss / ff_dewater.q_wsk_total_m3d * 1000.0) if ff_dewater.q_wsk_total_m3d > 1.0 else 0.0

    # End-of-dewatering (day 365) and end-of-recovery (day 730) records
    rec_365 = [r for r in ts_records if r["day"] == DEWATER_DAYS][0]
    rec_730 = [r for r in ts_records if r["day"] == total_days][0]

    elapsed = time.perf_counter() - t0
    print(
        f"  [BENZENE {name:12s}] {elapsed:.1f}s | M_in={m_in_g_day:.1f} g/d | "
        f"Sump={sump_ss:.1f} g/d ({100*sump_ss/m_in_g_day:.1f}%, {sump_ppb_ss:.1f} ppb) | "
        f"FlatCrk={fc_ss:.1f} g/d ({100*fc_ss/m_in_g_day:.1f}%) | "
        f"PastLosingFC={past_losing_fc_ss:.1f} g/d ({100*past_losing_fc_ss/m_in_g_day:.1f}%) | "
        f"Biodeg={bio_ss:.1f} g/d ({100*bio_ss/m_in_g_day:.1f}%) | "
        f"dS/dt={-storage_release_g_day:+.1f} g/d | Closure={mass_closure_pct:.2f}% | "
        f"WSK={wsk_ppb_ss:.3f} ppb | 175N={rec_365['receptors_ppb']['jackson_175_l1']:.2f} ppb | "
        f"Area>5={rec_365['area_gt5_ha']:.1f} ha"
    )

    return {
        "conc_l1": conc_l1_snaps,
        "conc_l2": conc_l2_snaps,
        "timeseries": ts_records,
        "elapsed_s": round(elapsed, 2),
        "steady_dewater_budget": {
            "source_loading_g_day": round(m_in_g_day, 2),
            "storage_release_g_day": round(storage_release_g_day, 2),
            "sump_g_day": round(sump_ss, 2),
            "sump_pct": round(100.0 * sump_ss / m_in_g_day, 2),
            "sump_raw_ppb": round(sump_ppb_ss, 1),
            "sump_x_epa_mcl": round(sump_ppb_ss / EPA_MCL_PPB, 1),
            "sump_annual_kg": round(sump_ss * 365.0 / 1000.0, 2),
            "flat_creek_gaining_g_day": round(fc_ss, 2),
            "flat_creek_gaining_pct": round(100.0 * fc_ss / m_in_g_day, 2),
            "other_gaining_river_g_day": round(riv_other_ss, 4),
            "past_losing_flat_creek_g_day": round(past_losing_fc_ss, 2),
            "past_losing_flat_creek_pct": round(100.0 * past_losing_fc_ss / m_in_g_day, 2),
            "wsk_well_g_day": round(wsk_ss, 4),
            "wsk_well_pct": round(100.0 * wsk_ss / m_in_g_day, 4),
            "wsk_well_ppb": round(wsk_ppb_ss, 4),
            "elk_refuge_g_day": round(elk_ss, 4),
            "biodegradation_g_day": round(bio_ss, 2),
            "biodegradation_pct": round(100.0 * bio_ss / m_in_g_day, 2),
            "domain_exit_g_day": round(exit_ss, 3),
            "ring_eviction_g_day": round(evict_ss, 4),
            "mass_closure_pct": round(mass_closure_pct, 2),
        },
        "day365_snapshot": rec_365,
        "day730_recovery": rec_730,
    }


def run_spinup(
    engine: BenzeneTransportEngine,
    ff_s0: FlowFieldGPU,
    denom1_s0: torch.Tensor,
    denom2_s0: torch.Tensor,
    wet1_s0: np.ndarray,
    birth_x_t: torch.Tensor,
    birth_y_t: torch.Tensor,
    birth_z_off_t: torch.Tensor,
    lam_nom: float,
    target_peak_ppb: float,
    spinup_days: int = SPINUP_DAYS,
    n_pool: int = N_POOL,
    n_emit_day: int = N_EMIT_DAY,
    ring_days: int = RING_DAYS,
) -> tuple[dict[str, torch.Tensor], float]:
    """Run 3-year S0 ambient spin-up with dynamic O2-core calibration -> freeze exact scale_g_per_unit."""
    t0 = time.perf_counter()
    device = engine.device
    px = torch.zeros(n_pool, dtype=torch.float32, device=device)
    py = torch.zeros(n_pool, dtype=torch.float32, device=device)
    pz = torch.zeros(n_pool, dtype=torch.float32, device=device)
    pmass = torch.zeros(n_pool, dtype=torch.float32, device=device)
    pactive = torch.zeros(n_pool, dtype=torch.bool, device=device)
    dist_m = torch.full((n_pool,), 10.0, dtype=torch.float32, device=device)

    c_l1_cur = torch.zeros(engine.ncell_25, dtype=torch.float32, device=device)
    wet1_t = torch.from_numpy(wet1_s0).to(device).reshape(-1)
    scale_est = 1.0

    for d in range(1, spinup_days + 1):
        slot = d % ring_days
        i0 = slot * n_emit_day
        i1 = i0 + n_emit_day
        bx = birth_x_t[i0:i1]
        by = birth_y_t[i0:i1]
        c_b = torch.floor((bx - engine.x_west_edge) * 0.01).clamp(0, engine.ncol - 1).to(torch.int64)
        r_b = torch.floor((engine.y_north_edge - by) * 0.01).clamp(0, engine.nrow - 1).to(torch.int64)
        rc_b = r_b * engine.ncol + c_b
        z_wt_b = ff_s0.z_wt_clamped[rc_b]
        b0_b = engine.botm_t[0, rc_b]
        dz_sm = (z_wt_b - b0_b - 0.5).clamp(min=0.5, max=4.0)
        px[i0:i1] = bx
        py[i0:i1] = by
        pz[i0:i1] = z_wt_b - birth_z_off_t[i0:i1] * dz_sm
        pmass[i0:i1] = 1.0
        pactive[i0:i1] = True
        dist_m[i0:i1] = 10.0

        if d % 10 == 0 or d == spinup_days:
            c1_raw, _ = engine.bin_conc_25m(px, py, pz, pmass, pactive, denom1_s0, denom2_s0, 1.0)
            c1_wet = torch.where(wet1_t, c1_raw, torch.zeros_like(c1_raw))
            # Smooth peak on 25 m grid matches reported smoothed peak
            c1_np = gaussian_filter(c1_wet.detach().cpu().numpy().reshape(NY_25, NX_25), sigma=0.45)
            c1_np = np.where(wet1_s0, c1_np, 0.0)
            peak_raw = float(c1_np.max())
            if peak_raw > 1e-6:
                scale_est = target_peak_ppb / peak_raw
            c_l1_cur = c1_raw * scale_est

        engine.step_particles(ff_s0, px, py, pz, pmass, pactive, dist_m, c_l1_cur, lam_nom, DT_DAYS)

    # Final exact calibration scale at equilibrium
    c1_raw, _ = engine.bin_conc_25m(px, py, pz, pmass, pactive, denom1_s0, denom2_s0, 1.0)
    c1_np = gaussian_filter(
        np.where(wet1_s0, c1_raw.detach().cpu().numpy().reshape(NY_25, NX_25), 0.0),
        sigma=0.45,
    )
    c1_np = np.where(wet1_s0, c1_np, 0.0)
    scale_final = target_peak_ppb / max(float(c1_np.max()), 1e-6)
    c_l1_final = c1_raw * scale_final

    print(
        f"  [SPINUP {spinup_days}d] {time.perf_counter()-t0:.1f}s | active={int(pactive.sum().item()):,} | "
        f"calibrated M_dot={n_emit_day * scale_final:.2f} g/day -> L1 peak={target_peak_ppb:.1f} ppb"
    )
    state = {
        "px": px,
        "py": py,
        "pz": pz,
        "pmass": pmass,
        "pactive": pactive,
        "dist_m": dist_m,
        "c_l1_cur": c_l1_final,
    }
    return state, scale_final


# =============================================================================
# 3. Diagnostic QA Figure (6-Panel Verification)
# =============================================================================

def render_qa_figure(
    out_path: Path,
    xc_25: np.ndarray,
    yc_25: np.ndarray,
    dd_150_25: np.ndarray,
    dd_400_25: np.ndarray,
    b_s0: dict[str, Any],
    b_s1: dict[str, Any],
    b_s2: dict[str, Any],
    tr_wgs_utm: Transformer,
) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(18, 11), dpi=140, facecolor="#f7f6f2")
    extent = [X_MIN_25 / 1000.0, X_MAX_25 / 1000.0, Y_MIN_25 / 1000.0, Y_MAX_25 / 1000.0]

    # Pick day 365 snapshot index
    idx_365 = SNAP_DAYS_LIST.index(DEWATER_DAYS)
    c0 = b_s0["conc_l1"][idx_365]
    c1 = b_s1["conc_l1"][idx_365]
    c2 = b_s2["conc_l1"][idx_365]
    c2_l2 = b_s2["conc_l2"][idx_365]

    lm_pts = {}
    for k, lm in LANDMARKS.items():
        x, y = tr_wgs_utm.transform(lm["lon"], lm["lat"])
        lm_pts[k] = (x / 1000.0, y / 1000.0, lm["label"])

    panels = [
        (axes[0, 0], c0, None, "S0 · 0 GPM Ambient (Day 365, L1)"),
        (axes[0, 1], c1, dd_150_25, "S1 · 150 GPM Mogul L1 + Drawdown (ft)"),
        (axes[0, 2], c2, dd_400_25, "S2 · 400 GPM Mogul L1+L2 + Drawdown (ft)"),
        (axes[1, 0], c2_l2, dd_400_25, "S2 · 400 GPM Deep L2 Cobble Breach (Day 365)"),
    ]

    XX, YY = np.meshgrid(xc_25 / 1000.0, yc_25 / 1000.0)
    for ax, arr, dd, title in panels:
        ax.set_facecolor("#ecebe4")
        masked = np.ma.masked_less(arr, 0.5)
        im = ax.imshow(
            masked,
            extent=extent,
            origin="upper",
            cmap="YlOrRd",
            norm=LogNorm(vmin=0.5, vmax=1200.0),
            interpolation="bilinear",
        )
        # 1 / 5 / 50 ppb contours
        if arr.max() >= 1.0:
            ax.contour(XX, YY, arr, levels=[1.0, 5.0, 50.0], colors=["#b07d62", "#9e1c1c", "#4a0404"], linewidths=[0.8, 1.8, 1.4], linestyles=["--", "-", "-"])
        if dd is not None and dd.max() >= 0.25:
            cs = ax.contour(XX, YY, dd, levels=[0.25, 0.5, 1.0, 2.0, 3.0], colors="#1d4e7a", linewidths=1.1, linestyles="-")
            ax.clabel(cs, fmt="%.2f ft", fontsize=7, inline=True)
        for key, marker, col in [
            ("mogul_sump", "s", "#111111"),
            ("glenwood_417", "^", "#6e260e"),
            ("millward_50", "o", "#222222"),
            ("jackson_175", "D", "#1a5276"),
            ("west_snow_king", "*", "#0b5345"),
        ]:
            lx, ly, _ = lm_pts[key]
            ax.plot(lx, ly, marker=marker, color=col, markersize=7 if marker != "*" else 10, markeredgecolor="white", markeredgewidth=0.7)
            ax.text(lx + 0.06, ly + 0.04, key.replace("_", " "), fontsize=7.5, color="#1d2320", fontweight="bold")
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlim(517.8, 520.2)
        ax.set_ylim(4813.0, 4815.2)
        ax.set_xlabel("UTM E (km)", fontsize=8)
        ax.set_ylabel("UTM N (km)", fontsize=8)
        plt.colorbar(im, ax=ax, fraction=0.042, pad=0.02, label="Benzene (ppb)")

    # Panel 5: Mass budget comparison bar chart
    ax5 = axes[1, 1]
    sc_names = ["S0 (0 GPM)", "S1 (150 GPM)", "S2 (400 GPM)"]
    buds = [b_s0["steady_dewater_budget"], b_s1["steady_dewater_budget"], b_s2["steady_dewater_budget"]]
    x_pos = np.arange(3)
    w_bar = 0.22
    ax5.bar(x_pos - 1.5 * w_bar, [b["sump_pct"] for b in buds], w_bar, label="Dewatering Sump", color="#a82818")
    ax5.bar(x_pos - 0.5 * w_bar, [b["flat_creek_gaining_pct"] for b in buds], w_bar, label="Gaining Flat Creek", color="#2c5d7c")
    ax5.bar(x_pos + 0.5 * w_bar, [b["past_losing_flat_creek_pct"] for b in buds], w_bar, label="Past Losing FC (SW)", color="#d48824")
    ax5.bar(x_pos + 1.5 * w_bar, [b["biodegradation_pct"] for b in buds], w_bar, label="Aerobic Biodeg.", color="#3a6648")
    ax5.set_xticks(x_pos)
    ax5.set_xticklabels(sc_names, fontsize=9, fontweight="bold")
    ax5.set_ylabel("% of Smear Loading Rate", fontsize=9)
    ax5.set_title("Steady Dewatering Mass Routing (% of Source)", fontsize=10.5, fontweight="bold")
    ax5.legend(fontsize=8, loc="upper right")
    ax5.grid(axis="y", alpha=0.3)

    # Panel 6: Sump ppb & Receptor ppb timeseries
    ax6 = axes[1, 2]
    days = [r["day"] for r in b_s2["timeseries"]]
    ax6.plot(days, [r["sump_ppb"] for r in b_s1["timeseries"]], label="S1 150 GPM Sump (ppb)", color="#c85a17", lw=2.0)
    ax6.plot(days, [r["sump_ppb"] for r in b_s2["timeseries"]], label="S2 400 GPM Sump (ppb)", color="#8b0000", lw=2.2)
    ax6.plot(days, [r["receptors_ppb"]["millward_50_l1"] for r in b_s0["timeseries"]], "--", label="S0 50 S. Millward (ppb)", color="#444444", lw=1.4)
    ax6.plot(days, [r["receptors_ppb"]["millward_50_l1"] for r in b_s2["timeseries"]], "-", label="S2 50 S. Millward (ppb)", color="#2c5d7c", lw=1.5)
    ax6.axvline(DEWATER_DAYS, color="#3a6648", ls=":", lw=1.6, label="Pumps Off (Day 365)")
    ax6.axhline(EPA_MCL_PPB, color="#9e1c1c", ls="--", lw=1.0, alpha=0.7, label="EPA MCL (5 ppb)")
    ax6.set_xlabel("Simulation Day (0–365 Dewatering, 365–730 Recovery)", fontsize=8.5)
    ax6.set_ylabel("Benzene Concentration (ppb)", fontsize=9)
    ax6.set_title("Sump Effluent & Receptor Breakthrough", fontsize=10.5, fontweight="bold")
    ax6.legend(fontsize=7.5, loc="upper right")
    ax6.grid(alpha=0.3)

    fig.suptitle(
        "Model 3 QA · Downtown Jackson Benzene + Active Construction Dewatering (3D GPU Spatial-K + 2M 25 m RWPT)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    print(f"[QA] Saved {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


# =============================================================================
# 4. Main Pipeline
# =============================================================================

def main() -> int:
    t_wall0 = time.perf_counter()
    assert torch.cuda.is_available(), "CUDA GPU is required!"
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed(SEED)
    rng = np.random.default_rng(SEED)

    print(f"=== Neon M3: Downtown Jackson Benzene + Dewatering 3D GPU Model ({gpu_name}) ===")

    # 1. Load static context, inverted Spatial-K (kh, kv, h_ss), and baseline params
    t_load0 = time.perf_counter()
    ctx = gwf_mod.load_static_context()
    best_rec = json.loads(BEST_PARAMS_JSON.read_text(encoding="utf-8"))
    params = best_rec["params"]
    forcing = json.loads(FORCING_JSON.read_text(encoding="utf-8"))
    quarters = forcing["quarters"]

    grid = np.load(GRID_NPZ)
    xc = grid["xc"].astype(np.float64)
    yc = grid["yc"].astype(np.float64)
    zone_id = grid["zone_id"].astype(np.int64)
    idomain = grid["idomain"].astype(np.int32)

    flow233 = np.load(FLOW_233_NPZ)
    kh_np = flow233["kh"].astype(np.float64)
    kv_np = flow233["kv"].astype(np.float64)
    h_ss_np = flow233["h_ss"].astype(np.float64)
    del flow233

    kh_t = torch.tensor(kh_np, dtype=torch.float64, device=device)
    kv_t = torch.tensor(kv_np, dtype=torch.float64, device=device)
    h_ss_t = torch.tensor(h_ss_np - H_REF, dtype=torch.float64, device=device)

    model = gpu_flow_mod.GPUFlowModel3D(ctx, device)

    # Identify baseline municipal well cell sets BEFORE adding dewatering candidate cells
    base_wel_cells = list(model.wel_cells)
    wsk_cells = {krc for krc in base_wel_cells if krc[1] == 234 and krc[2] == 137}
    elk_cells = {krc for krc in base_wel_cells if 221 <= krc[1] <= 226 and 157 <= krc[2] <= 162}
    print(f"[INIT] Loaded grid + inverted Spatial-K in {time.perf_counter()-t_load0:.2f}s | WSK cells={sorted(wsk_cells)} | Elk cells={len(elk_cells)}")

    # Candidate dewatering cells:
    # - Mogul (N. Cache St.): (0, 225, 146) L1 and (1, 225, 146) L2
    # - 50 S. Millward: (0, 229, 145) L1
    # - 175 N. Jackson St. (Flat Creek alluvial edge): (0, 226, 143) L1
    mogul_l1 = (0, 225, 146)
    mogul_l2 = (1, 225, 146)
    millward_l1 = (0, 229, 145)
    j175_l1 = (0, 226, 143)
    register_extra_wel_cells(model, [mogul_l1, mogul_l2, millward_l1, j175_l1])

    # 2. Exact 3D GPU Pumping Solves (S0, S1, S2 + Sensitivities)
    print("\n[STEP 1] Solving exact 3D GPU FV flow fields (dh < 1e-5 m, |MB| < 0.01%)...")
    t_flow0 = time.perf_counter()

    bc_s0 = build_pumping_bc(model, params, {})
    sol_s0 = solve_scenario_flow("S0_0gpm", model, kh_t, kv_t, bc_s0, h_ss_t)

    q_150_m3d = 150.0 * GPM_TO_M3D  # 817.65 m^3/d
    bc_s1 = build_pumping_bc(model, params, {mogul_l1: -q_150_m3d})
    sol_s1 = solve_scenario_flow("S1_150gpm", model, kh_t, kv_t, bc_s1, sol_s0["h_t"])

    q_400_l1_m3d = 260.0 * GPM_TO_M3D  # 65% L1 = 1,417.26 m^3/d
    q_400_l2_m3d = 140.0 * GPM_TO_M3D  # 35% L2 = 763.14 m^3/d
    bc_s2 = build_pumping_bc(model, params, {mogul_l1: -q_400_l1_m3d, mogul_l2: -q_400_l2_m3d})
    sol_s2 = solve_scenario_flow("S2_400gpm", model, kh_t, kv_t, bc_s2, sol_s1["h_t"])

    # Sensitivity flow solves:
    # (a) Single-site 150 GPM at 50 S. Millward
    bc_s1_mil = build_pumping_bc(model, params, {millward_l1: -q_150_m3d})
    sol_s1_mil = solve_scenario_flow("S1_millward", model, kh_t, kv_t, bc_s1_mil, sol_s0["h_t"])

    # (b) Combined 50 S. Millward (150 GPM) + 175 N. Jackson St (200 GPM) = 350 GPM + Mogul 400 GPM cumulative test
    q_200_m3d = 200.0 * GPM_TO_M3D
    bc_s_mil_j175 = build_pumping_bc(model, params, {millward_l1: -q_150_m3d, j175_l1: -q_200_m3d})
    sol_mil_j175 = solve_scenario_flow("S_mil_j175", model, kh_t, kv_t, bc_s_mil_j175, sol_s0["h_t"])

    bc_s_cum = build_pumping_bc(
        model, params,
        {mogul_l1: -q_400_l1_m3d, mogul_l2: -q_400_l2_m3d, millward_l1: -q_150_m3d, j175_l1: -q_200_m3d},
    )
    sol_cum = solve_scenario_flow("S_cum_750gpm", model, kh_t, kv_t, bc_s_cum, sol_s2["h_t"])

    # (c) Seasonal winter (2025 Q1 low-water) vs summer (2025 Q3 high-water) check on S2 400 GPM
    q1_rec = [q for q in quarters if q["year"] == 2025 and q["quarter"] == 1][0]
    q3_rec = [q for q in quarters if q["year"] == 2025 and q["quarter"] == 3][0]
    bc_q1_s0 = build_pumping_bc(model, params, {}, stage_anom=q1_rec["stage_anom_m"], quarter=1, rch_mult=float(q1_rec["rch_mult"]), irrig_mult=float(q1_rec["irrig_mult"]))
    bc_q1_s2 = build_pumping_bc(model, params, {mogul_l1: -q_400_l1_m3d, mogul_l2: -q_400_l2_m3d}, stage_anom=q1_rec["stage_anom_m"], quarter=1, rch_mult=float(q1_rec["rch_mult"]), irrig_mult=float(q1_rec["irrig_mult"]))
    sol_q1_s0 = solve_scenario_flow("Q1_0gpm", model, kh_t, kv_t, bc_q1_s0, sol_s0["h_t"])
    sol_q1_s2 = solve_scenario_flow("Q1_400gpm", model, kh_t, kv_t, bc_q1_s2, sol_q1_s0["h_t"])

    bc_q3_s0 = build_pumping_bc(model, params, {}, stage_anom=q3_rec["stage_anom_m"], quarter=3, rch_mult=float(q3_rec["rch_mult"]), irrig_mult=float(q3_rec["irrig_mult"]))
    bc_q3_s2 = build_pumping_bc(model, params, {mogul_l1: -q_400_l1_m3d, mogul_l2: -q_400_l2_m3d}, stage_anom=q3_rec["stage_anom_m"], quarter=3, rch_mult=float(q3_rec["rch_mult"]), irrig_mult=float(q3_rec["irrig_mult"]))
    sol_q3_s0 = solve_scenario_flow("Q3_0gpm", model, kh_t, kv_t, bc_q3_s0, sol_s0["h_t"])
    sol_q3_s2 = solve_scenario_flow("Q3_400gpm", model, kh_t, kv_t, bc_q3_s2, sol_q3_s0["h_t"])

    flow_elapsed_s = time.perf_counter() - t_flow0

    # Hydraulic diagnostics (pass true total multi-site pumping rates for 350 GPM and 750 GPM scenarios)
    q_mil_j175_tot_m3d = q_150_m3d + q_200_m3d  # 350 GPM
    q_cum_tot_m3d = q_400_l1_m3d + q_400_l2_m3d + q_150_m3d + q_200_m3d  # 750 GPM
    diag_s1 = compute_hydraulic_diagnostics(sol_s0, sol_s1, ctx, kh_np, xc, yc, (225, 146), q_150_m3d, 0.0)
    diag_s2 = compute_hydraulic_diagnostics(sol_s0, sol_s2, ctx, kh_np, xc, yc, (225, 146), q_400_l1_m3d, q_400_l2_m3d)
    diag_s1_mil = compute_hydraulic_diagnostics(sol_s0, sol_s1_mil, ctx, kh_np, xc, yc, (229, 145), q_150_m3d, 0.0)
    diag_mil_j175 = compute_hydraulic_diagnostics(
        sol_s0, sol_mil_j175, ctx, kh_np, xc, yc, (229, 145), q_150_m3d, 0.0, q_total_all_sites_m3d=q_mil_j175_tot_m3d
    )
    diag_cum = compute_hydraulic_diagnostics(
        sol_s0, sol_cum, ctx, kh_np, xc, yc, (225, 146), q_400_l1_m3d, q_400_l2_m3d, q_total_all_sites_m3d=q_cum_tot_m3d
    )
    diag_q1_s2 = compute_hydraulic_diagnostics(sol_q1_s0, sol_q1_s2, ctx, kh_np, xc, yc, (225, 146), q_400_l1_m3d, q_400_l2_m3d)
    diag_q3_s2 = compute_hydraulic_diagnostics(sol_q3_s0, sol_q3_s2, ctx, kh_np, xc, yc, (225, 146), q_400_l1_m3d, q_400_l2_m3d)

    print(
        f"\n[HYDRAULICS SUMMARY] ({flow_elapsed_s:.2f}s for 10 exact 3D GPU FV solves)\n"
        f"  S1 (150 GPM Mogul): FV cell dd={diag_s1['fv_cell_drawdown_l1_ft']:.2f} ft | Peaceman pit(18m)={diag_s1['peaceman_pit_drawdown_l1_ft']:.2f} ft | Sump(1m)={diag_s1['peaceman_sump_1m_drawdown_l1_ft']:.2f} ft | "
        f"Capture half-w L1={diag_s1['capture_half_width_l1_m']:.1f} m ({diag_s1['cell_throughflow_captured_l1_pct']:.1f}% cell) | Reversal={diag_s1['hydraulic_reversal_dist_l1_m']:.1f} m | "
        f"R(0.25ft)={diag_s1['drawdown_radius_025ft_m']:.0f} m | FlatCrk downtown={diag_s1['flat_creek_depletion_gpm']:.1f} gpm ({diag_s1['flat_creek_depletion_pct_of_pump']:.1f}%, basin={diag_s1['flat_creek_basin_depletion_pct_of_pump']:.1f}%)\n"
        f"  S2 (400 GPM Mogul): FV cell dd L1/L2={diag_s2['fv_cell_drawdown_l1_ft']:.2f}/{diag_s2['fv_cell_drawdown_l2_ft']:.2f} ft | "
        f"Peaceman pit(18m)={diag_s2['peaceman_pit_drawdown_l1_ft']:.2f} ft | Sump(1m)={diag_s2['peaceman_sump_1m_drawdown_l1_ft']:.2f} ft | "
        f"Capture half-w L1/comb={diag_s2['capture_half_width_l1_m']:.1f}/{diag_s2['capture_half_width_combined_m']:.1f} m ({diag_s2['cell_throughflow_captured_l1_pct']:.1f}% cell) | "
        f"Reversal={diag_s2['hydraulic_reversal_dist_l1_m']:.1f} m | R(0.25/0.5/1.0ft)={diag_s2['drawdown_radius_025ft_m']:.0f}/{diag_s2['drawdown_radius_050ft_m']:.0f}/{diag_s2['drawdown_radius_100ft_m']:.0f} m | "
        f"FlatCrk downtown={diag_s2['flat_creek_depletion_gpm']:.1f} gpm ({diag_s2['flat_creek_depletion_pct_of_pump']:.1f}%, basin={diag_s2['flat_creek_basin_depletion_pct_of_pump']:.1f}%)\n"
        f"  S1_Millward (150 GPM): FV cell dd={diag_s1_mil['fv_cell_drawdown_l1_ft']:.2f} ft | Peaceman pit={diag_s1_mil['peaceman_pit_drawdown_l1_ft']:.2f} ft | "
        f"Capture half-w={diag_s1_mil['capture_half_width_l1_m']:.1f} m | dd at Mogul={diag_s1_mil['landmark_drawdown_ft']['mogul_sump']['l1_ft']:.2f} ft\n"
        f"  S_Mil+175N (350 GPM): q_total={diag_mil_j175['q_total_gpm']:.0f} gpm | FlatCrk downtown={diag_mil_j175['flat_creek_depletion_gpm']:.1f} gpm ({diag_mil_j175['flat_creek_depletion_pct_of_pump']:.2f}%, basin={diag_mil_j175['flat_creek_basin_depletion_pct_of_pump']:.1f}%)\n"
        f"  S_Cumulative (750 GPM): q_total={diag_cum['q_total_gpm']:.0f} gpm | FV dd at Mogul={diag_cum['fv_cell_drawdown_l1_ft']:.2f} ft, Millward={diag_cum['landmark_drawdown_ft']['millward_50']['l1_ft']:.2f} ft, "
        f"175 N Jackson={diag_cum['landmark_drawdown_ft']['jackson_175']['l1_ft']:.2f} ft, WSK={diag_cum['landmark_drawdown_ft']['west_snow_king']['l1_ft']:.3f} ft | "
        f"FlatCrk downtown={diag_cum['flat_creek_depletion_gpm']:.1f} gpm ({diag_cum['flat_creek_depletion_pct_of_pump']:.2f}%, basin={diag_cum['flat_creek_basin_depletion_pct_of_pump']:.1f}%)\n"
        f"  Seasonal S2 (400 GPM): Winter Q1 dd={diag_q1_s2['fv_cell_drawdown_l1_ft']:.2f} ft vs Summer Q3 dd={diag_q3_s2['fv_cell_drawdown_l1_ft']:.2f} ft"
    )

    # Save gpu_jackson_dewater_flows.npz
    drawdown_150_ft = ((sol_s0["h_m"] - sol_s1["h_m"]) * M_TO_FT).astype(np.float32)
    drawdown_400_ft = ((sol_s0["h_m"] - sol_s2["h_m"]) * M_TO_FT).astype(np.float32)
    mb_pct_arr = np.array(
        [sol_s0["info"]["mass_balance_pct"], sol_s1["info"]["mass_balance_pct"], sol_s2["info"]["mass_balance_pct"]],
        dtype=np.float64,
    )
    OUT_FLOWS_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT_FLOWS_NPZ,
        xc=xc.astype(np.float64),
        yc=yc.astype(np.float64),
        h_s0=sol_s0["h_m"].astype(np.float32),
        h_s1=sol_s1["h_m"].astype(np.float32),
        h_s2=sol_s2["h_m"].astype(np.float32),
        h_s1_millward=sol_s1_mil["h_m"].astype(np.float32),
        h_s_cum=sol_cum["h_m"].astype(np.float32),
        drawdown_150_ft=drawdown_150_ft,
        drawdown_400_ft=drawdown_400_ft,
        qx_s0=sol_s0["qx"],
        qy_s0=sol_s0["qy"],
        qz_s0=sol_s0["qz"],
        qx_s1=sol_s1["qx"],
        qy_s1=sol_s1["qy"],
        qz_s1=sol_s1["qz"],
        qx_s2=sol_s2["qx"],
        qy_s2=sol_s2["qy"],
        qz_s2=sol_s2["qz"],
        q_riv_s0=sol_s0["q_riv"],
        q_riv_s1=sol_s1["q_riv"],
        q_riv_s2=sol_s2["q_riv"],
        mb_pct=mb_pct_arr,
    )
    print(f"[EXPORT] Saved {OUT_FLOWS_NPZ} ({OUT_FLOWS_NPZ.stat().st_size / (1024*1024):.2f} MB)")

    # 3. Prepare 25 m 3D Reactive Benzene Transport Engine
    print("\n[STEP 2] Running 2.0M-particle 25 m 3D Reactive Benzene Transport (t1/2=60 d, dt=1.0 d)...")
    t_tr0 = time.perf_counter()

    ne_lut = np.array(ZONE_NE, dtype=np.float32)
    r_lut = np.array(ZONE_R_BENZENE, dtype=np.float32)
    ne_3d = np.where(idomain == 1, ne_lut[np.clip(zone_id, 0, 9)], 0.0).astype(np.float32)
    r_3d = r_lut[np.clip(zone_id, 0, 9)].astype(np.float32)

    engine = BenzeneTransportEngine(ctx, xc, yc, ne_3d, r_3d, device)
    tr_wgs_utm = Transformer.from_crs("EPSG:4326", "EPSG:26912", always_xy=True)
    mogul_xy = tr_wgs_utm.transform(LANDMARKS["mogul_sump"]["lon"], LANDMARKS["mogul_sump"]["lat"])

    ff_s0 = FlowFieldGPU(sol_s0, ctx, ne_3d, model.wel_cells, set(), wsk_cells, elk_cells, device)
    ff_s1 = FlowFieldGPU(sol_s1, ctx, ne_3d, model.wel_cells, {mogul_l1}, wsk_cells, elk_cells, device)
    ff_s2 = FlowFieldGPU(sol_s2, ctx, ne_3d, model.wel_cells, {mogul_l1, mogul_l2}, wsk_cells, elk_cells, device)
    ff_mil = FlowFieldGPU(sol_s1_mil, ctx, ne_3d, model.wel_cells, {millward_l1}, wsk_cells, elk_cells, device)
    ff_cum = FlowFieldGPU(sol_cum, ctx, ne_3d, model.wel_cells, {mogul_l1, mogul_l2, millward_l1, j175_l1}, wsk_cells, elk_cells, device)

    d1_s0, d2_s0, w1_s0, w2_s0 = engine.make_25m_denoms(ff_s0, sol_s0["h_m"][0])
    d1_s1, d2_s1, w1_s1, w2_s1 = engine.make_25m_denoms(ff_s1, sol_s1["h_m"][0])
    d1_s2, d2_s2, w1_s2, w2_s2 = engine.make_25m_denoms(ff_s2, sol_s2["h_m"][0])
    d1_mil, d2_mil, w1_mil, w2_mil = engine.make_25m_denoms(ff_mil, sol_s1_mil["h_m"][0])
    d1_cum, d2_cum, w1_cum, w2_cum = engine.make_25m_denoms(ff_cum, sol_cum["h_m"][0])

    # Pre-sample 2,000,000 primary smear birth coordinates
    bx_np, by_np = sample_primary_smear_births(N_POOL, xc, yc, ctx, tr_wgs_utm, rng)
    bz_off_np = rng.uniform(0.08, 1.0, size=N_POOL).astype(np.float32)
    birth_x_t = torch.from_numpy(bx_np).to(device)
    birth_y_t = torch.from_numpy(by_np).to(device)
    birth_z_off_t = torch.from_numpy(bz_off_np).to(device)

    lam_60 = math.log(2.0) / HALF_LIFE_NOMINAL_D  # 0.01155245 d^-1

    # 3-year ambient spin-up (calibrated to 1,040 ppb L1 peak)
    spin_state, scale_g = run_spinup(
        engine, ff_s0, d1_s0, d2_s0, w1_s0, birth_x_t, birth_y_t, birth_z_off_t, lam_60, TARGET_CORE_PEAK_PPB
    )

    # Branch into S0 (0 GPM), S1 (150 GPM), S2 (400 GPM)
    b_s0 = run_transport_branch(
        "S0_0gpm", engine, ff_s0, ff_s0, d1_s0, d2_s0, w1_s0, w2_s0, d1_s0, d2_s0, w1_s0, w2_s0,
        spin_state, birth_x_t, birth_y_t, birth_z_off_t, scale_g, lam_60, SNAP_DAYS_LIST, tr_wgs_utm, mogul_xy,
    )
    b_s1 = run_transport_branch(
        "S1_150gpm", engine, ff_s1, ff_s0, d1_s1, d2_s1, w1_s1, w2_s1, d1_s0, d2_s0, w1_s0, w2_s0,
        spin_state, birth_x_t, birth_y_t, birth_z_off_t, scale_g, lam_60, SNAP_DAYS_LIST, tr_wgs_utm, mogul_xy,
    )
    b_s2 = run_transport_branch(
        "S2_400gpm", engine, ff_s2, ff_s0, d1_s2, d2_s2, w1_s2, w2_s2, d1_s0, d2_s0, w1_s0, w2_s0,
        spin_state, birth_x_t, birth_y_t, birth_z_off_t, scale_g, lam_60, SNAP_DAYS_LIST, tr_wgs_utm, mogul_xy,
    )

    # 4. Fast Biodegradation Half-Life Sensitivity (t_1/2 = 30 d & 90 d, 500k pool)
    print("\n[STEP 3] Running t_1/2 sensitivity (30 d & 90 d) + 50 S. Millward 100 ppb screening...")
    sens_results: dict[str, Any] = {}
    n_pool_sens = 500_000
    ring_sens = 1000
    emit_sens = n_pool_sens // ring_sens
    bx_s = birth_x_t[:n_pool_sens]
    by_s = birth_y_t[:n_pool_sens]
    bz_s = birth_z_off_t[:n_pool_sens]
    snap_sens = [0, DEWATER_DAYS, DEWATER_DAYS + RECOVERY_DAYS]

    for hl_d in (30.0, 90.0):
        lam_hl = math.log(2.0) / hl_d
        st_hl, sc_hl = run_spinup(
            engine, ff_s0, d1_s0, d2_s0, w1_s0, bx_s, by_s, bz_s, lam_hl, TARGET_CORE_PEAK_PPB,
            spinup_days=730, n_pool=n_pool_sens, n_emit_day=emit_sens, ring_days=ring_sens,
        )
        r_s0 = run_transport_branch(
            f"hl{int(hl_d)}_S0", engine, ff_s0, ff_s0, d1_s0, d2_s0, w1_s0, w2_s0, d1_s0, d2_s0, w1_s0, w2_s0,
            st_hl, bx_s, by_s, bz_s, sc_hl, lam_hl, snap_sens, tr_wgs_utm, mogul_xy,
            n_pool=n_pool_sens, n_emit_day=emit_sens, ring_days=ring_sens, start_ring_step=730, record_grids=False,
        )
        r_s1 = run_transport_branch(
            f"hl{int(hl_d)}_S1", engine, ff_s1, ff_s0, d1_s1, d2_s1, w1_s1, w2_s1, d1_s0, d2_s0, w1_s0, w2_s0,
            st_hl, bx_s, by_s, bz_s, sc_hl, lam_hl, snap_sens, tr_wgs_utm, mogul_xy,
            n_pool=n_pool_sens, n_emit_day=emit_sens, ring_days=ring_sens, start_ring_step=730, record_grids=False,
        )
        r_s2 = run_transport_branch(
            f"hl{int(hl_d)}_S2", engine, ff_s2, ff_s0, d1_s2, d2_s2, w1_s2, w2_s2, d1_s0, d2_s0, w1_s0, w2_s0,
            st_hl, bx_s, by_s, bz_s, sc_hl, lam_hl, snap_sens, tr_wgs_utm, mogul_xy,
            n_pool=n_pool_sens, n_emit_day=emit_sens, ring_days=ring_sens, start_ring_step=730, record_grids=False,
        )
        sens_results[f"t_half_{int(hl_d)}d"] = {
            "half_life_days": hl_d,
            "core_half_life_days": 2.0 * hl_d,
            "S0": {"budget": r_s0["steady_dewater_budget"], "day365": r_s0["day365_snapshot"]},
            "S1": {"budget": r_s1["steady_dewater_budget"], "day365": r_s1["day365_snapshot"]},
            "S2": {"budget": r_s2["steady_dewater_budget"], "day365": r_s2["day365_snapshot"]},
        }

    # 5. Secondary 50 S. Millward (~100 ppb smear) source + cumulative dewatering screening
    mil_bx_np, mil_by_np = sample_point_smear_births(
        n_pool_sens, LANDMARKS["millward_50"]["lon"], LANDMARKS["millward_50"]["lat"], 30.0, tr_wgs_utm, rng
    )
    mil_bx_t = torch.from_numpy(mil_bx_np).to(device)
    mil_by_t = torch.from_numpy(mil_by_np).to(device)
    mil_xy = tr_wgs_utm.transform(LANDMARKS["millward_50"]["lon"], LANDMARKS["millward_50"]["lat"])

    st_mil, sc_mil = run_spinup(
        engine, ff_s0, d1_s0, d2_s0, w1_s0, mil_bx_t, mil_by_t, bz_s, lam_60, 100.0,
        spinup_days=730, n_pool=n_pool_sens, n_emit_day=emit_sens, ring_days=ring_sens,
    )
    mil_s0 = run_transport_branch(
        "Mil100_S0", engine, ff_s0, ff_s0, d1_s0, d2_s0, w1_s0, w2_s0, d1_s0, d2_s0, w1_s0, w2_s0,
        st_mil, mil_bx_t, mil_by_t, bz_s, sc_mil, lam_60, snap_sens, tr_wgs_utm, mil_xy,
        n_pool=n_pool_sens, n_emit_day=emit_sens, ring_days=ring_sens, start_ring_step=730, record_grids=False,
    )
    mil_s1 = run_transport_branch(
        "Mil100_150g", engine, ff_mil, ff_s0, d1_mil, d2_mil, w1_mil, w2_mil, d1_s0, d2_s0, w1_s0, w2_s0,
        st_mil, mil_bx_t, mil_by_t, bz_s, sc_mil, lam_60, snap_sens, tr_wgs_utm, mil_xy,
        n_pool=n_pool_sens, n_emit_day=emit_sens, ring_days=ring_sens, start_ring_step=730, record_grids=False,
    )
    # Also test cumulative 750 GPM dewatering (Mogul 400 + Millward 150 + 175 N Jackson 200) on primary Mogul smear
    # Run on the FULL 2.0M spin_state (all 1,000 ring-buffer age slots) for exact age coverage & monotonic WSK <= S2!
    cum_mog = run_transport_branch(
        "Mog_Cum750", engine, ff_cum, ff_s0, d1_cum, d2_cum, w1_cum, w2_cum, d1_s0, d2_s0, w1_s0, w2_s0,
        spin_state, birth_x_t, birth_y_t, birth_z_off_t, scale_g, lam_60, snap_sens, tr_wgs_utm, mogul_xy,
        n_pool=N_POOL, n_emit_day=N_EMIT_DAY, ring_days=RING_DAYS, start_ring_step=SPINUP_DAYS, record_grids=False,
    )

    transport_elapsed_s = time.perf_counter() - t_tr0

    # 6. Interpolate drawdown onto 25 m grid for NPZ & rendering (smooth bilinear on active cells, zeroed smoothly outside saturated zone)
    from scipy.interpolate import RegularGridInterpolator

    wet1_100 = (idomain[0] == 1) & (sol_s0["h_m"][0] > ctx["botm"][0] + 0.5) & (zone_id[0] != 9)
    wet2_100 = (idomain[1] == 1) & (zone_id[1] != 9)
    dd150_raw = np.where(wet1_100, np.maximum(drawdown_150_ft[0], 0.0), 0.0)
    dd400_raw = np.where(wet1_100, np.maximum(drawdown_400_ft[0], 0.0), 0.0)
    dd400_l2_raw = np.where(wet2_100, np.maximum(drawdown_400_ft[1], 0.0), 0.0)

    dd150_interp = RegularGridInterpolator((yc[::-1], xc), dd150_raw[::-1, :], bounds_error=False, fill_value=0.0)
    dd400_interp = RegularGridInterpolator((yc[::-1], xc), dd400_raw[::-1, :], bounds_error=False, fill_value=0.0)
    dd400_l2_interp = RegularGridInterpolator((yc[::-1], xc), dd400_l2_raw[::-1, :], bounds_error=False, fill_value=0.0)
    YY25, XX25 = np.meshgrid(engine.yc_25, engine.xc_25, indexing="ij")
    pts25 = np.stack([YY25.ravel(), XX25.ravel()], axis=-1)
    # Add Peaceman sub-cell logarithmic cone around Mogul inside r < 20.8 m (clamped to r_pit=18 m at pit face, r_sump=2 m at center for crisp 1.0/2.0 ft contours)
    mx_mog, my_mog = mogul_xy
    dist_mog_25 = np.hypot(XX25 - mx_mog, YY25 - my_mog)
    sub_150 = np.where(dist_mog_25 < PEACEMAN_R0_M, (q_150_m3d / (2.0 * math.pi * diag_s1["local_T_l1_m2d"])) * np.log(PEACEMAN_R0_M / np.maximum(dist_mog_25, 2.0)) * M_TO_FT, 0.0)
    sub_400 = np.where(dist_mog_25 < PEACEMAN_R0_M, (q_400_l1_m3d / (2.0 * math.pi * diag_s2["local_T_l1_m2d"])) * np.log(PEACEMAN_R0_M / np.maximum(dist_mog_25, 2.0)) * M_TO_FT, 0.0)
    dd_150_25 = gaussian_filter(dd150_interp(pts25).reshape(NY_25, NX_25) + sub_150, sigma=0.6).astype(np.float32)
    dd_400_25 = gaussian_filter(dd400_interp(pts25).reshape(NY_25, NX_25) + sub_400, sigma=0.6).astype(np.float32)
    dd_400_l2_25 = gaussian_filter(dd400_l2_interp(pts25).reshape(NY_25, NX_25), sigma=0.6).astype(np.float32)

    # Also interpolate L1 Darcy velocities (m/d) onto 25 m grid for animated streamlines in renderer
    def interp_25(arr_100: np.ndarray) -> np.ndarray:
        itp = RegularGridInterpolator((yc[::-1], xc), arr_100[::-1, :], bounds_error=False, fill_value=0.0)
        return itp(pts25).reshape(NY_25, NX_25).astype(np.float32)

    vx_s0_25 = interp_25(sol_s0["qx"][0] / np.maximum(ne_3d[0], 0.05))
    vy_s0_25 = interp_25(sol_s0["qy"][0] / np.maximum(ne_3d[0], 0.05))
    vx_s1_25 = interp_25(sol_s1["qx"][0] / np.maximum(ne_3d[0], 0.05))
    vy_s1_25 = interp_25(sol_s1["qy"][0] / np.maximum(ne_3d[0], 0.05))
    vx_s2_25 = interp_25(sol_s2["qx"][0] / np.maximum(ne_3d[0], 0.05))
    vy_s2_25 = interp_25(sol_s2["qy"][0] / np.maximum(ne_3d[0], 0.05))

    # Save gpu_jackson_benzene.npz
    np.savez_compressed(
        OUT_BENZENE_NPZ,
        xc_25=engine.xc_25.astype(np.float64),
        yc_25=engine.yc_25.astype(np.float64),
        snap_days=np.array(SNAP_DAYS_LIST, dtype=np.int32),
        conc_l1_s0=b_s0["conc_l1"],
        conc_l1_s1=b_s1["conc_l1"],
        conc_l1_s2=b_s2["conc_l1"],
        conc_l2_s0=b_s0["conc_l2"],
        conc_l2_s1=b_s1["conc_l2"],
        conc_l2_s2=b_s2["conc_l2"],
        drawdown_150_l1_ft_25=dd_150_25,
        drawdown_400_l1_ft_25=dd_400_25,
        drawdown_400_l2_ft_25=dd_400_l2_25,
        vx_s0_25=vx_s0_25,
        vy_s0_25=vy_s0_25,
        vx_s1_25=vx_s1_25,
        vy_s1_25=vy_s1_25,
        vx_s2_25=vx_s2_25,
        vy_s2_25=vy_s2_25,
        wet_l1_25=w1_s0.astype(np.uint8),
        sump_ppb_s0=np.array([r["sump_ppb"] for r in b_s0["timeseries"]], dtype=np.float32),
        sump_ppb_s1=np.array([r["sump_ppb"] for r in b_s1["timeseries"]], dtype=np.float32),
        sump_ppb_s2=np.array([r["sump_ppb"] for r in b_s2["timeseries"]], dtype=np.float32),
        sump_g_day_s1=np.array([r["sump_g_day"] for r in b_s1["timeseries"]], dtype=np.float32),
        sump_g_day_s2=np.array([r["sump_g_day"] for r in b_s2["timeseries"]], dtype=np.float32),
    )
    print(f"\n[EXPORT] Saved {OUT_BENZENE_NPZ} ({OUT_BENZENE_NPZ.stat().st_size / (1024*1024):.2f} MB)")

    # Render QA plot
    render_qa_figure(OUT_QA_PNG, engine.xc_25, engine.yc_25, dd_150_25, dd_400_25, b_s0, b_s1, b_s2, tr_wgs_utm)

    # Build compact JSON (< 150 KB)
    def compact_ts(ts_list: list[dict[str, Any]]) -> list[dict[str, Any]]:
        # Keep every 2nd snapshot + key days (0, 36, 96, 180, 365, 425, 545, 730) -> ~34 points
        keep_days = {0, 12, 24, 36, 60, 96, 144, 180, 240, 300, 365, 377, 401, 449, 509, 605, 730}
        return [
            {
                "day": r["day"],
                "phase": r["phase"],
                "sump_ppb": r["sump_ppb"],
                "sump_g_day": r["sump_g_day"],
                "flat_creek_g_day": r["flat_creek_g_day"],
                "biodeg_g_day": r["biodeg_g_day"],
                "area_gt5_ha": r["area_gt5_ha"],
                "reach_5ppb_m": r["reach_5ppb_m"],
                "millward_50_ppb": r["receptors_ppb"]["millward_50_l1"],
                "jackson_175_ppb": r["receptors_ppb"]["jackson_175_l1"],
                "wsk_ppb": r["wsk_well_ppb"],
            }
            for i, r in enumerate(ts_list)
            if (i % 2 == 0 or r["day"] in keep_days)
        ]

    total_wall = time.perf_counter() - t_wall0
    report = {
        "generated_at": utc_now_iso(),
        "model_id": "model3_jackson_benzene_dewatering",
        "title": "Downtown Jackson Benzene Plume & Active Construction Dewatering (3D GPU FV + 2M 25 m RWPT)",
        "gpu_device": gpu_name,
        "pytorch_version": torch.__version__,
        "runtime_seconds": {
            "flow_10_solves_s": round(flow_elapsed_s, 2),
            "transport_all_s": round(transport_elapsed_s, 2),
            "total_wall_s": round(total_wall, 2),
        },
        "grid_and_physics": {
            "flow_grid_shape": [6, 490, 355],
            "flow_cell_m": 100.0,
            "flow_k_source": "gpu_flow_233sp.npz (inverted Spatial-K)",
            "conc_grid_shape": [NY_25, NX_25],
            "conc_cell_m": DX_25,
            "conc_bbox_utm12n": [X_MIN_25, Y_MIN_25, X_MAX_25, Y_MAX_25],
            "n_particles": N_POOL,
            "dt_days": DT_DAYS,
            "spinup_days": SPINUP_DAYS,
            "dewatering_days": DEWATER_DAYS,
            "recovery_days": RECOVERY_DAYS,
            "n_snapshots_npz": len(SNAP_DAYS_LIST),
            "retardation_R": {"zones_1_2_3_7_8": 1.6, "zones_4_5_6_9": 2.0},
            "biodegradation_nominal": {
                "half_life_days": HALF_LIFE_NOMINAL_D,
                "lambda_d_inv": round(lam_60, 6),
                "o2_depleted_core_threshold_ppb": CORE_CONC_THRESH_PPB,
                "o2_depleted_core_half_life_days": 2.0 * HALF_LIFE_NOMINAL_D,
                "method": "zero_variance_continuous_mass_decay",
            },
            "smear_source": {
                "label": "Mogul / Teton Texaco LNAPL smear (417 N Glenwood to 235 N Cache)",
                "bbox_wgs84": [SMEAR_LON_MIN, SMEAR_LAT_MIN, SMEAR_LON_MAX, SMEAR_LAT_MAX],
                "calibrated_l1_peak_ppb": TARGET_CORE_PEAK_PPB,
                "epa_mcl_ppb": EPA_MCL_PPB,
                "peak_multiple_mcl": round(TARGET_CORE_PEAK_PPB / EPA_MCL_PPB, 1),
                "calibrated_dissolution_g_day": round(N_EMIT_DAY * scale_g, 2),
            },
            "municipal_wells_preserved": {
                "west_snow_king_P69746_0W": {"rc": [234, 137], "layers": [2, 3], "rate_gpm": -538.2},
                "elk_refuge_wellfield": {"rc_range": "r=222..225, c=158..161", "layers": [3, 4], "rate_gpm": -2343.8},
            },
        },
        "screening_caveats": {
            "west_snow_king_well": (
                "Unmitigated continuous-smear screening bound (3,878 g/d LNAPL flux); "
                "real Town of Jackson municipal tap water at West Snow King Well tests "
                "Non-Detect (ND) for benzene due to historical UST source remediation, "
                "deep casing/screen protection, and in-situ attenuation."
            ),
            "flat_creek_depletion_scope": (
                "Headline 40.2% induced Flat Creek depletion applies to the downtown gaining "
                "Flat Creek reach (r=215..223, gid in {5,6}); full Flat Creek basin depletion "
                "(all Flat Creek cells gid in {5,6}) is ~79.8–79.9% of pumped flow."
            ),
        },
        "landmarks": LANDMARKS,
        "flow_solves": {
            "S0_0gpm": sol_s0["info"],
            "S1_150gpm": {**sol_s1["info"], "hydraulics": diag_s1},
            "S2_400gpm": {**sol_s2["info"], "hydraulics": diag_s2},
            "S1_millward_150gpm": {**sol_s1_mil["info"], "hydraulics": diag_s1_mil},
            "S_millward_150_plus_175NJackson_200": {**sol_mil_j175["info"], "hydraulics": diag_mil_j175},
            "S_cumulative_750gpm": {**sol_cum["info"], "hydraulics": diag_cum},
            "seasonal_check_S2_400gpm": {
                "winter_Q1_2025": {
                    "s0_solver": sol_q1_s0["info"],
                    "s2_solver": sol_q1_s2["info"],
                    "fv_cell_drawdown_l1_ft": diag_q1_s2["fv_cell_drawdown_l1_ft"],
                    "peaceman_pit_drawdown_l1_ft": diag_q1_s2["peaceman_pit_drawdown_l1_ft"],
                    "capture_half_width_l1_m": diag_q1_s2["capture_half_width_l1_m"],
                },
                "summer_Q3_2025": {
                    "s0_solver": sol_q3_s0["info"],
                    "s2_solver": sol_q3_s2["info"],
                    "fv_cell_drawdown_l1_ft": diag_q3_s2["fv_cell_drawdown_l1_ft"],
                    "peaceman_pit_drawdown_l1_ft": diag_q3_s2["peaceman_pit_drawdown_l1_ft"],
                    "capture_half_width_l1_m": diag_q3_s2["capture_half_width_l1_m"],
                },
            },
        },
        "scenarios": {
            "S0_0gpm": {
                "label": "0 GPM Ambient Baseline",
                "pump_gpm": 0.0,
                "steady_dewater_budget": b_s0["steady_dewater_budget"],
                "day365_snapshot": b_s0["day365_snapshot"],
                "day730_recovery": b_s0["day730_recovery"],
                "timeseries": compact_ts(b_s0["timeseries"]),
            },
            "S1_150gpm": {
                "label": "150 GPM Moderate Dewatering (L1 Mogul)",
                "pump_gpm": 150.0,
                "steady_dewater_budget": b_s1["steady_dewater_budget"],
                "day365_snapshot": b_s1["day365_snapshot"],
                "day730_recovery": b_s1["day730_recovery"],
                "timeseries": compact_ts(b_s1["timeseries"]),
            },
            "S2_400gpm": {
                "label": "400 GPM Heavy Dewatering (65% L1 + 35% L2 Mogul)",
                "pump_gpm": 400.0,
                "steady_dewater_budget": b_s2["steady_dewater_budget"],
                "day365_snapshot": b_s2["day365_snapshot"],
                "day730_recovery": b_s2["day730_recovery"],
                "timeseries": compact_ts(b_s2["timeseries"]),
            },
        },
        "sensitivity": {
            "biodegradation_half_life": sens_results,
            "secondary_50_s_millward_100ppb_smear": {
                "ambient_S0": {
                    "budget": mil_s0["steady_dewater_budget"],
                    "day365": mil_s0["day365_snapshot"],
                },
                "dewater_millward_150gpm": {
                    "budget": mil_s1["steady_dewater_budget"],
                    "day365": mil_s1["day365_snapshot"],
                },
            },
            "cumulative_3site_750gpm_on_mogul_plume": {
                "sites": "Mogul 400 GPM + 50 S. Millward 150 GPM + 175 N. Jackson St 200 GPM",
                "budget": cum_mog["steady_dewater_budget"],
                "day365": cum_mog["day365_snapshot"],
            },
        },
    }

    payload = (json.dumps(report, indent=2) + "\n").encode("utf-8")
    assert len(payload) < 150_000, f"JSON too large: {len(payload)} bytes >= 150 KB"
    write_atomic(OUT_JSON, payload)
    print(f"[EXPORT] Saved {OUT_JSON} ({len(payload) / 1024:.1f} KB)")
    print(f"[DONE] Model 3 simulation complete in {total_wall:.1f}s!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
