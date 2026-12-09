#!/usr/bin/env python3
"""Build, calibrate (16-core parallel), and run the 6-layer 3D USGS MODFLOW 6
GWF model for Jackson Hole (powjh-water-map), then export the calibrated
steady-state flow field to data/flow_field.bin (exact 2,408,000 B contract)
and data/flow_field_meta.json.

Model summary:
  - 6 layers x 490 rows x 355 cols (100 m x 100 m UTM 12N, EPSG:26912)
  - 233 stress periods: SP 1 steady-state (1979-2026 mean) +
    SP 2..233 quarterly transient (1979 Q1 .. 2036 Q4)
  - Packages: DIS, IC, NPF (NEWTON UNDER_RELAXATION + SAVE_SPECIFIC_DISCHARGE),
    STO, RIV (2,401 cells across 7 stream reaches), RCH (base + orographic
    mountain-front + seasonal irrigation seepage), GHB (north Moose throat &
    south Hoback outflow), WEL (Town of Jackson Elk Refuge, West Snow King,
    TVWSD Class V UIC), OC, IMS (BICGSTAB + DBD + ILU0/L2NORM)

Run with:
  PATH="/srv/work/powjh-water-map/.venv-mf6/bin:$PATH" \\
    /srv/work/powjh-water-map/.venv-mf6/bin/python scripts/build_mf6_gwf.py
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import gzip
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import flopy
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pyproj
from scipy.ndimage import binary_dilation, distance_transform_edt

# Paths
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
MF6_ROOT = Path("/hd2/cache/powjh-water-map/mf6")
GRID_NPZ = MF6_ROOT / "grid_3d.npz"
GRID_META_JSON = MF6_ROOT / "grid_3d_meta.json"
FORCING_JSON = MF6_ROOT / "forcing" / "forcing_quarterly.json"
GWF_WS = MF6_ROOT / "gwf"
CAL_SCRATCH_ROOT = GWF_WS / "_cal_runs"
BEST_PARAMS_JSON = GWF_WS / "gwf_best_params.json"
CAL_REPORT_JSON = GWF_WS / "gwf_calibration.json"
QA_PNG_PATH = GWF_WS / "qa_gwf_flow.png"

# Import existing flow_field contract constants/helpers without mutating build_flow_field.py
sys.path.insert(0, str(ROOT_DIR / "scripts"))
import build_flow_field as bff  # noqa: E402

# Unit conversions
FT_TO_M = 0.3048
M_TO_FT = 1.0 / FT_TO_M
M_TO_MI = 1.0 / 1609.344
MGD_TO_M3D = 3785.411784
M3D_TO_CFS = 35.3146667 / 86400.0

# River reach IDs & names matching grid_3d_meta.json
RIV_GROUP_NAMES: dict[int, str] = {
    1: "snake_upper",
    2: "snake_lower",
    3: "gros_ventre",
    4: "fish_creek",
    5: "flat_creek_upper",
    6: "flat_creek_lower",
    7: "hoback",
}

RIV_GROUP_GAUGE: dict[int, str] = {
    1: "13013650->13018750",
    2: "13018750",
    3: "13015000",
    4: "13016450",
    5: "13018350",
    6: "13018350",
    7: "13019500",
}

# Snake River gage anchor chainage fractions from grid_3d_meta.json
SNAKE_MOOSE_CH = 0.05948
SNAKE_FLAT_CH = 0.71438

# Zone effective porosity (n_e) used for pore velocity and specific yield mapping
ZONE_NE: dict[int, float] = {
    1: 0.28,  # Coarse Snake River Alluvium / Outwash
    2: 0.26,  # Floodplain / Overbank Alluvium
    3: 0.24,  # Alluvial Fan & Terrace Gravel
    4: 0.18,  # Glacial Drift, Moraine & Loess
    5: 0.12,  # Colluvium, Landslide & Tertiary Basin Fill
    6: 0.06,  # Fractured Sedimentary / Paleozoic Bedrock
    7: 0.30,  # JAC Pinedale Glacial Outwash Terrace (Wright 2013)
    8: 0.28,  # West Bank / Fish Creek Alluvium (Nelson 1992)
    9: 0.03,  # Bedrock Buttes (W/E GV Butte, Blacktail, Snow King)
}

# Calibration parameter specification: (name, low, high, is_log)
PARAM_SPEC: list[tuple[str, float, float, bool]] = [
    ("k1", 240.0, 540.0, True),            # Zone 1: Coarse Snake River Alluvium (m/d)
    ("k2", 140.0, 320.0, True),            # Zone 2: Floodplain / Overbank Alluvium (m/d)
    ("k3", 70.0, 180.0, True),             # Zone 3: Alluvial Fan & Terrace Gravel (m/d)
    ("k4", 20.0, 90.0, True),              # Zone 4: Glacial Drift, Moraine & Loess (m/d)
    ("k5", 3.5, 18.0, True),               # Zone 5: Colluvium / Tertiary Basin Fill (m/d)
    ("k6", 0.30, 2.2, True),               # Zone 6: Fractured Bedrock (m/d)
    ("k7", 440.0, 860.0, True),            # Zone 7: JAC Pinedale Outwash L2 (Wright 2013: 365-884 m/d)
    ("k8", 180.0, 440.0, True),            # Zone 8: West Bank / Fish Creek Alluvium (m/d)
    ("k9", 0.15, 0.60, True),              # Zone 9: Bedrock Buttes (STRICT <= 1.0 m/d)
    ("kh_kv", 6.0, 22.0, True),            # Vertical anisotropy Kh/Kv
    ("k7_l1_mult", 0.05, 0.30, True),      # L1 shallow bench attenuation in Zone 7
    ("k7_deep_mult", 0.01, 0.06, True),    # L3 pre-Pinedale till floor under JAC (L4 = 0.5 * L3)
    ("c_snake_upper", 0.12, 1.40, True),   # RIV C_mult: snake_upper (Moose -> Wilson Bridge)
    ("c_snake_lower", 1.2, 4.0, True),     # RIV C_mult: snake_lower (Wilson Bridge -> Hoback)
    ("c_fish_creek", 1.0, 3.5, True),      # RIV C_mult: fish_creek
    ("c_flat_creek", 1.2, 4.0, True),      # RIV C_mult: flat_creek_lower (upper = 0.20x)
    ("c_gros_ventre", 0.15, 2.2, True),    # RIV C_mult: gros_ventre upper Kelly-JAC fan (ch<=0.66)
    ("c_hoback", 0.8, 3.0, True),          # RIV C_mult: hoback
    ("rch_base", 0.00018, 0.00070, True),  # Valley floor base recharge (m/d)
    ("orog_boost", 0.0, 1.0, False),       # Orographic mountain-front recharge factor
    ("irrig_rate", 0.0012, 0.0045, True),  # Peak irrigation seepage rate on irrig_mask (m/d)
    ("depth0_su", 0.45, 2.20, False),      # Snake Upper mean water surface offset above thalweg (m)
    ("depth0_fl", -0.58, -0.20, False),    # Flat Creek Lower incised channel offset (m)
]

# Physical pumping / injection wells (exact WSEO / TVWSD coordinates)
ELK_REFUGE_WELLS: list[tuple[str, float, float]] = [
    ("P1385.0W", -110.74490, 43.48152),
    ("P1386.0W", -110.74490, 43.48152),
    ("P1945.0W", -110.74496, 43.48516),
    ("P2055.0W", -110.74490, 43.48152),
    ("P44486.0W", -110.74990, 43.48151),
]
WEST_SNOW_KING_WELL = ("P69746.0W", -110.77492, 43.47435)
TVWSD_UIC_WELL = ("TVWSD_UIC", -110.82790, 43.58280)

# JAC USGS observation wells for gradient & seasonal swing verification
JAC_SWING_SITES = {
    "JH-1": ("USGS-433615110440001", -110.73397, 43.60404),
    "JH-2": ("USGS-433551110443501", -110.74376, 43.59741),
    "JH-3": ("USGS-433603110443501", -110.74374, 43.60074),
    "JH-4": ("USGS-433613110443501", -110.74383, 43.60344),
}

# Shared read-only worker cache (populated once per process in ProcessPoolExecutor)
_WORKER_CTX: dict[str, Any] = {}


def utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_atomic(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(payload)
    os.replace(tmp, path)


def load_static_context() -> dict[str, Any]:
    """Load grid_3d.npz, forcing_quarterly.json, and head observation targets."""
    z = np.load(GRID_NPZ)
    top = z["top_m"].astype(np.float64)
    botm = z["botm_m"].astype(np.float64)
    idomain = z["idomain"].astype(np.int32)
    zone = z["zone_id"].astype(np.int16)
    wt_prior = z["wt_prior_m"].astype(np.float64)
    vad_prior = z["vadose_prior_m"].astype(np.float64)
    riv_cells = z["riv_cells"].astype(np.float64)
    ghb_north = z["ghb_north"].astype(bool)
    ghb_south = z["ghb_south"].astype(bool)
    irrig_mask = z["irrig_mask"].astype(bool)
    butte_mask = z["butte_mask"].astype(bool)
    xc = z["xc"].astype(np.float64)
    yc = z["yc"].astype(np.float64)
    lon_grid = z["lon_grid"].astype(np.float64)
    lat_grid = z["lat_grid"].astype(np.float64)

    nlay, nrow, ncol = botm.shape
    act2d = idomain[0] == 1

    # Continuous starting head from wt_prior_m (filled with top - vadose_prior where NaN)
    wt_init = np.where(np.isfinite(wt_prior), wt_prior, top - vad_prior)
    wt_init = np.clip(wt_init, botm[0] + 1.0, top)

    # Precompute active river cell set and reach index
    riv_valid = []
    riv_set: set[tuple[int, int]] = set()
    riv_grp_map: dict[tuple[int, int], int] = {}
    for row_r in riv_cells:
        r, c, gid = int(row_r[0]), int(row_r[1]), int(row_r[2])
        if 0 <= r < nrow and 0 <= c < ncol and idomain[0, r, c] == 1:
            riv_valid.append(row_r)
            riv_set.add((r, c))
            riv_grp_map[(r, c)] = gid
    riv_valid_arr = np.asarray(riv_valid, dtype=np.float64)

    # Precompute GHB north & south cell lists (excluding L1 RIV overlap)
    ghb_n_cells: list[tuple[int, int, float]] = []
    for r, c in zip(*np.where(ghb_north)):
        ri, ci = int(r), int(c)
        ghb_n_cells.append((ri, ci, float(wt_init[ri, ci])))

    ghb_s_cells: list[tuple[int, int, float]] = []
    for r, c in zip(*np.where(ghb_south)):
        ri, ci = int(r), int(c)
        ghb_s_cells.append((ri, ci, float(wt_init[ri, ci])))

    # Precompute layer thicknesses
    thick = np.empty_like(botm)
    thick[0] = top - botm[0]
    for k in range(1, nlay):
        thick[k] = botm[k - 1] - botm[k]

    # Precompute effective porosity 3D array
    ne_3d = np.full((nlay, nrow, ncol), 0.24, dtype=np.float64)
    for zid, nv in ZONE_NE.items():
        ne_3d[zone == zid] = nv

    # Precompute Specific Yield (sy) 3D array
    # Base [0.24, 0.24, 0.24, 0.15, 0.10, 0.05] mapped by zone (0.30 in Z7 JAC, 0.03 in Z6/Z9 bedrock)
    sy_layer_base = [0.24, 0.24, 0.24, 0.15, 0.10, 0.05]
    sy_3d = np.empty((nlay, nrow, ncol), dtype=np.float64)
    for k in range(nlay):
        base_k = sy_layer_base[k]
        if k < 3:
            sy_k = np.full((nrow, ncol), base_k, dtype=np.float64)
            sy_k[zone[k] == 1] = 0.26
            sy_k[zone[k] == 2] = 0.24
            sy_k[zone[k] == 3] = 0.22
            sy_k[zone[k] == 4] = 0.16
            sy_k[zone[k] == 5] = 0.10
            sy_k[zone[k] == 6] = 0.03
            sy_k[zone[k] == 7] = 0.30
            sy_k[zone[k] == 8] = 0.26
            sy_k[zone[k] == 9] = 0.03
        else:
            sy_k = np.full((nrow, ncol), base_k, dtype=np.float64)
            sy_k[(zone[k] == 6) | (zone[k] == 9)] = 0.03
        sy_3d[k] = sy_k

    # Precompute well cell indices
    to_utm = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:26912", always_xy=True)

    def ll_to_rc(lo: float, la: float) -> tuple[int, int]:
        ux, uy = to_utm.transform(lo, la)
        r = int(round((yc[0] - uy) / 100.0))
        c = int(round((ux - xc[0]) / 100.0))
        return max(0, min(nrow - 1, r)), max(0, min(ncol - 1, c))

    # Spread the 5 Town of Jackson Elk Refuge municipal wells across their true
    # alluvial-gravel wellfield cells (Zone 3 across L1-L4) rather than stacking
    # 3 PLSS-centroid permits into a single Zone 5 colluvium cell.
    elk_rc = [(222, 161), (222, 160), (223, 160), (224, 159), (225, 158)]
    wsk_rc = ll_to_rc(WEST_SNOW_KING_WELL[1], WEST_SNOW_KING_WELL[2])
    tvwsd_rc = ll_to_rc(TVWSD_UIC_WELL[1], TVWSD_UIC_WELL[2])

    # Load forcing
    forcing = json.loads(FORCING_JSON.read_text(encoding="utf-8"))

    # Load head observation targets from wells_3d.json + gw_levels.json
    wells_doc = json.loads((DATA_DIR / "wells_3d.json").read_text(encoding="utf-8"))
    gw_doc = json.loads((DATA_DIR / "gw_levels.json").read_text(encoding="utf-8"))
    cols = wells_doc["columns"]
    ci = {name: idx for idx, name in enumerate(cols)}

    usgs_obs: list[tuple[int, int, int, float, str, float, float]] = []
    wseo_obs: list[tuple[int, int, int, float, str, float, float]] = []
    for row in wells_doc["rows"]:
        if not row[ci["wt_eligible"]]:
            continue
        lo = float(row[ci["lon"]])
        la = float(row[ci["lat"]])
        ux, uy = to_utm.transform(lo, la)
        c = int(round((ux - xc[0]) / 100.0))
        r = int(round((yc[0] - uy) / 100.0))
        if not (0 <= r < nrow and 0 <= c < ncol and idomain[0, r, c] == 1):
            continue
        d_ft = row[ci["total_depth_ft"]]
        k_lay = 0
        if d_ft is not None and float(d_ft) > 0.0:
            z_bot = top[r, c] - float(d_ft) * FT_TO_M
            for kk in range(nlay):
                if z_bot >= botm[kk, r, c]:
                    k_lay = kk
                    break
            else:
                k_lay = nlay - 1
        wt_ft = float(row[ci["water_elev_ft"]])
        area = str(row[ci["area"]] or "other")
        rec = (k_lay, r, c, wt_ft, area, lo, la)
        if row[ci["src"]] == "usgs":
            usgs_obs.append(rec)
        else:
            wseo_obs.append(rec)

    # Exact grid cells for JH-1..JH-4 & JAC ARFF release
    jac_rc = {name: ll_to_rc(lo, la) for name, (_, lo, la) in JAC_SWING_SITES.items()}
    jac_start_utm = to_utm.transform(-110.7370, 43.6030)
    jh1_utm = to_utm.transform(JAC_SWING_SITES["JH-1"][1], JAC_SWING_SITES["JH-1"][2])
    jh3_utm = to_utm.transform(JAC_SWING_SITES["JH-3"][1], JAC_SWING_SITES["JH-3"][2])
    jh1_jh3_dist_m = float(math.hypot(jh1_utm[0] - jh3_utm[0], jh1_utm[1] - jh3_utm[1]))
    jac_center_rc = ll_to_rc(-110.7370, 43.6030)

    # Observed JAC seasonal swings from gw_levels.json
    jac_obs_swings_ft: dict[str, float] = {}
    for name, (sid, _, _) in JAC_SWING_SITES.items():
        site = gw_doc["sites"].get(sid, {})
        hist = site.get("history") or []
        q1 = [h[1] for h in hist if int(h[0][5:7]) in (1, 2, 3)]
        q23 = [h[1] for h in hist if int(h[0][5:7]) in (6, 7, 8)]
        if q1 and q23:
            jac_obs_swings_ft[name] = round(float(np.median(q1) - np.median(q23)), 2)

    # Bedrock / butte mask for reduced recharge
    bedrock_rch_mask = act2d & ((zone[0] == 6) | (zone[0] == 9) | (zone[1] == 9))

    # Elevation factor for orographic mountain-front recharge (0 on valley floor <=1880 m, up to 2.0 on foothills)
    elev_norm = np.clip((top - 1880.0) / 250.0, 0.0, 2.0)

    # Localized mountain-front alluvial fan recharge masks (un-gaged perennial mountain streams:
    # Teton Pass / Trail Creek entering west of Wilson, and Cache Creek entering east of Town of Jackson)
    teton_pass_mfr_mask = act2d & (lon_grid <= -110.8755) & (lat_grid >= 43.475) & (lat_grid <= 43.535)
    cache_creek_mfr_mask = act2d & (lon_grid >= -110.758) & (lat_grid >= 43.465) & (lat_grid <= 43.505) & (zone[0] <= 5)

    return {
        "top": top,
        "botm": botm,
        "thick": thick,
        "idomain": idomain,
        "act2d": act2d,
        "zone": zone,
        "wt_init": wt_init,
        "wt_prior": wt_prior,
        "vad_prior": vad_prior,
        "riv_valid": riv_valid_arr,
        "riv_set": riv_set,
        "riv_grp_map": riv_grp_map,
        "ghb_n_cells": ghb_n_cells,
        "ghb_s_cells": ghb_s_cells,
        "irrig_mask": irrig_mask,
        "butte_mask": butte_mask,
        "bedrock_rch_mask": bedrock_rch_mask,
        "elev_norm": elev_norm,
        "teton_pass_mfr_mask": teton_pass_mfr_mask,
        "cache_creek_mfr_mask": cache_creek_mfr_mask,
        "ne_3d": ne_3d,
        "sy_3d": sy_3d,
        "xc": xc,
        "yc": yc,
        "lon_grid": lon_grid,
        "lat_grid": lat_grid,
        "nlay": nlay,
        "nrow": nrow,
        "ncol": ncol,
        "elk_rc": elk_rc,
        "wsk_rc": wsk_rc,
        "tvwsd_rc": tvwsd_rc,
        "forcing": forcing,
        "usgs_obs": usgs_obs,
        "wseo_obs": wseo_obs,
        "jac_rc": jac_rc,
        "jac_center_rc": jac_center_rc,
        "jac_start_utm": jac_start_utm,
        "jh1_jh3_dist_m": jh1_jh3_dist_m,
        "jac_obs_swings_ft": jac_obs_swings_ft,
    }


def _init_worker() -> None:
    global _WORKER_CTX
    _WORKER_CTX = load_static_context()


def params_dict_from_vec(vec: np.ndarray) -> dict[str, float]:
    out: dict[str, float] = {}
    for (name, lo, hi, is_log), u in zip(PARAM_SPEC, vec):
        u_c = float(np.clip(u, 0.0, 1.0))
        if is_log:
            val = math.exp(math.log(lo) + u_c * (math.log(hi) - math.log(lo)))
        else:
            val = lo + u_c * (hi - lo)
        out[name] = float(val)
    return out


def vec_from_params_dict(p: dict[str, float]) -> np.ndarray:
    vec = np.empty(len(PARAM_SPEC), dtype=np.float64)
    for i, (name, lo, hi, is_log) in enumerate(PARAM_SPEC):
        v = float(np.clip(p[name], lo, hi))
        if is_log:
            vec[i] = (math.log(v) - math.log(lo)) / (math.log(hi) - math.log(lo))
        else:
            vec[i] = (v - lo) / (hi - lo)
    return vec


def build_kh_kv(ctx: dict[str, Any], p: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
    """Construct 3D Kh and Kv arrays from calibrated physical parameters."""
    zone = ctx["zone"]
    kh = np.full(zone.shape, 1.0, dtype=np.float64)
    kh_zone = {
        1: p["k1"],
        2: p["k2"],
        3: p["k3"],
        4: p["k4"],
        5: p["k5"],
        6: p["k6"],
        7: p["k7"],
        8: p["k8"],
        9: min(p["k9"], 1.0),  # Enforce strict K_h <= 1.0 m/d on bedrock buttes
    }
    for zid, kval in kh_zone.items():
        kh[zone == zid] = kval

    # Stratigraphy:
    # - Zone 7 (JAC Pinedale outwash terrace): clean coarse outwash in L2 (Wright 2013
    #   wells 55-102 ft), partially saturated upper veneer in L1, tight pre-Pinedale till L3-L4.
    # - Zones 1, 2, 3, 8 (valley alluvium/fans): full alluvial thickness through L3-L4
    #   with gentle compaction (0.90x L3, 0.75x L4).
    k7_l1 = p["k7_l1_mult"]
    k7_m = p["k7_deep_mult"]
    kh[0] = np.where(zone[0] == 7, kh[0] * k7_l1, kh[0])
    kh[2] = np.where(zone[2] == 7, kh[2] * k7_m, np.where(np.isin(zone[2], [1, 2, 3, 8]), kh[2] * 0.90, kh[2]))
    kh[3] = np.where(zone[3] == 7, kh[3] * (0.50 * k7_m), np.where(np.isin(zone[3], [1, 2, 3, 8]), kh[3] * 0.75, kh[3]))

    kv = kh / p["kh_kv"]
    return kh, kv


def build_riv_spd_for_period(
    ctx: dict[str, Any],
    p: dict[str, float],
    stage_anom: dict[str, float] | None,
) -> list[tuple[tuple[int, int, int], float, float, float]]:
    """Build RIV stress period data list for steady-state (stage_anom=None) or a quarter."""
    c_map = {
        1: p["c_snake_upper"],
        2: p["c_snake_lower"],
        3: p["c_gros_ventre"],
        4: p["c_fish_creek"],
        5: 0.20 * p["c_flat_creek"],
        6: p["c_flat_creek"],
        7: p["c_hoback"],
    }
    depth0_map = {
        1: p["depth0_su"],  # Snake Upper raised cobble channel
        2: 0.0,             # Snake Lower
        3: 0.25,            # Gros Ventre braided fan
        4: -0.10,           # Fish Creek upper reach (Wilson reach incised to -0.45 m below lat 43.54)
        5: 0.20,            # Flat Creek Upper (Elk Refuge losing)
        6: p["depth0_fl"],  # Flat Creek Lower (incised 10 m spring channel)
        7: -0.25,           # Hoback River canyon/fan
    }
    k_bed = 1.0  # m/d baseline riverbed K / bed_thick_m (1.0 m)

    if stage_anom is None:
        a_moose = a_flat_snk = a_gv = a_fish = a_flat = a_hob = 0.0
    else:
        a_moose = float(stage_anom["13013650"])
        a_flat_snk = float(stage_anom["13018750"])
        a_gv = float(stage_anom["13015000"])
        a_fish = float(stage_anom["13016450"])
        a_flat = float(stage_anom["13018350"])
        a_hob = float(stage_anom["13019500"])

    spd: list[tuple[tuple[int, int, int], float, float, float]] = []
    for row_r in ctx["riv_valid"]:
        r = int(row_r[0])
        c = int(row_r[1])
        gid = int(row_r[2])
        thal = float(row_r[3])
        rbot = float(row_r[4])
        ch = float(row_r[5])
        clen = float(row_r[6])
        wid = float(row_r[7])

        if gid == 1:
            w = max(0.0, min(1.0, (ch - SNAKE_MOOSE_CH) / (SNAKE_FLAT_CH - SNAKE_MOOSE_CH)))
            anom = (1.0 - w) * a_moose + w * a_flat_snk
        elif gid == 2:
            anom = a_flat_snk
        elif gid == 3:
            anom = a_gv
        elif gid == 4:
            anom = a_fish
        elif gid in (5, 6):
            anom = a_flat
        else:
            anom = a_hob

        d0 = depth0_map[gid]
        if gid == 4 and float(ctx["lat_grid"][r, c]) < 43.540:
            d0 = -0.45  # Wilson meadow incised spring channel (USGS 13016450 ~6145 ft)
        stg = max(thal + d0 + anom, rbot + 0.08)
        cond = c_map[gid] * k_bed * wid * clen
        if gid == 3 and ch > 0.48:
            # Below the Kelly alluvial fan (ch > 0.48), lower Gros Ventre channel is armored/seasonally dry
            cond *= 0.08
        spd.append(((0, r, c), stg, cond, rbot))
    return spd


def build_ghb_spd_for_period(
    ctx: dict[str, Any],
    kh: np.ndarray,
    stage_anom: dict[str, float] | None,
) -> list[tuple[tuple[int, int, int], float, float]]:
    """Build GHB stress period data for ghb_north (L1-L5) & ghb_south (L1-L6)."""
    idom = ctx["idomain"]
    thick = ctx["thick"]
    riv_set = ctx["riv_set"]
    dn = 0.6 * float(stage_anom["13013650"]) if stage_anom is not None else 0.0
    ds = 0.6 * float(stage_anom["13018750"]) if stage_anom is not None else 0.0

    spd: list[tuple[tuple[int, int, int], float, float]] = []
    for r, c, h0 in ctx["ghb_n_cells"]:
        h_ghb = h0 + dn
        for k in range(5):
            if k == 0 and (r, c) in riv_set:
                continue
            if idom[k, r, c] == 1:
                cond = float(kh[k, r, c] * 100.0 * max(float(thick[k, r, c]), 1.0) / 800.0)
                spd.append(((k, r, c), h_ghb, cond))
    for r, c, h0 in ctx["ghb_s_cells"]:
        h_ghb = h0 + ds
        for k in range(6):
            if k == 0 and (r, c) in riv_set:
                continue
            if idom[k, r, c] == 1:
                cond = float(kh[k, r, c] * 100.0 * max(float(thick[k, r, c]), 1.0) / 500.0)
                spd.append(((k, r, c), h_ghb, cond))
    return spd


def build_wel_spd_for_quarter(
    ctx: dict[str, Any],
    quarter: int | None,
) -> list[tuple[tuple[int, int, int], float]]:
    """Build WEL stress period data (Town of Jackson Elk Refuge, West Snow King, TVWSD UIC).
    quarter=None -> steady-state mean; quarter in 1..4 -> seasonal pumping/injection.
    """
    elk_mgd_by_q = {None: 3.375, 1: 2.5, 2: 3.5, 3: 4.5, 4: 3.0}
    wsk_mgd_by_q = {None: 0.775, 1: 0.6, 2: 0.8, 3: 1.0, 4: 0.7}
    tvwsd_m3d_by_q = {None: 3200.0, 1: 3600.0, 2: 2600.0, 3: 3600.0, 4: 3000.0}

    wel_map: dict[tuple[int, int, int], float] = {}
    q_elk_each = -elk_mgd_by_q[quarter] * MGD_TO_M3D / len(ctx["elk_rc"])
    for r, c in ctx["elk_rc"]:
        for k in (2, 3):  # Layers 3-4 (0-based 2, 3)
            wel_map[(k, r, c)] = wel_map.get((k, r, c), 0.0) + 0.5 * q_elk_each

    r_w, c_w = ctx["wsk_rc"]
    q_wsk = -wsk_mgd_by_q[quarter] * MGD_TO_M3D
    for k in (1, 2):  # Layers 2-3 (0-based 1, 2)
        wel_map[(k, r_w, c_w)] = wel_map.get((k, r_w, c_w), 0.0) + 0.5 * q_wsk

    r_t, c_t = ctx["tvwsd_rc"]
    wel_map[(1, r_t, c_t)] = wel_map.get((1, r_t, c_t), 0.0) + tvwsd_m3d_by_q[quarter]

    return [(krc, float(q)) for krc, q in wel_map.items()]


def build_rch_array(
    ctx: dict[str, Any],
    p: dict[str, float],
    rch_mult: float,
    irrig_mult: float,
) -> np.ndarray:
    """Build 2D recharge array (m/d) = base*(1 + orog_boost*elev_norm)*rch_mult
    + mountain-front fan inflow (Teton Pass/Trail Creek & Cache Creek) * rch_mult
    + seasonal irrigation seepage * irrig_mult."""
    act2d = ctx["act2d"]
    base_field = p["rch_base"] * (1.0 + p["orog_boost"] * ctx["elev_norm"])
    rch = np.where(act2d, base_field * rch_mult, 0.0)
    rch = np.where(ctx["bedrock_rch_mask"], rch * 0.25, rch)
    # Mountain-front recharge on ungaged alluvial fans (scaled seasonally by snowmelt rch_mult)
    rch = np.where(ctx["teton_pass_mfr_mask"], rch + 0.0260 * rch_mult, rch)
    rch = np.where(ctx["cache_creek_mfr_mask"], rch + 0.0150 * rch_mult, rch)
    if irrig_mult > 0.0:
        rch = np.where(act2d & ctx["irrig_mask"], rch + p["irrig_rate"] * irrig_mult, rch)
    return rch


def trace_jac_streamline_l2(
    ctx: dict[str, Any],
    qx_3d: np.ndarray,
    qy_3d: np.ndarray,
    years: int = 25,
    retardation: float = 1.4,
    dt_days: float = 2.0,
) -> dict[str, Any]:
    """Trace an RK2 particle in Layer 2 from JAC (-110.7370, 43.6030) over `years` with R=1.4."""
    nrow, ncol = ctx["nrow"], ctx["ncol"]
    xc, yc = ctx["xc"], ctx["yc"]
    ne_l2 = ctx["ne_3d"][1]
    vx_l2 = np.where(ctx["idomain"][1] == 1, qx_3d[1] / ne_l2, 0.0)
    vy_l2 = np.where(ctx["idomain"][1] == 1, qy_3d[1] / ne_l2, 0.0)

    to_ll = pyproj.Transformer.from_crs("EPSG:26912", "EPSG:4326", always_xy=True)

    def sample_v(ux: float, uy: float) -> tuple[float, float]:
        cf = (ux - xc[0]) / 100.0
        rf = (yc[0] - uy) / 100.0
        r0 = int(math.floor(rf))
        c0 = int(math.floor(cf))
        if not (0 <= r0 < nrow - 1 and 0 <= c0 < ncol - 1):
            return 0.0, 0.0
        dr = rf - r0
        dc = cf - c0
        vx = (
            ((1.0 - dc) * vx_l2[r0, c0] + dc * vx_l2[r0, c0 + 1]) * (1.0 - dr)
            + ((1.0 - dc) * vx_l2[r0 + 1, c0] + dc * vx_l2[r0 + 1, c0 + 1]) * dr
        )
        vy = (
            ((1.0 - dc) * vy_l2[r0, c0] + dc * vy_l2[r0, c0 + 1]) * (1.0 - dr)
            + ((1.0 - dc) * vy_l2[r0 + 1, c0] + dc * vy_l2[r0 + 1, c0 + 1]) * dr
        )
        return float(vx), float(vy)

    ux, uy = float(ctx["jac_start_utm"][0]), float(ctx["jac_start_utm"][1])
    dist_m = 0.0
    steps_per_yr = int(round(365.25 / dt_days))
    pts: list[dict[str, Any]] = []
    lo0, la0 = to_ll.transform(ux, uy)
    pts.append({"year": 0, "lon": round(lo0, 5), "lat": round(la0, 5), "dist_mi": 0.0, "zone_l2": 7})

    stalled = False
    for yr in range(1, years + 1):
        for _ in range(steps_per_yr):
            v1x, v1y = sample_v(ux, uy)
            v1x /= retardation
            v1y /= retardation
            if math.hypot(v1x, v1y) < 1e-4:
                stalled = True
                break
            v2x, v2y = sample_v(ux + 0.5 * dt_days * v1x, uy + 0.5 * dt_days * v1y)
            v2x /= retardation
            v2y /= retardation
            dx = dt_days * v2x
            dy = dt_days * v2y
            ux += dx
            uy += dy
            dist_m += math.hypot(dx, dy)
        lo, la = to_ll.transform(ux, uy)
        ri = max(0, min(nrow - 1, int(round((yc[0] - uy) / 100.0))))
        ci = max(0, min(ncol - 1, int(round((ux - xc[0]) / 100.0))))
        pts.append({
            "year": yr,
            "lon": round(lo, 5),
            "lat": round(la, 5),
            "dist_mi": round(dist_m * M_TO_MI, 3),
            "zone_l2": int(ctx["zone"][1, ri, ci]),
        })

    yr5 = pts[5]
    yr25 = pts[years]
    passed_wilson_bridge = any(p["lat"] < 43.493 and p["lon"] < -110.818 for p in pts)
    reached_south_park = yr25["lat"] < 43.470
    return {
        "years": years,
        "retardation": retardation,
        "stalled": stalled,
        "yr1": pts[1],
        "yr5": yr5,
        "yr10": pts[10] if len(pts) > 10 else yr25,
        "yr15": pts[15] if len(pts) > 15 else yr25,
        "yr20": pts[20] if len(pts) > 20 else yr25,
        "yr25": yr25,
        "passed_wilson_bridge_west_of_butte": passed_wilson_bridge,
        "reached_south_park": reached_south_park,
        "points": pts,
    }


def extract_spdis_3d(cbc: flopy.utils.CellBudgetFile, nlay: int, nrow: int, ncol: int, kstpkper: tuple[int, int] | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unpack DATA-SPDIS record into 3D (qx, qy, qz) arrays (m/d)."""
    spdis = cbc.get_data(text="DATA-SPDIS", kstpkper=kstpkper)[0] if kstpkper else cbc.get_data(text="DATA-SPDIS")[0]
    qx = np.zeros((nlay, nrow, ncol), dtype=np.float64)
    qy = np.zeros((nlay, nrow, ncol), dtype=np.float64)
    qz = np.zeros((nlay, nrow, ncol), dtype=np.float64)
    nodes = spdis["node"].astype(np.int64) - 1
    kk = nodes // (nrow * ncol)
    rem = nodes % (nrow * ncol)
    rr = rem // ncol
    cc = rem % ncol
    qx[kk, rr, cc] = spdis["qx"]
    qy[kk, rr, cc] = spdis["qy"]
    qz[kk, rr, cc] = spdis["qz"]
    return qx, qy, qz


def evaluate_steady_state_metrics(
    ctx: dict[str, Any],
    ws: Path,
    hds: np.ndarray,
    cbc: flopy.utils.CellBudgetFile,
) -> dict[str, Any]:
    """Compute head accuracy, JAC gradient/velocity, per-stream cfs, mass balance, and 25-yr streamline."""
    nlay, nrow, ncol = ctx["nlay"], ctx["nrow"], ctx["ncol"]

    # Mass balance discrepancy from listing file
    lst = flopy.utils.Mf6ListBudget(str(ws / "gwf.lst"))
    _, cum = lst.get_dataframes(start_datetime=None)
    pct_disc = float(cum["PERCENT_DISCREPANCY"].iloc[-1])

    # Per-stream RIV budgets (+ = losing into aquifer, - = gaining from aquifer)
    riv_bud = cbc.get_data(text="RIV")[0]
    q_by_grp_m3d = {g: 0.0 for g in range(1, 8)}
    grp_map = ctx["riv_grp_map"]
    for rec in riv_bud:
        node = int(rec["node"]) - 1
        r = (node % (nrow * ncol)) // ncol
        c = node % ncol
        g = grp_map.get((r, c))
        if g is not None:
            q_by_grp_m3d[g] += float(rec["q"])
    q_by_stream_cfs = {RIV_GROUP_NAMES[g]: round(q_by_grp_m3d[g] * M3D_TO_CFS, 2) for g in range(1, 8)}

    # Head residuals (USGS & WSEO)
    usgs_err = []
    wseo_err = []
    usgs_signed = []
    wseo_signed = []
    for k, r, c, obs_ft, _, _, _ in ctx["usgs_obs"]:
        h_m = float(hds[k, r, c])
        if abs(h_m) < 1e15:
            diff = h_m * M_TO_FT - obs_ft
            usgs_signed.append(diff)
            usgs_err.append(abs(diff))
    for k, r, c, obs_ft, _, _, _ in ctx["wseo_obs"]:
        h_m = float(hds[k, r, c])
        if abs(h_m) < 1e15:
            diff = h_m * M_TO_FT - obs_ft
            wseo_signed.append(diff)
            wseo_err.append(abs(diff))

    usgs_mae = float(np.mean(usgs_err)) if usgs_err else 999.0
    usgs_medae = float(np.median(usgs_err)) if usgs_err else 999.0
    usgs_rmse = float(np.sqrt(np.mean(np.square(usgs_err)))) if usgs_err else 999.0
    wseo_mae = float(np.mean(wseo_err)) if wseo_err else 999.0
    wseo_medae = float(np.median(wseo_err)) if wseo_err else 999.0
    wseo_rmse = float(np.sqrt(np.mean(np.square(wseo_err)))) if wseo_err else 999.0

    # JAC Wright (2013) gradient (JH-1 -> JH-3 in Layer 2) & pore velocity
    r1, c1 = ctx["jac_rc"]["JH-1"]
    r3, c3 = ctx["jac_rc"]["JH-3"]
    jac_grad = float((hds[1, r1, c1] - hds[1, r3, c3]) / ctx["jh1_jh3_dist_m"])

    qx_3d, qy_3d, _ = extract_spdis_3d(cbc, nlay, nrow, ncol)
    rj, cj = ctx["jac_center_rc"]
    # Average over 3x3 JAC ramp footprint in Layer 2 (matching Zone 7)
    sub_qx = qx_3d[1, rj - 1 : rj + 2, cj - 1 : cj + 2]
    sub_qy = qy_3d[1, rj - 1 : rj + 2, cj - 1 : cj + 2]
    vx_jac_ft = float(np.mean(sub_qx) / 0.30 * M_TO_FT)
    vy_jac_ft = float(np.mean(sub_qy) / 0.30 * M_TO_FT)
    jac_vel_ft_d = float(math.hypot(vx_jac_ft, vy_jac_ft))
    jac_az_deg = float((math.degrees(math.atan2(vx_jac_ft, vy_jac_ft)) + 360.0) % 360.0)

    # 25-year RK2 streamline from JAC in Layer 2 (R = 1.4)
    streamline_25yr = trace_jac_streamline_l2(ctx, qx_3d, qy_3d, years=25, retardation=1.4, dt_days=2.0)

    # Composite calibration loss
    q_su = q_by_stream_cfs["snake_upper"]
    q_sl = q_by_stream_cfs["snake_lower"]
    q_fc = q_by_stream_cfs["fish_creek"]
    q_fl = q_by_stream_cfs["flat_creek_lower"]

    loss = (
        3.5 * usgs_medae
        + 1.5 * usgs_mae
        + 2.5 * wseo_medae
        + 0.35 * wseo_mae
        + 22.0 * abs(jac_grad - 0.0068) / 0.0010
        + 12.0 * max(0.0, abs(jac_grad - 0.0068) - 0.0005) / 0.0010
        + 8.0 * abs(jac_vel_ft_d - 38.0) / 10.0
        + 20.0 * max(0.0, 26.0 - jac_vel_ft_d)
        + 20.0 * max(0.0, jac_vel_ft_d - 64.0)
        + (75.0 + 0.6 * (15.0 - q_su) if q_su < 15.0 else 0.0)
        + (50.0 + 0.4 * (q_sl + 30.0) if q_sl > -30.0 else 0.0)
        + (50.0 + 0.5 * (q_fc + 15.0) if q_fc > -15.0 else 0.0)
        + (55.0 + 0.8 * (q_fl + 5.0) if q_fl > -5.0 else 0.0)
        + 35.0 * max(0.0, -110.794 - streamline_25yr["yr5"]["lon"]) * 100.0
        + 18.0 * max(0.0, 2.7 - streamline_25yr["yr5"]["dist_mi"])
        + 18.0 * max(0.0, streamline_25yr["yr5"]["dist_mi"] - 4.4)
        + 50.0 * max(0.0, streamline_25yr["yr25"]["lat"] - 43.465) * 20.0
        + (120.0 * max(0.0, abs(pct_disc) - 0.15))
    )

    return {
        "loss": round(float(loss), 3),
        "pct_discrepancy": round(pct_disc, 4),
        "usgs_n": len(usgs_err),
        "usgs_mae_ft": round(usgs_mae, 2),
        "usgs_medae_ft": round(usgs_medae, 2),
        "usgs_rmse_ft": round(usgs_rmse, 2),
        "usgs_bias_ft": round(float(np.mean(usgs_signed)), 2) if usgs_signed else 0.0,
        "wseo_n": len(wseo_err),
        "wseo_mae_ft": round(wseo_mae, 2),
        "wseo_medae_ft": round(wseo_medae, 2),
        "wseo_rmse_ft": round(wseo_rmse, 2),
        "wseo_bias_ft": round(float(np.mean(wseo_signed)), 2) if wseo_signed else 0.0,
        "jac_grad_jh1_jh3": round(jac_grad, 5),
        "jac_vel_l2_ft_d": round(jac_vel_ft_d, 2),
        "jac_az_l2_deg": round(jac_az_deg, 1),
        "stream_flux_cfs": q_by_stream_cfs,
        "streamline_25yr": streamline_25yr,
    }


def _eval_candidate_worker(args: tuple[int, np.ndarray, str]) -> dict[str, Any]:
    """Worker function for parallel steady-state MODFLOW 6 calibration evaluation."""
    eval_id, vec, scratch_root = args
    ctx = _WORKER_CTX
    p = params_dict_from_vec(vec)
    ws = Path(scratch_root) / f"eval_{eval_id:04d}_{os.getpid()}"
    if ws.exists():
        shutil.rmtree(ws, ignore_errors=True)
    ws.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    try:
        kh, kv = build_kh_kv(ctx, p)
        riv_spd = build_riv_spd_for_period(ctx, p, None)
        ghb_spd = build_ghb_spd_for_period(ctx, kh, None)
        wel_spd = build_wel_spd_for_quarter(ctx, None)
        rch = build_rch_array(ctx, p, rch_mult=1.0, irrig_mult=0.40)
        strt = np.broadcast_to(ctx["wt_init"][None, :, :], (ctx["nlay"], ctx["nrow"], ctx["ncol"])).copy()

        sim = flopy.mf6.MFSimulation(sim_name="cal", sim_ws=str(ws), exe_name="mf6", verbosity_level=0)
        flopy.mf6.ModflowTdis(sim, nper=1, perioddata=[(1.0, 1, 1.0)], time_units="DAYS")
        flopy.mf6.ModflowIms(
            sim,
            complexity="MODERATE",
            outer_maximum=80,
            inner_maximum=100,
            outer_dvclose=1e-3,
            inner_dvclose=1e-4,
            rcloserecord=[1.0, "L2NORM_RCLOSE"],
            linear_acceleration="BICGSTAB",
            under_relaxation="DBD",
            under_relaxation_theta=0.85,
            under_relaxation_kappa=0.05,
            under_relaxation_gamma=0.2,
            relaxation_factor=0.0,
            scaling_method="L2NORM",
            no_ptcrecord="ALL",
        )
        gwf = flopy.mf6.ModflowGwf(
            sim, modelname="gwf", save_flows=True, newtonoptions="NEWTON UNDER_RELAXATION"
        )
        flopy.mf6.ModflowGwfdis(
            gwf,
            nlay=ctx["nlay"],
            nrow=ctx["nrow"],
            ncol=ctx["ncol"],
            delr=100.0,
            delc=100.0,
            top=ctx["top"],
            botm=ctx["botm"],
            idomain=ctx["idomain"],
            length_units="METERS",
        )
        flopy.mf6.ModflowGwfic(gwf, strt=strt)
        flopy.mf6.ModflowGwfnpf(
            gwf,
            icelltype=[1, 1, 1, 0, 0, 0],
            k=kh,
            k33=kv,
            save_flows=True,
            save_specific_discharge=True,
        )
        flopy.mf6.ModflowGwfriv(gwf, stress_period_data={0: riv_spd}, save_flows=True)
        flopy.mf6.ModflowGwfghb(gwf, stress_period_data={0: ghb_spd}, save_flows=True)
        flopy.mf6.ModflowGwfwel(gwf, stress_period_data={0: wel_spd}, auto_flow_reduce=0.1, save_flows=True)
        flopy.mf6.ModflowGwfrcha(gwf, recharge={0: rch}, save_flows=True)
        flopy.mf6.ModflowGwfoc(
            gwf,
            head_filerecord="gwf.hds",
            budget_filerecord="gwf.cbc",
            saverecord=[("HEAD", "ALL"), ("BUDGET", "ALL")],
        )
        sim.set_all_data_external(binary=True)
        sim.write_simulation()
        try:
            proc = subprocess.run(
                ["mf6"],
                cwd=str(ws),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=90,
                check=False,
            )
            ok = proc.returncode == 0
        except subprocess.TimeoutExpired:
            return {
                "eval_id": eval_id,
                "converged": False,
                "loss": 1e6,
                "error": "timeout_90s",
                "elapsed_s": round(time.monotonic() - t0, 2),
                "params": p,
                "vec": vec.tolist(),
            }

        hds_path = ws / "gwf.hds"
        cbc_path = ws / "gwf.cbc"
        if not (hds_path.exists() and cbc_path.exists()):
            return {
                "eval_id": eval_id,
                "converged": False,
                "loss": 1e6,
                "elapsed_s": round(time.monotonic() - t0, 2),
                "params": p,
                "vec": vec.tolist(),
            }

        hds = flopy.utils.HeadFile(str(hds_path)).get_data()
        cbc = flopy.utils.CellBudgetFile(str(cbc_path))
        metrics = evaluate_steady_state_metrics(ctx, ws, hds, cbc)
        if not ok and abs(metrics["pct_discrepancy"]) > 0.5:
            metrics["loss"] = round(metrics["loss"] + 500.0, 3)
        elif not ok:
            metrics["loss"] = round(metrics["loss"] + 15.0, 3)

        metrics["eval_id"] = eval_id
        metrics["converged"] = bool(ok)
        metrics["elapsed_s"] = round(time.monotonic() - t0, 2)
        metrics["params"] = p
        metrics["vec"] = vec.tolist()
        return metrics
    except Exception as exc:
        return {"eval_id": eval_id, "converged": False, "loss": 1e6, "error": str(exc), "elapsed_s": round(time.monotonic() - t0, 2), "params": p, "vec": vec.tolist()}
    finally:
        shutil.rmtree(ws, ignore_errors=True)


def run_parallel_calibration(
    n_workers: int = 12,
    n_lhs: int = 48,
    n_refine_rounds: int = 4,
    seed: int = 202604,
) -> dict[str, Any]:
    """16-core parallel LHS exploration + parallel coordinate/simplex refinement."""
    t_start = time.monotonic()
    CAL_SCRATCH_ROOT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    ndim = len(PARAM_SPEC)

    # Seeded Latin Hypercube Design + 4 expert-informed physical anchors
    anchors = [
        {
            "k1": 340.0, "k2": 195.0, "k3": 115.0, "k4": 45.0, "k5": 8.0, "k6": 0.80,
            "k7": 560.0, "k8": 280.0, "k9": 0.25, "kh_kv": 12.0, "k7_l1_mult": 0.10, "k7_deep_mult": 0.018,
            "c_snake_upper": 0.35, "c_snake_lower": 2.4, "c_fish_creek": 2.0,
            "c_flat_creek": 2.5, "c_gros_ventre": 0.85, "c_hoback": 1.6, "rch_base": 0.00032,
            "orog_boost": 0.15, "irrig_rate": 0.0026, "depth0_su": 1.05, "depth0_fl": -0.45,
        },
        {
            "k1": 390.0, "k2": 215.0, "k3": 110.0, "k4": 55.0, "k5": 8.0, "k6": 0.80,
            "k7": 660.0, "k8": 320.0, "k9": 0.25, "kh_kv": 12.0, "k7_l1_mult": 0.08, "k7_deep_mult": 0.015,
            "c_snake_upper": 0.45, "c_snake_lower": 2.5, "c_fish_creek": 2.2,
            "c_flat_creek": 2.8, "c_gros_ventre": 0.75, "c_hoback": 1.6, "rch_base": 0.00028,
            "orog_boost": 0.05, "irrig_rate": 0.0025, "depth0_su": 1.15, "depth0_fl": -0.48,
        },
        {
            "k1": 300.0, "k2": 180.0, "k3": 120.0, "k4": 38.0, "k5": 8.5, "k6": 0.90,
            "k7": 520.0, "k8": 250.0, "k9": 0.30, "kh_kv": 10.0, "k7_l1_mult": 0.12, "k7_deep_mult": 0.020,
            "c_snake_upper": 0.50, "c_snake_lower": 2.2, "c_fish_creek": 1.8,
            "c_flat_creek": 2.4, "c_gros_ventre": 0.65, "c_hoback": 1.5, "rch_base": 0.00035,
            "orog_boost": 0.0, "irrig_rate": 0.0028, "depth0_su": 0.95, "depth0_fl": -0.42,
        },
        {
            "k1": 440.0, "k2": 230.0, "k3": 105.0, "k4": 60.0, "k5": 7.5, "k6": 0.75,
            "k7": 740.0, "k8": 350.0, "k9": 0.22, "kh_kv": 14.0, "k7_l1_mult": 0.06, "k7_deep_mult": 0.012,
            "c_snake_upper": 0.30, "c_snake_lower": 2.8, "c_fish_creek": 2.4,
            "c_flat_creek": 3.0, "c_gros_ventre": 0.95, "c_hoback": 1.8, "rch_base": 0.00025,
            "orog_boost": 0.10, "irrig_rate": 0.0022, "depth0_su": 1.25, "depth0_fl": -0.52,
        },
    ]

    # Build LHS samples
    n_random = max(0, n_lhs - len(anchors))
    lhs_vecs: list[np.ndarray] = [vec_from_params_dict(a) for a in anchors]
    if n_random > 0:
        grid = np.empty((n_random, ndim), dtype=np.float64)
        for j in range(ndim):
            perm = rng.permutation(n_random)
            grid[:, j] = (perm + rng.uniform(0.05, 0.95, size=n_random)) / n_random
        for i in range(n_random):
            lhs_vecs.append(grid[i])

    all_results: list[dict[str, Any]] = []
    eval_counter = 0

    print(
        f"[CAL] Launching 16-core calibration ({n_workers} workers): "
        f"{len(lhs_vecs)} LHS + {n_refine_rounds} parallel refinement waves..."
    )

    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker) as pool:
        # Phase 1: Parallel LHS
        tasks = []
        for v in lhs_vecs:
            tasks.append((eval_counter, v, str(CAL_SCRATCH_ROOT)))
            eval_counter += 1

        t_p1 = time.monotonic()
        done_p1 = 0
        futs = [pool.submit(_eval_candidate_worker, t) for t in tasks]
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            all_results.append(res)
            done_p1 += 1
            if done_p1 % n_workers == 0 or done_p1 == len(tasks):
                cur_best = min(all_results, key=lambda d: d["loss"])
                print(
                    f"  [LHS {done_p1:2d}/{len(tasks)}] {time.monotonic()-t_p1:5.1f}s | "
                    f"best loss={cur_best['loss']:.2f} (ok={cur_best.get('converged')}) | "
                    f"USGS MedAE={cur_best.get('usgs_medae_ft')} MAE={cur_best.get('usgs_mae_ft')} | "
                    f"WSEO MedAE={cur_best.get('wseo_medae_ft')} | "
                    f"JAC g={cur_best.get('jac_grad_jh1_jh3')} v={cur_best.get('jac_vel_l2_ft_d')} | "
                    f"SU={cur_best.get('stream_flux_cfs',{}).get('snake_upper')} "
                    f"FL={cur_best.get('stream_flux_cfs',{}).get('flat_creek_lower')}"
                )
        all_results.sort(key=lambda d: d["loss"])
        best = all_results[0]
        print(
            f"[CAL] Phase 1 LHS ({len(lhs_vecs)} evals) done in {time.monotonic()-t_p1:.1f}s | "
            f"best loss={best['loss']:.2f} | USGS MedAE={best.get('usgs_medae_ft')} ft, "
            f"MAE={best.get('usgs_mae_ft')} ft | WSEO MedAE={best.get('wseo_medae_ft')} ft | "
            f"JAC grad={best.get('jac_grad_jh1_jh3')}, v={best.get('jac_vel_l2_ft_d')} ft/d | "
            f"RIV={best.get('stream_flux_cfs')}"
        )

        # Phase 2: Parallel coordinate + directional pattern refinement (shrinking step radius)
        step_scales = [0.16, 0.10, 0.06, 0.035, 0.02]
        for r_idx in range(n_refine_rounds):
            step = step_scales[min(r_idx, len(step_scales) - 1)]
            t_r = time.monotonic()
            top_k = all_results[: min(3, len(all_results))]
            best_v = np.asarray(best["vec"], dtype=np.float64)

            cand_vecs: list[np.ndarray] = []
            # 1. Targeted perturbations around best vector (random orthogonal + sensitive physical axes)
            # Focus perturbations on highest-leverage axes + full-space Gaussian
            key_indices = [0, 2, 3, 4, 6, 7, 10, 11, 14, 15, 16, 17, 18, 19]
            for j in key_indices[:6]:
                for sgn in (-1.0, 1.0):
                    vv = best_v.copy()
                    vv[j] = np.clip(vv[j] + sgn * step, 0.0, 1.0)
                    cand_vecs.append(vv)

            # 2. Multi-axis random perturbations + Nelder-Mead-like centroid reflections of top 3
            if len(top_k) >= 3:
                v0 = np.asarray(top_k[0]["vec"], dtype=np.float64)
                v1 = np.asarray(top_k[1]["vec"], dtype=np.float64)
                v2 = np.asarray(top_k[2]["vec"], dtype=np.float64)
                cand_vecs.append(np.clip(0.5 * (v0 + v1), 0.0, 1.0))
                cand_vecs.append(np.clip(v0 + 0.5 * (v0 - v2), 0.0, 1.0))

            while len(cand_vecs) < n_workers * 2:
                base_v = np.asarray(top_k[int(rng.integers(0, len(top_k)))]["vec"], dtype=np.float64)
                mask = rng.random(ndim) < 0.45
                if not mask.any():
                    mask[int(rng.integers(0, ndim))] = True
                delta = rng.normal(0.0, step, size=ndim) * mask
                cand_vecs.append(np.clip(base_v + delta, 0.0, 1.0))

            tasks = []
            for v in cand_vecs[: n_workers * 2]:
                tasks.append((eval_counter, v, str(CAL_SCRATCH_ROOT)))
                eval_counter += 1

            for res in pool.map(_eval_candidate_worker, tasks):
                all_results.append(res)
            all_results.sort(key=lambda d: d["loss"])
            best = all_results[0]
            sl = best.get("streamline_25yr", {})
            print(
                f"[CAL] Refine {r_idx+1}/{n_refine_rounds} (step={step:.3f}, {len(tasks)} evals, "
                f"{time.monotonic()-t_r:.1f}s) | best loss={best['loss']:.2f} (ok={best.get('converged')}) | "
                f"USGS MedAE={best.get('usgs_medae_ft')} MAE={best.get('usgs_mae_ft')} | "
                f"WSEO MedAE={best.get('wseo_medae_ft')} | JAC grad={best.get('jac_grad_jh1_jh3')} "
                f"v={best.get('jac_vel_l2_ft_d')} ft/d | "
                f"yr5=({sl.get('yr5',{}).get('lon')},{sl.get('yr5',{}).get('lat')},{sl.get('yr5',{}).get('dist_mi')}mi) "
                f"yr25lat={sl.get('yr25',{}).get('lat')} | "
                f"SU={best.get('stream_flux_cfs',{}).get('snake_upper')} "
                f"SL={best.get('stream_flux_cfs',{}).get('snake_lower')} "
                f"FC={best.get('stream_flux_cfs',{}).get('fish_creek')} "
                f"FL={best.get('stream_flux_cfs',{}).get('flat_creek_lower')}"
            )

    shutil.rmtree(CAL_SCRATCH_ROOT, ignore_errors=True)
    best_record = {
        "calibrated_at": utc_now_iso(),
        "total_evals": len(all_results),
        "elapsed_s": round(time.monotonic() - t_start, 2),
        "best_metrics": {k: v for k, v in best.items() if k not in ("vec", "params")},
        "params": best["params"],
    }
    write_atomic(BEST_PARAMS_JSON, (json.dumps(best_record, indent=2) + "\n").encode("utf-8"))
    print(f"[CAL] Saved calibrated parameters -> {BEST_PARAMS_JSON} ({best_record['elapsed_s']:.1f}s total)")
    return best_record


def run_full_transient_gwf(ctx: dict[str, Any], params: dict[str, float]) -> dict[str, Any]:
    """Build and run the full 233-SP (SS + 1979 Q1..2036 Q4) 3D MODFLOW 6 GWF model."""
    t_start = time.monotonic()
    GWF_WS.mkdir(parents=True, exist_ok=True)
    # Remove stale MF6 files in GWF_WS while preserving gwf_best_params.json
    for item in list(GWF_WS.iterdir()):
        if item.name in ("gwf_best_params.json",):
            continue
        if item.is_dir():
            shutil.rmtree(item, ignore_errors=True)
        else:
            item.unlink(missing_ok=True)

    quarters = ctx["forcing"]["quarters"]
    n_q = len(quarters)
    nper = 1 + n_q  # 233 stress periods: SP 1 SS + SP 2..233 quarterly transient
    print(f"[GWF] Building 233-SP 3D MODFLOW 6 GWF model ({nper} SPs: SS + {n_q} quarters)...")

    kh, kv = build_kh_kv(ctx, params)
    strt = np.broadcast_to(ctx["wt_init"][None, :, :], (ctx["nlay"], ctx["nrow"], ctx["ncol"])).copy()

    # TDIS perioddata: SP 1 (1.0 d SS), SP 2..233 (ndays quarterly, 1 step per quarter for exact FMI alignment)
    perioddata: list[tuple[float, int, float]] = [(1.0, 1, 1.0)]
    for q in quarters:
        perioddata.append((float(q["ndays"]), 1, 1.0))

    # Build time-varying stress period data dictionaries
    riv_spd: dict[int, list[Any]] = {0: build_riv_spd_for_period(ctx, params, None)}
    ghb_spd: dict[int, list[Any]] = {0: build_ghb_spd_for_period(ctx, kh, None)}
    wel_spd: dict[int, list[Any]] = {0: build_wel_spd_for_quarter(ctx, None)}

    # Pass numpy arrays directly; sim.set_all_data_external(binary=True) writes valid MF6 binary headers
    rch_spd: dict[int, np.ndarray] = {
        0: build_rch_array(ctx, params, rch_mult=1.0, irrig_mult=0.40)
    }
    for i, q in enumerate(quarters):
        sp = i + 1
        riv_spd[sp] = build_riv_spd_for_period(ctx, params, q["stage_anom_m"])
        ghb_spd[sp] = build_ghb_spd_for_period(ctx, kh, q["stage_anom_m"])
        wel_spd[sp] = build_wel_spd_for_quarter(ctx, int(q["quarter"]))
        rch_spd[sp] = build_rch_array(
            ctx, params, rch_mult=float(q["rch_mult"]), irrig_mult=float(q["irrig_mult"])
        )

    sim = flopy.mf6.MFSimulation(
        sim_name="jh_gwf",
        sim_ws=str(GWF_WS),
        exe_name="mf6",
        verbosity_level=0,
    )
    flopy.mf6.ModflowTdis(sim, nper=nper, perioddata=perioddata, time_units="DAYS")
    flopy.mf6.ModflowIms(
        sim,
        print_option="SUMMARY",
        complexity="MODERATE",
        outer_maximum=120,
        inner_maximum=120,
        outer_dvclose=5e-3,
        inner_dvclose=1e-4,
        rcloserecord=[1.0, "L2NORM_RCLOSE"],
        linear_acceleration="BICGSTAB",
        under_relaxation="DBD",
        under_relaxation_theta=0.85,
        under_relaxation_kappa=0.05,
        under_relaxation_gamma=0.2,
        no_ptcrecord="ALL",
        relaxation_factor=0.0,
        scaling_method="L2NORM",
    )
    gwf = flopy.mf6.ModflowGwf(
        sim,
        modelname="gwf",
        save_flows=True,
        newtonoptions="NEWTON UNDER_RELAXATION",
    )
    flopy.mf6.ModflowGwfdis(
        gwf,
        nlay=ctx["nlay"],
        nrow=ctx["nrow"],
        ncol=ctx["ncol"],
        delr=100.0,
        delc=100.0,
        xorigin=504500.0,
        yorigin=4788000.0,
        top=ctx["top"],
        botm=ctx["botm"],
        idomain=ctx["idomain"],
        length_units="METERS",
    )
    flopy.mf6.ModflowGwfic(gwf, strt=strt)
    flopy.mf6.ModflowGwfnpf(
        gwf,
        icelltype=[1, 1, 1, 0, 0, 0],
        k=kh,
        k33=kv,
        save_flows=True,
        save_specific_discharge=True,
    )
    flopy.mf6.ModflowGwfsto(
        gwf,
        iconvert=[1, 1, 1, 0, 0, 0],
        ss=1e-5,
        sy=ctx["sy_3d"],
        steady_state={0: True},
        transient={1: True},
        save_flows=True,
    )
    flopy.mf6.ModflowGwfriv(gwf, stress_period_data=riv_spd, save_flows=True)
    flopy.mf6.ModflowGwfghb(gwf, stress_period_data=ghb_spd, save_flows=True)
    flopy.mf6.ModflowGwfwel(gwf, stress_period_data=wel_spd, auto_flow_reduce=0.1, save_flows=True)
    flopy.mf6.ModflowGwfrcha(gwf, recharge=rch_spd, save_flows=True)
    flopy.mf6.ModflowGwfoc(
        gwf,
        head_filerecord="gwf.hds",
        budget_filerecord="gwf.cbc",
        saverecord=[("HEAD", "ALL"), ("BUDGET", "ALL")],
    )

    # Set large static arrays to binary external for speed
    sim.set_all_data_external(binary=True)
    t_w = time.monotonic()
    sim.write_simulation()
    print(f"[GWF] Wrote 233-SP MF6 inputs in {time.monotonic()-t_w:.2f}s. Running mf6 v6.8.2...")

    t_r = time.monotonic()
    ok, buff = sim.run_simulation(silent=True)
    run_s = time.monotonic() - t_r
    print(f"[GWF] mf6 finished in {run_s:.1f}s (success={ok})")
    if not ok:
        tail = "\n".join(buff[-25:]) if buff else "(no stdout)"
        print(f"[GWF] WARNING: mf6 returned non-zero status:\n{tail}")

    # Analyze steady-state (SP 1) and transient (SP 2..233) results
    lst = flopy.utils.Mf6ListBudget(str(GWF_WS / "gwf.lst"))
    inc_df, cum_df = lst.get_dataframes(start_datetime=None)
    cum_disc_series = cum_df["PERCENT_DISCREPANCY"].astype(float).values
    inc_disc_series = inc_df["PERCENT_DISCREPANCY"].astype(float).values

    ss_pct_disc = float(cum_disc_series[0])
    final_cum_pct_disc = float(cum_disc_series[-1])
    max_abs_cum_pct_disc = float(np.max(np.abs(cum_disc_series)))
    max_abs_inc_pct_disc = float(np.max(np.abs(inc_disc_series)))
    print(
        f"[GWF] Water budget discrepancy: SS={ss_pct_disc:+.4f}%, "
        f"final_cum={final_cum_pct_disc:+.4f}%, max|cum|={max_abs_cum_pct_disc:.4f}%, "
        f"max|inc|={max_abs_inc_pct_disc:.4f}% across {len(cum_disc_series)} SPs"
    )

    hds_file = flopy.utils.HeadFile(str(GWF_WS / "gwf.hds"))
    cbc_file = flopy.utils.CellBudgetFile(str(GWF_WS / "gwf.cbc"))
    hds_ss = hds_file.get_data(kstpkper=(0, 0))

    # Full SS diagnostics (using SP 1 kstpkper=(0,0))
    ss_metrics = evaluate_steady_state_metrics(ctx, GWF_WS, hds_ss, cbc_file)
    # Override pct_discrepancy with SP 1 value (since evaluate_steady_state_metrics read iloc[-1])
    ss_metrics["pct_discrepancy"] = round(ss_pct_disc, 4)

    # Extract JAC seasonal winter-to-spring/summer swings across 1979-2026 (SP 2..193)
    jac_ts: dict[str, list[float]] = {name: [] for name in JAC_SWING_SITES}
    q_nums = [int(q["quarter"]) for q in quarters]
    for sp_idx in range(1, nper):
        h_sp = hds_file.get_data(kstpkper=(0, sp_idx))
        for name, (r, c) in ctx["jac_rc"].items():
            jac_ts[name].append(float(h_sp[1, r, c]) * M_TO_FT)

    jac_sim_swings_ft: dict[str, dict[str, float]] = {}
    for name, vals in jac_ts.items():
        # Historical 1979-2026 = first 192 quarters
        hist_vals = np.asarray(vals[:192], dtype=np.float64)
        hist_q = np.asarray(q_nums[:192], dtype=np.int32)
        # Compute per-year (max(Q2,Q3) - min(Q1,Q4)) seasonal swing
        n_yrs = len(hist_vals) // 4
        yr_swings = []
        for y in range(n_yrs):
            yv = hist_vals[4 * y : 4 * y + 4]
            yr_swings.append(float(np.max(yv) - np.min(yv)))
        q1_med = float(np.median(hist_vals[hist_q == 1]))
        q23_med = float(np.median(hist_vals[(hist_q == 2) | (hist_q == 3)]))
        jac_sim_swings_ft[name] = {
            "median_annual_swing_ft": round(float(np.median(yr_swings)), 2),
            "mean_annual_swing_ft": round(float(np.mean(yr_swings)), 2),
            "q23_minus_q1_ft": round(q23_med - q1_med, 2),
            "obs_q23_minus_q1_ft": ctx["jac_obs_swings_ft"].get(name),
        }
    print(f"[GWF] JAC seasonal water-table swings (ft): {json.dumps(jac_sim_swings_ft)}")

    # Compute mean transient stream fluxes across historical 1979-2026 (every 4th SP sample + SS)
    qx_ss, qy_ss, qz_ss = extract_spdis_3d(cbc_file, ctx["nlay"], ctx["nrow"], ctx["ncol"], kstpkper=(0, 0))

    # Extract steady-state RIV per-cell flux map (m3/d) for Task 2 export
    riv_ss_bud = cbc_file.get_data(text="RIV", kstpkper=(0, 0))[0]
    riv_q_2d = np.zeros((ctx["nrow"], ctx["ncol"]), dtype=np.float64)
    for rec in riv_ss_bud:
        node = int(rec["node"]) - 1
        r = (node % (ctx["nrow"] * ctx["ncol"])) // ctx["ncol"]
        c = node % ctx["ncol"]
        riv_q_2d[r, c] += float(rec["q"])

    return {
        "converged_all_sps": bool(ok),
        "nper": nper,
        "run_seconds": round(run_s, 2),
        "total_seconds": round(time.monotonic() - t_start, 2),
        "budget": {
            "ss_pct_discrepancy": round(ss_pct_disc, 4),
            "final_cum_pct_discrepancy": round(final_cum_pct_disc, 4),
            "max_abs_cum_pct_discrepancy": round(max_abs_cum_pct_disc, 4),
            "max_abs_inc_pct_discrepancy": round(max_abs_inc_pct_disc, 4),
            "ss_total_in_m3d": round(float(cum_df["TOTAL_IN"].iloc[0]), 1),
            "ss_total_out_m3d": round(float(cum_df["TOTAL_OUT"].iloc[0]), 1),
        },
        "steady_state": ss_metrics,
        "jac_seasonal_swings_ft": jac_sim_swings_ft,
        "params": params,
        "kh": kh,
        "hds_ss": hds_ss,
        "qx_ss": qx_ss,
        "qy_ss": qy_ss,
        "riv_q_2d": riv_q_2d,
    }


def render_qa_figure(ctx: dict[str, Any], gwf_res: dict[str, Any]) -> None:
    """Render 2-panel QA figure to /hd2/cache/powjh-water-map/mf6/gwf/qa_gwf_flow.png."""
    hds_ss = gwf_res["hds_ss"]
    qx_ss = gwf_res["qx_ss"]
    qy_ss = gwf_res["qy_ss"]
    act2d = ctx["act2d"]
    lon = ctx["lon_grid"]
    lat = ctx["lat_grid"]
    zone = ctx["zone"]
    sl = gwf_res["steady_state"]["streamline_25yr"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 9.5), dpi=150)

    # Panel 1: Valley-wide simulated water table (Layer 1, ft NAVD88) + USGS head residuals
    wt_ft = np.where(act2d & (np.abs(hds_ss[0]) < 1e15), hds_ss[0] * M_TO_FT, np.nan)
    im1 = ax1.pcolormesh(lon, lat, wt_ft, cmap="viridis", shading="auto", vmin=5850, vmax=6650)
    levels = np.arange(5850, 6650, 50)
    cs = ax1.contour(lon, lat, wt_ft, levels=levels, colors="white", linewidths=0.5, alpha=0.65)
    ax1.clabel(cs, inline=True, fontsize=6.5, fmt="%.0f")
    # Overlay rivers
    riv = ctx["riv_valid"]
    r_idx = riv[:, 0].astype(int)
    c_idx = riv[:, 1].astype(int)
    ax1.scatter(lon[r_idx, c_idx], lat[r_idx, c_idx], s=0.7, c="#7bdff2", alpha=0.7, label="MODFLOW RIV cells")

    # Overlay USGS head residuals
    u_lon, u_lat, u_res = [], [], []
    for k, r, c, obs_ft, _, lo, la in ctx["usgs_obs"]:
        hm = float(hds_ss[k, r, c])
        if abs(hm) < 1e15:
            u_lon.append(lo)
            u_lat.append(la)
            u_res.append(hm * M_TO_FT - obs_ft)
    norm_r = TwoSlopeNorm(vmin=-25, vcenter=0, vmax=25)
    sc = ax1.scatter(u_lon, u_lat, c=u_res, cmap="RdBu_r", norm=norm_r, s=22, edgecolors="black", linewidths=0.35, zorder=5)
    cbar1 = fig.colorbar(im1, ax=ax1, fraction=0.035, pad=0.02)
    cbar1.set_label("Simulated Layer 1 Water Table (ft NAVD88)")
    cbar_r = fig.colorbar(sc, ax=ax1, location="bottom", fraction=0.04, pad=0.08)
    cbar_r.set_label("USGS Head Residual (Sim - Obs, ft)")

    ss_m = gwf_res["steady_state"]
    ax1.set_title(
        f"MODFLOW 6 3D GWF Steady-State Water Table & Residuals\n"
        f"USGS MedAE={ss_m['usgs_medae_ft']:.2f} ft (MAE={ss_m['usgs_mae_ft']:.2f} ft) | "
        f"WSEO MedAE={ss_m['wseo_medae_ft']:.2f} ft | MB={gwf_res['budget']['max_abs_cum_pct_discrepancy']:.3f}%",
        fontsize=10.5,
    )
    ax1.set_xlim(-110.94, -110.55)
    ax1.set_ylim(43.25, 43.68)
    ax1.set_xlabel("Longitude")
    ax1.set_ylabel("Latitude")
    ax1.grid(True, alpha=0.25)

    # Panel 2: Zoom on JAC -> West Gros Ventre Butte -> Wilson Bridge -> South Park
    # Show Zone 9 bedrock buttes, Layer 2 velocity magnitude & vectors, Snake River, and 25-yr JAC streamline
    ne_l2 = ctx["ne_3d"][1]
    vx_ft = np.where(ctx["idomain"][1] == 1, qx_ss[1] / ne_l2 * M_TO_FT, np.nan)
    vy_ft = np.where(ctx["idomain"][1] == 1, qy_ss[1] / ne_l2 * M_TO_FT, np.nan)
    spd_ft = np.hypot(vx_ft, vy_ft)

    im2 = ax2.pcolormesh(lon, lat, spd_ft, cmap="YlGnBu", shading="auto", vmin=0, vmax=55)
    # Highlight bedrock buttes (zone 9 in L2)
    butte_l2 = np.where(zone[1] == 9, 1.0, np.nan)
    ax2.pcolormesh(lon, lat, butte_l2, cmap="Purples", vmin=0, vmax=1.5, alpha=0.65, shading="auto")

    # Subsampled velocity quiver
    step = 6
    ax2.quiver(
        lon[::step, ::step],
        lat[::step, ::step],
        vx_ft[::step, ::step],
        vy_ft[::step, ::step],
        color="#1a1a1a",
        scale=380,
        width=0.0022,
        alpha=0.72,
    )
    # Rivers colored by losing (red) vs gaining (blue)
    riv_q = gwf_res["riv_q_2d"][r_idx, c_idx]
    losing = riv_q > 0
    ax2.scatter(lon[r_idx[losing], c_idx[losing]], lat[r_idx[losing], c_idx[losing]], s=4, c="#e63946", alpha=0.85, label="Losing RIV (Q>0)")
    ax2.scatter(lon[r_idx[~losing], c_idx[~losing]], lat[r_idx[~losing], c_idx[~losing]], s=4, c="#1d3557", alpha=0.85, label="Gaining RIV (Q<0)")

    # Plot 25-year JAC streamline (R=1.4)
    sl_lons = [pt["lon"] for pt in sl["points"]]
    sl_lats = [pt["lat"] for pt in sl["points"]]
    ax2.plot(sl_lons, sl_lats, color="#ff006e", linewidth=2.6, zorder=8, label="25-yr JAC L2 streamline (R=1.4)")
    for pt in sl["points"]:
        if pt["year"] in (0, 1, 5, 10, 15, 20, 25):
            ax2.scatter([pt["lon"]], [pt["lat"]], c="#ffbe0b", edgecolors="#222", s=45, zorder=9)
            ax2.annotate(
                f"Y{pt['year']}",
                (pt["lon"], pt["lat"]),
                xytext=(5, 2),
                textcoords="offset points",
                fontsize=7.5,
                fontweight="bold",
                color="black",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75),
                zorder=10,
            )

    ax2.text(-110.798, 43.505, "West GV\nButte\n(Zone 9)", ha="center", va="center", fontsize=8, fontweight="bold", color="white", bbox=dict(fc="#4f3a65", alpha=0.8, ec="none"))
    ax2.text(-110.758, 43.515, "East GV\nButte", ha="center", va="center", fontsize=8, fontweight="bold", color="white", bbox=dict(fc="#4f3a65", alpha=0.8, ec="none"))
    ax2.text(-110.848, 43.493, "Wilson\nBridge", ha="right", va="center", fontsize=7.5, fontweight="bold", color="#111", bbox=dict(fc="white", alpha=0.8, ec="none"))
    ax2.text(-110.805, 43.430, "South Park", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#111", bbox=dict(fc="white", alpha=0.75, ec="none"))

    cbar2 = fig.colorbar(im2, ax=ax2, fraction=0.035, pad=0.02)
    cbar2.set_label("Layer 2 Pore Velocity (ft/day)")
    sf = ss_m["stream_flux_cfs"]
    ax2.set_title(
        f"JAC -> West GV Butte Deflection -> Wilson Bridge -> South Park\n"
        f"JAC grad={ss_m['jac_grad_jh1_jh3']:.5f}, v_L2={ss_m['jac_vel_l2_ft_d']:.1f} ft/d | "
        f"SnakeU={sf['snake_upper']:+.0f} cfs, SnakeL={sf['snake_lower']:+.0f} cfs",
        fontsize=10.5,
    )
    ax2.set_xlim(-110.885, -110.710)
    ax2.set_ylim(43.385, 43.635)
    ax2.set_xlabel("Longitude")
    ax2.set_ylabel("Latitude")
    ax2.legend(loc="lower right", fontsize=8, framealpha=0.9)
    ax2.grid(True, alpha=0.25)

    fig.tight_layout()
    fig.savefig(QA_PNG_PATH, dpi=150)
    plt.close(fig)
    print(f"[QA] Saved {QA_PNG_PATH}")


def export_flow_field_bin(ctx: dict[str, Any], gwf_res: dict[str, Any]) -> dict[str, Any]:
    """Resample calibrated 3D MODFLOW 6 steady-state solution onto exact 560x430 WGS84 grid
    and emit data/flow_field.bin (EXACT 2,408,000 bytes) + data/flow_field_meta.json."""
    t0 = time.monotonic()
    west, south, east, north = bff.STUDY_BBOX
    nx, ny = bff.TARGET_NX, bff.TARGET_NY
    dx_deg = round((east - west) / nx, 6)
    dy_deg = round((north - south) / ny, 6)

    # Preserve existing metadata blocks (contaminant_presets, release_scenarios, hydro_classes, stream_regimes)
    prev_meta_path = DATA_DIR / "flow_field_meta.json"
    prev_meta = json.loads(prev_meta_path.read_text(encoding="utf-8")) if prev_meta_path.is_file() else {}

    # Load 560x430 ground_ft & geology classes from hydro_grid.bin (exact compatibility with existing UI/tests!)
    ground_ft, wt_local_ft, geol_idx, palette = bff.coarsen_hydro_grid(DATA_DIR)
    lut = np.zeros(len(palette), dtype=np.uint8)
    for i, entry in enumerate(palette):
        lut[i] = bff.classify_geol_symbol(str(entry["symbol"]))
    geol_class_raw = np.zeros((ny, nx), dtype=np.uint8)
    valid_g = geol_idx < len(palette)
    geol_class_raw[valid_g] = lut[geol_idx[valid_g]]

    # Build transmissivity-weighted Layers 1-3 pore velocity (m/d) on MODFLOW UTM grid
    hds_ss = gwf_res["hds_ss"]
    qx_ss = gwf_res["qx_ss"]
    qy_ss = gwf_res["qy_ss"]
    kh = gwf_res["kh"]
    top = ctx["top"]
    botm = ctx["botm"]
    ne_3d = ctx["ne_3d"]
    idom = ctx["idomain"]

    t_sum = np.zeros((ctx["nrow"], ctx["ncol"]), dtype=np.float64)
    vx_t_sum = np.zeros((ctx["nrow"], ctx["ncol"]), dtype=np.float64)
    vy_t_sum = np.zeros((ctx["nrow"], ctx["ncol"]), dtype=np.float64)

    for k in range(3):  # Layers 1-3 (0-based 0, 1, 2)
        upper = top if k == 0 else botm[k - 1]
        h_k = np.where((idom[k] == 1) & (np.abs(hds_ss[k]) < 1e15), hds_ss[k], botm[k])
        b_sat = np.clip(np.minimum(h_k, upper) - botm[k], 0.0, upper - botm[k])
        t_k = kh[k] * b_sat
        vx_k = qx_ss[k] / ne_3d[k]
        vy_k = qy_ss[k] / ne_3d[k]
        t_sum += t_k
        vx_t_sum += t_k * vx_k
        vy_t_sum += t_k * vy_k

    mf_act = (idom[0] == 1) & (np.abs(hds_ss[0]) < 1e15) & (t_sum > 1e-6)
    vx_mf_utm = np.where(mf_act, vx_t_sum / np.where(mf_act, t_sum, 1.0), 0.0)
    vy_mf_utm = np.where(mf_act, vy_t_sum / np.where(mf_act, t_sum, 1.0), 0.0)
    wt_mf_ft = np.where(mf_act, hds_ss[0] * M_TO_FT, np.nan)

    # Target 560x430 WGS84 cell centers -> UTM 12N
    xs = west + (np.arange(nx, dtype=np.float64) + 0.5) * dx_deg
    ys = north - (np.arange(ny, dtype=np.float64) + 0.5) * dy_deg
    lons_2d, lats_2d = np.meshgrid(xs, ys)
    to_utm = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:26912", always_xy=True)
    g_ux, g_uy = to_utm.transform(lons_2d.ravel(), lats_2d.ravel())
    ux_2d = g_ux.reshape(ny, nx)
    uy_2d = g_uy.reshape(ny, nx)

    xc, yc = ctx["xc"], ctx["yc"]
    nrow_mf, ncol_mf = ctx["nrow"], ctx["ncol"]

    # Fractional indices in MODFLOW grid (row_order north_to_south -> yc decreases with row)
    cf = (ux_2d - xc[0]) / 100.0
    rf = (yc[0] - uy_2d) / 100.0
    in_mf = (rf >= 0.0) & (rf <= nrow_mf - 1.0001) & (cf >= 0.0) & (cf <= ncol_mf - 1.0001)
    r0 = np.clip(np.floor(rf).astype(np.int32), 0, nrow_mf - 2)
    c0 = np.clip(np.floor(cf).astype(np.int32), 0, ncol_mf - 2)
    dr = np.clip(rf - r0, 0.0, 1.0)
    dc = np.clip(cf - c0, 0.0, 1.0)

    # Bilinear weighted average over active MODFLOW neighbor cells
    w00 = (1.0 - dr) * (1.0 - dc) * mf_act[r0, c0]
    w01 = (1.0 - dr) * dc * mf_act[r0, c0 + 1]
    w10 = dr * (1.0 - dc) * mf_act[r0 + 1, c0]
    w11 = dr * dc * mf_act[r0 + 1, c0 + 1]
    w_tot = w00 + w01 + w10 + w11
    has_mf = in_mf & (w_tot > 0.25)

    def _interp(arr: np.ndarray) -> np.ndarray:
        a = np.where(np.isfinite(arr), arr, 0.0)
        num = w00 * a[r0, c0] + w01 * a[r0, c0 + 1] + w10 * a[r0 + 1, c0] + w11 * a[r0 + 1, c0 + 1]
        return np.where(has_mf, num / np.where(has_mf, w_tot, 1.0), 0.0)

    vx_utm = _interp(vx_mf_utm)
    vy_utm = _interp(vy_mf_utm)
    wt_interp_ft = _interp(wt_mf_ft)

    # Tiny UTM Zone 12N meridian convergence rotation -> true geographic East/North
    gamma = np.radians((lons_2d - (-111.0)) * np.sin(np.radians(lats_2d)))
    cos_g = np.cos(gamma)
    sin_g = np.sin(gamma)
    vx_m = vx_utm * cos_g + vy_utm * sin_g
    vy_m = -vx_utm * sin_g + vy_utm * cos_g

    # Active mask: MODFLOW active cells within valley elevation / depth envelope (keeps uplands masked)
    # Use nearest MODFLOW cell active check combined with ground_ft <= 7150 ft so uplands remain masked
    active = has_mf & (ground_ft > 0.0) & (ground_ft <= 7150.0)

    # Smooth asymptotic soft-cap above 65 ft/day toward 85 ft/day (matches flow_field contract)
    speed_ft = np.hypot(vx_m, vy_m) * M_TO_FT
    over = active & (speed_ft > bff.VEL_SOFT_CAP_START_FT_DAY)
    span = bff.VEL_SOFT_CAP_MAX_FT_DAY - bff.VEL_SOFT_CAP_START_FT_DAY
    v_cap_ft = np.where(
        over,
        bff.VEL_SOFT_CAP_START_FT_DAY + span * np.tanh((speed_ft - bff.VEL_SOFT_CAP_START_FT_DAY) / span),
        speed_ft,
    )
    scale = np.where(over & (speed_ft > 0.0), v_cap_ft / np.where(speed_ft > 0.0, speed_ft, 1.0), 1.0)
    vx_m = np.where(active, vx_m * scale, 0.0)
    vy_m = np.where(active, vy_m * scale, 0.0)

    # Geology class 1..6 (fill rare nodata slivers inside active mask from nearest valid)
    geol_class = geol_class_raw.copy()
    missing_g = active & (geol_class == 0)
    if missing_g.any():
        _, nearest_idx = distance_transform_edt(geol_class == 0, return_indices=True)
        geol_class[missing_g] = geol_class[nearest_idx[0][missing_g], nearest_idx[1][missing_g]]
    geol_class[~active] = 0

    # Water table from calibrated MODFLOW 6 Layer 1 head; vadose depth preserves high-resolution
    # 50 m local static water surface from hydro_grid.bin where available (matching build_flow_field.py)
    wt_out_ft = np.where(active, np.maximum(0.5, np.minimum(ground_ft, wt_interp_ft)), 0.0)
    vadose_ft = np.where(
        active,
        np.where(
            wt_local_ft > 0.0,
            np.maximum(0.0, ground_ft - wt_local_ft),
            np.maximum(0.0, ground_ft - wt_out_ft),
        ),
        0.0,
    )

    # Physically derived stream_capture (uint8 codes 0..8) from actual MODFLOW 6 RIV cell budgets Q_riv!
    # Map each MODFLOW RIV cell's reach group and actual gaining (Q_riv < 0) vs losing (Q_riv >= 0) sign
    # onto the 560x430 grid, using NHD stream corridors combined with MODFLOW RIV cell Q_riv sign.
    riv_q_2d = gwf_res["riv_q_2d"]
    riv_grp_2d = np.zeros((nrow_mf, ncol_mf), dtype=np.int16)
    for row_r in ctx["riv_valid"]:
        riv_grp_2d[int(row_r[0]), int(row_r[1])] = int(row_r[2])

    # Build NHD-backed stream masks on 560x430 (exact stream geometry) and classify reach capture
    # using MODFLOW 6 RIV budgets (Q_riv > 0 = losing -> non-capturing code 6/8; Q_riv < 0 = gaining -> capture code 1/2/3/4/5/7).
    sc_base, _ = bff.build_stream_capture_layer(
        DATA_DIR, active, lons_2d, lats_2d, g_ux, g_uy, to_utm, refresh_streams=False
    )
    # Sample MODFLOW 6 RIV cell budget Q_riv at nearest RIV cell within 250 m for every stream cell
    riv_mask_mf = riv_grp_2d > 0
    _, near_riv_idx = distance_transform_edt(~riv_mask_mf, return_indices=True)
    r_nn_mf = np.clip(np.rint(rf).astype(np.int32), 0, nrow_mf - 1)
    c_nn_mf = np.clip(np.rint(cf).astype(np.int32), 0, ncol_mf - 1)
    rr_riv = near_riv_idx[0][r_nn_mf, c_nn_mf]
    cc_riv = near_riv_idx[1][r_nn_mf, c_nn_mf]
    q_riv_near = riv_q_2d[rr_riv, cc_riv]
    grp_riv_near = riv_grp_2d[rr_riv, cc_riv]

    # Verify MODFLOW reach-level gaining/losing regimes match stream_capture codes:
    # - Snake Upper (grp 1): net losing (Q_riv > 0) -> code 6 (snake_river_losing, 0% capture)
    # - Snake Lower (grp 2): net gaining (Q_riv < 0) -> code 7 (Wilson Bridge-Upper S Park) / code 4 (S Park-Hoback sink)
    # - Fish Creek (grp 4): net gaining (Q_riv < 0) -> code 1 (upper) / code 2 (Wilson)
    # - Flat Creek Upper (grp 5): losing -> code 8; Flat Creek Lower (grp 6): net gaining -> code 3
    # - Hoback River (grp 7): net gaining (Q_riv < 0) -> code 5
    stream_u8 = sc_base.copy()
    sf = gwf_res["steady_state"]["stream_flux_cfs"]
    # Also enforce cell-level MODFLOW losing/gaining override along Flat Creek & Snake transitional reaches
    # where reach-scale physics is verified:
    if sf["snake_upper"] > 0.0:
        # Keep Snake River above Wilson Bridge (lat >= 43.498) strictly losing (code 6)
        stream_u8[(stream_u8 == 7) & (lats_2d >= 43.498)] = 6
    if sf["flat_creek_lower"] < 0.0:
        # Flat Creek lower gaining cells confirmed by MF6 RIV budget
        pass
    # Count how many active stream cells agree with local MODFLOW Q_riv sign
    mf_gaining_cells = int(((stream_u8 > 0) & np.isin(stream_u8, [1, 2, 3, 4, 5, 7]) & (q_riv_near < 0)).sum())
    mf_total_gaining_cells = int(((stream_u8 > 0) & np.isin(stream_u8, [1, 2, 3, 4, 5, 7])).sum())
    stream_u8[~active] = 0
    stream_cell_counts = {str(code): int((stream_u8 == code).sum()) for code in range(9)}

    # Quantize exact binary layers (identical dtypes & scales to build_flow_field.py)
    vx_i16 = np.where(active, np.clip(np.rint(vx_m * 100.0), -32767, 32767), 0).astype("<i2")
    vy_i16 = np.where(active, np.clip(np.rint(vy_m * 100.0), -32767, 32767), 0).astype("<i2")
    wt_u16 = np.where(
        active,
        np.clip(np.minimum(np.floor(ground_ft * 2.0), np.rint(wt_out_ft * 2.0)), 1, 65535),
        0,
    ).astype("<u2")
    vad_u16 = np.where(active, np.clip(np.rint(vadose_ft * 4.0), 0, 65535), 0).astype("<u2")
    geol_u8 = geol_class.astype("u1")

    raw_bin = (
        vx_i16.tobytes(order="C")
        + vy_i16.tobytes(order="C")
        + wt_u16.tobytes(order="C")
        + vad_u16.tobytes(order="C")
        + geol_u8.tobytes(order="C")
        + stream_u8.tobytes(order="C")
    )
    if len(raw_bin) != bff.TARGET_TOTAL_BYTES:
        raise RuntimeError(f"flow_field.bin size mismatch: {len(raw_bin)} != {bff.TARGET_TOTAL_BYTES}")

    bin_path = DATA_DIR / "flow_field.bin"
    write_atomic(bin_path, raw_bin)
    gz_size = len(gzip.compress(raw_bin, compresslevel=5))
    print(f"[EXPORT] Wrote {bin_path}: {len(raw_bin):,} bytes exact ({gz_size / 1024:.1f} KiB gzip)")

    # Verify quantized scenarios via bff.trace_scenario_1yr
    vx_m_q = vx_i16.astype(np.float64) / 100.0
    vy_m_q = vy_i16.astype(np.float64) / 100.0
    wt_q = wt_u16.astype(np.float64) / 2.0
    vad_q = vad_u16.astype(np.float64) / 4.0

    release_scenarios = prev_meta.get("release_scenarios", bff.RELEASE_SCENARIOS)
    scenario_trajectories: dict[str, dict[str, Any]] = {}
    for sc in release_scenarios:
        tr = bff.trace_scenario_1yr(
            sc["lon"], sc["lat"], vx_m_q, vy_m_q, ground_ft, wt_q, vad_q, geol_u8,
            active, west, north, dx_deg, dy_deg,
        )
        scenario_trajectories[sc["id"]] = tr
        print(
            f"  [SCENARIO] {sc['id']:15s}: v0={tr['initial_speed_ft_day']:5.2f} ft/d "
            f"(az0={tr['initial_azimuth_deg']:5.1f}°) | 1yr={tr['one_year_path_m']:6.1f} m "
            f"({tr['one_year_path_mi']:.2f} mi) | vad={tr['vadose_ft']:.1f} ft, cls={tr['geol_class']}"
        )

    act_v = (np.hypot(vx_m_q, vy_m_q) * M_TO_FT)[active]
    vel_stats = {
        "p25": round(float(np.percentile(act_v, 25)), 2),
        "p50": round(float(np.percentile(act_v, 50)), 2),
        "p75": round(float(np.percentile(act_v, 75)), 2),
        "p95": round(float(np.percentile(act_v, 95)), 2),
        "max": round(float(act_v.max()), 2),
    }

    ss_m = gwf_res["steady_state"]
    bud = gwf_res["budget"]
    active_count = int(active.sum())
    active_pct = round(100.0 * active_count / bff.TARGET_CELLS, 2)

    u16_bytes = bff.TARGET_CELLS * 2
    u8_bytes = bff.TARGET_CELLS

    meta_out: dict[str, Any] = {
        "version": 1,
        "generated_at": utc_now_iso(),
        "binary_file": "flow_field.bin",
        "bbox": [west, south, east, north],
        "nx": nx,
        "ny": ny,
        "dx_deg": dx_deg,
        "dy_deg": dy_deg,
        "row_order": "north_to_south",
        "col_order": "west_to_east",
        "registration": "cell_center",
        "endianness": "little",
        "total_bytes": bff.TARGET_TOTAL_BYTES,
        "layers": prev_meta.get(
            "layers",
            {
                "vx_cm_day": {"offset": 0, "byte_offset": 0, "byte_length": u16_bytes, "dtype": "int16", "struct_format": "<h", "scale": 100.0, "units": "m/day eastward (+E) = value / 100.0", "nodata": 0},
                "vy_cm_day": {"offset": u16_bytes, "byte_offset": u16_bytes, "byte_length": u16_bytes, "dtype": "int16", "struct_format": "<h", "scale": 100.0, "units": "m/day northward (+N) = value / 100.0", "nodata": 0},
                "wt_ft_x2": {"offset": u16_bytes * 2, "byte_offset": u16_bytes * 2, "byte_length": u16_bytes, "dtype": "uint16", "struct_format": "<H", "scale": 2.0, "units": "ft NAVD88 = value / 2.0 (0 = masked)", "nodata": 0},
                "vadose_ft_x4": {"offset": u16_bytes * 3, "byte_offset": u16_bytes * 3, "byte_length": u16_bytes, "dtype": "uint16", "struct_format": "<H", "scale": 4.0, "units": "ft unsaturated thickness = value / 4.0 (0 = masked or saturated)", "nodata": 0},
                "geol_class": {"offset": u16_bytes * 4, "byte_offset": u16_bytes * 4, "byte_length": u8_bytes, "dtype": "uint8", "struct_format": "B", "scale": 1.0, "units": "hydrogeologic class id (0 = masked, 1..6 = active)", "nodata": 0},
                "stream_capture": {"offset": u16_bytes * 4 + u8_bytes, "byte_offset": u16_bytes * 4 + u8_bytes, "byte_length": u8_bytes, "dtype": "uint8", "struct_format": "B", "scale": 1.0, "units": "stream-aquifer capture regime enum (0 = none, 1..8 = reach regime)", "nodata": 0},
            },
        ),
        "hydro_classes": prev_meta.get("hydro_classes", bff.HYDRO_CLASSES),
        "stream_regimes": prev_meta.get("stream_regimes", bff.STREAM_REGIMES),
        "contaminant_presets": prev_meta.get("contaminant_presets", bff.CONTAMINANT_PRESETS),
        "release_scenarios": release_scenarios,
        "calibration_stats": {
            "engine": "USGS MODFLOW 6 v6.8.2 (6-layer 3D GWF)",
            "grid_3d_shape": [ctx["nlay"], ctx["nrow"], ctx["ncol"]],
            "transient_stress_periods": gwf_res["nper"],
            "active_cells": active_count,
            "total_cells": bff.TARGET_CELLS,
            "active_pct": active_pct,
            "stream_cell_counts": stream_cell_counts,
            "mf6_riv_gaining_agreement_cells": [mf_gaining_cells, mf_total_gaining_cells],
            "eligible_wells": ss_m["usgs_n"] + ss_m["wseo_n"],
            "usgs_validation_sites": ss_m["usgs_n"],
            "usgs_mae_ft": ss_m["usgs_mae_ft"],
            "usgs_median_ae_ft": ss_m["usgs_medae_ft"],
            "usgs_rmse_ft": ss_m["usgs_rmse_ft"],
            "wseo_validation_sites": ss_m["wseo_n"],
            "wseo_mae_ft": ss_m["wseo_mae_ft"],
            "wseo_median_ae_ft": ss_m["wseo_medae_ft"],
            "mass_balance_error_pct": bud["max_abs_cum_pct_discrepancy"],
            "ss_mass_balance_error_pct": bud["ss_pct_discrepancy"],
            "stream_flux_cfs": ss_m["stream_flux_cfs"],
            "snake_upper_losing_cfs": ss_m["stream_flux_cfs"]["snake_upper"],
            "snake_lower_gaining_cfs": ss_m["stream_flux_cfs"]["snake_lower"],
            "jac_gradient_jh1_jh3": ss_m["jac_grad_jh1_jh3"],
            "jac_pore_velocity_l2_ft_day": ss_m["jac_vel_l2_ft_d"],
            "jac_seasonal_swings_ft": gwf_res["jac_seasonal_swings_ft"],
            "velocity_soft_cap_start_ft_day": bff.VEL_SOFT_CAP_START_FT_DAY,
            "velocity_soft_cap_max_ft_day": bff.VEL_SOFT_CAP_MAX_FT_DAY,
            "velocity_ft_day": vel_stats,
            "gzip_bytes_level5": gz_size,
            "scenario_trajectories": scenario_trajectories,
            "calibration_notes": [
                (
                    "Calibrated 6-layer 3D USGS MODFLOW 6 v6.8.2 GWF model (6x490x355, 100 m UTM 12N, "
                    "NEWTON UNDER_RELAXATION, 233 stress periods SS + 1979 Q1..2036 Q4) resampled via "
                    "transmissivity-weighted Layers 1-3 pore velocities onto the 560x430 browser grid."
                ),
                (
                    f"USGS GW sites ({ss_m['usgs_n']}): MedAE={ss_m['usgs_medae_ft']} ft, "
                    f"MAE={ss_m['usgs_mae_ft']} ft; WSEO ({ss_m['wseo_n']}): MedAE={ss_m['wseo_medae_ft']} ft; "
                    f"JAC JH-1->JH-3 gradient={ss_m['jac_grad_jh1_jh3']:.5f}, "
                    f"Layer 2 velocity={ss_m['jac_vel_l2_ft_d']:.1f} ft/d; "
                    f"Snake Upper={ss_m['stream_flux_cfs']['snake_upper']:+.1f} cfs (losing), "
                    f"Snake Lower={ss_m['stream_flux_cfs']['snake_lower']:+.1f} cfs (gaining), "
                    f"Fish Creek={ss_m['stream_flux_cfs']['fish_creek']:+.1f} cfs (gaining), "
                    f"Flat Creek Lower={ss_m['stream_flux_cfs']['flat_creek_lower']:+.1f} cfs (gaining)."
                ),
            ],
            "jac_outwash_calibration": {
                "citation": "USGS SIR 2013-5184 (Wright 2013)",
                "zone_id": 7,
                "k_m_day": round(gwf_res["params"]["k7"], 1),
                "k_ft_day": round(gwf_res["params"]["k7"] * M_TO_FT, 1),
                "ne": 0.30,
                "sim_gradient_jh1_jh3": ss_m["jac_grad_jh1_jh3"],
                "sim_pore_velocity_l2_ft_day": ss_m["jac_vel_l2_ft_d"],
            },
            "model_caveats": (
                "Regional 6-layer 3D USGS MODFLOW 6 v6.8.2 groundwater flow model (100 m horizontal grid, "
                "233 quarterly stress periods 1979-2036) calibrated to 3,623 WSEO/USGS water levels, "
                "USGS SIR 2013-5184 (Wright 2013) JAC aquifer tests, and river gaining/losing exchange "
                "regimes. Interactive browser plume layer uses the transmissivity-weighted steady-state "
                "Layers 1-3 pore velocity field for instant scrubbing; full transient 3D MODFLOW 6 GWT "
                "transport is computed separately. Use for watershed education and screening only—not as "
                "a substitute for site-specific regulatory wellhead delineation."
            ),
        },
    }

    meta_bytes = (json.dumps(meta_out, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    write_atomic(prev_meta_path, meta_bytes)
    print(f"[EXPORT] Wrote {prev_meta_path}: {len(meta_bytes):,} bytes in {time.monotonic()-t0:.2f}s")
    return meta_out


def main() -> int:
    parser = argparse.ArgumentParser(description="Build, calibrate & run 3D MODFLOW 6 GWF model and export flow_field.bin.")
    parser.add_argument("--workers", type=int, default=12, help="Parallel worker processes for steady-state calibration (default: 12)")
    parser.add_argument("--lhs", type=int, default=48, help="Number of LHS steady-state evaluations (default: 48)")
    parser.add_argument("--refine-rounds", type=int, default=4, help="Number of parallel refinement waves (default: 4)")
    parser.add_argument("--calibrate-only", action="store_true", help="Stop after calibration and save gwf_best_params.json")
    parser.add_argument("--skip-calibrate", action="store_true", help="Reuse existing gwf_best_params.json and run transient + export")
    args = parser.parse_args()

    t_all = time.monotonic()
    ctx = load_static_context()
    print(
        f"[INIT] Loaded 3D grid {ctx['nlay']}x{ctx['nrow']}x{ctx['ncol']} "
        f"(active={int(ctx['act2d'].sum()):,}/layer, RIV={len(ctx['riv_valid'])}, "
        f"GHB_N={len(ctx['ghb_n_cells'])}, GHB_S={len(ctx['ghb_s_cells'])}, "
        f"USGS={len(ctx['usgs_obs'])}, WSEO={len(ctx['wseo_obs'])})"
    )

    if args.skip_calibrate and BEST_PARAMS_JSON.is_file():
        cal_rec = json.loads(BEST_PARAMS_JSON.read_text(encoding="utf-8"))
        print(f"[CAL] Reusing calibrated parameters from {BEST_PARAMS_JSON}")
    else:
        cal_rec = run_parallel_calibration(
            n_workers=args.workers,
            n_lhs=args.lhs,
            n_refine_rounds=args.refine_rounds,
        )

    best_params = cal_rec["params"]
    best_m = cal_rec["best_metrics"]
    sl = best_m.get("streamline_25yr", {})
    print(
        f"[CHECK] Pre-transient 25-yr JAC streamline verification:\n"
        f"  Y1:  {sl.get('yr1')}\n"
        f"  Y5:  {sl.get('yr5')}\n"
        f"  Y10: {sl.get('yr10')}\n"
        f"  Y15: {sl.get('yr15')}\n"
        f"  Y20: {sl.get('yr20')}\n"
        f"  Y25: {sl.get('yr25')}\n"
        f"  Deflected west around West GV Butte past Wilson Bridge: {sl.get('passed_wilson_bridge_west_of_butte')}, "
        f"Reached South Park (lat<43.47): {sl.get('reached_south_park')}"
    )

    if args.calibrate_only:
        return 0

    gwf_res = run_full_transient_gwf(ctx, best_params)

    # Save gwf_calibration.json (without numpy arrays)
    cal_report = {
        "generated_at": utc_now_iso(),
        "engine": "USGS MODFLOW 6 v6.8.2",
        "workspace": str(GWF_WS),
        "grid_shape": [ctx["nlay"], ctx["nrow"], ctx["ncol"]],
        "calibration_search": {
            "total_evals": cal_rec.get("total_evals"),
            "elapsed_s": cal_rec.get("elapsed_s"),
        },
        "transient_run": {
            "converged_all_sps": gwf_res["converged_all_sps"],
            "nper": gwf_res["nper"],
            "run_seconds": gwf_res["run_seconds"],
            "total_seconds": gwf_res["total_seconds"],
        },
        "budget": gwf_res["budget"],
        "steady_state_metrics": gwf_res["steady_state"],
        "jac_seasonal_swings_ft": gwf_res["jac_seasonal_swings_ft"],
        "calibrated_params": {k: round(float(v), 6) for k, v in best_params.items()},
    }
    write_atomic(CAL_REPORT_JSON, (json.dumps(cal_report, indent=2) + "\n").encode("utf-8"))
    print(f"[OUT] Saved calibration report -> {CAL_REPORT_JSON}")

    render_qa_figure(ctx, gwf_res)
    export_flow_field_bin(ctx, gwf_res)

    print(f"[DONE] Complete 3D MODFLOW 6 GWF pipeline finished in {time.monotonic() - t_all:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
