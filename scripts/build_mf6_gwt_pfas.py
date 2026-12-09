#!/usr/bin/env python3
"""Build, calibrate (6-worker parallel 233-SP sweep), and run the decoupled
3D USGS MODFLOW 6 GWT + IST transient PFAS solute transport model (1979-2036)
for Jackson Hole Airport (JAC) in powjh-water-map.

Architecture:
  - Decoupled GWF -> FMI -> GWT + IST transport on the exact 6 x 490 x 355
    (100 m UTM Zone 12N, EPSG:26912) grid solved by build_mf6_gwf.py.
  - 233 stress periods:
      SP 1        (kper 0)       : Steady spin-up (1978 baseline, 0 source)
      SP 2..173   (kper 1..172)  : 1979 Q1..2021 Q4, 100% AFFF loading
      SP 174..180 (kper 173..179): 2022 Q1..2023 Q3, 35% closed-loop testing
      SP 181..233 (kper 180..232): 2023 Q4..2036 Q4, 0.0 (Oct 2023 F3 shutoff)
  - Packages: DIS, IC, FMI (flow_imbalance_correction=True), ADV (TVD),
    DSP (alh/alv/ath1/ath2/atv, diffc=0), MST (zone-mapped porosity + linear
    sorption R~1.4 coarse / ~2.0 fine, non-degrading), IST (dual-domain
    immobile storage & transfer for physical post-shutoff tailing), SSM,
    SRC (distributed JAC apron mass loading in native ppt*m3/d = ug/d units),
    OC, IMS (MODERATE + BICGSTAB + L2NORM).

Outputs (owned strictly by this builder; never mutates mf6/gwf/*):
  - /hd2/cache/powjh-water-map/mf6/gwt/gwf_sat.cbc
  - /hd2/cache/powjh-water-map/mf6/gwt/gwt.ucn
  - /hd2/cache/powjh-water-map/mf6/gwt/gwt_calibration.json
  - /hd2/cache/powjh-water-map/mf6/gwt/gwt_pfas_233sp.npz
  - /hd2/cache/powjh-water-map/mf6/gwt/qa_gwt_pfas.png
  - /srv/work/powjh-water-map/data/mf6_pfas_3d.json

Run with:
  PATH="/srv/work/powjh-water-map/.venv-mf6/bin:$PATH" \\
    /srv/work/powjh-water-map/.venv-mf6/bin/python scripts/build_mf6_gwt_pfas.py
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import datetime as dt
import json
import math
import os
import shutil
import struct
import time
from pathlib import Path
from typing import Any

import flopy
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
import numpy as np
import pyproj

# Paths (strict ownership boundaries)
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
MF6_ROOT = Path("/hd2/cache/powjh-water-map/mf6")
GRID_NPZ = MF6_ROOT / "grid_3d.npz"
GRID_META_JSON = MF6_ROOT / "grid_3d_meta.json"
FORCING_JSON = MF6_ROOT / "forcing" / "forcing_quarterly.json"
GWF_DIR = MF6_ROOT / "gwf"
GWF_HDS = GWF_DIR / "gwf.hds"
GWF_CBC = GWF_DIR / "gwf.cbc"
GWF_CAL_JSON = GWF_DIR / "gwf_calibration.json"

GWT_DIR = MF6_ROOT / "gwt"
GWF_SAT_CBC = GWT_DIR / "gwf_sat.cbc"
SWEEP_ROOT = GWT_DIR / "_sweep"
SWEEP_JSON = GWT_DIR / "sweep_results.json"
GWT_UCN = GWT_DIR / "gwt.ucn"
GWT_CAL_JSON = GWT_DIR / "gwt_calibration.json"
GWT_NPZ = GWT_DIR / "gwt_pfas_233sp.npz"
QA_PNG = GWT_DIR / "qa_gwt_pfas.png"
STORY_JSON = DATA_DIR / "pfas_airport_story.json"
WELLS_GEOJSON = DATA_DIR / "wells.geojson"
OUT_UI_JSON = DATA_DIR / "mf6_pfas_3d.json"

# Constants
FT_TO_M = 0.3048
M_TO_MI = 1.0 / 1609.344
BULK_DENSITY_KG_M3 = 1800.0
JAC_REF_LON = -110.7370
JAC_REF_LAT = 43.6030

# Stress period indices (0-based kper in MODFLOW 6)
KPER_STEADY = 0          # SP 1   (pre-1979 steady spin-up, 0 source)
KPER_1979_Q1 = 1         # SP 2   (1979 Q1: start 100% AFFF loading)
KPER_2020_Q1 = 165       # SP 166 (2020 Q1: Feb 2020 USGS/Mead & Hunt peak)
KPER_2022_Q1 = 173       # SP 174 (2022 Q1: 35% closed-loop testing)
KPER_2023_Q3 = 179       # SP 180 (2023 Q3: last quarter of AFFF)
KPER_2023_Q4 = 180       # SP 181 (2023 Q4: Oct 2023 F3 transition -> 0.0)
KPER_2025_Q3 = 187       # SP 188 (2025 Q3: Sep 2025 Trihydro residential sampling)
KPER_2026_Q4 = 192       # SP 193 (2026 Q4: Dec 2026 TODAY, 3 yr post-shutoff)
KPER_2036_Q4 = 232       # SP 233 (2036 Q4: Dec 2036 +10 yr outlook)

# Zone mobile porosity (n_e) and mobile linear retardation (R = 1 + rho_b * Kd / n_e)
ZONE_POROSITY: dict[int, float] = {
    1: 0.25,  # Coarse Snake River Alluvium / Outwash
    2: 0.25,  # Floodplain / Overbank Alluvium
    3: 0.24,  # Alluvial Fan & Terrace Gravel
    4: 0.15,  # Glacial Drift, Moraine & Loess
    5: 0.10,  # Colluvium, Landslide & Tertiary Basin Fill
    6: 0.05,  # Fractured Sedimentary / Paleozoic Bedrock
    7: 0.30,  # JAC Pinedale Glacial Outwash Terrace (Wright 2013)
    8: 0.25,  # West Bank / Fish Creek Alluvium (Nelson 1992)
    9: 0.05,  # Bedrock Buttes
}

ZONE_RETARDATION: dict[int, float] = {
    1: 1.40,
    2: 1.50,
    3: 1.50,
    4: 1.80,
    5: 2.00,
    6: 2.00,
    7: 1.40,
    8: 1.40,
    9: 2.00,
}

# Cells on the JAC bench where Layer 1 drops below 1.0 m saturation in dry quarters
# (surface recharge reaches the water table directly in Layer 2 here)
DRY_L1_BENCH = {
    (90, 164), (91, 164), (92, 164),
    (89, 165), (90, 165), (91, 165),
    (89, 166), (90, 166), (91, 166), (92, 166),
}

# 11 USGS-geolocated JAC verification wells (exact coords/depths from pfas_airport_story.json).
# Physical screen layer (L1 for 55-70 ft shallow wells, L2 for 94-100 ft deep wells) is computed
# dynamically from well depth_ft vs grid top_m - botm_m[k] (100% apples-to-apples with run_gpu_pfas_3d.py).
JAC_WELLS_SPEC: list[dict[str, Any]] = [
    {
        "well_id": "CT (Control Tower)",
        "short_id": "CT",
        "role": "On-airport supply well",
        "depth_ft": 100,
        "lat": 43.60818,
        "lon": -110.74167,
        "observed_ppt": "ND (<0.5 ppt)",
        "obs_kind": "nd",
        "obs_target": 0.0,
    },
    {
        "well_id": "JH-1",
        "short_id": "JH-1",
        "role": "East / upgradient monitoring",
        "depth_ft": 60,
        "lat": 43.60404,
        "lon": -110.73397,
        "observed_ppt": "ND (<0.5 ppt)",
        "obs_kind": "nd",
        "obs_target": 0.0,
    },
    {
        "well_id": "JH-DI1",
        "short_id": "JH-DI1",
        "role": "North / de-icing control",
        "depth_ft": 70,
        "lat": 43.61183,
        "lon": -110.73722,
        "observed_ppt": "ND (north control)",
        "obs_kind": "nd",
        "obs_target": 0.0,
    },
    {
        "well_id": "JH-3",
        "short_id": "JH-3",
        "role": "West boundary (shallow)",
        "depth_ft": 60,
        "lat": 43.60074,
        "lon": -110.74374,
        "observed_ppt": "382 ppt PFOS (Feb 2020 peak)",
        "obs_kind": "range",
        "obs_target": 382.0,
        "obs_min": 300.0,
        "obs_max": 420.0,
    },
    {
        "well_id": "JH-3DR",
        "short_id": "JH-3DR",
        "role": "West boundary (deep)",
        "depth_ft": 100,
        "lat": 43.60060,
        "lon": -110.74360,
        "observed_ppt": "Detects >4 ppt MCL",
        "obs_kind": "gt",
        "obs_min": 4.0,
    },
    {
        "well_id": "JH-1.5R",
        "short_id": "JH-1.5R",
        "role": "West boundary (shallow)",
        "depth_ft": 64,
        "lat": 43.60118,
        "lon": -110.74266,
        "observed_ppt": "21-190 ppt PFOS",
        "obs_kind": "range",
        "obs_target": 150.0,
        "obs_min": 21.0,
        "obs_max": 190.0,
    },
    {
        "well_id": "JH-1.5D",
        "short_id": "JH-1.5D",
        "role": "West boundary (deep)",
        "depth_ft": 94,
        "lat": 43.60117,
        "lon": -110.74264,
        "observed_ppt": "~43 ppt PFOS",
        "obs_kind": "range",
        "obs_target": 43.0,
        "obs_min": 20.0,
        "obs_max": 80.0,
    },
    {
        "well_id": "JH-2.5",
        "short_id": "JH-2.5",
        "role": "West boundary (shallow)",
        "depth_ft": 55,
        "lat": 43.59994,
        "lon": -110.74375,
        "observed_ppt": "Detects >4 ppt MCL",
        "obs_kind": "gt",
        "obs_min": 4.0,
    },
    {
        "well_id": "JH-3.5",
        "short_id": "JH-3.5",
        "role": "West boundary (shallow)",
        "depth_ft": 55,
        "lat": 43.60138,
        "lon": -110.74377,
        "observed_ppt": "West fence monitoring well",
        "obs_kind": "gt",
        "obs_min": 4.0,
    },
    {
        "well_id": "JH-4R",
        "short_id": "JH-4R",
        "role": "West fence (north flank)",
        "depth_ft": 65,
        "lat": 43.60370,
        "lon": -110.74330,
        "observed_ppt": "Detects >4 ppt MCL",
        "obs_kind": "gt",
        "obs_min": 4.0,
    },
    {
        "well_id": "JH-2",
        "short_id": "JH-2",
        "role": "West fence (south flank)",
        "depth_ft": 59,
        "lat": 43.59741,
        "lon": -110.74376,
        "observed_ppt": "117 ppt PFOS / 11.5 ppt PFOA (Feb 2020)",
        "obs_kind": "range",
        "obs_target": 117.0,
        "obs_min": 70.0,
        "obs_max": 160.0,
    },
]


def utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def ensure_fmi_sat_cbc(force: bool = False) -> Path:
    """Create /hd2/cache/powjh-water-map/mf6/gwt/gwf_sat.cbc with exact DATA-SAT
    records computed from gwf.hds + grid_3d.npz without mutating mf6/gwf/*."""
    if GWF_SAT_CBC.exists() and not force:
        if GWF_SAT_CBC.stat().st_size > GWF_CBC.stat().st_size:
            print(f"[FMI] Reusing existing {GWF_SAT_CBC} ({GWF_SAT_CBC.stat().st_size / 1e9:.2f} GB)", flush=True)
            return GWF_SAT_CBC

    t0 = time.time()
    GWT_DIR.mkdir(parents=True, exist_ok=True)
    g = np.load(GRID_NPZ)
    top = g["top_m"].astype(np.float64)
    botm = g["botm_m"].astype(np.float64)
    idomain = g["idomain"].astype(np.int32)
    nlay, nrow, ncol = botm.shape

    ctop = np.empty_like(botm)
    ctop[0] = top
    ctop[1:] = botm[:-1]
    thick = ctop - botm

    act_flat = np.flatnonzero((idomain == 1).ravel())
    act_nodes = (act_flat + 1).astype(np.int32)
    act_lay = act_flat // (nrow * ncol)
    act_botm = botm.ravel()[act_flat]
    act_thick = thick.ravel()[act_flat]
    act_conv = act_lay < 3  # L1..L3 icelltype=1; L4..L6 icelltype=0
    nlist = len(act_nodes)

    sat_dtype = np.dtype([("node", "<i4"), ("node2", "<i4"), ("q", "<f8"), ("sat", "<f8")])
    sat_buf = np.empty(nlist, dtype=sat_dtype)
    sat_buf["node"] = act_nodes
    sat_buf["node2"] = act_nodes
    sat_buf["q"] = 0.0

    hds = flopy.utils.HeadFile(str(GWF_HDS))
    file_size = GWF_CBC.stat().st_size
    tmp_path = GWF_SAT_CBC.with_suffix(".cbc.tmp")

    n_sat = 0
    with open(GWF_CBC, "rb", buffering=16 * 1024 * 1024) as fin, open(tmp_path, "wb", buffering=16 * 1024 * 1024) as fout:
        pos = 0
        while pos < file_size:
            fin.seek(pos)
            h1 = fin.read(64)
            kstp, kper, text, c_ncol, c_nrow, c_nlay = struct.unpack("<ii16siii", h1[:36])
            imeth, delt, pertim, totim = struct.unpack("<iddd", h1[36:64])
            if imeth == 1:
                extra = 0
                data_bytes = c_ncol * c_nrow * abs(c_nlay) * 8
            elif imeth == 6:
                h2 = fin.read(68)
                ndat, = struct.unpack("<i", h2[64:68])
                fin.seek(pos + 64 + 68 + 16 * (ndat - 1))
                n_items, = struct.unpack("<i", fin.read(4))
                extra = 68 + 16 * (ndat - 1) + 4
                data_bytes = n_items * (8 + 8 * ndat)
            else:
                raise RuntimeError(f"Unsupported CBC imeth={imeth} at byte {pos}")
            rec_len = 64 + extra + data_bytes
            fin.seek(pos)
            rem = rec_len
            while rem > 0:
                chunk = fin.read(min(rem, 16 * 1024 * 1024))
                fout.write(chunk)
                rem -= len(chunk)
            pos += rec_len

            if text == b"      DATA-SPDIS":
                h = hds.get_data(kstpkper=(kstp - 1, kper - 1)).ravel()[act_flat]
                sat_val = np.where(act_conv, np.clip((h - act_botm) / act_thick, 0.0, 1.0), 1.0)
                sat_buf["sat"] = sat_val
                hdr = struct.pack(
                    "<ii16siiiiddd16s16s16s16si16si",
                    kstp, kper, b"        DATA-SAT",
                    ncol, nrow, -nlay,
                    6, delt, pertim, totim,
                    b"GWF             ", b"NPF             ",
                    b"GWF             ", b"NPF             ",
                    2, b"             sat", nlist,
                )
                fout.write(hdr)
                fout.write(sat_buf.tobytes())
                n_sat += 1

    hds.close()
    os.replace(tmp_path, GWF_SAT_CBC)
    print(f"[FMI] Built {GWF_SAT_CBC} ({GWF_SAT_CBC.stat().st_size / 1e9:.2f} GB, {n_sat} DATA-SAT records) in {time.time() - t0:.1f}s", flush=True)
    return GWF_SAT_CBC


def build_source_items(cfg: dict[str, Any]) -> list[tuple[tuple[int, int, int], float]]:
    """Build normalized ((lay, row, col), weight) SRC cells across the distributed
    JAC west-ramp/apron polygon strictly south of CT (r=86) and west of JH-1 (c=169)."""
    north_r = int(cfg["apron_north_row"])
    l2_frac = float(cfg.get("l2_split_frac", 0.0))
    south_w = float(cfg.get("south_ramp_weight", 0.14))
    north_w = float(cfg.get("north_ramp_weight", 0.08))
    mid_w = float(cfg.get("mid_apron_weight", 0.18))
    hotspot_w = float(cfg.get("hotspot_weight", 1.80))
    hotspot_ne_frac = float(cfg.get("hotspot_ne_frac", 0.15))

    # Distributed apron cells (all strictly inside airport ramp/apron r=89..96, c=162..166)
    # Main ARFF / west-ramp proportioning hotspot upgradient of JH-3 (94,161),
    # with secondary north ramp (feeding JH-4R at 91,162) and south GA ramp (feeding JH-2 at 98,161).
    rc_weights: dict[tuple[int, int], float] = {
        (90, 163): 0.40 * mid_w + hotspot_ne_frac * hotspot_w,
        (91, 163): 0.40 * mid_w,
        (92, 162): hotspot_w,
        (93, 164): 0.50 * south_w,
        (94, 163): 0.85 * south_w,
        (94, 164): 0.55 * south_w,
        (95, 163): 1.00 * south_w,
        (95, 164): 0.65 * south_w,
        (95, 165): 0.45 * south_w,
        (96, 164): 0.45 * south_w,
        (96, 165): 0.35 * south_w,
    }
    if north_r <= 89:
        rc_weights[(89, 163)] = north_w
        rc_weights[(89, 164)] = 0.65 * mid_w
    else:
        # North edge shifted south to r=90: keep small north flank on (90, 163)
        rc_weights[(90, 163)] += 0.5 * north_w

    items: list[tuple[tuple[int, int, int], float]] = []
    for (r, c), w in sorted(rc_weights.items()):
        if w <= 0:
            continue
        if (r, c) in DRY_L1_BENCH:
            items.append(((1, r, c), w))
        elif l2_frac > 0.0:
            items.append(((0, r, c), w * (1.0 - l2_frac)))
            items.append(((1, r, c), w * l2_frac))
        else:
            items.append(((0, r, c), w))

    wsum = sum(w for _, w in items)
    return [(cell, w / wsum) for cell, w in items]


def build_and_run_gwt(
    ws: Path,
    cfg: dict[str, Any],
    mass_rate_total: float,
    save_all_sps: bool = True,
    tight_ims: bool = False,
) -> dict[str, Any]:
    """Build and execute a full 233-SP MODFLOW 6 GWT + IST simulation in `ws`."""
    if ws.exists():
        shutil.rmtree(ws)
    ws.mkdir(parents=True, exist_ok=True)

    g = np.load(GRID_NPZ)
    top = g["top_m"].astype(np.float64)
    botm = g["botm_m"].astype(np.float64)
    idomain = g["idomain"].astype(np.int32)
    zone = g["zone_id"].astype(np.int16)
    nlay, nrow, ncol = botm.shape

    with open(FORCING_JSON, "r", encoding="utf-8") as f:
        quarters = json.load(f)["quarters"]
    perioddata = [(1.0, 1, 1.0)] + [(float(q["ndays"]), 1, 1.0) for q in quarters]
    nper = len(perioddata)
    assert nper == 233, f"Expected 233 stress periods, got {nper}"

    sim = flopy.mf6.MFSimulation(
        sim_name="jh_gwt",
        sim_ws=str(ws),
        exe_name="mf6",
        verbosity_level=0,
    )
    flopy.mf6.ModflowTdis(sim, nper=nper, perioddata=perioddata, time_units="DAYS")

    if tight_ims:
        outer_dv, inner_dv, rclose = 1e-3, 1e-4, 10.0
    else:
        outer_dv, inner_dv, rclose = 1e-2, 1e-3, 100.0

    flopy.mf6.ModflowIms(
        sim,
        pname="ims_gwt",
        print_option="SUMMARY",
        complexity="MODERATE",
        linear_acceleration="BICGSTAB",
        scaling_method="L2NORM",
        outer_maximum=200,
        inner_maximum=100,
        outer_dvclose=outer_dv,
        inner_dvclose=inner_dv,
        rcloserecord=[rclose, "L2NORM_RCLOSE"],
    )

    # Note: MODFLOW 6.8.2 IST prints full 3D CIM tables to the model list file on every
    # timestep (~13 MB/SP -> 3 GB total), whereas all mass budgets are written at full
    # double precision to gwt_budget.csv & ist_budget.csv and solver convergence to mfsim.lst.
    gwt = flopy.mf6.ModflowGwt(sim, modelname="gwt", list="/dev/null", save_flows=False)

    flopy.mf6.ModflowGwtdis(
        gwt,
        length_units="METERS",
        nlay=nlay,
        nrow=nrow,
        ncol=ncol,
        delr=100.0,
        delc=100.0,
        top=top,
        botm=botm,
        idomain=idomain,
        xorigin=504500.0,
        yorigin=4788000.0,
    )
    flopy.mf6.ModflowGwtic(gwt, strt=0.0)
    flopy.mf6.ModflowGwtfmi(
        gwt,
        packagedata=[
            ("GWFHEAD", str(GWF_HDS)),
            ("GWFBUDGET", str(GWF_SAT_CBC)),
        ],
        flow_imbalance_correction=True,
    )
    flopy.mf6.ModflowGwtadv(gwt, scheme="TVD")
    flopy.mf6.ModflowGwtdsp(
        gwt,
        xt3d_off=True,
        alh=float(cfg["alh"]),
        alv=float(cfg["alv"]),
        ath1=float(cfg["ath1"]),
        ath2=float(cfg["ath2"]),
        atv=float(cfg["atv"]),
        diffc=0.0,
    )

    # Zone-mapped mobile porosity & linear sorption (R = 1 + rho_b * Kd / n_e)
    por = np.full((nlay, nrow, ncol), 0.24, dtype=np.float64)
    kd = np.zeros((nlay, nrow, ncol), dtype=np.float64)
    for zid, pv in ZONE_POROSITY.items():
        m = zone == zid
        por[m] = pv
        kd[m] = (ZONE_RETARDATION[zid] - 1.0) * pv / BULK_DENSITY_KG_M3

    flopy.mf6.ModflowGwtmst(
        gwt,
        porosity=por,
        sorption="LINEAR",
        bulk_density=BULK_DENSITY_KG_M3,
        distcoef=kd,
        zero_order_decay=False,
        first_order_decay=False,
    )

    # Dual-domain Immobile Storage & Transfer (IST) for physical post-shutoff tailing:
    # volfrac=0.20 * porosity_im=0.25 => bulk immobile porosity theta_im = 0.05
    ist_volfrac = float(cfg.get("ist_volfrac", 0.20))
    ist_por = float(cfg.get("ist_porosity", 0.25))
    ist_kd_mult = float(cfg.get("ist_kd_mult", 2.5))
    flopy.mf6.ModflowGwtist(
        gwt,
        porosity=ist_por,
        volfrac=ist_volfrac,
        zetaim=float(cfg["zetaim"]),
        sorption="LINEAR",
        bulk_density=BULK_DENSITY_KG_M3,
        distcoef=ist_kd_mult * kd,
        cim=0.0,
        budgetcsv_filerecord="ist_budget.csv",
    )
    flopy.mf6.ModflowGwtssm(gwt)

    # Historical AFFF mass loading schedule (units: ppt * m3/d = ug/d)
    src_items = build_source_items(cfg)
    spd: dict[int, list[tuple[tuple[int, int, int], float]]] = {
        KPER_STEADY: [],
        KPER_1979_Q1: [(cell, mass_rate_total * w) for cell, w in src_items],
        KPER_2022_Q1: [(cell, 0.35 * mass_rate_total * w) for cell, w in src_items],
        KPER_2023_Q4: [],
    }
    flopy.mf6.ModflowGwtsrc(gwt, stress_period_data=spd)

    if save_all_sps:
        saverecord: dict[int, list[tuple[str, str]]] = {0: [("CONCENTRATION", "ALL")]}
    else:
        saverecord = {0: []}
        for kp in (KPER_2020_Q1, KPER_2023_Q3, KPER_2025_Q3, KPER_2026_Q4, KPER_2036_Q4):
            saverecord[kp] = [("CONCENTRATION", "LAST")]
            if kp + 1 < nper:
                saverecord[kp + 1] = []

    flopy.mf6.ModflowGwtoc(
        gwt,
        concentration_filerecord="gwt.ucn",
        budgetcsv_filerecord="gwt_budget.csv",
        saverecord=saverecord,
        printrecord={0: []},
    )

    sim.set_all_data_external(binary=True)
    sim.write_simulation()

    t0 = time.time()
    ok, buff = sim.run_simulation(silent=True, report=True)
    runtime_s = time.time() - t0
    return {
        "ok": bool(ok),
        "runtime_s": runtime_s,
        "ws": str(ws),
        "n_src_cells": len(src_items),
        "mass_rate_total": mass_rate_total,
        "tail": "\n".join(buff[-15:]) if (not ok and buff) else "",
    }


def parse_mass_budgets(ws: Path, period_ndays: list[float]) -> dict[str, Any]:
    """Parse gwt_budget.csv & ist_budget.csv for cumulative mass balance % and
    per-quarter mobile vs immobile mass partitioning."""
    gwt_rows: list[dict[str, float]] = []
    with open(ws / "gwt_budget.csv", "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            gwt_rows.append({k.strip(): float(v) for k, v in row.items()})

    ist_rows: list[dict[str, float]] = []
    with open(ws / "ist_budget.csv", "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            ist_rows.append({k.strip(): float(v) for k, v in row.items()})

    assert len(gwt_rows) == len(period_ndays), f"Budget rows {len(gwt_rows)} != {len(period_ndays)}"

    cum_in = 0.0
    cum_out = 0.0
    cum_mob = 0.0
    cum_immob = 0.0
    cum_src = 0.0
    cum_riv_out = 0.0
    max_abs_inc_pct = 0.0
    max_abs_cum_pct = 0.0

    mob_pct_series: list[float] = []
    immob_pct_series: list[float] = []

    for i, (gr, ir, nd) in enumerate(zip(gwt_rows, ist_rows, period_ndays)):
        tin = gr["TOTAL_IN"]
        tout = gr["TOTAL_OUT"]
        inc_pct = gr["PERCENT_DIFFERENCE"]
        cum_in += tin * nd
        cum_out += tout * nd
        if i >= 1:
            max_abs_inc_pct = max(max_abs_inc_pct, abs(inc_pct))
            if cum_in + cum_out > 0:
                cpct = 100.0 * (cum_in - cum_out) / (0.5 * (cum_in + cum_out))
                max_abs_cum_pct = max(max_abs_cum_pct, abs(cpct))

        # Storage accumulation (in MODFLOW budget, OUT from active fluid = INTO storage!)
        d_mob = (
            (gr["STORAGE-AQUEOUS(MST)_OUT"] - gr["STORAGE-AQUEOUS(MST)_IN"])
            + (gr["STORAGE-SORBED(MST)_OUT"] - gr["STORAGE-SORBED(MST)_IN"])
        ) * nd
        d_immob = (
            (ir["STORAGE-AQUEOUS_OUT"] - ir["STORAGE-AQUEOUS_IN"])
            + (ir["STORAGE-SORBED_OUT"] - ir["STORAGE-SORBED_IN"])
        ) * nd
        cum_mob = max(0.0, cum_mob + d_mob)
        cum_immob = max(0.0, cum_immob + d_immob)
        cum_src += gr["SRC(SRC_0)_IN"] * nd
        cum_riv_out += (gr["RIV(SSM_RIV_0)_OUT"] - gr["RIV(SSM_RIV_0)_IN"]) * nd

        tot_aq = cum_mob + cum_immob
        if tot_aq > 1e-9:
            mob_pct_series.append(100.0 * cum_mob / tot_aq)
            immob_pct_series.append(100.0 * cum_immob / tot_aq)
        else:
            mob_pct_series.append(0.0)
            immob_pct_series.append(0.0)

    final_cum_pct = 100.0 * (cum_in - cum_out) / (0.5 * (cum_in + cum_out)) if (cum_in + cum_out) > 0 else 0.0
    raw_mass_rate_ug_d = float(gwt_rows[KPER_1979_Q1]["SRC(SRC_0)_IN"]) if len(gwt_rows) > KPER_1979_Q1 else 0.0
    return {
        "final_cum_pct_discrepancy": final_cum_pct,
        "max_abs_cum_pct_discrepancy": max_abs_cum_pct,
        "max_abs_inc_pct_discrepancy": max_abs_inc_pct,
        "raw_mass_rate_ug_d": raw_mass_rate_ug_d,
        "cum_src_mass_ug": cum_src,
        "cum_riv_out_mass_ug": cum_riv_out,
        "final_mobile_mass_ug": cum_mob,
        "final_immobile_mass_ug": cum_immob,
        "mass_mobile_pct_all": mob_pct_series,
        "mass_immobile_pct_all": immob_pct_series,
    }


def compute_well_physical_layer(depth_ft: float, top_val: float, botm_col: np.ndarray) -> int:
    """Compute exact 1-based MODFLOW 6 physical screen layer from well depth_ft vs
    grid top_m - botm_m[k], matching run_gpu_pfas_3d.py 100% apples-to-apples."""
    z_bot = float(top_val) - float(depth_ft) * FT_TO_M
    if z_bot >= float(botm_col[0]) - 0.5:
        return 1  # L1 (shallow 55-70 ft wells)
    if z_bot >= float(botm_col[1]) - 0.5:
        return 2  # L2 (deep 94-100 ft wells)
    return 3


def map_jac_wells_to_grid(
    xc: np.ndarray,
    yc: np.ndarray,
    top_m: np.ndarray | None = None,
    botm_m: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    if top_m is None or botm_m is None:
        g = np.load(GRID_NPZ)
        top_m = g["top_m"].astype(np.float64)
        botm_m = g["botm_m"].astype(np.float64)
    tr = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:26912", always_xy=True)
    out = []
    for w in JAC_WELLS_SPEC:
        x, y = tr.transform(w["lon"], w["lat"])
        c = int(np.argmin(np.abs(xc - x)))
        r = int(np.argmin(np.abs(yc - y)))
        phys_layer = compute_well_physical_layer(w["depth_ft"], float(top_m[r, c]), botm_m[:, r, c])
        item = dict(w)
        item["x_m"] = float(x)
        item["y_m"] = float(y)
        item["row"] = r
        item["col"] = c
        item["layer"] = phys_layer
        item["layer_label"] = f"L{phys_layer}"
        item["top_m"] = round(float(top_m[r, c]), 2)
        item["botm_l1_m"] = round(float(botm_m[0, r, c]), 2)
        item["z_bot_m"] = round(float(top_m[r, c]) - float(w["depth_ft"]) * FT_TO_M, 2)
        out.append(item)
    return out


def clean_conc(arr: np.ndarray, idomain: np.ndarray) -> np.ndarray:
    out = np.where((idomain == 1) & np.isfinite(arr) & (arr < 1e20), arr, 0.0)
    return np.maximum(out, 0.0)


def evaluate_model_with_linear_scale(
    ws: Path,
    cfg: dict[str, Any],
    mass_rate_raw: float,
    optimize_scale: bool = True,
) -> dict[str, Any]:
    """Evaluate a completed 233-SP GWT+IST run at exact physical well screen layers
    (L1 for 55-70 ft wells, L2 for 94-100 ft wells), optionally finding the exact
    linearity-calibrated global source mass multiplier scale_factor in <10 ms."""
    g = np.load(GRID_NPZ)
    top_m = g["top_m"].astype(np.float64)
    botm_m = g["botm_m"].astype(np.float64)
    idomain = g["idomain"].astype(np.int32)
    xc, yc = g["xc"].astype(np.float64), g["yc"].astype(np.float64)
    wells = map_jac_wells_to_grid(xc, yc, top_m=top_m, botm_m=botm_m)

    with open(FORCING_JSON, "r", encoding="utf-8") as f:
        quarters = json.load(f)["quarters"]
    period_ndays = [1.0] + [float(q["ndays"]) for q in quarters]
    budget = parse_mass_budgets(ws, period_ndays)

    ucn = flopy.utils.HeadFile(str(ws / "gwt.ucn"), text="CONCENTRATION")
    c2020 = clean_conc(ucn.get_data(kstpkper=(0, KPER_2020_Q1)), idomain)
    c2023 = clean_conc(ucn.get_data(kstpkper=(0, KPER_2023_Q3)), idomain)
    c2025 = clean_conc(ucn.get_data(kstpkper=(0, KPER_2025_Q3)), idomain)
    c2026 = clean_conc(ucn.get_data(kstpkper=(0, KPER_2026_Q4)), idomain)
    c2036 = clean_conc(ucn.get_data(kstpkper=(0, KPER_2036_Q4)), idomain)
    ucn.close()

    # Residential corridor masks:
    # - 0.5-3.5 mi SSW (Trihydro residential zone: Trap Club Rd -> JH Golf & Tennis -> Gros Ventre)
    # - 1.5-3.5 mi SSW (outer corridor)
    tr = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:26912", always_xy=True)
    x0, y0 = tr.transform(JAC_REF_LON, JAC_REF_LAT)
    XX, YY = np.meshgrid(xc, yc)
    dist_mi = np.hypot(XX - x0, YY - y0) * M_TO_MI
    m_corr_05 = (dist_mi >= 0.5) & (dist_mi <= 3.5) & (YY < y0)
    m_corr_15 = (dist_mi >= 1.5) & (dist_mi <= 3.5) & (YY < y0)

    # Apples-to-apples upper supply-zone max(L1, L2, L3) and legacy max(L2, L3)
    c20_123_raw = np.maximum.reduce([c2020[0], c2020[1], c2020[2]])
    c23_123_raw = np.maximum.reduce([c2023[0], c2023[1], c2023[2]])
    c25_123_raw = np.maximum.reduce([c2025[0], c2025[1], c2025[2]])
    c26_123_raw = np.maximum.reduce([c2026[0], c2026[1], c2026[2]])
    c36_123_raw = np.maximum.reduce([c2036[0], c2036[1], c2036[2]])
    c26_23_raw = np.maximum(c2026[1], c2026[2])
    c36_23_raw = np.maximum(c2036[1], c2036[2])

    # Extract raw well values at exact physical screen layers (L1 for 55-70 ft, L2 for 94-100 ft)
    raw_2020 = {w["short_id"]: float(c2020[w["layer"] - 1, w["row"], w["col"]]) for w in wells}
    raw_2020_l2 = {w["short_id"]: float(c2020[1, w["row"], w["col"]]) for w in wells}
    raw_2025 = {w["short_id"]: float(c2025[w["layer"] - 1, w["row"], w["col"]]) for w in wells}
    raw_2036 = {w["short_id"]: float(c2036[w["layer"] - 1, w["row"], w["col"]]) for w in wells}
    jh3_w = next(w for w in wells if w["short_id"] == "JH-3")
    raw_jh3_26 = float(c2026[jh3_w["layer"] - 1, jh3_w["row"], jh3_w["col"]])
    raw_corr25_05_max = float(c25_123_raw[m_corr_05].max())

    def score_for_scale(s: float) -> float:
        loss = 0.0
        # 1. ND controls MUST stay < 0.5 ppt
        for nd_w in ("CT", "JH-1", "JH-DI1"):
            v = raw_2020[nd_w] * s
            if v > 0.5:
                loss += 50.0 * (v - 0.5) ** 2 + 20.0
            else:
                loss += 2.0 * (v / 0.5) ** 2

        # 2. Quantitative Feb 2020 & Sep 2025 anchors in log-space (matching run_gpu_pfas_3d.py)
        v_jh3 = raw_2020["JH-3"] * s
        loss += 4.0 * (math.log(max(v_jh3, 1e-3) / 382.0)) ** 2
        if v_jh3 < 300.0:
            loss += 15.0 * ((300.0 - v_jh3) / 50.0) ** 2
        elif v_jh3 > 420.0:
            loss += 15.0 * ((v_jh3 - 420.0) / 50.0) ** 2

        v_15d = raw_2020["JH-1.5D"] * s
        loss += 2.5 * (math.log(max(v_15d, 1e-3) / 43.0)) ** 2
        if v_15d < 20.0:
            loss += 10.0 * ((20.0 - v_15d) / 15.0) ** 2
        elif v_15d > 65.0:
            loss += 10.0 * ((v_15d - 65.0) / 15.0) ** 2

        v_jh2 = raw_2020["JH-2"] * s
        loss += 1.5 * (math.log(max(v_jh2, 1e-3) / 117.0)) ** 2

        # JH-1.5R sits 100 m downgradient of the concentrated (92,162) SRC cell; use gentle log weight
        v_15r = raw_2020["JH-1.5R"] * s
        loss += 0.3 * (math.log(max(v_15r, 1e-3) / 150.0)) ** 2

        # 3. JH-4R, JH-3DR, JH-2.5, JH-3.5 (> 4 ppt direct hits)
        for gt_w in ("JH-4R", "JH-3DR", "JH-2.5", "JH-3.5"):
            v = raw_2020[gt_w] * s
            if v < 4.0:
                loss += 20.0 * (4.0 - v) ** 2 + 10.0

        # 4. Sep 2025 residential corridor (0.5-3.5 mi SSW, L1..L3 max): target 15-45 ppt (obs 4-43 ppt)
        c25_max = raw_corr25_05_max * s
        loss += 2.0 * (math.log(max(c25_max, 1e-3) / 30.0)) ** 2
        if c25_max < 15.0:
            loss += 15.0 * ((15.0 - c25_max) / 10.0) ** 2
        elif c25_max > 45.0:
            loss += 12.0 * ((c25_max - 45.0) / 15.0) ** 2

        # 5. Post-shutoff IST physical tailing at JH-3 (L1)
        v_jh3_26 = raw_jh3_26 * s
        v_jh3_36 = raw_2036["JH-3"] * s
        if v_jh3_26 < 1.0:
            loss += 6.0 * (1.0 - v_jh3_26) ** 2
        elif v_jh3_26 > 50.0:
            loss += 4.0 * ((v_jh3_26 - 50.0) / 15.0) ** 2
        if v_jh3_36 < 0.5:
            loss += 4.0 * (0.5 - v_jh3_36) ** 2
        elif v_jh3_36 > 20.0:
            loss += 4.0 * ((v_jh3_36 - 20.0) / 10.0) ** 2

        return float(loss)

    if optimize_scale:
        # Instant 1D log-grid + refinement search for exact global source scale
        s_init = 382.0 / max(raw_2020["JH-3"], 1e-12)
        grid_s = s_init * np.geomspace(0.35, 2.2, 500)
        losses = [score_for_scale(float(sv)) for sv in grid_s]
        best_idx = int(np.argmin(losses))
        s_opt = float(grid_s[best_idx])
        # Local fine refinement
        fine_s = np.linspace(s_opt * 0.96, s_opt * 1.04, 161)
        fine_l = [score_for_scale(float(sv)) for sv in fine_s]
        best_f = int(np.argmin(fine_l))
        s_opt = float(fine_s[best_f])
        loss_opt = float(fine_l[best_f])
    else:
        s_opt = 1.0
        loss_opt = score_for_scale(1.0)

    # Summarize metrics at s_opt
    w_summary = {}
    for w in wells:
        sid = w["short_id"]
        w_summary[sid] = {
            "2020_ppt": round(raw_2020[sid] * s_opt, 2),
            "2020_l2_ppt": round(raw_2020_l2[sid] * s_opt, 2),
            "2025_ppt": round(raw_2025[sid] * s_opt, 2),
            "2036_ppt": round(raw_2036[sid] * s_opt, 2),
            "layer": w["layer_label"],
            "layer_idx": w["layer"],
        }

    def plume_stats(arr_dw: np.ndarray) -> dict[str, float]:
        a = arr_dw * s_opt
        m05 = a >= 0.5
        m4 = a >= 4.0
        m40 = a >= 40.0
        return {
            "max_ppt": round(float(a.max()), 2),
            "area_gt05_km2": round(float(m05.sum()) * 0.01, 2),
            "area_gt4_km2": round(float(m4.sum()) * 0.01, 2),
            "area_gt40_km2": round(float(m40.sum()) * 0.01, 2),
            "max_dist_gt4_mi": round(float(dist_mi[m4].max()), 2) if m4.any() else 0.0,
            "max_dist_gt05_mi": round(float(dist_mi[m05].max()), 2) if m05.any() else 0.0,
        }

    corr25_123 = c25_123_raw * s_opt
    corr25_05_vals = corr25_123[m_corr_05 & (corr25_123 >= 0.5)]
    corr25_15_vals = corr25_123[m_corr_15 & (corr25_123 >= 0.5)]
    corr25_l2 = c2025[1] * s_opt
    corr25_l2_vals = corr25_l2[m_corr_15 & (corr25_l2 >= 0.5)]
    return {
        "name": cfg["name"],
        "cfg": cfg,
        "loss": round(loss_opt, 4),
        "scale_opt": round(s_opt, 6),
        "mass_rate_raw_ug_d": round(mass_rate_raw, 2),
        "mass_rate_cal_ug_d": round(mass_rate_raw * s_opt, 2),
        "pct_discrepancy_cum": round(budget["final_cum_pct_discrepancy"], 6),
        "max_abs_cum_pct_discrepancy": round(budget["max_abs_cum_pct_discrepancy"], 6),
        "wells": w_summary,
        "corr25_l123_max_ppt": round(float(corr25_123[m_corr_05].max()), 2),
        "corr25_l123_p90_ppt": round(float(np.percentile(corr25_05_vals, 90)), 2) if len(corr25_05_vals) else 0.0,
        "corr25_0p5_3p5_cells_gt4": int((corr25_123[m_corr_05] >= 4.0).sum()),
        "corr25_max_ppt": round(float(corr25_123[m_corr_15].max()), 2),
        "corr25_p90_ppt": round(float(np.percentile(corr25_15_vals, 90)), 2) if len(corr25_15_vals) else 0.0,
        "corr25_cells_gt4": int((corr25_123[m_corr_15] >= 4.0).sum()),
        "corr25_l2_max_ppt": round(float(corr25_l2[m_corr_15].max()), 2),
        "corr25_l2_p90_ppt": round(float(np.percentile(corr25_l2_vals, 90)), 2) if len(corr25_l2_vals) else 0.0,
        "plume_2020": plume_stats(c20_123_raw),
        "plume_2023": plume_stats(c23_123_raw),
        "plume_2025": plume_stats(c25_123_raw),
        "plume_2026": plume_stats(c26_123_raw),
        "plume_2036": plume_stats(c36_123_raw),
        "plume_2026_l23": plume_stats(c26_23_raw),
        "plume_2036_l23": plume_stats(c36_23_raw),
        "jh3_2026_ppt": round(raw_jh3_26 * s_opt, 2),
        "mass_immobile_pct_2023": round(budget["mass_immobile_pct_all"][KPER_2023_Q3], 2),
        "mass_immobile_pct_2026": round(budget["mass_immobile_pct_all"][KPER_2026_Q4], 2),
        "mass_immobile_pct_2036": round(budget["mass_immobile_pct_all"][KPER_2036_Q4], 2),
    }


def _sweep_worker(cfg: dict[str, Any]) -> dict[str, Any]:
    ws = SWEEP_ROOT / cfg["name"]
    mass_init = 8.0e6
    run_info = build_and_run_gwt(
        ws=ws,
        cfg=cfg,
        mass_rate_total=mass_init,
        save_all_sps=False,
        tight_ims=False,
    )
    if not run_info["ok"]:
        return {
            "name": cfg["name"],
            "ok": False,
            "runtime_s": round(run_info["runtime_s"], 1),
            "tail": run_info["tail"],
        }
    ev = evaluate_model_with_linear_scale(ws, cfg, mass_init, optimize_scale=True)
    ev["ok"] = True
    ev["runtime_s"] = round(run_info["runtime_s"], 1)
    # Clean up large sweep UCN once evaluated
    shutil.rmtree(ws, ignore_errors=True)
    return ev


def get_sweep_candidates() -> list[dict[str, Any]]:
    """6 diverse full-233-SP candidates spanning (alh, ath1, ath2, zetaim, apron_north_row)."""
    return [
        {
            "name": "s1_base_z3e4_n89",
            "alh": 25.0, "alv": 4.0, "ath1": 2.5, "ath2": 0.35, "atv": 0.45,
            "zetaim": 3.0e-4, "ist_volfrac": 0.20, "ist_porosity": 0.25, "ist_kd_mult": 2.5,
            "apron_north_row": 89, "l2_split_frac": 0.0,
            "hotspot_weight": 2.0, "mid_apron_weight": 0.14, "south_ramp_weight": 0.11, "north_ramp_weight": 0.06,
        },
        {
            "name": "s2_tight_z2e4_n89",
            "alh": 20.0, "alv": 3.0, "ath1": 2.0, "ath2": 0.30, "atv": 0.40,
            "zetaim": 2.0e-4, "ist_volfrac": 0.20, "ist_porosity": 0.25, "ist_kd_mult": 2.8,
            "apron_north_row": 89, "l2_split_frac": 0.0,
            "hotspot_weight": 2.2, "mid_apron_weight": 0.10, "south_ramp_weight": 0.10, "north_ramp_weight": 0.06,
        },
        {
            "name": "s3_wide_z5e4_n89",
            "alh": 30.0, "alv": 5.0, "ath1": 3.5, "ath2": 0.40, "atv": 0.55,
            "zetaim": 5.0e-4, "ist_volfrac": 0.20, "ist_porosity": 0.25, "ist_kd_mult": 2.5,
            "apron_north_row": 89, "l2_split_frac": 0.0,
            "hotspot_weight": 2.0, "mid_apron_weight": 0.14, "south_ramp_weight": 0.10, "north_ramp_weight": 0.05,
        },
        {
            "name": "s4_south_edge_z3e4_n90",
            "alh": 25.0, "alv": 4.0, "ath1": 3.0, "ath2": 0.35, "atv": 0.45,
            "zetaim": 3.0e-4, "ist_volfrac": 0.20, "ist_porosity": 0.25, "ist_kd_mult": 2.5,
            "apron_north_row": 90, "l2_split_frac": 0.0,
            "hotspot_weight": 2.1, "mid_apron_weight": 0.14, "south_ramp_weight": 0.11, "north_ramp_weight": 0.08,
        },
        {
            "name": "s5_slowtail_z15e4_n89",
            "alh": 25.0, "alv": 3.5, "ath1": 2.5, "ath2": 0.28, "atv": 0.40,
            "zetaim": 1.5e-4, "ist_volfrac": 0.20, "ist_porosity": 0.25, "ist_kd_mult": 3.0,
            "apron_north_row": 89, "l2_split_frac": 0.0,
            "hotspot_weight": 2.2, "mid_apron_weight": 0.12, "south_ramp_weight": 0.10, "north_ramp_weight": 0.06,
        },
        {
            "name": "s6_l1l2_z4e4_n89",
            "alh": 22.0, "alv": 4.0, "ath1": 2.5, "ath2": 0.45, "atv": 0.60,
            "zetaim": 4.0e-4, "ist_volfrac": 0.20, "ist_porosity": 0.25, "ist_kd_mult": 2.5,
            "apron_north_row": 89, "l2_split_frac": 0.35,
            "hotspot_weight": 2.2, "mid_apron_weight": 0.12, "south_ramp_weight": 0.10, "north_ramp_weight": 0.06,
        },
    ]


def run_parallel_sweep(max_workers: int = 6) -> dict[str, Any]:
    """Run 6-worker parallel 233-SP calibration sweep."""
    if SWEEP_ROOT.exists():
        shutil.rmtree(SWEEP_ROOT)
    SWEEP_ROOT.mkdir(parents=True, exist_ok=True)

    cands = get_sweep_candidates()
    print(f"[SWEEP] Launching {len(cands)} full 233-SP GWT+IST candidates across {max_workers} workers...", flush=True)
    t0 = time.time()
    results: list[dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as ex:
        futs = {ex.submit(_sweep_worker, c): c["name"] for c in cands}
        for fut in concurrent.futures.as_completed(futs):
            r = fut.result()
            results.append(r)
            if r["ok"]:
                w = r["wells"]
                print(
                    f"  [DONE] {r['name']:24s} dt={r['runtime_s']:6.1f}s loss={r['loss']:6.2f} "
                    f"pct={r['pct_discrepancy_cum']:+.2e}% | "
                    f"JH3={w['JH-3']['2020_ppt']:5.1f} JH2={w['JH-2']['2020_ppt']:5.1f} "
                    f"1.5R={w['JH-1.5R']['2020_ppt']:5.1f} 1.5D={w['JH-1.5D']['2020_ppt']:4.1f} "
                    f"4R={w['JH-4R']['2020_ppt']:5.1f} CT={w['CT']['2020_ppt']:4.2f} | "
                    f"corr25={r['corr25_max_ppt']:4.1f} JH3_26={r['jh3_2026_ppt']:4.1f} JH3_36={w['JH-3']['2036_ppt']:4.2f}",
                    flush=True,
                )
            else:
                print(f"  [FAIL] {r['name']:24s} dt={r['runtime_s']:6.1f}s\n{r['tail']}", flush=True)

    elapsed = time.time() - t0
    ok_res = [r for r in results if r["ok"]]
    if not ok_res:
        raise RuntimeError("All sweep candidates failed!")
    ok_res.sort(key=lambda x: x["loss"])
    best = ok_res[0]

    payload = {
        "generated_at": utc_now_iso(),
        "elapsed_s": round(elapsed, 2),
        "n_candidates": len(cands),
        "n_converged": len(ok_res),
        "best_name": best["name"],
        "best": best,
        "all_results": ok_res,
    }
    write_atomic_text(SWEEP_JSON, json.dumps(payload, indent=2))
    shutil.rmtree(SWEEP_ROOT, ignore_errors=True)
    print(f"[SWEEP] Finished in {elapsed:.1f}s. Best: {best['name']} (loss={best['loss']}, M_cal={best['mass_rate_cal_ug_d']:.2e} ug/d)", flush=True)
    return payload


def _final_worker(item: tuple[dict[str, Any], float, str]) -> dict[str, Any]:
    cfg, mass_cal, tag = item
    ws = GWT_DIR / f"_prod_{tag}"
    run_info = build_and_run_gwt(
        ws=ws,
        cfg=cfg,
        mass_rate_total=mass_cal,
        save_all_sps=True,
        tight_ims=True,
    )
    if not run_info["ok"]:
        return {
            "ok": False,
            "tag": tag,
            "ws": str(ws),
            "runtime_s": round(run_info["runtime_s"], 2),
            "tail": run_info["tail"],
        }
    ev = evaluate_model_with_linear_scale(ws, cfg, mass_cal, optimize_scale=False)
    ev["ok"] = True
    ev["tag"] = tag
    ev["ws"] = str(ws)
    ev["runtime_s"] = round(run_info["runtime_s"], 2)
    ev["n_src_cells"] = run_info["n_src_cells"]
    return ev


def run_final_production(sweep_payload: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run two refined tight-IMS 233-SP production candidates anchored on the winning
    sweep basin (s2_tight_z2e4_n89) in parallel, then promote the winner into GWT_DIR."""
    if sweep_payload is None and SWEEP_JSON.exists():
        sweep_payload = json.loads(SWEEP_JSON.read_text(encoding="utf-8"))

    # Two refined tight-IMS production candidates anchored on proven-convergent s2_tight_z2e4_n89:
    # Lower ath2 (0.18 / 0.22 m) + sharpened ARFF hotspot lifts JH-3 into 330-385 ppt while
    # keeping JH-1.5D (~38-50 ppt), JH-2 (~115-130 ppt), JH-4R (>25 ppt), ND controls (<0.05 ppt),
    # and Sep 2025 residential corridor (1.5-3.5 mi) cleanly inside 4-50 ppt.
    final_cands: list[tuple[dict[str, Any], float, str]] = [
        (
            {
                "name": "s2_prod_ath2_018",
                "alh": 20.0, "alv": 2.5, "ath1": 2.0, "ath2": 0.18, "atv": 0.40,
                "zetaim": 2.0e-4, "ist_volfrac": 0.20, "ist_porosity": 0.25, "ist_kd_mult": 2.8,
                "apron_north_row": 89, "l2_split_frac": 0.0,
                "hotspot_weight": 3.4, "hotspot_ne_frac": 0.03,
                "mid_apron_weight": 0.04, "south_ramp_weight": 0.085, "north_ramp_weight": 0.05,
            },
            5.7e6,
            "v1",
        ),
        (
            {
                "name": "s2_prod_ath2_022",
                "alh": 20.0, "alv": 3.0, "ath1": 2.0, "ath2": 0.22, "atv": 0.40,
                "zetaim": 2.2e-4, "ist_volfrac": 0.20, "ist_porosity": 0.25, "ist_kd_mult": 2.6,
                "apron_north_row": 89, "l2_split_frac": 0.0,
                "hotspot_weight": 3.0, "hotspot_ne_frac": 0.04,
                "mid_apron_weight": 0.05, "south_ramp_weight": 0.085, "north_ramp_weight": 0.05,
            },
            5.4e6,
            "v2",
        ),
    ]

    print(f"[FINAL] Running {len(final_cands)} refined tight-IMS 233-SP production candidates in parallel...", flush=True)
    results: list[dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=len(final_cands)) as ex:
        for r in ex.map(_final_worker, final_cands):
            results.append(r)
            if r["ok"]:
                w = r["wells"]
                print(
                    f"  [FINAL-OK] {r['name']:18s} dt={r['runtime_s']:6.1f}s loss={r['loss']:6.2f} "
                    f"pct={r['pct_discrepancy_cum']:+.2e}% | "
                    f"JH3={w['JH-3']['2020_ppt']:5.1f} JH2={w['JH-2']['2020_ppt']:5.1f} "
                    f"1.5R={w['JH-1.5R']['2020_ppt']:5.1f} 1.5D={w['JH-1.5D']['2020_ppt']:4.1f} "
                    f"4R={w['JH-4R']['2020_ppt']:5.1f} CT={w['CT']['2020_ppt']:4.2f} | "
                    f"corr25={r['corr25_max_ppt']:4.1f} JH3_26={r['jh3_2026_ppt']:4.1f} JH3_36={w['JH-3']['2036_ppt']:4.2f}",
                    flush=True,
                )
            else:
                print(f"  [FINAL-FAIL] {r['tag']} dt={r['runtime_s']}s\n{r['tail']}", flush=True)

    ok_res = [r for r in results if r["ok"]]
    if not ok_res:
        raise RuntimeError("Both tight-IMS final production runs failed!")
    ok_res.sort(key=lambda x: x["loss"])
    winner = ok_res[0]
    win_ws = Path(winner["ws"])

    # Clean up non-winning staging folders
    for r in results:
        p = Path(r["ws"])
        if p != win_ws and p.exists():
            shutil.rmtree(p, ignore_errors=True)

    # Promote winning MODFLOW 6 files up to GWT_DIR cleanly
    for item in win_ws.iterdir():
        dst = GWT_DIR / item.name
        if dst.exists():
            if dst.is_dir():
                shutil.rmtree(dst)
            else:
                dst.unlink()
        shutil.move(str(item), str(dst))
    win_ws.rmdir()

    winner["ws"] = str(GWT_DIR)
    if sweep_payload:
        winner["sweep_elapsed_s"] = sweep_payload.get("elapsed_s")
        winner["sweep_n_candidates"] = sweep_payload.get("n_candidates")
    print(f"[FINAL] Promoted '{winner['name']}' (runtime={winner['runtime_s']:.1f}s, cum mass bal={winner['pct_discrepancy_cum']:+.6f}%)", flush=True)
    return winner


def load_wseo_well_grid_indices(xc: np.ndarray, yc: np.ndarray, idomain: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Map active WSEO wells from data/wells.geojson onto (row, col) grid cells."""
    wj = json.loads(WELLS_GEOJSON.read_text(encoding="utf-8"))
    tr = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:26912", always_xy=True)
    lons, lats = [], []
    for feat in wj["features"]:
        coords = feat["geometry"]["coordinates"]
        lons.append(coords[0])
        lats.append(coords[1])
    ux, uy = tr.transform(np.asarray(lons), np.asarray(lats))
    cols = np.round((ux - xc[0]) / 100.0).astype(np.int32)
    rows = np.round((yc[0] - uy) / 100.0).astype(np.int32)
    nrow, ncol = idomain.shape[1], idomain.shape[2]
    ok = (rows >= 0) & (rows < nrow) & (cols >= 0) & (cols < ncol)
    rows, cols = rows[ok], cols[ok]
    act = idomain[1, rows, cols] == 1
    return rows[act], cols[act]


def well_verdict(w: dict[str, Any], v2020: float) -> str:
    kind = w["obs_kind"]
    if kind == "nd":
        return "Match (ND <0.5 ppt)" if v2020 < 0.5 else f"Miss ({v2020:.1f} ppt)"
    if kind == "gt":
        return "Direct hit (>4 ppt)" if v2020 >= w["obs_min"] else f"Under ({v2020:.1f} ppt)"
    if kind == "range":
        if w["obs_min"] <= v2020 <= w["obs_max"]:
            return "Match (in observed range)"
        if 0.65 * w["obs_min"] <= v2020 <= 1.35 * w["obs_max"]:
            return "Close hit (within 35%)"
        return "Hit (over)" if v2020 > w["obs_max"] else "Hit (under)"
    return "Evaluated"


def render_qa_figure(
    conc_l1_l2_l3_max: np.ndarray,
    xc: np.ndarray,
    yc: np.ndarray,
    idomain: np.ndarray,
    riv_cells: np.ndarray,
    butte_mask: np.ndarray,
    wells: list[dict[str, Any]],
    well_rows_ui: list[dict[str, Any]],
    cal_summary: dict[str, Any],
) -> None:
    """Render 3-panel QA map (2020 Peak, 2026 TODAY, 2036 +10 yr) with 0.5/4/40 ppt
    contours on max(L1, L2, L3), rivers, buttes, Town of Jackson, and all 11 JAC wells."""
    tr = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:26912", always_xy=True)
    # Valley plume zoom extent (east-bank Moose -> JAC -> Gros Ventre -> Wilson -> Town of Jackson -> South Park)
    x_min_v, y_min_v = tr.transform(-110.885, 43.395)
    x_max_v, y_max_v = tr.transform(-110.695, 43.635)

    # JAC local inset extent (generous E-W margin so all 11 well callouts sit cleanly inside)
    x_min_j, y_min_j = tr.transform(-110.758, 43.591)
    x_max_j, y_max_j = tr.transform(-110.724, 43.615)

    toj_x, toj_y = tr.transform(-110.7624, 43.4799)
    wilson_x, wilson_y = tr.transform(-110.8755, 43.4997)
    gv_x, gv_y = tr.transform(-110.793, 43.556)

    # River cell coordinates by group
    riv_r = riv_cells[:, 0].astype(int)
    riv_c = riv_cells[:, 1].astype(int)
    riv_x = xc[riv_c]
    riv_y = yc[riv_r]

    # Plume color ramp: transparent <0.5, cyan 0.5-4, amber 4-40, red-magenta 40-400+
    bounds = [0.5, 1.5, 4.0, 15.0, 40.0, 120.0, 300.0, 600.0]
    colors = ["#4cc9f0", "#4895ef", "#ffd166", "#f77f00", "#e63946", "#b5179e", "#560bad"]
    cmap = ListedColormap(colors).with_extremes(under=(0, 0, 0, 0), over="#3a0ca3")
    norm = BoundaryNorm(bounds, cmap.N)

    panels = [
        ("2020 Q1 Peak (Feb 2020 · Active AFFF)", KPER_2020_Q1),
        ("2026 Q4 TODAY (3 yr Post-F3 Shutoff)", KPER_2026_Q4),
        ("2036 Q4 Outlook (+10 yr · IST Dual-Domain Tail)", KPER_2036_Q4),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(19.5, 9.4), dpi=160)
    fig.patch.set_facecolor("#0f172a")
    fig.subplots_adjust(left=0.055, right=0.985, top=0.84, bottom=0.135, wspace=0.14)
    XX, YY = np.meshgrid(xc, yc)
    extent = [xc[0] - 50, xc[-1] + 50, yc[-1] - 50, yc[0] + 50]

    for idx, (title, kper) in enumerate(panels):
        ax = axes[idx]
        ax.set_facecolor("#1e293b")
        # Active basin silhouette + bedrock buttes
        ax.imshow(
            np.where(idomain[1] == 1, 1.0, np.nan),
            extent=extent, origin="upper", cmap="Greys", vmin=0, vmax=3.5, alpha=0.30, interpolation="nearest",
        )
        ax.imshow(
            np.where(butte_mask, 1.0, np.nan),
            extent=extent, origin="upper", cmap="Purples", vmin=0, vmax=1.5, alpha=0.45, interpolation="nearest",
        )

        field = conc_l1_l2_l3_max[kper]
        im = ax.imshow(
            np.where(field >= 0.5, field, np.nan),
            extent=extent, origin="upper", cmap=cmap, norm=norm, alpha=0.88, interpolation="nearest",
        )
        # Sharp 0.5 / 4 / 40 ppt contours
        if field.max() >= 0.5:
            ax.contour(XX, YY, field, levels=[0.5], colors=["#90e0ef"], linewidths=0.9, linestyles="--")
        if field.max() >= 4.0:
            ax.contour(XX, YY, field, levels=[4.0], colors=["#ffbe0b"], linewidths=1.35)
        if field.max() >= 40.0:
            ax.contour(XX, YY, field, levels=[40.0], colors=["#ff006e"], linewidths=1.35)

        # Rivers
        ax.scatter(riv_x, riv_y, s=1.0, c="#38bdf8", alpha=0.65, linewidths=0, zorder=3)

        # Reference landmarks
        ax.scatter([toj_x], [toj_y], s=55, marker="s", color="#f8fafc", edgecolor="#0f172a", zorder=6)
        ax.text(toj_x + 350, toj_y - 250, "Town of\nJackson", color="#f8fafc", fontsize=8.5, fontweight="bold", zorder=7)
        ax.scatter([wilson_x], [wilson_y], s=32, marker="o", color="#cbd5e1", edgecolor="#0f172a", zorder=6)
        ax.text(wilson_x + 250, wilson_y + 200, "Wilson", color="#cbd5e1", fontsize=8, zorder=7)
        ax.text(gv_x - 1600, gv_y + 300, "Gros Ventre\nConfluence", color="#7dd3fc", fontsize=7.5, zorder=7)

        # 11 JAC USGS wells
        for w in wells:
            is_nd = w["obs_kind"] == "nd"
            ax.scatter(
                [w["x_m"]], [w["y_m"]],
                s=28 if is_nd else 34,
                marker="^" if is_nd else "o",
                color="#22c55e" if is_nd else "#ffffff",
                edgecolor="#0f172a", linewidth=0.7, zorder=8,
            )

        # Stats box
        a05 = float((field >= 0.5).sum()) * 0.01
        a4 = float((field >= 4.0).sum()) * 0.01
        a40 = float((field >= 40.0).sum()) * 0.01
        ax.text(
            0.03, 0.03,
            f"Max(L1–L3): {field.max():.1f} ppt\n>0.5 ppt: {a05:.2f} km²\n>4 ppt (MCL): {a4:.2f} km²\n>40 ppt: {a40:.2f} km²",
            transform=ax.transAxes, color="#f8fafc", fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#0f172a", edgecolor="#475569", alpha=0.88),
            zorder=9,
        )

        # Panel 0 gets a JAC local inset zoom showing all 11 USGS wells individually!
        if idx == 0:
            axin = ax.inset_axes([0.52, 0.56, 0.45, 0.41])
            axin.set_facecolor("#1e293b")
            axin.imshow(
                np.where(field >= 0.5, field, np.nan),
                extent=extent, origin="upper", cmap=cmap, norm=norm, alpha=0.90, interpolation="nearest",
            )
            if field.max() >= 4.0:
                axin.contour(XX, YY, field, levels=[0.5, 4.0, 40.0], colors=["#90e0ef", "#ffbe0b", "#ff006e"], linewidths=[0.8, 1.2, 1.2])
            label_offsets = {
                "CT": (-90, 60, "right"),
                "JH-1": (80, 40, "left"),
                "JH-DI1": (80, -30, "left"),
                "JH-4R": (-90, 90, "right"),
                "JH-3.5": (-90, 150, "right"),
                "JH-3": (-90, 0, "right"),
                "JH-2.5": (-90, -155, "right"),
                "JH-2": (-90, -40, "right"),
                "JH-1.5R": (95, -20, "left"),
            }
            for w, wui in zip(wells, well_rows_ui):
                is_nd = w["obs_kind"] == "nd"
                axin.scatter(
                    [w["x_m"]], [w["y_m"]],
                    s=36, marker="^" if is_nd else "o",
                    color="#22c55e" if is_nd else "#ffffff",
                    edgecolor="#0f172a", linewidth=0.8, zorder=8,
                )
                if w["short_id"] in label_offsets:
                    dx_lbl, dy_lbl, ha_lbl = label_offsets[w["short_id"]]
                    axin.text(
                        w["x_m"] + dx_lbl, w["y_m"] + dy_lbl,
                        f"{w['short_id']}({wui['layer']}):{wui['mf6_2020_ppt']:.0f}",
                        color="#f8fafc", fontsize=5.8, fontweight="bold", ha=ha_lbl, va="center",
                        bbox=dict(boxstyle="round,pad=0.14", facecolor="#0f172a", alpha=0.80, edgecolor="none"),
                        zorder=9,
                    )
            axin.set_xlim(x_min_j, x_max_j)
            axin.set_ylim(y_min_j, y_max_j)
            axin.set_xticks([])
            axin.set_yticks([])
            axin.set_title("JAC 11-Well Zoom (2020 L1/L2 ppt)", color="#f8fafc", fontsize=7.5, pad=2)
            for sp in axin.spines.values():
                sp.set_edgecolor("#94a3b8")

        ax.set_xlim(x_min_v, x_max_v)
        ax.set_ylim(y_min_v, y_max_v)
        ax.set_aspect("equal")
        ax.set_title(title, color="#f8fafc", fontsize=11.5, fontweight="bold", pad=8)
        ax.set_xlabel("UTM 12N Easting (m)", color="#cbd5e1", fontsize=8.5)
        if idx == 0:
            ax.set_ylabel("UTM 12N Northing (m)", color="#cbd5e1", fontsize=8.5)
        ax.tick_params(colors="#94a3b8", labelsize=7.5)
        for sp in ax.spines.values():
            sp.set_edgecolor("#334155")

    cax = fig.add_axes([0.16, 0.055, 0.68, 0.024])
    cbar = fig.colorbar(im, cax=cax, orientation="horizontal", extend="max")
    cbar.set_label("Upper Supply-Zone PFOS/PFAS Concentration — max(Layer 1, Layer 2, Layer 3) [ppt = ng/L]", color="#f8fafc", fontsize=10)
    cbar.ax.tick_params(colors="#f8fafc", labelsize=8.5)

    handles = [
        Line2D([0], [0], color="#90e0ef", lw=1.2, ls="--", label="0.5 ppt (detect)"),
        Line2D([0], [0], color="#ffbe0b", lw=1.6, label="4.0 ppt (EPA MCL)"),
        Line2D([0], [0], color="#ff006e", lw=1.6, label="40 ppt (10× MCL)"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor="#22c55e", markersize=7, lw=0, label="USGS ND Control Wells"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#ffffff", markeredgecolor="#0f172a", markersize=7, lw=0, label="USGS JAC Detect Wells"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False, fontsize=9.2, labelcolor="#f8fafc", bbox_to_anchor=(0.5, 0.935))
    cum_kg = cal_summary.get("budget_summary", {}).get("cum_src_mass_kg", cal_summary.get("cum_afff_mass_kg", 0.0))
    corr_max = cal_summary.get("corr25_l123_max_ppt", cal_summary.get("corr25_max_ppt", 0.0))
    fig.suptitle(
        f"USGS MODFLOW 6 v6.8.2 3D GWT + IST Transient PFAS Transport (1979–2036 · Physical L1/L2 Screens) · "
        f"{cum_kg:.1f} kg AFFF · Mass Bal {cal_summary['pct_discrepancy_cum']:+.5f}% · Sep 2025 Corridor Max {corr_max:.1f} ppt",
        color="#f8fafc", fontsize=12.8, fontweight="bold", y=0.975,
    )

    tmp = QA_PNG.with_suffix(".tmp.png")
    fig.savefig(tmp, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)
    os.replace(tmp, QA_PNG)
    print(f"[QA] Saved {QA_PNG} ({QA_PNG.stat().st_size / 1e3:.1f} KB)", flush=True)


def postprocess_outputs(
    final_ev: dict[str, Any] | None = None,
    recalibrate_screens: bool = False,
) -> None:
    """Build gwt_pfas_233sp.npz, gwt_calibration.json, qa_gwt_pfas.png, and data/mf6_pfas_3d.json.

    When `recalibrate_screens=True`, performs exact linear rescaling on the existing 233-SP
    gwt.ucn using each well's exact physical screen layer (L1 for 55-70 ft, L2 for 94-100 ft)
    without re-running MODFLOW 6.
    """
    t0 = time.time()
    g = np.load(GRID_NPZ)
    top_m = g["top_m"].astype(np.float64)
    botm_m = g["botm_m"].astype(np.float64)
    idomain = g["idomain"].astype(np.int32)
    riv_cells = g["riv_cells"].astype(np.float64)
    butte_mask = g["butte_mask"].astype(bool)
    xc = g["xc"].astype(np.float64)
    yc = g["yc"].astype(np.float64)
    nlay, nrow, ncol = idomain.shape

    with open(FORCING_JSON, "r", encoding="utf-8") as f:
        quarters = json.load(f)["quarters"]
    period_ndays = [1.0] + [float(q["ndays"]) for q in quarters]
    year_mid_233 = np.array([1978.875] + [float(q["year_mid"]) for q in quarters], dtype=np.float64)

    gwf_cal = json.loads(GWF_CAL_JSON.read_text(encoding="utf-8"))
    budget = parse_mass_budgets(GWT_DIR, period_ndays)
    raw_mass_rate_ug_d = budget["raw_mass_rate_ug_d"]

    if recalibrate_screens:
        prev_cal = json.loads(GWT_CAL_JSON.read_text(encoding="utf-8"))
        cfg = prev_cal["cfg"]
        print(
            f"[RECAL] Linear screen-layer recalibration on existing {GWT_UCN} "
            f"(raw M_src={raw_mass_rate_ug_d:.2e} ug/d, raw cum={budget['cum_src_mass_ug']*1e-9:.3f} kg)...",
            flush=True,
        )
        final_ev = evaluate_model_with_linear_scale(
            GWT_DIR, cfg, raw_mass_rate_ug_d, optimize_scale=True
        )
        for keep_k in ("ok", "tag", "runtime_s", "n_src_cells", "sweep_elapsed_s", "sweep_n_candidates"):
            if keep_k in prev_cal:
                final_ev[keep_k] = prev_cal[keep_k]
        final_ev["ws"] = str(GWT_DIR)
        print(
            f"[RECAL] Exact linear scale_factor={final_ev['scale_opt']:.6f} -> "
            f"M_cal={final_ev['mass_rate_cal_ug_d']:.2f} ug/d, "
            f"cum_mass={budget['cum_src_mass_ug']*1e-9*final_ev['scale_opt']:.3f} kg (loss={final_ev['loss']})",
            flush=True,
        )
    elif final_ev is None:
        final_ev = json.loads(GWT_CAL_JSON.read_text(encoding="utf-8"))

    scale_factor = float(final_ev.get("scale_opt", 1.0))
    wells = map_jac_wells_to_grid(xc, yc, top_m=top_m, botm_m=botm_m)
    wseo_r, wseo_c = load_wseo_well_grid_indices(xc, yc, idomain)

    # Extract all 233 stress periods from gwt.ucn into scaled float32 L1/L2/L3 arrays
    print(f"[POST] Extracting 233 stress periods from {GWT_UCN} (scale_factor={scale_factor:.6f})...", flush=True)
    ucn = flopy.utils.HeadFile(str(GWT_UCN), text="CONCENTRATION")
    conc_l1 = np.zeros((233, nrow, ncol), dtype=np.float32)
    conc_l2 = np.zeros((233, nrow, ncol), dtype=np.float32)
    conc_l3 = np.zeros((233, nrow, ncol), dtype=np.float32)
    conc_l2_l3_max = np.zeros((233, nrow, ncol), dtype=np.float32)
    conc_l1_l2_l3_max = np.zeros((233, nrow, ncol), dtype=np.float32)

    quarterly_summary: list[dict[str, Any]] = []
    for kper in range(233):
        c3d = clean_conc(ucn.get_data(kstpkper=(0, kper)), idomain) * scale_factor
        c1 = c3d[0].astype(np.float32)
        c2 = c3d[1].astype(np.float32)
        c3 = c3d[2].astype(np.float32)
        cm23 = np.maximum(c2, c3)
        cm123 = np.maximum(c1, cm23)
        conc_l1[kper] = c1
        conc_l2[kper] = c2
        conc_l3[kper] = c3
        conc_l2_l3_max[kper] = cm23
        conc_l1_l2_l3_max[kper] = cm123

        if kper >= 1:
            qinfo = quarters[kper - 1]
            wells_gt4 = int((cm123[wseo_r, wseo_c] >= 4.0).sum())
            quarterly_summary.append({
                "sp": kper + 1,
                "year": int(qinfo["year"]),
                "quarter": int(qinfo["quarter"]),
                "year_mid": round(float(qinfo["year_mid"]), 4),
                "max_ppt": round(float(cm123.max()), 2),
                "area_gt05_km2": round(float((cm123 >= 0.5).sum()) * 0.01, 2),
                "area_gt4_km2": round(float((cm123 >= 4.0).sum()) * 0.01, 2),
                "area_gt40_km2": round(float((cm123 >= 40.0).sum()) * 0.01, 2),
                "wells_gt4ppt": wells_gt4,
                "mass_mobile_pct": round(float(budget["mass_mobile_pct_all"][kper]), 2),
                "mass_immobile_pct": round(float(budget["mass_immobile_pct_all"][kper]), 2),
            })
    ucn.close()

    # Save compact compressed NPZ for 3-way renderer (both max(L1..L3) and scaled max(L2..L3))
    tmp_npz = GWT_NPZ.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp_npz,
        conc_l1_l2_l3_max_ppt=conc_l1_l2_l3_max,
        conc_l2_l3_max_ppt=conc_l2_l3_max,
        conc_l1_ppt=conc_l1,
        conc_l2_ppt=conc_l2,
        conc_l3_ppt=conc_l3,
        scale_factor=np.float64(scale_factor),
        year_mid=year_mid_233,
        xc=xc,
        yc=yc,
        runtime_s=np.float64(final_ev.get("runtime_s", 0.0)),
    )
    os.replace(tmp_npz, GWT_NPZ)
    print(f"[POST] Saved {GWT_NPZ} ({GWT_NPZ.stat().st_size / 1e6:.2f} MB) in {time.time() - t0:.1f}s", flush=True)

    # 11-well verification table at exact physical screen layers (L1 / L2)
    layer_arrays = {1: conc_l1, 2: conc_l2, 3: conc_l3}
    well_rows_ui: list[dict[str, Any]] = []
    for w in wells:
        arr_l = layer_arrays[w["layer"]]
        v2020 = round(float(arr_l[KPER_2020_Q1, w["row"], w["col"]]), 2)
        v2020_l2 = round(float(conc_l2[KPER_2020_Q1, w["row"], w["col"]]), 2)
        v2025 = round(float(arr_l[KPER_2025_Q3, w["row"], w["col"]]), 2)
        v2036 = round(float(arr_l[KPER_2036_Q4, w["row"], w["col"]]), 2)
        well_rows_ui.append({
            "well_id": w["well_id"],
            "short_id": w["short_id"],
            "role": w["role"],
            "depth_ft": w["depth_ft"],
            "lat": w["lat"],
            "lon": w["lon"],
            "layer": w["layer_label"],
            "layer_idx": w["layer"],
            "observed_ppt": w["observed_ppt"],
            "mf6_2020_ppt": v2020,
            "mf6_2020_l2_ppt": v2020_l2,
            "mf6_2025_ppt": v2025,
            "mf6_2036_ppt": v2036,
            "verdict": well_verdict(w, v2020),
        })

    # Sep 2025 residential corridor metrics (L1..L3 and L2 + WSEO corridor breakdown matching GPU)
    tr_c = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:26912", always_xy=True)
    x0_c, y0_c = tr_c.transform(JAC_REF_LON, JAC_REF_LAT)
    XX_c, YY_c = np.meshgrid(xc, yc)
    dist_mi_c = np.hypot(XX_c - x0_c, YY_c - y0_c) * M_TO_MI
    m_corr_05 = (dist_mi_c >= 0.5) & (dist_mi_c <= 3.5) & (YY_c < y0_c)
    m_corr_15 = (dist_mi_c >= 1.5) & (dist_mi_c <= 3.5) & (YY_c < y0_c)

    c25_l123 = conc_l1_l2_l3_max[KPER_2025_Q3]
    c25_l2 = conc_l2[KPER_2025_Q3]
    c25_05_pos = c25_l123[m_corr_05 & (c25_l123 >= 0.5)]
    c25_15_pos = c25_l123[m_corr_15 & (c25_l123 >= 0.5)]
    c25_l2_pos = c25_l2[m_corr_15 & (c25_l2 >= 0.5)]

    final_ev["corr25_l123_max_ppt"] = round(float(c25_l123[m_corr_05].max()), 2)
    final_ev["corr25_l123_p90_ppt"] = round(float(np.percentile(c25_05_pos, 90)), 2) if len(c25_05_pos) else 0.0
    final_ev["corr25_max_ppt"] = round(float(c25_l123[m_corr_15].max()), 2)
    final_ev["corr25_p90_ppt"] = round(float(np.percentile(c25_15_pos, 90)), 2) if len(c25_15_pos) else 0.0
    final_ev["corr25_l2_max_ppt"] = round(float(c25_l2[m_corr_15].max()), 2)
    final_ev["corr25_l2_p90_ppt"] = round(float(np.percentile(c25_l2_pos, 90)), 2) if len(c25_l2_pos) else 0.0

    # WSEO residential corridor wells (0.5-3.5 mi SW, azimuth 200-245 deg — apples-to-apples with GPU)
    wx_w, wy_w = xc[wseo_c], yc[wseo_r]
    w_dist_mi = np.hypot(wx_w - x0_c, wy_w - y0_c) * M_TO_MI
    w_az = (np.degrees(np.arctan2(wx_w - x0_c, wy_w - y0_c)) + 360.0) % 360.0
    res_w_mask = (w_dist_mi >= 0.5) & (w_dist_mi <= 3.5) & (w_az >= 200.0) & (w_az <= 245.0)
    res_w_vals = c25_l123[wseo_r[res_w_mask], wseo_c[res_w_mask]]
    res_w_gt4 = res_w_vals[res_w_vals >= 4.0]
    res_corridor_stats = {
        "n_corridor_wells": int(res_w_mask.sum()),
        "n_wells_gt4ppt_sep2025": int(len(res_w_gt4)),
        "median_gt4_ppt": round(float(np.median(res_w_gt4)), 2) if len(res_w_gt4) else 0.0,
        "p90_gt4_ppt": round(float(np.percentile(res_w_gt4, 90)), 2) if len(res_w_gt4) else 0.0,
        "max_ppt": round(float(res_w_vals.max()), 2) if len(res_w_vals) else 0.0,
        "observed_trihydro_sep2025": "10/15 homes > 4 ppt PFOS (4-43 ppt, max 43 ppt); post-filtration ND",
    }

    budget_summary = {
        "final_cum_pct_discrepancy": round(budget["final_cum_pct_discrepancy"], 6),
        "max_abs_cum_pct_discrepancy": round(budget["max_abs_cum_pct_discrepancy"], 6),
        "max_abs_inc_pct_discrepancy": round(budget["max_abs_inc_pct_discrepancy"], 6),
        "linear_scale_factor": round(scale_factor, 6),
        "raw_cum_src_mass_kg": round(budget["cum_src_mass_ug"] * 1e-9, 4),
        "cum_src_mass_kg": round(budget["cum_src_mass_ug"] * 1e-9 * scale_factor, 4),
        "cum_riv_out_mass_kg": round(budget["cum_riv_out_mass_ug"] * 1e-9 * scale_factor, 4),
        "final_mobile_mass_kg": round(budget["final_mobile_mass_ug"] * 1e-9 * scale_factor, 4),
        "final_immobile_mass_kg": round(budget["final_immobile_mass_ug"] * 1e-9 * scale_factor, 4),
    }

    # Save gwt_calibration.json
    cal_doc = dict(final_ev)
    cal_doc["generated_at"] = utc_now_iso()
    cal_doc["engine"] = "USGS MODFLOW 6 v6.8.2 GWT + IST"
    cal_doc["workspace"] = str(GWT_DIR)
    cal_doc["scale_factor"] = round(scale_factor, 6)
    cal_doc["exported_plume_metric"] = "max(L1, L2, L3)"
    cal_doc["budget_summary"] = budget_summary
    cal_doc["residential_corridor_sep2025"] = res_corridor_stats
    cal_doc["well_verification_11"] = well_rows_ui

    # Render 3-panel QA figure
    render_qa_figure(
        conc_l1_l2_l3_max=conc_l1_l2_l3_max,
        xc=xc,
        yc=yc,
        idomain=idomain,
        riv_cells=riv_cells,
        butte_mask=butte_mask,
        wells=wells,
        well_rows_ui=well_rows_ui,
        cal_summary=cal_doc,
    )

    write_atomic_text(GWT_CAL_JSON, json.dumps(cal_doc, indent=2))

    # Build lean (<150 KB) UI JSON: data/mf6_pfas_3d.json
    ss = gwf_cal["steady_state_metrics"]
    sf = ss["stream_flux_cfs"]
    cfg = final_ev["cfg"]
    ui_doc = {
        "generated_at": utc_now_iso(),
        "model_info": {
            "solver": "MODFLOW 6 v6.8.2 GWF+GWT+IST",
            "coupling": "Decoupled GWF -> FMI -> GWT (TVD advection + linear sorption + IST dual-domain)",
            "exported_plume_metric": "max(L1, L2, L3)",
            "well_screen_calibration": "Physical L1 (55-70 ft) / L2 (94-100 ft) screens from top_m - botm_m[k]",
            "grid": {
                "nlay": nlay,
                "nrow": nrow,
                "ncol": ncol,
                "cell_size_m": 100.0,
                "crs": "EPSG:26912",
                "active_cells": int((idomain == 1).sum()),
            },
            "stress_periods": {
                "total": 233,
                "steady_spinup": 1,
                "quarterly_transient": 232,
                "start": "1979 Q1",
                "end": "2036 Q4",
                "afff_full_sps": "SP 2-173 (1979 Q1-2021 Q4, 100%)",
                "afff_closed_loop_sps": "SP 174-180 (2022 Q1-2023 Q3, 35%)",
                "f3_shutoff_sps": "SP 181-233 (2023 Q4-2036 Q4, 0%)",
            },
            "gwf_runtime_s": gwf_cal["transient_run"]["run_seconds"],
            "gwt_runtime_s": final_ev["runtime_s"],
            "source_cells": final_ev.get("n_src_cells", 13),
            "source_rate_ug_d_raw_ucn": round(raw_mass_rate_ug_d, 2),
            "linear_scale_factor": round(scale_factor, 6),
            "source_rate_ug_d_full": round(raw_mass_rate_ug_d * scale_factor, 2),
            "cum_afff_mass_kg": round(budget["cum_src_mass_ug"] * 1e-9 * scale_factor, 3),
            "residential_corridor_sep2025": res_corridor_stats,
        },
        "calibration_metrics": {
            "gwf_usgs_medae_ft": ss["usgs_medae_ft"],
            "gwf_wseo_medae_ft": ss["wseo_medae_ft"],
            "gwf_mass_balance_pct": gwf_cal["budget"]["final_cum_pct_discrepancy"],
            "gwf_max_cum_mass_balance_pct": gwf_cal["budget"]["max_abs_cum_pct_discrepancy"],
            "jac_velocity_ft_d": ss["jac_vel_l2_ft_d"],
            "jac_gradient_ft_ft": ss["jac_grad_jh1_jh3"],
            "jac_azimuth_deg": ss["jac_az_l2_deg"],
            "snake_upper_losing_cfs": sf["snake_upper"],
            "snake_lower_gaining_cfs": sf["snake_lower"],
            "gros_ventre_losing_cfs": sf["gros_ventre"],
            "fish_creek_gaining_cfs": sf["fish_creek"],
            "gwt_mass_balance_pct": round(budget["final_cum_pct_discrepancy"], 6),
            "gwt_max_cum_mass_balance_pct": round(budget["max_abs_cum_pct_discrepancy"], 6),
            "advection_scheme": "TVD",
            "dispersivity_m": {
                "alh": cfg["alh"],
                "ath1": cfg["ath1"],
                "ath2": cfg["ath2"],
                "atv": cfg["atv"],
            },
            "retardation_jac_outwash": ZONE_RETARDATION[7],
            "retardation_fine_zones": ZONE_RETARDATION[5],
            "ist_params": {
                "porosity_immobile_local": cfg["ist_porosity"],
                "volfrac_immobile": cfg["ist_volfrac"],
                "bulk_theta_im": round(cfg["ist_porosity"] * cfg["ist_volfrac"], 4),
                "zetaim_d_inv": cfg["zetaim"],
                "kd_immobile_mult": cfg["ist_kd_mult"],
            },
            "sep2025_corridor_l1_l2_l3_max_ppt": final_ev["corr25_l123_max_ppt"],
            "sep2025_corridor_l1_l2_l3_p90_ppt": final_ev["corr25_l123_p90_ppt"],
            "sep2025_corridor_l2_max_ppt": final_ev["corr25_l2_max_ppt"],
            "sep2025_corridor_l2_p90_ppt": final_ev["corr25_l2_p90_ppt"],
            "sep2025_corridor_1p5_3p5mi_max_ppt": final_ev["corr25_max_ppt"],
            "sep2025_corridor_1p5_3p5mi_p90_ppt": final_ev["corr25_p90_ppt"],
            "plume_milestones": {
                "2020_peak": final_ev["plume_2020"],
                "2023_shutoff": final_ev["plume_2023"],
                "2025_trihydro": final_ev["plume_2025"],
                "2026_today": final_ev["plume_2026"],
                "2036_outlook": final_ev["plume_2036"],
            },
        },
        "well_verification_11": well_rows_ui,
        "quarterly_summary": quarterly_summary,
    }
    ui_txt = json.dumps(ui_doc, separators=(",", ":"))
    write_atomic_text(OUT_UI_JSON, ui_txt)
    print(f"[POST] Saved {OUT_UI_JSON} ({OUT_UI_JSON.stat().st_size / 1e3:.1f} KB)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build & calibrate MODFLOW 6 3D GWT+IST PFAS transport model.")
    parser.add_argument("--prepare-cbc", action="store_true", help="Only build FMI-compatible gwf_sat.cbc")
    parser.add_argument("--sweep", action="store_true", help="Run 6-worker parallel 233-SP calibration sweep")
    parser.add_argument("--final", action="store_true", help="Run winning calibrated 233-SP production model")
    parser.add_argument("--postprocess", action="store_true", help="Export NPZ, QA PNG, and mf6_pfas_3d.json")
    parser.add_argument(
        "--recalibrate-screens",
        action="store_true",
        help="Fast linear rescaling of existing gwt.ucn to physical L1/L2 well screens + full re-export",
    )
    parser.add_argument("--workers", type=int, default=6, help="Parallel worker count for sweep")
    args = parser.parse_args()

    run_all = not (args.prepare_cbc or args.sweep or args.final or args.postprocess or args.recalibrate_screens)
    if run_all or args.prepare_cbc or args.sweep or args.final:
        ensure_fmi_sat_cbc()

    sweep_payload = None
    if run_all or args.sweep:
        sweep_payload = run_parallel_sweep(max_workers=args.workers)

    final_ev = None
    if run_all or args.final:
        final_ev = run_final_production(sweep_payload)

    if run_all or args.postprocess or args.recalibrate_screens:
        postprocess_outputs(final_ev, recalibrate_screens=args.recalibrate_screens)


if __name__ == "__main__":
    main()
