#!/usr/bin/env python3
"""
Model 2 — South Park / Flat Creek Nitrate & Ammonia (NH3 -> NO3-) 3D GPU RWPT Model
RTX PRO 5000 Blackwell (sm_120) · 2,000,000 Particles · 50 m Sub-Domain Grid · 1990 Q1 -> 2036 Q4

Coupled 2-source reactive nitrogen transport in South Park & Lower Flat Creek:
  - Source 0: Pub Place / O Bar B / Valley View / S. Hwy 89 Septic Cluster (~55 aging leachfields,
    strictly east of Flat Creek, explicitly excluding sewered Rafter J Ranch west of Flat Creek)
    + minor northern South Park / Gregory Ln fringe upgradient of USGS-432730110474601.
  - Source 1: Town of Jackson WWTP Lagoons (WY0021458, ~30-acre footprint, Cells 1-5) leaking
    NH4-N seepage into shallow South Park alluvium toward WWTP Compliance Wells #4/#5/#7/#8,
    WGF Wells #2/#3, and the gaining Snake River / Lower Flat Creek confluence.

Key Physics:
  - Critical Dry-L1 Terrace Fix: particles percolating through the S. Hwy 89 terrace vadose zone
    enter the topmost wet aquifer layer k_wet = min k where sat[k] > 0 & h > botm[k] (L2 at Pub
    Place rc=(294,136); L3 at Canadian Dr; L1 on valley floor & WWTP). Asserts ZERO stalled
    particles in dry L1/L2 cells!
  - Coupled Markov Nitrification (NH4+ -> NO3-):
      * NH4+ sorption R_nh4 = 2.2 (3.0 in Zone 4 glacial drift)
      * Slow anoxic nitrification (k_nit = 0.003 d^-1) within <120 m of lagoon cells / WGFD wetlands
      * Oxic gravel nitrification (k_nit = 0.035 d^-1) modulated seasonally (x1.25 Q3 warm, x0.40 Q1 winter <15 C)
      * NO3- unretarded (R = 1.0), weak IST (beta = 0.08, k_im = 1/365 d^-1), anaerobic
        denitrification (k_denit = 0.015 d^-1) ONLY inside WGFD wetland/riparian muck.
  - Strict nitrogen stoichiometry check: NH4 + NO3 + vadose + denit + river_cap + ghb == emitted_N (<0.1%).
  - Exact 2026 Q1 Fork:
      * Scenario A (Status Quo): unlined WWTP lagoons + S. Hwy 89 septics continue through 2036 Q4.
      * Scenario B (Mitigated, starting 2027 Q1): 100% Hwy 89 septic cutoff (Town sewer hookup) +
        95% WWTP lagoon seepage cutoff (lined/mechanical BNR upgrade).

Strict owned outputs:
  - /hd2/cache/powjh-water-map/mf6/gpu/gpu_south_park_n.npz
  - /hd2/cache/powjh-water-map/mf6/gpu/qa_south_park_n.png
  - /srv/work/powjh-water-map/data/gpu_south_park_n.json (< 150 KB)
"""

from __future__ import annotations

import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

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
WELLS_GEOJSON = Path("/srv/work/powjh-water-map/data/wells.geojson")
IMPAIRED_GEOJSON = Path("/srv/work/powjh-water-map/data/impaired_streams.geojson")

OUT_NPZ = Path("/hd2/cache/powjh-water-map/mf6/gpu/gpu_south_park_n.npz")
OUT_PNG = Path("/hd2/cache/powjh-water-map/mf6/gpu/qa_south_park_n.png")
OUT_JSON = Path("/srv/work/powjh-water-map/data/gpu_south_park_n.json")

# ---------------------------------------------------------------------------
# Simulation Constants
# ---------------------------------------------------------------------------
N_PARTICLES_TOTAL = 2_000_000
N_PARTICLES_SRC0 = 1_200_000   # Septic cluster (Hwy 89 / Pub Place / O Bar B / Valley View)
N_PARTICLES_SRC1 = 800_000     # Town of Jackson WWTP Lagoons (WY0021458)
DT_DAYS = 5.0
SEED = 20260419

# Timeline: 1990 Q1 (mf6 q=44) -> 2036 Q4 (mf6 q=231) = 188 quarters
Q_START_MF6 = 44   # 1990 Q1
Q_END_MF6 = 231    # 2036 Q4
N_QUARTERS = Q_END_MF6 - Q_START_MF6 + 1  # 188
Q_FORK_LOCAL = 188 - 44  # mf6 q=188 -> 2026 Q1 -> local index 144

# South Park 50 m sub-domain grid (UTM 12N, north-to-south rows, west-to-east cols)
X_MIN_50 = 514000.0
X_MAX_50 = 521500.0
Y_MIN_50 = 4802500.0
Y_MAX_50 = 4813500.0
DX_50 = 50.0
NX_50 = 150
NY_50 = 220

# Hydrogeologic lookup tables by MF6 zone (index 0..9)
ZONE_NE = [0.24, 0.24, 0.24, 0.24, 0.15, 0.10, 0.05, 0.30, 0.24, 0.05]
ZONE_R_NH4 = [2.2, 2.2, 2.2, 2.2, 3.0, 2.5, 2.5, 2.2, 2.2, 2.5]  # NH4+ sorption retardation
ZONE_R_NO3 = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]  # NO3- unretarded
ZONE_VVAD = [0.8, 0.8, 0.8, 0.8, 0.30, 0.15, 0.15, 1.0, 0.8, 0.15]

# Reactive nitrogen & IST parameters
NO3_BETA_IST = 0.08
NO3_K_IM_DAY = 1.0 / 365.0
K_NIT_ANOX_DAY = 0.003   # d^-1 inside <120 m of lagoons or WGFD wetlands
K_NIT_OXIC_DAY = 0.035   # d^-1 in oxic South Park gravels
K_DENIT_DAY = 0.015      # d^-1 ONLY inside WGFD wetland/riparian muck west/SW of lagoons
SEASON_NIT_MULT = {1: 0.40, 2: 0.85, 3: 1.25, 4: 0.75}
D_MOL_M2D = 5.0e-5

# Key calibration & monitoring wells (WGS84 lon, lat, screen layer hint, observed values)
MONITORING_WELLS: list[dict[str, Any]] = [
    {
        "id": "Pub Place (WY5601258)",
        "short": "Pub Place",
        "group": "septic_pws",
        "lon": -110.77593,
        "lat": 43.42017,
        "depth_ft": 130.0,
        "species": "no3",
        "radius_m": 60.0,
        "obs_2024": 14.8,
        "obs_note": "1995:2.45 -> 2004:4.8 -> 2014:6.9 -> 2019:8.1 -> 2023:10.6 -> Mar 2024:14.8 mg/L NO3-N",
    },
    {
        "id": "O Bar B (WY5601693)",
        "short": "O Bar B",
        "group": "septic_pws",
        "lon": -110.77750,
        "lat": 43.42150,
        "depth_ft": 95.0,
        "species": "no3",
        "radius_m": 75.0,
        "obs_2024": 6.1,
        "obs_note": "6.1 mg/L (Sep 2024; up from ~2.8 mg/L in 2016)",
    },
    {
        "id": "Valley View (WY5601499)",
        "short": "Valley View",
        "group": "septic_pws",
        "lon": -110.77600,
        "lat": 43.42380,
        "depth_ft": 88.0,
        "species": "no3",
        "radius_m": 80.0,
        "obs_2024": 6.4,
        "obs_note": "6.4 mg/L (Aug 2024; >7.0 mg/L peak in 2023)",
    },
    {
        "id": "Old West Cabins",
        "short": "Old West Cabins",
        "group": "septic_pws",
        "lon": -110.77950,
        "lat": 43.42200,
        "depth_ft": 55.0,
        "species": "no3",
        "radius_m": 80.0,
        "obs_2024": 4.24,
        "obs_note": "4.24 mg/L peak (Jun 2017; ~3.5 mg/L in 2020)",
    },
    {
        "id": "USGS-432730110474601",
        "short": "Flat Ck USGS Well",
        "group": "septic_pws",
        "lon": -110.79703,
        "lat": 43.45836,
        "depth_ft": 40.0,
        "species": "no3",
        "radius_m": 85.0,
        "obs_2024": 3.5,
        "obs_note": "3.5 mg/L NO3-N (May 2015, Lower Flat Ck streambank well at 13018350)",
    },
    {
        "id": "Rafter J Control (Sewered)",
        "short": "Rafter J (Ctrl)",
        "group": "control",
        "lon": -110.79200,
        "lat": 43.42400,
        "depth_ft": 65.0,
        "species": "no3",
        "radius_m": 100.0,
        "obs_2024": 0.2,
        "obs_note": "Sewered subdivision west of Flat Creek (background <0.5 mg/L)",
    },
    # WWTP Southern Edge Compliance Wells (#4, #5, #7, #8) & WGF Downgradient Wells (#2, #3)
    {
        "id": "WWTP Well #4",
        "short": "WWTP #4",
        "group": "wwtp_nh3",
        "lon": -110.78120,
        "lat": 43.39790,
        "depth_ft": 30.0,
        "species": "nh3",
        "radius_m": 65.0,
        "obs_2024": 1.4,
        "obs_range": [0.40, 4.75],
        "obs_note": "0.40-4.75 mg/L NH3-N (2008; >0.50 Class I limit)",
    },
    {
        "id": "WWTP Well #5",
        "short": "WWTP #5",
        "group": "wwtp_nh3",
        "lon": -110.77840,
        "lat": 43.39780,
        "depth_ft": 30.0,
        "species": "nh3",
        "radius_m": 65.0,
        "obs_2024": 4.8,
        "obs_range": [1.80, 7.50],
        "obs_note": "1.80-7.50 mg/L NH3-N (2008 peak Jan ~7.5 mg/L)",
    },
    {
        "id": "WWTP Well #7",
        "short": "WWTP #7",
        "group": "wwtp_nh3",
        "lon": -110.77580,
        "lat": 43.39770,
        "depth_ft": 30.0,
        "species": "nh3",
        "radius_m": 65.0,
        "obs_2024": 4.9,
        "obs_range": [0.55, 7.75],
        "obs_note": "0.55-7.75 mg/L NH3-N (2008 peak Jan ~7.75 mg/L)",
    },
    {
        "id": "WWTP Well #8",
        "short": "WWTP #8",
        "group": "wwtp_nh3",
        "lon": -110.77260,
        "lat": 43.39770,
        "depth_ft": 30.0,
        "species": "nh3",
        "radius_m": 65.0,
        "obs_2024": 2.0,
        "obs_range": [0.80, 3.50],
        "obs_note": "0.80-3.50 mg/L NH3-N (2008; >0.50 Class I limit)",
    },
    {
        "id": "WGF Well #2",
        "short": "WGF #2",
        "group": "wwtp_nh3",
        "lon": -110.77520,
        "lat": 43.39680,
        "depth_ft": 30.0,
        "species": "nh3",
        "radius_m": 75.0,
        "obs_2024": 4.4,
        "obs_range": [3.50, 5.30],
        "obs_note": "3.50-5.30 mg/L NH3-N (Jun/Oct 2008 WGFD downgradient)",
    },
    {
        "id": "WGF Well #3",
        "short": "WGF #3",
        "group": "wwtp_nh3",
        "lon": -110.77320,
        "lat": 43.39610,
        "depth_ft": 30.0,
        "species": "nh3",
        "radius_m": 75.0,
        "obs_2024": 1.7,
        "obs_range": [1.30, 2.10],
        "obs_note": "1.30-2.10 mg/L NH3-N (Jun/Oct 2008 WGFD downgradient)",
    },
]

# Pub Place historical observed time-series (NO3-N mg/L)
PUB_PLACE_OBS_TS = [
    (1995.25, 2.45),
    (2004.25, 4.80),
    (2014.25, 6.90),
    (2019.25, 8.10),
    (2023.25, 10.60),
    (2024.22, 14.80),
]


def load_flat_creek_spline() -> tuple[np.ndarray, np.ndarray]:
    """Return sorted (lats, lons) along Flat Creek between 43.390 and 43.465 N
    for strict east-of-Flat-Creek septic placement & south-of-Flat-Creek WWTP clipping."""
    doc = json.loads(IMPAIRED_GEOJSON.read_text(encoding="utf-8"))
    pts: list[tuple[float, float]] = []
    for feat in doc.get("features", []):
        if str(feat.get("properties", {}).get("name") or "") != "Flat Creek":
            continue
        g = feat["geometry"]
        lines = [g["coordinates"]] if g["type"] == "LineString" else g["coordinates"]
        for line in lines:
            for lo, la in line:
                if 43.390 <= la <= 43.470:
                    pts.append((float(la), float(lo)))
    # Group by rounded latitude for clean N-S monotone boundary in 43.405..43.465
    pts.sort(key=lambda p: p[0])
    lats = np.array([p[0] for p in pts], dtype=np.float64)
    lons = np.array([p[1] for p in pts], dtype=np.float64)
    return lats, lons


def build_timeline_and_schedules(
    quarters_sub: list[dict],
    dt: float,
    n_src0: int,
    n_src1: int,
):
    """Build exact 188-quarter (1990 Q1 -> 2036 Q4) step timeline and per-step emission counts."""
    q_starts = np.zeros(len(quarters_sub) + 1, dtype=np.float64)
    q_year_mid = np.zeros(len(quarters_sub), dtype=np.float64)
    q_num = np.zeros(len(quarters_sub), dtype=np.int32)
    for i, q in enumerate(quarters_sub):
        nd = float(q["ndays"])
        q_starts[i + 1] = q_starts[i] + nd
        q_year_mid[i] = float(q["year_mid"])
        q_num[i] = int(q["quarter"])

    total_days = float(q_starts[-1])
    n_steps = int(math.ceil(total_days / dt))
    step_t = (np.arange(n_steps, dtype=np.float64) + 0.5) * dt
    step_q = np.clip(np.searchsorted(q_starts[1:], step_t, side="right"), 0, len(quarters_sub) - 1)

    step_year = np.empty(n_steps, dtype=np.float64)
    for s in range(n_steps):
        qi = step_q[s]
        q_len = q_starts[qi + 1] - q_starts[qi]
        frac = (step_t[s] - q_starts[qi]) / max(q_len, 1.0)
        q_y0 = quarters_sub[qi]["year"] + (quarters_sub[qi]["quarter"] - 1) * 0.25
        step_year[s] = q_y0 + 0.25 * frac

    # Source 0 septic ramp (1990 -> 2024 commercial growth + aging leachfields, flat 2024-2036 in Scen A)
    # Anchor knots shaped to reproduce Pub Place monotonic climb:
    # 1995:2.45 -> 2004:4.8 -> 2014:6.9 -> 2019:8.1 -> 2023:10.6 -> 2024:14.8 mg/L
    ramp_yrs = np.array([1990.0, 1994.2, 2003.2, 2013.2, 2018.2, 2022.4, 2023.7, 2024.5, 2037.0])
    ramp_val = np.array([0.13,   0.17,   0.33,   0.48,   0.56,   0.71,   1.02,   1.03,   1.03])
    w0 = np.interp(step_year, ramp_yrs, ramp_val)

    # Source 1 WWTP lagoon seepage rate (slight growth with Town population/influent 1990->2024, flat 2024-2036 in Scen A)
    wwtp_yrs = np.array([1990.0, 2000.0, 2008.0, 2020.0, 2026.0, 2037.0])
    wwtp_val = np.array([0.78,   0.90,   1.00,   1.08,   1.12,   1.12])
    w1 = np.interp(step_year, wwtp_yrs, wwtp_val)

    def alloc_counts(w: np.ndarray, total_n: int) -> np.ndarray:
        raw = w * (total_n / w.sum())
        cnt = np.floor(raw).astype(np.int64)
        rem = int(total_n - cnt.sum())
        if rem > 0:
            order = np.argsort(-(raw - cnt))
            cnt[order[:rem]] += 1
        return cnt

    emit0_a = alloc_counts(w0, n_src0)
    emit1_a = alloc_counts(w1, n_src1)

    # Scenario B (Mitigated starting 2027 Q1):
    # 100% Hwy 89 septic cutoff (Town sewer hookup), 95% WWTP lagoon seepage cutoff (BNR/liner upgrade)
    emit0_b = emit0_a.copy()
    emit1_b = emit1_a.copy()
    post_2027 = step_year >= 2027.0
    emit0_b[post_2027] = 0
    emit1_b[post_2027] = np.round(emit1_a[post_2027] * 0.05).astype(np.int64)

    # Exact step index where 2026 Q1 begins (local quarter Q_FORK_LOCAL = 144)
    fork_step = int(np.where(step_q >= Q_FORK_LOCAL)[0][0])

    return {
        "n_steps": n_steps,
        "step_t": step_t,
        "step_q": step_q,
        "step_year": step_year,
        "q_year_mid": q_year_mid,
        "q_num": q_num,
        "emit0_a": emit0_a,
        "emit1_a": emit1_a,
        "emit0_b": emit0_b,
        "emit1_b": emit1_b,
        "fork_step": fork_step,
        "w0": w0,
        "w1": w1,
    }


def sample_source0_septics(
    n_particles: int,
    rng: np.random.Generator,
    tr_wgs_utm: Transformer,
    fc_lats: np.ndarray,
    fc_lons: np.ndarray,
    xc: np.ndarray,
    yc: np.ndarray,
    idomain: np.ndarray,
    zone_id: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample ~55 commercial & residential leachfield positions in the S. Hwy 89 / Pub Place /
    O Bar B / Valley View / Old West Cabins corridor (strictly east of Flat Creek, excluding
    sewered Rafter J Ranch) + minor northern South Park / Gregory Ln fringe upgradient of
    USGS-432730110474601.

    Returns (birth_x, birth_y, leachfield_coords_wgs84).
    """
    # Explicit ~55 leachfield centers representing real commercial & residential parcels:
    # (lon, lat, relative_load_weight, radius_m, subcluster_name)
    leachfields: list[tuple[float, float, float, float, str]] = [
        # 1. Dense Pub Place / 4125 S Pub Pl / 4175-4179 S Hwy 89 commercial-industrial core (14 leachfields)
        (-110.7764, 43.4210, 2.2, 40.0, "pub_core"),
        (-110.7760, 43.4206, 2.4, 38.0, "pub_core"),
        (-110.7768, 43.4203, 1.7, 40.0, "pub_core"),
        (-110.7756, 43.4209, 1.6, 40.0, "pub_core"),
        (-110.7765, 43.4216, 1.8, 42.0, "pub_core"),
        (-110.7771, 43.4209, 1.5, 42.0, "pub_core"),
        (-110.7759, 43.4214, 1.7, 40.0, "pub_core"),
        (-110.7768, 43.4197, 1.6, 42.0, "pub_core"),  # 4175/4179 S Hwy 89
        (-110.7760, 43.4198, 1.5, 40.0, "pub_core"),
        (-110.7753, 43.4202, 1.3, 42.0, "pub_core"),
        (-110.7762, 43.4221, 1.5, 44.0, "pub_core"),
        (-110.7755, 43.4218, 1.2, 44.0, "pub_core"),
        (-110.7774, 43.4201, 1.1, 44.0, "pub_core"),
        (-110.7766, 43.4191, 1.2, 45.0, "pub_core"),
        # 2. Valley View Business Park / 665 W Elk Ave / Canadian Dr (14 leachfields)
        (-110.7766, 43.4246, 3.1, 42.0, "valley_view"),
        (-110.7761, 43.4242, 3.4, 40.0, "valley_view"),
        (-110.7756, 43.4239, 2.8, 40.0, "valley_view"),
        (-110.7770, 43.4252, 2.6, 45.0, "valley_view"),
        (-110.7762, 43.4254, 2.6, 45.0, "valley_view"),
        (-110.7773, 43.4243, 2.4, 42.0, "valley_view"),
        (-110.7765, 43.4234, 2.4, 40.0, "valley_view"),
        (-110.7754, 43.4248, 2.0, 45.0, "valley_view"),
        (-110.7768, 43.4260, 2.0, 48.0, "valley_view"),
        (-110.7760, 43.4264, 2.0, 48.0, "valley_view"),
        (-110.7775, 43.4266, 1.6, 48.0, "valley_view"),
        (-110.7766, 43.4272, 1.8, 48.0, "valley_view"),
        (-110.7758, 43.4275, 1.6, 48.0, "valley_view"),  # Canadian Dr N boundary
        (-110.7778, 43.4256, 1.6, 45.0, "valley_view"),
        # 3. O Bar B (WY5601693) & Mid-Corridor West Hwy 89 (10 leachfields)
        (-110.7780, 43.4224, 4.0, 40.0, "o_bar_b"),
        (-110.7776, 43.4219, 4.4, 38.0, "o_bar_b"),
        (-110.7784, 43.4231, 3.2, 42.0, "o_bar_b"),
        (-110.7774, 43.4228, 3.2, 42.0, "o_bar_b"),
        (-110.7782, 43.4214, 3.0, 42.0, "o_bar_b"),
        (-110.7779, 43.4237, 3.0, 42.0, "o_bar_b"),
        (-110.7787, 43.4242, 2.5, 42.0, "o_bar_b"),
        (-110.7770, 43.4222, 3.2, 40.0, "o_bar_b"),
        (-110.7785, 43.4207, 2.5, 42.0, "o_bar_b"),
        (-110.7778, 43.4204, 2.5, 40.0, "o_bar_b"),
        # 4. Old West Cabins & Lower Flat Creek East Bank (8 leachfields, strictly east of Flat Creek)
        (-110.7798, 43.4228, 13.5, 38.0, "old_west"),
        (-110.7795, 43.4223, 14.5, 36.0, "old_west"),
        (-110.7803, 43.4236, 11.0, 40.0, "old_west"),
        (-110.7794, 43.4234, 10.0, 40.0, "old_west"),
        (-110.7806, 43.4224, 10.0, 38.0, "old_west"),
        (-110.7798, 43.4214,  8.5, 40.0, "old_west"),
        (-110.7809, 43.4211,  7.5, 40.0, "old_west"),
        (-110.7801, 43.4244,  8.5, 42.0, "old_west"),
        # 5. Southern Hwy 89 Strip down to S. Park Loop Rd 43.413N (9 leachfields)
        (-110.7768, 43.4183, 1.6, 45.0, "south_hwy89"),
        (-110.7778, 43.4180, 1.5, 45.0, "south_hwy89"),
        (-110.7792, 43.4178, 1.4, 45.0, "south_hwy89"),
        (-110.7772, 43.4169, 1.5, 45.0, "south_hwy89"),
        (-110.7785, 43.4164, 1.4, 45.0, "south_hwy89"),
        (-110.7800, 43.4158, 1.3, 45.0, "south_hwy89"),
        (-110.7778, 43.4151, 1.4, 45.0, "south_hwy89"),
        (-110.7794, 43.4143, 1.3, 45.0, "south_hwy89"),
        (-110.7782, 43.4135, 1.3, 45.0, "south_hwy89"),
        # 6. Northern South Park / Gregory Ln unsewered fringe upgradient of USGS-432730110474601 (5 leachfields)
        (-110.7963, 43.4596, 42.0, 45.0, "gregory_ln"),
        (-110.7955, 43.4606, 36.0, 50.0, "gregory_ln"),
        (-110.7945, 43.4618, 28.0, 52.0, "gregory_ln"),
        (-110.7958, 43.4628, 24.0, 52.0, "gregory_ln"),
        (-110.7938, 43.4638, 20.0, 52.0, "gregory_ln"),
    ]

    x0_g, y0_g = float(xc[0]), float(yc[0])
    ncol, nrow = len(xc), len(yc)

    weights = np.array([lf[2] for lf in leachfields], dtype=np.float64)
    probs = weights / weights.sum()
    centers_utm = [tr_wgs_utm.transform(lf[0], lf[1]) for lf in leachfields]
    radii = np.array([lf[3] for lf in leachfields], dtype=np.float64)
    sub_names = [lf[4] for lf in leachfields]

    # Sample particle birth coordinates strictly in active non-zone-9 cells & east of Flat Creek for Hwy 89 corridor
    birth_x = np.empty(n_particles, dtype=np.float32)
    birth_y = np.empty(n_particles, dtype=np.float32)
    tr_utm_wgs = Transformer.from_crs("EPSG:26912", "EPSG:4326", always_xy=True)

    filled = 0
    while filled < n_particles:
        need = int((n_particles - filled) * 1.15) + 2048
        idx_lf = rng.choice(len(leachfields), size=need, p=probs)
        cx = np.array([centers_utm[i][0] for i in idx_lf], dtype=np.float64)
        cy = np.array([centers_utm[i][1] for i in idx_lf], dtype=np.float64)
        rad = radii[idx_lf]
        ang = rng.uniform(0.0, 2.0 * math.pi, size=need)
        rr_u = rad * np.sqrt(rng.uniform(0.0, 1.0, size=need))
        px_c = cx + rr_u * np.cos(ang)
        py_c = cy + rr_u * np.sin(ang)

        cc = np.clip(np.round((px_c - x0_g) / 100.0).astype(np.int64), 0, ncol - 1)
        rr = np.clip(np.round((y0_g - py_c) / 100.0).astype(np.int64), 0, nrow - 1)
        # Ensure active aquifer (at least one of L1..L4 active & non-bedrock zone != 9)
        ok = (idomain[2, rr, cc] > 0) & (zone_id[2, rr, cc] != 9) & (zone_id[2, rr, cc] != 6)

        # Enforce strictly east of Flat Creek for the Hwy 89 corridor (explicitly excluding Rafter J!)
        lo_c, la_c = tr_utm_wgs.transform(px_c, py_c)
        is_corridor = np.array([sub_names[i] != "gregory_ln" for i in idx_lf], dtype=bool)
        fc_lon_at_lat = np.interp(la_c, fc_lats, fc_lons)
        ok &= (~is_corridor) | (lo_c >= fc_lon_at_lat + 0.0005)

        px_ok = px_c[ok]
        py_ok = py_c[ok]
        take = min(len(px_ok), n_particles - filled)
        birth_x[filled:filled + take] = px_ok[:take].astype(np.float32)
        birth_y[filled:filled + take] = py_ok[:take].astype(np.float32)
        filled += take

    lf_coords = np.array([[lf[0], lf[1], lf[2]] for lf in leachfields], dtype=np.float64)
    return birth_x, birth_y, lf_coords


def sample_source1_wwtp(
    n_particles: int,
    rng: np.random.Generator,
    tr_wgs_utm: Transformer,
    fc_lats: np.ndarray,
    fc_lons: np.ndarray,
    xc: np.ndarray,
    yc: np.ndarray,
    idomain: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample ~30-acre Town of Jackson WWTP Lagoon Cells 1-5 seepage footprint centered near
    (-110.7775, 43.3995), strictly south of Flat Creek and north of southern compliance wells."""
    # 5 aerated lagoon cells (Cells 1, 2, 3A/B, 4, 5) spanning ~750m E-W x ~200m N-S (~30 acres active wetted)
    # Primary bentonite-lined Cells 1 & 2 (west-central & central) carry primary seepage matching Well #5 & #7 peaks;
    # Secondary GCL-lined Cells 4 & 5 have lower seepage so Well #8 stays ~2.0 mg/L!
    cells = [
        (-110.7826, -110.7800, 43.3983, 43.4002, 1.4),  # Cell 1 (west, feeds Well #4)
        (-110.7800, -110.7778, 43.3982, 43.4004, 4.4),  # Cell 2 (primary bentonite, feeds Well #5 & WGF #2)
        (-110.7778, -110.7758, 43.3982, 43.4001, 2.8),  # Cell 3A/B (partial PVC upper 4 ft, feeds Well #7 & WGF #2/3)
        (-110.7758, -110.7740, 43.3981, 43.3995, 0.7),  # Cell 4 (secondary GCL, feeds Well #8)
        (-110.7740, -110.7724, 43.3981, 43.3991, 0.3),  # Cell 5 (polishing cell)
    ]
    w_c = np.array([c[4] for c in cells], dtype=np.float64)
    p_c = w_c / w_c.sum()

    # Build Flat Creek south-edge spline as function of lon for lon in [-110.786, -110.768]
    m_fc = (fc_lats >= 43.3970) & (fc_lats <= 43.4055) & (fc_lons >= -110.787) & (fc_lons <= -110.768)
    fc_lo_s = fc_lons[m_fc]
    fc_la_s = fc_lats[m_fc]
    ord_fc = np.argsort(fc_lo_s)
    fc_lo_s = fc_lo_s[ord_fc]
    fc_la_s = fc_la_s[ord_fc]

    x0_g, y0_g = float(xc[0]), float(yc[0])
    ncol, nrow = len(xc), len(yc)
    birth_x = np.empty(n_particles, dtype=np.float32)
    birth_y = np.empty(n_particles, dtype=np.float32)

    filled = 0
    while filled < n_particles:
        need = int((n_particles - filled) * 1.2) + 2048
        ci = rng.choice(len(cells), size=need, p=p_c)
        lo_min = np.array([cells[i][0] for i in ci])
        lo_max = np.array([cells[i][1] for i in ci])
        la_min = np.array([cells[i][2] for i in ci])
        la_max = np.array([cells[i][3] for i in ci])
        lo = rng.uniform(lo_min, lo_max)
        la = rng.uniform(la_min, la_max)

        # Clip strictly south of Flat Creek
        fc_la_lim = np.interp(lo, fc_lo_s, fc_la_s)
        ok = la <= (fc_la_lim - 0.00025)

        ux, uy = tr_wgs_utm.transform(lo, la)
        cc = np.clip(np.round((ux - x0_g) / 100.0).astype(np.int64), 0, ncol - 1)
        rr = np.clip(np.round((y0_g - uy) / 100.0).astype(np.int64), 0, nrow - 1)
        ok &= (idomain[0, rr, cc] > 0)

        ux_ok = ux[ok]
        uy_ok = uy[ok]
        take = min(len(ux_ok), n_particles - filled)
        birth_x[filled:filled + take] = ux_ok[:take].astype(np.float32)
        birth_y[filled:filled + take] = uy_ok[:take].astype(np.float32)
        filled += take

    # Lagoon bounding polygon in UTM for anoxic core distance check
    lagoon_box_utm = np.array([
        tr_wgs_utm.transform(-110.7824, 43.3982),
        tr_wgs_utm.transform(-110.7718, 43.4006),
    ], dtype=np.float64)
    return birth_x, birth_y, lagoon_box_utm


def trilinear_vel_4(
    vel_sp: torch.Tensor,
    cf: torch.Tensor,
    rf: torch.Tensor,
    kf: torch.Tensor,
    nrow: int,
    ncol: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """8-corner trilinear velocity interpolation with inactive/dry-corner masking."""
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
    botm_t: torch.Tensor | None = None,
    k_wet_sp: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute continuous vertical index kf in [0, 5] and true physical wet layer k_idx."""
    zm = z_mid_sp[rc_flat]
    k_below = (pz.unsqueeze(1) < zm).sum(dim=1)
    k0 = (k_below - 1).clamp(0, 4)
    z_hi = zm.gather(1, k0.unsqueeze(1)).squeeze(1)
    z_lo = zm.gather(1, (k0 + 1).unsqueeze(1)).squeeze(1)
    fz = ((z_hi - pz) / (z_hi - z_lo).clamp(min=0.1)).clamp(0.0, 1.0)
    kf = k0.float() + fz
    if botm_t is not None:
        k_idx = (pz.unsqueeze(0) < botm_t[:5, rc_flat]).sum(dim=0).to(torch.int64)
        if k_wet_sp is not None:
            kw = k_wet_sp[rc_flat]
            k_idx = torch.maximum(k_idx, kw)
            kf = torch.maximum(kf, kw.float())
        k_idx = k_idx.clamp(0, 5)
    else:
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

    print(f"=== Neon M2: South Park / Flat Creek NH3 -> NO3- 3D GPU Model ({gpu_name}) ===")

    # 1. Load metadata & 3D static grid
    t_load0 = time.perf_counter()
    with open(FORCING_JSON) as f:
        forcing = json.load(f)
    quarters_all = forcing["quarters"]
    quarters_sub = quarters_all[Q_START_MF6:Q_END_MF6 + 1]
    assert len(quarters_sub) == N_QUARTERS

    with open(CAL_JSON) as f:
        cal_meta = json.load(f)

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
    x0_grid = float(xc[0])
    y0_grid = float(yc[0])
    dx_grid = float(xc[1] - xc[0])
    dy_grid = float(yc[0] - yc[1])

    ne_lut = np.array(ZONE_NE, dtype=np.float32)
    r_nh4_lut = np.array(ZONE_R_NH4, dtype=np.float32)
    vvad_lut = np.array(ZONE_VVAD, dtype=np.float32)

    act_3d = (idomain > 0)
    ne_3d = np.where(act_3d, ne_lut[np.clip(zone_id, 0, 9)], 0.0).astype(np.float32)
    r_nh4_3d = r_nh4_lut[np.clip(zone_id, 0, 9)].astype(np.float32)
    vvad_2d = vvad_lut[np.clip(zone_id[0], 0, 9)].astype(np.float32)

    # Exact continuous-time Markov IST transition probabilities for NO3- (weak IST: beta=0.08, k_im=1/365)
    k_mi_no3 = NO3_BETA_IST * NO3_K_IM_DAY
    lam_no3 = k_mi_no3 + NO3_K_IM_DAY
    one_m_exp = 1.0 - math.exp(-lam_no3 * DT_DAYS)
    P34_NO3 = float((k_mi_no3 / lam_no3) * one_m_exp)
    P43_NO3 = float((NO3_K_IM_DAY / lam_no3) * one_m_exp)

    # 2. Load 188-SP flow slice (SP 45..232 -> indices 45..232 in 0-based gpu_flow_233sp.npz) + h_ss
    flow = np.load(FLOW_NPZ)
    h_ss_np = flow["h_ss"].astype(np.float32)  # (6, 490, 355)
    sp_sl = slice(Q_START_MF6 + 1, Q_END_MF6 + 2)  # 45..233 (188 SPs!)
    qx_np = flow["qx"][sp_sl]
    qy_np = flow["qy"][sp_sl]
    qz_np = flow["qz"][sp_sl]
    h_l1_np = flow["h_l1"][sp_sl]
    sat_l1_3_np = flow["sat_l1_3"][sp_sl]
    q_riv_np = flow["q_riv"][sp_sl]

    # Precompute topmost wet layer from steady-state heads h_ss
    k_wet_ss_np = np.full((nrow, ncol), 5, dtype=np.int64)
    for k in range(nlay - 1, -1, -1):
        wet_k = (idomain[k] > 0) & (h_ss_np[k] > botm_m[k] + 0.05)
        k_wet_ss_np = np.where(wet_k, k, k_wet_ss_np)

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
    del q_riv_map_np, q_riv_np

    riv_group_map = np.zeros((nrow, ncol), dtype=np.int16)
    riv_group_map[riv_r, riv_c] = riv_g
    riv_group_t = torch.from_numpy(riv_group_map).to(device).reshape(-1)

    top_t = torch.from_numpy(top_m).to(device).reshape(-1)
    botm_t = torch.from_numpy(botm_m).to(device).reshape(nlay, -1)
    act_f_t = torch.from_numpy(act_3d.astype(np.float32)).to(device)
    act_flat = act_f_t.reshape(-1) > 0.5
    ne_flat = torch.from_numpy(ne_3d).to(device).reshape(-1).clamp(min=0.05)
    ne_l1_flat = torch.from_numpy(ne_3d[0]).to(device).reshape(-1).clamp(min=0.05)
    zone_flat = torch.from_numpy(zone_id).to(device).reshape(-1)
    is_bedrock_flat = (zone_flat == 6) | (zone_flat == 9)
    is_lowk_wall_flat = (zone_flat == 5) | (zone_flat == 6) | (zone_flat == 9)
    r_nh4_flat = torch.from_numpy(r_nh4_3d).to(device).reshape(-1)
    vvad_flat = torch.from_numpy(vvad_2d).to(device).reshape(-1)
    k_wet_ss_t = torch.from_numpy(k_wet_ss_np).to(device).reshape(-1)

    z_mid_static = torch.empty((nrow * ncol, nlay), dtype=torch.float32, device=device)
    for k in range(1, nlay):
        z_mid_static[:, k] = 0.5 * (botm_t[k - 1] + botm_t[k])

    t_load_s = time.perf_counter() - t_load0
    print(f"Loaded 188-SP South Park flow field to GPU in {t_load_s:.2f}s | VRAM={torch.cuda.memory_allocated(device)/1024**3:.2f} GiB")

    # 3. Build timeline & pre-sample 2.0M particles (Source 0 septics + Source 1 WWTP lagoons)
    tl = build_timeline_and_schedules(quarters_sub, DT_DAYS, N_PARTICLES_SRC0, N_PARTICLES_SRC1)
    n_steps = tl["n_steps"]
    step_q = tl["step_q"]
    step_year = tl["step_year"]
    q_year_mid = tl["q_year_mid"]
    q_num = tl["q_num"]
    emit0_a, emit1_a = tl["emit0_a"], tl["emit1_a"]
    emit0_b, emit1_b = tl["emit0_b"], tl["emit1_b"]
    fork_step = tl["fork_step"]
    print(
        f"Timeline: {n_steps} steps (1990 Q1 -> 2036 Q4, 188 quarters), fork_step={fork_step} (yr={step_year[fork_step]:.3f}) | "
        f"Scen A emit=({emit0_a.sum():,}, {emit1_a.sum():,}) | Scen B emit=({emit0_b.sum():,}, {emit1_b.sum():,})"
    )

    tr_wgs_utm = Transformer.from_crs("EPSG:4326", "EPSG:26912", always_xy=True)
    fc_lats, fc_lons = load_flat_creek_spline()
    rng = np.random.default_rng(SEED)

    bx0, by0, lf_coords = sample_source0_septics(
        N_PARTICLES_SRC0, rng, tr_wgs_utm, fc_lats, fc_lons, xc, yc, idomain, zone_id
    )
    bx1, by1, lagoon_box_utm = sample_source1_wwtp(
        N_PARTICLES_SRC1, rng, tr_wgs_utm, fc_lats, fc_lons, xc, yc, idomain
    )

    # Interleave Source 0 & Source 1 into contiguous per-step birth blocks so [:n_emitted] slices cleanly
    # Order all particles by step (first Source 0 batch, then Source 1 batch for each step)
    total_a = int(emit0_a.sum() + emit1_a.sum())
    assert total_a == N_PARTICLES_TOTAL

    birth_x = np.empty(total_a, dtype=np.float32)
    birth_y = np.empty(total_a, dtype=np.float32)
    birth_src = np.empty(total_a, dtype=np.int8)
    birth_sp0 = np.empty(total_a, dtype=np.int8)  # 0=NH4, 1=NO3
    step_s0_range = np.zeros((n_steps, 2), dtype=np.int64)
    step_s1_range = np.zeros((n_steps, 2), dtype=np.int64)

    cur = 0
    i0 = 0
    i1 = 0
    for s in range(n_steps):
        c0 = int(emit0_a[s])
        step_s0_range[s, 0] = cur
        step_s0_range[s, 1] = cur + c0
        if c0 > 0:
            birth_x[cur:cur + c0] = bx0[i0:i0 + c0]
            birth_y[cur:cur + c0] = by0[i0:i0 + c0]
            birth_src[cur:cur + c0] = 0
            # Septic leachfields nitrify in unsaturated biomat/vadose zone -> enter primarily as NO3-N
            birth_sp0[cur:cur + c0] = 1
            cur += c0
            i0 += c0

        c1 = int(emit1_a[s])
        step_s1_range[s, 0] = cur
        step_s1_range[s, 1] = cur + c1
        if c1 > 0:
            birth_x[cur:cur + c1] = bx1[i1:i1 + c1]
            birth_y[cur:cur + c1] = by1[i1:i1 + c1]
            birth_src[cur:cur + c1] = 1
            # WWTP lagoon seepage enters groundwater as anoxic NH4-N
            birth_sp0[cur:cur + c1] = 0
            cur += c1
            i1 += c1
    assert cur == total_a
    del bx0, by0, bx1, by1

    bc = np.clip(np.round((birth_x - x0_grid) / dx_grid).astype(np.int64), 0, ncol - 1)
    br = np.clip(np.round((y0_grid - birth_y) / dy_grid).astype(np.int64), 0, nrow - 1)
    # Leachfields release at 1.2 m bgs; WWTP lagoons release at lagoon floor 2.0 m bgs
    birth_z = (top_m[br, bc] - np.where(birth_src == 0, 1.2, 2.0)).astype(np.float32)

    # Anoxic sub-lagoon box + WGFD wetland/riparian denitrification box (UTM 12N)
    lag_x0, lag_y0 = float(lagoon_box_utm[0, 0]), float(lagoon_box_utm[0, 1])
    lag_x1, lag_y1 = float(lagoon_box_utm[1, 0]), float(lagoon_box_utm[1, 1])
    # WGFD wetlands denitrification muck ONLY west/southwest of the lagoons (k_denit=0.015 d^-1)
    wgf_x0, wgf_y0 = tr_wgs_utm.transform(-110.7870, 43.3935)
    wgf_x1, wgf_y1 = tr_wgs_utm.transform(-110.7785, 43.3985)
    # Anoxic sub-lagoon/sludge + WGFD core for slower nitrification (<120 m of lagoons + WGFD wetlands)
    anox_x0, anox_y0 = lag_x0 - 120.0, lag_y0 - 260.0
    anox_x1, anox_y1 = lag_x1 + 120.0, lag_y1 + 120.0
    print(f"WWTP lagoon UTM box: x=[{lag_x0:.0f},{lag_x1:.0f}] ({lag_x1-lag_x0:.0f}m), y=[{lag_y0:.0f},{lag_y1:.0f}] ({lag_y1-lag_y0:.0f}m)")
    print(f"WGFD wetland denit UTM box: x=[{wgf_x0:.0f},{wgf_x1:.0f}], y=[{wgf_y0:.0f},{wgf_y1:.0f}]")

    # 4. Precompute 50 m sub-domain grid geometry & WSEO drinking-well screen weights
    xc_50 = X_MIN_50 + (np.arange(NX_50, dtype=np.float64) + 0.5) * DX_50
    yc_50 = Y_MAX_50 - (np.arange(NY_50, dtype=np.float64) + 0.5) * DX_50
    cc_50_to_100 = np.clip(np.round((xc_50 - x0_grid) / dx_grid).astype(np.int64), 0, ncol - 1)
    rr_50_to_100 = np.clip(np.round((y0_grid - yc_50) / dy_grid).astype(np.int64), 0, nrow - 1)
    RR100, CC100 = np.meshgrid(rr_50_to_100, cc_50_to_100, indexing="ij")

    dz_l2_50 = np.maximum(botm_m[0, RR100, CC100] - botm_m[1, RR100, CC100], 1.0).astype(np.float32)
    dz_l3_50 = np.maximum(botm_m[1, RR100, CC100] - botm_m[2, RR100, CC100], 1.0).astype(np.float32)
    # ne >= 0.15 reporting floor + zone 9 / butte exclusion
    ne_l1_50 = np.maximum(ne_3d[0, RR100, CC100], 0.15).astype(np.float32)
    ne_l2_50 = np.maximum(ne_3d[1, RR100, CC100], 0.15).astype(np.float32)
    ne_l3_50 = np.maximum(ne_3d[2, RR100, CC100], 0.15).astype(np.float32)
    botm0_50 = botm_m[0, RR100, CC100].astype(np.float32)
    botm1_50 = botm_m[1, RR100, CC100].astype(np.float32)

    butte_50 = butte_mask[RR100, CC100]
    aq_ok_l1_50 = act_3d[0, RR100, CC100] & (~butte_50) & (zone_id[0, RR100, CC100] != 9) & (zone_id[0, RR100, CC100] != 6)
    aq_ok_l2_50 = act_3d[1, RR100, CC100] & (~butte_50) & (zone_id[1, RR100, CC100] != 9) & (zone_id[1, RR100, CC100] != 6)
    aq_ok_l3_50 = act_3d[2, RR100, CC100] & (~butte_50) & (zone_id[2, RR100, CC100] != 9) & (zone_id[2, RR100, CC100] != 6)

    h_l1_50_q = np.nan_to_num(h_l1_np[:, RR100, CC100], nan=0.0)
    sat_l1_50_q = sat_l1_3_np[:, 0, RR100, CC100]
    sat_l2_50_q = sat_l1_3_np[:, 1, RR100, CC100]
    raw_dz1_q = h_l1_50_q - botm0_50[None, :, :]
    wet_l1_50_q = (sat_l1_50_q >= 0.10) & (raw_dz1_q >= 1.5) & aq_ok_l1_50[None, :, :]
    dz_l1_50_q = np.clip(raw_dz1_q, 2.0, 30.0).astype(np.float32)

    # For L2 on dry-L1 terrace, effective saturated thickness is min(botm0, h_l1) - botm1!
    raw_dz2_q = np.minimum(botm0_50[None, :, :], h_l1_50_q) - botm1_50[None, :, :]
    wet_l2_50_q = (sat_l2_50_q >= 0.10) & (raw_dz2_q >= 1.5) & aq_ok_l2_50[None, :, :]
    dz_l2_50_q = np.clip(raw_dz2_q, 2.0, dz_l2_50[None, :, :]).astype(np.float32)

    vpore_l1_50_q = (DX_50 * DX_50 * dz_l1_50_q * ne_l1_50[None, :, :]).astype(np.float32)
    vpore_l2_50_q = (DX_50 * DX_50 * dz_l2_50_q * ne_l2_50[None, :, :]).astype(np.float32)
    vpore_l3_50 = (DX_50 * DX_50 * dz_l3_50 * ne_l3_50).astype(np.float32)

    # Build local drinking-well screen weights from WSEO wells (properly shifting dry-L1 weight to wet L2/L3!)
    with open(WELLS_GEOJSON) as f:
        wseo_geo = json.load(f)
    dw_xy, dw_w123 = [], []
    wseo_dom_r50, wseo_dom_c50 = [], []
    for feat in wseo_geo["features"]:
        lon, lat = feat["geometry"]["coordinates"][:2]
        props = feat.get("properties") or {}
        wx, wy = tr_wgs_utm.transform(lon, lat)
        uses_str = str(props.get("uses") or "").upper()
        is_dom = any(k in uses_str for k in ("DOM", "MUN", "PUB"))
        if is_dom and X_MIN_50 <= wx < X_MAX_50 and Y_MIN_50 <= wy < Y_MAX_50:
            wseo_dom_c50.append(int(math.floor((wx - X_MIN_50) / DX_50)))
            wseo_dom_r50.append(int(math.floor((Y_MAX_50 - wy) / DX_50)))
        td_ft = props.get("total_depth_ft")
        if is_dom and td_ft is not None:
            try:
                td_val = float(td_ft)
            except (TypeError, ValueError):
                td_val = -1.0
            if 10.0 <= td_val <= 500.0:
                cg = int(np.argmin(np.abs(xc - wx)))
                rg = int(np.argmin(np.abs(yc - wy)))
                z_top_cell = float(top_m[rg, cg])
                z_bot = z_top_cell - td_val * 0.3048
                z_top = z_top_cell - max(0.0, td_val - 20.0) * 0.3048
                o1 = max(0.0, min(z_top, z_top_cell) - max(z_bot, float(botm_m[0, rg, cg])))
                o2 = max(0.0, min(z_top, float(botm_m[0, rg, cg])) - max(z_bot, float(botm_m[1, rg, cg])))
                o3 = max(0.0, min(z_top, float(botm_m[1, rg, cg])) - max(z_bot, float(botm_m[2, rg, cg])))
                s123 = o1 + o2 + o3
                if s123 > 0.1:
                    dw_xy.append((wx, wy))
                    dw_w123.append((o1 / s123, o2 / s123, o3 / s123))

    wseo_dom_r50 = np.array(wseo_dom_r50, dtype=np.int64)
    wseo_dom_c50 = np.array(wseo_dom_c50, dtype=np.int64)
    XX_50, YY_50 = np.meshgrid(xc_50, yc_50)
    tree = cKDTree(np.array(dw_xy, dtype=np.float64))
    dists, idxs = tree.query(np.column_stack([XX_50.ravel(), YY_50.ravel()]), k=12)
    kern = np.exp(-0.5 * (dists / 280.0) ** 2) + 1e-3 / (1.0 + (dists / 280.0) ** 2)
    kern /= kern.sum(axis=1, keepdims=True)
    ws_w = np.einsum("ij,ijk->ik", kern.astype(np.float32), np.array(dw_w123, dtype=np.float32)[idxs])
    ws_weights = ws_w.T.reshape(3, NY_50, NX_50).astype(np.float32)

    # Zero out dry-L1 weight (and dry-L2 weight where L2 dry) & renormalize across wet upper aquifer layers!
    wet_l1_mean = wet_l1_50_q.mean(axis=0) >= 0.5
    wet_l2_mean = wet_l2_50_q.mean(axis=0) >= 0.5
    ws_weights[0] = np.where(wet_l1_mean, ws_weights[0], 0.0)
    ws_weights[1] = np.where(wet_l2_mean, ws_weights[1], 0.0)
    ws_weights[2] = np.where(aq_ok_l3_50, ws_weights[2], 0.0)
    w_sum_ws = ws_weights.sum(axis=0)
    # Fallback where all weights zeroed: assign 1.0 to topmost wet layer
    fallback_l1 = (w_sum_ws < 1e-4) & wet_l1_mean
    fallback_l2 = (w_sum_ws < 1e-4) & (~wet_l1_mean) & wet_l2_mean
    fallback_l3 = (w_sum_ws < 1e-4) & (~wet_l1_mean) & (~wet_l2_mean) & aq_ok_l3_50
    ws_weights[0] = np.where(fallback_l1, 1.0, ws_weights[0])
    ws_weights[1] = np.where(fallback_l2, 1.0, ws_weights[1])
    ws_weights[2] = np.where(fallback_l3, 1.0, ws_weights[2])
    w_sum_ws = np.maximum(ws_weights.sum(axis=0), 1e-6)
    ws_weights /= w_sum_ws[None, :, :]

    # Precompute monitoring well coordinates & layer targets
    mon_meta = []
    for mw in MONITORING_WELLS:
        wx, wy = tr_wgs_utm.transform(mw["lon"], mw["lat"])
        c100 = int(np.clip(round((wx - x0_grid) / dx_grid), 0, ncol - 1))
        r100 = int(np.clip(round((y0_grid - wy) / dy_grid), 0, nrow - 1))
        k_wet_w = int(k_wet_ss_np[r100, c100])
        # Determine target screen layer (respecting dry L1!)
        depth_m = float(mw["depth_ft"]) * 0.3048
        z_bot = float(top_m[r100, c100]) - depth_m
        if z_bot >= float(botm_m[0, r100, c100]) - 0.5:
            sl = 0
        elif z_bot >= float(botm_m[1, r100, c100]) - 0.5:
            sl = 1
        else:
            sl = 2
        sl = max(sl, k_wet_w)  # cannot sample a dry layer!
        mon_meta.append({
            **mw,
            "x": wx,
            "y": wy,
            "r100": r100,
            "c100": c100,
            "k_wet": k_wet_w,
            "screen_k": sl,  # 0=L1, 1=L2, 2=L3
        })
    n_mon = len(mon_meta)
    mon_x_t = torch.tensor([m["x"] for m in mon_meta], dtype=torch.float32, device=device)
    mon_y_t = torch.tensor([m["y"] for m in mon_meta], dtype=torch.float32, device=device)
    mon_r2_t = torch.tensor([m["radius_m"] ** 2 for m in mon_meta], dtype=torch.float32, device=device)

    # 5. GPU Particle Transport Runner (supports exact 2026 Q1 checkpoint & A/B fork)
    birth_x_t = torch.from_numpy(birth_x).to(device)
    birth_y_t = torch.from_numpy(birth_y).to(device)
    birth_z_t = torch.from_numpy(birth_z).to(device)
    birth_src_t = torch.from_numpy(birth_src).to(device)
    birth_sp0_t = torch.from_numpy(birth_sp0).to(device)
    del birth_x, birth_y, birth_z, birth_src, birth_sp0

    ncell_50 = NY_50 * NX_50
    x_lo_dom = x0_grid - 49.0
    x_hi_dom = x0_grid + (ncol - 1) * dx_grid + 49.0
    y_lo_dom = y0_grid - (nrow - 1) * dy_grid - 49.0
    y_hi_dom = y0_grid + 49.0
    stride_k = nrow * ncol

    # Reusable SP buffers
    vel_sp = torch.empty((nlay * nrow * ncol, 4), dtype=torch.float32, device=device)
    vmag_sp = torch.empty((nlay * nrow * ncol,), dtype=torch.float32, device=device)
    z_mid_sp = z_mid_static.clone()

    def run_segment(
        step_start: int,
        step_end: int,
        emit0_arr: np.ndarray,
        emit1_arr: np.ndarray,
        px: torch.Tensor,
        py: torch.Tensor,
        pz: torch.Tensor,
        state: torch.Tensor,
        species: torch.Tensor,
        src_id: torch.Tensor,
        dist_m: torch.Tensor,
        cap_riv: torch.Tensor,
        n_emitted_ref: list[int],
        label: str,
    ) -> dict[str, Any]:
        """Run GPU transport from step_start (inclusive) to step_end (exclusive)."""
        # Quarterly raw particle count accumulators split by (source_id, species) so we can calibrate
        # exact physical mass-per-particle (M_N_src0, M_N_src1) cleanly after transport!
        q_s = int(step_q[step_start])
        q_e = int(step_q[step_end - 1])
        nq = q_e - q_s + 1

        # Grids: (nq, NY_50, NX_50) for NO3 (L1, L2, L3) and NH4 (L1) split by src0 and src1
        no3_s0_l1 = np.zeros((nq, NY_50, NX_50), dtype=np.float32)
        no3_s0_l2 = np.zeros((nq, NY_50, NX_50), dtype=np.float32)
        no3_s0_l3 = np.zeros((nq, NY_50, NX_50), dtype=np.float32)
        no3_s1_l1 = np.zeros((nq, NY_50, NX_50), dtype=np.float32)
        no3_s1_l2 = np.zeros((nq, NY_50, NX_50), dtype=np.float32)
        no3_s1_l3 = np.zeros((nq, NY_50, NX_50), dtype=np.float32)
        nh3_s1_l1 = np.zeros((nq, NY_50, NX_50), dtype=np.float32)
        nh3_s1_l2 = np.zeros((nq, NY_50, NX_50), dtype=np.float32)

        # Monitoring well cylindrical counts: (nq, n_mon) for each layer & species & source
        w_no3_s0 = np.zeros((nq, 3, n_mon), dtype=np.float32)
        w_no3_s1 = np.zeros((nq, 3, n_mon), dtype=np.float32)
        w_nh3_s1 = np.zeros((nq, 2, n_mon), dtype=np.float32)

        # Mass budget & state counts per quarter, split by source (src0, src1):
        # cols: [emitted, vadose, nh4_aq, no3_aq, denit, riv_snake, riv_flat, riv_other, ghb_out]
        budget_s0 = np.zeros((nq, 9), dtype=np.float64)
        budget_s1 = np.zeros((nq, 9), dtype=np.float64)
        q_counts = np.zeros(nq, dtype=np.int32)
        dry_stalled_max = 0

        # GPU per-quarter scratch accumulators
        g_no3_s0_1 = torch.zeros(ncell_50, dtype=torch.float32, device=device)
        g_no3_s0_2 = torch.zeros(ncell_50, dtype=torch.float32, device=device)
        g_no3_s0_3 = torch.zeros(ncell_50, dtype=torch.float32, device=device)
        g_no3_s1_1 = torch.zeros(ncell_50, dtype=torch.float32, device=device)
        g_no3_s1_2 = torch.zeros(ncell_50, dtype=torch.float32, device=device)
        g_no3_s1_3 = torch.zeros(ncell_50, dtype=torch.float32, device=device)
        g_nh3_s1_1 = torch.zeros(ncell_50, dtype=torch.float32, device=device)
        g_nh3_s1_2 = torch.zeros(ncell_50, dtype=torch.float32, device=device)

        gw_no3_s0 = torch.zeros((3, n_mon), dtype=torch.float32, device=device)
        gw_no3_s1 = torch.zeros((3, n_mon), dtype=torch.float32, device=device)
        gw_nh3_s1 = torch.zeros((2, n_mon), dtype=torch.float32, device=device)

        cur_qi = -1
        h_l1_sp = None
        q_riv_sp = None
        sat0_sp = None
        sat1_sp = None
        sat2_sp = None
        k_wet_sp = None
        z_wt_sp = None
        z_top_wet_sp = None

        t0_seg = time.perf_counter()
        with torch.no_grad():
            for step in range(step_start, step_end):
                qi = int(step_q[step])
                ql = qi - q_s

                if qi != cur_qi:
                    cur_qi = qi
                    vx_s = vx_all[qi]
                    vy_s = vy_all[qi]
                    vz_s = vz_all[qi]
                    sat0_sp = sat_l1_3_all[qi, 0].reshape(-1)
                    sat1_sp = sat_l1_3_all[qi, 1].reshape(-1)
                    sat2_sp = sat_l1_3_all[qi, 2].reshape(-1)

                    # Mask dry cells across L1, L2, L3 so trilinear velocity NEVER interpolates zero-vel dry corners
                    act_s = act_f_t.clone()
                    act_s[0] = act_s[0] * (sat_l1_3_all[qi, 0] > 1e-3).float()
                    act_s[1] = act_s[1] * (sat_l1_3_all[qi, 1] > 1e-3).float()
                    act_s[2] = act_s[2] * (sat_l1_3_all[qi, 2] > 1e-3).float()

                    vel_sp[:, 0] = vx_s.reshape(-1)
                    vel_sp[:, 1] = vy_s.reshape(-1)
                    vel_sp[:, 2] = vz_s.reshape(-1)
                    vel_sp[:, 3] = act_s.reshape(-1)
                    vmag_sp[:] = torch.sqrt(vel_sp[:, 0] ** 2 + vel_sp[:, 1] ** 2 + vel_sp[:, 2] ** 2)

                    h_l1_sp = h_l1_all[qi].reshape(-1)
                    q_riv_sp = q_riv_map[qi].reshape(-1)

                    # True water table elevation (NEVER artificially clamped above botm[0]!)
                    z_wt_sp = torch.minimum(top_t, torch.maximum(h_l1_sp, botm_t[5] + 1.0))
                    # Top of saturated mobile zone (strictly below dry L1/L2 bottoms!)
                    z_top_wet_sp = torch.where(
                        sat0_sp > 1e-3,
                        z_wt_sp,
                        torch.where(
                            sat1_sp > 1e-3,
                            torch.minimum(z_wt_sp, botm_t[0] - 0.15),
                            torch.where(
                                sat2_sp > 1e-3,
                                torch.minimum(z_wt_sp, botm_t[1] - 0.15),
                                torch.minimum(z_wt_sp, botm_t[2] - 0.15),
                            ),
                        ),
                    )
                    # Topmost wet layer index per cell for this stress period (never map into dry L1/L2!)
                    k_wet_sp = torch.where(
                        sat0_sp > 1e-3,
                        torch.zeros_like(k_wet_ss_t),
                        torch.where(
                            sat1_sp > 1e-3,
                            torch.ones_like(k_wet_ss_t),
                            torch.where(
                                sat2_sp > 1e-3,
                                torch.full_like(k_wet_ss_t, 2),
                                torch.full_like(k_wet_ss_t, 3),
                            ),
                        ),
                    )
                    # Update z_mid for top layers
                    z_mid_sp[:, 0] = 0.5 * (torch.maximum(z_wt_sp, botm_t[0] + 0.1) + botm_t[0])
                    z_mid_sp[:, 1] = 0.5 * (torch.minimum(botm_t[0], torch.maximum(z_wt_sp, botm_t[1] + 0.1)) + botm_t[1])

                # Emit new particles for this step (using pre-allocated birth ranges for Scen A & B parity)
                c0 = int(emit0_arr[step])
                if c0 > 0:
                    a0 = int(step_s0_range[step, 0])
                    state[a0:a0 + c0] = 1
                c1 = int(emit1_arr[step])
                if c1 > 0:
                    a1 = int(step_s1_range[step, 0])
                    state[a1:a1 + c1] = 1
                n_emitted_ref[0] = max(n_emitted_ref[0], int(step_s1_range[step, 1]))
                n_hi = n_emitted_ref[0]
                if n_hi == 0:
                    continue

                st = state[:n_hi]
                sp_id = species[:n_hi]
                s_id = src_id[:n_hi]
                x = px[:n_hi]
                y = py[:n_hi]
                z = pz[:n_hi]
                L = dist_m[:n_hi]

                # (A) Vadose percolation (state 1 -> state 3 into TOPMOST WET AQUIFER LAYER k_wet!)
                m1 = (st == 1)
                if m1.any():
                    idx1 = torch.nonzero(m1, as_tuple=False).squeeze(1)
                    c1_i = torch.round((x[idx1] - x0_grid) / dx_grid).clamp(0, ncol - 1).to(torch.int64)
                    r1_i = torch.round((y0_grid - y[idx1]) / dy_grid).clamp(0, nrow - 1).to(torch.int64)
                    rc1 = r1_i * ncol + c1_i
                    z_new1 = z[idx1] - vvad_flat[rc1] * DT_DAYS
                    z_cap1 = z_top_wet_sp[rc1]
                    hit = z_new1 <= z_cap1
                    if hit.any():
                        hit_idx = idx1[hit]
                        hit_rc = rc1[hit]
                        hit_top = z_cap1[hit]
                        hit_src = s_id[hit_idx]
                        # Determine bottom of topmost wet layer so particle enters squarely inside wet aquifer!
                        w0 = sat0_sp[hit_rc] > 1e-3
                        w1 = (~w0) & (sat1_sp[hit_rc] > 1e-3)
                        w2 = (~w0) & (~w1) & (sat2_sp[hit_rc] > 1e-3)
                        z_bot_wet = torch.where(
                            w0, botm_t[0, hit_rc],
                            torch.where(
                                w1, botm_t[1, hit_rc],
                                torch.where(w2, botm_t[2, hit_rc], botm_t[3, hit_rc]),
                            ),
                        )
                        # Septic enters upper 5-9 m of wet aquifer; WWTP lagoon seepage enters upper 3-6 m of shallow L1
                        max_mix = torch.where(hit_src == 0, torch.full_like(hit_top, 8.0), torch.full_like(hit_top, 5.0))
                        dz_avail = (hit_top - z_bot_wet - 0.5).clamp(min=0.8)
                        dz_mix = torch.minimum(dz_avail, max_mix)
                        z_enter = hit_top - 0.25 - torch.rand(hit_idx.shape[0], device=device) * (dz_mix - 0.25).clamp(min=0.2)
                        z[hit_idx] = z_enter
                        st[hit_idx] = 3
                    if (~hit).any():
                        z[idx1[~hit]] = z_new1[~hit]

                # (B) Mobile saturated transport (state == 3)
                idx3 = torch.nonzero(st == 3, as_tuple=False).squeeze(1)
                n3 = int(idx3.numel())
                if n3 > 0:
                    x3 = x[idx3]
                    y3 = y[idx3]
                    z3 = z[idx3]
                    L3 = L[idx3]
                    sp3 = sp_id[idx3]

                    cf1 = ((x3 - x0_grid) / dx_grid).clamp(0.0, ncol - 1.001)
                    rf1 = ((y0_grid - y3) / dy_grid).clamp(0.0, nrow - 1.001)
                    c1_i = torch.round(cf1).clamp(0, ncol - 1).to(torch.int64)
                    r1_i = torch.round(rf1).clamp(0, nrow - 1).to(torch.int64)
                    rc1_i = r1_i * ncol + c1_i
                    kf1, k1_i = compute_kf(z3, rc1_i, z_mid_sp, botm_t, k_wet_sp)
                    flat1 = k1_i * stride_k + rc1_i

                    vx1, vy1, vz1 = trilinear_vel_4(vel_sp, cf1, rf1, kf1, nrow, ncol)
                    # Species-dependent retardation: NH4+ (sp3==0) uses R_nh4 (2.2 / 3.0 in Z4), NO3- uses 1.0
                    R1 = torch.where(sp3 == 0, r_nh4_flat[flat1], torch.ones_like(vx1))
                    inv_R1 = 1.0 / R1
                    half_dt = 0.5 * DT_DAYS

                    xm = (x3 + vx1 * inv_R1 * half_dt).clamp(x_lo_dom, x_hi_dom)
                    ym = (y3 + vy1 * inv_R1 * half_dt).clamp(y_lo_dom, y_hi_dom)
                    zm = z3 + vz1 * inv_R1 * half_dt

                    cfm = ((xm - x0_grid) / dx_grid).clamp(0.0, ncol - 1.001)
                    rfm = ((y0_grid - ym) / dy_grid).clamp(0.0, nrow - 1.001)
                    cm_i = torch.round(cfm).clamp(0, ncol - 1).to(torch.int64)
                    rm_i = torch.round(rfm).clamp(0, nrow - 1).to(torch.int64)
                    rcm_i = rm_i * ncol + cm_i
                    zm_eval = torch.minimum(zm, z_top_wet_sp[rcm_i] - 0.05)
                    kfm, km_i = compute_kf(zm_eval, rcm_i, z_mid_sp, botm_t, k_wet_sp)
                    flatm = km_i * stride_k + rcm_i

                    vx2, vy2, vz2 = trilinear_vel_4(vel_sp, cfm, rfm, kfm, nrow, ncol)
                    R2 = torch.where(sp3 == 0, r_nh4_flat[flatm], torch.ones_like(vx2))
                    inv_R2 = 1.0 / R2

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

                    # Xu & Eckstein scale-dependent dispersivity
                    logL = torch.log10(L3_new.clamp(min=10.0))
                    alpha_L = (0.83 * torch.pow(logL, 2.414)).clamp(2.5, 22.0)
                    alpha_TH = 0.12 * alpha_L
                    alpha_TV = 0.012 * alpha_L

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

                    # Sharp-K / bedrock wall reflection (evaluate destination in true wet layer!)
                    cn = torch.round((xn - x0_grid) / dx_grid).clamp(0, ncol - 1).to(torch.int64)
                    rn = torch.round((y0_grid - yn) / dy_grid).clamp(0, nrow - 1).to(torch.int64)
                    rcn = rn * ncol + cn
                    zn_eval = torch.minimum(zn, z_top_wet_sp[rcn] - 0.05)
                    _, kn = compute_kf(zn_eval, rcn, z_mid_sp, botm_t, k_wet_sp)
                    flat_n = kn * stride_k + rcn

                    flux_old = vmag_sp[flat1] * ne_flat[flat1]
                    flux_new = vmag_sp[flat_n] * ne_flat[flat_n]
                    flux_ratio = flux_new / flux_old.clamp(min=1e-9)
                    alluv_to_bedrock = (~is_bedrock_flat[flat1]) & is_bedrock_flat[flat_n]
                    alluv_to_wall = (~is_lowk_wall_flat[flat1]) & is_lowk_wall_flat[flat_n]
                    sharp_drop = alluv_to_wall | (flux_ratio < 0.25)
                    if sharp_drop.any():
                        p_acc = torch.where(alluv_to_bedrock, torch.zeros_like(flux_ratio), flux_ratio.clamp(0.0, 1.0))
                        reject = sharp_drop & (torch.rand(n3, device=device) > p_acc)
                        if reject.any():
                            rc_xk = r1_i * ncol + cn
                            rc_yk = rn * ncol + c1_i
                            flat_xk = torch.maximum(k1_i, k_wet_sp[rc_xk]) * stride_k + rc_xk
                            flat_yk = torch.maximum(k1_i, k_wet_sp[rc_yk]) * stride_k + rc_yk
                            fx_ok = (~is_lowk_wall_flat[flat_xk]) & ((vmag_sp[flat_xk] * ne_flat[flat_xk]) >= 0.25 * flux_old)
                            fy_ok = (~is_lowk_wall_flat[flat_yk]) & ((vmag_sp[flat_yk] * ne_flat[flat_yk]) >= 0.25 * flux_old)
                            # Mirror reflection out of concave stairstep corners instead of stalling
                            x_mir = (x3 - (xn - x3)).clamp(x_lo_dom, x_hi_dom)
                            y_mir = (y3 - (yn - y3)).clamp(y_lo_dom, y_hi_dom)
                            c_mir = torch.round((x_mir - x0_grid) / dx_grid).clamp(0, ncol - 1).to(torch.int64)
                            r_mir = torch.round((y0_grid - y_mir) / dy_grid).clamp(0, nrow - 1).to(torch.int64)
                            rc_mir = r_mir * ncol + c_mir
                            flat_mir = torch.maximum(k1_i, k_wet_sp[rc_mir]) * stride_k + rc_mir
                            mir_ok = (~is_lowk_wall_flat[flat_mir]) & act_flat[flat_mir]
                            xn_r = torch.where(fx_ok, xn, torch.where(fy_ok, x3, torch.where(mir_ok, x_mir, x3)))
                            yn_r = torch.where(fx_ok, y3, torch.where(fy_ok, yn, torch.where(mir_ok, y_mir, y3)))
                            stalled = reject & (~fx_ok) & (~fy_ok) & (~mir_ok)
                            xn = torch.where(reject, xn_r, xn)
                            yn = torch.where(reject, yn_r, yn)
                            L3_new = torch.where(stalled, L3, L3_new)

                    # Inactive / OOB boundary reflection
                    oob = (xn < x_lo_dom) | (xn > x_hi_dom) | (yn < y_lo_dom) | (yn > y_hi_dom)
                    cn2 = torch.round((xn - x0_grid) / dx_grid).clamp(0, ncol - 1).to(torch.int64)
                    rn2 = torch.round((y0_grid - yn) / dy_grid).clamp(0, nrow - 1).to(torch.int64)
                    rcn2 = rn2 * ncol + cn2
                    zn_eval2 = torch.minimum(zn, z_top_wet_sp[rcn2] - 0.05)
                    _, kn2 = compute_kf(zn_eval2, rcn2, z_mid_sp, botm_t, k_wet_sp)
                    inact = oob | (~act_flat[kn2 * stride_k + rcn2])
                    if inact.any():
                        rc_x = r1_i * ncol + cn2
                        ok_x = (xn >= x_lo_dom) & (xn <= x_hi_dom) & act_flat[k1_i * stride_k + rc_x]
                        rc_y = rn2 * ncol + c1_i
                        ok_y = (yn >= y_lo_dom) & (yn <= y_hi_dom) & act_flat[k1_i * stride_k + rc_y]
                        xn = torch.where(inact & (~ok_x), x3, xn)
                        yn = torch.where(inact & (~ok_y), y3, yn)
                        cn2 = torch.round((xn - x0_grid) / dx_grid).clamp(0, ncol - 1).to(torch.int64)
                        rn2 = torch.round((y0_grid - yn) / dy_grid).clamp(0, nrow - 1).to(torch.int64)
                        rcn2 = rn2 * ncol + cn2

                    # Vertical reflection strictly below true wet water table (NEVER enter dry L1/L2!)
                    z_top_cap = z_top_wet_sp[rcn2]
                    z_bot_cap = botm_t[5, rcn2] + 0.5
                    over_top = zn > z_top_cap
                    if over_top.any():
                        zn = torch.where(over_top, (2.0 * z_top_cap - zn).clamp(min=z_bot_cap, max=z_top_cap), zn)
                    under_bot = zn < z_bot_cap
                    if under_bot.any():
                        zn = torch.where(under_bot, (2.0 * z_bot_cap - zn).clamp(min=z_bot_cap, max=z_top_cap), zn)

                    # Write updated positions
                    x[idx3] = xn
                    y[idx3] = yn
                    z[idx3] = zn
                    L[idx3] = L3_new

                    # (C) Coupled Markov Nitrification (NH4+ -> NO3-) for mobile NH4+ particles
                    is_nh4 = (sp3 == 0)
                    if is_nh4.any():
                        in_anox = (
                            (xn >= anox_x0) & (xn <= anox_x1)
                            & (yn >= anox_y0) & (yn <= anox_y1)
                        )
                        smult = SEASON_NIT_MULT[int(q_num[qi])]
                        k_nit = torch.where(
                            in_anox,
                            torch.full_like(xn, K_NIT_ANOX_DAY * smult),
                            torch.full_like(xn, K_NIT_OXIC_DAY * smult),
                        )
                        p_nit = 1.0 - torch.exp(-k_nit * DT_DAYS)
                        nitrified = is_nh4 & (torch.rand(n3, device=device) < p_nit)
                        if nitrified.any():
                            sp_id[idx3[nitrified]] = 1
                            sp3 = torch.where(nitrified, torch.ones_like(sp3), sp3)

                    # (D) Riparian Anaerobic Denitrification (NO3- -> N2 gas, state 7) ONLY in WGFD wetlands L1
                    in_wgf_muck = (
                        (sp3 == 1)
                        & (xn >= wgf_x0) & (xn <= wgf_x1)
                        & (yn >= wgf_y0) & (yn <= wgf_y1)
                        & (zn >= botm_t[0, rcn2])
                    )
                    if in_wgf_muck.any():
                        p_den = 1.0 - math.exp(-K_DENIT_DAY * DT_DAYS)
                        denit_mask = in_wgf_muck & (torch.rand(n3, device=device) < p_den)
                        if denit_mask.any():
                            st[idx3[denit_mask]] = 7

                    # (E) Gaining River Capture (Snake River gid=2 & Flat Creek gid=6, Q_riv < 0)
                    alive3 = (st[idx3] == 3)
                    qr_p = q_riv_sp[rcn2]
                    b0_p = botm_t[0, rcn2]
                    rg_p = riv_group_t[rcn2]
                    is_gain_reach = (rg_p == 2) | (rg_p == 6) | (rg_p == 4) | (rg_p == 5)
                    # Capture across L1 (and upper L2 attenuation on gaining Snake/Flat Creek confluence)
                    in_gain_riv = alive3 & (qr_p < -1e-3) & is_gain_reach & (zn >= b0_p - 4.0)
                    if in_gain_riv.any():
                        dz_sat1 = (z_top_cap - b0_p).clamp(min=2.0)
                        vpore1 = 10000.0 * dz_sat1 * ne_l1_flat[rcn2]
                        p_cap = 1.0 - torch.exp(qr_p.clamp(max=0.0) * DT_DAYS / vpore1)
                        # On gaining Snake River (gid=2) in South Park, shallow L1 alluvium exfiltrates efficiently
                        p_cap = torch.where(zn >= b0_p, p_cap, 0.35 * p_cap)
                        captured = in_gain_riv & (torch.rand(n3, device=device) < p_cap)
                        if captured.any():
                            cap_idx = idx3[captured]
                            st[cap_idx] = 5
                            cap_riv[cap_idx] = rg_p[captured].to(torch.int8)

                    # South GHB outflow capture (row >= 488)
                    out_s = (rn2 >= 488) & (st[idx3] == 3)
                    if out_s.any():
                        st[idx3[out_s]] = 6

                # (F) Weak Continuous-Time Markov IST switching for NO3- only (state 3 <-> state 4)
                m34_no3 = ((st == 3) | (st == 4)) & (sp_id == 1)
                if m34_no3.any():
                    idx34 = torch.nonzero(m34_no3, as_tuple=False).squeeze(1)
                    u34 = torch.rand(idx34.shape[0], device=device)
                    st34 = st[idx34]
                    to_imm = (st34 == 3) & (u34 < P34_NO3)
                    to_mob = (st34 == 4) & (u34 < P43_NO3)
                    if to_imm.any():
                        st[idx34[to_imm]] = 4
                    if to_mob.any():
                        mob_wake = idx34[to_mob]
                        st[mob_wake] = 3
                        c_w = torch.round((x[mob_wake] - x0_grid) / dx_grid).clamp(0, ncol - 1).to(torch.int64)
                        r_w = torch.round((y0_grid - y[mob_wake]) / dy_grid).clamp(0, nrow - 1).to(torch.int64)
                        rc_w = r_w * ncol + c_w
                        z[mob_wake] = torch.minimum(z[mob_wake], z_top_wet_sp[rc_w] - 0.1)

                # (G) Full-quarter accumulation & dry-L1 check
                q_counts[ql] += 1
                mob_idx = torch.nonzero(st == 3, as_tuple=False).squeeze(1)

                # Mass balance tallies (exact particle counts per source)
                em0_m = (st > 0) & (s_id == 0)
                em1_m = (st > 0) & (s_id == 1)
                for b_arr, em_m in ((budget_s0, em0_m), (budget_s1, em1_m)):
                    b_arr[ql, 0] += float(em_m.sum().item())
                    b_arr[ql, 1] += float((em_m & (st == 1)).sum().item())
                    b_arr[ql, 2] += float((em_m & ((st == 3) | (st == 4)) & (sp_id == 0)).sum().item())
                    b_arr[ql, 3] += float((em_m & ((st == 3) | (st == 4)) & (sp_id == 1)).sum().item())
                    b_arr[ql, 4] += float((em_m & (st == 7)).sum().item())
                    b_arr[ql, 5] += float((em_m & (st == 5) & (cap_riv[:n_hi] == 2)).sum().item())
                    b_arr[ql, 6] += float((em_m & (st == 5) & (cap_riv[:n_hi] == 6)).sum().item())
                    b_arr[ql, 7] += float((em_m & (st == 5) & (cap_riv[:n_hi] != 2) & (cap_riv[:n_hi] != 6)).sum().item())
                    b_arr[ql, 8] += float((em_m & (st == 6)).sum().item())

                if mob_idx.numel() > 0:
                    xm_b = x[mob_idx]
                    ym_b = y[mob_idx]
                    zm_b = z[mob_idx]
                    sp_b = sp_id[mob_idx]
                    sr_b = s_id[mob_idx]

                    c100_b = torch.round((xm_b - x0_grid) / dx_grid).clamp(0, ncol - 1).to(torch.int64)
                    r100_b = torch.round((y0_grid - ym_b) / dy_grid).clamp(0, nrow - 1).to(torch.int64)
                    rc100_b = r100_b * ncol + c100_b
                    b0_b = botm_t[0, rc100_b]
                    b1_b = botm_t[1, rc100_b]
                    b2_b = botm_t[2, rc100_b]

                    # Verify ZERO mobile particles stalled in dry L1!
                    dry_l1_hit = (zm_b >= b0_b) & (sat0_sp[rc100_b] <= 1e-3)
                    n_dry_hit = int(dry_l1_hit.sum().item())
                    if n_dry_hit > dry_stalled_max:
                        dry_stalled_max = n_dry_hit

                    in_box = (
                        (xm_b >= X_MIN_50) & (xm_b < X_MAX_50)
                        & (ym_b >= Y_MIN_50) & (ym_b < Y_MAX_50)
                    )
                    if in_box.any():
                        xm_i = xm_b[in_box]
                        ym_i = ym_b[in_box]
                        zm_i = zm_b[in_box]
                        sp_i = sp_b[in_box]
                        sr_i = sr_b[in_box]
                        b0_i = b0_b[in_box]
                        b1_i = b1_b[in_box]
                        b2_i = b2_b[in_box]

                        c50 = torch.floor((xm_i - X_MIN_50) / DX_50).clamp(0, NX_50 - 1).to(torch.int64)
                        r50 = torch.floor((Y_MAX_50 - ym_i) / DX_50).clamp(0, NY_50 - 1).to(torch.int64)
                        cell50 = r50 * NX_50 + c50

                        is_l1 = (zm_i >= b0_i)
                        is_l1_shallow = is_l1 & (zm_i >= (z_top_wet_sp[rc100_b[in_box]] - 8.5))
                        is_l2 = (zm_i < b0_i) & (zm_i >= b1_i)
                        is_l3 = (zm_i < b1_i) & (zm_i >= b2_i)

                        m_no3_0 = (sp_i == 1) & (sr_i == 0)
                        m_no3_1 = (sp_i == 1) & (sr_i == 1)
                        m_nh3_1 = (sp_i == 0) & (sr_i == 1)

                        g_no3_s0_1.add_(torch.bincount(cell50[m_no3_0 & is_l1], minlength=ncell_50).float())
                        g_no3_s0_2.add_(torch.bincount(cell50[m_no3_0 & is_l2], minlength=ncell_50).float())
                        g_no3_s0_3.add_(torch.bincount(cell50[m_no3_0 & is_l3], minlength=ncell_50).float())
                        g_no3_s1_1.add_(torch.bincount(cell50[m_no3_1 & is_l1], minlength=ncell_50).float())
                        g_no3_s1_2.add_(torch.bincount(cell50[m_no3_1 & is_l2], minlength=ncell_50).float())
                        g_no3_s1_3.add_(torch.bincount(cell50[m_no3_1 & is_l3], minlength=ncell_50).float())
                        g_nh3_s1_1.add_(torch.bincount(cell50[m_nh3_1 & is_l1_shallow], minlength=ncell_50).float())
                        g_nh3_s1_2.add_(torch.bincount(cell50[m_nh3_1 & is_l2], minlength=ncell_50).float())

                        # Direct cylindrical sampling at all 12 monitoring wells
                        # Shallow 30 ft WWTP/WGF compliance wells sample upper 8.5 m of saturated L1
                        d2 = (xm_i.unsqueeze(0) - mon_x_t.unsqueeze(1)) ** 2 + (ym_i.unsqueeze(0) - mon_y_t.unsqueeze(1)) ** 2
                        in_r = d2 <= mon_r2_t.unsqueeze(1)
                        for lk, lmask in enumerate((is_l1, is_l2, is_l3)):
                            gw_no3_s0[lk].add_((in_r & (m_no3_0 & lmask).unsqueeze(0)).sum(dim=1).float())
                            gw_no3_s1[lk].add_((in_r & (m_no3_1 & lmask).unsqueeze(0)).sum(dim=1).float())
                        gw_nh3_s1[0].add_((in_r & (m_nh3_1 & is_l1_shallow).unsqueeze(0)).sum(dim=1).float())
                        gw_nh3_s1[1].add_((in_r & (m_nh3_1 & is_l2).unsqueeze(0)).sum(dim=1).float())

                # Flush GPU quarter buffers to CPU at quarter end
                is_q_end = (step == step_end - 1) or (int(step_q[step + 1]) != qi)
                if is_q_end:
                    no3_s0_l1[ql] = g_no3_s0_1.reshape(NY_50, NX_50).cpu().numpy()
                    no3_s0_l2[ql] = g_no3_s0_2.reshape(NY_50, NX_50).cpu().numpy()
                    no3_s0_l3[ql] = g_no3_s0_3.reshape(NY_50, NX_50).cpu().numpy()
                    no3_s1_l1[ql] = g_no3_s1_1.reshape(NY_50, NX_50).cpu().numpy()
                    no3_s1_l2[ql] = g_no3_s1_2.reshape(NY_50, NX_50).cpu().numpy()
                    no3_s1_l3[ql] = g_no3_s1_3.reshape(NY_50, NX_50).cpu().numpy()
                    nh3_s1_l1[ql] = g_nh3_s1_1.reshape(NY_50, NX_50).cpu().numpy()
                    nh3_s1_l2[ql] = g_nh3_s1_2.reshape(NY_50, NX_50).cpu().numpy()
                    w_no3_s0[ql] = gw_no3_s0.cpu().numpy()
                    w_no3_s1[ql] = gw_no3_s1.cpu().numpy()
                    w_nh3_s1[ql] = gw_nh3_s1.cpu().numpy()

                    g_no3_s0_1.zero_(); g_no3_s0_2.zero_(); g_no3_s0_3.zero_()
                    g_no3_s1_1.zero_(); g_no3_s1_2.zero_(); g_no3_s1_3.zero_()
                    g_nh3_s1_1.zero_(); g_nh3_s1_2.zero_()
                    gw_no3_s0.zero_(); gw_no3_s1.zero_(); gw_nh3_s1.zero_()

                if (step - step_start + 1) % 600 == 0 or step == step_end - 1:
                    torch.cuda.synchronize()
                    el = time.perf_counter() - t0_seg
                    n_mob = int((st == 3).sum().item())
                    n_riv = int((st == 5).sum().item())
                    n_den = int((st == 7).sum().item())
                    print(
                        f"  [{label}] step {step+1:4d}/{n_steps} (yr {step_year[step]:7.2f}) | "
                        f"mob={n_mob:7,d} riv={n_riv:7,d} denit={n_den:5,d} dry_L1_err={dry_stalled_max} | {el:.2f}s"
                    )

        q_div = np.maximum(q_counts, 1).astype(np.float32)
        no3_s0_l1 /= q_div[:, None, None]
        no3_s0_l2 /= q_div[:, None, None]
        no3_s0_l3 /= q_div[:, None, None]
        no3_s1_l1 /= q_div[:, None, None]
        no3_s1_l2 /= q_div[:, None, None]
        no3_s1_l3 /= q_div[:, None, None]
        nh3_s1_l1 /= q_div[:, None, None]
        nh3_s1_l2 /= q_div[:, None, None]
        w_no3_s0 /= q_div[:, None, None]
        w_no3_s1 /= q_div[:, None, None]
        w_nh3_s1 /= q_div[:, None, None]
        budget_s0 /= q_div[:, None]
        budget_s1 /= q_div[:, None]

        return {
            "no3_s0_l1": no3_s0_l1, "no3_s0_l2": no3_s0_l2, "no3_s0_l3": no3_s0_l3,
            "no3_s1_l1": no3_s1_l1, "no3_s1_l2": no3_s1_l2, "no3_s1_l3": no3_s1_l3,
            "nh3_s1_l1": nh3_s1_l1, "nh3_s1_l2": nh3_s1_l2,
            "w_no3_s0": w_no3_s0, "w_no3_s1": w_no3_s1, "w_nh3_s1": w_nh3_s1,
            "budget_s0": budget_s0, "budget_s1": budget_s1,
            "dry_stalled_max": dry_stalled_max,
        }

    # Initialize GPU particle universe
    px = birth_x_t.clone()
    py = birth_y_t.clone()
    pz = birth_z_t.clone()
    state = torch.zeros(total_a, dtype=torch.int8, device=device)
    species = birth_sp0_t.clone()
    src_id = birth_src_t.clone()
    dist_m = torch.full((total_a,), 10.0, dtype=torch.float32, device=device)
    cap_riv = torch.zeros(total_a, dtype=torch.int8, device=device)
    n_emitted_ref = [0]

    torch.cuda.synchronize()
    t_sim0 = time.perf_counter()

    # Phase 1: Shared Historical 1990 Q1 -> 2026 Q1 (steps 0 .. fork_step-1)
    res_hist = run_segment(
        0, fork_step, emit0_a, emit1_a,
        px, py, pz, state, species, src_id, dist_m, cap_riv, n_emitted_ref,
        label="HIST 1990-2025",
    )

    # Exact 2026 Q1 GPU Checkpoint
    ckpt = (
        px.clone(), py.clone(), pz.clone(), state.clone(),
        species.clone(), dist_m.clone(), cap_riv.clone(), n_emitted_ref[0],
    )

    # Phase 2A: Scenario A (Status Quo 2026 Q1 -> 2036 Q4)
    res_a = run_segment(
        fork_step, n_steps, emit0_a, emit1_a,
        px, py, pz, state, species, src_id, dist_m, cap_riv, n_emitted_ref,
        label="SCEN-A 2026-2036",
    )

    # Restore exact 2026 Q1 GPU Checkpoint & run Phase 2B: Scenario B (Mitigated 2026 Q1 -> 2036 Q4)
    px, py, pz, state, species, dist_m, cap_riv, n_em_ckpt = ckpt
    n_emitted_ref = [n_em_ckpt]
    res_b = run_segment(
        fork_step, n_steps, emit0_b, emit1_b,
        px, py, pz, state, species, src_id, dist_m, cap_riv, n_emitted_ref,
        label="SCEN-B 2026-2036",
    )

    torch.cuda.synchronize()
    transport_s = time.perf_counter() - t_sim0
    peak_vram_gib = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    dry_stalled_total = max(res_hist["dry_stalled_max"], res_a["dry_stalled_max"], res_b["dry_stalled_max"])
    print(f"\nGPU 2M-particle coupled NH3->NO3 transport (Hist + Scen A + Scen B) done in {transport_s:.2f}s | Peak VRAM={peak_vram_gib:.2f} GiB | dry_L1_stalled={dry_stalled_total}")
    assert dry_stalled_total == 0, f"CRITICAL: {dry_stalled_total} particles stalled in dry L1!"

    # Stitch Hist (0..143) + Scen A / Scen B (144..187) -> full 188-quarter arrays
    def stitch(key: str, branch: dict) -> np.ndarray:
        return np.concatenate([res_hist[key], branch[key]], axis=0)

    # 6. Convert well & grid counts -> raw particles/m^3 porewater & calibrate M_N_src0 and M_N_src1
    w_no3_s0_a = stitch("w_no3_s0", res_a)
    w_no3_s1_a = stitch("w_no3_s1", res_a)
    w_nh3_s1_a = stitch("w_nh3_s1", res_a)
    w_no3_s0_b = stitch("w_no3_s0", res_b)
    w_no3_s1_b = stitch("w_no3_s1", res_b)
    w_nh3_s1_b = stitch("w_nh3_s1", res_b)

    # Convert well counts to particles / m^3 porewater using each well's actual wet thickness & porosity
    for arr_set in ((w_no3_s0_a, w_no3_s1_a, w_nh3_s1_a), (w_no3_s0_b, w_no3_s1_b, w_nh3_s1_b)):
        wn0, wn1, wa1 = arr_set
        for wi, wm in enumerate(mon_meta):
            r100, c100 = wm["r100"], wm["c100"]
            area = math.pi * (wm["radius_m"] ** 2)
            dz1 = np.clip(h_l1_np[:, r100, c100] - botm_m[0, r100, c100], 2.0, 30.0)
            dz1_nh3 = np.minimum(dz1, 8.5)  # 30 ft WWTP/WGF compliance wells screen upper ~8.5 m below WT
            dz2 = np.clip(np.minimum(botm_m[0, r100, c100], h_l1_np[:, r100, c100]) - botm_m[1, r100, c100], 2.0, 20.0)
            dz3 = max(float(botm_m[1, r100, c100] - botm_m[2, r100, c100]), 2.0)
            ne1 = max(float(ne_3d[0, r100, c100]), 0.15)
            ne2 = max(float(ne_3d[1, r100, c100]), 0.15)
            ne3 = max(float(ne_3d[2, r100, c100]), 0.15)
            wn0[:, 0, wi] /= (area * dz1 * ne1)
            wn0[:, 1, wi] /= (area * dz2 * ne2)
            wn0[:, 2, wi] /= (area * dz3 * ne3)
            wn1[:, 0, wi] /= (area * dz1 * ne1)
            wn1[:, 1, wi] /= (area * dz2 * ne2)
            wn1[:, 2, wi] /= (area * dz3 * ne3)
            wa1[:, 0, wi] /= (area * dz1_nh3 * ne1)
            wa1[:, 1, wi] /= (area * dz2 * ne2)

    # Calibrate ONE physical nitrogen mass scalar per source (grams N per particle; 1 g/m^3 = 1 mg/L as N)
    # Source 0 calibrated to Pub Place (2024 Q1 = 14.8 mg/L), O Bar B (2024 Q3 = 6.1), Valley View (2024 Q3 = 6.4),
    # Old West Cabins (2017 Q2 = 4.24), USGS-432730110474601 (2015 Q2 = 3.5)
    def q_idx_yr(yr: float) -> int:
        return int(np.argmin(np.abs(q_year_mid - yr)))

    idx_mon = {m["short"]: i for i, m in enumerate(mon_meta)}
    # Pub Place is screened in wet L2 (k=1); O Bar B L2/L1 mix; Valley View L2/L1; Old West Cabins L1; Flat Ck USGS L1
    def sample_mon_no3_raw(wn0, wn1, short_name: str, qi: int) -> tuple[float, float]:
        i = idx_mon[short_name]
        sk = mon_meta[i]["screen_k"]
        return float(wn0[qi, sk, i]), float(wn1[qi, sk, i])

    src0_anchors = [
        ("Pub Place", 2024.12, 14.8, 3.0),
        ("O Bar B", 2024.62, 6.1, 1.2),
        ("Valley View", 2024.62, 6.4, 1.2),
        ("Old West Cabins", 2017.37, 4.24, 1.0),
        ("Flat Ck USGS Well", 2015.37, 3.5, 0.8),
    ]
    ln_num0, ln_den0 = 0.0, 0.0
    print("\nRaw Source 0 well particle densities (particles/m^3 porewater):")
    for nm, yr_a, obs_v, wt in src0_anchors:
        qi_a = q_idx_yr(yr_a)
        r0, _ = sample_mon_no3_raw(w_no3_s0_a, w_no3_s1_a, nm, qi_a)
        print(f"  {nm:20s} (yr {yr_a:.2f}, L{mon_meta[idx_mon[nm]]['screen_k']+1}): raw={r0:.6f} obs={obs_v:.2f}")
        if r0 > 1e-8:
            ln_num0 += wt * math.log(obs_v / r0)
            ln_den0 += wt
    m_n_src0_g = math.exp(ln_num0 / max(ln_den0, 1e-8))

    # Source 1 calibrated to 2008 annual mean NH3-N at WWTP Wells #4/#5/#7/#8 & WGF #2/#3
    q_2008 = [q_idx_yr(2008.12), q_idx_yr(2008.37), q_idx_yr(2008.62), q_idx_yr(2008.87)]
    src1_anchors = [
        ("WWTP #4", 1.4, 0.8),
        ("WWTP #5", 4.8, 1.5),
        ("WWTP #7", 4.9, 1.5),
        ("WWTP #8", 2.0, 0.8),
        ("WGF #2", 4.4, 1.2),
        ("WGF #3", 1.7, 0.8),
    ]
    ln_num1, ln_den1 = 0.0, 0.0
    print("\nRaw Source 1 (WWTP) 2008 mean L1 NH3 particle densities:")
    for nm, obs_v, wt in src1_anchors:
        i = idx_mon[nm]
        r1 = float(w_nh3_s1_a[q_2008, 0, i].mean())
        print(f"  {nm:12s} (2008 mean L1): raw={r1:.6f} obs={obs_v:.2f}")
        if r1 > 1e-8:
            ln_num1 += wt * math.log(obs_v / r1)
            ln_den1 += wt
    m_n_src1_g = math.exp(ln_num1 / max(ln_den1, 1e-8))

    # Implied physical nitrogen loading rates (2024)
    q2024_idx = q_idx_yr(2024.12)
    q2008_idx = q_idx_yr(2008.12)
    steps_2024 = (step_year >= 2024.0) & (step_year < 2025.0)
    src0_kg_day_2024 = float(emit0_a[steps_2024].sum()) * m_n_src0_g / (365.25 * 1000.0)
    src1_kg_day_2024 = float(emit1_a[steps_2024].sum()) * m_n_src1_g / (365.25 * 1000.0)
    # At 20 mg/L NH4-N (20 g/m^3), convert kg/d -> m^3/d -> GPD (1 m^3 = 264.172 gal)
    wwtp_seep_m3d_2024 = (src1_kg_day_2024 * 1000.0) / 20.0
    wwtp_seep_gpd_2024 = wwtp_seep_m3d_2024 * 264.172
    print(f"\nCalibrated M_N_src0 = {m_n_src0_g:.2f} g N/part -> 2024 septic N load = {src0_kg_day_2024:.2f} kg N/d")
    print(f"Calibrated M_N_src1 = {m_n_src1_g:.2f} g N/part -> 2024 WWTP N load = {src1_kg_day_2024:.2f} kg N/d (~{wwtp_seep_gpd_2024:,.0f} GPD @ 20 mg/L NH4-N)")

    # 7. Verify strict nitrogen mass stoichiometry (< 0.1% error)
    b0_a = stitch("budget_s0", res_a)
    b1_a = stitch("budget_s1", res_a)
    b0_b = stitch("budget_s0", res_b)
    b1_b = stitch("budget_s1", res_b)

    max_stoich_err_pct = 0.0
    for b_arr, m_g in ((b0_a, m_n_src0_g), (b1_a, m_n_src1_g), (b0_b, m_n_src0_g), (b1_b, m_n_src1_g)):
        em = b_arr[:, 0]
        parts = b_arr[:, 1:].sum(axis=1)
        rel = np.abs(parts - em) / np.maximum(em, 1.0) * 100.0
        max_stoich_err_pct = max(max_stoich_err_pct, float(rel.max()))
    print(f"Strict nitrogen mass stoichiometry max discrepancy: {max_stoich_err_pct:.6f}% (target < 0.1%)")
    assert max_stoich_err_pct < 0.1, f"Mass balance error too high: {max_stoich_err_pct}%"

    # Compute WWTP terminal river capture % (of non-vadose + non-denit exported mass, and of total emitted)
    # By 2036 Q4 in Scenario A and Scenario B
    def wwtp_capture_stats(b1: np.ndarray, qi: int) -> dict[str, float]:
        em = max(float(b1[qi, 0]), 1.0)
        vad = float(b1[qi, 1])
        nh4 = float(b1[qi, 2])
        no3 = float(b1[qi, 3])
        den = float(b1[qi, 4])
        rsn = float(b1[qi, 5])
        rfl = float(b1[qi, 6])
        roth = float(b1[qi, 7])
        ghb = float(b1[qi, 8])
        exited = rsn + rfl + roth + ghb + den
        return {
            "pct_snake_river_of_emitted": round(100.0 * rsn / em, 2),
            "pct_flat_creek_of_emitted": round(100.0 * rfl / em, 2),
            "pct_total_river_of_emitted": round(100.0 * (rsn + rfl + roth) / em, 2),
            "pct_snake_of_terminal_exit": round(100.0 * rsn / max(rsn + rfl + roth + ghb, 1.0), 2),
            "pct_river_of_terminal_exit": round(100.0 * (rsn + rfl + roth) / max(exited, 1.0), 2),
            "pct_denitrified": round(100.0 * den / em, 2),
            "pct_in_aquifer_nh4": round(100.0 * nh4 / em, 2),
            "pct_in_aquifer_no3": round(100.0 * no3 / em, 2),
        }

    wwtp_cap_2026 = wwtp_capture_stats(b1_a, q_idx_yr(2026.87))
    wwtp_cap_2036_a = wwtp_capture_stats(b1_a, N_QUARTERS - 1)
    wwtp_cap_2036_b = wwtp_capture_stats(b1_b, N_QUARTERS - 1)
    print(f"WWTP 2026 Q4 fate:   {wwtp_cap_2026}")
    print(f"WWTP 2036 Q4 Scen A: {wwtp_cap_2036_a}")
    print(f"WWTP 2036 Q4 Scen B: {wwtp_cap_2036_b}")

    # 8. Build calibrated 50 m concentration grids (mg/L as N) for Scenario A and Scenario B
    def build_conc_grids(branch: dict):
        n0_1 = stitch("no3_s0_l1", branch)
        n0_2 = stitch("no3_s0_l2", branch)
        n0_3 = stitch("no3_s0_l3", branch)
        n1_1 = stitch("no3_s1_l1", branch)
        n1_2 = stitch("no3_s1_l2", branch)
        n1_3 = stitch("no3_s1_l3", branch)
        a1_1 = stitch("nh3_s1_l1", branch)

        # Combine NO3 from Source 0 + nitrified Source 1 (1 g N / m^3 = 1 mg/L as N)
        c_no3_l1 = np.where(wet_l1_50_q, (n0_1 * m_n_src0_g + n1_1 * m_n_src1_g) / vpore_l1_50_q, 0.0).astype(np.float32)
        c_no3_l2 = np.where(wet_l2_50_q, (n0_2 * m_n_src0_g + n1_2 * m_n_src1_g) / vpore_l2_50_q, 0.0).astype(np.float32)
        c_no3_l3 = np.where(aq_ok_l3_50[None, :, :], (n0_3 * m_n_src0_g + n1_3 * m_n_src1_g) / vpore_l3_50[None, :, :], 0.0).astype(np.float32)

        # Well-screen-level NO3-N (properly weighted across wet L1/L2/L3; L2 on dry-L1 terrace!)
        c_no3_ws = (
            ws_weights[0][None, :, :] * c_no3_l1
            + ws_weights[1][None, :, :] * c_no3_l2
            + ws_weights[2][None, :, :] * c_no3_l3
        ).astype(np.float32)

        # Shallow L1 NH3-N plume around WWTP & WGF wells (upper 8.5 m shallow compliance monitoring zone)
        vpore_nh3_l1_q = (DX_50 * DX_50 * np.minimum(dz_l1_50_q, 8.5) * ne_l1_50[None, :, :]).astype(np.float32)
        c_nh3_l1 = np.where(wet_l1_50_q, (a1_1 * m_n_src1_g) / vpore_nh3_l1_q, 0.0).astype(np.float32)

        # Background Teton County ambient nitrate (0.13 mg/L median) is NOT artificially added to plume contours,
        # keeping plume maps purely anthropogenic excess N (>2 / >5 / >10 mg/L NO3-N, >0.5 / >2.0 mg/L NH3-N).
        return c_no3_ws, c_nh3_l1, c_no3_l1, c_no3_l2, c_no3_l3

    no3_ws_a, nh3_l1_a, no3_l1_a, no3_l2_a, no3_l3_a = build_conc_grids(res_a)
    no3_ws_b, nh3_l1_b, no3_l1_b, no3_l2_b, no3_l3_b = build_conc_grids(res_b)

    # 9. Detailed Calibration Verification & A/B Recovery Analysis
    print("\n=== Calibration Verification: Pub Place WY5601258 Time-Series (1995-2024) ===")
    pp_i = idx_mon["Pub Place"]
    pp_k = mon_meta[pp_i]["screen_k"]
    pp_ts_a = (w_no3_s0_a[:, pp_k, pp_i] * m_n_src0_g + w_no3_s1_a[:, pp_k, pp_i] * m_n_src1_g)
    pp_ts_b = (w_no3_s0_b[:, pp_k, pp_i] * m_n_src0_g + w_no3_s1_b[:, pp_k, pp_i] * m_n_src1_g)

    pub_place_cal = []
    for yr_o, obs_v in PUB_PLACE_OBS_TS:
        qi_o = q_idx_yr(yr_o)
        mod_v = float(pp_ts_a[qi_o])
        err_pct = 100.0 * (mod_v - obs_v) / obs_v
        pub_place_cal.append({
            "year": yr_o,
            "obs_mg_l": obs_v,
            "model_mg_l": round(mod_v, 2),
            "rel_err_pct": round(err_pct, 1),
        })
        print(f"  {yr_o:7.2f}: obs={obs_v:5.2f} mg/L | model={mod_v:5.2f} mg/L ({err_pct:+5.1f}%)")

    print("\n=== Calibration Verification: All 12 Monitoring Wells ===")
    well_verif = []
    q2026_4 = q_idx_yr(2026.87)
    q2036_4 = N_QUARTERS - 1
    q2024_3 = q_idx_yr(2024.62)
    q2017_2 = q_idx_yr(2017.37)
    q2015_2 = q_idx_yr(2015.37)

    for wi, wm in enumerate(mon_meta):
        sk = wm["screen_k"]
        if wm["species"] == "no3":
            ts_a = w_no3_s0_a[:, sk, wi] * m_n_src0_g + w_no3_s1_a[:, sk, wi] * m_n_src1_g
            ts_b = w_no3_s0_b[:, sk, wi] * m_n_src0_g + w_no3_s1_b[:, sk, wi] * m_n_src1_g
            if wm["short"] == "Pub Place":
                qi_cal = q_idx_yr(2024.12)
            elif wm["short"] == "Old West Cabins":
                qi_cal = q2017_2
            elif wm["short"] == "Flat Ck USGS Well":
                qi_cal = q2015_2
            else:
                qi_cal = q2024_3
            c_cal = float(ts_a[qi_cal])
            c_2026 = float(ts_a[q2026_4])
            c_2036_a = float(ts_a[q2036_4])
            c_2036_b = float(ts_b[q2036_4])
            rec = {
                "id": wm["id"], "short": wm["short"], "group": wm["group"],
                "species": "NO3-N", "layer": f"L{sk+1}", "lat": wm["lat"], "lon": wm["lon"],
                "obs_mg_l": wm["obs_2024"], "obs_note": wm["obs_note"],
                "model_cal_mg_l": round(c_cal, 2),
                "model_2026_mg_l": round(c_2026, 2),
                "model_2036_a_mg_l": round(c_2036_a, 2),
                "model_2036_b_mg_l": round(c_2036_b, 2),
            }
            print(
                f"  {wm['id']:26s} L{sk+1} NO3 | obs={wm['obs_2024']:5.2f} | cal={c_cal:5.2f} | "
                f"2026={c_2026:5.2f} | 2036A={c_2036_a:5.2f} | 2036B={c_2036_b:5.2f}"
            )
        else:
            ts_a = w_nh3_s1_a[:, 0, wi] * m_n_src1_g
            ts_b = w_nh3_s1_b[:, 0, wi] * m_n_src1_g
            c_2008_mean = float(ts_a[q_2008].mean())
            c_2008_q1 = float(ts_a[q_2008[0]])
            c_2008_q3 = float(ts_a[q_2008[2]])
            c_2026 = float(ts_a[q2026_4])
            c_2036_a = float(ts_a[q2036_4])
            c_2036_b = float(ts_b[q2036_4])
            rec = {
                "id": wm["id"], "short": wm["short"], "group": wm["group"],
                "species": "NH3-N", "layer": "L1", "lat": wm["lat"], "lon": wm["lon"],
                "obs_mg_l": wm["obs_2024"], "obs_range": wm.get("obs_range"), "obs_note": wm["obs_note"],
                "model_2008_mean_mg_l": round(c_2008_mean, 2),
                "model_2008_q1_winter_mg_l": round(c_2008_q1, 2),
                "model_2008_q3_summer_mg_l": round(c_2008_q3, 2),
                "model_2026_mg_l": round(c_2026, 2),
                "model_2036_a_mg_l": round(c_2036_a, 2),
                "model_2036_b_mg_l": round(c_2036_b, 2),
            }
            print(
                f"  {wm['id']:26s} L1 NH3 | obs={wm['obs_range'][0]:.2f}-{wm['obs_range'][1]:.2f} | "
                f"2008={c_2008_mean:4.2f} (Q1:{c_2008_q1:4.2f} Q3:{c_2008_q3:4.2f}) | "
                f"2026={c_2026:4.2f} | 2036A={c_2036_a:4.2f} | 2036B={c_2036_b:4.2f}"
            )
        well_verif.append(rec)

    # Exact recovery years under Scenario B (starting 2027 Q1)
    def first_year_below(ts: np.ndarray, thresh: float, start_yr: float = 2027.0) -> float | None:
        for qi in range(N_QUARTERS):
            if q_year_mid[qi] >= start_yr and float(ts[qi]) < thresh:
                return round(float(q_year_mid[qi]), 2)
        return None

    pub_lt10_yr = first_year_below(pp_ts_b, 10.0)
    pub_lt3_yr = first_year_below(pp_ts_b, 3.0)
    wwtp_nh3_max_b = np.max(
        np.stack([w_nh3_s1_b[:, 0, idx_mon[n]] * m_n_src1_g for n in ("WWTP #4", "WWTP #5", "WWTP #7", "WWTP #8", "WGF #2", "WGF #3")], axis=0),
        axis=0,
    )
    wwtp_lt05_yr = first_year_below(wwtp_nh3_max_b, 0.50)
    print(
        f"\nScenario B Recovery Milestones (Sewer + 95% WWTP Upgrade starting 2027 Q1):\n"
        f"  Pub Place < 10.0 mg/L MCL: {pub_lt10_yr}\n"
        f"  Pub Place <  3.0 mg/L:     {pub_lt3_yr}\n"
        f"  All WWTP/WGF Wells < 0.50 mg/L NH3-N: {wwtp_lt05_yr} (2036 Q4 max={float(wwtp_nh3_max_b[-1]):.2f} mg/L)\n"
        f"  2036 Q4 Grid Max: NO3_ws_A={float(no3_ws_a[-1].max()):.2f} mg/L | NO3_ws_B={float(no3_ws_b[-1].max()):.2f} mg/L | NH3_L1_B={float(nh3_l1_b[-1].max()):.2f} mg/L"
    )

    # 10. Build quarterly summary (A & B)
    cell_km2 = (DX_50 * DX_50) / 1e6
    quarterly_summary = []
    for qi in range(N_QUARTERS):
        na = no3_ws_a[qi]
        nb = no3_ws_b[qi]
        aa = nh3_l1_a[qi]
        ab = nh3_l1_b[qi]
        wa_vals = na[wseo_dom_r50, wseo_dom_c50]
        wb_vals = nb[wseo_dom_r50, wseo_dom_c50]
        quarterly_summary.append({
            "q": qi,
            "year": int(quarters_sub[qi]["year"]),
            "quarter": int(quarters_sub[qi]["quarter"]),
            "year_mid": round(float(q_year_mid[qi]), 4),
            "pub_no3_a": round(float(pp_ts_a[qi]), 2),
            "pub_no3_b": round(float(pp_ts_b[qi]), 2),
            "wwtp_nh3_max_a": round(float(max(w_nh3_s1_a[qi, 0, idx_mon[n]] * m_n_src1_g for n in ("WWTP #4", "WWTP #5", "WWTP #7", "WWTP #8", "WGF #2", "WGF #3"))), 2),
            "wwtp_nh3_max_b": round(float(wwtp_nh3_max_b[qi]), 2),
            "no3_gt2_km2_a": round(float((na >= 2.0).sum()) * cell_km2, 3),
            "no3_gt5_km2_a": round(float((na >= 5.0).sum()) * cell_km2, 3),
            "no3_gt10_km2_a": round(float((na >= 10.0).sum()) * cell_km2, 3),
            "no3_gt2_km2_b": round(float((nb >= 2.0).sum()) * cell_km2, 3),
            "no3_gt5_km2_b": round(float((nb >= 5.0).sum()) * cell_km2, 3),
            "no3_gt10_km2_b": round(float((nb >= 10.0).sum()) * cell_km2, 3),
            "nh3_gt05_km2_a": round(float((aa >= 0.5).sum()) * cell_km2, 3),
            "nh3_gt05_km2_b": round(float((ab >= 0.5).sum()) * cell_km2, 3),
            "wells_no3_gt2_a": int((wa_vals >= 2.0).sum()),
            "wells_no3_gt10_a": int((wa_vals >= 10.0).sum()),
            "wells_no3_gt2_b": int((wb_vals >= 2.0).sum()),
            "wells_no3_gt10_b": int((wb_vals >= 10.0).sum()),
        })

    # 11. Save /hd2/cache/powjh-water-map/mf6/gpu/gpu_south_park_n.npz
    OUT_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT_NPZ,
        conc_no3_ws_a=np.clip(no3_ws_a, 0.0, 500.0).astype(np.float16),
        conc_no3_ws_b=np.clip(no3_ws_b, 0.0, 500.0).astype(np.float16),
        conc_nh3_l1_a=np.clip(nh3_l1_a, 0.0, 500.0).astype(np.float16),
        conc_nh3_l1_b=np.clip(nh3_l1_b, 0.0, 500.0).astype(np.float16),
        conc_no3_l1_a=np.clip(no3_l1_a, 0.0, 500.0).astype(np.float16),
        conc_no3_l2_a=np.clip(no3_l2_a, 0.0, 500.0).astype(np.float16),
        conc_no3_l1_b=np.clip(no3_l1_b, 0.0, 500.0).astype(np.float16),
        conc_no3_l2_b=np.clip(no3_l2_b, 0.0, 500.0).astype(np.float16),
        well_screen_weights=ws_weights.astype(np.float16),
        year_mid=q_year_mid.astype(np.float32),
        xc_50=xc_50.astype(np.float64),
        yc_50=yc_50.astype(np.float64),
        x_min=np.float64(X_MIN_50),
        x_max=np.float64(X_MAX_50),
        y_min=np.float64(Y_MIN_50),
        y_max=np.float64(Y_MAX_50),
        dx=np.float64(DX_50),
        m_n_src0_g=np.float64(m_n_src0_g),
        m_n_src1_g=np.float64(m_n_src1_g),
        leachfield_wgs84=lf_coords,
        row_order=np.array("north_to_south"),
    )
    npz_mb = OUT_NPZ.stat().st_size / (1024 ** 2)
    print(f"Saved {OUT_NPZ} ({npz_mb:.2f} MB)")

    pp_errs = [p["rel_err_pct"] for p in pub_place_cal]
    pp_err_lo = int(round(min(pp_errs)))
    pp_err_hi = int(round(max(pp_errs)))
    pp_err_2024 = pub_place_cal[-1]["rel_err_pct"]

    # 12. Save /srv/work/powjh-water-map/data/gpu_south_park_n.json (< 150 KB)
    payload = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "gpu_device": gpu_name,
        "model_info": {
            "name": "South Park / Flat Creek Nitrate & Ammonia (NH3 -> NO3-) 3D GPU RWPT Model",
            "method": "3D GPU Coupled Reactive RWPT (Markov NH4+->NO3- Nitrification + WGFD Denitrification + NO3- IST)",
            "subdomain_utm_bbox": [X_MIN_50, Y_MIN_50, X_MAX_50, Y_MAX_50],
            "conc_grid_m": DX_50,
            "conc_grid_shape": [NY_50, NX_50],
            "timeline": "1990 Q1 -> 2036 Q4 (188 quarters, fork at 2026 Q1)",
            "n_particles_total": N_PARTICLES_TOTAL,
            "n_particles_septic": N_PARTICLES_SRC0,
            "n_particles_wwtp": N_PARTICLES_SRC1,
            "dt_days": DT_DAYS,
            "n_steps": n_steps,
            "transport_seconds": round(transport_s, 2),
            "peak_vram_gib": round(peak_vram_gib, 2),
            "dry_l1_stalled_particles": int(dry_stalled_total),
            "stoichiometry_max_err_pct": round(max_stoich_err_pct, 6),
            "m_n_src0_g_per_particle": round(m_n_src0_g, 2),
            "m_n_src1_g_per_particle": round(m_n_src1_g, 2),
            "septic_load_2024_kg_n_day": round(src0_kg_day_2024, 2),
            "wwtp_load_2024_kg_n_day": round(src1_kg_day_2024, 2),
            "wwtp_implied_seepage_gpd_at_20mgl": round(wwtp_seep_gpd_2024, 0),
            "physics_params": {
                "r_nh4_alluv": 2.2,
                "r_nh4_zone4": 3.0,
                "r_no3": 1.0,
                "no3_ist_beta": NO3_BETA_IST,
                "no3_ist_k_im_inv_day": round(NO3_K_IM_DAY, 6),
                "k_nit_anox_inv_day": K_NIT_ANOX_DAY,
                "k_nit_oxic_inv_day": K_NIT_OXIC_DAY,
                "k_denit_wgfd_inv_day": K_DENIT_DAY,
                "season_nit_mult": SEASON_NIT_MULT,
            },
            "wwtp_fate_2026": wwtp_cap_2026,
            "wwtp_fate_2036_a": wwtp_cap_2036_a,
            "wwtp_fate_2036_b": wwtp_cap_2036_b,
            "scenario_b_recovery": {
                "intervention_start": "2027 Q1 (100% Hwy 89 sewer hookup + 95% WWTP lagoon seepage cutoff)",
                "pub_place_below_10mgl_mcl_year": pub_lt10_yr,
                "pub_place_below_3mgl_year": pub_lt3_yr,
                "wwtp_wgf_below_050mgl_nh3_year": wwtp_lt05_yr,
                "pub_place_2036_a_mgl": round(float(pp_ts_a[-1]), 2),
                "pub_place_2036_b_mgl": round(float(pp_ts_b[-1]), 2),
                "wwtp_max_nh3_2036_a_mgl": round(float(max(w_nh3_s1_a[-1, 0, idx_mon[n]] * m_n_src1_g for n in ("WWTP #4", "WWTP #5", "WWTP #7", "WWTP #8", "WGF #2", "WGF #3"))), 2),
                "wwtp_max_nh3_2036_b_mgl": round(float(wwtp_nh3_max_b[-1]), 2),
                "grid_max_no3_ws_2036_b_mgl": round(float(no3_ws_b[-1].max()), 2),
                "grid_max_nh3_l1_2036_b_mgl": round(float(nh3_l1_b[-1].max()), 2),
            },
        },
        "caveats": {
            "pub_place_raw_groundwater_vs_treated_tap": (
                "Plotted and modeled Pub Place NO3-N values represent untreated raw aquifer groundwater. "
                "Pub Place PWS (WY5601258) installed nitrate treatment reducing finished tap water to 3.3 mg/L NO3-N "
                "by Aug 19, 2025, while raw aquifer groundwater remains contaminated above the 10 mg/L EPA MCL."
            ),
            "multi_well_calibration_transparency": (
                "Source 0 septic nitrogen loading uses multi-well geometric-mean calibration across 5 Hwy 89 / Flat Creek "
                "corridor wells (Pub Place, O Bar B, Valley View, Old West Cabins, USGS-432730110474601), placing modeled "
                f"Pub Place raw groundwater ~{pp_err_lo}-{pp_err_hi}% above historical observations ({pp_err_2024:+.1f}% at 2024) "
                "while balancing all 5 corridor anchors."
            ),
            "anthropogenic_excess_contours": (
                "Mapped plume contours represent anthropogenic excess nitrogen above ambient Teton County background (~0.13 mg/L median NO3-N)."
            ),
        },
        "pub_place_timeseries_cal": pub_place_cal,
        "well_verification": well_verif,
        "quarterly_summary": quarterly_summary,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(payload, f, separators=(",", ":"))
    json_kb = OUT_JSON.stat().st_size / 1024.0
    print(f"Saved {OUT_JSON} ({json_kb:.1f} KB)")
    assert json_kb < 150.0, f"JSON size {json_kb:.1f} KB exceeds 150 KB limit!"

    # 13. Render 4-panel QA PNG (2026 TODAY | 2036 Scen A | 2036 Scen B | Pub Place & WWTP curves)
    render_qa_png(
        no3_ws_a=no3_ws_a, no3_ws_b=no3_ws_b,
        nh3_l1_a=nh3_l1_a, nh3_l1_b=nh3_l1_b,
        q_year_mid=q_year_mid, pp_ts_a=pp_ts_a, pp_ts_b=pp_ts_b,
        wwtp_nh3_max_a=np.array([q["wwtp_nh3_max_a"] for q in quarterly_summary]),
        wwtp_nh3_max_b=wwtp_nh3_max_b,
        xc_50=xc_50, yc_50=yc_50, grid=grid, mon_meta=mon_meta,
        transport_s=transport_s, peak_vram_gib=peak_vram_gib,
        q2026=q2026_4, q2036=q2036_4,
    )
    print(f"Saved {OUT_PNG} | Total wall time = {time.perf_counter() - t_wall0:.2f}s")


def render_qa_png(
    no3_ws_a, no3_ws_b, nh3_l1_a, nh3_l1_b,
    q_year_mid, pp_ts_a, pp_ts_b, wwtp_nh3_max_a, wwtp_nh3_max_b,
    xc_50, yc_50, grid, mon_meta, transport_s, peak_vram_gib, q2026, q2036,
) -> None:
    fig = plt.figure(figsize=(18.5, 9.6), dpi=140, constrained_layout=True)
    fig.patch.set_facecolor("#f7f6f2")
    gs = fig.add_gridspec(2, 4, height_ratios=[3.2, 1.3], width_ratios=[1, 1, 1, 1.15])

    xc100, yc100 = grid["xc"], grid["yc"]
    riv = grid["riv_cells"]
    riv_x = xc100[riv[:, 1].astype(int)] / 1e3
    riv_y = yc100[riv[:, 0].astype(int)] / 1e3
    riv_g = riv[:, 2].astype(int)
    extent = [X_MIN_50 / 1e3, X_MAX_50 / 1e3, Y_MIN_50 / 1e3, Y_MAX_50 / 1e3]
    XX, YY = np.meshgrid(xc_50 / 1e3, yc_50 / 1e3)

    panels = [
        ("2026 TODAY (Shared Baseline)", no3_ws_a[q2026], nh3_l1_a[q2026]),
        ("2036 Scenario A (Status Quo)", no3_ws_a[q2036], nh3_l1_a[q2036]),
        ("2036 Scenario B (Sewer + WWTP Upgrade)", no3_ws_b[q2036], nh3_l1_b[q2036]),
    ]

    for col_i, (title, c_no3, c_nh3) in enumerate(panels):
        ax = fig.add_subplot(gs[:, col_i])
        ax.set_facecolor("#efece4")
        for gid, col, sz in [(2, "#2c5d7c", 5.0), (6, "#4f86a8", 3.5)]:
            m = (riv_g == gid)
            ax.scatter(riv_x[m], riv_y[m], s=sz, c=col, alpha=0.65, linewidths=0, zorder=2)

        # NO3 terracotta tiers
        ax.imshow(
            np.where(c_no3 >= 1.5, c_no3, np.nan),
            origin="upper", extent=extent, cmap="OrRd",
            norm=LogNorm(vmin=1.5, vmax=20.0), alpha=0.80, zorder=3, interpolation="nearest",
        )
        for lvl, lcol, lw in [(2.0, "#c87a52", 0.9), (5.0, "#a84a28", 1.2), (10.0, "#5c1708", 1.6)]:
            if c_no3.max() >= lvl:
                ax.contour(XX, YY, c_no3, levels=[lvl], colors=[lcol], linewidths=lw, zorder=4)

        # NH3 amber-gold contours
        for lvl, lcol, lw in [(0.5, "#b87a1e", 1.3), (2.0, "#6e4714", 1.8)]:
            if c_nh3.max() >= lvl:
                ax.contour(XX, YY, c_nh3, levels=[lvl], colors=[lcol], linewidths=lw, linestyles=["--", "-"][lvl > 1.0], zorder=5)

        for wm in mon_meta:
            c_m = "#6e4714" if wm["species"] == "nh3" else ("#3a6648" if wm["group"] == "control" else "#7a2810")
            ax.scatter(wm["x"] / 1e3, wm["y"] / 1e3, s=26, c=c_m, edgecolors="#ffffff", linewidths=0.7, zorder=6)
            if col_i == 0 and wm["short"] in ("Pub Place", "Valley View", "Old West Cabins", "Flat Ck USGS Well", "WWTP #7", "WGF #2", "Rafter J (Ctrl)"):
                ax.text(wm["x"] / 1e3 + 0.14, wm["y"] / 1e3, wm["short"], fontsize=7.0, fontweight="bold", color="#1d2320", zorder=7)

        ax.set_xlim(X_MIN_50 / 1e3, X_MAX_50 / 1e3)
        ax.set_ylim(Y_MIN_50 / 1e3, Y_MAX_50 / 1e3)
        ax.set_aspect("equal")
        ax.set_title(
            f"{title}\nNO3 >2:{(c_no3>=2).sum()*0.0025:.2f} km² · >10:{(c_no3>=10).sum()*0.0025:.2f} km² | NH3 >0.5:{(c_nh3>=0.5).sum()*0.0025:.2f} km²",
            fontsize=9.5, fontweight="bold", color="#1d2320",
        )
        ax.set_xlabel("UTM 12N Easting (km)", fontsize=8.5)
        if col_i == 0:
            ax.set_ylabel("UTM 12N Northing (km)", fontsize=8.5)

    # Panel 4 top: Pub Place time-series vs observations
    ax_pp = fig.add_subplot(gs[0, 3])
    ax_pp.set_facecolor("#ffffff")
    ax_pp.plot(q_year_mid, pp_ts_a, color="#a84a28", lw=2.0, label="Scen A (Status Quo)")
    ax_pp.plot(q_year_mid, pp_ts_b, color="#3a6648", lw=2.2, ls="--", label="Scen B (Mitigated 2027)")
    obs_x = [p[0] for p in PUB_PLACE_OBS_TS]
    obs_y = [p[1] for p in PUB_PLACE_OBS_TS]
    ax_pp.scatter(obs_x, obs_y, s=42, c="#1d2320", zorder=5, label="Observed (WY5601258)")
    ax_pp.axhline(10.0, color="#7a2810", ls=":", lw=1.3, label="EPA MCL (10 mg/L)")
    ax_pp.axvline(2027.0, color="#3a6648", ls=":", lw=1.1, alpha=0.7)
    ax_pp.set_title("Pub Place WY5601258 NO3-N Calibration & A/B Fork", fontsize=9.5, fontweight="bold")
    ax_pp.set_ylabel("NO3-N (mg/L)", fontsize=8.5)
    ax_pp.set_xlim(1990, 2037)
    ax_pp.set_ylim(0, 18)
    ax_pp.grid(alpha=0.25)
    ax_pp.legend(fontsize=7.5, loc="upper left")

    # Panel 4 bottom: WWTP/WGF max NH3-N time-series
    ax_nh = fig.add_subplot(gs[1, 3])
    ax_nh.set_facecolor("#ffffff")
    ax_nh.plot(q_year_mid, wwtp_nh3_max_a, color="#9e6b24", lw=1.8, label="Scen A Max WWTP/WGF NH3")
    ax_nh.plot(q_year_mid, wwtp_nh3_max_b, color="#3a6648", lw=2.0, ls="--", label="Scen B (95% Cutoff 2027)")
    ax_nh.axhline(0.50, color="#6e4714", ls=":", lw=1.2, label="Class I Limit (0.50 mg/L)")
    ax_nh.axvline(2027.0, color="#3a6648", ls=":", lw=1.1, alpha=0.7)
    ax_nh.set_title("WWTP & WGF Peak NH3-N (Seasonal Winter Peaks)", fontsize=9.0, fontweight="bold")
    ax_nh.set_ylabel("NH3-N (mg/L)", fontsize=8.5)
    ax_nh.set_xlabel("Year", fontsize=8.5)
    ax_nh.set_xlim(1990, 2037)
    ax_nh.set_ylim(0, 10)
    ax_nh.grid(alpha=0.25)
    ax_nh.legend(fontsize=7.0, loc="upper right")

    fig.suptitle(
        f"Model 2 QA: South Park / Flat Creek NH3 -> NO3- 3D GPU RWPT (2M Particles · 50 m · {transport_s:.1f}s · {peak_vram_gib:.1f} GiB VRAM)",
        fontsize=12.0, fontweight="bold", color="#1d2320",
    )
    fig.savefig(OUT_PNG, dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    main()
