#!/usr/bin/env python3
"""Build 2D steady-state Darcy groundwater flow field binary & metadata
for Jackson Hole Water & Geology (powjh-water-map).

Coarsens data/hydro_grid.bin 2x (1120x860 -> 560x430, ~100m spacing),
classifies surficial/bedrock geology into 6 calibrated Teton County
hydrogeologic units, fits a valley-scale thin-plate spline head prior in
normalized UTM 12N km coordinates, solves a steady-state 2D Darcy PDE with
Red-Black SOR and no-flow bedrock/butte boundaries, runs spill-bounded
Priority-Flood depression fill + Laplace smoothing, and emits:

  - data/flow_field.bin       (2,408,000 bytes exact; 6 contiguous arrays)
  - data/flow_field_meta.json (grid spec, hydro classes, stream regimes,
                               contaminant presets, release scenarios, and
                               calibration statistics)

Run with ~/.venv/bin/python (requires numpy, scipy, pyproj, shapely, requests).
"""

from __future__ import annotations

import argparse
import datetime as dt
import gzip
import heapq
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyproj
import requests
from scipy.interpolate import RBFInterpolator
from scipy.ndimage import binary_fill_holes, distance_transform_edt, label
from scipy.spatial import cKDTree
import shapely
from shapely.geometry import box as shapely_box, shape as shapely_shape
from shapely.ops import unary_union

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
NHD_CACHE_PATH = Path("/hd2/cache/powjh-water-map/nhd_streams_cache.json")
NHD_MAPSERVER_BASE = "https://hydro.nationalmap.gov/arcgis/rest/services/nhd/MapServer"

STUDY_BBOX = (-111.06, 43.25, -110.50, 43.68)  # [west, south, east, north]
TARGET_NX = 560
TARGET_NY = 430
TARGET_CELLS = TARGET_NX * TARGET_NY  # 240,800
TARGET_TOTAL_BYTES = TARGET_CELLS * (2 + 2 + 2 + 2 + 1 + 1)  # 2,408,000

FT_TO_M = 0.3048
M_TO_FT = 1.0 / FT_TO_M
M_TO_MI = 1.0 / 1609.344

# Solver & physical calibration constants
TPS_SMOOTHING_KM = 4.0
ACTIVE_MAX_GROUND_FT = 7050.0
ACTIVE_NEAR_WELL_M = 2400.0
ACTIVE_ALLUVIAL_WELL_M = 4200.0
ACTIVE_MAX_DEPTH_FT = 350.0
MIN_ISLAND_CELLS = 30

T_EFF_EXPONENT = 0.60
ALPHA_PRIOR_RATIO = 0.008
SOR_ITERATIONS = 300
SOR_OMEGA = 1.55

DEPRESSION_FILL_CAP_FT = 25.0
DEPRESSION_FILL_EPS_FT = 1e-4
LAPLACE_SMOOTH_PASSES = 30

VEL_SOFT_CAP_START_FT_DAY = 65.0
VEL_SOFT_CAP_MAX_FT_DAY = 85.0

# Localized USGS SIR 2013-5184 (Wright 2013) calibration for the Jackson Hole Airport
# (JAC) – Golf & Tennis Pinedale glacial outwash terrace (Class 3 Qtg):
# 14 airport monitoring wells measured K = 1,200–2,900 ft/day, n_e = 0.30,
# gradient 0.0066–0.0070 ft/ft, and pore velocity 25–68 ft/day.
JAC_OUTWASH_BBOX = (-110.785, 43.555, -110.700, 43.645)  # [west, south, east, north]
JAC_OUTWASH_K_FT_DAY = 1550.0
JAC_OUTWASH_NE = 0.30
JAC_OUTWASH_TAPER_DEG = 0.002  # smooth 2-cell boundary taper on Class 3 cells only

# 6 calibrated Teton County hydrogeologic classes
# (USGS WRI 95-4204, USGS SIR 2009-5160 / 2016-5160, Nelson Engineering 1992,
#  Wright 2013, Trihydro 2024 WQMP DRASTIC, Hoback CSM 2024)
HYDRO_CLASSES: dict[str, dict[str, Any]] = {
    "1": {
        "id": 1,
        "label": "Coarse Snake River Alluvium / Outwash",
        "k_ft_day": 950.0,
        "ne": 0.28,
        "v_vad_ft_day": 4.0,
        "porosity_note": (
            "Open-framework cobbles, gravel, and sand along modern channels and "
            "outwash terraces (USGS WRI 95-4204; SIR 2009-5160); rapid preferential "
            "percolation with minimal filtration."
        ),
    },
    "2": {
        "id": 2,
        "label": "Floodplain / Overbank Alluvium",
        "k_ft_day": 650.0,
        "ne": 0.26,
        "v_vad_ft_day": 2.2,
        "porosity_note": (
            "Stratified alluvial gravel and sand with silty overbank lenses "
            "(USGS SIR 2009-5160; Nelson Eng. 1992); seasonally high water table."
        ),
    },
    "3": {
        "id": 3,
        "label": "Alluvial Fan & Terrace Gravel",
        "k_ft_day": 420.0,
        "ne": 0.24,
        "v_vad_ft_day": 3.0,
        "porosity_note": (
            "Poorly to moderately sorted fan and bench gravels flanking valley "
            "margins (Wright 2013; Trihydro 2024 WQMP DRASTIC)."
        ),
    },
    "4": {
        "id": 4,
        "label": "Glacial Drift, Moraine & Loess",
        "k_ft_day": 160.0,
        "ne": 0.18,
        "v_vad_ft_day": 0.8,
        "porosity_note": (
            "Silty loess mantles and heterogeneous Bull Lake / Pinedale drift with "
            "interbedded outwash lenses (USGS SIR 2016-5160)."
        ),
    },
    "5": {
        "id": 5,
        "label": "Landslide, Colluvium & Tertiary Deposits",
        "k_ft_day": 35.0,
        "ne": 0.12,
        "v_vad_ft_day": 0.4,
        "porosity_note": (
            "Matrix-supported landslide debris, colluvium, and tuffaceous Camp Davis "
            "/ Teewinot basin fill (Hoback CSM 2024)."
        ),
    },
    "6": {
        "id": 6,
        "label": "Fractured Sedimentary / Carbonate Bedrock",
        "k_ft_day": 12.0,
        "ne": 0.06,
        "v_vad_ft_day": 0.25,
        "porosity_note": (
            "Low-matrix-porosity Mesozoic shale/sandstone and Paleozoic carbonates "
            "where groundwater moves preferentially along fractures (Hoback CSM 2024)."
        ),
    },
}

# Explicit symbol mapping covering 100% of hydro_grid_meta.json["geol_palette"]
CLASS1_SYMBOLS = {
    "Qal", "Qag", "Qa", "Qob", "Qo4j", "Qo",
    "a", "at", "tobl", "top", "top2", "top3", "obl", "to",
    "Water", "water", "H2O",
}
CLASS2_SYMBOLS = {
    "Qfp", "Qfp1", "Qfp2", "fp",
}
CLASS3_SYMBOLS = {
    "Qf", "Qtg", "Qt", "Qfg",
    "ta", "t", "td", "tda", "f", "fa", "fc", "fs", "fsa", "fdsa", "af", "afs", "b",
}
CLASS4_SYMBOLS = {
    "Qg", "Qg2", "Qg3", "Qg4", "Qg2+Qc", "Qgt", "QTg", "QTgd", "Tg1",
    "Ql", "Qlb", "Qs", "Qwl", "Qtr",
    "Qbog", "Qbrm", "Qbro", "Qjlo",
    "g", "gm", "gl", "m", "gbl", "gc", "ge", "gh", "gp",
    "gG", "gGr", "grG", "grR", "Ggsc", "Ggrc", "qrR", "erR", "Ice",
}
CLASS5_SYMBOLS = {
    "Qls", "Qlso", "Qlsoo", "Qlsy", "Qlt", "Qlg",
    "Qc", "Qta", "Qtf", "Qb", "Qsb", "Qly", "Qlys", "QTc", "QTcg",
    "l", "c", "r",
    "csr", "csR", "cRs", "rsc", "rsR", "rsa", "rcR", "rcRs", "srR",
    "rR", "rRe", "rRs", "rRcs", "rRsc", "rRse",
    "Tcd", "Tcdc", "Tte", "Ttec", "Ttem", "Tsm",
    "Th", "Thb", "Thr", "Ths", "Tp", "Tpp", "Td",
    "Tab", "Ta", "Tb", "Tc", "Tcgn", "Tg", "Tgp", "Tii", "To", "Ts", "Tsi",
    "TKp", "Tr", "Trb",
}
CLASS6_SYMBOLS = {
    # Surficial bedrock outcrops
    "Rcr", "Rcrs", "Rcs", "Rcsr", "Rrc", "Rrcs", "Rrs", "Rrsc", "Rsc", "Rscr", "Rsr",
    # Cretaceous & Jurassic-Cretaceous
    "Ka", "Kb", "Kbr", "Kc", "Kcv", "Kcvr", "Kcvv", "Kf", "Kg", "Kmd", "Kmr", "Kmt",
    "Kmv", "Ks", "Ksb", "Kso", "Kt", "Ku", "KJ", "KJc", "KJg", "KJm",
    # Jurassic & Jurassic-Triassic
    "Jst", "JTrnd", "JTrn", "JTr", "Jt", "Jsp", "Jgs", "Jls", "Jsg", "Jus",
    # Triassic bedrock (distinct from Tertiary Tr / Trb)
    "Tra", "Trc", "Trcd", "Trcm", "Trd", "Trp", "Trr", "Trrp", "Trt", "Trw",
    # Permian / Pennsylvanian / Mississippian / Devonian / Ordovician / Cambrian / Precambrian
    "PIPMa", "PIPMw", "PIPw", "PPNMwa", "PNMta", "PM", "Pp",
    "IPMa", "IPMta", "IPMw", "IPt",
    "MD", "Mm", "Mb", "Mad", "Dd", "Ob", "OЄ", "Є",
    "Cdc", "Cf", "Cg", "Cgd", "Cgf", "Cgg", "Cgl", "Cgp", "Cgv", "Cp", "Cw", "Cwf",
    "PCd", "pC", "pCgm", "pЄ",
    "Wag", "Wg", "Wgm", "Wgn", "Wi", "Wmu", "Wom", "Woo", "Wr", "Ww", "WVsv", "Xg", "Xmo",
}

CONTAMINANT_PRESETS: list[dict[str, Any]] = [
    {
        "id": "nitrate",
        "label": "Nitrate (NO₃-N) — Septic & Wastewater",
        "short_label": "Nitrate",
        "color_hex": "#a84a28",
        "retardation_by_class": {
            "1": 1.0,
            "2": 1.0,
            "3": 1.0,
            "4": 1.05,
            "5": 1.05,
            "6": 1.0,
        },
        "half_life_days": None,
        "vadose_attenuation_mode": "exponential_mild",
        "vadose_atten_factor": 0.85,
        "vadose_lambda_ft": 120.0,
        "max_plume_thickness_ft": 45.0,
        "mcl_label": "10 mg/L EPA MCL (county background ~0.13 mg/L; >3 mg/L = human impact)",
        "local_evidence": (
            "Pub Place PWS reached 14.8 mg/L (Mar 2024); Hoback Junction private and "
            "public wells exceed the 10 mg/L MCL; O Bar B (6.1 mg/L) and Valley View "
            "(6.4 mg/L) show persistent multi-year upward trends (TCD / WDEQ / Hoback CSM 2024)."
        ),
    },
    {
        "id": "ecoli",
        "label": "E. coli & Fecal Bacteria",
        "short_label": "E. coli",
        "color_hex": "#8c2d52",
        "retardation_by_class": {
            "1": 1.15,
            "2": 1.35,
            "3": 1.5,
            "4": 2.4,
            "5": 3.2,
            "6": 1.2,
        },
        "half_life_days": 14.0,
        "vadose_attenuation_mode": "filtration_strong",
        "vadose_atten_factor": 0.15,
        "vadose_lambda_ft": 4.0,
        "max_plume_thickness_ft": 20.0,
        "mcl_label": "0 CFU/100 mL drinking water; 126 MPN/100 mL WDEQ recreation",
        "local_evidence": (
            "All 14.7 mi of Class 1 Fish Creek and lower Flat Creek are 303(d)-listed "
            "for E. coli impairment (since 2020); >450 buried leachfields intersect "
            "shallow Fish Creek groundwater; TCHD notes frequent positive bacteria tests in Hoback wells."
        ),
    },
    {
        "id": "phosphorus",
        "label": "Phosphorus (PO₄-P) — UIC & Septic",
        "short_label": "Phosphorus",
        "color_hex": "#4a6b53",
        "retardation_by_class": {
            "1": 3.5,
            "2": 5.0,
            "3": 6.5,
            "4": 12.0,
            "5": 16.0,
            "6": 4.0,
        },
        "half_life_days": None,
        "vadose_attenuation_mode": "sorption_moderate",
        "vadose_atten_factor": 0.30,
        "vadose_lambda_ft": 12.0,
        "max_plume_thickness_ft": 35.0,
        "mcl_label": "0.05–0.10 mg/L nuisance algae threshold (Class 1 surface waters)",
        "local_evidence": (
            "WDEQ added Fish Creek to the 303(d) list for nutrient impairment in 2025; "
            "TVWSD (UIC Permit #2024-0001; up to 1.17 MGD) injects treated effluent 15–20 ft "
            "bgs into shallow Fish Creek headwaters groundwater (~11 ft static depth), "
            "fueling nuisance Cladophora blooms."
        ),
    },
    {
        "id": "benzene",
        "label": "Benzene / Petroleum Hydrocarbons",
        "short_label": "Benzene",
        "color_hex": "#9e6b24",
        "retardation_by_class": {
            "1": 1.35,
            "2": 1.6,
            "3": 1.8,
            "4": 2.6,
            "5": 3.4,
            "6": 1.5,
        },
        "half_life_days": 180.0,
        "vadose_attenuation_mode": "volatilization_biodeg",
        "vadose_atten_factor": 0.55,
        "vadose_lambda_ft": 18.0,
        "max_plume_thickness_ft": 18.0,
        "mcl_label": "5 µg/L (0.005 mg/L) EPA MCL & WDEQ Class I standard",
        "local_evidence": (
            "WSP and Trihydro environmental assessments at the Mogul / N. Cache St. site "
            "confirm benzene and petroleum hydrocarbons exceed state cleanup criteria in "
            "shallow groundwater (3–5 ft bgs) inside WQMP Aquifer Protection Zone 1."
        ),
    },
    {
        "id": "pfas",
        "label": "PFAS (PFOA/PFOS)",
        "short_label": "PFAS",
        "description": (
            "Per- and polyfluoroalkyl substances (AFFF legacy); persistent (no biotic decay), "
            "mild sorption in coarse glacial outwash (R=1.4), EPA 4.0 ppt MCL (Apr 2024)."
        ),
        "color_hex": "#6b4c9a",
        "retardation_by_class": {
            "1": 1.4,
            "2": 1.4,
            "3": 1.4,
            "4": 2.0,
            "5": 2.0,
            "6": 1.5,
        },
        "half_life_days": None,
        "vadose_attenuation_mode": "persistent",
        "vadose_atten_factor": 1.0,
        "vadose_lambda_ft": None,
        "max_plume_thickness_ft": None,
        "mcl_label": "4.0 ppt EPA MCL (Apr 2024)",
        "local_evidence": (
            "Jackson Hole Airport (JAC) voluntary PFAS groundwater monitoring (Trihydro, Sep 2025; "
            "Teton County WQMP 2024 App. C-5J) from historical FAA-mandated AFFF proportioning/calibration "
            "testing and emergency response reported 0/15 wells >4 ppt PFOA, 10/15 wells >4 ppt PFOS "
            "(up to 43 ppt), and non-detect post-filtration in point-of-entry residential GAC/RO systems."
        ),
    },
]

RELEASE_SCENARIOS: list[dict[str, Any]] = [
    {
        "id": "wilson_septic",
        "label": "Wilson Residential Septic",
        "short_label": "Wilson Septic",
        "lon": -110.8755,
        "lat": 43.4998,
        "area": "wilson_fall_creek",
        "default_contaminant": "nitrate",
        "default_release_level": "surface_4ft",
        "default_depth_ft": 4.0,
        "narrative": (
            "Conventional residential leachfield (~4 ft bgs) over coarse Snake River and "
            "Fish Creek cobble alluvium (water table ~9–10 ft bgs). Minimal vadose "
            "filtration allows rapid SE/SSE migration toward Fish Creek and downgradient wells."
        ),
    },
    {
        "id": "tvwsd_uic",
        "label": "Teton Village Class V UIC",
        "short_label": "Teton Village UIC",
        "lon": -110.8279,
        "lat": 43.5828,
        "area": "fish_creek",
        "default_contaminant": "phosphorus",
        "default_release_level": "deep_custom",
        "default_depth_ft": 20.0,
        "narrative": (
            "Teton Village Water & Sewer District Class V UIC disposal (Permit #2024-0001; "
            "up to 1.17 MGD) injects treated effluent 15–20 ft bgs directly into shallow "
            "Fish Creek headwaters alluvium, bypassing unsaturated-zone sorption and moving "
            "south toward The Aspens and Fish Creek."
        ),
    },
    {
        "id": "hoback_septic",
        "label": "Hoback Junction Septic Bench",
        "short_label": "Hoback Septic",
        "lon": -110.7295,
        "lat": 43.3245,
        "area": "hoback",
        "default_contaminant": "nitrate",
        "default_release_level": "surface_4ft",
        "default_depth_ft": 4.0,
        "narrative": (
            "Unsewered high-density residential and commercial leachfields on the Hoback "
            "Junction alluvial fan/bench. WDEQ and Teton County confirmed drinking-water "
            "wells exceeding the 10 mg/L nitrate MCL as groundwater drains westward toward "
            "the Hoback–Snake River confluence."
        ),
    },
    {
        "id": "pub_place",
        "label": "S. Hwy 89 / Pub Place Corridor",
        "short_label": "Pub Place / S. Hwy 89",
        "lon": -110.77593,
        "lat": 43.42017,
        "area": "flat_creek",
        "default_contaminant": "nitrate",
        "default_release_level": "surface_4ft",
        "default_depth_ft": 4.0,
        "narrative": (
            "Cluster of ~55 aging 1970s–1980s buried leachfields and commercial/industrial "
            "parcels straddling South Hwy 89 and lower Flat Creek. Pub Place PWS nitrate "
            "climbed to 14.8 mg/L (2024) as groundwater moves south toward South Park."
        ),
    },
    {
        "id": "mogul_benzene",
        "label": "Mogul / N. Cache St. Plume",
        "short_label": "Mogul / N. Cache",
        "lon": -110.76298,
        "lat": 43.48271,
        "area": "flat_creek",
        "default_contaminant": "benzene",
        "default_release_level": "water_table",
        "default_depth_ft": 5.0,
        "narrative": (
            "Documented petroleum hydrocarbon and benzene plume intersecting shallow "
            "Jackson alluvial-fan groundwater (3–5 ft bgs) inside WQMP Aquifer Protection "
            "Zone 1, migrating SW/WSW down-gradient toward impaired Flat Creek."
        ),
    },
    {
        "id": "jac_pfas",
        "label": "Jackson Hole Airport (JAC) — AFFF PFAS",
        "short_label": "JAC Airport PFAS",
        "lon": -110.7370,
        "lat": 43.6030,
        "area": "snake_valley",
        "default_contaminant": "pfas",
        "default_release_level": "surface_4ft",
        "default_depth_ft": 4.0,
        "narrative": (
            "Legacy AFFF PFAS (PFOA/PFOS) plume originating near the Jackson Hole Airport "
            "south ARFF/ramp area from historical FAA-mandated AFFF proportioning/calibration "
            "testing and emergency response, migrating WSW→SSW through coarse Pinedale glacial "
            "outwash terrace gravels (Qtg) east of the losing Snake River reach toward Golf & "
            "Tennis domestic wells."
        ),
    },
]

# Layer 5 stream-aquifer capture regimes (gaining discharge sinks vs losing reaches)
STREAM_REGIMES: dict[str, dict[str, Any]] = {
    "0": {
        "code": 0,
        "key": "none",
        "stream_id": None,
        "label": "No stream capture",
        "gaining": False,
        "d_cap_ft": 0.0,
        "base_prob": 0.0,
    },
    "1": {
        "code": 1,
        "key": "fish_creek_upper",
        "stream_id": "fish_creek",
        "label": "Fish Creek (Teton Village Reach 1)",
        "gaining": True,
        "d_cap_ft": 30.0,
        "base_prob": 0.72,
    },
    "2": {
        "code": 2,
        "key": "fish_creek_wilson",
        "stream_id": "fish_creek",
        "label": "Fish Creek (Resor's–Wilson Reach 2–6)",
        "gaining": True,
        "d_cap_ft": 18.0,
        "base_prob": 0.65,
    },
    "3": {
        "code": 3,
        "key": "flat_creek_gaining",
        "stream_id": "flat_creek",
        "label": "Flat Creek (Lower Refuge–Jackson–South Park)",
        "gaining": True,
        "d_cap_ft": 24.0,
        "base_prob": 0.62,
    },
    "4": {
        "code": 4,
        "key": "snake_river_sink",
        "stream_id": "snake_river",
        "label": "Snake River (South Park–Hoback Canyon)",
        "gaining": True,
        "d_cap_ft": 150.0,
        "base_prob": 0.92,
    },
    "5": {
        "code": 5,
        "key": "hoback_river_sink",
        "stream_id": "hoback_river",
        "label": "Hoback River (Hoback Junction)",
        "gaining": True,
        "d_cap_ft": 150.0,
        "base_prob": 0.92,
    },
    "6": {
        "code": 6,
        "key": "snake_river_losing",
        "stream_id": "snake_river",
        "label": "Snake River (Moose–Wilson Bridge, losing)",
        "gaining": False,
        "d_cap_ft": 0.0,
        "base_prob": 0.0,
    },
    "7": {
        "code": 7,
        "key": "snake_river_trans",
        "stream_id": "snake_river",
        "label": "Snake River (Wilson Bridge–Upper South Park)",
        "gaining": True,
        "d_cap_ft": 45.0,
        "base_prob": 0.18,
    },
    "8": {
        "code": 8,
        "key": "flat_creek_losing",
        "stream_id": "flat_creek",
        "label": "Flat Creek (Upper Elk Refuge, losing)",
        "gaining": False,
        "d_cap_ft": 0.0,
        "base_prob": 0.0,
    },
}

MODEL_CAVEATS = (
    "Screening-level steady-state 2D depth-averaged unconfined groundwater flow model "
    "calibrated to 3,624 non-synoptic WSEO/USGS water levels and published Teton County "
    "hydraulic conductivities (USGS WRI 95-4204, SIR 2009-5160, SIR 2013-5184 [Wright 2013], "
    "SIR 2016-5160, Trihydro 2024 WQMP, Hoback CSM 2024). It omits seasonal snowmelt "
    "water-table fluctuations, transient stream-aquifer exchange reversals, vertical confining "
    "layers, fracture anisotropy, and local pumping cones of depression. Use for watershed "
    "education and screening only—not as a substitute for site-specific 3D MODFLOW/MT3DMS "
    "engineering studies or regulatory wellhead delineation."
)


def utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def classify_geol_symbol(symbol: str) -> int:
    """Map a geology palette symbol cleanly into hydrogeologic class 1..6."""
    if symbol in CLASS1_SYMBOLS:
        return 1
    if symbol in CLASS2_SYMBOLS:
        return 2
    if symbol in CLASS3_SYMBOLS:
        return 3
    if symbol in CLASS4_SYMBOLS:
        return 4
    if symbol in CLASS5_SYMBOLS:
        return 5
    if symbol in CLASS6_SYMBOLS:
        return 6
    # Deterministic fallback prefix rules (should never be hit for known palette)
    if symbol.startswith("R") or symbol.startswith(("K", "J", "P", "M", "D", "O", "C", "W", "X", "pC", "pЄ")):
        return 6
    raise ValueError(f"Unclassified geology symbol in palette: {symbol!r}")


def coarsen_hydro_grid(data_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Load 1120x860 hydro_grid.bin and coarsen 2x to 560x430."""
    meta = json.loads((data_dir / "hydro_grid_meta.json").read_text(encoding="utf-8"))
    nx_hi = int(meta["nx"])
    ny_hi = int(meta["ny"])
    if nx_hi != TARGET_NX * 2 or ny_hi != TARGET_NY * 2:
        raise ValueError(
            f"Expected hydro_grid {TARGET_NX * 2}x{TARGET_NY * 2}, got {nx_hi}x{ny_hi}"
        )

    raw = (data_dir / "hydro_grid.bin").read_bytes()
    n_hi = nx_hi * ny_hi
    expected = n_hi * 2 * 3
    if len(raw) != expected:
        raise ValueError(f"hydro_grid.bin size mismatch: {len(raw)} vs {expected}")

    g_hi = np.frombuffer(raw, dtype="<u2", count=n_hi, offset=0).reshape(ny_hi, nx_hi)
    wt_hi = np.frombuffer(raw, dtype="<u2", count=n_hi, offset=n_hi * 2).reshape(ny_hi, nx_hi)
    geol_hi = np.frombuffer(raw, dtype="<u2", count=n_hi, offset=n_hi * 4).reshape(ny_hi, nx_hi)

    # 2x2 block reshape -> (ny, nx, 4)
    g_blk = g_hi.reshape(TARGET_NY, 2, TARGET_NX, 2).transpose(0, 2, 1, 3).reshape(TARGET_NY, TARGET_NX, 4)
    g_valid = g_blk > 0
    ground_ft = np.where(
        g_valid.any(axis=2),
        (g_blk * g_valid).sum(axis=2) / np.maximum(1, g_valid.sum(axis=2)) / 2.0,
        0.0,
    )

    wt_blk = wt_hi.reshape(TARGET_NY, 2, TARGET_NX, 2).transpose(0, 2, 1, 3).reshape(TARGET_NY, TARGET_NX, 4)
    wt_valid = wt_blk > 0
    wt_local_ft = np.where(
        wt_valid.any(axis=2),
        (wt_blk * wt_valid).sum(axis=2) / np.maximum(1, wt_valid.sum(axis=2)) / 2.0,
        0.0,
    )

    # Exact mode of valid (!= 65535) geol_idx per 2x2 block
    geol_blk = (
        geol_hi.reshape(TARGET_NY, 2, TARGET_NX, 2)
        .transpose(0, 2, 1, 3)
        .reshape(TARGET_NY, TARGET_NX, 4)
    )
    g0, g1, g2, g3 = geol_blk[:, :, 0], geol_blk[:, :, 1], geol_blk[:, :, 2], geol_blk[:, :, 3]
    c0 = (g0 != 65535).astype(np.int8) * (1 + (g1 == g0) + (g2 == g0) + (g3 == g0))
    c1 = (g1 != 65535).astype(np.int8) * (1 + (g0 == g1) + (g2 == g1) + (g3 == g1))
    c2 = (g2 != 65535).astype(np.int8) * (1 + (g0 == g2) + (g1 == g2) + (g3 == g2))
    c3 = (g3 != 65535).astype(np.int8) * (1 + (g0 == g3) + (g1 == g3) + (g2 == g3))
    cnts = np.stack([c0, c1, c2, c3], axis=2)
    best_k = np.argmax(cnts, axis=2)
    geol_idx = np.take_along_axis(geol_blk, best_k[:, :, None], axis=2)[:, :, 0]
    geol_idx = np.where(cnts.max(axis=2) > 0, geol_idx, 65535)

    return ground_ft, wt_local_ft, geol_idx, list(meta["geol_palette"])


def solve_darcy_sor(
    h_tps: np.ndarray,
    active: np.ndarray,
    k_ft_day: np.ndarray,
    dx_m_row: np.ndarray,
    dy_m: float,
) -> np.ndarray:
    """Solve div(T_eff * grad(h)) - alpha_prior * (h - h_tps) = 0 via Red-Black SOR."""
    ny, nx = h_tps.shape
    t_eff = np.where(active, np.power(np.maximum(k_ft_day, 0.0), T_EFF_EXPONENT), 0.0)

    aspect_x = (dy_m / dx_m_row)[:, None]  # E/W face weight
    aspect_y = (dx_m_row / dy_m)[:, None]  # N/S face weight

    def harmonic(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        s = a + b
        return np.where((a > 0.0) & (b > 0.0), 2.0 * a * b / np.where(s > 0.0, s, 1.0), 0.0)

    c_e = np.zeros((ny, nx), dtype=np.float64)
    c_w = np.zeros((ny, nx), dtype=np.float64)
    c_n = np.zeros((ny, nx), dtype=np.float64)
    c_s = np.zeros((ny, nx), dtype=np.float64)

    h_ew = harmonic(t_eff[:, :-1], t_eff[:, 1:]) * aspect_x
    c_e[:, :-1] = h_ew
    c_w[:, 1:] = h_ew

    h_ns = harmonic(t_eff[:-1, :], t_eff[1:, :]) * (0.5 * (aspect_y[:-1, :] + aspect_y[1:, :]))
    c_s[:-1, :] = h_ns
    c_n[1:, :] = h_ns

    c_sum = c_e + c_w + c_n + c_s
    alpha = ALPHA_PRIOR_RATIO * c_sum
    updatable = active & (c_sum > 0.0)
    denom = np.where(updatable, c_sum + alpha, 1.0)

    h = h_tps.copy()
    rr, cc = np.indices((ny, nx))
    red = updatable & (((rr + cc) & 1) == 0)
    black = updatable & (((rr + cc) & 1) == 1)

    for _ in range(SOR_ITERATIONS):
        for mask in (red, black):
            rhs = alpha * h_tps
            rhs[:, :-1] += c_e[:, :-1] * h[:, 1:]
            rhs[:, 1:] += c_w[:, 1:] * h[:, :-1]
            rhs[:-1, :] += c_s[:-1, :] * h[1:, :]
            rhs[1:, :] += c_n[1:, :] * h[:-1, :]
            h_gs = rhs / denom
            h[mask] = (1.0 - SOR_OMEGA) * h[mask] + SOR_OMEGA * h_gs[mask]

    return h


def priority_flood_fill(
    h_in: np.ndarray,
    active: np.ndarray,
) -> tuple[np.ndarray, int, float]:
    """Spill-bounded Priority-Flood depression fill (<= 25 ft) + 30 Laplace smoothing passes."""
    ny, nx = h_in.shape
    boundary = np.zeros((ny, nx), dtype=bool)
    boundary[0, :] = active[0, :]
    boundary[-1, :] = active[-1, :]
    boundary[:, 0] = active[:, 0]
    boundary[:, -1] = active[:, -1]
    boundary[1:, :] |= active[1:, :] & (~active[:-1, :])
    boundary[:-1, :] |= active[:-1, :] & (~active[1:, :])
    boundary[:, 1:] |= active[:, 1:] & (~active[:, :-1])
    boundary[:, :-1] |= active[:, :-1] & (~active[:, 1:])

    visited = np.zeros((ny, nx), dtype=bool)
    h_pf = h_in.copy()
    heap: list[tuple[float, int, int]] = []

    br, bc = np.nonzero(boundary)
    for r, c in zip(br.tolist(), bc.tolist()):
        visited[r, c] = True
        heapq.heappush(heap, (float(h_pf[r, c]), r, c))

    while heap:
        val, r, c = heapq.heappop(heap)
        for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
            if 0 <= nr < ny and 0 <= nc < nx and active[nr, nc] and not visited[nr, nc]:
                visited[nr, nc] = True
                nv = float(h_pf[nr, nc])
                if nv < val + DEPRESSION_FILL_EPS_FT:
                    nv = val + DEPRESSION_FILL_EPS_FT
                    h_pf[nr, nc] = nv
                heapq.heappush(heap, (nv, nr, nc))

    fill_depth = np.where(active, h_pf - h_in, 0.0)
    filled_mask = active & (fill_depth > 0.0) & (fill_depth <= DEPRESSION_FILL_CAP_FT)
    h_flow = np.where(filled_mask, h_pf, h_in)

    # 30 passes of local Laplace smoothing on filled cells
    if filled_mask.any():
        for _ in range(LAPLACE_SMOOTH_PASSES):
            acc = np.zeros((ny, nx), dtype=np.float64)
            cnt = np.zeros((ny, nx), dtype=np.float64)
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                r0 = max(0, -dr)
                r1 = ny - max(0, dr)
                c0 = max(0, -dc)
                c1 = nx - max(0, dc)
                nr0 = max(0, dr)
                nr1 = ny - max(0, -dr)
                nc0 = max(0, dc)
                nc1 = nx - max(0, -dc)
                m = active[nr0:nr1, nc0:nc1]
                acc[r0:r1, c0:c1] += np.where(m, h_flow[nr0:nr1, nc0:nc1], 0.0)
                cnt[r0:r1, c0:c1] += m
            h_flow[filled_mask] = np.where(
                cnt[filled_mask] > 0.0,
                acc[filled_mask] / np.maximum(1.0, cnt[filled_mask]),
                h_flow[filled_mask],
            )

    max_fill_ft = float(fill_depth[filled_mask].max()) if filled_mask.any() else 0.0
    return h_flow, int(filled_mask.sum()), max_fill_ft


def compute_darcy_velocity(
    h_flow: np.ndarray,
    active: np.ndarray,
    k_ft_day: np.ndarray,
    ne: np.ndarray,
    dx_m_row: np.ndarray,
    dy_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Darcy pore velocity (vx_m_day eastward, vy_m_day northward) with soft cap."""
    ny, nx = h_flow.shape
    dh_dx = np.zeros((ny, nx), dtype=np.float64)
    dh_dy = np.zeros((ny, nx), dtype=np.float64)

    has_e = np.zeros((ny, nx), dtype=bool)
    has_e[:, :-1] = active[:, 1:]
    has_w = np.zeros((ny, nx), dtype=bool)
    has_w[:, 1:] = active[:, :-1]
    has_n = np.zeros((ny, nx), dtype=bool)
    has_n[1:, :] = active[:-1, :]
    has_s = np.zeros((ny, nx), dtype=bool)
    has_s[:-1, :] = active[1:, :]

    dx2d = dx_m_row[:, None]

    # East-West gradient (+x = East = c + 1)
    both_x = active & has_e & has_w
    only_e = active & has_e & (~has_w)
    only_w = active & (~has_e) & has_w
    dh_dx[:, 1:-1] = np.where(
        both_x[:, 1:-1], (h_flow[:, 2:] - h_flow[:, :-2]) / (2.0 * dx2d), dh_dx[:, 1:-1]
    )
    dh_dx[:, :-1] = np.where(
        only_e[:, :-1], (h_flow[:, 1:] - h_flow[:, :-1]) / dx2d, dh_dx[:, :-1]
    )
    dh_dx[:, 1:] = np.where(
        only_w[:, 1:], (h_flow[:, 1:] - h_flow[:, :-1]) / dx2d, dh_dx[:, 1:]
    )

    # North-South gradient (+y = North = r - 1)
    both_y = active & has_n & has_s
    only_n = active & has_n & (~has_s)
    only_s = active & (~has_n) & has_s
    dh_dy[1:-1, :] = np.where(
        both_y[1:-1, :], (h_flow[:-2, :] - h_flow[2:, :]) / (2.0 * dy_m), dh_dy[1:-1, :]
    )
    dh_dy[1:, :] = np.where(
        only_n[1:, :], (h_flow[:-1, :] - h_flow[1:, :]) / dy_m, dh_dy[1:, :]
    )
    dh_dy[:-1, :] = np.where(
        only_s[:-1, :], (h_flow[:-1, :] - h_flow[1:, :]) / dy_m, dh_dy[:-1, :]
    )

    # Convert K (ft/day -> m/day) and head gradient (ft/m -> m/m)
    k_m_day = k_ft_day * FT_TO_M
    vx_m = np.where(active, -(k_m_day / ne) * (dh_dx * FT_TO_M), 0.0)
    vy_m = np.where(active, -(k_m_day / ne) * (dh_dy * FT_TO_M), 0.0)

    # Smooth asymptotic soft-cap above 65 ft/day toward 85 ft/day
    speed_ft = np.hypot(vx_m, vy_m) * M_TO_FT
    over = speed_ft > VEL_SOFT_CAP_START_FT_DAY
    span = VEL_SOFT_CAP_MAX_FT_DAY - VEL_SOFT_CAP_START_FT_DAY
    v_cap_ft = np.where(
        over,
        VEL_SOFT_CAP_START_FT_DAY + span * np.tanh((speed_ft - VEL_SOFT_CAP_START_FT_DAY) / span),
        speed_ft,
    )
    scale = np.where(over & (speed_ft > 0.0), v_cap_ft / np.where(speed_ft > 0.0, speed_ft, 1.0), 1.0)
    vx_m *= scale
    vy_m *= scale
    return vx_m, vy_m


def bilinear_sample(
    arr: np.ndarray,
    active: np.ndarray,
    lon: float,
    lat: float,
    west: float,
    north: float,
    dx_deg: float,
    dy_deg: float,
) -> float:
    """Bilinear sample on cell-center grid with nearest-active fallback."""
    ny, nx = arr.shape
    c_f = (lon - west) / dx_deg - 0.5
    r_f = (north - lat) / dy_deg - 0.5
    r0 = int(math.floor(r_f))
    c0 = int(math.floor(c_f))
    if 0 <= r0 < ny - 1 and 0 <= c0 < nx - 1:
        if (
            active[r0, c0]
            and active[r0, c0 + 1]
            and active[r0 + 1, c0]
            and active[r0 + 1, c0 + 1]
        ):
            dr = r_f - r0
            dc = c_f - c0
            top = arr[r0, c0] * (1.0 - dc) + arr[r0, c0 + 1] * dc
            bot = arr[r0 + 1, c0] * (1.0 - dc) + arr[r0 + 1, c0 + 1] * dc
            return float(top * (1.0 - dr) + bot * dr)

    r_nn = int((north - lat) / dy_deg)
    c_nn = int((lon - west) / dx_deg)
    if 0 <= r_nn < ny and 0 <= c_nn < nx and active[r_nn, c_nn]:
        return float(arr[r_nn, c_nn])
    return float("nan")


def trace_scenario_1yr(
    lon0: float,
    lat0: float,
    vx_m: np.ndarray,
    vy_m: np.ndarray,
    ground_ft: np.ndarray,
    wt_out_ft: np.ndarray,
    vadose_ft: np.ndarray,
    geol_class: np.ndarray,
    active: np.ndarray,
    west: float,
    north: float,
    dx_deg: float,
    dy_deg: float,
    days: float = 365.0,
    dt_days: float = 0.5,
) -> dict[str, Any]:
    """RK4 1-year conservative streamline trace for verification stats."""
    def sample_vel(lo: float, la: float) -> tuple[float, float] | None:
        vx = bilinear_sample(vx_m, active, lo, la, west, north, dx_deg, dy_deg)
        vy = bilinear_sample(vy_m, active, lo, la, west, north, dx_deg, dy_deg)
        if not (math.isfinite(vx) and math.isfinite(vy)):
            return None
        return vx, vy

    v0 = sample_vel(lon0, lat0)
    if v0 is None:
        raise RuntimeError(f"Scenario start ({lon0}, {lat0}) is outside active domain")

    v0_ft_day = math.hypot(v0[0], v0[1]) * M_TO_FT
    az0 = (math.degrees(math.atan2(v0[0], v0[1])) + 360.0) % 360.0

    r_nn = min(max(int((north - lat0) / dy_deg), 0), active.shape[0] - 1)
    c_nn = min(max(int((lon0 - west) / dx_deg), 0), active.shape[1] - 1)

    lon, lat = lon0, lat0
    path_m = 0.0
    days_sim = 0.0
    reached_boundary = False
    n_steps = int(round(days / dt_days))

    for _ in range(n_steps):
        k1 = sample_vel(lon, lat)
        if k1 is None or math.hypot(k1[0], k1[1]) < 1e-4:
            reached_boundary = True
            break
        m_lon = 111320.0 * math.cos(math.radians(lat))
        m_lat = 111132.0

        k2 = sample_vel(lon + 0.5 * dt_days * k1[0] / m_lon, lat + 0.5 * dt_days * k1[1] / m_lat) or k1
        k3 = sample_vel(lon + 0.5 * dt_days * k2[0] / m_lon, lat + 0.5 * dt_days * k2[1] / m_lat) or k2
        k4 = sample_vel(lon + dt_days * k3[0] / m_lon, lat + dt_days * k3[1] / m_lat) or k3

        vx = (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0]) / 6.0
        vy = (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1]) / 6.0

        step_m = math.hypot(vx * dt_days, vy * dt_days)
        path_m += step_m
        lon += (vx * dt_days) / m_lon
        lat += (vy * dt_days) / m_lat
        days_sim += dt_days

    dx_net = (lon - lon0) * 111320.0 * math.cos(math.radians(0.5 * (lat + lat0)))
    dy_net = (lat - lat0) * 111132.0
    net_m = math.hypot(dx_net, dy_net)
    az_net = (math.degrees(math.atan2(dx_net, dy_net)) + 360.0) % 360.0
    mean_speed_ft_day = (path_m * M_TO_FT / days_sim) if days_sim > 0.0 else 0.0

    return {
        "start_lon": lon0,
        "start_lat": lat0,
        "end_lon": round(lon, 5),
        "end_lat": round(lat, 5),
        "ground_ft": round(float(ground_ft[r_nn, c_nn]), 1),
        "wt_ft": round(float(wt_out_ft[r_nn, c_nn]), 1),
        "vadose_ft": round(float(vadose_ft[r_nn, c_nn]), 1),
        "geol_class": int(geol_class[r_nn, c_nn]),
        "initial_speed_ft_day": round(v0_ft_day, 2),
        "initial_azimuth_deg": round(az0, 1),
        "one_year_path_m": round(path_m, 1),
        "one_year_path_mi": round(path_m * M_TO_MI, 3),
        "one_year_net_m": round(net_m, 1),
        "one_year_azimuth_deg": round(az_net, 1),
        "mean_speed_ft_day": round(mean_speed_ft_day, 2),
        "days_simulated": round(days_sim, 1),
        "reached_boundary": reached_boundary,
    }


def write_atomic(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(payload)
    os.replace(tmp, path)


def _fetch_nhd_layer(layer_id: int, out_fields: str, retries: int = 3, timeout_s: int = 25) -> list[dict[str, Any]]:
    """Query USGS NHD MapServer layer over STUDY_BBOX with retries."""
    west, south, east, north = STUDY_BBOX
    url = f"{NHD_MAPSERVER_BASE}/{layer_id}/query"
    params = {
        "geometry": f"{west},{south},{east},{north}",
        "geometryType": "esriGeometryEnvelope",
        "inSR": "4326",
        "outSR": "4326",
        "spatialRel": "esriSpatialRelIntersects",
        "maxAllowableOffset": "0.0002",
        "geometryPrecision": "5",
        "outFields": out_fields,
        "f": "geojson",
    }
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            resp = requests.get(
                url,
                params=params,
                timeout=timeout_s,
                headers={"User-Agent": "powjh-water-map/1.0"},
            )
            resp.raise_for_status()
            payload = resp.json()
            if isinstance(payload, dict) and "error" in payload:
                raise RuntimeError(f"NHD layer {layer_id} API error: {payload['error']}")
            feats = payload.get("features") if isinstance(payload, dict) else None
            if not isinstance(feats, list):
                raise RuntimeError(f"NHD layer {layer_id} returned unexpected payload")
            return feats
        except Exception as exc:
            last_err = exc
            if attempt < retries:
                wait_s = 1.5 * attempt
                print(
                    f"[STREAMS] NHD layer {layer_id} attempt {attempt}/{retries} failed ({exc}); "
                    f"retrying in {wait_s:.1f}s..."
                )
                time.sleep(wait_s)
    raise RuntimeError(f"Failed to fetch USGS NHD layer {layer_id} after {retries} attempts: {last_err}")


def load_or_fetch_nhd_streams(
    cache_path: Path = NHD_CACHE_PATH,
    refresh: bool = False,
) -> dict[str, Any]:
    """Load cached Snake/Hoback NHD geometries or fetch & cache from USGS NHD REST."""
    if not refresh and cache_path.is_file():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if isinstance(cached, dict) and "layer4" in cached and "layer7" in cached:
            print(
                f"[STREAMS] Loaded cached NHD geometries from {cache_path} "
                f"(L4={len(cached['layer4'])}, L7={len(cached['layer7'])})"
            )
            return cached

    t0 = time.monotonic()
    print("[STREAMS] Fetching Snake River & Hoback River from USGS NHD MapServer...")
    raw_l4 = _fetch_nhd_layer(4, "GNIS_NAME,FTYPE")
    kept_l4 = [
        f
        for f in raw_l4
        if (f.get("properties") or {}).get("GNIS_NAME") in ("Snake River", "Hoback River")
        and f.get("geometry")
    ]

    raw_l7 = _fetch_nhd_layer(7, "GNIS_NAME,FTYPE,AREASQKM")
    kept_l7 = []
    clip_l7 = shapely_box(STUDY_BBOX[0], STUDY_BBOX[1], STUDY_BBOX[2], 43.545)
    for f in raw_l7:
        props = f.get("properties") or {}
        if props.get("FTYPE") != "StreamRiver" or not f.get("geometry"):
            continue
        geom = shapely.make_valid(shapely_shape(f["geometry"]))
        geom_clipped = geom.intersection(clip_l7)
        if geom_clipped.is_empty:
            continue
        kept_l7.append(
            {
                "type": "Feature",
                "properties": {
                    "GNIS_NAME": props.get("GNIS_NAME") or "Snake River",
                    "FTYPE": props.get("FTYPE"),
                    "AREASQKM": props.get("AREASQKM"),
                },
                "geometry": shapely.geometry.mapping(geom_clipped),
            }
        )

    payload = {
        "fetched_at": utc_now_iso(),
        "bbox": list(STUDY_BBOX),
        "layer4": kept_l4,
        "layer7": kept_l7,
    }
    write_atomic(cache_path, (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8"))
    print(
        f"[STREAMS] Cached NHD geometries in {time.monotonic() - t0:.2f}s -> {cache_path} "
        f"(L4={len(kept_l4)}, L7={len(kept_l7)})"
    )
    return payload


def _project_to_utm(geom: Any, to_utm: pyproj.Transformer) -> Any:
    def _xf(coords: np.ndarray) -> np.ndarray:
        ux, uy = to_utm.transform(coords[:, 0], coords[:, 1])
        return np.column_stack([ux, uy])
    return shapely.transform(geom, _xf)


def _extract_polygons(geom: Any) -> Any:
    """Extract only polygonal components from a GeometryCollection / Polygon / MultiPolygon."""
    if geom.is_empty:
        return geom
    gtype = geom.geom_type
    if gtype in ("Polygon", "MultiPolygon"):
        return geom
    if gtype == "GeometryCollection":
        polys = [g for g in geom.geoms if g.geom_type in ("Polygon", "MultiPolygon") and not g.is_empty]
        return unary_union(polys) if polys else shapely.geometry.GeometryCollection()
    return shapely.geometry.GeometryCollection()


def build_stream_capture_layer(
    data_dir: Path,
    active: np.ndarray,
    lons_2d: np.ndarray,
    lats_2d: np.ndarray,
    g_ux: np.ndarray,
    g_uy: np.ndarray,
    to_utm: pyproj.Transformer,
    *,
    refresh_streams: bool = False,
) -> tuple[np.ndarray, dict[str, int]]:
    """Rasterize Layer 5 stream_capture (uint8 codes 0..8) onto active 560x430 grid."""
    t0 = time.monotonic()
    ny, nx = active.shape
    west, south, east, north = STUDY_BBOX

    # 1. Fish Creek & Flat Creek from local data/impaired_streams.geojson
    imp = json.loads((data_dir / "impaired_streams.geojson").read_text(encoding="utf-8"))
    fish_ids = {"WYSR170401030101_01", "WYSR170401030101_02"}
    flat_ids = {"WYSR170401030205_01", "WYSR170401030205_02", "WYSR170401030205_03"}
    fish_geoms = []
    flat_geoms = []
    for feat in imp.get("features") or []:
        au_id = (feat.get("properties") or {}).get("au_id")
        if au_id in fish_ids and feat.get("geometry"):
            fish_geoms.append(shapely_shape(feat["geometry"]))
        elif au_id in flat_ids and feat.get("geometry"):
            flat_geoms.append(shapely_shape(feat["geometry"]))
    if not fish_geoms or not flat_geoms:
        raise RuntimeError(
            f"Missing Fish/Flat Creek geometries in impaired_streams.geojson "
            f"(fish={len(fish_geoms)}, flat={len(flat_geoms)})"
        )

    # 2. Snake River & Hoback River from USGS NHD (cached)
    nhd = load_or_fetch_nhd_streams(NHD_CACHE_PATH, refresh=refresh_streams)
    snake_north_clip = shapely_box(west, 43.544, east, north)
    snake_south_clip = shapely_box(west, south, east, 43.544)

    snake_line_geoms = []
    hoback_line_geoms = []
    for feat in nhd.get("layer4") or []:
        name = (feat.get("properties") or {}).get("GNIS_NAME")
        geom = shapely_shape(feat["geometry"])
        if name == "Snake River":
            clipped = geom.intersection(snake_north_clip)
            if not clipped.is_empty:
                snake_line_geoms.append(clipped)
        elif name == "Hoback River":
            hoback_line_geoms.append(geom)

    snake_poly_geoms = []
    for feat in nhd.get("layer7") or []:
        geom = shapely.make_valid(shapely_shape(feat["geometry"]))
        clipped = _extract_polygons(geom.intersection(snake_south_clip))
        if not clipped.is_empty:
            snake_poly_geoms.append(clipped)

    if not snake_poly_geoms:
        raise RuntimeError("Missing Snake River StreamRiver polygon in NHD layer 7")
    if not hoback_line_geoms:
        raise RuntimeError("Missing Hoback River lines in NHD layer 4")

    # 3. Project to UTM 12N and buffer
    fish_buf = _project_to_utm(unary_union(fish_geoms), to_utm).buffer(85.0)
    flat_buf = _project_to_utm(unary_union(flat_geoms), to_utm).buffer(85.0)
    hoback_buf = _project_to_utm(unary_union(hoback_line_geoms), to_utm).buffer(90.0)
    snake_poly_buf = _project_to_utm(unary_union(snake_poly_geoms), to_utm).buffer(45.0)
    snake_line_buf = (
        _project_to_utm(unary_union(snake_line_geoms), to_utm).buffer(85.0)
        if snake_line_geoms
        else None
    )

    # 4. Vectorized point-in-polygon rasterization at cell centers
    m_fish = shapely.contains_xy(fish_buf, g_ux, g_uy).reshape(ny, nx)
    m_flat = shapely.contains_xy(flat_buf, g_ux, g_uy).reshape(ny, nx)
    m_hoback = shapely.contains_xy(hoback_buf, g_ux, g_uy).reshape(ny, nx)
    m_snake_poly = shapely.contains_xy(snake_poly_buf, g_ux, g_uy).reshape(ny, nx)
    m_snake_line = (
        shapely.contains_xy(snake_line_buf, g_ux, g_uy).reshape(ny, nx)
        if snake_line_buf is not None
        else np.zeros((ny, nx), dtype=bool)
    )
    m_snake = m_snake_poly | m_snake_line

    # 5. Paint in priority order (lowest -> highest):
    #    Snake (6/7/4) -> Flat (8/3) -> Hoback (5) -> Fish (1/2)
    #    -> re-assert Snake terminal sink 4 where m_snake_poly & (lats_2d < 43.425)
    sc = np.zeros((ny, nx), dtype=np.uint8)

    # Snake River
    sc[m_snake & (lats_2d >= 43.498)] = 6
    sc[m_snake & (lats_2d >= 43.425) & (lats_2d < 43.498)] = 7
    sc[m_snake & (lats_2d < 43.425)] = 4

    # Flat Creek
    flat_gaining = (lats_2d <= 43.505) & (lons_2d <= -110.745)
    sc[m_flat & (~flat_gaining)] = 8
    sc[m_flat & flat_gaining] = 3

    # Hoback River
    sc[m_hoback] = 5

    # Fish Creek
    sc[m_fish & (lats_2d >= 43.555)] = 1
    sc[m_fish & (lats_2d < 43.555)] = 2

    # Re-assert Snake terminal sink south of 43.425
    sc[m_snake_poly & (lats_2d < 43.425)] = 4

    # Mask outside active aquifer domain
    sc[~active] = 0

    counts = {str(code): int((sc == code).sum()) for code in range(9)}
    gaining_cells = sum(
        counts[str(code)] for code, reg in STREAM_REGIMES.items() if reg["gaining"]
    )
    print(
        f"[STREAMS] Rasterized Layer 5 stream_capture in {time.monotonic() - t0:.2f}s "
        f"(gaining={gaining_cells:,}, counts={counts})"
    )
    return sc, counts


def build_flow_field(data_dir: Path, *, refresh_streams: bool = False) -> dict[str, Any]:
    t_start = time.monotonic()
    west, south, east, north = STUDY_BBOX
    dx_deg = round((east - west) / TARGET_NX, 6)
    dy_deg = round((north - south) / TARGET_NY, 6)

    print(f"[FLOW] Coarsening hydro_grid.bin 2x -> {TARGET_NX}x{TARGET_NY} ({TARGET_CELLS:,} cells)...")
    ground_ft, wt_local_ft, geol_idx, palette = coarsen_hydro_grid(data_dir)

    # Map every palette entry cleanly into class 1..6
    lut = np.zeros(len(palette), dtype=np.uint8)
    for i, entry in enumerate(palette):
        lut[i] = classify_geol_symbol(str(entry["symbol"]))
    geol_class_raw = np.zeros((TARGET_NY, TARGET_NX), dtype=np.uint8)
    valid_g = geol_idx < len(palette)
    geol_class_raw[valid_g] = lut[geol_idx[valid_g]]

    # Load wt_eligible wells from wells_3d.json
    wells_doc = json.loads((data_dir / "wells_3d.json").read_text(encoding="utf-8"))
    cols = wells_doc["columns"]
    ci = {name: idx for idx, name in enumerate(cols)}
    rows = wells_doc["rows"]

    elig_rows = [r for r in rows if r[ci["wt_eligible"]]]
    usgs_elig = [r for r in elig_rows if r[ci["src"]] == "usgs"]
    print(f"[FLOW] Loaded {len(elig_rows):,} wt_eligible wells ({len(usgs_elig)} USGS GW sites)")

    to_utm = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:26912", always_xy=True)
    w_lons = np.array([r[ci["lon"]] for r in elig_rows], dtype=np.float64)
    w_lats = np.array([r[ci["lat"]] for r in elig_rows], dtype=np.float64)
    w_wt = np.array([r[ci["water_elev_ft"]] for r in elig_rows], dtype=np.float64)
    w_ux, w_uy = to_utm.transform(w_lons, w_lats)

    ux_mean = float(w_ux.mean())
    uy_mean = float(w_uy.mean())
    w_xy_km = np.column_stack([(w_ux - ux_mean) / 1000.0, (w_uy - uy_mean) / 1000.0])

    t_rbf = time.monotonic()
    rbf = RBFInterpolator(w_xy_km, w_wt, kernel="thin_plate_spline", smoothing=TPS_SMOOTHING_KM)

    xs = west + (np.arange(TARGET_NX, dtype=np.float64) + 0.5) * dx_deg
    ys = north - (np.arange(TARGET_NY, dtype=np.float64) + 0.5) * dy_deg
    lons_2d, lats_2d = np.meshgrid(xs, ys)
    g_ux, g_uy = to_utm.transform(lons_2d.ravel(), lats_2d.ravel())
    g_xy_m = np.column_stack([g_ux, g_uy])
    g_xy_km = np.column_stack([(g_ux - ux_mean) / 1000.0, (g_uy - uy_mean) / 1000.0])

    well_tree = cKDTree(np.column_stack([w_ux, w_uy]))
    dist_to_well_m, _ = well_tree.query(g_xy_m, k=1)
    dist_to_well_m = dist_to_well_m.reshape(TARGET_NY, TARGET_NX)

    h_tps_flat = np.empty(TARGET_CELLS, dtype=np.float64)
    batch = 30000
    for start in range(0, TARGET_CELLS, batch):
        end = min(start + batch, TARGET_CELLS)
        h_tps_flat[start:end] = rbf(g_xy_km[start:end])
    h_tps = h_tps_flat.reshape(TARGET_NY, TARGET_NX)
    print(f"[FLOW] Valley TPS prior fitted & evaluated in {time.monotonic() - t_rbf:.2f}s")

    # Build clean active aquifer domain mask
    active = (
        (ground_ft <= ACTIVE_MAX_GROUND_FT)
        & (
            (dist_to_well_m <= ACTIVE_NEAR_WELL_M)
            | (
                (dist_to_well_m <= ACTIVE_ALLUVIAL_WELL_M)
                & (geol_class_raw >= 1)
                & (geol_class_raw <= 5)
            )
        )
        & ((ground_ft - h_tps) <= ACTIVE_MAX_DEPTH_FT)
    )
    active = binary_fill_holes(active)
    lbl, _ = label(active)  # 4-connected
    comp_sizes = np.bincount(lbl.ravel())
    keep_comp = comp_sizes >= MIN_ISLAND_CELLS
    keep_comp[0] = False
    active = keep_comp[lbl]
    active_count = int(active.sum())
    active_pct = round(100.0 * active_count / TARGET_CELLS, 2)
    print(
        f"[FLOW] Active domain: {active_count:,} cells ({active_pct}%), "
        f"{int(keep_comp.sum())} connected components"
    )

    # Ensure every active cell has geol_class in 1..6 (fill rare nodata slivers from nearest valid)
    geol_class = geol_class_raw.copy()
    missing_g = active & (geol_class == 0)
    if missing_g.any():
        _, nearest_idx = distance_transform_edt(geol_class == 0, return_indices=True)
        geol_class[missing_g] = geol_class[nearest_idx[0][missing_g], nearest_idx[1][missing_g]]
    geol_class[~active] = 0

    k_lut = np.array([0.0] + [HYDRO_CLASSES[str(i)]["k_ft_day"] for i in range(1, 7)], dtype=np.float64)
    ne_lut = np.array([1.0] + [HYDRO_CLASSES[str(i)]["ne"] for i in range(1, 7)], dtype=np.float64)
    k_ft_day = k_lut[geol_class]
    ne = ne_lut[geol_class]

    # Localized USGS SIR 2013-5184 (Wright 2013) calibration on Class 3 (Qtg) Pinedale
    # glacial outwash terrace across the Jackson Hole Airport – Golf & Tennis corridor.
    # Leaves Snake River alluvial Class 1 and bedrock/till Classes 4–6 completely untouched,
    # with a smooth 2-cell boundary taper so velocities transition without artificial spikes.
    jac_w, jac_s, jac_e, jac_n = JAC_OUTWASH_BBOX
    jac_lat_w = np.clip(
        np.minimum((lats_2d - jac_s) / JAC_OUTWASH_TAPER_DEG, (jac_n - lats_2d) / JAC_OUTWASH_TAPER_DEG),
        0.0,
        1.0,
    )
    jac_lon_w = np.clip(
        np.minimum((lons_2d - jac_w) / JAC_OUTWASH_TAPER_DEG, (jac_e - lons_2d) / JAC_OUTWASH_TAPER_DEG),
        0.0,
        1.0,
    )
    jac_weight = jac_lat_w * jac_lon_w
    jac_cal_mask = active & (geol_class == 3) & (jac_weight > 0.0)
    k_ft_day[jac_cal_mask] = k_ft_day[jac_cal_mask] + jac_weight[jac_cal_mask] * (
        JAC_OUTWASH_K_FT_DAY - k_ft_day[jac_cal_mask]
    )
    ne[jac_cal_mask] = ne[jac_cal_mask] + jac_weight[jac_cal_mask] * (
        JAC_OUTWASH_NE - ne[jac_cal_mask]
    )
    jac_cal_cells = int(jac_cal_mask.sum())
    print(
        f"[FLOW] Applied USGS SIR 2013-5184 (Wright 2013) JAC Pinedale outwash calibration: "
        f"{jac_cal_cells:,} Class 3 cells -> K={JAC_OUTWASH_K_FT_DAY:.0f} ft/d, ne={JAC_OUTWASH_NE:.2f}"
    )

    dx_m_row = 111320.0 * np.cos(np.radians(ys)) * dx_deg
    dy_m = 111132.0 * dy_deg

    # Steady-state 2D Darcy PDE via 300 iterations of Red-Black SOR
    t_sor = time.monotonic()
    h_pde = solve_darcy_sor(h_tps, active, k_ft_day, dx_m_row, dy_m)
    print(f"[FLOW] Red-Black SOR ({SOR_ITERATIONS} iters, omega={SOR_OMEGA}) in {time.monotonic() - t_sor:.2f}s")

    # Spill-bounded depression fill + 30 passes of Laplace smoothing
    t_pf = time.monotonic()
    h_flow, filled_cells, max_fill_ft = priority_flood_fill(h_pde, active)
    print(
        f"[FLOW] Priority-Flood + Laplace smoothing in {time.monotonic() - t_pf:.2f}s "
        f"(filled={filled_cells} cells, max_fill={max_fill_ft:.2f} ft)"
    )

    # Darcy pore velocities (m/day) with smooth soft-cap
    vx_m, vy_m = compute_darcy_velocity(h_flow, active, k_ft_day, ne, dx_m_row, dy_m)
    speed_ft = np.hypot(vx_m, vy_m) * M_TO_FT
    act_v = speed_ft[active]
    vel_stats = {
        "p25": round(float(np.percentile(act_v, 25)), 2),
        "p50": round(float(np.percentile(act_v, 50)), 2),
        "p75": round(float(np.percentile(act_v, 75)), 2),
        "p95": round(float(np.percentile(act_v, 95)), 2),
        "max": round(float(act_v.max()), 2),
    }
    print(f"[FLOW] Velocity ft/day: {vel_stats}")

    # USGS GW residual validation
    usgs_errs: list[float] = []
    for r in usgs_elig:
        pred = bilinear_sample(h_flow, active, float(r[ci["lon"]]), float(r[ci["lat"]]), west, north, dx_deg, dy_deg)
        if math.isfinite(pred):
            usgs_errs.append(abs(pred - float(r[ci["water_elev_ft"]])))
    usgs_mae = round(float(np.mean(usgs_errs)), 2) if usgs_errs else None
    usgs_medae = round(float(np.median(usgs_errs)), 2) if usgs_errs else None
    print(f"[FLOW] USGS GW validation ({len(usgs_errs)}/{len(usgs_elig)}): MAE={usgs_mae} ft, MedAE={usgs_medae} ft")

    # Vadose thickness & clamped water table
    vadose_ft = np.where(
        active,
        np.where(
            wt_local_ft > 0.0,
            np.maximum(0.0, ground_ft - wt_local_ft),
            np.maximum(0.0, ground_ft - h_flow),
        ),
        0.0,
    )
    wt_out_ft = np.where(active, np.maximum(0.5, np.minimum(ground_ft, h_flow)), 0.0)

    # Quantize exact binary layers
    vx_i16 = np.where(active, np.clip(np.rint(vx_m * 100.0), -32767, 32767), 0).astype("<i2")
    vy_i16 = np.where(active, np.clip(np.rint(vy_m * 100.0), -32767, 32767), 0).astype("<i2")
    wt_u16 = np.where(
        active,
        np.clip(np.minimum(np.floor(ground_ft * 2.0), np.rint(wt_out_ft * 2.0)), 1, 65535),
        0,
    ).astype("<u2")
    vad_u16 = np.where(active, np.clip(np.rint(vadose_ft * 4.0), 0, 65535), 0).astype("<u2")
    geol_u8 = geol_class.astype("u1")
    stream_u8, stream_cell_counts = build_stream_capture_layer(
        data_dir,
        active,
        lons_2d,
        lats_2d,
        g_ux,
        g_uy,
        to_utm,
        refresh_streams=refresh_streams,
    )

    # Verify quantized velocity field for trajectories (identical to what browser reads)
    vx_m_q = vx_i16.astype(np.float64) / 100.0
    vy_m_q = vy_i16.astype(np.float64) / 100.0
    wt_q = wt_u16.astype(np.float64) / 2.0
    vad_q = vad_u16.astype(np.float64) / 4.0

    scenario_trajectories: dict[str, dict[str, Any]] = {}
    print("[FLOW] Scenario 1-year RK4 trajectory verification (from quantized binary):")
    for sc in RELEASE_SCENARIOS:
        tr = trace_scenario_1yr(
            sc["lon"],
            sc["lat"],
            vx_m_q,
            vy_m_q,
            ground_ft,
            wt_q,
            vad_q,
            geol_u8,
            active,
            west,
            north,
            dx_deg,
            dy_deg,
        )
        scenario_trajectories[sc["id"]] = tr
        print(
            f"  {sc['id']:15s}: v0={tr['initial_speed_ft_day']:5.2f} ft/d "
            f"(az0={tr['initial_azimuth_deg']:5.1f}°) | 1yr={tr['one_year_path_m']:6.1f} m "
            f"({tr['one_year_path_mi']:.2f} mi, az={tr['one_year_azimuth_deg']:5.1f}°) | "
            f"vadose={tr['vadose_ft']:.1f} ft, class={tr['geol_class']}"
        )

    # Assemble binary payload (6 contiguous arrays = 2,408,000 bytes exact)
    raw_bin = (
        vx_i16.tobytes(order="C")
        + vy_i16.tobytes(order="C")
        + wt_u16.tobytes(order="C")
        + vad_u16.tobytes(order="C")
        + geol_u8.tobytes(order="C")
        + stream_u8.tobytes(order="C")
    )
    if len(raw_bin) != TARGET_TOTAL_BYTES:
        raise RuntimeError(f"flow_field.bin size mismatch: {len(raw_bin)} != {TARGET_TOTAL_BYTES}")

    bin_path = data_dir / "flow_field.bin"
    write_atomic(bin_path, raw_bin)
    gz_size = len(gzip.compress(raw_bin, compresslevel=5))
    print(f"[OUT] {bin_path.name}: {len(raw_bin):,} bytes raw ({gz_size:,} bytes = {gz_size / 1024:.1f} KiB gzip level 5)")

    # Build metadata JSON
    u16_bytes = TARGET_CELLS * 2
    u8_bytes = TARGET_CELLS
    meta_out: dict[str, Any] = {
        "version": 1,
        "generated_at": utc_now_iso(),
        "binary_file": "flow_field.bin",
        "bbox": [west, south, east, north],
        "nx": TARGET_NX,
        "ny": TARGET_NY,
        "dx_deg": dx_deg,
        "dy_deg": dy_deg,
        "row_order": "north_to_south",
        "col_order": "west_to_east",
        "registration": "cell_center",
        "endianness": "little",
        "total_bytes": TARGET_TOTAL_BYTES,
        "layers": {
            "vx_cm_day": {
                "offset": 0,
                "byte_offset": 0,
                "byte_length": u16_bytes,
                "dtype": "int16",
                "struct_format": "<h",
                "scale": 100.0,
                "units": "m/day eastward (+E) = value / 100.0",
                "nodata": 0,
            },
            "vy_cm_day": {
                "offset": u16_bytes,
                "byte_offset": u16_bytes,
                "byte_length": u16_bytes,
                "dtype": "int16",
                "struct_format": "<h",
                "scale": 100.0,
                "units": "m/day northward (+N) = value / 100.0",
                "nodata": 0,
            },
            "wt_ft_x2": {
                "offset": u16_bytes * 2,
                "byte_offset": u16_bytes * 2,
                "byte_length": u16_bytes,
                "dtype": "uint16",
                "struct_format": "<H",
                "scale": 2.0,
                "units": "ft NAVD88 = value / 2.0 (0 = masked)",
                "nodata": 0,
            },
            "vadose_ft_x4": {
                "offset": u16_bytes * 3,
                "byte_offset": u16_bytes * 3,
                "byte_length": u16_bytes,
                "dtype": "uint16",
                "struct_format": "<H",
                "scale": 4.0,
                "units": "ft unsaturated thickness = value / 4.0 (0 = masked or saturated)",
                "nodata": 0,
            },
            "geol_class": {
                "offset": u16_bytes * 4,
                "byte_offset": u16_bytes * 4,
                "byte_length": u8_bytes,
                "dtype": "uint8",
                "struct_format": "B",
                "scale": 1.0,
                "units": "hydrogeologic class id (0 = masked, 1..6 = active)",
                "nodata": 0,
            },
            "stream_capture": {
                "offset": u16_bytes * 4 + u8_bytes,
                "byte_offset": u16_bytes * 4 + u8_bytes,
                "byte_length": u8_bytes,
                "dtype": "uint8",
                "struct_format": "B",
                "scale": 1.0,
                "units": "stream-aquifer capture regime enum (0 = none, 1..8 = reach regime)",
                "nodata": 0,
            },
        },
        "hydro_classes": HYDRO_CLASSES,
        "stream_regimes": STREAM_REGIMES,
        "contaminant_presets": CONTAMINANT_PRESETS,
        "release_scenarios": RELEASE_SCENARIOS,
        "calibration_stats": {
            "active_cells": active_count,
            "total_cells": TARGET_CELLS,
            "active_pct": active_pct,
            "stream_cell_counts": stream_cell_counts,
            "eligible_wells": len(elig_rows),
            "usgs_validation_sites": len(usgs_errs),
            "usgs_mae_ft": usgs_mae,
            "usgs_median_ae_ft": usgs_medae,
            "tps_smoothing_km": TPS_SMOOTHING_KM,
            "sor_iterations": SOR_ITERATIONS,
            "sor_omega": SOR_OMEGA,
            "alpha_prior_ratio": ALPHA_PRIOR_RATIO,
            "depression_fill_cells": filled_cells,
            "depression_fill_max_ft": round(max_fill_ft, 2),
            "depression_fill_cap_ft": DEPRESSION_FILL_CAP_FT,
            "laplace_smooth_passes": LAPLACE_SMOOTH_PASSES,
            "velocity_soft_cap_start_ft_day": VEL_SOFT_CAP_START_FT_DAY,
            "velocity_soft_cap_max_ft_day": VEL_SOFT_CAP_MAX_FT_DAY,
            "velocity_ft_day": vel_stats,
            "gzip_bytes_level5": gz_size,
            "scenario_trajectories": scenario_trajectories,
            "calibration_notes": [
                (
                    "Jackson Hole Airport (JAC) – Golf & Tennis Pinedale glacial outwash terrace "
                    "(Class 3 Qtg within lat 43.555–43.645, lon -110.785 to -110.700; "
                    f"{jac_cal_cells} cells, smooth 2-cell boundary taper): calibrated to "
                    f"K_eff = {JAC_OUTWASH_K_FT_DAY:.0f} ft/day and n_e = {JAC_OUTWASH_NE:.2f} "
                    "per USGS SIR 2013-5184 (Wright 2013; 14 airport monitoring wells measured "
                    "K = 1,200–2,900 ft/day, n_e = 0.30, gradient 0.0066–0.0070 ft/ft, pore "
                    "velocity 25–68 ft/day). Snake River alluvium (Class 1) and till/bedrock "
                    "(Classes 4–6) remain unmodified."
                ),
            ],
            "jac_outwash_calibration": {
                "citation": "USGS SIR 2013-5184 (Wright 2013)",
                "bbox": list(JAC_OUTWASH_BBOX),
                "target_geol_class": 3,
                "k_ft_day": JAC_OUTWASH_K_FT_DAY,
                "ne": JAC_OUTWASH_NE,
                "taper_deg": JAC_OUTWASH_TAPER_DEG,
                "calibrated_cells": jac_cal_cells,
            },
            "model_caveats": MODEL_CAVEATS,
        },
    }

    meta_path = data_dir / "flow_field_meta.json"
    meta_bytes = (json.dumps(meta_out, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    write_atomic(meta_path, meta_bytes)
    print(f"[OUT] {meta_path.name}: {len(meta_bytes):,} bytes")
    print(f"[DONE] Flow field built in {time.monotonic() - t_start:.2f}s")
    return meta_out


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build 2D steady-state Darcy flow field binary & metadata."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DATA_DIR,
        help="Path to data directory (default: repo data/).",
    )
    parser.add_argument(
        "--refresh-streams",
        action="store_true",
        help="Re-fetch Snake/Hoback NHD geometries from USGS REST instead of using local cache.",
    )
    args = parser.parse_args()
    build_flow_field(args.data_dir, refresh_streams=args.refresh_streams)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
