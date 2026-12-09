#!/usr/bin/env python3
"""
Build 1915-2026 Historical Contaminant Source Catalog & Verified Sources GeoJSON
for the 112-Year Holistic Jackson Hole Valley 3D GPU Contaminant Model
(1915-2026 Historical + 2027-2036 Scenario A/B).

Reads:
  - /hd2/cache/powjh-water-map/valley30yr/teton_sources_harvest.json
  - /hd2/cache/powjh-water-map/valley1915/historical_research_1915_2026.json
  - /srv/work/powjh-water-map/data/wells.geojson
  - /srv/work/powjh-water-map/data/impaired_streams.geojson
  - /srv/work/powjh-water-map/data/ecoli_jackson_story.json
  - /hd2/cache/powjh-water-map/mf6/grid_3d.npz

Writes (strict file ownership):
  - /srv/work/powjh-water-map/data/verified_sources.geojson  (126 features, ZERO personal PII)
  - /hd2/cache/powjh-water-map/valley1915/sources_catalog_1915.json

Preserves EVERY cleanup rule from build_valley30yr_sources.py (Carbon Sections 2.2 & 2.3):
  - All 6 sewered polygon masks (with pre-sewer well cutoff timing for 1915-2026)
  - Full harvest cleanup, deduplication, status reconciliation & coordinate overrides
    (Wilson Gas resolved 2024-07-23, Colter Bay moved out of valley, Gunsight Pass moved
    out of valley, Grand Targhee excluded, Fireside Resort Hwy 390 + city="Wilson",
    Teton Pass repeater excluded, Whispering Pines Private Tank PII anonymization,
    geothermal UIC exclusion, strict zero-PII regex & token audit)
  - Full 1915-2026 historical start/end dates, Teton County Census & pre-1960 unrecorded
    settlement deficit (Est track), Town of Jackson Pre-1978 Flat Creek sewer outfall
    (1919-1978), National Elk Refuge Winter Feedground, Antelope Flats / Mormon Row
    pre-1950 ranching, Kelly Flood May 18, 1927 reset, Early Auto/Fuel Era (1919-1995),
    Post-WWII Pesticides schedule (strictly ZERO 1915-1945, -50% 1972 DDT ban), and
    calibrated pre-submodel bridge sources (South Park <1990 & Fish Creek <1995) with
    Carbon's exact g N/d loading rates for zero-cliff handoff.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from pyproj import Transformer
from shapely.geometry import Point, Polygon

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
HARVEST_JSON = Path("/hd2/cache/powjh-water-map/valley30yr/teton_sources_harvest.json")
HIST_RESEARCH_JSON = Path("/hd2/cache/powjh-water-map/valley1915/historical_research_1915_2026.json")
WELLS_GEOJSON = Path("/srv/work/powjh-water-map/data/wells.geojson")
IMPAIRED_GEOJSON = Path("/srv/work/powjh-water-map/data/impaired_streams.geojson")
ECOLI_STORY_JSON = Path("/srv/work/powjh-water-map/data/ecoli_jackson_story.json")
GRID_NPZ = Path("/hd2/cache/powjh-water-map/mf6/grid_3d.npz")

OUT_GEOJSON = Path("/srv/work/powjh-water-map/data/verified_sources.geojson")
OUT_CATALOG = Path("/hd2/cache/powjh-water-map/valley1915/sources_catalog_1915.json")

# EPSG:3857 / WGS84 valley bounds (exact shared contract)
LAT_MIN, LAT_MAX = 43.2427882, 43.6871832
LON_MIN, LON_MAX = -110.9541547, -110.4949359

# Unit conversion: 1 lb/yr -> g/day (453.59237 / 365.25)
LB_YR_TO_G_DAY = 453.59237 / 365.25

# Known UI categories in static/verified_sources.js SOURCE_CATEGORIES
VALID_UI_CATEGORIES = frozenset({
    "pfas", "lust_open", "lust_resolved", "ust", "uic", "vrp", "wypdes", "golf", "wwtp",
})

# Forbidden PII keys & personal-residence anonymization map (preserved verbatim)
FORBIDDEN_PII_KEYS = {
    "owner", "owner_name", "dbo_Owners.Name", "applicant", "first_name",
    "last_name", "Volunteer", "VOL_CONT", "VOL_EMAIL", "VOL_PH", "VOL_M_ADD",
    "CON_CONTAC", "CONS_PH", "Proj_Manag", "Mail_Comp", "MAIL_ADD",
    "MAIL_CITY", "MAIL_ST", "MAIL_ZIP", "CONSULTANT",
}

PERSONAL_NAME_REPLACEMENTS: dict[str, str] = {
    "betty parks": "Historic Petroleum Release 0-000905 (Jackson)",
    "james brown": "Historic Petroleum Release 0-001334 (Jackson)",
    "frederick w  lutz": "Historic Petroleum Release 0-001998 (Jackson)",
    "frederick w lutz": "Historic Petroleum Release 0-001998 (Jackson)",
    "charles liesinger estate": "Historic Petroleum Release 0-003932 (Jackson)",
    "fleming residence": "Private Residential UST Facility (West Bank)",
    "petersen residence/whispering pines": "Whispering Pines Private Tank",
    "petersen residence": "Whispering Pines Private Tank",
    "randy foster home": "Private Class V Septic UIC (West Bank)",
    "lavern and price millward": "Private Class V Septic UIC (West Bank)",
    "earl downs": "Historic Industrial Drain UIC (Jackson)",
    "walker and carpenter": "Commercial Petroleum Site 0-003777 (Jackson)",
    "ian schroth": "Commercial Petroleum Site (Bondurant)",
}

# ---------------------------------------------------------------------------
# Carbon Section 2.2 — Six Sewered Service Area Polygons (WGS84 lon, lat)
# ---------------------------------------------------------------------------
SEWERED_POLYGONS: dict[str, dict[str, Any]] = {
    "town_of_jackson": {
        "label": "Town of Jackson Municipal Sewer",
        "effective_year": 1975,
        "early_core_year": 1919,
        "coords": [
            (-110.8045, 43.4570),
            (-110.7950, 43.4570),
            (-110.7880, 43.4620),
            (-110.7750, 43.4660),
            (-110.7550, 43.4680),
            (-110.7380, 43.4740),
            (-110.7380, 43.4920),
            (-110.7580, 43.4950),
            (-110.7740, 43.4920),
            (-110.7930, 43.4850),
            (-110.8065, 43.4780),
            (-110.8065, 43.4650),
            (-110.8045, 43.4570),
        ],
    },
    "rafter_j_west_flat_creek": {
        "label": "Rafter J Ranch Sewer District (West of Flat Creek)",
        "effective_year": 1982,
        "coords": [
            (-110.8075, 43.4285),
            (-110.7830, 43.4285),
            (-110.7815, 43.4380),
            (-110.7830, 43.4480),
            (-110.8075, 43.4480),
            (-110.8075, 43.4285),
        ],
    },
    "melody_ranch_west_flat_creek": {
        "label": "Melody Ranch Sewer District (West of Flat Creek)",
        "effective_year": 1995,
        "coords": [
            (-110.8075, 43.4090),
            (-110.7850, 43.4090),
            (-110.7825, 43.4185),
            (-110.7830, 43.4285),
            (-110.8075, 43.4285),
            (-110.8075, 43.4090),
        ],
    },
    "tvwsd": {
        "label": "Teton Village Water & Sewer District (TVWSD)",
        "effective_year": 1975,
        "formed_year": 1969,
        "coords": [
            (-110.8420, 43.5760),
            (-110.8180, 43.5760),
            (-110.8180, 43.5960),
            (-110.8420, 43.5960),
            (-110.8420, 43.5760),
        ],
    },
    "apwsd": {
        "label": "Aspens / Teton Pines Water & Sewer District (APWSD)",
        "effective_year": 1985,
        "formed_year": 1972,
        "coords": [
            (-110.8640, 43.5120),
            (-110.8380, 43.5120),
            (-110.8380, 43.5320),
            (-110.8640, 43.5320),
            (-110.8640, 43.5120),
        ],
    },
    "wilson_commercial_core_post2010": {
        "label": "Wilson Sewer District Commercial Core (Post-2010)",
        "effective_year": 2010,
        "coords": [
            (-110.8805, 43.4945),
            (-110.8685, 43.4945),
            (-110.8685, 43.5030),
            (-110.8805, 43.5030),
            (-110.8805, 43.4945),
        ],
    },
}

# ---------------------------------------------------------------------------
# All 5 Jackson Hole Golf Courses — Fairway Polygons & Exact Opening Years
# ---------------------------------------------------------------------------
GOLF_COURSES: list[dict[str, Any]] = [
    {
        "id": "golf_jh_golf_tennis",
        "name": "Jackson Hole Golf & Tennis Club",
        "opened_year": 1964,
        "start_year": 1964,
        "acres_irrigated": 145.0,
        "nitrate_modeled_in": "valley_rwpt",
        "pesticides_modeled_in": "valley_rwpt",
        "center": [-110.7515, 43.5675],
        "coords": [
            (-110.7610, 43.5595),
            (-110.7430, 43.5595),
            (-110.7420, 43.5755),
            (-110.7600, 43.5755),
            (-110.7610, 43.5595),
        ],
    },
    {
        "id": "golf_teton_pines",
        "name": "Teton Pines Country Club",
        "opened_year": 1987,
        "start_year": 1987,
        "acres_irrigated": 100.0,
        "nitrate_modeled_in": "gpu_fish_creek_n",
        "pesticides_modeled_in": "valley_rwpt",
        "center": [-110.8465, 43.5240],
        "coords": [
            (-110.8540, 43.5175),
            (-110.8390, 43.5175),
            (-110.8390, 43.5305),
            (-110.8540, 43.5305),
            (-110.8540, 43.5175),
        ],
    },
    {
        "id": "golf_3_creek_ranch",
        "name": "3 Creek Ranch Golf Club",
        "opened_year": 2004,
        "start_year": 2004,
        "acres_irrigated": 155.0,
        "nitrate_modeled_in": "valley_rwpt",
        "pesticides_modeled_in": "valley_rwpt",
        "center": [-110.8225, 43.4385],
        "coords": [
            (-110.8335, 43.4295),
            (-110.8125, 43.4295),
            (-110.8125, 43.4475),
            (-110.8335, 43.4475),
            (-110.8335, 43.4295),
        ],
    },
    {
        "id": "golf_snake_river_sporting",
        "name": "Snake River Sporting Club",
        "opened_year": 2007,
        "start_year": 2007,
        "acres_irrigated": 140.0,
        "nitrate_modeled_in": "valley_rwpt",
        "pesticides_modeled_in": "valley_rwpt",
        "center": [-110.7810, 43.2710],
        "coords": [
            (-110.7925, 43.2615),
            (-110.7695, 43.2615),
            (-110.7695, 43.2805),
            (-110.7925, 43.2805),
            (-110.7925, 43.2615),
        ],
    },
    {
        "id": "golf_shooting_star",
        "name": "Shooting Star Jackson Hole",
        "opened_year": 2009,
        "start_year": 2009,
        "acres_irrigated": 121.0,
        "nitrate_modeled_in": "gpu_fish_creek_n",
        "pesticides_modeled_in": "valley_rwpt",
        "center": [-110.8285, 43.5740],
        "coords": [
            (-110.8360, 43.5665),
            (-110.8210, 43.5665),
            (-110.8210, 43.5815),
            (-110.8360, 43.5815),
            (-110.8360, 43.5665),
        ],
    },
]

# ---------------------------------------------------------------------------
# Coordinate & Status Overrides (Carbon Section 2.3 — preserved verbatim)
# ---------------------------------------------------------------------------
LUST_OVERRIDES: dict[str, dict[str, Any]] = {
    "0-001098": {
        "name": "Wilson Gas (Station 22)",
        "status": "Resolved",
        "date_resolved": "2024-07-23",
        "lat": 43.497899,
        "lon": -110.875997,
        "qa_note": "Reconciled EPA Open -> WDEQ Resolved 2024-07-23; active through mid-2024 then decaying.",
    },
    "0-001607": {
        "name": "Colter Bay Fleet Fueling Facility",
        "status": "Resolved",
        "date_resolved": "2018-07-25",
        "lat": 43.913531,
        "lon": -110.635133,
        "qa_note": "Overrode erroneous EPA Moose coords & Open flag with WDEQ Colter Bay coords (outside valley domain).",
    },
    "0-005159": {
        "name": "Gunsight Pass Ranch",
        "status": "Open",
        "lat": 43.559444,
        "lon": -110.278611,
        "qa_note": "Overrode erroneous EPA valley geocode with WDEQ Gros Ventre coords (outside valley domain).",
    },
    "0-004164": {
        "name": "Fireside Resort (Hwy 390)",
        "city": "Wilson",
        "status": "Open",
        "lat": 43.52660,
        "lon": -110.85480,
        "qa_note": "Overrode erroneous Moran coord (43.832,-110.402) and city tag using street address 2780 N Moose Wilson Rd (Hwy 390, Wilson).",
    },
    "0-002413": {
        "name": "Teton Pass Radio Repeater 754603",
        "status": "Resolved",
        "date_resolved": "1991-11-20",
        "lat": 43.49750,
        "lon": -110.95550,
        "qa_note": "Overrode Jackson centroid geocode to Teton Pass summit (outside valley alluvial domain).",
    },
    "0-003436": {
        "name": "Teton Texaco / Downtown Cache St LUST Core",
        "status": "Open",
        "lat": 43.484706,
        "lon": -110.762408,
        "modeled_in": "gpu_jackson_benzene",
        "qa_note": "Primary source of audited 25 m gpu_jackson_benzene.npz sub-model; release onset ~1986 (discovered 1989); excluded from coarse complement post-1989 to prevent double-counting.",
    },
}

WYPDES_EXCLUDED_PERMITS = {
    "WY0024708": "Grand Targhee Resort is in Alta, WY (west of Teton Range); WDEQ outfall coords (43.473,-110.575) are erroneous.",
}

# Teton County Census population anchors (1915-2026)
CENSUS_ANCHORS: dict[int, int] = {
    1915: 1500,
    1920: 1650,
    1930: 2003,
    1940: 2543,
    1950: 2593,
    1960: 3062,
    1970: 4823,
    1980: 9355,
    1990: 11172,
    2000: 18357,
    2010: 21298,
    2020: 23331,
    2026: 23600,
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def sanitize_name(raw: str | None, fallback: str) -> str:
    if not raw:
        return fallback
    s = re.sub(r"\s+", " ", str(raw)).strip()
    low = s.lower()
    for pname, repl in PERSONAL_NAME_REPLACEMENTS.items():
        if pname in low:
            return repl
    if re.search(r"\b[a-z][a-z'\-]+\s+residence\b", low):
        parts = [p.strip() for p in re.split(r"[/—\-]+", s) if p.strip()]
        non_res = [p for p in parts if "residence" not in p.lower()]
        if non_res:
            return f"{non_res[0]} Private Facility"
        return f"Private Residential Facility ({fallback})"
    if re.search(r"\b[a-z][a-z'\-]+\s+home\b", low) and not re.search(
        r"\b(mobile|motor|nursing|group|foster|funeral|retirement|manufactured|country)\s+home\b|\bhome\s+(depot|park|ranch|owners|hoa)\b",
        low,
    ):
        return f"Private Residential Facility ({fallback})"
    return s


def canonical_alt_id(raw: str | None) -> str:
    if not raw:
        return ""
    s = str(raw).strip().upper()
    if s.startswith("WY"):
        s = s[2:]
    return s


def in_valley_bounds(lat: float | None, lon: float | None) -> bool:
    if lat is None or lon is None:
        return False
    return (LAT_MIN <= lat <= LAT_MAX) and (LON_MIN <= lon <= LON_MAX)


def parse_year(date_str: str | None, default: int | None = None) -> int | None:
    if not date_str:
        return default
    m = re.search(r"(18\d{2}|19\d{2}|20\d{2})", str(date_str))
    return int(m.group(1)) if m else default


def parse_year_frac(date_str: str | None) -> float | None:
    if not date_str:
        return None
    s = str(date_str).strip()
    m = re.match(r"^(\d{4})-(\d{2})-(\d{2})", s)
    if m:
        yr, mo, dy = int(m.group(1)), int(m.group(2)), int(m.group(3))
        doy = (datetime(yr, mo, dy) - datetime(yr, 1, 1)).days
        return round(yr + doy / 365.25, 3)
    yr = parse_year(s)
    return float(yr) if yr is not None else None


def strip_pii_dict(obj: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for k, v in obj.items():
        if k in FORBIDDEN_PII_KEYS or "owner" in k.lower() or "email" in k.lower() or "phone" in k.lower():
            continue
        out[k] = v
    return out


def interp_yearly(knots: list[tuple[float, float]], y_start: int = 1915, y_end: int = 2036) -> dict[str, float]:
    xs = np.array([k[0] for k in knots], dtype=np.float64)
    ys = np.array([k[1] for k in knots], dtype=np.float64)
    out: dict[str, float] = {}
    for y in range(y_start, y_end + 1):
        out[str(y)] = round(float(np.interp(float(y), xs, ys)), 5)
    return out


# ---------------------------------------------------------------------------
# Historical Schedules & Polygons (1915-2026 + 2027-2036)
# ---------------------------------------------------------------------------
def build_census_and_deficit(wseo_dom_by_year: dict[str, int]) -> dict[str, Any]:
    """Interpolate Teton County Census 1915-2026 and compute pre-1960 unrecorded settlement deficit."""
    anchor_yrs = np.array(sorted(CENSUS_ANCHORS.keys()), dtype=np.float64)
    anchor_pop = np.array([CENSUS_ANCHORS[int(y)] for y in anchor_yrs], dtype=np.float64)

    pop_by_year: dict[str, int] = {}
    for y in range(1915, 2027):
        pop_by_year[str(y)] = int(round(float(np.interp(float(y), anchor_yrs, anchor_pop))))
    for y in range(2027, 2037):
        pop_by_year[str(y)] = 23600

    # Taper fraction for unrecorded pre-Groundwater-Act (1947/1957) settlement deficit -> 0 by 1975
    deficit_taper: dict[str, float] = {}
    unrecorded_hh: dict[str, float] = {}
    for y in range(1915, 2037):
        if y <= 1957:
            taper = 1.0
        elif y < 1975:
            taper = max(0.0, (1975.0 - y) / (1975.0 - 1957.0))
        else:
            taper = 0.0
        deficit_taper[str(y)] = round(taper, 4)

        total_hh = pop_by_year[str(y)] / 3.0
        rec_dom = wseo_dom_by_year.get(str(min(y, 2026)), 0)
        unrec = max(0.0, total_hh - rec_dom) * taper
        unrecorded_hh[str(y)] = round(unrec, 1)

    return {
        "anchors": {str(k): v for k, v in sorted(CENSUS_ANCHORS.items())},
        "by_year": pop_by_year,
        "unrecorded_deficit_taper_by_year": deficit_taper,
        "estimated_unrecorded_households_by_year": unrecorded_hh,
        "note": (
            "Wyoming Groundwater Act enacted 1947/1957; pre-1960 WSEO DOM permits undercount "
            "homesteads & town lots. Deficit tapers linearly 1958->1974 to 0.0 in 1975 (Est track only)."
        ),
    }


def build_historic_unrecorded_settlements(is_mf6_active_fn: Any) -> list[dict[str, Any]]:
    """Define the 5 Est-track historic unrecorded settlement polygons/centers (1915-2026)."""

    # 1. Town of Jackson pre-sewer cesspools/outhouses (1915-1974)
    toj_act: dict[str, float] = {}
    for y in range(1915, 2037):
        if y <= 1918:
            v = 1.00
        elif y <= 1955:
            v = 0.65  # downtown core connects to 1919 Flat Creek sewer; outlying blocks on cesspools
        elif y <= 1974:
            v = 0.65 * (1975.0 - y) / (1975.0 - 1955.0)
        else:
            v = 0.0
        toj_act[str(y)] = round(v, 4)

    # 2. Wilson historic core (1915-2009; commercial core sewered 2010+)
    wil_act: dict[str, float] = {}
    for y in range(1915, 2037):
        if y <= 1957:
            v = 1.00
        elif y <= 1974:
            v = 1.00 - 0.65 * ((y - 1957.0) / (1975.0 - 1957.0))
        elif y <= 2009:
            # Residual unrecorded historic commercial/townsite septics pre-2010 Wilson sewer
            v = 0.35 * (2010.0 - y) / (2010.0 - 1974.0)
        else:
            v = 0.0
        wil_act[str(y)] = round(v, 4)

    # 3. Kelly townsite historic (1915-2026; sharp May 18, 1927 Kelly Flood reset + partial post-1928 recovery)
    kelly_deficit_act: dict[str, float] = {}
    kelly_rel_pop: dict[str, float] = {}
    for y in range(1915, 2037):
        if y <= 1926:
            pop_rel = 1.00
        elif y == 1927:
            # May 18, 1927 Kelly Flood destroys townsite (only schoolhouse & church survive)
            pop_rel = 0.10
        elif y <= 1945:
            pop_rel = 0.15 + 0.15 * ((y - 1928.0) / 17.0)
        elif y <= 1974:
            pop_rel = 0.30 + 0.15 * ((y - 1945.0) / 29.0)
        else:
            pop_rel = 0.45 + 0.15 * min(1.0, (y - 1975.0) / 51.0)
        kelly_rel_pop[str(y)] = round(pop_rel, 4)

        taper = 1.0 if y <= 1957 else (max(0.0, (1975.0 - y) / 18.0) if y < 1975 else 0.0)
        kelly_deficit_act[str(y)] = round(pop_rel * taper, 4)

    # 4. South Park & West Bank early hay/cattle homesteads (1915-1974)
    spwb_act: dict[str, float] = {}
    for y in range(1915, 2037):
        if y <= 1957:
            v = 1.00
        elif y <= 1974:
            v = (1975.0 - y) / (1975.0 - 1957.0)
        else:
            v = 0.0
        spwb_act[str(y)] = round(v, 4)

    # 5. Hoback historic camps & ranches (1920-1974)
    hob_act: dict[str, float] = {}
    for y in range(1915, 2037):
        if y < 1920:
            v = 0.0
        elif y <= 1957:
            v = 1.00
        elif y <= 1974:
            v = (1975.0 - y) / (1975.0 - 1957.0)
        else:
            v = 0.0
        hob_act[str(y)] = round(v, 4)

    settlements = [
        {
            "id": "town_jackson_pre_sewer",
            "name": "Town of Jackson Pre-Sewer Cesspools & Outhouses",
            "track": "estimated",
            "start_year": 1915,
            "end_year": 1974,
            "taper_zero_year": 1975,
            "contaminants": ["nitrate", "ammonia", "ecoli"],
            "weight_share": 0.36,
            "center": [-110.7625, 43.4799],
            "mf6_active": is_mf6_active_fn(43.4799, -110.7625),
            "coords": [
                (-110.7850, 43.4680),
                (-110.7450, 43.4680),
                (-110.7450, 43.4900),
                (-110.7850, 43.4900),
                (-110.7850, 43.4680),
            ],
            "activity_by_year": toj_act,
            "notes": "Unsewered downtown/fringe cesspools and privies outside early 1919 Flat Creek sewer trunk; eliminated by 1975-1978 full municipal sewering.",
        },
        {
            "id": "wilson_historic_core",
            "name": "Wilson Historic Core (Pre-2010 Commercial Sewer)",
            "track": "estimated",
            "start_year": 1915,
            "end_year": 2009,
            "sewered_year": 2010,
            "taper_zero_year": 2010,
            "contaminants": ["nitrate", "ammonia", "ecoli"],
            "weight_share": 0.14,
            "center": [-110.8745, 43.4988],
            "mf6_active": is_mf6_active_fn(43.4988, -110.8745),
            "coords": [
                (-110.8815, 43.4935),
                (-110.8675, 43.4935),
                (-110.8675, 43.5035),
                (-110.8815, 43.5035),
                (-110.8815, 43.4935),
            ],
            "activity_by_year": wil_act,
            "notes": "Historic Wilson crossing & commercial core cesspools/septics; unrecorded deficit tapers by 1975, residual pre-sewer commercial core ends 2010.",
        },
        {
            "id": "kelly_townsite_historic",
            "name": "Kelly Townsite Historic (May 18, 1927 Flood Reset)",
            "track": "estimated",
            "start_year": 1915,
            "end_year": 2026,
            "taper_zero_year": 1975,
            "flood_reset_date": "1927-05-18",
            "flood_reset_year": 1927.38,
            "contaminants": ["nitrate", "ammonia", "ecoli"],
            "weight_share": 0.12,
            "center": [-110.6230, 43.6235],
            "mf6_active": is_mf6_active_fn(43.6235, -110.6230),
            "coords": [
                (-110.6350, 43.6170),
                (-110.6100, 43.6170),
                (-110.6100, 43.6300),
                (-110.6350, 43.6300),
                (-110.6350, 43.6170),
            ],
            "activity_by_year": kelly_deficit_act,
            "relative_population_by_year": kelly_rel_pop,
            "notes": "Early Gros Ventre fan townsite wiped out by May 18, 1927 Kelly Flood (1925 Gros Ventre Slide dam failure); partial post-1928 recovery and WSEO permitting transition by 1975.",
        },
        {
            "id": "south_park_westbank_homesteads",
            "name": "South Park & West Bank Early Hay/Cattle Homesteads",
            "track": "estimated",
            "start_year": 1915,
            "end_year": 1974,
            "taper_zero_year": 1975,
            "contaminants": ["nitrate", "ammonia", "ecoli"],
            "weight_share": 0.28,
            "center": [-110.8050, 43.4350],
            "mf6_active": is_mf6_active_fn(43.4350, -110.8050),
            "coords": [
                (-110.8600, 43.3950),
                (-110.7720, 43.3950),
                (-110.7720, 43.4550),
                (-110.8550, 43.5250),
                (-110.8800, 43.5250),
                (-110.8600, 43.3950),
            ],
            "activity_by_year": spwb_act,
            "notes": "Pre-Groundwater-Act ranch homesteads & hay meadows across South Park and West Bank bench; transitions to recorded WSEO DOM wells by 1975.",
        },
        {
            "id": "hoback_historic_camps",
            "name": "Hoback Junction Historic Camps & Ranches",
            "track": "estimated",
            "start_year": 1920,
            "end_year": 1974,
            "taper_zero_year": 1975,
            "contaminants": ["nitrate", "ammonia", "ecoli"],
            "weight_share": 0.10,
            "center": [-110.7350, 43.3260],
            "mf6_active": is_mf6_active_fn(43.3260, -110.7350),
            "coords": [
                (-110.7500, 43.3150),
                (-110.7200, 43.3150),
                (-110.7200, 43.3400),
                (-110.7500, 43.3400),
                (-110.7500, 43.3150),
            ],
            "activity_by_year": hob_act,
            "notes": "Historic Hoback confluence camps, dude ranches, and highway stops (1920-1974); transitions to WSEO DOM well tracking by 1975.",
        },
    ]
    return settlements


def build_historic_landscape_sources(is_mf6_active_fn: Any) -> list[dict[str, Any]]:
    """Non-regulatory historical landscape sources kept in sources_catalog_1915.json for GPU transport."""
    return [
        {
            "id": "elk_refuge_feedground",
            "name": "National Elk Refuge Winter Feedground",
            "track": "estimated",
            "source_type": "wildlife_feedground",
            "start_year": 1912,
            "end_year": 2036,
            "lon": -110.7280,
            "lat": 43.5120,
            "mf6_active": is_mf6_active_fn(43.5120, -110.7280),
            "coords": [
                (-110.7500, 43.4950),
                (-110.7000, 43.4950),
                (-110.7000, 43.5450),
                (-110.7500, 43.5450),
                (-110.7500, 43.4950),
            ],
            "contaminants": ["nitrate", "ammonia", "ecoli"],
            "load_g_n_day": 6500.0,
            "seasonal_weights": {"1": 2.0, "2": 0.4, "3": 0.1, "4": 1.5},
            "notes": "Established 1912; winter supplemental feedground concentrating 3,000-10,000 elk north of Jackson (diffuse winter manure/nitrate/bacteria baseline).",
        },
        {
            "id": "antelope_flats_homesteads",
            "name": "Antelope Flats / Mormon Row Historic Homesteads & Flood-Irrigated Ranches",
            "track": "estimated",
            "source_type": "ag_ranch",
            "start_year": 1915,
            "active_peak_end_year": 1950,
            "post_1950_multiplier": 0.05,
            "end_year": 2036,
            "lon": -110.6650,
            "lat": 43.6550,
            "mf6_active": is_mf6_active_fn(43.6550, -110.6650),
            "lat_min": 43.62,
            "east_of_snake_river": True,
            "coords": [
                (-110.7050, 43.6200),
                (-110.6000, 43.6200),
                (-110.6000, 43.6850),
                (-110.7050, 43.6850),
                (-110.7050, 43.6200),
            ],
            "contaminants": ["nitrate", "ecoli"],
            "notes": "Mormon Row / Antelope Flats hay & cattle homesteads active 1915-1950; drops to 0.05x after 1950 Grand Teton National Park expansion.",
        },
    ]


def build_early_fuel_era(is_mf6_active_fn: Any) -> dict[str, Any]:
    """Early Auto/Fuel Era (1919-1998) Est-track screening clusters & bare-steel UST curve."""
    mult = interp_yearly([
        (1915, 0.00),
        (1918, 0.00),
        (1919, 0.02),   # Kelly Mercantile 550-gal buried tank
        (1924, 0.02),
        (1925, 0.06),   # Early Broadway/Cache stations
        (1940, 0.11),
        (1954, 0.18),
        (1955, 0.22),   # Bare-steel UST surge begins
        (1965, 0.50),
        (1975, 0.80),
        (1978, 0.90),   # Bare-steel leak peak era (1978-1992)
        (1986, 1.00),
        (1990, 1.00),
        (1992, 0.92),
        (1995, 0.55),
        (1998, 0.15),   # Federal/WDEQ 1998 UST upgrade mandate
        (1999, 0.00),
        (2036, 0.00),
    ])
    # Enforce exact zero before 1919 and from 1999 onward
    for y in range(1915, 1919):
        mult[str(y)] = 0.0
    for y in range(1999, 2037):
        mult[str(y)] = 0.0

    return {
        "track": "estimated",
        "contaminants": ["benzene"],
        "start_year": 1919,
        "peak_years": [1978, 1992],
        "ust_upgrade_mandate_year": 1998,
        "bare_steel_multiplier_by_year": mult,
        "clusters": [
            {
                "id": "downtown_broadway_cache_early_stations",
                "name": "Historic Downtown Broadway / Cache St Fuel Stations",
                "lon": -110.7625,
                "lat": 43.4810,
                "radius_m": 350.0,
                "mf6_active": is_mf6_active_fn(43.4810, -110.7625),
                "start_year": 1925,
                "end_year": 1998,
                "weight": 0.55,
                "track": "estimated",
            },
            {
                "id": "west_broadway_auto_row_early",
                "name": "West Broadway / Flat Creek Historic Auto & Bulk Fuel Corridor",
                "lon": -110.7850,
                "lat": 43.4730,
                "radius_m": 400.0,
                "mf6_active": is_mf6_active_fn(43.4730, -110.7850),
                "start_year": 1945,
                "end_year": 1998,
                "weight": 0.25,
                "track": "estimated",
            },
            {
                "id": "wilson_early_fuel_stations",
                "name": "Historic Wilson Highway 22 Fuel Stations",
                "lon": -110.8755,
                "lat": 43.4980,
                "radius_m": 200.0,
                "mf6_active": is_mf6_active_fn(43.4980, -110.8755),
                "start_year": 1928,
                "end_year": 1998,
                "weight": 0.15,
                "track": "estimated",
            },
            {
                "id": "kelly_mercantile_550gal_1919",
                "name": "Historic Kelly Mercantile 550-gal Buried Fuel Tank",
                "lon": -110.6235,
                "lat": 43.6238,
                "radius_m": 60.0,
                "mf6_active": is_mf6_active_fn(43.6238, -110.6235),
                "start_year": 1919,
                "end_year": 1927.38,
                "weight": 0.05,
                "relative_strength": 0.05,
                "track": "estimated",
                "notes": "First buried fuel tank in Jackson Hole (1919); tiny trace eliminated by May 18, 1927 Kelly Flood.",
            },
        ],
    }


def build_pesticides_schedule() -> dict[str, Any]:
    """Post-WWII synthetic pesticides schedule (strictly ZERO 1915-1945, -50% step at 1972 DDT ban)."""
    norm_peak: dict[str, float] = {}
    for y in range(1915, 2037):
        if y <= 1945:
            v = 0.0
        elif y <= 1968:
            # 1946 -> 1968 post-WWII 2,4-D & DDT ag/mosquito fogging ramp
            v = float(np.interp(float(y), [1946.0, 1955.0, 1968.0], [0.12, 0.55, 1.00]))
        elif y <= 1971:
            v = float(np.interp(float(y), [1968.0, 1971.0], [1.00, 0.88]))
        elif y == 1972:
            # Exact -50% step at 1972 federal DDT ban (0.88 -> 0.44)
            v = 0.44
        elif y <= 1995:
            # Transition into targeted herbicide & modern turf/lawn IPM
            v = float(np.interp(float(y), [1972.0, 1985.0, 1995.0], [0.44, 0.34, 0.30]))
        else:
            v = 0.30
        norm_peak[str(y)] = round(v, 5)

    # Also normalized so 1996-2026 baseline = 1.00 (seamless match to 30-yr valley RWPT scale)
    base_1996 = norm_peak["1996"]
    norm_1996 = {y_k: round(val / base_1996, 5) for y_k, val in norm_peak.items()}
    norm_1996_scen_b = {
        y_k: (round(val * 0.5, 5) if int(y_k) >= 2027 else val)
        for y_k, val in norm_1996.items()
    }

    return {
        "zero_before_year": 1946,
        "peak_year": 1968,
        "ddt_ban_year": 1972,
        "ddt_ban_step_ratio": 0.50,
        "golf_turf_start_year": 1964,
        "ag_mosquito_normalized_to_1968_peak": norm_peak,
        "ag_mosquito_multiplier_rel_1996": norm_1996,
        "ag_mosquito_multiplier_rel_1996_scen_b": norm_1996_scen_b,
        "notes": (
            "Strictly 0.0 across 1915-1945 (pre-synthetic pesticide era). Post-WWII 2,4-D & DDT "
            "ag/mosquito spraying ramps 1946-1968, drops -50% at 1972 federal DDT ban (0.88->0.44), "
            "then transitions smoothly into modern golf/lawn IPM by 1995."
        ),
    }


def build_ranching_irrigation_schedule() -> dict[str, Any]:
    """Valley ranching/flood-irrigation multiplier (1.35x 1915-1965 -> 1.00x 1995-2026) + Antelope Flats."""
    valley_mult: dict[str, float] = {}
    antelope_mult: dict[str, float] = {}
    for y in range(1915, 2037):
        if y <= 1965:
            vm = 1.35
        elif y < 1995:
            vm = 1.35 - 0.35 * ((y - 1965.0) / 30.0)
        else:
            vm = 1.00
        valley_mult[str(y)] = round(vm, 5)
        antelope_mult[str(y)] = 1.00 if y <= 1950 else 0.05

    return {
        "valley_multiplier_by_year": valley_mult,
        "antelope_flats_mormon_row": {
            "lat_min": 43.62,
            "east_of_snake_river": True,
            "gtnp_expansion_year": 1950,
            "bbox_wgs84": [-110.7050, 43.6200, -110.6000, 43.6850],
            "multiplier_by_year": antelope_mult,
            "notes": "Active homestead flood-irrigated hay/cattle 1915-1950; drops to 0.05x after 1950 GTNP expansion.",
        },
        "usace_snake_river_levees": {
            "start_year": 1959,
            "end_year": 1964,
            "length_miles": 24.5,
        },
        "kelly_flood": {
            "date": "1927-05-18",
            "year_frac": 1927.38,
        },
    }


def build_pre_submodel_bridge_sources() -> dict[str, Any]:
    """
    Calibrated pre-submodel bridge loading schedules with Carbon's EXACT g N/d rates
    so Neon-Model achieves ZERO cliff at 1990 (South Park) and 1995 (Fish Creek)!

    Grounded directly in:
      - data/gpu_south_park_n.json & scripts/run_gpu_south_park_n.py:
          septic_load_2024_kg_n_day = 93.73 (w0_2024_avg = 1.0281, w0_1990 = 0.13)
            -> 1990.0 exact load = 11,851.9 g N/d
          wwtp_load_2024_kg_n_day = 10.82 (w1_2024_avg = 1.1100, w1_1990 = 0.78)
            -> 1990.0 exact load = 7,603.2 g N/d
      - scripts/run_gpu_fish_creek_n.py (1 lb/yr = 1.241868227 g/d):
          TVWSD UIC (1995.0):     2,200 lb/yr * 1.00  =  2,732.1 g N/d
          APWSD UIC (1995.0):       550 lb/yr * 1.00  =    683.0 g N/d
          West Bank Septics:     20,000 lb/yr * 0.68  = 16,889.4 g N/d
          Teton Pines Golf:      20,000*0.45*0.20     =  2,235.4 g N/d
          West Bank Lawns:       52,000 lb/yr * 0.12  =  7,749.3 g N/d
          Livestock (SRR/FC):   206,000 lb/yr * 0.045 = 11,512.1 g N/d
    """
    # --- South Park (< 1990) exact handoff rates ---
    sp_septic_1990_g_d = round(93_730.0 * (0.13 / 1.0281), 1)   # 11,851.9 g N/d
    sp_wwtp_1990_g_d = round(10_820.0 * (0.78 / 1.1100), 1)     # 7,603.2 g N/d

    # WWTP lagoons: OFF before 1978, ON at 1978.0 (~83.6% of 1990 rate, matching pop 1978->1990) -> exact 1990 rate
    sp_wwtp_g_d_by_year: dict[str, float] = {}
    for y in range(1915, 1991):
        if y < 1978:
            val = 0.0
        else:
            frac = (y - 1978.0) / (1990.0 - 1978.0)
            val = sp_wwtp_1990_g_d * (0.836 + 0.164 * frac)
        sp_wwtp_g_d_by_year[str(y)] = round(val, 2)

    # Hwy 89 commercial/residential septics: ramps 1960 -> exact 1990 rate
    sp_septic_g_d_by_year: dict[str, float] = {}
    for y in range(1915, 1991):
        if y < 1960:
            val = 0.0
        else:
            frac = float(np.interp(float(y), [1960.0, 1970.0, 1980.0, 1990.0], [0.06, 0.22, 0.58, 1.00]))
            val = sp_septic_1990_g_d * frac
        sp_septic_g_d_by_year[str(y)] = round(val, 2)

    # --- Fish Creek (< 1995) exact handoff rates ---
    fc_tvwsd_1995_g_d = round(2200.0 * LB_YR_TO_G_DAY, 2)                 # 2,732.11 g N/d
    fc_apwsd_1995_g_d = round(550.0 * LB_YR_TO_G_DAY, 2)                  # 683.03 g N/d
    fc_septic_1995_g_d = round(20000.0 * 0.68 * LB_YR_TO_G_DAY, 2)        # 16,889.41 g N/d
    fc_tp_golf_1995_g_d = round(20000.0 * 0.45 * 0.20 * LB_YR_TO_G_DAY, 2)  # 2,235.36 g N/d
    fc_lawns_1995_g_d = round(52000.0 * 0.12 * LB_YR_TO_G_DAY, 2)         # 7,749.26 g N/d
    fc_livestock_1995_g_d = round(206000.0 * 0.045 * LB_YR_TO_G_DAY, 2)   # 11,512.12 g N/d

    fc_tvwsd_by_yr: dict[str, float] = {}
    fc_apwsd_by_yr: dict[str, float] = {}
    fc_septic_by_yr: dict[str, float] = {}
    fc_tp_by_yr: dict[str, float] = {}
    fc_lawns_by_yr: dict[str, float] = {}
    fc_livestock_by_yr: dict[str, float] = {}

    for y in range(1915, 1996):
        # TVWSD UIC (1969-1995)
        if y < 1969:
            fc_tvwsd_by_yr[str(y)] = 0.0
        else:
            frac = float(np.interp(float(y), [1969.0, 1978.0, 1988.0, 1995.0], [0.25, 0.55, 0.82, 1.00]))
            fc_tvwsd_by_yr[str(y)] = round(fc_tvwsd_1995_g_d * frac, 2)

        # APWSD UIC (1972-1995)
        if y < 1972:
            fc_apwsd_by_yr[str(y)] = 0.0
        else:
            frac = float(np.interp(float(y), [1972.0, 1980.0, 1988.0, 1995.0], [0.25, 0.55, 0.80, 1.00]))
            fc_apwsd_by_yr[str(y)] = round(fc_apwsd_1995_g_d * frac, 2)

        # West Bank Septics (1955-1995)
        if y < 1955:
            fc_septic_by_yr[str(y)] = 0.0
        else:
            frac = float(np.interp(float(y), [1955.0, 1965.0, 1975.0, 1985.0, 1995.0], [0.05, 0.14, 0.36, 0.72, 1.00]))
            fc_septic_by_yr[str(y)] = round(fc_septic_1995_g_d * frac, 2)

        # Teton Pines Golf (1987-1995; Shooting Star does not open until 2009)
        if y < 1987:
            fc_tp_by_yr[str(y)] = 0.0
        else:
            frac = float(np.interp(float(y), [1987.0, 1989.0, 1995.0], [0.60, 1.00, 1.00]))
            fc_tp_by_yr[str(y)] = round(fc_tp_golf_1995_g_d * frac, 2)

        # West Bank Lawns (1965-1995)
        if y < 1965:
            fc_lawns_by_yr[str(y)] = 0.0
        else:
            frac = float(np.interp(float(y), [1965.0, 1975.0, 1985.0, 1995.0], [0.05, 0.25, 0.62, 1.00]))
            fc_lawns_by_yr[str(y)] = round(fc_lawns_1995_g_d * frac, 2)

        # Livestock on Snake River Ranch / lower Fish Creek floodplain (1915-1995)
        rmult = 1.35 if y <= 1965 else (1.35 - 0.35 * ((y - 1965.0) / 30.0))
        fc_livestock_by_yr[str(y)] = round(fc_livestock_1995_g_d * rmult, 2)

    return {
        "south_park_pre1990": {
            "submodel_id": "gpu_south_park_n",
            "handoff_year": 1990,
            "subdomain_utm_bbox": [514000.0, 4802500.0, 521500.0, 4813500.0],
            "sources": {
                "wwtp_lagoons": {
                    "id": "bridge_sp_wwtp_1978_1990",
                    "name": "Town of Jackson WWTP Lagoons (Pre-1990 Bridge)",
                    "permit_no": "WY0021458",
                    "track": "verified",
                    "species": "nh4_n",
                    "contaminants": ["ammonia", "nitrate"],
                    "start_year": 1978,
                    "end_year": 1990,
                    "handoff_load_g_n_day": sp_wwtp_1990_g_d,
                    "load_g_n_day_by_year": sp_wwtp_g_d_by_year,
                    "release_depth_m_bgs": 2.0,
                    "lagoon_cells_wgs84": [
                        {"cell": "Cell 1", "lon_min": -110.7826, "lon_max": -110.7800, "lat_min": 43.3983, "lat_max": 43.4002, "weight": 1.4},
                        {"cell": "Cell 2", "lon_min": -110.7800, "lon_max": -110.7778, "lat_min": 43.3982, "lat_max": 43.4004, "weight": 4.4},
                        {"cell": "Cell 3A/B", "lon_min": -110.7778, "lon_max": -110.7758, "lat_min": 43.3982, "lat_max": 43.4001, "weight": 2.8},
                        {"cell": "Cell 4", "lon_min": -110.7758, "lon_max": -110.7740, "lat_min": 43.3981, "lat_max": 43.3995, "weight": 0.7},
                        {"cell": "Cell 5", "lon_min": -110.7740, "lon_max": -110.7724, "lat_min": 43.3981, "lat_max": 43.3991, "weight": 0.3},
                    ],
                },
                "hwy89_septics": {
                    "id": "bridge_sp_hwy89_septics_1960_1990",
                    "name": "South Hwy 89 / Pub Place / Flat Creek Septics (Pre-1990 Bridge)",
                    "track": "estimated",
                    "species": "no3_n",
                    "contaminants": ["nitrate", "ammonia", "ecoli"],
                    "start_year": 1960,
                    "end_year": 1990,
                    "handoff_load_g_n_day": sp_septic_1990_g_d,
                    "load_g_n_day_by_year": sp_septic_g_d_by_year,
                    "release_depth_m_bgs": 1.2,
                    "subclusters": [
                        {"name": "pub_core", "center": [-110.7763, 43.4207], "radius_m": 160.0, "weight": 22.1},
                        {"name": "valley_view", "center": [-110.7765, 43.4252], "radius_m": 210.0, "weight": 31.5},
                        {"name": "o_bar_b", "center": [-110.7779, 43.4222], "radius_m": 180.0, "weight": 31.5},
                        {"name": "old_west", "center": [-110.7800, 43.4227], "radius_m": 160.0, "weight": 83.5},
                        {"name": "south_hwy89", "center": [-110.7783, 43.4162], "radius_m": 240.0, "weight": 12.7},
                        {"name": "gregory_ln", "center": [-110.7952, 43.4617], "radius_m": 220.0, "weight": 150.0},
                    ],
                },
            },
        },
        "fish_creek_pre1995": {
            "submodel_id": "gpu_fish_creek_n",
            "handoff_year": 1995,
            "subdomain_utm_bbox": [505500.0, 4810500.0, 517500.0, 4828500.0],
            "ambient_bg_no3_mgl": 0.14,
            "sources": {
                "livestock": {
                    "id": "bridge_fc_livestock_1915_1995",
                    "name": "Snake River Ranch / Lower Fish Creek Livestock (Pre-1995 Bridge)",
                    "track": "estimated",
                    "species": "no3_n",
                    "contaminants": ["nitrate", "ecoli"],
                    "start_year": 1915,
                    "end_year": 1995,
                    "f_leach": 0.045,
                    "applied_1995_lb_yr": 206000.0,
                    "handoff_load_g_n_day": fc_livestock_1995_g_d,
                    "load_g_n_day_by_year": fc_livestock_by_yr,
                    "seasonal_weights": {"1": 0.20, "2": 1.20, "3": 2.00, "4": 0.60},
                    "mf6_row_range": [150, 245],
                },
                "tvwsd_uic": {
                    "id": "bridge_fc_tvwsd_1969_1995",
                    "name": "TVWSD Class V UIC (WYS-039-042, Pre-1995 Bridge)",
                    "permit_no": "13-369",
                    "track": "verified",
                    "species": "no3_n",
                    "contaminants": ["nitrate", "ammonia", "ecoli"],
                    "start_year": 1969,
                    "end_year": 1995,
                    "center": [-110.8279, 43.5828],
                    "spread_m": 140.0,
                    "handoff_load_g_n_day": fc_tvwsd_1995_g_d,
                    "load_g_n_day_by_year": fc_tvwsd_by_yr,
                    "seasonal_weights": {"1": 1.25, "2": 0.65, "3": 1.00, "4": 1.10},
                },
                "apwsd_uic": {
                    "id": "bridge_fc_apwsd_1972_1995",
                    "name": "APWSD Class V UIC (WYS-039-040, Pre-1995 Bridge)",
                    "permit_no": "15-370",
                    "track": "verified",
                    "species": "no3_n",
                    "contaminants": ["nitrate", "ammonia", "ecoli"],
                    "start_year": 1972,
                    "end_year": 1995,
                    "center": [-110.83946, 43.52522],
                    "spread_m": 75.0,
                    "handoff_load_g_n_day": fc_apwsd_1995_g_d,
                    "load_g_n_day_by_year": fc_apwsd_by_yr,
                    "seasonal_weights": {"1": 1.15, "2": 0.80, "3": 1.15, "4": 0.90},
                },
                "west_bank_septics": {
                    "id": "bridge_fc_septics_1955_1995",
                    "name": "Wilson / West Bank Unsewered Septics (Pre-1995 Bridge)",
                    "track": "estimated",
                    "species": "no3_n",
                    "contaminants": ["nitrate", "ammonia", "ecoli"],
                    "start_year": 1955,
                    "end_year": 1995,
                    "applied_1995_lb_yr": 20000.0,
                    "f_deliv_mean": 0.68,
                    "f_deliv_seasonal": {"1": 0.82, "2": 0.54, "3": 0.54, "4": 0.82},
                    "handoff_load_g_n_day": fc_septic_1995_g_d,
                    "load_g_n_day_by_year": fc_septic_by_yr,
                },
                "teton_pines_golf": {
                    "id": "bridge_fc_teton_pines_1987_1995",
                    "name": "Teton Pines Golf Course (Pre-1995 Bridge)",
                    "track": "verified",
                    "species": "no3_n",
                    "contaminants": ["nitrate", "pesticides"],
                    "start_year": 1987,
                    "end_year": 1995,
                    "f_leach": 0.20,
                    "applied_1995_lb_yr": 9000.0,
                    "handoff_load_g_n_day": fc_tp_golf_1995_g_d,
                    "load_g_n_day_by_year": fc_tp_by_yr,
                    "seasonal_weights": {"1": 0.20, "2": 1.60, "3": 1.80, "4": 0.40},
                    "center": [-110.8465, 43.5240],
                    "coords": GOLF_COURSES[1]["coords"],
                },
                "west_bank_lawns": {
                    "id": "bridge_fc_lawns_1965_1995",
                    "name": "West Bank Residential Lawns & Parks (Pre-1995 Bridge)",
                    "track": "estimated",
                    "species": "no3_n",
                    "contaminants": ["nitrate", "pesticides"],
                    "start_year": 1965,
                    "end_year": 1995,
                    "f_leach": 0.12,
                    "applied_1995_lb_yr": 52000.0,
                    "handoff_load_g_n_day": fc_lawns_1995_g_d,
                    "load_g_n_day_by_year": fc_lawns_by_yr,
                    "seasonal_weights": {"1": 0.20, "2": 1.60, "3": 1.80, "4": 0.40},
                },
            },
        },
    }


def infer_uic_start_year(permit_no: str, low_label: str, pstat: str) -> tuple[int, str | None]:
    """Assign historically accurate start years for Class V UIC facilities."""
    if "teton village water" in low_label:
        return 1969, "TVWSD formed 1969 (WYS-039-042 / WDEQ 13-369); Teton Village opened 1965."
    if "aspens pines" in low_label or "teton pines injection" in low_label:
        return 1972, "APWSD Class V injection wellfield (WYS-039-040 / WDEQ 15-370); Aspens built 1971-1972."
    if "sporting club" in low_label:
        return 2007, "Snake River Sporting Club developed 2007."
    if "gros ventre campgr" in low_label:
        return 1965, "NPS Gros Ventre Campground wastewater system (built mid-1960s)."
    if "moose treatment plant" in low_label:
        return 1975, "NPS Grand Teton Moose Treatment Plant."

    # Check explicit legacy WQD/UIC 2-digit permit year (e.g., WQD 79-593R-, WQD 82-240, UIC 91-121)
    m = re.search(r"\b(?:WQD|UIC)\s+(7\d|8\d|9\d)-", permit_no.upper())
    if m:
        return 1900 + int(m.group(1)), None

    return (1990 if pstat == "Authorized" else 1992), None


def main() -> None:
    with open(HARVEST_JSON) as f:
        hv = json.load(f)
    with open(HIST_RESEARCH_JSON) as f:
        hist_research = json.load(f)

    # Load MF6 active L1 mask to test whether points fall on active aquifer grid
    g = np.load(GRID_NPZ)
    xc, yc = g["xc"], g["yc"]
    idom0 = g["idomain"][0]
    tr_wgs_utm = Transformer.from_crs("EPSG:4326", "EPSG:26912", always_xy=True)

    def is_mf6_active(lat: float, lon: float) -> bool:
        ux, uy = tr_wgs_utm.transform(lon, lat)
        c = int(round((ux - xc[0]) / (xc[1] - xc[0])))
        r = int(round((yc[0] - uy) / (yc[0] - yc[1])))
        if 0 <= r < idom0.shape[0] and 0 <= c < idom0.shape[1]:
            return bool(idom0[r, c] > 0)
        return False

    qa_log: dict[str, Any] = {
        "overrides_applied": [],
        "excluded_out_of_valley": [],
        "excluded_uic_subtypes": {},
        "uic_dedup_raw_to_clean": {},
        "pii_fields_stripped": sorted(FORBIDDEN_PII_KEYS),
        "pii_audit_passed": False,
        "timeline_span": "1915-2026 (112 years) + 2027-2036 A/B",
    }

    # -----------------------------------------------------------------------
    # 1. Build lookup tables for LUST coordinate backfill
    # -----------------------------------------------------------------------
    coord_lookup: dict[str, tuple[float, float, str]] = {}
    for r in hv["epa_ust_facilities"]:
        aid = canonical_alt_id(r.get("Facility_ID"))
        if aid and r.get("Latitude") and r.get("Longitude"):
            coord_lookup[aid] = (float(r["Latitude"]), float(r["Longitude"]), "epa_ust_facilities")
    for r in hv["wdeq_stp_gis"]:
        aid = canonical_alt_id(r.get("AltFacilit"))
        if aid and r.get("Latitude") and r.get("Longitude"):
            coord_lookup[aid] = (float(r["Latitude"]), float(r["Longitude"]), "wdeq_stp_gis")
    for r in hv["epa_lust_releases"]:
        aid = canonical_alt_id(r.get("Facility_ID"))
        if aid and aid not in coord_lookup and r.get("Latitude") and r.get("Longitude"):
            coord_lookup[aid] = (float(r["Latitude"]), float(r["Longitude"]), "epa_lust_releases")

    # -----------------------------------------------------------------------
    # 2. Reconcile & Deduplicate LUSTs (WDEQ in_project + resolved + EPA LUST)
    # -----------------------------------------------------------------------
    lust_by_id: dict[str, dict[str, Any]] = {}

    for r in hv["epa_lust_releases"]:
        aid = canonical_alt_id(r.get("Facility_ID")) or str(r.get("LUST_ID"))
        st = "Open" if str(r.get("Status", "")).lower() == "open" else "Resolved"
        lust_by_id[aid] = {
            "alt_id": aid,
            "name": sanitize_name(r.get("Name"), f"LUST Site {aid}"),
            "city": str(r.get("City") or "").strip(),
            "status": st,
            "date_resolved": None,
            "lat": float(r["Latitude"]) if r.get("Latitude") is not None else None,
            "lon": float(r["Longitude"]) if r.get("Longitude") is not None else None,
            "coord_source": "epa_lust_releases",
            "source_agency": "EPA/WDEQ STP",
            "modeled_in": "valley_rwpt",
        }

    for r in hv["wdeq_stp_spreadsheets"]["resolved"]:
        aid = canonical_alt_id(r.get("AltFacilityId"))
        rec = lust_by_id.get(aid, {
            "alt_id": aid,
            "name": sanitize_name(r.get("dbo_Facilities.Name"), f"LUST Site {aid}"),
            "city": str(r.get("City") or "").strip(),
            "source_agency": "WDEQ STP",
            "modeled_in": "valley_rwpt",
        })
        rec["name"] = sanitize_name(r.get("dbo_Facilities.Name") or rec.get("name"), f"LUST Site {aid}")
        rec["status"] = "Resolved"
        rec["date_resolved"] = str(r.get("DateResolved") or "").strip() or rec.get("date_resolved")
        if r.get("Latitude") is not None and r.get("Longitude") is not None:
            rec["lat"] = float(r["Latitude"])
            rec["lon"] = float(r["Longitude"])
            rec["coord_source"] = "wdeq_stp_resolved"
        elif aid in coord_lookup:
            rec["lat"], rec["lon"], rec["coord_source"] = coord_lookup[aid]
        lust_by_id[aid] = rec

    for r in hv["wdeq_stp_spreadsheets"]["in_project"]:
        aid = canonical_alt_id(r.get("AltFacilityId"))
        rec = lust_by_id.get(aid, {
            "alt_id": aid,
            "name": sanitize_name(r.get("dbo_Facilities.Name"), f"LUST Site {aid}"),
            "city": str(r.get("City") or "").strip(),
            "source_agency": "WDEQ STP",
            "modeled_in": "valley_rwpt",
        })
        rec["name"] = sanitize_name(r.get("dbo_Facilities.Name") or rec.get("name"), f"LUST Site {aid}")
        rec["status"] = "Open"
        rec["date_resolved"] = None
        if r.get("Latitude") is not None and r.get("Longitude") is not None:
            rec["lat"] = float(r["Latitude"])
            rec["lon"] = float(r["Longitude"])
            rec["coord_source"] = "wdeq_stp_in_project"
        elif aid in coord_lookup:
            rec["lat"], rec["lon"], rec["coord_source"] = coord_lookup[aid]
        lust_by_id[aid] = rec

    for aid, ov in LUST_OVERRIDES.items():
        if aid in lust_by_id:
            for k, v in ov.items():
                if k != "qa_note":
                    lust_by_id[aid][k] = v
            lust_by_id[aid]["coord_source"] = "section_2_3_override"
            qa_log["overrides_applied"].append({"id": aid, "name": ov["name"], "note": ov["qa_note"]})

    clean_lusts: list[dict[str, Any]] = []
    for aid, rec in sorted(lust_by_id.items()):
        lat, lon = rec.get("lat"), rec.get("lon")
        if not in_valley_bounds(lat, lon):
            qa_log["excluded_out_of_valley"].append({
                "source_type": "lust",
                "id": aid,
                "name": rec["name"],
                "lat": lat,
                "lon": lon,
            })
            continue
        res_yr = parse_year(rec.get("date_resolved"))
        res_yr_frac = parse_year_frac(rec.get("date_resolved"))
        # Historical 1982-1992 release start years; Teton Texaco = 1986; shut off at exact DateResolved
        if rec["status"] == "Open":
            if aid == "0-003436":
                start_yr = 1986
            elif aid in ("0-002019", "0-001453", "0-001061"):
                start_yr = 1988
            elif aid == "0-004164":
                start_yr = 2012
            else:
                start_yr = 1992
        else:
            start_yr = max(1982, (res_yr - 8) if res_yr else 1988)
        rec["start_year"] = start_yr
        rec["resolved_year"] = res_yr
        rec["resolved_year_frac"] = res_yr_frac
        rec["mf6_active"] = is_mf6_active(lat, lon)
        rec["contaminants"] = ["benzene"]
        rec["track"] = "verified"
        rec["source_type"] = "lust_open" if rec["status"] == "Open" else "lust_resolved"
        rec["category"] = rec["source_type"]
        clean_lusts.append(strip_pii_dict(rec))

    # -----------------------------------------------------------------------
    # 3. Clean & Deduplicate WDEQ Class V UICs (301 raw rows -> 36 clean)
    # -----------------------------------------------------------------------
    excluded_sub_counts = Counter()
    uic_groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    status_rank = {
        "Authorized": 5, "Pending": 4, "Expired": 3,
        "Deficient": 2, "Terminated": 1, "Withdrawn": 0, "Denied": 0,
    }

    for r in hv["wdeq_uic_class_v"]:
        fs = str(r.get("FederalSub") or "")
        m = re.search(r"\b(5[A-Z]\d?)\b", fs)
        subcode = m.group(1) if m else "OTHER"
        if subcode in ("5C2", "5C3", "5B4", "5B6", "5H1", "5H3"):
            excluded_sub_counts[subcode] += 1
            continue
        lat, lon = r.get("Latitude"), r.get("Longitude")
        if not in_valley_bounds(lat, lon):
            qa_log["excluded_out_of_valley"].append({
                "source_type": "uic", "id": r.get("PermitNumb"), "lat": lat, "lon": lon
            })
            continue
        fac = str(r.get("FacilityNa") or "").strip()
        comp = str(r.get("CompanyNam") or "").strip()
        norm_key = re.sub(r"[^a-z0-9]+", "", (fac + comp).lower())[:36]
        gkey = (norm_key, subcode)
        uic_groups.setdefault(gkey, []).append(r)

    clean_uics: list[dict[str, Any]] = []
    for gkey, rows in sorted(uic_groups.items()):
        rows_sorted = sorted(rows, key=lambda x: status_rank.get(str(x.get("PermitStat")), -1), reverse=True)
        best = rows_sorted[0]
        pstat = str(best.get("PermitStat") or "")
        if pstat in ("Withdrawn", "Denied"):
            continue
        fs = str(best.get("FederalSub") or "")
        m = re.search(r"\b(5[A-Z]\d?)\b", fs)
        subcode = m.group(1) if m else "5F"
        lat = float(np.mean([float(x["Latitude"]) for x in rows]))
        lon = float(np.mean([float(x["Longitude"]) for x in rows]))
        raw_label = f"{best.get('FacilityNa') or ''} — {best.get('CompanyNam') or ''}".strip(" —")
        low = raw_label.lower()
        name = sanitize_name(raw_label, f"Class V UIC {subcode}")

        if pstat == "Terminated" and ("airport" in low or "snake river mobile home" in low):
            continue

        modeled_in = "valley_rwpt"
        if "teton village water" in low or "aspens pines" in low or "teton pines injection" in low:
            modeled_in = "gpu_fish_creek_n"

        if subcode in ("5D", "5F"):
            contams = ["nitrate", "ammonia", "ecoli"]
            if any(k in low for k in (
                "wwtp", "treatment plant", "gros ventre campground", "evans mobile",
                "sporting club", "flat creek motel", "rv park", "teton village", "aspens pines",
            )):
                load_tier = "high"
            else:
                load_tier = "moderate"
        else:
            contams = ["benzene"]
            load_tier = "low"

        pno = str(best.get("PermitNumb") or "")
        start_yr, hist_note = infer_uic_start_year(pno, low, pstat)
        uic_rec: dict[str, Any] = {
            "id": f"uic_{pno or gkey[0]}",
            "permit_no": pno,
            "name": name,
            "subtype": subcode,
            "status": pstat,
            "n_wells_merged": len(rows),
            "lat": round(lat, 6),
            "lon": round(lon, 6),
            "mf6_active": is_mf6_active(lat, lon),
            "contaminants": contams,
            "load_tier": load_tier,
            "start_year": start_yr,
            "end_year": 2036 if pstat in ("Authorized", "Expired", "Pending") else 2012,
            "modeled_in": modeled_in,
            "source_agency": "WDEQ Class V UIC",
            "track": "verified",
            "source_type": f"uic_{subcode.lower()}",
            "category": "uic",
        }
        if hist_note:
            uic_rec["notes"] = hist_note
        clean_uics.append(uic_rec)

    qa_log["excluded_uic_subtypes"] = dict(excluded_sub_counts)
    qa_log["uic_dedup_raw_to_clean"] = {
        "raw_rows": len(hv["wdeq_uic_class_v"]),
        "clean_facilities": len(clean_uics),
    }

    # -----------------------------------------------------------------------
    # 4. Clean WDEQ VRP Sites (7 rows)
    # -----------------------------------------------------------------------
    clean_vrps: list[dict[str, Any]] = []
    for r in hv["wdeq_vrp_sites"]:
        lat, lon = float(r["POINT_Y"]), float(r["POINT_X"])
        if not in_valley_bounds(lat, lon):
            continue
        contam_txt = str(r.get("CONTAMINAN") or "").lower()
        contams: list[str] = []
        if "pesticid" in contam_txt:
            contams.append("pesticides")
        if "petroleum" in contam_txt or "oil" in contam_txt:
            contams.append("benzene")
        if not contams:
            contams = ["solvents_other"]
        accep_yr = int(r.get("ACCEP_YR") or 2005)
        cl_yr = int(r.get("VRP_CL_YR") or 0)
        status = str(r.get("STATUS") or "Open")
        clean_vrps.append({
            "id": f"vrp_{r.get('VRP_Number')}",
            "vrp_number": str(r.get("VRP_Number")),
            "name": sanitize_name(r.get("Site_Name"), f"VRP {r.get('VRP_Number')}"),
            "status": status,
            "contaminant_text": str(r.get("CONTAMINAN") or ""),
            "contaminants": contams,
            "start_year": max(1985, accep_yr - 4),
            "closed_year": cl_yr if cl_yr > 0 else None,
            "lat": round(lat, 6),
            "lon": round(lon, 6),
            "mf6_active": is_mf6_active(lat, lon),
            "modeled_in": "valley_rwpt",
            "source_agency": "WDEQ VRP",
            "track": "verified",
            "source_type": "vrp_site",
            "category": "vrp",
        })

    # -----------------------------------------------------------------------
    # 5. Clean WYPDES Outfalls (exact historical start years!)
    # -----------------------------------------------------------------------
    wypdes_start_years = {
        "WY0000019": (1958, "USFWS Jackson National Fish Hatchery established 1958."),
        "WY0021458": (1978, "South Park aerated lagoons built ~1978, replacing pre-1978 downtown Flat Creek sewer outfall."),
        "WY0049484": (1990, None),
        "WY0052094": (2004, "3 Creek Ranch development opened 2004."),
        "WY0095320": (2005, "Snake River Mobile Home Park MBR system."),
        "WY0096440": (2020, "Astoria Hot Springs Park opened 2020."),
    }

    wypdes_by_permit: dict[str, list[dict[str, Any]]] = {}
    for r in hv["wdeq_wypdes_outfalls"]:
        pno = str(r.get("WYPermitNu") or "").strip()
        if pno in WYPDES_EXCLUDED_PERMITS:
            qa_log["overrides_applied"].append({
                "id": pno, "name": r.get("FacilityNa"), "note": WYPDES_EXCLUDED_PERMITS[pno]
            })
            qa_log["excluded_out_of_valley"].append({
                "source_type": "wypdes", "id": pno, "name": r.get("FacilityNa")
            })
            continue
        wypdes_by_permit.setdefault(pno, []).append(r)

    clean_wypdes: list[dict[str, Any]] = []
    for pno, rows in sorted(wypdes_by_permit.items()):
        r0 = rows[0]
        lat = float(np.mean([float(x["Latitude_O"]) for x in rows]))
        lon = float(np.mean([float(x["Longitude_"]) for x in rows]))
        if not in_valley_bounds(lat, lon):
            continue
        ptype = str(r0.get("PermitType") or "")
        modeled_in = "gpu_south_park_n" if pno == "WY0021458" else "valley_rwpt"
        if pno in ("WY0021458", "WY0095320"):
            contams = ["nitrate", "ammonia"]
        elif pno == "WY0000019":
            contams = ["nitrate"]
        else:
            contams = ["thermal_industrial"]
        start_yr, hist_note = wypdes_start_years.get(pno, (1990, None))
        wy_rec: dict[str, Any] = {
            "id": f"wypdes_{pno}",
            "permit_no": pno,
            "name": sanitize_name(r0.get("FacilityNa"), f"WYPDES {pno}"),
            "permit_type": ptype,
            "receiving_water": str(r0.get("ReceivingW") or ""),
            "status": str(r0.get("PermitStat") or "In Effect"),
            "n_outfalls": len(rows),
            "lat": round(lat, 6),
            "lon": round(lon, 6),
            "mf6_active": is_mf6_active(lat, lon),
            "contaminants": contams,
            "start_year": start_yr,
            "modeled_in": modeled_in,
            "source_agency": "WDEQ WYPDES",
            "track": "verified",
            "source_type": "wypdes_outfall",
            "category": "wwtp" if pno == "WY0021458" else "wypdes",
        }
        if hist_note:
            wy_rec["notes"] = hist_note
        clean_wypdes.append(wy_rec)

    # -----------------------------------------------------------------------
    # 6. Clean EPA UST Facilities (for Estimated benzene screening track)
    # -----------------------------------------------------------------------
    lust_ids_set = {x["alt_id"] for x in clean_lusts}
    clean_usts: list[dict[str, Any]] = []
    for r in hv["epa_ust_facilities"]:
        aid = canonical_alt_id(r.get("Facility_ID"))
        lat, lon = r.get("Latitude"), r.get("Longitude")
        if not in_valley_bounds(lat, lon):
            continue
        open_u = int(r.get("Open_USTs") or 0)
        closed_u = int(r.get("Closed_USTs") or 0)
        if open_u == 0 and closed_u == 0:
            continue
        clean_usts.append({
            "id": f"ust_{aid}",
            "alt_id": aid,
            "name": sanitize_name(r.get("Name"), f"UST Facility {aid}"),
            "open_usts": open_u,
            "closed_usts": closed_u,
            "has_lust_record": aid in lust_ids_set,
            "status": str(r.get("Facility_Status") or ""),
            "start_year": 1988,
            "lat": round(float(lat), 6),
            "lon": round(float(lon), 6),
            "mf6_active": is_mf6_active(float(lat), float(lon)),
            "contaminants": ["benzene"],
            "track": "estimated",
            "source_type": "ust_facility",
            "category": "ust",
        })

    # -----------------------------------------------------------------------
    # 7. Sub-model & Historic Verified Anchors (+ toj_pre1978_sewer!)
    # -----------------------------------------------------------------------
    with open(ECOLI_STORY_JSON) as f:
        ecoli_story = json.load(f)
    wc = ecoli_story.get("wellfield_center", [-110.7449, 43.4815])
    wc_lon, wc_lat = (
        (float(wc[0]), float(wc[1])) if isinstance(wc, (list, tuple)) else (float(wc["lon"]), float(wc["lat"]))
    )

    verified_anchors: list[dict[str, Any]] = [
        {
            "id": "jac_afff_pfas",
            "name": "Jackson Hole Airport (JAC) AFFF PFAS Source",
            "status": "Remediated (Oct 2023 AFFF Elimination)",
            "lat": 43.6039,
            "lon": -110.7376,
            "mf6_active": True,
            "contaminants": ["pfas"],
            "start_year": 1979,
            "end_year": 2023.75,
            "date_resolved": "2023-10-01",
            "active_years": "1979 – Oct 2023",
            "modeled_in": "gpu_pfas_3d",
            "source_agency": "JAC / WDEQ / EPA",
            "track": "verified",
            "source_type": "pfas_afff_source",
            "category": "pfas",
            "notes": "FAA Part 139 AFFF PFAS releases began 1979 (strictly zero 1915-1978); eliminated October 2023 (2023.75).",
        },
        {
            "id": "toj_wellfield_ecoli_2026",
            "name": "Town of Jackson Wellfield (PWSID WY5600213 E. coli Boil Advisory)",
            "status": "Sep 2026 RTCR Event",
            "lat": wc_lat,
            "lon": wc_lon,
            "mf6_active": True,
            "contaminants": ["ecoli"],
            "start_year": 2026,
            "modeled_in": "valley_rwpt",
            "source_agency": "Town of Jackson / EPA R8",
            "track": "verified",
            "source_type": "ecoli_advisory_wellfield",
            "category": "wypdes",
        },
        {
            "id": "toj_pre1978_sewer",
            "name": "Town of Jackson Pre-1978 Municipal Sewer / Flat Creek Outfall",
            "status": "Resolved",
            "lat": 43.4715,
            "lon": -110.7795,
            "mf6_active": is_mf6_active(43.4715, -110.7795),
            "contaminants": ["nitrate", "ammonia", "ecoli"],
            "start_year": 1919,
            "closed_year": 1978,
            "end_year": 1978,
            "date_resolved": "1978-01-01",
            "receiving_water": "Flat Creek (pre-1978 downtown outfall)",
            "modeled_in": "valley_rwpt",
            "source_agency": "EPA 1977 EIS / Town of Jackson",
            "track": "verified",
            "source_type": "wwtp",
            "category": "wwtp",
            "notes": (
                "Documented in 1977 EPA EIS: early downtown Jackson municipal sewer lines (1919) "
                "discharged primary/raw wastewater to Flat Creek until shut off in 1978 when South Park "
                "WWTP aerated lagoons (WY0021458) came online."
            ),
        },
    ]

    # -----------------------------------------------------------------------
    # 8. WSEO Wells Growth & Sewered-Mask Filtering (1915-2026, 112 years!)
    # -----------------------------------------------------------------------
    sewer_polys = {k: Polygon(v["coords"]) for k, v in SEWERED_POLYGONS.items()}
    with open(WELLS_GEOJSON) as f:
        wells_gj = json.load(f)

    total_wells_by_year = {str(y): 0 for y in range(1915, 2027)}
    dom_wells_by_year = {str(y): 0 for y in range(1915, 2027)}
    unsewered_dom_by_year = {str(y): 0 for y in range(1915, 2027)}
    unsewered_dom_wells: list[dict[str, Any]] = []
    sewered_dom_counts = Counter()

    for ft in wells_gj["features"]:
        props = ft["properties"]
        lon, lat = ft["geometry"]["coordinates"][:2]
        yr = parse_year(props.get("priority_date"), 2000) or 2000
        for y in range(max(1915, yr), 2027):
            total_wells_by_year[str(y)] += 1

        uses = str(props.get("uses") or "").upper()
        if "DOM" not in uses:
            continue
        if not in_valley_bounds(lat, lon):
            continue
        for y in range(max(1915, yr), 2027):
            dom_wells_by_year[str(y)] += 1

        pt = Point(lon, lat)
        sewer_zone = None
        sewer_eff_yr = None
        for sk, spoly in sewer_polys.items():
            if spoly.contains(pt):
                sewer_zone = sk
                sewer_eff_yr = SEWERED_POLYGONS[sk]["effective_year"]
                break

        # If well was drilled AFTER or AT the sewer district's effective year, it was always sewered
        if sewer_zone and yr >= sewer_eff_yr:
            sewered_dom_counts[f"{sewer_zone}_always_sewered"] += 1
            continue

        # Otherwise active as unsewered septic from yr until sewer_cutoff_year (or permanently if None)
        cutoff = sewer_eff_yr if sewer_zone else None
        unsewered_dom_wells.append({
            "lon": round(float(lon), 6),
            "lat": round(float(lat), 6),
            "year": yr,
            "depth_ft": float(props.get("total_depth_ft") or 80.0),
            "sewer_cutoff_year": cutoff,
            "sewer_zone": sewer_zone,
        })
        if sewer_zone:
            sewered_dom_counts[f"{sewer_zone}_pre_cutoff"] += 1

        y_end_active = min(2027, cutoff) if cutoff is not None else 2027
        for y in range(max(1915, yr), y_end_active):
            unsewered_dom_by_year[str(y)] += 1

    # Build historical schedules, settlements, landscape sources, and pre-submodel bridges
    census_block = build_census_and_deficit(dom_wells_by_year)
    historic_settlements = build_historic_unrecorded_settlements(is_mf6_active)
    historic_landscape_sources = build_historic_landscape_sources(is_mf6_active)
    early_fuel_era = build_early_fuel_era(is_mf6_active)
    pesticides_schedule = build_pesticides_schedule()
    ranching_schedule = build_ranching_irrigation_schedule()
    bridge_sources = build_pre_submodel_bridge_sources()

    # -----------------------------------------------------------------------
    # 9. Build data/verified_sources.geojson (126 features, ZERO PII!)
    # -----------------------------------------------------------------------
    features: list[dict[str, Any]] = []

    def add_point_feature(rec: dict[str, Any]) -> None:
        props = strip_pii_dict({k: v for k, v in rec.items() if k not in ("lat", "lon", "coords")})
        assert props.get("category") in VALID_UI_CATEGORIES, (
            f"Invalid category {props.get('category')!r} on feature {props.get('id') or props.get('alt_id')}"
        )
        features.append({
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [rec["lon"], rec["lat"]]},
            "properties": props,
        })

    for rec in verified_anchors:
        add_point_feature(rec)
    for rec in clean_lusts:
        add_point_feature(rec)
    for rec in clean_uics:
        add_point_feature(rec)
    for rec in clean_vrps:
        add_point_feature(rec)
    for rec in clean_wypdes:
        add_point_feature(rec)

    for gc in GOLF_COURSES:
        features.append({
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": gc["center"]},
            "properties": {
                "id": gc["id"],
                "name": gc["name"],
                "opened_year": gc["opened_year"],
                "start_year": gc["start_year"],
                "acres_irrigated": gc["acres_irrigated"],
                "contaminants": ["nitrate", "pesticides"],
                "nitrate_modeled_in": gc["nitrate_modeled_in"],
                "pesticides_modeled_in": gc["pesticides_modeled_in"],
                "source_agency": "Teton County / USGS SIR 2013-5117",
                "track": "verified",
                "source_type": "golf_course",
                "category": "golf",
                "status": "Active",
            },
        })

    for rec in clean_usts:
        if rec["open_usts"] > 0 and not rec["has_lust_record"]:
            add_point_feature(rec)

    n_verified = sum(1 for ft in features if ft["properties"].get("track") == "verified")
    n_estimated = sum(1 for ft in features if ft["properties"].get("track") == "estimated")
    assert len(features) == 126, f"Expected 126 features in verified_sources.geojson, got {len(features)}"
    assert n_verified == 109 and n_estimated == 17, f"Expected 109 verified + 17 estimated, got {n_verified} + {n_estimated}"

    geojson = {
        "type": "FeatureCollection",
        "metadata": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "timeline_span": "1915-2026 (112 years) + 2027-2036 A/B",
            "description": "Cleaned & deduplicated Jackson Hole valley contaminant sources with 1915-2026 historical dates (Zero Personal PII).",
            "counts": {
                "verified_anchors": len(verified_anchors),
                "lust_open_in_valley": sum(1 for x in clean_lusts if x["status"] == "Open"),
                "lust_resolved_in_valley": sum(1 for x in clean_lusts if x["status"] == "Resolved"),
                "uic_clean_facilities": len(clean_uics),
                "vrp_sites": len(clean_vrps),
                "wypdes_facilities": len(clean_wypdes),
                "golf_courses": len(GOLF_COURSES),
                "ust_open_screening_non_lust": sum(1 for x in clean_usts if x["open_usts"] > 0 and not x["has_lust_record"]),
                "verified_track_features": n_verified,
                "estimated_track_features": n_estimated,
                "total_features": len(features),
            },
        },
        "features": features,
    }

    # -----------------------------------------------------------------------
    # 10. Strict Zero-PII Audit on serialized verified_sources.geojson!
    # -----------------------------------------------------------------------
    raw_txt = json.dumps(geojson)
    low_txt = raw_txt.lower()
    forbidden_substrings = [
        "betty parks", "james brown", "frederick w", "liesinger", "fleming residence",
        "petersen", "randy foster", "millward", "earl downs", "gwen hansen", "ian schroth",
        "\"owner\"", "\"owner_name\"", "\"applicant\"", "\"first_name\"", "\"last_name\"",
        "\"vol_email\"", "\"dbo_owners.name\"", "\"volunteer\"", "\"consultant\"",
        "\"mail_add\"", "\"cons_ph\"", "\"con_contac\"", "\"vol_ph\"",
    ]
    for bad in forbidden_substrings:
        assert bad not in low_txt, f"PII AUDIT FAILED: found forbidden token {bad!r} in verified_sources.geojson!"
    res_match = re.search(r"\b[a-z][a-z'\-]+\s+residence\b", low_txt)
    assert not res_match, f"PII AUDIT FAILED: found residential surname pattern {res_match.group(0)!r}!"
    for idx, ft in enumerate(features):
        nm_low = str(ft["properties"].get("name") or "").lower()
        if re.search(r"\b[a-z][a-z'\-]+\s+home\b", nm_low) and not re.search(
            r"\b(mobile|motor|nursing|group|foster|funeral|retirement|manufactured|country)\s+home\b|\bhome\s+(depot|park|ranch|owners|hoa)\b",
            nm_low,
        ):
            raise AssertionError(f"PII AUDIT FAILED: found personal home name {nm_low!r} in feature #{idx}!")
    qa_log["pii_audit_passed"] = True

    OUT_GEOJSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_GEOJSON, "w") as f:
        json.dump(geojson, f, separators=(",", ":"))

    # -----------------------------------------------------------------------
    # 11. Write /hd2/cache/powjh-water-map/valley1915/sources_catalog_1915.json
    # -----------------------------------------------------------------------
    # Verify exact zero-cliff continuity on bridge sources & strict zero rules
    assert all(pesticides_schedule["ag_mosquito_normalized_to_1968_peak"][str(y)] == 0.0 for y in range(1915, 1946))
    assert abs(
        pesticides_schedule["ag_mosquito_normalized_to_1968_peak"]["1972"]
        / pesticides_schedule["ag_mosquito_normalized_to_1968_peak"]["1971"]
        - 0.5
    ) < 1e-6
    assert len(total_wells_by_year) == 112
    assert total_wells_by_year["1949"] == 32
    assert total_wells_by_year["1959"] == 64
    assert total_wells_by_year["1979"] == 953
    assert total_wells_by_year["2026"] == 5847

    catalog = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "timeline_span": "1915-2026 (112 years) + 2027-2036 A/B",
        "start_year": 1915,
        "end_year": 2026,
        "projection_end_year": 2036,
        "sewered_polygons": SEWERED_POLYGONS,
        "golf_courses": GOLF_COURSES,
        "lusts": clean_lusts,
        "uics": clean_uics,
        "vrps": clean_vrps,
        "wypdes": clean_wypdes,
        "usts": clean_usts,
        "anchors": verified_anchors,
        "historic_unrecorded_settlements": historic_settlements,
        "historic_landscape_sources": historic_landscape_sources,
        "early_fuel_era": early_fuel_era,
        "pesticides_historical_schedule": pesticides_schedule,
        "ranching_irrigation_schedule": ranching_schedule,
        "bridge_sources": bridge_sources,
        "census_teton_county": census_block,
        "unsewered_dom_wells": unsewered_dom_wells,
        "wseo_total_wells_by_year": total_wells_by_year,
        "wseo_dom_wells_by_year": dom_wells_by_year,
        "wseo_unsewered_dom_by_year": unsewered_dom_by_year,
        "sewered_dom_counts": dict(sewered_dom_counts),
        "key_historical_milestones": hist_research.get("key_historical_milestones", []),
        "harvest_qa": qa_log,
    }
    OUT_CATALOG.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CATALOG, "w") as f:
        json.dump(catalog, f)

    print("=== build_valley1915_sources.py COMPLETE ===")
    print(f"  verified_sources.geojson: {OUT_GEOJSON.stat().st_size:,} B | {len(features)} features ({n_verified} verified + {n_estimated} estimated) | PII audit PASSED")
    print(f"  sources_catalog_1915.json: {OUT_CATALOG.stat().st_size:,} B | 112 years (1915..2026)")
    print(f"  WSEO total wells: 1915={total_wells_by_year['1915']}, 1918={total_wells_by_year['1918']}, 1949={total_wells_by_year['1949']}, 1959={total_wells_by_year['1959']}, 1979={total_wells_by_year['1979']}, 2026={total_wells_by_year['2026']}")
    print(f"  LUSTs in valley: {geojson['metadata']['counts']['lust_open_in_valley']} Open, {geojson['metadata']['counts']['lust_resolved_in_valley']} Resolved")
    print(f"  UICs cleaned: {len(hv['wdeq_uic_class_v'])} raw -> {len(clean_uics)} unique facilities (excluded: {dict(excluded_sub_counts)})")
    print(f"  VRPs: {len(clean_vrps)} | WYPDES: {len(clean_wypdes)} | Golf courses: {len(GOLF_COURSES)} | Anchors: {len(verified_anchors)}")
    print(f"  Unsewered DOM wells (incl. pre-sewer cutoff): {len(unsewered_dom_wells)} | active 1996={unsewered_dom_by_year['1996']} | active 2026={unsewered_dom_by_year['2026']}")
    print(f"  Bridge 1990 South Park (g N/d): WWTP={bridge_sources['south_park_pre1990']['sources']['wwtp_lagoons']['handoff_load_g_n_day']}, Hwy89 Septics={bridge_sources['south_park_pre1990']['sources']['hwy89_septics']['handoff_load_g_n_day']}")
    fc_s = bridge_sources["fish_creek_pre1995"]["sources"]
    print(
        "  Bridge 1995 Fish Creek (g N/d): "
        f"TVWSD={fc_s['tvwsd_uic']['handoff_load_g_n_day']}, "
        f"APWSD={fc_s['apwsd_uic']['handoff_load_g_n_day']}, "
        f"Septics={fc_s['west_bank_septics']['handoff_load_g_n_day']}, "
        f"TetonPines={fc_s['teton_pines_golf']['handoff_load_g_n_day']}, "
        f"Lawns={fc_s['west_bank_lawns']['handoff_load_g_n_day']}, "
        f"Livestock={fc_s['livestock']['handoff_load_g_n_day']}"
    )


if __name__ == "__main__":
    main()
