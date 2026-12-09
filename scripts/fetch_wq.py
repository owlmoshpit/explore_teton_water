#!/usr/bin/env python3
"""Fetch and normalize water quality, impaired stream, and live USGS data
for the Jackson Hole / Teton County study area.

Outputs:
  - /srv/work/powjh-water-map/data/wq_stations.geojson
  - /srv/work/powjh-water-map/data/wq_timeseries.json
  - /srv/work/powjh-water-map/data/impaired_streams.geojson
  - /srv/work/powjh-water-map/data/usgs_live_snapshot.json

Raw WQP downloads are cached in /hd2/cache/powjh-water-map/wq/.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import io
import json
import math
import os
import statistics
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

# Study BBOX (WGS84): Jackson, Wilson, Fall Creek, Fish Creek, Flat Creek, Teton Pass, Hoback
BBOX = (-111.06, 43.25, -110.50, 43.68)  # min_lon, min_lat, max_lon, max_lat
BBOX_STR = f"{BBOX[0]},{BBOX[1]},{BBOX[2]},{BBOX[3]}"

PROJECT_ROOT = Path("/srv/work/powjh-water-map")
DATA_DIR = PROJECT_ROOT / "data"
CACHE_DIR = Path("/hd2/cache/powjh-water-map/wq")

USER_AGENT = "powjh-water-map/1.0 (https://github.com/powjh-water-map)"

# WQP characteristic types to fetch (includes Minor Non-metals so Arsenic is captured!)
WQP_CHAR_TYPES = [
    ("microbiological", "Microbiological"),
    ("nutrient", "Nutrient"),
    ("physical", "Physical"),
    ("inorganics_major_nonmetals", "Inorganics, Major, Non-metals"),
    ("inorganics_minor_metals", "Inorganics, Minor, Metals"),
    ("inorganics_minor_nonmetals", "Inorganics, Minor, Non-metals"),
]

# Normalized parameter definitions
PARAMETERS: dict[str, dict[str, str]] = {
    "ecoli": {
        "label": "E. coli",
        "unit": "CFU/100mL",
        "reference_note": "WY primary contact recreation criterion: 126 CFU/100mL (geomean); single-sample advisory reference",
    },
    "nitrate_n": {
        "label": "Nitrate / Nitrate+Nitrite (as N)",
        "unit": "mg/L as N",
        "reference_note": "EPA drinking water MCL: 10 mg/L as N; elevated groundwater/surface indicator > 2 mg/L as N",
    },
    "orthophosphate": {
        "label": "Orthophosphate (as P)",
        "unit": "mg/L as P",
        "reference_note": "Bioavailable dissolved phosphorus; elevated levels promote algal growth",
    },
    "total_p": {
        "label": "Total Phosphorus",
        "unit": "mg/L",
        "reference_note": "Total phosphorus concentration (nutrient enrichment indicator)",
    },
    "ammonia": {
        "label": "Ammonia (as N)",
        "unit": "mg/L as N",
        "reference_note": "Ammonia/ammonium nitrogen; aquatic life toxicity varies with pH and temperature",
    },
    "do": {
        "label": "Dissolved Oxygen",
        "unit": "mg/L",
        "reference_note": "WY coldwater aquatic life early-life criterion >= 8.0 mg/L (adult >= 4.0-5.0 mg/L)",
    },
    "ph": {
        "label": "pH",
        "unit": "std units",
        "reference_note": "WY surface water standard: 6.5-9.0 std units",
    },
    "spec_cond": {
        "label": "Specific Conductance",
        "unit": "uS/cm",
        "reference_note": "Specific conductance at 25 C (total dissolved ions indicator)",
    },
    "temp_c": {
        "label": "Water Temperature",
        "unit": "°C",
        "reference_note": "WY coldwater fishery maximum criterion: 20 °C",
    },
    "chloride": {
        "label": "Chloride",
        "unit": "mg/L",
        "reference_note": "EPA secondary drinking water standard: 250 mg/L; road salt / septic indicator",
    },
    "sulfate": {
        "label": "Sulfate",
        "unit": "mg/L",
        "reference_note": "EPA secondary drinking water standard: 250 mg/L",
    },
    "fluoride": {
        "label": "Fluoride",
        "unit": "mg/L",
        "reference_note": "EPA drinking water MCL: 4.0 mg/L; secondary standard: 2.0 mg/L",
    },
    "arsenic": {
        "label": "Arsenic",
        "unit": "ug/L",
        "reference_note": "EPA drinking water MCL: 10 ug/L (0.010 mg/L)",
    },
    "turbidity": {
        "label": "Turbidity",
        "unit": "NTU/FNU",
        "reference_note": "Nephelometric water clarity (NTU/FNU/NTRU)",
    },
}

# Molecular weight conversion factors
NO3_TO_N = 14.0067 / 62.0049  # 0.225897
PO4_TO_P = 30.97376 / 94.9714  # 0.326138
NH4_TO_N = 14.0067 / 18.03846  # 0.776491
NH3_TO_N = 14.0067 / 17.03052  # 0.822447

USGS_PARAM_META: dict[str, tuple[str, str, int]] = {
    "00060": ("Discharge", "cfs", 1),
    "00065": ("Gage height", "ft", 2),
    "00010": ("Water temperature", "°C", 3),
    "00300": ("Dissolved oxygen", "mg/L", 4),
    "00400": ("pH", "std units", 5),
    "00095": ("Specific conductance", "uS/cm", 6),
    "63680": ("Turbidity", "FNU", 7),
    "72019": ("Depth to water level", "ft", 8),
    "63160": ("Stream water elevation (NAVD88)", "ft", 9),
    "62611": ("Groundwater elevation (NAVD88)", "ft", 10),
}

ATTAINS_CAUSE_FIELDS = [
    "algal_growth",
    "ammonia",
    "biotoxins",
    "cause_unknown",
    "cause_unknown_fish_kills",
    "cause_unknown_impaired_biota",
    "chlorine",
    "dioxins",
    "fish_consumption_advisory",
    "flow_alterations",
    "habitat_alterations",
    "hydrologic_alteration",
    "mercury",
    "metals_other_than_mercury",
    "noxious_aquatic_plants",
    "nuisance_exotic_species",
    "nuisance_native_species",
    "nutrients",
    "oil_and_grease",
    "oxygen_depletion",
    "other_cause",
    "pathogens",
    "pesticides",
    "pfas",
    "ph_acidity_caustic_conditions",
    "polychlorinated_biphenyls_pcbs",
    "radiation",
    "solids_chlorides_sulfates",
    "sediment",
    "taste_color_and_odor",
    "temperature",
    "total_toxics",
    "toxic_inorganics",
    "toxic_organics",
    "trash",
    "turbidity",
]


def http_get_bytes(url: str, timeout: int = 120, retries: int = 4) -> bytes:
    """Fetch raw bytes with retry + exponential backoff."""
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as e:
            last_err = e
            if e.code in (429, 500, 502, 503, 504) and attempt < retries:
                wait = 2 ** attempt
                print(f"  HTTP {e.code} on attempt {attempt}/{retries}, retrying in {wait}s...", file=sys.stderr)
                time.sleep(wait)
                continue
            raise
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            last_err = e
            if attempt < retries:
                wait = 2 ** attempt
                print(f"  Network error ({e}) on attempt {attempt}/{retries}, retrying in {wait}s...", file=sys.stderr)
                time.sleep(wait)
                continue
            raise
    raise RuntimeError(f"Failed to fetch {url}: {last_err}")


def fetch_cached(url: str, cache_path: Path, refresh: bool = False, timeout: int = 180) -> Path:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if not refresh and cache_path.exists() and cache_path.stat().st_size > 0:
        print(f"  [cache] {cache_path.name} ({cache_path.stat().st_size:,} bytes)")
        return cache_path
    print(f"  [fetch] {url}")
    data = http_get_bytes(url, timeout=timeout)
    tmp_path = cache_path.with_suffix(cache_path.suffix + ".tmp")
    tmp_path.write_bytes(data)
    tmp_path.replace(cache_path)
    print(f"  [saved] {cache_path.name} ({len(data):,} bytes)")
    return cache_path


def round_coords(obj: Any, digits: int = 5) -> Any:
    if isinstance(obj, list):
        if obj and isinstance(obj[0], (int, float)):
            return [round(float(x), digits) for x in obj[:2]]
        return [round_coords(item, digits) for item in obj]
    return obj


def haversine_miles(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    r_miles = 3958.7613
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2.0) ** 2
    return 2.0 * r_miles * math.asin(min(1.0, math.sqrt(a)))


def geom_length_miles(geom: dict[str, Any] | None) -> float:
    if not geom:
        return 0.0
    gtype = geom.get("type")
    coords = geom.get("coordinates") or []
    lines = [coords] if gtype == "LineString" else (coords if gtype == "MultiLineString" else [])
    total = 0.0
    for line in lines:
        for i in range(len(line) - 1):
            total += haversine_miles(line[i][0], line[i][1], line[i + 1][0], line[i + 1][1])
    return total


def point_to_segment_meters(
    px: float, py: float, x1: float, y1: float, x2: float, y2: float, cos_lat: float
) -> float:
    """Approximate planar distance in meters from point (px, py) to segment (x1, y1)-(x2, y2)."""
    m_per_deg_lat = 111132.92
    m_per_deg_lon = 111319.49 * cos_lat
    ax = (x1 - px) * m_per_deg_lon
    ay = (y1 - py) * m_per_deg_lat
    bx = (x2 - px) * m_per_deg_lon
    by = (y2 - py) * m_per_deg_lat
    dx = bx - ax
    dy = by - ay
    seg_len_sq = dx * dx + dy * dy
    if seg_len_sq == 0.0:
        return math.hypot(ax, ay)
    t = max(0.0, min(1.0, -(ax * dx + ay * dy) / seg_len_sq))
    cx = ax + t * dx
    cy = ay + t * dy
    return math.hypot(cx, cy)


def extract_impaired_segments(impaired_geojson: dict[str, Any]) -> list[tuple[float, float, float, float]]:
    segs: list[tuple[float, float, float, float]] = []
    for feat in impaired_geojson.get("features", []):
        if not feat.get("properties", {}).get("is_impaired"):
            continue
        geom = feat.get("geometry") or {}
        gtype = geom.get("type")
        coords = geom.get("coordinates") or []
        lines = [coords] if gtype == "LineString" else (coords if gtype == "MultiLineString" else [])
        for line in lines:
            for i in range(len(line) - 1):
                segs.append((line[i][0], line[i][1], line[i + 1][0], line[i + 1][1]))
    return segs


def min_dist_to_segments_m(
    lon: float, lat: float, segments: list[tuple[float, float, float, float]]
) -> float:
    if not segments:
        return float("inf")
    cos_lat = math.cos(math.radians(lat))
    best = float("inf")
    for x1, y1, x2, y2 in segments:
        # Fast bounding-box reject (~0.02 deg ~ 1.6-2.2 km)
        if lon < min(x1, x2) - 0.02 or lon > max(x1, x2) + 0.02:
            continue
        if lat < min(y1, y2) - 0.02 or lat > max(y1, y2) + 0.02:
            continue
        d = point_to_segment_meters(lon, lat, x1, y1, x2, y2, cos_lat)
        if d < best:
            best = d
    return best


def fetch_impaired_streams() -> dict[str, Any]:
    """Fetch EPA ATTAINS impaired / assessed streams in the study bbox."""
    print("[1/3] Fetching EPA ATTAINS streams...")
    params = urllib.parse.urlencode(
        {
            "geometry": BBOX_STR,
            "geometryType": "esriGeometryEnvelope",
            "inSR": "4326",
            "spatialRel": "esriSpatialRelIntersects",
            "outFields": "*",
            "outSR": "4326",
            "f": "geojson",
        }
    )
    url = f"https://gispub.epa.gov/arcgis/rest/services/OW/ATTAINS_Assessment/MapServer/1/query?{params}"
    raw = json.loads(http_get_bytes(url, timeout=90).decode("utf-8"))

    out_features = []
    for feat in raw.get("features", []):
        props = feat.get("properties") or {}
        geom = feat.get("geometry")
        if not geom:
            continue
        cleaned_geom = {
            "type": geom["type"],
            "coordinates": round_coords(geom.get("coordinates"), 5),
        }
        is_impaired = str(props.get("isimpaired", "")).strip().upper() == "Y"
        on_303d = str(props.get("on303dlist", "")).strip().upper() == "Y"
        causes = [
            f.replace("_", " ")
            for f in ATTAINS_CAUSE_FIELDS
            if str(props.get(f) or "").strip().lower() in ("cause", "impaired", "y", "yes", "meeting criteria" if False else "cause")
        ]
        miles = round(geom_length_miles(cleaned_geom), 2)
        out_features.append(
            {
                "type": "Feature",
                "geometry": cleaned_geom,
                "properties": {
                    "au_id": props.get("assessmentunitidentifier"),
                    "name": (props.get("assessmentunitname") or "").strip(),
                    "state": props.get("state"),
                    "overall_status": props.get("overallstatus"),
                    "is_impaired": is_impaired,
                    "on_303d": on_303d,
                    "reporting_cycle": props.get("reportingcycle"),
                    "water_size": miles,
                    "water_size_unit": "miles",
                    "causes": causes,
                    "source_url": props.get("waterbodyreportlink"),
                },
            }
        )

    # Sort impaired / 303(d) reaches first, then by state and name
    out_features.sort(
        key=lambda f: (
            not f["properties"]["is_impaired"],
            not f["properties"]["on_303d"],
            f["properties"]["state"] or "",
            f["properties"]["name"] or "",
        )
    )
    return {
        "type": "FeatureCollection",
        "generated_at": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat(),
        "source": "EPA ATTAINS Assessment MapServer Layer 1",
        "bbox": list(BBOX),
        "features": out_features,
    }


def classify_area(name: str, lon: float, lat: float) -> str:
    """Assign each station a Jackson Hole / Teton County area tag."""
    n = (name or "").lower()

    # 1. Explicit watershed / landmark name rules
    if any(k in n for k in ("fish creek", "fish cr", "teton village", "lake creek", "lake cr")):
        return "fish_creek"
    if any(k in n for k in ("teton pass", "coal creek", "trail creek")):
        return "teton_pass"
    if any(k in n for k in ("fall creek", "fall cr", "mosquito creek", "mosquito cr", "red top")):
        return "wilson_fall_creek"
    if any(k in n for k in ("flat creek", "flat cr", "flat ck", "cache creek", "cache cr", "elk refuge", "nowlin", "13018350")):
        return "flat_creek"
    if any(
        k in n
        for k in (
            "hoback",
            "horse creek",
            "horse cr",
            "dog creek",
            "dog cr",
            "astoria",
            "little granite",
            "porcupine",
            "bondurant",
            "camp creek",
        )
    ):
        return "hoback"
    if "wilson" in n and "moose-wilson" not in n:
        return "wilson_fall_creek"

    # 2. Coordinate-based zones
    if lat < 43.38:
        return "hoback"
    if lon < -110.89 and 43.45 <= lat <= 43.56:
        return "teton_pass"
    if -110.92 <= lon <= -110.805 and 43.49 <= lat <= 43.62:
        return "fish_creek"
    if -110.94 <= lon <= -110.815 and 43.38 <= lat < 43.495:
        return "wilson_fall_creek"
    if -110.815 < lon <= -110.71 and 43.445 <= lat <= 43.505:
        if "jackson" in n or "snow king" in n or "town" in n:
            return "jackson"
        if -110.79 <= lon <= -110.74 and 43.465 <= lat <= 43.495:
            return "jackson"
        return "flat_creek"
    if -110.815 < lon <= -110.65 and 43.38 <= lat <= 43.56:
        return "flat_creek"
    if "jackson" in n:
        return "jackson"
    return "snake_valley"


def is_non_detect(row: dict[str, str]) -> bool:
    det = (row.get("ResultDetectionConditionText") or "").strip().lower()
    if det:
        return True
    raw_val = (row.get("ResultMeasureValue") or "").strip()
    if not raw_val:
        return True
    if raw_val.startswith("<") or raw_val.upper() in ("ND", "NA", "N/A", "BDL", "U"):
        return True
    return False


def normalize_measurement(row: dict[str, str]) -> tuple[str | None, float | None, bool, int]:
    """Map a WQP result row to (param_key, normalized_value, is_nondetect, priority).

    Priority: 2 = native unit (e.g. mg/L as N), 1 = converted unit (e.g. mg/L as NO3).
    Returns (None, None, False, 0) if the characteristic is not tracked or has an incompatible unit.
    """
    ch = (row.get("CharacteristicName") or "").strip().lower()
    unit_raw = (row.get("ResultMeasure/MeasureUnitCode") or "").strip()
    unit = unit_raw.lower()
    nd = is_non_detect(row)

    # Identify candidate parameter first so we can count non-detects accurately
    param: str | None = None
    priority = 2

    if ch == "escherichia coli":
        param = "ecoli"
    elif ch in (
        "nitrate",
        "nitrate as n",
        "inorganic nitrogen (nitrate and nitrite)",
        "nitrate + nitrite",
    ) or ch.startswith("inorganic nitrogen (nitrate and nitrite)"):
        param = "nitrate_n"
    elif ch in ("orthophosphate", "phosphate-phosphorus"):
        param = "orthophosphate"
    elif ch in ("phosphorus", "total phosphorus, mixed forms"):
        param = "total_p"
    elif ch in ("ammonia", "ammonia and ammonium", "ammonia-nitrogen", "ammonium"):
        param = "ammonia"
    elif ch == "dissolved oxygen (do)":
        param = "do"
    elif ch == "oxygen":
        # USGS NWIS reports dissolved oxygen as CharacteristicName="Oxygen" with mg/l OR % saturatn
        if unit in ("mg/l", ""):
            param = "do"
        else:
            return None, None, False, 0
    elif ch == "ph":
        param = "ph"
    elif ch in ("specific conductance", "conductivity"):
        param = "spec_cond"
    elif ch == "temperature, water":
        param = "temp_c"
    elif ch == "chloride":
        param = "chloride"
    elif ch == "sulfate":
        param = "sulfate"
    elif ch == "fluoride":
        param = "fluoride"
    elif ch == "arsenic":
        param = "arsenic"
    elif ch == "turbidity":
        param = "turbidity"
    else:
        return None, None, False, 0

    if nd:
        return param, None, True, 0

    raw_val = (row.get("ResultMeasureValue") or "").strip()
    try:
        val = float(raw_val)
    except ValueError:
        return param, None, True, 0

    if not math.isfinite(val):
        return None, None, False, 0

    # Unit normalization per parameter
    if param == "ecoli":
        if unit in ("cfu/100ml", "mpn/100ml", "#/100ml", "cfu/100 ml", "mpn/100 ml"):
            return param, val, False, 2
        return None, None, False, 0

    if param == "nitrate_n":
        if unit in ("mg/l as n", "mg/l", "mg n/l", "mg n/l*^*^*^", "ppm"):
            return param, val, False, 2
        if unit in ("mg/l asno3", "mg/l as no3"):
            return param, val * NO3_TO_N, False, 1
        if unit in ("ug/l", "ug/l as n", "ppb"):
            return param, val / 1000.0, False, 2
        if unit in ("ug/l asno3", "ug/l as no3"):
            return param, (val / 1000.0) * NO3_TO_N, False, 1
        return None, None, False, 0

    if param == "orthophosphate":
        if unit in ("mg/l as p", "mg/l", "mg p/l", "ppm"):
            return param, val, False, 2
        if unit in ("mg/l aspo4", "mg/l as po4"):
            return param, val * PO4_TO_P, False, 1
        if unit in ("ug/l", "ug/l as p", "ppb"):
            return param, val / 1000.0, False, 2
        if unit in ("ug/l aspo4", "ug/l as po4"):
            return param, (val / 1000.0) * PO4_TO_P, False, 1
        return None, None, False, 0

    if param == "total_p":
        if unit in ("mg/l", "mg/l as p", "mg p/l", "ppm"):
            return param, val, False, 2
        if unit in ("ug/l", "ug/l as p", "ppb"):
            return param, val / 1000.0, False, 2
        return None, None, False, 0

    if param == "ammonia":
        if unit in ("mg/l as n", "mg/l", "mg n/l", "mg n/l*^*^*^", "ppm"):
            return param, val, False, 2
        if unit in ("mg/l nh4", "mg/l as nh4", "mg/l asnh4"):
            return param, val * NH4_TO_N, False, 1
        if unit in ("mg/l nh3", "mg/l as nh3", "mg/l asnh3"):
            return param, val * NH3_TO_N, False, 1
        if unit in ("ug/l", "ug/l as n", "ppb"):
            return param, val / 1000.0, False, 2
        return None, None, False, 0

    if param == "do":
        if unit in ("mg/l", "ppm"):
            if 0.0 <= val <= 30.0:
                return param, val, False, 2
        return None, None, False, 0

    if param == "ph":
        if unit in ("std units", "none", "", "ph units", "su"):
            if 0.0 <= val <= 14.0:
                return param, val, False, 2
        return None, None, False, 0

    if param == "spec_cond":
        if unit in ("us/cm", "us/cm @25c", "umho/cm", "umhos/cm"):
            # Skip IDEQ 9999 missing-value sentinel while preserving thermal springs (~3200 uS/cm)
            if 0.0 < val < 9999.0:
                return param, val, False, 2
            return None, None, False, 0
        if unit in ("ms/cm", "mmho/cm"):
            converted = val * 1000.0
            if 0.0 < converted < 9999.0:
                return param, converted, False, 2
            return None, None, False, 0
        return None, None, False, 0

    if param == "temp_c":
        if unit in ("deg c", "degc", "c"):
            if -5.0 <= val <= 100.0:
                return param, val, False, 2
        if unit in ("deg f", "degf", "f"):
            c = (val - 32.0) * 5.0 / 9.0
            if -5.0 <= c <= 100.0:
                return param, c, False, 2
        return None, None, False, 0

    if param in ("chloride", "sulfate", "fluoride"):
        if unit in ("mg/l", "ppm"):
            return param, val, False, 2
        if unit in ("ug/l", "ppb"):
            return param, val / 1000.0, False, 2
        return None, None, False, 0

    if param == "arsenic":
        if unit in ("ug/l", "ppb"):
            return param, val, False, 2
        if unit in ("mg/l", "ppm"):
            return param, val * 1000.0, False, 2
        return None, None, False, 0

    if param == "turbidity":
        if unit in ("ntu", "fnu", "ntru", "jtu"):
            return param, val, False, 2
        return None, None, False, 0

    return None, None, False, 0


def evaluate_primary_alert(metrics: dict[str, dict[str, Any]]) -> str | None:
    """Flag primary_alert ONLY when a verified measured value exceeds a documented threshold."""
    nitrate_max = metrics.get("nitrate_n", {}).get("max")
    arsenic_max = metrics.get("arsenic", {}).get("max")
    fluoride_max = metrics.get("fluoride", {}).get("max")
    ecoli_max = metrics.get("ecoli", {}).get("max")

    if nitrate_max is not None and nitrate_max > 10.0:
        return "nitrate_mcl"
    if arsenic_max is not None and arsenic_max > 10.0:
        return "arsenic_mcl"
    if fluoride_max is not None and fluoride_max > 4.0:
        return "fluoride_mcl"
    if ecoli_max is not None and ecoli_max > 126.0:
        return "ecoli_rec"
    if fluoride_max is not None and fluoride_max > 2.0:
        return "fluoride_secondary"
    if nitrate_max is not None and nitrate_max > 2.0:
        return "elevated_nitrate"
    return None


def fetch_wqp_data(
    impaired_segments: list[tuple[float, float, float, float]], refresh: bool = False
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Fetch WQP stations + 2010+ water results and build stations GeoJSON + timeseries JSON."""
    print("[2/3] Fetching EPA/USGS Water Quality Portal (WQP) data...")

    # 2a. Stations GeoJSON
    st_url = (
        f"https://www.waterqualitydata.us/data/Station/search?"
        f"bBox={BBOX_STR}&mimeType=geojson&zip=no"
    )
    st_cache = fetch_cached(st_url, CACHE_DIR / "wqp_stations.geojson", refresh=refresh, timeout=120)
    st_raw = json.loads(st_cache.read_text(encoding="utf-8"))

    # 2b. Results CSV zips
    # activity_vals[(station_id, date_iso, activity_id, param)] = list of (priority, value)
    activity_vals: dict[tuple[str, str, str, str], list[tuple[int, float]]] = defaultdict(list)
    non_detects: dict[tuple[str, str], int] = defaultdict(int)
    station_nd_total: dict[str, int] = defaultdict(int)
    raw_rows_total = 0
    matched_measured_rows = 0
    matched_nd_rows = 0

    for slug, ctype in WQP_CHAR_TYPES:
        params = urllib.parse.urlencode(
            {
                "bBox": BBOX_STR,
                "sampleMedia": "Water",
                "characteristicType": ctype,
                "startDateLo": "01-01-2010",
                "mimeType": "csv",
                "zip": "yes",
            }
        )
        url = f"https://www.waterqualitydata.us/data/Result/search?{params}"
        zip_path = fetch_cached(url, CACHE_DIR / f"wqp_results_{slug}.zip", refresh=refresh, timeout=180)

        with zipfile.ZipFile(zip_path) as zf:
            csv_name = zf.namelist()[0]
            with zf.open(csv_name) as fh:
                reader = csv.DictReader(io.TextIOWrapper(fh, encoding="utf-8-sig", errors="replace"))
                for row in reader:
                    raw_rows_total += 1
                    sid = (row.get("MonitoringLocationIdentifier") or "").strip()
                    date_str = (row.get("ActivityStartDate") or "").strip()
                    if not sid or len(date_str) < 10:
                        continue
                    date_iso = date_str[:10]
                    if date_iso < "2010-01-01":
                        continue
                    act_id = (row.get("ActivityIdentifier") or "").strip() or f"{sid}:{date_iso}"

                    param, val, is_nd, prio = normalize_measurement(row)
                    if param is None:
                        continue
                    if is_nd:
                        non_detects[(sid, param)] += 1
                        station_nd_total[sid] += 1
                        matched_nd_rows += 1
                    elif val is not None:
                        activity_vals[(sid, date_iso, act_id, param)].append((prio, val))
                        matched_measured_rows += 1

    # Collapse per-activity values (prefer native unit priority=2 over converted priority=1)
    # Then aggregate per (station_id, param, date_iso)
    day_vals: dict[str, dict[str, dict[str, list[float]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    for (sid, date_iso, _act_id, param), pvals in activity_vals.items():
        max_prio = max(p for p, _ in pvals)
        chosen = [v for p, v in pvals if p == max_prio]
        # If multiple values in the same activity at same priority (e.g., Total + Dissolved arsenic),
        # keep max for safety/contaminants or mean for field params
        act_val = max(chosen) if param in ("ecoli", "arsenic", "nitrate_n", "fluoride") else statistics.fmean(chosen)
        day_vals[sid][param][date_iso].append(act_val)

    # Deduplicate same-day samples & build sorted timeseries
    series: dict[str, dict[str, list[list[Any]]]] = {}
    station_metrics: dict[str, dict[str, dict[str, Any]]] = {}
    station_dates: dict[str, list[str]] = defaultdict(list)
    station_sample_counts: dict[str, int] = defaultdict(int)

    for sid, param_map in day_vals.items():
        st_series: dict[str, list[list[Any]]] = {}
        st_metrics: dict[str, dict[str, Any]] = {}
        distinct_sample_days: set[str] = set()

        for param, date_map in sorted(param_map.items()):
            pts: list[list[Any]] = []
            vals: list[float] = []
            for date_iso in sorted(date_map.keys()):
                dvals = date_map[date_iso]
                agg = max(dvals) if param in ("ecoli", "arsenic", "nitrate_n", "fluoride") else statistics.fmean(dvals)
                agg_r = round(agg, 3)
                pts.append([date_iso, agg_r])
                vals.append(agg)
                distinct_sample_days.add(date_iso)
                station_dates[sid].append(date_iso)
                station_sample_counts[sid] += 1

            if pts:
                st_series[param] = pts
                nd_cnt = non_detects.get((sid, param), 0)
                m_entry: dict[str, Any] = {
                    "latest": round(vals[-1], 3),
                    "max": round(max(vals), 3),
                    "median": round(statistics.median(vals), 3),
                    "n": len(vals),
                    "unit": PARAMETERS[param]["unit"],
                    "latest_date": pts[-1][0],
                }
                if nd_cnt > 0:
                    m_entry["non_detect_count"] = nd_cnt
                st_metrics[param] = m_entry

        if st_series:
            series[sid] = st_series
            station_metrics[sid] = st_metrics

    # Build wq_stations.geojson
    min_lon, min_lat, max_lon, max_lat = BBOX
    station_features = []
    seen_ids: set[str] = set()
    skipped_coords = 0

    for feat in st_raw.get("features", []):
        geom = feat.get("geometry") or {}
        if geom.get("type") != "Point":
            skipped_coords += 1
            continue
        coords = geom.get("coordinates") or []
        if len(coords) < 2:
            skipped_coords += 1
            continue
        try:
            lon = float(coords[0])
            lat = float(coords[1])
        except (TypeError, ValueError):
            skipped_coords += 1
            continue
        if not (min_lon <= lon <= max_lon and min_lat <= lat <= max_lat):
            skipped_coords += 1
            continue

        props = feat.get("properties") or {}
        sid = (props.get("MonitoringLocationIdentifier") or "").strip()
        if not sid or sid in seen_ids:
            continue
        seen_ids.add(sid)

        name = (props.get("MonitoringLocationName") or sid).strip()
        org = (props.get("OrganizationFormalName") or props.get("OrganizationIdentifier") or "").strip()
        site_type = (
            props.get("ResolvedMonitoringLocationTypeName")
            or props.get("MonitoringLocationTypeName")
            or "Unknown"
        ).strip()
        site_url = props.get("siteUrl") or None
        area = classify_area(name, lon, lat)

        # Check proximity to EPA ATTAINS impaired reaches (250m buffer)
        dist_m = min_dist_to_segments_m(lon, lat, impaired_segments)
        is_impaired_reach = dist_m <= 250.0

        metrics = station_metrics.get(sid, {})
        dates = station_dates.get(sid, [])
        sample_count = station_sample_counts.get(sid, 0)
        date_min = min(dates) if dates else None
        date_max = max(dates) if dates else None
        primary_alert = evaluate_primary_alert(metrics)

        st_props: dict[str, Any] = {
            "id": sid,
            "name": name,
            "org": org,
            "site_type": site_type,
            "area": area,
            "is_impaired_reach": is_impaired_reach,
            "sample_count": sample_count,
            "date_min": date_min,
            "date_max": date_max,
            "primary_alert": primary_alert,
            "metrics": metrics,
            "site_url": site_url,
        }
        nd_tot = station_nd_total.get(sid, 0)
        if nd_tot > 0:
            st_props["non_detect_count"] = nd_tot

        station_features.append(
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [round(lon, 5), round(lat, 5)]},
                "properties": st_props,
            }
        )

    # Sort stations with 2010+ samples first (descending sample_count), then by id
    station_features.sort(key=lambda f: (-f["properties"]["sample_count"], f["properties"]["id"]))

    # Keep timeseries only for valid stations included in GeoJSON
    filtered_series = {sid: series[sid] for sid in sorted(series.keys()) if sid in seen_ids}

    now_iso = dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()
    stations_geojson = {
        "type": "FeatureCollection",
        "generated_at": now_iso,
        "source": "EPA/USGS Water Quality Portal (WQP)",
        "bbox": list(BBOX),
        "features": station_features,
    }
    timeseries_json = {
        "generated_at": now_iso,
        "date_range": "2010-present",
        "parameters": PARAMETERS,
        "series": filtered_series,
    }
    stats = {
        "raw_rows_total": raw_rows_total,
        "matched_measured_rows": matched_measured_rows,
        "matched_nd_rows": matched_nd_rows,
        "skipped_coords": skipped_coords,
        "orphan_series_stations": len(set(series.keys()) - seen_ids),
    }
    return stations_geojson, timeseries_json, stats


def fetch_all_ogc(url: str) -> list[dict[str, Any]]:
    features: list[dict[str, Any]] = []
    cur: str | None = url
    pages = 0
    while cur:
        pages += 1
        data = json.loads(http_get_bytes(cur, timeout=90).decode("utf-8"))
        features.extend(data.get("features", []))
        cur = None
        for link in data.get("links", []):
            if link.get("rel") == "next" and link.get("href"):
                cur = link["href"]
                break
        if pages > 50:
            break
    return features


def clean_usgs_unit(param_code: str, raw_unit: str | None) -> tuple[str, str, int]:
    if param_code in USGS_PARAM_META:
        return USGS_PARAM_META[param_code]
    u = (raw_unit or "").strip().lstrip("_")
    return (f"Parameter {param_code}", u, 99)


def fetch_usgs_live_snapshot() -> dict[str, Any]:
    """Fetch USGS OGC monitoring-locations and latest-continuous readings."""
    print("[3/3] Fetching USGS OGC live continuous snapshot...")
    loc_url = (
        f"https://api.waterdata.usgs.gov/ogcapi/v0/collections/monitoring-locations/items?"
        f"bbox={BBOX_STR}&limit=500&f=json"
    )
    lc_url = (
        f"https://api.waterdata.usgs.gov/ogcapi/v0/collections/latest-continuous/items?"
        f"bbox={BBOX_STR}&limit=500&f=json"
    )
    loc_feats = fetch_all_ogc(loc_url)
    lc_feats = fetch_all_ogc(lc_url)

    loc_index: dict[str, dict[str, Any]] = {}
    for f in loc_feats:
        props = f.get("properties") or {}
        sid = props.get("id")
        if not sid:
            continue
        geom = f.get("geometry") or {}
        coords = geom.get("coordinates") or []
        loc_index[sid] = {
            "name": (props.get("monitoring_location_name") or sid).strip(),
            "site_type": (props.get("site_type") or "Unknown").strip(),
            "coords": [round(float(coords[0]), 5), round(float(coords[1]), 5)] if len(coords) >= 2 else None,
        }

    stations: dict[str, dict[str, Any]] = {}
    # Deduplicate same station + parameter_code keeping the most recent timestamp
    best_readings: dict[tuple[str, str], tuple[str, dict[str, Any], int]] = {}

    for f in lc_feats:
        props = f.get("properties") or {}
        sid = props.get("monitoring_location_id")
        pcode = str(props.get("parameter_code") or "").strip()
        raw_val = props.get("value")
        t_str = props.get("time") or ""
        if not sid or not pcode or raw_val is None:
            continue
        try:
            val = float(raw_val)
        except (TypeError, ValueError):
            continue
        # Skip USGS missing-value sentinels (e.g. -999999)
        if not math.isfinite(val) or val <= -99999:
            continue

        label, unit, sort_order = clean_usgs_unit(pcode, props.get("unit_of_measure"))
        reading = {
            "param_code": pcode,
            "label": label,
            "value": round(val, 3),
            "unit": unit,
            "time": t_str,
        }

        key = (sid, pcode)
        prev = best_readings.get(key)
        if prev is None or t_str > prev[0]:
            best_readings[key] = (t_str, reading, sort_order)

        if sid not in stations:
            meta = loc_index.get(sid)
            if meta and meta["coords"]:
                coords = meta["coords"]
                name = meta["name"]
                site_type = meta["site_type"]
            else:
                geom = f.get("geometry") or {}
                c = geom.get("coordinates") or [0.0, 0.0]
                coords = [round(float(c[0]), 5), round(float(c[1]), 5)]
                name = sid
                site_type = "Unknown"
            stations[sid] = {
                "name": name,
                "site_type": site_type,
                "coords": coords,
                "readings": [],
            }

    grouped: dict[str, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    for (sid, _pcode), (_t, reading, sort_order) in best_readings.items():
        grouped[sid].append((sort_order, reading))

    for sid, items in grouped.items():
        items.sort(key=lambda x: (x[0], x[1]["param_code"]))
        stations[sid]["readings"] = [r for _, r in items]

    # Sort stations cleanly by ID
    ordered_stations = {sid: stations[sid] for sid in sorted(stations.keys())}

    return {
        "fetched_at": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat(),
        "source": "USGS OGC Water Data API (monitoring-locations + latest-continuous)",
        "bbox": list(BBOX),
        "monitoring_locations_in_bbox": len(loc_feats),
        "stations": ordered_stations,
    }


def write_json_compact(path: Path, payload: Any) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text + "\n", encoding="utf-8")
    tmp.replace(path)
    return path.stat().st_size


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch Jackson Hole water quality & live USGS datasets.")
    parser.add_argument("--refresh", action="store_true", help="Ignore cached WQP downloads and re-fetch.")
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    # 1. EPA ATTAINS impaired streams (needed first so we can flag wq_stations on impaired reaches)
    impaired_geojson = fetch_impaired_streams()
    impaired_path = DATA_DIR / "impaired_streams.geojson"
    imp_size = write_json_compact(impaired_path, impaired_geojson)
    impaired_segments = extract_impaired_segments(impaired_geojson)

    # 2. WQP Stations + Timeseries
    stations_geojson, timeseries_json, wqp_stats = fetch_wqp_data(impaired_segments, refresh=args.refresh)
    stations_path = DATA_DIR / "wq_stations.geojson"
    ts_path = DATA_DIR / "wq_timeseries.json"
    st_size = write_json_compact(stations_path, stations_geojson)
    ts_size = write_json_compact(ts_path, timeseries_json)

    # 3. USGS OGC Live Continuous Snapshot
    usgs_snapshot = fetch_usgs_live_snapshot()
    usgs_path = DATA_DIR / "usgs_live_snapshot.json"
    usgs_size = write_json_compact(usgs_path, usgs_snapshot)

    # Summary
    st_feats = stations_geojson["features"]
    active_stations = [f for f in st_feats if f["properties"]["sample_count"] > 0]
    alerts = [f for f in st_feats if f["properties"]["primary_alert"]]
    imp_reaches = [f for f in impaired_geojson["features"] if f["properties"]["is_impaired"]]
    list_303d = [f for f in impaired_geojson["features"] if f["properties"]["on_303d"]]

    print("\n=== Fetch Summary ===")
    print(f"impaired_streams.geojson : {len(impaired_geojson['features'])} reaches ({len(imp_reaches)} impaired, {len(list_303d)} on 303(d)) | {imp_size:,} bytes")
    print(f"wq_stations.geojson      : {len(st_feats)} stations ({len(active_stations)} with 2010+ samples, {len(alerts)} with primary_alert) | {st_size:,} bytes")
    print(f"wq_timeseries.json       : {len(timeseries_json['series'])} stations with timeseries | {ts_size:,} bytes")
    print(f"usgs_live_snapshot.json  : {len(usgs_snapshot['stations'])} stations with continuous readings | {usgs_size:,} bytes")
    print(f"WQP parsing stats        : {wqp_stats}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
