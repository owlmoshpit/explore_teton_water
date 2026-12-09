#!/usr/bin/env python3
"""Fetch, normalize, clip, and package geological & hydrogeologic layers for
the POWJH Water Map study region (Jackson Hole / Wilson / Fall Creek / Teton Pass).

Outputs (under /srv/work/powjh-water-map/data/):
  - geology_bedrock.geojson        WSGS 1:500k Statewide Bedrock Geology
  - geology_surficial_100k.geojson WSGS 1:100k Surficial Geology (seamless merge of
                                   WestJacksonLake OFR-2021-3, EastJacksonLake OFR-2022-4,
                                   and Jackson OFR-2016-6 covering Wilson/Fall Creek south)
  - faults.geojson                 WSGS Teton Fault LiDAR scarps & paleoseismic trenches,
                                   WSGS Quaternary Faults, USGS QFaults National DB,
                                   WSGS 500k Bedrock Faults, WSGS 100k Surficial Faults
  - aquifers.geojson               WSGS Groundwater Atlas Aquifer Characteristics
  - landslides.geojson             WSGS Hazards Landslides (detailed 1:24k inventory)
  - geology_legend.json            Legend metadata, Tufte earth-tone palette, & coverage notes

Raw downloads are cached in /hd2/cache/powjh-water-map/geology/.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import sys
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import requests
import shapefile
from pyproj import CRS, Transformer
from shapely import set_precision
from shapely import transform as shapely_vec_transform
from shapely.geometry import box, mapping, shape
from shapely.ops import unary_union
from shapely.validation import make_valid

ROOT_DIR = Path("/srv/work/powjh-water-map")
DATA_DIR = ROOT_DIR / "data"
CACHE_DIR = Path("/hd2/cache/powjh-water-map/geology")

# Study BBOX (WGS84): [min_lon, min_lat, max_lon, max_lat]
BBOX = (-111.06, 43.25, -110.50, 43.68)
BBOX_STR = ",".join(str(v) for v in BBOX)
BBOX_POLY = box(*BBOX)

# Wilson / Fall Creek focus window for summary diagnostics
# Covers Wilson (43.50, -110.87), Teton Pass, Fish Creek, and Fall Creek Rd south to 43.35
WILSON_FC_BOX = box(-110.98, 43.34, -110.76, 43.54)

MAX_FILE_BYTES = 6 * 1024 * 1024  # 6 MB target ceiling for mobile rendering
COORD_DECIMALS = 5

# ArcGIS REST & WSGS endpoints
WSGS_BEDROCK_POLYS = (
    "https://portal.wsgs.wyo.gov/ags/rest/services/Hosted/"
    "WyomingBedrockGeology500k/FeatureServer/4"
)
WSGS_BEDROCK_FAULTS = (
    "https://portal.wsgs.wyo.gov/ags/rest/services/Hosted/"
    "WyomingBedrockGeology500k/FeatureServer/1"
)
WSGS_WJL_SURF_POLYS = (
    "https://portal.wsgs.wyo.gov/ags/rest/services/GeologicMaps/"
    "WestJacksonLake_100k_Surf_OFR2021_3/MapServer/7"
)
WSGS_WJL_SURF_DMU = (
    "https://portal.wsgs.wyo.gov/ags/rest/services/GeologicMaps/"
    "WestJacksonLake_100k_Surf_OFR2021_3/MapServer/8"
)
WSGS_WJL_SURF_LINES = (
    "https://portal.wsgs.wyo.gov/ags/rest/services/GeologicMaps/"
    "WestJacksonLake_100k_Surf_OFR2021_3/MapServer/6"
)
WSGS_EJL_SURF_POLYS = (
    "https://portal.wsgs.wyo.gov/ags/rest/services/GeologicMaps/"
    "EastJacksonLake_100k_Surf_OFR2022_4/MapServer/7"
)
WSGS_EJL_SURF_DMU = (
    "https://portal.wsgs.wyo.gov/ags/rest/services/GeologicMaps/"
    "EastJacksonLake_100k_Surf_OFR2022_4/MapServer/8"
)
WSGS_EJL_SURF_LINES = (
    "https://portal.wsgs.wyo.gov/ags/rest/services/GeologicMaps/"
    "EastJacksonLake_100k_Surf_OFR2022_4/MapServer/6"
)
WSGS_JACKSON_100K_ZIP = (
    "https://www.wsgs.wyo.gov/gis-files/openfilereport/100k/surficial/"
    "gis-2016-ofr-16-6.zip"
)
WSGS_TETON_FAULT_SCARPS = (
    "https://portal.wsgs.wyo.gov/ags/rest/services/Hosted/"
    "The_Teton_Fault/FeatureServer/1"
)
WSGS_TETON_FAULT_SITES = (
    "https://portal.wsgs.wyo.gov/ags/rest/services/Hosted/"
    "The_Teton_Fault/FeatureServer/0"
)
WSGS_HAZARDS_FAULTS = (
    "https://portal.wsgs.wyo.gov/ags/rest/services/Hazards/"
    "Faults/MapServer/0"
)
USGS_QFAULTS_NAT = (
    "https://earthquake.usgs.gov/arcgis/rest/services/haz/"
    "Qfaults/MapServer/21"
)
WSGS_AQUIFERS = (
    "https://portal.wsgs.wyo.gov/ags/rest/services/Groundwater/"
    "Groundwater_Atlas/MapServer/6"
)
WSGS_LANDSLIDES_DETAIL = (
    "https://portal.wsgs.wyo.gov/ags/rest/services/Hazards/"
    "Landslides/MapServer/0"
)
WSGS_LANDSLIDES_GEN = (
    "https://portal.wsgs.wyo.gov/ags/rest/services/Hazards/"
    "Landslides/MapServer/1"
)

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "powjh-water-map/geology-pipeline"})


# ---------------------------------------------------------------------------
# HTTP & Caching Helpers
# ---------------------------------------------------------------------------

def cache_path(name: str) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return CACHE_DIR / name


def fetch_json_cached(url: str, params: dict[str, Any], cache_name: str, refresh: bool = False) -> dict[str, Any]:
    cp = cache_path(cache_name)
    if cp.exists() and not refresh:
        return json.loads(cp.read_text(encoding="utf-8"))
    resp = SESSION.get(url, params=params, timeout=90)
    resp.raise_for_status()
    data = resp.json()
    if isinstance(data, dict) and "error" in data:
        raise RuntimeError(f"ArcGIS error from {url}: {data['error']}")
    cp.write_text(json.dumps(data), encoding="utf-8")
    return data


def query_arcgis_geojson(
    layer_url: str,
    cache_prefix: str,
    where: str = "1=1",
    use_bbox: bool = True,
    refresh: bool = False,
    page_size: int = 1000,
) -> list[dict[str, Any]]:
    """Paginate an ArcGIS REST layer returning WGS84 GeoJSON features."""
    all_features: list[dict[str, Any]] = []
    offset = 0
    page = 0
    while True:
        params: dict[str, Any] = {
            "where": where,
            "outFields": "*",
            "outSR": "4326",
            "resultOffset": offset,
            "resultRecordCount": page_size,
            "f": "geojson",
        }
        if use_bbox:
            params.update({
                "geometry": BBOX_STR,
                "geometryType": "esriGeometryEnvelope",
                "inSR": "4326",
                "spatialRel": "esriSpatialRelIntersects",
            })
        data = fetch_json_cached(
            f"{layer_url}/query",
            params,
            f"{cache_prefix}_p{page}.geojson",
            refresh=refresh,
        )
        feats = data.get("features", [])
        all_features.extend(feats)
        exceeded = bool(data.get("properties", {}).get("exceededTransferLimit")) or bool(
            data.get("exceededTransferLimit")
        )
        if not feats or (len(feats) < page_size and not exceeded):
            break
        offset += len(feats)
        page += 1
    return all_features


def query_arcgis_table(layer_url: str, cache_name: str, refresh: bool = False) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    meta = fetch_json_cached(layer_url, {"f": "json"}, f"{cache_name}_meta.json", refresh=refresh)
    data = fetch_json_cached(
        f"{layer_url}/query",
        {"where": "1=1", "outFields": "*", "returnGeometry": "false", "f": "json"},
        f"{cache_name}_rows.json",
        refresh=refresh,
    )
    rows = [f.get("attributes", {}) for f in data.get("features", [])]
    return meta, rows


def download_file_cached(url: str, cache_name: str, refresh: bool = False) -> Path:
    cp = cache_path(cache_name)
    if cp.exists() and not refresh:
        return cp
    resp = SESSION.get(url, timeout=120)
    resp.raise_for_status()
    cp.write_bytes(resp.content)
    return cp


# ---------------------------------------------------------------------------
# Geometry Hygiene & Serialization
# ---------------------------------------------------------------------------

def round_coords(obj: Any, decimals: int = COORD_DECIMALS) -> Any:
    if isinstance(obj, float):
        return round(obj, decimals)
    if isinstance(obj, list):
        return [round_coords(x, decimals) for x in obj]
    if isinstance(obj, tuple):
        return [round_coords(x, decimals) for x in obj]
    return obj


def _filter_geom_types(g, keep_types: set[str] | None):
    if g.is_empty:
        return None
    if keep_types is None or g.geom_type in keep_types:
        return g
    if g.geom_type == "GeometryCollection":
        parts = [p for p in g.geoms if p.geom_type in keep_types and not p.is_empty]
        if not parts:
            return None
        return unary_union(parts)
    return None


def _clean_precision(g, keep_types: set[str] | None):
    g = set_precision(g, 10 ** (-COORD_DECIMALS))
    if not g.is_valid:
        g = make_valid(g)
    g = _filter_geom_types(g, keep_types)
    if g is None or g.is_empty:
        return None
    # Verify round-trip validity after JSON float rounding
    m = mapping(g)
    rounded = {"type": m["type"], "coordinates": round_coords(m["coordinates"])}
    g2 = shape(rounded)
    if not g2.is_valid:
        g2 = _filter_geom_types(make_valid(g2), keep_types)
        if g2 is None or g2.is_empty:
            return None
        m2 = mapping(g2)
        rounded = {"type": m2["type"], "coordinates": round_coords(m2["coordinates"])}
    return rounded


def clip_geom_to_bbox(geom_dict: dict[str, Any] | None, keep_types: set[str] | None = None) -> dict[str, Any] | None:
    if not geom_dict:
        return None
    try:
        g = shape(geom_dict)
    except Exception:
        return None
    if g.is_empty:
        return None
    if not g.is_valid:
        g = make_valid(g)
    if not g.intersects(BBOX_POLY):
        return None
    clipped = g.intersection(BBOX_POLY)
    clipped = _filter_geom_types(clipped, keep_types)
    if clipped is None:
        return None
    return _clean_precision(clipped, keep_types)


def simplify_geojson_if_large(
    features: list[dict[str, Any]],
    out_path: Path,
    max_bytes: int = MAX_FILE_BYTES,
) -> tuple[int, float | None]:
    """Write compact GeoJSON; if > max_bytes, apply progressive gentle topology-preserving
    Douglas-Peucker simplification via shapely."""
    fc = {"type": "FeatureCollection", "features": features}
    raw = json.dumps(fc, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    if len(raw) <= max_bytes:
        out_path.write_bytes(raw)
        return len(raw), None

    for tol in (0.00005, 0.0001, 0.0002, 0.00035):
        simp_features = []
        for feat in features:
            g = shape(feat["geometry"])
            keep = {"Polygon", "MultiPolygon"} if "Polygon" in g.geom_type else (
                {"LineString", "MultiLineString"} if "Line" in g.geom_type else None
            )
            sg = g.simplify(tol, preserve_topology=True)
            if sg.is_empty:
                sg = g
            cleaned = _clean_precision(sg, keep) or feat["geometry"]
            simp_features.append({
                "type": "Feature",
                "properties": feat["properties"],
                "geometry": cleaned,
            })
        fc_s = {"type": "FeatureCollection", "features": simp_features}
        raw_s = json.dumps(fc_s, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        if len(raw_s) <= max_bytes or tol == 0.00035:
            out_path.write_bytes(raw_s)
            return len(raw_s), tol
    out_path.write_bytes(raw)
    return len(raw), None


# ---------------------------------------------------------------------------
# Tufte Earth-Tone Color Palettes (Muted, Cartographically Distinct, No Neons)
# ---------------------------------------------------------------------------

def clean_bedrock_symbol(sym: str | None) -> str:
    if not sym:
        return "Unk"
    # Translate WSGS/FGDCGeoAge font ASCII encodings into readable geological symbols
    s = sym.strip()
    s = s.replace("^", "Tr").replace("_", "Є").replace("*", "IP")
    return s


def clean_bedrock_age(age: str | None, symbol: str) -> str:
    if not age or not str(age).strip():
        if symbol == "H2O":
            return "Water"
        if symbol == "QTc":
            return "Pliocene–Pleistocene"
        return "Undifferentiated"
    parts = [p.strip() for p in str(age).split("|") if p.strip()]
    # Drop redundant top-level "Phanerozoic"
    if len(parts) > 1 and parts[0] == "Phanerozoic":
        parts = parts[1:]
    if len(parts) >= 2:
        era, period = parts[0], parts[-1]
        if period.lower() != era.lower():
            return f"{era} · {period}"
    return " · ".join(parts)


# Curated muted Tufte earth-tone bedrock palette keyed by cleaned symbol
BEDROCK_COLORS: dict[str, str] = {
    # Quaternary — soft sands, pale sage, warm buff
    "Qa": "#E5DFC8",     # Alluvium and colluvium (warm pale sand)
    "Qg": "#D4DAC7",     # Glacial deposits (soft sage)
    "Qls": "#D6B59C",    # Landslide deposits (muted terracotta-sand)
    "Qt": "#DDD3B4",     # Gravel, pediment, and fan deposits (warm buff)
    "QTc": "#D5C5A3",    # Pliocene-Pleistocene conglomerate
    # Tertiary — warm ochres, pale amber, muted rose-tuff
    "Tte": "#DFC99B",    # Teewinot Formation (warm ochre)
    "Tcd": "#D6BA8A",    # Camp Davis Formation (ochre-tan)
    "Th": "#CBB286",     # Hoback Formation (muted sandstone ochre)
    "Tsi": "#D9C39E",    # Shooting Iron Formation
    "Tr": "#C99A7E",     # Red conglomerate (muted clay)
    "Thr": "#CCA49B",    # Huckleberry Ridge Tuff (dusty rose-ash)
    "Tii": "#B6918B",    # Tertiary intrusive/extrusive igneous (muted mauve-clay)
    "TKp": "#C4AE84",    # Pinyon Conglomerate
    # Cretaceous — muted olive-sage & warm siltstones
    "Ka": "#A8B59B",     # Aspen Shale (muted olive-sage)
    "Kbr": "#9AA98E",    # Bear River Formation (sage-slate)
    "Kg": "#B5BC9E",     # Gannett Group (soft lichen green)
    "Kmt": "#8F9F8A",    # Mowry & Thermopolis Shales (slate-sage)
    "Kf": "#B8BE98",     # Frontier Formation (pale olive-ochre)
    "Kb": "#C0C3A0",     # Bacon Ridge Sandstone
    "Kc": "#9DA695",     # Cody Shale
    "Kso": "#B5BA9C",    # Sohare Formation
    "Ksb": "#BCC0A2",    # Sohare & Bacon Ridge
    "KJg": "#B2BFA8",    # Cloverly/Morrison/Sundance/Gypsum Spring
    "KJ": "#AAB89E",     # Cloverly & Morrison
    # Jurassic & Triassic — muted terracotta, dusty siltstone, muted rose-ochre
    "Jst": "#C8A992",    # Stump, Preuss, Twin Creek (warm dusty clay)
    "Jsg": "#CEB39A",    # Sundance & Gypsum Spring
    "JTrn": "#D19E82",   # Nugget Sandstone (muted terracotta)
    "JTrnd": "#C5937B",  # Nugget / Ankareh / Thaynes / Woodside / Dinwoody
    "JTr": "#CCA088",    # Sundance/Gypsum Spring/Nugget
    "Trcd": "#BC8774",   # Chugwater & Dinwoody (muted iron-red siltstone)
    # Paleozoic carbonates & sandstones — pale limestone gray-blues & cool slates
    "Pp": "#95A8B5",     # Phosphoria Formation (cool muted slate-blue)
    "PIPMa": "#8FA6B8",  # Phosphoria, Wells, Amsden (muted steel-blue)
    "PM": "#9FB3C0",     # Tensleep Sandstone & Amsden (pale limestone blue-gray)
    "MD": "#8CA5B5",     # Madison Limestone & Darby (classic pale limestone blue)
    "OЄ": "#7D95A8",     # Bighorn Dolomite, Gallatin, Gros Ventre (deeper slate-blue)
    # Archean / Precambrian Teton crystalline core — muted granite slate & warm gneiss
    "Wgn": "#9F9398",    # Granite gneiss (muted granite taupe-plum)
    "Wg": "#AC9BA0",     # Granitic rocks 2,600 Ma (warm dusty granite)
    "WVsv": "#8A848E",   # Metasedimentary & metavolcanic rocks (muted slate)
    "Wmu": "#7A7A84",    # Metamorphosed mafic/ultramafic (charcoal slate)
    # Water
    "H2O": "#B7CEDB",    # Water (soft muted mist blue)
}


def color_for_bedrock(symbol: str, unit_age: str) -> str:
    if symbol in BEDROCK_COLORS:
        return BEDROCK_COLORS[symbol]
    al = unit_age.lower()
    if "quaternary" in al:
        return "#DFD9C3"
    if "tertiary" in al:
        return "#D5BC90"
    if "cretaceous" in al:
        return "#A8B59B"
    if "jurassic" in al or "triassic" in al:
        return "#C69882"
    if "paleozoic" in al or "permian" in al or "mississippian" in al or "cambrian" in al:
        return "#8FA6B8"
    if "archean" in al or "precambrian" in al:
        return "#968E96"
    return "#C2BEB6"


def color_for_surficial(map_unit: str, name: str, geomaterial: str) -> str:
    mu = (map_unit or "").strip()
    nl = (name or "").lower()
    gl = (geomaterial or "").lower()
    if mu.lower() in ("w", "water") or "water" in nl or "water" in gl:
        return "#B7CEDB"
    if mu.lower() == "ice" or "glacier" in nl or "snowfield" in nl:
        return "#D8E4EA"
    if mu.startswith("l") or "landslide" in nl or "slump" in nl or "debris" in nl or "rock glacier" in nl:
        return "#CFA58E"  # muted terracotta-clay for mass movement / landslides
    if mu.startswith("a") or "alluvium" in nl or "floodplain" in nl:
        return "#E8E1C5"  # warm pale sand
    if mu.startswith("to") or mu.startswith("t") or "terrace" in nl or "outwash" in nl:
        return "#DFCFA8"  # soft ochre-cream
    if mu.startswith("f") or "fan" in nl:
        return "#E2D7B5"  # light warm buff
    if mu.startswith("g") or mu.startswith("G") or "glacial" in nl or "till" in nl or "moraine" in nl:
        return "#CBD5BE"  # soft sage for glacial deposits
    if mu.startswith("c") or mu.startswith("s") or "colluvium" in nl or "slopewash" in nl or "talus" in nl:
        return "#CFC4AE"  # warm taupe-stone
    if mu.startswith("r") or "residuum" in nl:
        return "#C7BEA8"  # muted stone-buff
    if mu.startswith("R") or "bedrock" in nl:
        return "#A7AEB5"  # cool muted slate for bedrock outcrops
    if "lacustrine" in nl or "lake" in nl or "bog" in nl or "wetland" in nl or "marsh" in nl:
        return "#BFD0C8"  # muted marsh sage-blue
    if "loess" in nl or "eolian" in nl or "wind" in nl:
        return "#E4D9BE"
    return "#D2CDC2"


def color_for_aquifer(hs_unit: str, rocktype1: str) -> str:
    hl = (hs_unit or "").lower()
    rl = (rocktype1 or "").lower()
    if hl == "h2o" or rl == "water":
        return "#B7CEDB"
    if "quaternary" in hl or "alluvium" in rl:
        return "#B8D2C6"  # soft aqua-sage (primary valley alluvial aquifer)
    if "madison" in hl or "bighorn" in hl or "limestone" in rl:
        return "#8BA8BC"  # pale limestone blue-gray (karst/carbonate aquifers)
    if "confining" in hl and "aquifer" not in hl:
        if "precambrian" in hl:
            return "#9C949A"  # muted granite slate
        return "#B8B2A6"  # muted taupe-gray (confining shales/mudstones)
    if "sandstone" in rl or "tensleep" in hl or "nugget" in hl or "frontier" in hl:
        return "#D6C29A"  # warm muted sand-ochre
    if "conglomerate" in rl or "camp davis" in hl or "pinyon" in hl:
        return "#CBB38E"
    if "rhyolite" in rl or "volcanic" in hl:
        return "#C6A49C"  # dusty volcanic rose
    if "mixed" in rl or "teewinot" in hl or "hoback" in hl:
        return "#C9BE9F"
    if "shale" in rl or "mudstone" in rl or "siltstone" in rl:
        return "#B4ACA0"
    return "#C2BDB4"


FAULT_LEGEND_META = [
    ("teton_scarp", "Teton Fault LiDAR Scarps (WSGS)", "#9E3B33"),
    ("paleoseismic_site", "Paleoseismic Trench Sites (WSGS)", "#7A2822"),
    ("usgs_qfault", "Quaternary Faults (USGS QFaults)", "#B85C38"),
    ("quaternary_fault", "Quaternary Faults (WSGS Hazards)", "#C47A4B"),
    ("surficial_100k_fault", "Surficial Map Faults (WSGS 1:100k)", "#8E5A3C"),
    ("bedrock_fault", "Bedrock & Thrust Faults (WSGS 1:500k)", "#6E655E"),
]


# ---------------------------------------------------------------------------
# 1. Bedrock Geology
# ---------------------------------------------------------------------------

def build_bedrock(refresh: bool) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    print("[1/5] Fetching WSGS 1:500k Bedrock Geology...")
    raw_feats = query_arcgis_geojson(WSGS_BEDROCK_POLYS, "wsgs_bedrock_500k", refresh=refresh)
    out_feats: list[dict[str, Any]] = []
    legend_map: dict[str, dict[str, Any]] = {}

    for f in raw_feats:
        geom = clip_geom_to_bbox(f.get("geometry"), keep_types={"Polygon", "MultiPolygon"})
        if not geom:
            continue
        p = f.get("properties") or {}
        sym = clean_bedrock_symbol(p.get("symbol") or p.get("symbol_orig"))
        unit_name = (p.get("unit_name") or sym or "Unknown").strip()
        unit_age = clean_bedrock_age(p.get("unit_age"), sym)
        unit_desc = (p.get("unit_description") or "").strip()
        color_hex = color_for_bedrock(sym, unit_age)

        props = {
            "symbol": sym,
            "unit_name": unit_name,
            "unit_age": unit_age,
            "unit_description": unit_desc,
            "color_hex": color_hex,
            "source": "WSGS Wyoming Bedrock Geology 1:500,000 (Love & Christiansen, 1985; WSGS FeatureServer)",
        }
        out_feats.append({"type": "Feature", "properties": props, "geometry": geom})

        if sym not in legend_map:
            legend_map[sym] = {
                "symbol": sym,
                "unit_name": unit_name,
                "unit_age": unit_age,
                "color_hex": color_hex,
                "count": 0,
            }
        legend_map[sym]["count"] += 1

    legend = sorted(legend_map.values(), key=lambda x: (-x["count"], x["symbol"]))
    out_path = DATA_DIR / "geology_bedrock.geojson"
    sz, tol = simplify_geojson_if_large(out_feats, out_path)
    print(f"    -> {len(out_feats)} polygons, {len(legend)} units, {sz/1024:.1f} KB (simplify={tol})")
    return out_feats, legend


# ---------------------------------------------------------------------------
# 2. High-Detail 1:100k Surficial Geology (North + South seamless!)
# ---------------------------------------------------------------------------

def build_dmu_lookup(dmu_url: str, cache_name: str, refresh: bool) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    meta, rows = query_arcgis_table(dmu_url, cache_name, refresh=refresh)
    age_domain: dict[str, str] = {}
    for fld in meta.get("fields", []):
        if fld.get("name") == "Age" and fld.get("domain"):
            for cv in fld["domain"].get("codedValues", []):
                age_domain[str(cv["code"])] = str(cv["name"])
    dmu: dict[str, dict[str, Any]] = {}
    for r in rows:
        mu = r.get("MapUnit")
        if mu:
            dmu[str(mu).strip()] = r
    return dmu, age_domain


def infer_ofr2016_metadata(map_unit: str, full_name: str) -> tuple[str, str, str]:
    """Derive concise name, geological age, and geomaterial for WSGS OFR-2016-6 units."""
    fn = (full_name or "").strip()
    mu = (map_unit or "").strip()
    fnl = fn.lower()

    # Concise name: split off 'with minor components of ...' for crisp legend labels
    short_name = re.split(r"\s+with\s+minor\s+components\s+of\s+", fn, flags=re.I)[0].strip()
    if not short_name:
        short_name = fn or mu

    # Geological age
    if mu.lower() in ("w", "water") or "water" in fnl:
        age = "Holocene"
    elif "pinedale" in fnl or "bull lake" in fnl or "pleistocene" in fnl or "dissected" in fnl or "glacial" in fnl:
        age = "Pleistocene"
    elif mu in ("a", "at", "af", "afs", "f", "fs", "fsa", "w", "m"):
        age = "Holocene–Quaternary"
    elif mu.startswith("R") or (fnl.startswith("bedrock") and "colluvium" not in fnl and "residuum" not in fnl):
        age = "Pre-Quaternary bedrock / Quaternary cover"
    else:
        age = "Quaternary"

    # Geomaterial classification aligned with GeMS vocabulary
    if "water" in fnl or mu.lower() == "w":
        geomaterial = "Water or ice"
    elif "landslide" in fnl or "slump" in fnl or "debris" in fnl or mu.startswith("l"):
        geomaterial = "Debris flows, landslides, and other localized mass-movement sediment"
    elif "glacial" in fnl or mu.startswith("g") or mu.startswith("G"):
        geomaterial = "Glacial till and ice-marginal sediment"
    elif "alluvial fan" in fnl or "alluvium" in fnl or "terrace" in fnl:
        geomaterial = "Alluvial sediment"
    elif "colluvium" in fnl or "slopewash" in fnl or "talus" in fnl:
        geomaterial = "Colluvium and other widespread mass-movement sediment"
    elif "residuum" in fnl and "bedrock" in fnl:
        geomaterial = "Rock and residual sediment"
    elif "bedrock" in fnl:
        geomaterial = "Rock"
    elif "residuum" in fnl:
        geomaterial = "Residual material"
    else:
        geomaterial = "Unconsolidated surficial sediment"

    return short_name, age, geomaterial


def _get_prefixed(props: dict[str, Any], *keys: str) -> Any:
    for k in keys:
        if k in props and props[k] not in (None, ""):
            return props[k]
    return None


def fetch_wsgs_100k_rest_surficial(
    polys_url: str,
    dmu_url: str,
    cache_prefix: str,
    source_label: str,
    refresh: bool,
) -> list[dict[str, Any]]:
    dmu, age_domain = build_dmu_lookup(dmu_url, f"{cache_prefix}_dmu", refresh=refresh)
    raw_feats = query_arcgis_geojson(polys_url, f"{cache_prefix}_polys", refresh=refresh)
    out: list[dict[str, Any]] = []
    for f in raw_feats:
        geom = clip_geom_to_bbox(f.get("geometry"), keep_types={"Polygon", "MultiPolygon"})
        if not geom:
            continue
        p = f.get("properties") or {}
        mu = str(
            _get_prefixed(p, "MapUnitPolys.MapUnit", "MapUnit", "DescriptionOfMapUnits.MapUnit")
            or "Unk"
        ).strip()
        dmu_row = dmu.get(mu, {})

        name = str(
            _get_prefixed(p, "DescriptionOfMapUnits.Name", "Name")
            or dmu_row.get("Name")
            or mu
        ).strip()
        full_name = str(
            _get_prefixed(p, "DescriptionOfMapUnits.FullName", "FullName")
            or dmu_row.get("FullName")
            or name
        ).strip()
        raw_age = str(
            _get_prefixed(p, "DescriptionOfMapUnits.Age", "Age")
            or dmu_row.get("Age")
            or ""
        ).strip()
        age = age_domain.get(raw_age, raw_age) or "Quaternary"
        geomaterial = str(
            _get_prefixed(p, "DescriptionOfMapUnits.GeoMaterial", "GeoMaterial")
            or dmu_row.get("GeoMaterial")
            or "Surficial sediment"
        ).strip()
        description = str(
            _get_prefixed(p, "DescriptionOfMapUnits.Description", "Description")
            or dmu_row.get("Description")
            or full_name
        ).strip()
        color_hex = color_for_surficial(mu, name, geomaterial)

        out.append({
            "type": "Feature",
            "properties": {
                "map_unit": mu,
                "name": name,
                "full_name": full_name,
                "age": age,
                "geomaterial": geomaterial,
                "description": description,
                "color_hex": color_hex,
                "source": source_label,
                "scale": "1:100,000",
            },
            "geometry": geom,
        })
    return out


def fetch_wsgs_ofr2016_jackson_surficial(refresh: bool) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Download & parse WSGS OFR-2016-6 (Jackson 30'x60' 1:100,000 surficial geologic map),
    covering the southern half of the study bbox (43.25°N to 43.50°N: Wilson, Fall Creek,
    Teton Pass, Jackson, South Park, Hoback)."""
    zpath = download_file_cached(WSGS_JACKSON_100K_ZIP, "gis-2016-ofr-16-6.zip", refresh=refresh)
    exdir = cache_path("ofr-2016-6")
    if not (exdir / "MapUnitPolys.shp").exists() or refresh:
        exdir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zpath) as zf:
            zf.extractall(exdir)

    prj_text = (exdir / "MapUnitPolys.prj").read_text(encoding="utf-8")
    tf = Transformer.from_crs(CRS.from_wkt(prj_text), CRS.from_epsg(4326), always_xy=True)

    # Transform study bbox into source CRS (NAD27 UTM 12N) for fast pre-filtering
    tf_inv = Transformer.from_crs(CRS.from_epsg(4326), CRS.from_wkt(prj_text), always_xy=True)
    xs, ys = tf_inv.transform(
        [BBOX[0], BBOX[2], BBOX[0], BBOX[2]],
        [BBOX[1], BBOX[1], BBOX[3], BBOX[3]],
    )
    src_minx, src_maxx = min(xs) - 5000, max(xs) + 5000
    src_miny, src_maxy = min(ys) - 5000, max(ys) + 5000

    def _reproject(geom):
        return shapely_vec_transform(
            geom,
            lambda c: np.column_stack(tf.transform(c[:, 0], c[:, 1])),
        )

    # Parse MapUnitPolys
    sf = shapefile.Reader(str(exdir / "MapUnitPolys.shp"))
    polys_out: list[dict[str, Any]] = []
    for sr in sf.iterShapeRecords():
        b = sr.shape.bbox
        if b[2] < src_minx or b[0] > src_maxx or b[3] < src_miny or b[1] > src_maxy:
            continue
        raw_geom = shape(sr.shape.__geo_interface__)
        wgs_geom = _reproject(raw_geom)
        geom = clip_geom_to_bbox(mapping(wgs_geom), keep_types={"Polygon", "MultiPolygon"})
        if not geom:
            continue
        rec = sr.record.as_dict()
        mu = str(rec.get("MapUnit") or rec.get("Symbol") or "Unk").strip()
        full_name = str(rec.get("FullName") or rec.get("Descript_1") or mu).strip()
        desc = str(rec.get("Descript_1") or full_name).strip()
        short_name, age, geomaterial = infer_ofr2016_metadata(mu, full_name)
        color_hex = color_for_surficial(mu, full_name, geomaterial)

        polys_out.append({
            "type": "Feature",
            "properties": {
                "map_unit": mu,
                "name": short_name,
                "full_name": full_name,
                "age": age,
                "geomaterial": geomaterial,
                "description": desc,
                "color_hex": color_hex,
                "source": "WSGS OFR-2016-6 (Jackson 30'x60' 1:100k Surficial Geologic Map; Wittke et al., 2016)",
                "scale": "1:100,000",
            },
            "geometry": geom,
        })

    # Parse ContactsAndFaults (fault lines only)
    cf = shapefile.Reader(str(exdir / "ContactsAndFaults.shp"))
    faults_out: list[dict[str, Any]] = []
    for sr in cf.iterShapeRecords():
        rec = sr.record.as_dict()
        ftype = str(rec.get("Type") or "").strip()
        if "fault" not in ftype.lower():
            continue
        b = sr.shape.bbox
        if b[2] < src_minx or b[0] > src_maxx or b[3] < src_miny or b[1] > src_maxy:
            continue
        raw_geom = shape(sr.shape.__geo_interface__)
        wgs_geom = _reproject(raw_geom)
        geom = clip_geom_to_bbox(mapping(wgs_geom), keep_types={"LineString", "MultiLineString"})
        if not geom:
            continue
        label = str(rec.get("Label") or "Unnamed Quaternary fault").strip().title()
        src_note = str(rec.get("Source") or "").strip()
        concealed = "concealed" if str(rec.get("IsConceale") or "").lower() == "y" else "exposed"
        faults_out.append({
            "type": "Feature",
            "properties": {
                "name": label,
                "fault_class": "surficial_100k_fault",
                "slip_sense": "Normal",
                "slip_rate": "",
                "age": "Quaternary",
                "description": f"{ftype} ({concealed}); {src_note}".strip("; "),
                "source": "WSGS OFR-2016-6 (Jackson 1:100k Surficial Map)",
            },
            "geometry": geom,
        })

    return polys_out, faults_out


def build_surficial(refresh: bool) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    print("[2/5] Fetching WSGS 1:100k Surficial Geology (WestJacksonLake + EastJacksonLake + Jackson OFR-2016-6)...")
    wjl = fetch_wsgs_100k_rest_surficial(
        WSGS_WJL_SURF_POLYS,
        WSGS_WJL_SURF_DMU,
        "wsgs_wjl_100k",
        "WSGS OFR-2021-3 (West Jackson Lake 1:100k Surficial Geologic Map; Mauch et al., 2021)",
        refresh=refresh,
    )
    ejl = fetch_wsgs_100k_rest_surficial(
        WSGS_EJL_SURF_POLYS,
        WSGS_EJL_SURF_DMU,
        "wsgs_ejl_100k",
        "WSGS OFR-2022-4 (East Jackson Lake 1:100k Surficial Geologic Map; Mauch et al., 2022)",
        refresh=refresh,
    )
    jks, jks_faults = fetch_wsgs_ofr2016_jackson_surficial(refresh=refresh)

    all_polys = wjl + ejl + jks
    legend_map: dict[str, dict[str, Any]] = {}
    for feat in all_polys:
        p = feat["properties"]
        mu = p["map_unit"]
        if mu not in legend_map:
            legend_map[mu] = {
                "map_unit": mu,
                "name": p["name"],
                "age": p["age"],
                "color_hex": p["color_hex"],
                "count": 0,
            }
        legend_map[mu]["count"] += 1

    legend = sorted(legend_map.values(), key=lambda x: (-x["count"], x["map_unit"]))
    out_path = DATA_DIR / "geology_surficial_100k.geojson"
    sz, tol = simplify_geojson_if_large(all_polys, out_path)
    print(
        f"    -> {len(all_polys)} polygons (OFR-2021-3={len(wjl)}, OFR-2022-4={len(ejl)}, "
        f"OFR-2016-6={len(jks)}), {len(legend)} units, {sz/1024:.1f} KB (simplify={tol})"
    )
    return all_polys, legend, jks_faults


# ---------------------------------------------------------------------------
# 3. Faults & Teton Fault Scarps
# ---------------------------------------------------------------------------

def build_faults(ofr2016_faults: list[dict[str, Any]], refresh: bool) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    print("[3/5] Fetching Faults & Teton Fault Scarps...")
    out_feats: list[dict[str, Any]] = []

    # (a1) WSGS Teton Fault LiDAR Scarps
    scarps = query_arcgis_geojson(WSGS_TETON_FAULT_SCARPS, "wsgs_teton_scarps", refresh=refresh)
    for f in scarps:
        geom = clip_geom_to_bbox(f.get("geometry"), keep_types={"LineString", "MultiLineString"})
        if not geom:
            continue
        p = f.get("properties") or {}
        out_feats.append({
            "type": "Feature",
            "properties": {
                "name": (p.get("fault_name") or "Teton fault").strip(),
                "fault_class": "teton_scarp",
                "slip_sense": "Normal (down-to-east)",
                "slip_rate": "1–2 mm/yr (Holocene)",
                "age": "Holocene–Late Pleistocene",
                "description": (p.get("scarp") or "LiDAR-mapped Teton Fault scarp").strip(),
                "source": "WSGS The Teton Fault LiDAR Scarp Mapping (OFR-2019-3 / FeatureServer/1)",
            },
            "geometry": geom,
        })

    # (a2) WSGS Paleoseismic Trench Sites
    sites = query_arcgis_geojson(WSGS_TETON_FAULT_SITES, "wsgs_teton_sites", refresh=refresh)
    for f in sites:
        geom = clip_geom_to_bbox(f.get("geometry"), keep_types={"Point", "MultiPoint"})
        if not geom:
            continue
        p = f.get("properties") or {}
        pname = (p.get("pntname") or "Paleoseismic site").strip()
        ptype = (p.get("pnttype") or "Paleoseismic trench").strip()
        year = str(p.get("year") or "").strip()
        src = (p.get("source") or "").strip()
        desc = f"{ptype} ({year})" if year else ptype
        if src:
            desc = f"{desc} — {src}"
        out_feats.append({
            "type": "Feature",
            "properties": {
                "name": f"{pname} ({ptype})",
                "fault_class": "paleoseismic_site",
                "slip_sense": "Normal (down-to-east)",
                "slip_rate": "1–2 mm/yr (Holocene)",
                "age": "Holocene",
                "description": desc,
                "source": "WSGS The Teton Fault Paleoseismic Sites (FeatureServer/0)",
            },
            "geometry": geom,
        })

    # (b) WSGS Hazards Quaternary Faults
    wsgs_qf = query_arcgis_geojson(WSGS_HAZARDS_FAULTS, "wsgs_hazards_faults", refresh=refresh)
    for f in wsgs_qf:
        geom = clip_geom_to_bbox(f.get("geometry"), keep_types={"LineString", "MultiLineString"})
        if not geom:
            continue
        p = f.get("properties") or {}
        fname = (p.get("faultname") or "Quaternary fault").strip()
        sec = (p.get("sectionnam") or "").strip()
        if sec:
            fname = f"{fname} ({sec})"
        dip = (p.get("dip_direct") or "").strip()
        ltype = (p.get("linetype") or "").strip()
        scale = (p.get("mapped_sca") or "").strip()
        desc_parts = [x for x in [ltype, f"Dip: {dip}" if dip and dip != "Unspecified" else "", f"Scale: {scale}" if scale else ""] if x]
        out_feats.append({
            "type": "Feature",
            "properties": {
                "name": fname,
                "fault_class": "quaternary_fault",
                "slip_sense": (p.get("slipsense") or "").strip(),
                "slip_rate": (p.get("sliprate") or "").strip(),
                "age": (p.get("age") or "Quaternary").strip(),
                "description": "; ".join(desc_parts) or "WSGS Quaternary fault",
                "source": "WSGS Geologic Hazards Quaternary Faults (Hazards/Faults/MapServer/0)",
            },
            "geometry": geom,
        })

    # (c) USGS National QFaults Database (Layer 21)
    usgs_qf = query_arcgis_geojson(USGS_QFAULTS_NAT, "usgs_qfaults_21", refresh=refresh)
    for f in usgs_qf:
        geom = clip_geom_to_bbox(f.get("geometry"), keep_types={"LineString", "MultiLineString"})
        if not geom:
            continue
        p = f.get("properties") or {}
        fname = (p.get("fault_name") or "USGS Quaternary fault").strip()
        sec = (p.get("section_name") or "").strip()
        if sec:
            fname = f"{fname} — {sec}"
        dip = (p.get("dip_direction") or "").strip()
        ltype = (p.get("linetype") or "").strip()
        certainty = (p.get("mapped_certainty") or "").strip()
        scale = (p.get("mapped_scale") or "").strip()
        fcls = (p.get("class") or "").strip()
        desc_parts = [
            x for x in [
                ltype,
                f"Class {fcls}" if fcls else "",
                f"Dip {dip}" if dip and dip != "Unspecified" else "",
                f"Certainty: {certainty}" if certainty else "",
                f"Scale: {scale}" if scale else "",
            ] if x
        ]
        out_feats.append({
            "type": "Feature",
            "properties": {
                "name": fname,
                "fault_class": "usgs_qfault",
                "slip_sense": (p.get("slip_sense") or "").strip(),
                "slip_rate": (p.get("slip_rate") or "").strip(),
                "age": (p.get("age") or "Quaternary").strip(),
                "description": "; ".join(desc_parts) or "USGS Quaternary Fault and Fold Database",
                "source": "USGS Quaternary Fault and Fold Database (Qfaults/MapServer/21)",
            },
            "geometry": geom,
        })

    # (d) WSGS 1:500k Bedrock Faults
    br_faults = query_arcgis_geojson(WSGS_BEDROCK_FAULTS, "wsgs_bedrock_faults_500k", refresh=refresh)
    for f in br_faults:
        geom = clip_geom_to_bbox(f.get("geometry"), keep_types={"LineString", "MultiLineString"})
        if not geom:
            continue
        p = f.get("properties") or {}
        desc_raw = (p.get("descript") or "bedrock fault").strip()
        dl = desc_raw.lower()
        if "thrust" in dl:
            slip = "Thrust / Reverse"
            label = "Thrust fault (500k bedrock)"
        elif "normal" in dl:
            slip = "Normal"
            label = "Normal fault (500k bedrock)"
        else:
            slip = "Unspecified"
            label = desc_raw.capitalize()
        out_feats.append({
            "type": "Feature",
            "properties": {
                "name": label,
                "fault_class": "bedrock_fault",
                "slip_sense": slip,
                "slip_rate": "",
                "age": "Pre-Quaternary / Laramide–Sevier or Cenozoic",
                "description": f"WSGS 1:500k bedrock map line: {desc_raw}",
                "source": "WSGS Wyoming Bedrock Geology 1:500,000 Faults (FeatureServer/1)",
            },
            "geometry": geom,
        })

    # (e) WSGS 1:100k Surficial Map Faults (WestJacksonLake + Jackson OFR-2016-6)
    wjl_lines = query_arcgis_geojson(WSGS_WJL_SURF_LINES, "wsgs_wjl_lines", refresh=refresh)
    for f in wjl_lines:
        p = f.get("properties") or {}
        ltype = str(p.get("Type") or "").strip()
        if "fault" not in ltype.lower():
            continue
        geom = clip_geom_to_bbox(f.get("geometry"), keep_types={"LineString", "MultiLineString"})
        if not geom:
            continue
        label = str(p.get("Label") or ltype).strip()
        concealed = "concealed" if str(p.get("IsConcealed") or "").lower() == "y" else "exposed"
        slip = "Normal" if "normal" in ltype.lower() else ("Thrust" if "thrust" in ltype.lower() else "Unspecified")
        out_feats.append({
            "type": "Feature",
            "properties": {
                "name": label,
                "fault_class": "surficial_100k_fault",
                "slip_sense": slip,
                "slip_rate": "",
                "age": "Quaternary",
                "description": f"{ltype} ({concealed})",
                "source": "WSGS OFR-2021-3 (West Jackson Lake 1:100k Surficial Map)",
            },
            "geometry": geom,
        })

    # Append Jackson OFR-2016-6 surficial faults (Hoback, East Gros Ventre, Phillips Valley)
    out_feats.extend(ofr2016_faults)

    counts = Counter(feat["properties"]["fault_class"] for feat in out_feats)
    legend = [
        {
            "fault_class": fc,
            "label": label,
            "color_hex": color_hex,
            "count": counts.get(fc, 0),
        }
        for fc, label, color_hex in FAULT_LEGEND_META
    ]

    out_path = DATA_DIR / "faults.geojson"
    sz, tol = simplify_geojson_if_large(out_feats, out_path)
    print(f"    -> {len(out_feats)} fault features, breakdown={dict(counts)}, {sz/1024:.1f} KB (simplify={tol})")
    return out_feats, legend


# ---------------------------------------------------------------------------
# 4. Aquifer Hydrogeologic Units
# ---------------------------------------------------------------------------

def _num(val: Any) -> float | int | None:
    if val is None or val == "":
        return None
    try:
        fv = float(val)
        return int(fv) if fv.is_integer() else round(fv, 3)
    except (TypeError, ValueError):
        return None


def build_aquifers(refresh: bool) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    print("[4/5] Fetching WSGS Groundwater Atlas Aquifer Hydrogeologic Units...")
    raw_feats = query_arcgis_geojson(WSGS_AQUIFERS, "wsgs_aquifers_6", refresh=refresh)
    out_feats: list[dict[str, Any]] = []
    legend_map: dict[str, dict[str, Any]] = {}

    for f in raw_feats:
        geom = clip_geom_to_bbox(f.get("geometry"), keep_types={"Polygon", "MultiPolygon"})
        if not geom:
            continue
        p = f.get("properties") or {}
        hs_unit = str(p.get("HS_UNIT") or "Unknown").strip()
        unit_age = str(p.get("UNIT_AGE") or "").strip()
        rt1 = str(p.get("ROCKTYPE1") or "").strip()
        rt2 = str(p.get("ROCKTYPE2") or "").strip()
        color_hex = color_for_aquifer(hs_unit, rt1)

        props = {
            "hs_unit": hs_unit,
            "unit_age": unit_age,
            "rocktype1": rt1,
            "rocktype2": rt2,
            "well_count": _num(p.get("WELL_COUNT")),
            "flow_low_gpm": _num(p.get("WELL_FLOW_LOW")),
            "flow_high_gpm": _num(p.get("WELL_FLOW_HIGH")),
            "spec_cap_low": _num(p.get("SPECIFIC_CAPACITY_LOW")),
            "spec_cap_high": _num(p.get("SPECIFIC_CAPACITY_HIGH")),
            "transmissivity_low": _num(p.get("TRANSMISSIVITY_LOW")),
            "transmissivity_high": _num(p.get("TRANSMISSIVITY_HIGH")),
            "color_hex": color_hex,
            "source": "WSGS Wyoming Groundwater Atlas — Aquifer Characteristics (MapServer/6)",
        }
        out_feats.append({"type": "Feature", "properties": props, "geometry": geom})

        if hs_unit not in legend_map:
            legend_map[hs_unit] = {
                "hs_unit": hs_unit,
                "unit_age": unit_age,
                "rocktype1": rt1,
                "color_hex": color_hex,
                "count": 0,
            }
        legend_map[hs_unit]["count"] += 1

    legend = sorted(legend_map.values(), key=lambda x: (-x["count"], x["hs_unit"]))
    out_path = DATA_DIR / "aquifers.geojson"
    sz, tol = simplify_geojson_if_large(out_feats, out_path)
    print(f"    -> {len(out_feats)} aquifer polygons, {len(legend)} units, {sz/1024:.1f} KB (simplify={tol})")
    return out_feats, legend


# ---------------------------------------------------------------------------
# 5. Landslides
# ---------------------------------------------------------------------------

def build_landslides(refresh: bool) -> list[dict[str, Any]]:
    print("[5/5] Fetching WSGS Hazards Landslides (detailed 1:24k inventory)...")
    # Layer 0 is the full-resolution WSGS Wyoming Landslides inventory with LS_Description,
    # DeepSeatedTxt, and Landslide_Quad (far richer than generalized Layer 1 for Teton Pass,
    # Wilson, and Fall Creek). Fall back to Layer 1 only if Layer 0 fails.
    try:
        raw_feats = query_arcgis_geojson(WSGS_LANDSLIDES_DETAIL, "wsgs_landslides_0", refresh=refresh)
        src_label = "WSGS Wyoming Landslides Inventory (Hazards/Landslides/MapServer/0)"
        detailed = True
    except Exception as exc:
        print(f"    WARN: Layer 0 failed ({exc}); falling back to generalized Layer 1")
        raw_feats = query_arcgis_geojson(WSGS_LANDSLIDES_GEN, "wsgs_landslides_1", refresh=refresh)
        src_label = "WSGS Wyoming Landslides Generalized (Hazards/Landslides/MapServer/1)"
        detailed = False

    out_feats: list[dict[str, Any]] = []
    for f in raw_feats:
        geom = clip_geom_to_bbox(f.get("geometry"), keep_types={"Polygon", "MultiPolygon"})
        if not geom:
            continue
        p = f.get("properties") or {}
        ls_type = str(p.get("LS_TYPE") or "ls").strip()
        if detailed:
            ls_desc = str(p.get("LS_Description") or ls_type).strip()
            deep = str(p.get("DeepSeatedTxt") or "").strip()
            quad = str(p.get("Landslide_Quad") or "").strip()
            confidence = "Deep-seated (1:24k mapped)" if deep.lower() == "yes" else "Surficial/shallow (1:24k mapped)"
            extra = [x for x in [f"Deep-seated: {deep}" if deep else "", f"Quad: {quad}" if quad else ""] if x]
            description = f"{ls_desc} ({'; '.join(extra)})" if extra else ls_desc
        else:
            notes = str(p.get("Notes") or "").strip()
            confidence = "Generalized WSGS inventory"
            description = notes or f"Landslide deposit ({ls_type})"

        out_feats.append({
            "type": "Feature",
            "properties": {
                "type": ls_type,
                "confidence": confidence,
                "description": description,
                "source": src_label,
            },
            "geometry": geom,
        })

    out_path = DATA_DIR / "landslides.geojson"
    sz, tol = simplify_geojson_if_large(out_feats, out_path)
    print(f"    -> {len(out_feats)} landslide polygons, {sz/1024:.1f} KB (simplify={tol})")
    return out_feats


# ---------------------------------------------------------------------------
# 6. Wilson / Fall Creek Diagnostics & Legend JSON
# ---------------------------------------------------------------------------

def summarize_wilson_fall_creek(
    bedrock_feats: list[dict[str, Any]],
    surficial_feats: list[dict[str, Any]],
    aquifer_feats: list[dict[str, Any]],
    landslide_feats: list[dict[str, Any]],
    fault_feats: list[dict[str, Any]],
) -> tuple[str, dict[str, Any]]:
    def top_area_units(feats: list[dict[str, Any]], key_fn) -> list[tuple[str, float, int]]:
        area_by_key: dict[str, float] = {}
        cnt_by_key: dict[str, int] = {}
        for f in feats:
            g = shape(f["geometry"])
            if not g.intersects(WILSON_FC_BOX):
                continue
            inter = g.intersection(WILSON_FC_BOX)
            if inter.is_empty:
                continue
            k = key_fn(f["properties"])
            area_by_key[k] = area_by_key.get(k, 0.0) + inter.area
            cnt_by_key[k] = cnt_by_key.get(k, 0) + 1
        total = sum(area_by_key.values()) or 1.0
        ranked = sorted(area_by_key.items(), key=lambda x: -x[1])
        return [(k, 100.0 * a / total, cnt_by_key[k]) for k, a in ranked]

    def _short_br(name: str) -> str:
        s = re.split(r"\s*\(TB\)|\s*-\s*Includes|\s+or\s+Madison|\s+or\s+Phosphoria", name)[0].strip()
        return s.rstrip(",;")

    br_top = top_area_units(bedrock_feats, lambda p: f"{p['symbol']} ({_short_br(p['unit_name'])})")
    sf_top = top_area_units(surficial_feats, lambda p: f"{p['map_unit']} ({p['name']})")
    aq_top = top_area_units(aquifer_feats, lambda p: p["hs_unit"])

    ls_wfc = sum(1 for f in landslide_feats if shape(f["geometry"]).intersects(WILSON_FC_BOX))
    fl_wfc = sum(1 for f in fault_feats if shape(f["geometry"]).intersects(WILSON_FC_BOX))

    br_str = ", ".join(f"{k} ({pct:.1f}%)" for k, pct, _ in br_top[:6])
    sf_str = ", ".join(f"{k} ({pct:.1f}%)" for k, pct, _ in sf_top[:6])
    aq_str = ", ".join(f"{k} ({pct:.1f}%)" for k, pct, _ in aq_top[:4])

    summary = (
        "Wilson & Fall Creek corridor (43.34°–43.54°N, -110.98°–-110.76°W) sits at the structural junction of the "
        "Teton normal fault system, the Sevier-Laramide Jackson/Cache Creek thrust belt, and the Snake River / Fish Creek "
        "alluvial valley. Dominant bedrock units by area: "
        f"{br_str}. "
        "Dominant 1:100k surficial units (seamless WSGS OFR-2016-6 south of 43.50°N + OFR-2021-3 north of 43.50°N): "
        f"{sf_str}. "
        "Primary mapped hydrogeologic units: "
        f"{aq_str}. "
        f"The corridor contains {ls_wfc} mapped WSGS landslide polygons (concentrated along Teton Pass, Phillips Ridge, "
        f"and Fall Creek slopes) and {fl_wfc} mapped fault/scarp features."
    )
    diag = {
        "bedrock_top": br_top[:8],
        "surficial_top": sf_top[:8],
        "aquifer_top": aq_top[:6],
        "landslides_in_wfc": ls_wfc,
        "faults_in_wfc": fl_wfc,
    }
    return summary, diag


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch WSGS/USGS geology layers for POWJH Water Map.")
    parser.add_argument("--refresh", action="store_true", help="Re-download raw sources ignoring cache.")
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    bedrock_feats, bedrock_legend = build_bedrock(args.refresh)
    surficial_feats, surficial_legend, ofr2016_faults = build_surficial(args.refresh)
    fault_feats, fault_legend = build_faults(ofr2016_faults, args.refresh)
    aquifer_feats, aquifer_legend = build_aquifers(args.refresh)
    landslide_feats = build_landslides(args.refresh)

    wfc_summary, wfc_diag = summarize_wilson_fall_creek(
        bedrock_feats, surficial_feats, aquifer_feats, landslide_feats, fault_feats
    )

    coverage_note = (
        "Seamless 1:100,000 WSGS surficial geologic coverage across the entire Wyoming portion of the study bbox "
        "[-111.06, 43.25, -110.50, 43.68] (west of -111.00°W is the narrow Idaho sliver across Teton Pass): "
        "(1) North of 43.50°N, west of -110.50°W: WSGS OFR-2021-3 (West Jackson Lake 1:100k Surficial, ArcGIS REST); "
        "(2) North of 43.50°N, east of -110.50°W: WSGS OFR-2022-4 (East Jackson Lake 1:100k Surficial, ArcGIS REST); "
        "(3) South of 43.50°N (covering Wilson, Fall Creek Road, Teton Pass, Jackson, South Park, Munger Mountain, "
        "Camp Davis, and Hoback): WSGS OFR-2016-6 (Jackson 30'x60' 1:100k Surficial, official WSGS shapefile "
        "gis-2016-ofr-16-6.zip reprojected NAD27 UTM 12N -> WGS84). Note: WSGS does not publish OFR-2016-6 or the "
        "1:24k Teton Village/Jackson Love Map Series (LMS-1..9) or USGS Teton Pass (GQ-793) / Rendezvous Peak (GQ-980) "
        "quads as live ArcGIS REST services, so fetching the official WSGS OFR-2016-6 GIS archive closes the southern "
        "1:100k coverage gap completely. Bedrock geology (1:500k), aquifers (Groundwater Atlas), faults (WSGS Teton "
        "Fault LiDAR + WSGS Hazards + USGS QFaults + WSGS 500k + WSGS 100k), and landslides (WSGS detailed 1:24k "
        "inventory, Layer 0) cover the full Wyoming study region (and USGS QFaults extends into the Idaho border sliver)."
    )

    legend_doc = {
        "generated_at": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "coverage_note": coverage_note,
        "wilson_fall_creek_summary": wfc_summary,
        "bedrock": bedrock_legend,
        "surficial": surficial_legend,
        "aquifers": aquifer_legend,
        "faults": fault_legend,
    }
    legend_path = DATA_DIR / "geology_legend.json"
    legend_path.write_text(json.dumps(legend_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n=== Wilson / Fall Creek Top Units (by area in 43.34-43.54N, -110.98..-110.76W) ===")
    print("  Bedrock:")
    for k, pct, cnt in wfc_diag["bedrock_top"]:
        print(f"    {pct:5.1f}% ({cnt:2d} polys)  {k}")
    print("  Surficial 1:100k:")
    for k, pct, cnt in wfc_diag["surficial_top"]:
        print(f"    {pct:5.1f}% ({cnt:2d} polys)  {k}")
    print("  Aquifers:")
    for k, pct, cnt in wfc_diag["aquifer_top"]:
        print(f"    {pct:5.1f}% ({cnt:2d} polys)  {k}")
    print(f"  Landslides in Wilson/Fall Creek: {wfc_diag['landslides_in_wfc']}")
    print(f"  Faults/scarps in Wilson/Fall Creek: {wfc_diag['faults_in_wfc']}")

    print("\n=== Output Files ===")
    for fname in [
        "geology_bedrock.geojson",
        "geology_surficial_100k.geojson",
        "faults.geojson",
        "aquifers.geojson",
        "landslides.geojson",
        "geology_legend.json",
    ]:
        p = DATA_DIR / fname
        print(f"  {p.name:32s} {p.stat().st_size/1024:8.1f} KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
