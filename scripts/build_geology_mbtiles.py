#!/usr/bin/env python3
"""Build seamless multi-tier Jackson Hole geology MBTiles and unit catalog.

Assembles a zero-overlap 4-tier priority stack covering BBOX
[-111.06, 43.25, -110.50, 43.68]:
  1. authoritative_1_24k_lms          (1:24,000 WSGS LMS quads in geology_detailed.geojson)
  2. authoritative_1_62k_gri          (1:62,500 NPS GRI I-2031 in geology_detailed.geojson)
  3. vectorized_1_24k_scan            (1:24,000 vectorized analog scans in geology_analog_vectorized.geojson)
  4. authoritative_100k_500k_fallback (non-R* 1:100k surficial + 1:500k bedrock fallback)

Outputs:
  - data/geology.mbtiles              (MVT v2.1, gzipped PBF, z9..z15, 64/4096 buffer, TMS row)
      Layers: geology_units, geology_contacts, geology_labels, faults
  - data/geology_unit_catalog.json    (full descriptions & citations keyed by symbol|source_tier + symbol)

Usage:
  ~/.venv/bin/python scripts/build_geology_mbtiles.py
  ~/.venv/bin/python scripts/build_geology_mbtiles.py --allow-missing-analog \\
      --out-mbtiles /hd2/cache/powjh-water-map/test_mbtiles/test.mbtiles \\
      --out-catalog /hd2/cache/powjh-water-map/test_mbtiles/test_catalog.json
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import json
import math
import multiprocessing
import os
import re
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import shapely
from shapely.geometry import (
    GeometryCollection,
    LineString,
    MultiLineString,
    MultiPolygon,
    Point,
    Polygon,
    box,
    shape,
)
from shapely.ops import linemerge, polylabel, unary_union
from shapely.strtree import STRtree

# Ensure sibling mvt_encoder.py is importable regardless of cwd
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import mvt_encoder as mvt

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

REPO_DIR = SCRIPT_DIR.parent
DEFAULT_DATA_DIR = REPO_DIR / "data"

BBOX = (-111.06, 43.25, -110.50, 43.68)  # (west, south, east, north)
CENTER = (-110.84, 43.47, 12)
MIN_ZOOM = 9
MAX_ZOOM = 15
EXTENT = mvt.EXTENT  # 4096
BUFFER_PX = 64

# Web Mercator simplification tolerances (meters) per zoom
SIMPLIFY_TOL_M: dict[int, float] = {
    9: 150.0,
    10: 80.0,
    11: 40.0,
    12: 20.0,
    13: 10.0,
    14: 4.0,
    15: 1.5,
}

# Minimum polygon Web Mercator area (m^2) to retain after clipping
MIN_POLY_AREA_M2 = 25.0

# Grid precision (meters in EPSG:3857) for robust non-overlapping topological ops
PRECISION_GRID_M = 0.1

TIER_PRIORITY: dict[str, int] = {
    "authoritative_1_24k_lms": 1,
    "authoritative_1_62k_gri": 2,
    "vectorized_1_24k_scan": 3,
    "authoritative_100k_500k_fallback": 4,
}


# ---------------------------------------------------------------------------
# Fast Vectorized Projection & Geometry Cleanup Helpers
# ---------------------------------------------------------------------------


def _wgs84_to_merc_coords(xy: np.ndarray) -> np.ndarray:
    lon_r = np.radians(xy[:, 0])
    lat_c = np.clip(xy[:, 1], -mvt.MAX_MERCATOR_LAT, mvt.MAX_MERCATOR_LAT)
    lat_r = np.radians(lat_c)
    out = np.empty_like(xy, dtype=np.float64)
    out[:, 0] = mvt.EARTH_RADIUS_M * lon_r
    out[:, 1] = mvt.EARTH_RADIUS_M * np.log(np.tan(np.pi / 4.0 + lat_r / 2.0))
    return out


def to_mercator(geom: Any) -> Any:
    """Reproject a Shapely geometry from WGS84 lon/lat to EPSG:3857 Web Mercator meters."""
    return shapely.transform(geom, _wgs84_to_merc_coords)


def ground_area_km2(geom_merc: Any) -> float:
    """Compute true ground area (km^2) from an EPSG:3857 geometry using centroid latitude."""
    if geom_merc is None or geom_merc.is_empty:
        return 0.0
    area_m2 = geom_merc.area
    if area_m2 <= 0.0:
        return 0.0
    c = geom_merc.centroid
    _, lat = mvt.mercator_to_lonlat(c.x, c.y)
    scale = math.cos(math.radians(lat))
    return (area_m2 * scale * scale) / 1_000_000.0


def extract_polygonal(geom: Any, min_area_m2: float = MIN_POLY_AREA_M2) -> Polygon | MultiPolygon | None:
    """Normalize geometry to a valid Polygon/MultiPolygon, dropping non-polygonal artifacts & tiny slivers."""
    if geom is None or geom.is_empty:
        return None
    if not geom.is_valid:
        geom = shapely.make_valid(geom)
    if geom.is_empty:
        return None

    polys: list[Polygon] = []

    def _collect(g: Any) -> None:
        gt = g.geom_type
        if gt == "Polygon":
            if g.area >= min_area_m2:
                polys.append(g)
        elif gt == "MultiPolygon":
            for p in g.geoms:
                if p.area >= min_area_m2:
                    polys.append(p)
        elif gt == "GeometryCollection":
            for sub in g.geoms:
                _collect(sub)

    _collect(geom)
    if not polys:
        return None
    if len(polys) == 1:
        return polys[0]
    return MultiPolygon(polys)


def extract_linear(geom: Any, min_len_m: float = 1.0) -> list[LineString]:
    """Extract LineString segments from any Shapely geometry, ignoring Points and tiny stubs."""
    if geom is None or geom.is_empty:
        return []
    out: list[LineString] = []

    def _collect(g: Any) -> None:
        gt = g.geom_type
        if gt == "LineString":
            if g.length >= min_len_m:
                out.append(g)
        elif gt == "MultiLineString":
            for ls in g.geoms:
                if ls.length >= min_len_m:
                    out.append(ls)
        elif gt == "GeometryCollection":
            for sub in g.geoms:
                _collect(sub)

    _collect(geom)
    return out


def safe_clip_rect(geom: Any, min_x: float, min_y: float, max_x: float, max_y: float) -> Any:
    """Clip a geometry to a rectangle using fast GEOS clip_by_rect with intersection fallback."""
    try:
        return shapely.clip_by_rect(geom, min_x, min_y, max_x, max_y)
    except Exception:
        try:
            g_valid = shapely.make_valid(geom)
            return g_valid.intersection(box(min_x, min_y, max_x, max_y))
        except Exception:
            return GeometryCollection()


def extract_quad_id(source: str, default: str = "") -> str:
    """Extract compact quad/publication ID (e.g. LMS-9, I-2031, OFR-2016-6) from a source citation."""
    if not source:
        return default
    for pattern in (r"\bLMS-\d+\b", r"\bI-\d+\b", r"\bOFR-\d{4}-\d+\b", r"\bGQ-\d+\b", r"\bMF-\d+\b"):
        m = re.search(pattern, source)
        if m:
            return m.group(0)
    return default


def clean_str(val: Any) -> str:
    if val is None:
        return ""
    return str(val).strip()


# ---------------------------------------------------------------------------
# Priority Stack Loading & Zero-Overlap Clipping
# ---------------------------------------------------------------------------


def _dedup_intra_tier(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Eliminate any overlapping polygons within a single tier cleanly.

    Preserves completely enclosed islands (cuts holes in enclosing parents) and
    resolves partial boundary overlaps deterministically (earlier index wins).
    """
    if len(records) <= 1:
        return records
    geoms = [r["geom"] for r in records]
    tree = STRtree(geoms)

    # 1. Partial overlaps: earlier index keeps boundary, later index gets clipped
    i_ov, j_ov = tree.query(geoms, predicate="overlaps")
    masks: dict[int, list[int]] = {}
    for i, j in zip(i_ov, j_ov):
        a, b = int(i), int(j)
        if a < b:
            masks.setdefault(b, []).append(a)

    # 2. Containment: inner island cuts hole in enclosing outer polygon
    i_ct, j_ct = tree.query(geoms, predicate="contains")
    for i, j in zip(i_ct, j_ct):
        a, b = int(i), int(j)
        if a != b:
            masks.setdefault(a, []).append(b)

    if not masks:
        return records

    out: list[dict[str, Any]] = []
    for idx, rec in enumerate(records):
        cutters = masks.get(idx)
        if not cutters:
            out.append(rec)
            continue
        try:
            mask = unary_union([geoms[c] for c in cutters])
            diff = rec["geom"].difference(mask)
            cleaned = extract_polygonal(shapely.set_precision(diff, PRECISION_GRID_M))
        except Exception:
            cleaned = extract_polygonal(shapely.make_valid(rec["geom"]))
        if cleaned is not None:
            new_rec = dict(rec)
            new_rec["geom"] = cleaned
            out.append(new_rec)
    return out


def _clip_tier_against_higher(
    candidates: list[dict[str, Any]],
    higher_geoms: list[Any],
) -> list[dict[str, Any]]:
    """Clip candidate tier polygons strictly outside all already-accepted higher-tier polygons."""
    if not candidates:
        return []
    if not higher_geoms:
        return _dedup_intra_tier(candidates)

    higher_tree = STRtree(higher_geoms)
    clipped: list[dict[str, Any]] = []
    for rec in candidates:
        g = rec["geom"]
        hit_idxs = higher_tree.query(g, predicate="intersects")
        if len(hit_idxs) > 0:
            try:
                local_mask = unary_union([higher_geoms[int(i)] for i in hit_idxs])
                diff = g.difference(local_mask)
                g = extract_polygonal(shapely.set_precision(diff, PRECISION_GRID_M))
            except Exception:
                try:
                    local_mask = unary_union([shapely.make_valid(higher_geoms[int(i)]) for i in hit_idxs])
                    diff = shapely.make_valid(g).difference(local_mask)
                    g = extract_polygonal(diff)
                except Exception:
                    g = None
            if g is None:
                continue
        new_rec = dict(rec)
        new_rec["geom"] = g
        clipped.append(new_rec)

    return _dedup_intra_tier(clipped)


def _load_geojson_features(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    return data.get("features", [])


def _prep_polygon(raw_geom: dict[str, Any] | None, bbox_merc: Polygon) -> Polygon | MultiPolygon | None:
    if not raw_geom:
        return None
    g = shape(raw_geom)
    if g.is_empty:
        return None
    g_merc = to_mercator(g)
    if not g_merc.is_valid:
        g_merc = shapely.make_valid(g_merc)
    g_clip = safe_clip_rect(g_merc, *bbox_merc.bounds)
    if g_clip.is_empty:
        return None
    g_snap = shapely.set_precision(g_clip, PRECISION_GRID_M)
    return extract_polygonal(g_snap)


def build_priority_stack(
    data_dir: Path,
    analog_path: Path | None,
    allow_missing_analog: bool,
    bbox_merc: Polygon,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Load all geology tiers, clip to zero overlap, and return (records, tier_stats)."""
    detailed_path = data_dir / "geology_detailed.geojson"
    surficial_path = data_dir / "geology_surficial_100k.geojson"
    bedrock_path = data_dir / "geology_bedrock.geojson"

    detailed_feats = _load_geojson_features(detailed_path)
    surficial_feats = _load_geojson_features(surficial_path)
    bedrock_feats = _load_geojson_features(bedrock_path)

    analog_feats: list[dict[str, Any]] = []
    if analog_path and analog_path.exists():
        analog_feats = _load_geojson_features(analog_path)
    elif not allow_missing_analog:
        raise FileNotFoundError(
            f"Missing analog vectorized geology file: {analog_path}\n"
            "Run Worker 1's analog vectorization script first, or pass --allow-missing-analog for a dry run."
        )

    # --- Tier 1: authoritative_1_24k_lms ---
    t1_raw: list[dict[str, Any]] = []
    for f in detailed_feats:
        p = f.get("properties") or {}
        if p.get("scale") != "1:24,000":
            continue
        geom = _prep_polygon(f.get("geometry"), bbox_merc)
        if geom is None:
            continue
        src = clean_str(p.get("source"))
        sym = clean_str(p.get("symbol")) or "Unk"
        t1_raw.append(
            {
                "geom": geom,
                "symbol": sym,
                "unit_name": clean_str(p.get("unit_name")) or sym,
                "unit_age": clean_str(p.get("unit_age")),
                "unit_description": clean_str(p.get("unit_description")),
                "color_hex": clean_str(p.get("color_hex")) or "#D8D0C0",
                "scan_color_hex": "",
                "scale": "1:24,000",
                "source_tier": "authoritative_1_24k_lms",
                "quad_id": extract_quad_id(src, "LMS"),
                "source": src,
                "unit_confidence": "",
                "cross_ref_100k": "",
                "cross_ref_500k": "",
            }
        )
    t1 = _dedup_intra_tier(t1_raw)
    accepted: list[dict[str, Any]] = list(t1)
    higher_geoms: list[Any] = [r["geom"] for r in accepted]

    # --- Tier 2: authoritative_1_62k_gri ---
    t2_raw: list[dict[str, Any]] = []
    for f in detailed_feats:
        p = f.get("properties") or {}
        if p.get("scale") != "1:62,500":
            continue
        geom = _prep_polygon(f.get("geometry"), bbox_merc)
        if geom is None:
            continue
        src = clean_str(p.get("source"))
        sym = clean_str(p.get("symbol")) or "Unk"
        t2_raw.append(
            {
                "geom": geom,
                "symbol": sym,
                "unit_name": clean_str(p.get("unit_name")) or sym,
                "unit_age": clean_str(p.get("unit_age")),
                "unit_description": clean_str(p.get("unit_description")),
                "color_hex": clean_str(p.get("color_hex")) or "#D8D0C0",
                "scan_color_hex": "",
                "scale": "1:62,500",
                "source_tier": "authoritative_1_62k_gri",
                "quad_id": extract_quad_id(src, "I-2031"),
                "source": src,
                "unit_confidence": "",
                "cross_ref_100k": "",
                "cross_ref_500k": "",
            }
        )
    t2 = _clip_tier_against_higher(t2_raw, higher_geoms)
    accepted.extend(t2)
    higher_geoms.extend(r["geom"] for r in t2)

    # --- Tier 3: vectorized_1_24k_scan ---
    t3_raw: list[dict[str, Any]] = []
    for f in analog_feats:
        p = f.get("properties") or {}
        geom = _prep_polygon(f.get("geometry"), bbox_merc)
        if geom is None:
            continue
        sym = clean_str(p.get("symbol") or p.get("map_unit")) or "Unk"
        src = clean_str(p.get("source")) or "USGS NGMDB 1:24,000 scanned geologic map (vectorized)"
        quad_id = clean_str(p.get("quad_id") or p.get("quad")) or extract_quad_id(src, "SCAN-24K")
        color_hex = clean_str(p.get("color_hex")) or clean_str(p.get("scan_color_hex")) or "#D8D0C0"
        scan_color = clean_str(p.get("scan_color_hex"))
        conf = p.get("unit_confidence")
        if conf is None:
            conf = p.get("confidence", "")
        t3_raw.append(
            {
                "geom": geom,
                "symbol": sym,
                "unit_name": clean_str(p.get("unit_name") or p.get("name")) or sym,
                "unit_age": clean_str(p.get("unit_age") or p.get("age")),
                "unit_description": clean_str(p.get("unit_description") or p.get("description")),
                "color_hex": color_hex,
                "scan_color_hex": scan_color,
                "scale": clean_str(p.get("scale")) or "1:24,000",
                "source_tier": "vectorized_1_24k_scan",
                "quad_id": quad_id,
                "source": src,
                "unit_confidence": conf if isinstance(conf, (int, float)) else clean_str(conf),
                "cross_ref_100k": clean_str(p.get("cross_ref_100k")),
                "cross_ref_500k": clean_str(p.get("cross_ref_500k")),
            }
        )
    t3 = _clip_tier_against_higher(t3_raw, higher_geoms)
    accepted.extend(t3)
    higher_geoms.extend(r["geom"] for r in t3)

    # --- Tier 4a: authoritative_100k_500k_fallback (non-R* Quaternary 1:100k surficial) ---
    t4a_raw: list[dict[str, Any]] = []
    for f in surficial_feats:
        p = f.get("properties") or {}
        sym = clean_str(p.get("map_unit") or p.get("symbol"))
        if not sym or sym.startswith("R"):
            continue
        geom = _prep_polygon(f.get("geometry"), bbox_merc)
        if geom is None:
            continue
        src = clean_str(p.get("source"))
        desc = clean_str(p.get("description") or p.get("full_name"))
        gmat = clean_str(p.get("geomaterial"))
        if gmat and gmat.lower() not in desc.lower():
            desc = f"{desc} ({gmat})" if desc else gmat
        t4a_raw.append(
            {
                "geom": geom,
                "symbol": sym,
                "unit_name": clean_str(p.get("name") or p.get("full_name")) or sym,
                "unit_age": clean_str(p.get("age")) or "Quaternary",
                "unit_description": desc,
                "color_hex": clean_str(p.get("color_hex")) or "#E2D9C0",
                "scan_color_hex": "",
                "scale": "1:100,000",
                "source_tier": "authoritative_100k_500k_fallback",
                "quad_id": extract_quad_id(src, "WSGS-100k"),
                "source": src,
                "unit_confidence": "",
                "cross_ref_100k": "",
                "cross_ref_500k": "",
            }
        )
    t4a = _clip_tier_against_higher(t4a_raw, higher_geoms)
    accepted.extend(t4a)
    higher_geoms.extend(r["geom"] for r in t4a)

    # --- Tier 4b: authoritative_100k_500k_fallback (1:500k bedrock) ---
    t4b_raw: list[dict[str, Any]] = []
    for f in bedrock_feats:
        p = f.get("properties") or {}
        sym = clean_str(p.get("symbol")) or "Unk"
        geom = _prep_polygon(f.get("geometry"), bbox_merc)
        if geom is None:
            continue
        src = clean_str(p.get("source"))
        t4b_raw.append(
            {
                "geom": geom,
                "symbol": sym,
                "unit_name": clean_str(p.get("unit_name")) or sym,
                "unit_age": clean_str(p.get("unit_age")),
                "unit_description": clean_str(p.get("unit_description")),
                "color_hex": clean_str(p.get("color_hex")) or "#C8BFA8",
                "scan_color_hex": "",
                "scale": "1:500,000",
                "source_tier": "authoritative_100k_500k_fallback",
                "quad_id": "WSGS-500k",
                "source": src,
                "unit_confidence": "",
                "cross_ref_100k": "",
                "cross_ref_500k": "",
            }
        )
    t4b = _clip_tier_against_higher(t4b_raw, higher_geoms)
    accepted.extend(t4b)

    # Compute per-tier stats
    bbox_km2 = ground_area_km2(bbox_merc)
    tier_stats: dict[str, dict[str, Any]] = {}
    for label, group in [
        ("authoritative_1_24k_lms", t1),
        ("authoritative_1_62k_gri", t2),
        ("vectorized_1_24k_scan", t3),
        ("fallback_100k_surficial", t4a),
        ("fallback_500k_bedrock", t4b),
    ]:
        km2 = sum(ground_area_km2(r["geom"]) for r in group)
        tier_stats[label] = {
            "count": len(group),
            "area_km2": round(km2, 2),
            "pct_bbox": round((km2 / bbox_km2) * 100.0, 2) if bbox_km2 > 0 else 0.0,
        }

    return accepted, tier_stats


# ---------------------------------------------------------------------------
# Catalog Export
# ---------------------------------------------------------------------------


def build_unit_catalog(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Build compact lookup dictionary keyed by '{symbol}|{source_tier}' plus fallback '{symbol}'."""
    by_pair: dict[str, dict[str, Any]] = {}
    sources_by_pair: dict[str, set[str]] = {}

    for rec in records:
        sym = rec["symbol"]
        tier = rec["source_tier"]
        key = f"{sym}|{tier}"
        area = ground_area_km2(rec["geom"])
        if key not in by_pair:
            by_pair[key] = {
                "symbol": sym,
                "unit_name": rec["unit_name"],
                "unit_age": rec["unit_age"],
                "unit_description": rec["unit_description"],
                "scale": rec["scale"],
                "source_tier": tier,
                "source": rec["source"],
                "color_hex": rec["color_hex"],
                "count": 1,
                "area_km2": area,
            }
            sources_by_pair[key] = {rec["source"]} if rec["source"] else set()
        else:
            entry = by_pair[key]
            entry["count"] += 1
            entry["area_km2"] += area
            if len(rec["unit_description"]) > len(entry["unit_description"]):
                entry["unit_description"] = rec["unit_description"]
            if not entry["unit_age"] and rec["unit_age"]:
                entry["unit_age"] = rec["unit_age"]
            if rec["source"]:
                sources_by_pair[key].add(rec["source"])

    catalog: dict[str, dict[str, Any]] = {}
    for key in sorted(by_pair.keys()):
        entry = by_pair[key]
        srcs = sorted(sources_by_pair[key])
        if len(srcs) > 1:
            entry["source"] = "; ".join(srcs)
        entry["area_km2"] = round(entry["area_km2"], 3)
        catalog[key] = entry

    # Fallback entries keyed by bare symbol (highest-priority tier wins; tie-break by area)
    best_by_sym: dict[str, dict[str, Any]] = {}
    for entry in catalog.values():
        sym = entry["symbol"]
        rank = (TIER_PRIORITY.get(entry["source_tier"], 99), 0 if entry["scale"] == "1:100,000" else 1, -entry["area_km2"])
        prev = best_by_sym.get(sym)
        if prev is None or rank < prev["_rank"]:
            best_by_sym[sym] = {**entry, "_rank": rank}

    for sym in sorted(best_by_sym.keys()):
        if sym not in catalog:
            entry = dict(best_by_sym[sym])
            entry.pop("_rank", None)
            catalog[sym] = entry

    return catalog


# ---------------------------------------------------------------------------
# Derived Layers: Contacts, Labels, Faults
# ---------------------------------------------------------------------------


def extract_contacts(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Extract deduplicated unit boundary arcs and quad seams from stacked polygons."""
    if not records:
        return []
    geoms = [r["geom"] for r in records]
    boundaries = [g.boundary for g in geoms]
    tree = STRtree(geoms)
    i_idx, j_idx = tree.query(geoms, predicate="intersects")

    unit_segs: list[LineString] = []
    seam_segs: list[LineString] = []

    for i, j in zip(i_idx, j_idx):
        a, b = int(i), int(j)
        if a >= b:
            continue
        ra = records[a]
        rb = records[b]
        same_sym = ra["symbol"] == rb["symbol"]
        same_quad = ra["source_tier"] == rb["source_tier"] and ra["quad_id"] == rb["quad_id"]
        if same_sym and same_quad:
            continue

        try:
            shared = boundaries[a].intersection(boundaries[b])
        except Exception:
            continue

        lines = extract_linear(shared, min_len_m=1.0)
        if not lines:
            # Tiny floating-point boundary jitter fallback (0.5 m tolerance)
            try:
                shared2 = boundaries[a].intersection(geoms[b].buffer(0.5))
                lines = extract_linear(shared2, min_len_m=2.0)
            except Exception:
                lines = []
        if not lines:
            continue

        if not same_sym:
            unit_segs.extend(lines)
        else:
            seam_segs.extend(lines)

    contacts: list[dict[str, Any]] = []
    for ctype, segs in (("unit_boundary", unit_segs), ("quad_seam", seam_segs)):
        if not segs:
            continue
        snapped = [shapely.set_precision(s, PRECISION_GRID_M) for s in segs]
        snapped = [s for s in snapped if not s.is_empty and s.length >= 1.0]
        try:
            merged = linemerge(snapped)
            merged_lines = extract_linear(merged, min_len_m=10.0)
        except Exception:
            merged_lines = [s for s in snapped if s.length >= 10.0]
        for ls in merged_lines:
            contacts.append({"geom": ls, "properties": {"contact_type": ctype}})
    return contacts


def _label_min_zoom(area_km2: float) -> int:
    if area_km2 >= 5.0:
        return 10
    if area_km2 >= 1.5:
        return 11
    if area_km2 >= 0.4:
        return 12
    if area_km2 >= 0.08:
        return 13
    if area_km2 >= 0.015:
        return 14
    return 15


def build_labels(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compute polylabel label points with area-tiered min_zoom for every unit polygon."""
    labels: list[dict[str, Any]] = []
    for rec in records:
        g = rec["geom"]
        parts = [g] if g.geom_type == "Polygon" else list(g.geoms)
        parts.sort(key=lambda p: p.area, reverse=True)
        for idx, poly in enumerate(parts):
            area_km2 = ground_area_km2(poly)
            # Skip tiny satellite parts of a MultiPolygon, keep primary part if >= 0.0005 km^2
            if idx > 0 and area_km2 < 0.004:
                continue
            if area_km2 < 0.0005:
                continue
            tol = max(5.0, math.sqrt(poly.area) * 0.02)
            try:
                pt = polylabel(poly, tolerance=tol)
                if pt.is_empty or not isinstance(pt, Point):
                    pt = poly.representative_point()
            except Exception:
                pt = poly.representative_point()
            labels.append(
                {
                    "geom": pt,
                    "min_zoom": _label_min_zoom(area_km2),
                    "properties": {
                        "symbol": rec["symbol"],
                        "unit_name": rec["unit_name"],
                        "source_tier": rec["source_tier"],
                        "min_zoom": _label_min_zoom(area_km2),
                    },
                }
            )
    return labels


def load_faults(data_dir: Path, bbox_merc: Polygon) -> list[dict[str, Any]]:
    """Load faults/Teton scarps/paleoseismic trenches from data/faults.geojson into EPSG:3857."""
    faults_path = data_dir / "faults.geojson"
    if not faults_path.exists():
        return []
    feats = _load_geojson_features(faults_path)
    out: list[dict[str, Any]] = []
    for f in feats:
        raw_geom = f.get("geometry")
        if not raw_geom:
            continue
        g = to_mercator(shape(raw_geom))
        if g.is_empty:
            continue
        gt = g.geom_type
        if gt == "Point":
            if not bbox_merc.contains(g):
                continue
            g_clip = g
        elif gt in ("LineString", "MultiLineString"):
            g_clip = safe_clip_rect(g, *bbox_merc.bounds)
            if g_clip.is_empty:
                continue
        else:
            continue
        p = f.get("properties") or {}
        props = {
            "name": clean_str(p.get("name")),
            "fault_class": clean_str(p.get("fault_class")),
            "slip_sense": clean_str(p.get("slip_sense")),
            "age": clean_str(p.get("age")),
            "slip_rate": clean_str(p.get("slip_rate")),
            "source": clean_str(p.get("source")),
        }
        out.append({"geom": g_clip, "is_point": gt == "Point", "properties": props})
    return out


# ---------------------------------------------------------------------------
# Lightweight Tile Feature Properties
# ---------------------------------------------------------------------------


def _unit_tile_props(rec: dict[str, Any]) -> dict[str, Any]:
    props: dict[str, Any] = {
        "symbol": rec["symbol"],
        "unit_name": rec["unit_name"],
        "unit_age": rec["unit_age"],
        "color_hex": rec["color_hex"],
        "scale": rec["scale"],
        "source_tier": rec["source_tier"],
        "quad_id": rec["quad_id"],
    }
    if rec["scan_color_hex"]:
        props["scan_color_hex"] = rec["scan_color_hex"]
    if rec["unit_confidence"] != "" and rec["unit_confidence"] is not None:
        props["unit_confidence"] = rec["unit_confidence"]
    if rec["cross_ref_100k"]:
        props["cross_ref_100k"] = rec["cross_ref_100k"]
    if rec["cross_ref_500k"]:
        props["cross_ref_500k"] = rec["cross_ref_500k"]
    return props


# ---------------------------------------------------------------------------
# Per-Zoom Tile Rendering (fork-friendly shared globals for fast parallelism)
# ---------------------------------------------------------------------------

_Z_STATE: dict[str, Any] = {}


def _render_tile_batch(batch: list[tuple[int, int, int]]) -> list[tuple[int, int, int, bytes]]:
    """Render and gzip-compress a batch of XYZ tiles (z, x, y) using shared zoom state."""
    st = _Z_STATE
    unit_geoms = st["unit_geoms"]
    unit_props = st["unit_props"]
    unit_tree = st["unit_tree"]

    contact_geoms = st["contact_geoms"]
    contact_props = st["contact_props"]
    contact_tree = st["contact_tree"]

    label_geoms = st["label_geoms"]
    label_props = st["label_props"]
    label_tree = st["label_tree"]

    fault_geoms = st["fault_geoms"]
    fault_props = st["fault_props"]
    fault_is_pt = st["fault_is_pt"]
    fault_tree = st["fault_tree"]

    results: list[tuple[int, int, int, bytes]] = []

    for z, x, y in batch:
        tb = mvt.tile_bounds_mercator(z, x, y)
        min_x, min_y, max_x, max_y = tb
        tile_span = max_x - min_x
        buf_m = (BUFFER_PX / EXTENT) * tile_span
        c_min_x = min_x - buf_m
        c_min_y = min_y - buf_m
        c_max_x = max_x + buf_m
        c_max_y = max_y + buf_m
        clip_box = box(c_min_x, c_min_y, c_max_x, c_max_y)
        tile_box = box(min_x, min_y, max_x, max_y)

        layers: dict[str, list[dict[str, Any]]] = {}

        # 1. geology_units (Polygon)
        if unit_tree is not None:
            u_feats: list[dict[str, Any]] = []
            for idx in unit_tree.query(clip_box, predicate="intersects"):
                i = int(idx)
                clipped = safe_clip_rect(unit_geoms[i], c_min_x, c_min_y, c_max_x, c_max_y)
                if clipped.is_empty:
                    continue
                u_feats.append({"id": i + 1, "shapely": clipped, "properties": unit_props[i]})
            if u_feats:
                layers["geology_units"] = u_feats

        # 2. geology_contacts (LineString)
        if contact_tree is not None:
            c_feats: list[dict[str, Any]] = []
            for idx in contact_tree.query(clip_box, predicate="intersects"):
                i = int(idx)
                clipped = safe_clip_rect(contact_geoms[i], c_min_x, c_min_y, c_max_x, c_max_y)
                if clipped.is_empty:
                    continue
                c_feats.append({"id": i + 1, "shapely": clipped, "properties": contact_props[i]})
            if c_feats:
                layers["geology_contacts"] = c_feats

        # 3. geology_labels (Point, strictly within tile [min_x, max_x) x [min_y, max_y))
        if label_tree is not None:
            l_feats: list[dict[str, Any]] = []
            for idx in label_tree.query(tile_box, predicate="intersects"):
                i = int(idx)
                pt = label_geoms[i]
                if min_x <= pt.x < max_x and min_y <= pt.y < max_y:
                    l_feats.append({"id": i + 1, "shapely": pt, "properties": label_props[i]})
            if l_feats:
                layers["geology_labels"] = l_feats

        # 4. faults (LineString + Point trench sites)
        if fault_tree is not None:
            f_feats: list[dict[str, Any]] = []
            for idx in fault_tree.query(clip_box, predicate="intersects"):
                i = int(idx)
                if fault_is_pt[i]:
                    pt = fault_geoms[i]
                    if min_x <= pt.x < max_x and min_y <= pt.y < max_y:
                        f_feats.append({"id": i + 1, "shapely": pt, "properties": fault_props[i]})
                else:
                    clipped = safe_clip_rect(fault_geoms[i], c_min_x, c_min_y, c_max_x, c_max_y)
                    if not clipped.is_empty:
                        f_feats.append({"id": i + 1, "shapely": clipped, "properties": fault_props[i]})
            if f_feats:
                layers["faults"] = f_feats

        if not layers:
            continue
        pbf = mvt.encode_tile(layers, tile_bounds=tb, extent=EXTENT)
        if not pbf:
            continue
        gz = gzip.compress(pbf, compresslevel=6)
        tms_row = mvt.xyz_to_tms_y(z, y)
        results.append((z, x, tms_row, gz))

    return results


# ---------------------------------------------------------------------------
# MBTiles SQLite Writer
# ---------------------------------------------------------------------------


def build_vector_layers_json(min_zoom: int, max_zoom: int) -> str:
    meta = {
        "vector_layers": [
            {
                "id": "geology_units",
                "description": "Seamless multi-tier geologic units (1:24k LMS, 1:62.5k GRI, 1:24k analog scans, 1:100k/1:500k fallback)",
                "minzoom": min_zoom,
                "maxzoom": max_zoom,
                "fields": {
                    "symbol": "String",
                    "unit_name": "String",
                    "unit_age": "String",
                    "color_hex": "String",
                    "scan_color_hex": "String",
                    "scale": "String",
                    "source_tier": "String",
                    "quad_id": "String",
                    "unit_confidence": "String",
                    "cross_ref_100k": "String",
                    "cross_ref_500k": "String",
                },
            },
            {
                "id": "geology_contacts",
                "description": "Deduplicated geologic unit boundary arcs and quad/tier seams",
                "minzoom": min_zoom,
                "maxzoom": max_zoom,
                "fields": {
                    "contact_type": "String",
                },
            },
            {
                "id": "geology_labels",
                "description": "Polylabel interior label points tiered by polygon area",
                "minzoom": max(min_zoom, 10),
                "maxzoom": max_zoom,
                "fields": {
                    "symbol": "String",
                    "unit_name": "String",
                    "source_tier": "String",
                    "min_zoom": "Number",
                },
            },
            {
                "id": "faults",
                "description": "Teton Fault LiDAR scarps, Quaternary faults, 1:500k bedrock faults, and paleoseismic trench sites",
                "minzoom": min_zoom,
                "maxzoom": max_zoom,
                "fields": {
                    "name": "String",
                    "fault_class": "String",
                    "slip_sense": "String",
                    "age": "String",
                    "slip_rate": "String",
                    "source": "String",
                },
            },
        ]
    }
    return json.dumps(meta, separators=(",", ":"))


def init_mbtiles_db(path: Path, min_zoom: int, max_zoom: int) -> sqlite3.Connection:
    if path.exists():
        path.unlink()
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(path))
    con.execute("PRAGMA journal_mode = OFF")
    con.execute("PRAGMA synchronous = OFF")
    con.execute("PRAGMA temp_store = MEMORY")
    con.execute(
        """
        CREATE TABLE metadata (
            name TEXT PRIMARY KEY,
            value TEXT
        )
        """
    )
    con.execute(
        """
        CREATE TABLE tiles (
            zoom_level INTEGER,
            tile_column INTEGER,
            tile_row INTEGER,
            tile_data BLOB,
            PRIMARY KEY (zoom_level, tile_column, tile_row)
        )
        """
    )
    meta_rows = [
        ("name", "Jackson Hole Seamless Geology"),
        ("type", "overlay"),
        ("version", "1.0.0"),
        (
            "description",
            "Seamless multi-tier geology (1:24k WSGS LMS, 1:62.5k NPS GRI, 1:24k vectorized analog scans, 1:100k/1:500k WSGS fallback) with contacts, labels, and faults",
        ),
        ("format", "pbf"),
        ("compression", "gzip"),
        ("minzoom", str(min_zoom)),
        ("maxzoom", str(max_zoom)),
        ("bounds", f"{BBOX[0]:.2f},{BBOX[1]:.2f},{BBOX[2]:.2f},{BBOX[3]:.2f}"),
        ("center", f"{CENTER[0]},{CENTER[1]},{CENTER[2]}"),
        ("json", build_vector_layers_json(min_zoom, max_zoom)),
    ]
    con.executemany("INSERT INTO metadata (name, value) VALUES (?, ?)", meta_rows)
    con.commit()
    return con


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------


def build_all(
    *,
    data_dir: Path,
    analog_path: Path | None,
    out_mbtiles: Path,
    out_catalog: Path,
    min_zoom: int = MIN_ZOOM,
    max_zoom: int = MAX_ZOOM,
    workers: int = 4,
    allow_missing_analog: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    min_mx, min_my = mvt.lonlat_to_mercator(BBOX[0], BBOX[1])
    max_mx, max_my = mvt.lonlat_to_mercator(BBOX[2], BBOX[3])
    bbox_merc = box(min_mx, min_my, max_mx, max_my)

    print(f"[1/5] Building seamless priority stack from {data_dir} ...")
    records, tier_stats = build_priority_stack(data_dir, analog_path, allow_missing_analog, bbox_merc)
    t1 = time.perf_counter()
    total_pct = sum(s["pct_bbox"] for s in tier_stats.values())
    print(f"      Stacked {len(records)} polygons ({total_pct:.1f}% of BBOX) in {t1 - t0:.2f}s:")
    for tname, st in tier_stats.items():
        print(f"        - {tname:30s}: {st['count']:5d} polys | {st['area_km2']:7.2f} km^2 ({st['pct_bbox']:5.1f}%)")

    print(f"[2/5] Exporting unit catalog -> {out_catalog} ...")
    catalog = build_unit_catalog(records)
    out_catalog.parent.mkdir(parents=True, exist_ok=True)
    tmp_catalog = out_catalog.with_suffix(".json.tmp")
    with tmp_catalog.open("w", encoding="utf-8") as fh:
        json.dump(catalog, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    os.replace(tmp_catalog, out_catalog)
    print(f"      Wrote {len(catalog)} catalog keys ({out_catalog.stat().st_size / 1024:.1f} KB)")

    print("[3/5] Extracting deduplicated contacts & polylabel points ...")
    t_c0 = time.perf_counter()
    contacts = extract_contacts(records)
    labels = build_labels(records)
    faults = load_faults(data_dir, bbox_merc)
    n_ub = sum(1 for c in contacts if c["properties"]["contact_type"] == "unit_boundary")
    n_qs = sum(1 for c in contacts if c["properties"]["contact_type"] == "quad_seam")
    print(
        f"      Contacts: {len(contacts)} arcs ({n_ub} unit_boundary, {n_qs} quad_seam) | "
        f"Labels: {len(labels)} | Faults: {len(faults)} ({time.perf_counter() - t_c0:.2f}s)"
    )

    print(f"[4/5] Generating MVT v2.1 tiles z{min_zoom}..z{max_zoom} (workers={workers}) ...")
    tmp_mbtiles = out_mbtiles.with_suffix(".mbtiles.tmp")
    con = init_mbtiles_db(tmp_mbtiles, min_zoom, max_zoom)

    unit_props_all = [_unit_tile_props(r) for r in records]
    contact_props_all = [c["properties"] for c in contacts]
    fault_props_all = [f["properties"] for f in faults]
    fault_is_pt_all = [f["is_point"] for f in faults]

    zoom_stats: dict[int, dict[str, Any]] = {}
    total_tiles = 0
    total_bytes = 0

    for z in range(min_zoom, max_zoom + 1):
        tz0 = time.perf_counter()
        tol = SIMPLIFY_TOL_M.get(z, 1.5)

        # Simplify once per zoom level (topology-preserving)
        u_geoms_z: list[Any] = []
        u_props_z: list[dict[str, Any]] = []
        for rec, props in zip(records, unit_props_all):
            sg = rec["geom"].simplify(tol, preserve_topology=True)
            if not sg.is_empty:
                u_geoms_z.append(sg)
                u_props_z.append(props)

        c_geoms_z: list[Any] = []
        c_props_z: list[dict[str, Any]] = []
        c_tol = tol * 0.75
        min_contact_len = tol * 1.2
        for c, props in zip(contacts, contact_props_all):
            if c["geom"].length < min_contact_len:
                continue
            sg = c["geom"].simplify(c_tol, preserve_topology=False)
            if not sg.is_empty:
                c_geoms_z.append(sg)
                c_props_z.append(props)

        l_geoms_z = [lb["geom"] for lb in labels if lb["min_zoom"] <= z]
        l_props_z = [lb["properties"] for lb in labels if lb["min_zoom"] <= z]

        f_geoms_z: list[Any] = []
        f_props_z: list[dict[str, Any]] = []
        f_is_pt_z: list[bool] = []
        f_tol = tol * 0.5
        for flt, props, is_pt in zip(faults, fault_props_all, fault_is_pt_all):
            if is_pt:
                f_geoms_z.append(flt["geom"])
                f_props_z.append(props)
                f_is_pt_z.append(True)
            else:
                sg = flt["geom"].simplify(f_tol, preserve_topology=False)
                if not sg.is_empty:
                    f_geoms_z.append(sg)
                    f_props_z.append(props)
                    f_is_pt_z.append(False)

        _Z_STATE.clear()
        _Z_STATE.update(
            {
                "unit_geoms": u_geoms_z,
                "unit_props": u_props_z,
                "unit_tree": STRtree(u_geoms_z) if u_geoms_z else None,
                "contact_geoms": c_geoms_z,
                "contact_props": c_props_z,
                "contact_tree": STRtree(c_geoms_z) if c_geoms_z else None,
                "label_geoms": l_geoms_z,
                "label_props": l_props_z,
                "label_tree": STRtree(l_geoms_z) if l_geoms_z else None,
                "fault_geoms": f_geoms_z,
                "fault_props": f_props_z,
                "fault_is_pt": f_is_pt_z,
                "fault_tree": STRtree(f_geoms_z) if f_geoms_z else None,
            }
        )

        x0, y0 = mvt.lonlat_to_tile(BBOX[0], BBOX[3], z)
        x1, y1 = mvt.lonlat_to_tile(BBOX[2], BBOX[1], z)
        coords = [(z, x, y) for x in range(x0, x1 + 1) for y in range(y0, y1 + 1)]

        tile_rows: list[tuple[int, int, int, bytes]] = []
        if workers > 1 and len(coords) >= 32:
            chunk = max(8, len(coords) // (workers * 4))
            batches = [coords[i : i + chunk] for i in range(0, len(coords), chunk)]
            ctx = multiprocessing.get_context("fork")
            with concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
                for batch_res in ex.map(_render_tile_batch, batches):
                    tile_rows.extend(batch_res)
        else:
            tile_rows = _render_tile_batch(coords)

        con.executemany(
            "INSERT INTO tiles (zoom_level, tile_column, tile_row, tile_data) VALUES (?, ?, ?, ?)",
            tile_rows,
        )
        con.commit()

        sizes = sorted(len(r[3]) for r in tile_rows)
        z_bytes = sum(sizes)
        med_b = sizes[len(sizes) // 2] if sizes else 0
        max_b = sizes[-1] if sizes else 0
        total_tiles += len(tile_rows)
        total_bytes += z_bytes
        zoom_stats[z] = {
            "tiles": len(tile_rows),
            "total_kb": round(z_bytes / 1024.0, 1),
            "median_kb": round(med_b / 1024.0, 1),
            "max_kb": round(max_b / 1024.0, 1),
            "elapsed_s": round(time.perf_counter() - tz0, 2),
        }
        print(
            f"      z{z:2d}: {len(tile_rows):4d} tiles | total {z_bytes/1024:7.1f} KB | "
            f"med {med_b/1024:5.1f} KB | max {max_b/1024:5.1f} KB | {zoom_stats[z]['elapsed_s']:.2f}s"
        )

    _Z_STATE.clear()
    con.execute("ANALYZE")
    con.commit()
    con.close()
    os.replace(tmp_mbtiles, out_mbtiles)

    elapsed = time.perf_counter() - t0
    db_mb = out_mbtiles.stat().st_size / (1024.0 * 1024.0)
    print(
        f"[5/5] Done in {elapsed:.2f}s -> {out_mbtiles} ({db_mb:.2f} MB, {total_tiles} tiles, "
        f"{total_bytes / (1024 * 1024):.2f} MB gzipped tile payload)"
    )
    return {
        "total_tiles": total_tiles,
        "db_mb": round(db_mb, 2),
        "elapsed_s": round(elapsed, 2),
        "tier_stats": tier_stats,
        "zoom_stats": zoom_stats,
        "catalog_keys": len(catalog),
        "contacts": len(contacts),
        "labels": len(labels),
        "faults": len(faults),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Jackson Hole seamless geology MBTiles and catalog")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="Directory with source GeoJSON files")
    parser.add_argument(
        "--analog",
        type=Path,
        default=None,
        help="Path to vectorized analog geology GeoJSON (default: <data-dir>/geology_analog_vectorized.geojson)",
    )
    parser.add_argument(
        "--out-mbtiles",
        type=Path,
        default=None,
        help="Output MBTiles path (default: <data-dir>/geology.mbtiles)",
    )
    parser.add_argument(
        "--out-catalog",
        type=Path,
        default=None,
        help="Output unit catalog JSON path (default: <data-dir>/geology_unit_catalog.json)",
    )
    parser.add_argument("--min-zoom", type=int, default=MIN_ZOOM)
    parser.add_argument("--max-zoom", type=int, default=MAX_ZOOM)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    parser.add_argument(
        "--allow-missing-analog",
        action="store_true",
        help="Allow building without geology_analog_vectorized.geojson (for dry runs / tests)",
    )
    args = parser.parse_args()

    data_dir = args.data_dir.resolve()
    analog_path = args.analog.resolve() if args.analog else (data_dir / "geology_analog_vectorized.geojson")
    out_mbtiles = args.out_mbtiles.resolve() if args.out_mbtiles else (data_dir / "geology.mbtiles")
    out_catalog = args.out_catalog.resolve() if args.out_catalog else (data_dir / "geology_unit_catalog.json")

    build_all(
        data_dir=data_dir,
        analog_path=analog_path,
        out_mbtiles=out_mbtiles,
        out_catalog=out_catalog,
        min_zoom=args.min_zoom,
        max_zoom=args.max_zoom,
        workers=args.workers,
        allow_missing_analog=args.allow_missing_analog,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
