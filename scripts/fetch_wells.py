#!/usr/bin/env python3
"""Fetch and normalize groundwater wells, springs, and USGS groundwater levels
for the Jackson Hole / Teton County study area (powjh-water-map).

Privacy guarantee:
- Owner PII fields (FirstName, LastName, Company, CreatedBy, FacilityName) are
  NEVER requested in ArcGIS outFields and are explicitly stripped before output.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import statistics
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

# Study bounding box (WGS84): Jackson, Wilson, Fall Creek, Fish Creek, Flat Creek, Teton Pass, Hoback
BBOX = (-111.06, 43.25, -110.50, 43.68)
BBOX_STR = f"{BBOX[0]},{BBOX[1]},{BBOX[2]},{BBOX[3]}"

PROJECT_DIR = Path("/srv/work/powjh-water-map")
DATA_DIR = PROJECT_DIR / "data"
CACHE_DIR = Path("/hd2/cache/powjh-water-map/wells")

WSGS_BASE = "https://portal.wsgs.wyo.gov/ags/rest/services/Groundwater/Groundwater_Atlas/MapServer"
USGS_OGC_BASE = "https://api.waterdata.usgs.gov/ogcapi/v0/collections"

USER_AGENT = "powjh-water-map/1.0 (hydrology-data-pipeline)"

# Explicitly allowed ArcGIS fields — strictly omitting FirstName, LastName, Company, CreatedBy, FacilityName
WELL_OUT_FIELDS = [
    "OBJECTID",
    "PermitNumber",
    "PermitPrefix",
    "PermitSuffix",
    "IsActive",
    "SummaryWRStatus",
    "WR_Number",
    "PriorityDate",
    "PriorityText",
    "Uses",
    "Twn",
    "Rng",
    "Sec",
    "QtrQtr",
    "DepthOfPump",
    "SupplyType",
    "Appropriation_GPM",
    "TotalDepth_Ft",
    "StaticWaterLevel_Ft",
    "WellLog_YN",
    "PrincipalWaterBearingFormationDepthTop",
    "PrincipalWaterBearingFormationDepthBottom",
    "StreamSource",
    "FacilityType",
    "ChemicalAnalysis_YN",
]

SPRING_PERMIT_OUT_FIELDS = [
    "OBJECTID",
    "PermitNumber",
    "PermitPrefix",
    "PermitSuffix",
    "IsActive",
    "SummaryWRStatus",
    "WR_Number",
    "PriorityDate",
    "PriorityText",
    "Uses",
    "Twn",
    "Rng",
    "Sec",
    "QtrQtr",
    "TotalFlow_CFS_Appropriation_GPM",
    "DiversionCapacityHeadgate_CFS",
    "StreamSource",
    "FacilityType",
]

NAMED_SPRING_OUT_FIELDS = [
    "OBJECTID",
    "NAME",
    "Type",
    "Group_",
]

# Defense-in-depth forbidden PII keys (case-insensitive check)
FORBIDDEN_PII_KEYS = {
    "firstname",
    "lastname",
    "first_name",
    "last_name",
    "owner",
    "ownername",
    "owner_name",
    "applicant",
    "applicantname",
    "applicant_name",
    "company",
    "createdby",
    "created_by",
    "facilityname",
    "facility_name",
}

AREA_LABELS = {
    "wilson_fall_creek": "Wilson & Fall Creek",
    "fish_creek": "Fish Creek / Aspens / Teton Village",
    "flat_creek": "Jackson & Flat Creek",
    "hoback": "South Park & Hoback",
    "other_valley": "Other Valley / Uplands",
}

# Ordered area boxes: checked in order so west-bank Fish Creek precedes Flat Creek
AREA_BOXES = [
    ("wilson_fall_creek", -110.95, 43.36, -110.82, 43.51),
    ("fish_creek", -110.93, 43.51, -110.80, 43.63),
    ("flat_creek", -110.82, 43.44, -110.65, 43.54),
    ("hoback", -110.82, 43.25, -110.65, 43.44),
]

DEPTH_BUCKETS = [
    ("0–50 ft", 0, 50),
    ("50–100 ft", 50, 100),
    ("100–200 ft", 100, 200),
    ("200–400 ft", 200, 400),
    ("400–600 ft", 400, 600),
    ("600+ ft", 600, None),
]


def assign_area(lon: float, lat: float) -> str:
    for area_id, min_lon, min_lat, max_lon, max_lat in AREA_BOXES:
        if min_lon <= lon <= max_lon and min_lat <= lat <= max_lat:
            return area_id
    return "other_valley"


def fetch_json(url: str, cache_path: Path, refresh: bool = False, retries: int = 3) -> dict[str, Any]:
    if cache_path.exists() and not refresh:
        return json.loads(cache_path.read_text(encoding="utf-8"))

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=60) as resp:
                raw = resp.read().decode("utf-8")
            data = json.loads(raw)
            if isinstance(data, dict) and "error" in data:
                raise RuntimeError(f"API error from {url}: {data['error']}")
            cache_path.write_text(raw, encoding="utf-8")
            return data
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, RuntimeError) as exc:
            last_err = exc
            if attempt < retries:
                time.sleep(1.5 * attempt)
    raise RuntimeError(f"Failed to fetch {url} after {retries} attempts: {last_err}")


def strip_pii(props: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in props.items() if k.lower() not in FORBIDDEN_PII_KEYS}


def parse_date(val: Any) -> str | None:
    if val is None or val == "":
        return None
    if isinstance(val, (int, float)):
        # ArcGIS epoch milliseconds (may be negative for pre-1970 dates)
        try:
            sec = val / 1000.0
            d = dt.datetime(1970, 1, 1, tzinfo=dt.timezone.utc) + dt.timedelta(seconds=sec)
            if 1850 <= d.year <= 2035:
                return d.strftime("%Y-%m-%d")
        except (OverflowError, ValueError):
            return None
        return None
    s = str(val).strip()
    if not s:
        return None
    # ISO prefix YYYY-MM-DD
    if len(s) >= 10 and s[4] == "-" and s[7] == "-":
        return s[:10]
    return s


def clean_positive(val: Any, allow_zero: bool = False, max_reasonable: float | None = None) -> float | None:
    if val is None or val == "":
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    if num == -1 or num == -999 or num == -9999:
        return None
    if allow_zero:
        if num < 0:
            return None
    else:
        if num <= 0:
            return None
    if max_reasonable is not None and num > max_reasonable:
        return None
    return round(num, 2)


def clean_swl(val: Any) -> float | None:
    """Clean StaticWaterLevel_Ft.

    In WSEO data, -1 is the null sentinel. Valid static water levels are >= 0
    (0 = artesian/at ground surface; positive = ft below land surface).
    """
    if val is None or val == "":
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    if num < 0:
        return None
    if num > 5000:
        return None
    return round(num, 2)


# Valid Teton County / immediate Jackson Hole valley PLSS footprint (excludes WSEO out-of-county coordinate typos)
TETON_PLSS_TWN_MIN = 38.0
TETON_PLSS_TWN_MAX = 46.0
TETON_PLSS_RNG_MIN = 113.0
TETON_PLSS_RNG_MAX = 119.0
PLSS_TWN_RNG_RE = re.compile(r"T0*(\d+(?:\.\d+)?)N\s+R0*(\d+(?:\.\d+)?)W", re.IGNORECASE)


def is_valid_teton_plss(plss: str | None) -> tuple[bool, str | None]:
    """Return (is_valid, reason_if_rejected) for a formatted PLSS string."""
    if not plss:
        return True, None
    m = PLSS_TWN_RNG_RE.search(plss)
    if not m:
        return False, f"unrecognized PLSS ({plss})"
    twn = float(m.group(1))
    rng = float(m.group(2))
    if TETON_PLSS_TWN_MIN <= twn <= TETON_PLSS_TWN_MAX and TETON_PLSS_RNG_MIN <= rng <= TETON_PLSS_RNG_MAX:
        return True, None
    return False, f"out-of-county PLSS T{twn:g}N R{rng:g}W ({plss})"


def load_existing_well_addresses(wells_path: Path) -> tuple[dict[str, str], dict[tuple[Any, float, float], str]]:
    """Load existing enriched street addresses from data/wells.geojson so rebuilds preserve them."""
    by_wr: dict[str, str] = {}
    by_key: dict[tuple[Any, float, float], str] = {}
    if not wells_path.is_file():
        return by_wr, by_key
    try:
        doc = json.loads(wells_path.read_text(encoding="utf-8"))
        for feat in doc.get("features") or []:
            props = feat.get("properties") or {}
            addr = props.get("address")
            if not addr:
                continue
            wr = props.get("wr_number")
            if wr:
                by_wr[str(wr)] = str(addr)
            coords = (feat.get("geometry") or {}).get("coordinates")
            if coords and len(coords) >= 2:
                key = (props.get("permit_no"), round(float(coords[0]), 5), round(float(coords[1]), 5))
                by_key[key] = str(addr)
    except Exception:
        pass
    return by_wr, by_key


def format_plss(props: dict[str, Any]) -> str | None:
    parts = []
    twn = (props.get("Twn") or "").strip()
    rng = (props.get("Rng") or "").strip()
    sec = props.get("Sec")
    qq = (props.get("QtrQtr") or "").strip()
    if twn:
        parts.append(f"T{twn}" if not twn.upper().startswith("T") else twn)
    if rng:
        parts.append(f"R{rng}" if not rng.upper().startswith("R") else rng)
    if sec is not None and str(sec).strip() != "":
        parts.append(f"S{sec}")
    if qq:
        parts.append(qq)
    return " ".join(parts) if parts else None


def clean_permit_no(val: Any) -> int | str | None:
    if val is None or val == "":
        return None
    try:
        f = float(val)
        if f.is_integer():
            return int(f)
        return f
    except (TypeError, ValueError):
        s = str(val).strip()
        return s or None


def parse_uses(raw: Any) -> list[str]:
    if not raw:
        return []
    tokens = []
    for part in str(raw).replace(",", ";").split(";"):
        tok = part.strip().upper()
        if tok and tok not in tokens:
            tokens.append(tok)
    return tokens


def fetch_arcgis_layer(
    layer_id: int,
    out_fields: list[str],
    cache_prefix: str,
    refresh: bool = False,
    page_size: int = 2000,
) -> list[dict[str, Any]]:
    # Guard against accidental PII fields in out_fields
    for f in out_fields:
        if f.lower() in FORBIDDEN_PII_KEYS:
            raise ValueError(f"Refusing to query forbidden PII field: {f}")

    all_features: list[dict[str, Any]] = []
    offset = 0
    while True:
        params = {
            "where": "1=1",
            "geometry": BBOX_STR,
            "geometryType": "esriGeometryEnvelope",
            "inSR": "4326",
            "spatialRel": "esriSpatialRelIntersects",
            "outSR": "4326",
            "outFields": ",".join(out_fields),
            "orderByFields": "OBJECTID ASC",
            "resultOffset": str(offset),
            "resultRecordCount": str(page_size),
            "f": "geojson",
        }
        url = f"{WSGS_BASE}/{layer_id}/query?{urllib.parse.urlencode(params)}"
        cache_path = CACHE_DIR / f"{cache_prefix}_offset_{offset}.json"
        data = fetch_json(url, cache_path, refresh=refresh)
        feats = data.get("features", [])
        all_features.extend(feats)
        print(f"  [{cache_prefix}] offset={offset}: {len(feats)} features (total={len(all_features)})")
        if len(feats) < page_size:
            break
        offset += page_size
    return all_features


def build_wells(refresh: bool = False) -> dict[str, Any]:
    print("Fetching WSGS/WSEO Permitted Groundwater Wells (Layer 0)...")
    existing_addr_by_wr, existing_addr_by_key = load_existing_well_addresses(DATA_DIR / "wells.geojson")
    raw_feats = fetch_arcgis_layer(0, WELL_OUT_FIELDS, "wsgs_wells", refresh=refresh)

    features = []
    seen_ids = set()
    dropped_plss: list[tuple[str, str, float | None]] = []
    preserved_addr_count = 0
    for feat in raw_feats:
        geom = feat.get("geometry")
        if not geom or geom.get("type") != "Point":
            continue
        coords = geom.get("coordinates")
        if not coords or len(coords) < 2 or coords[0] is None or coords[1] is None:
            continue
        lon = round(float(coords[0]), 5)
        lat = round(float(coords[1]), 5)

        raw_props = strip_pii(feat.get("properties") or {})
        oid = raw_props.get("OBJECTID") or feat.get("id")
        if oid in seen_ids:
            continue
        seen_ids.add(oid)

        wr_number = (raw_props.get("WR_Number") or "").strip() or None
        permit_no = clean_permit_no(raw_props.get("PermitNumber"))
        status = (raw_props.get("SummaryWRStatus") or "").strip() or (raw_props.get("IsActive") or "").strip() or None
        uses_list = parse_uses(raw_props.get("Uses"))
        uses_str = "; ".join(uses_list) if uses_list else None

        total_depth = clean_positive(raw_props.get("TotalDepth_Ft"), allow_zero=False, max_reasonable=15000)
        swl = clean_swl(raw_props.get("StaticWaterLevel_Ft"))
        yield_gpm = clean_positive(raw_props.get("Appropriation_GPM"), allow_zero=False, max_reasonable=50000)
        pump_depth = clean_positive(raw_props.get("DepthOfPump"), allow_zero=False, max_reasonable=15000)
        wz_top = clean_positive(raw_props.get("PrincipalWaterBearingFormationDepthTop"), allow_zero=False, max_reasonable=15000)
        wz_bot = clean_positive(raw_props.get("PrincipalWaterBearingFormationDepthBottom"), allow_zero=False, max_reasonable=15000)
        priority_date = parse_date(raw_props.get("PriorityDate")) or parse_date(raw_props.get("PriorityText"))
        plss = format_plss(raw_props)

        plss_ok, plss_reason = is_valid_teton_plss(plss)
        if not plss_ok:
            wid = wr_number or f"OBJECTID-{oid}"
            dropped_plss.append((wid, plss_reason or str(plss), total_depth))
            continue

        area = assign_area(lon, lat)
        has_well_log = str(raw_props.get("WellLog_YN") or "").strip().upper() == "Y"
        has_chem = str(raw_props.get("ChemicalAnalysis_YN") or "").strip().upper() == "Y"

        addr = None
        if wr_number and wr_number in existing_addr_by_wr:
            addr = existing_addr_by_wr[wr_number]
        elif (permit_no, lon, lat) in existing_addr_by_key:
            addr = existing_addr_by_key[(permit_no, lon, lat)]
        if addr:
            preserved_addr_count += 1

        props: dict[str, Any] = {
            "wr_number": wr_number,
            "permit_no": permit_no,
            "status": status,
            "uses": uses_str,
            "total_depth_ft": total_depth,
            "static_water_level_ft": swl,
            "yield_gpm": yield_gpm,
            "pump_depth_ft": pump_depth,
            "water_zone_top_ft": wz_top,
            "water_zone_bot_ft": wz_bot,
            "priority_date": priority_date,
            "plss": plss,
            "area": area,
            "has_well_log": has_well_log,
            "has_chem_analysis": has_chem,
            "source": "WSGS/WSEO",
            "address": addr,
        }
        # Omit null optional keys to keep file size compact (keep booleans and core fields)
        compact_props = {k: v for k, v in props.items() if v is not None and v != ""}
        features.append(
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [lon, lat]},
                "properties": strip_pii(compact_props),
            }
        )

    print(
        f"  [PLSS filter] Dropped {len(dropped_plss)} out-of-county PLSS typo wells "
        f"(kept {len(features)} Teton County wells, preserved {preserved_addr_count} addresses):"
    )
    for wid, reason, depth in dropped_plss:
        d_str = f"depth={depth} ft" if depth is not None else "depth=None"
        print(f"    - {wid}: {reason} ({d_str})")

    return {"type": "FeatureCollection", "features": features}


def build_springs(refresh: bool = False) -> dict[str, Any]:
    print("Fetching WSGS/WSEO Spring Permits (Layer 1) and Named Springs (Layer 4)...")
    permit_feats = fetch_arcgis_layer(1, SPRING_PERMIT_OUT_FIELDS, "wsgs_spring_permits", refresh=refresh)
    named_feats = fetch_arcgis_layer(4, NAMED_SPRING_OUT_FIELDS, "wsgs_named_springs", refresh=refresh)

    features = []

    for feat in permit_feats:
        geom = feat.get("geometry")
        if not geom or geom.get("type") != "Point":
            continue
        coords = geom.get("coordinates")
        if not coords or len(coords) < 2 or coords[0] is None or coords[1] is None:
            continue
        lon = round(float(coords[0]), 5)
        lat = round(float(coords[1]), 5)
        raw_props = strip_pii(feat.get("properties") or {})
        oid = raw_props.get("OBJECTID") or feat.get("id")
        stream_source = (raw_props.get("StreamSource") or "").strip() or None
        wr_number = (raw_props.get("WR_Number") or "").strip() or None
        flow = clean_positive(raw_props.get("TotalFlow_CFS_Appropriation_GPM"), allow_zero=False)
        if flow is None:
            flow = clean_positive(raw_props.get("DiversionCapacityHeadgate_CFS"), allow_zero=False)
        priority_date = parse_date(raw_props.get("PriorityDate")) or parse_date(raw_props.get("PriorityText"))
        area = assign_area(lon, lat)

        props: dict[str, Any] = {
            "id": f"wseo-spring-{oid}",
            "name": stream_source or "Permitted Spring",
            "kind": "spring_permit",
            "wr_number": wr_number,
            "flow_cfs_or_gpm": flow,
            "stream_source": stream_source,
            "priority_date": priority_date,
            "area": area,
            "source": "WSGS/WSEO Spring Permit",
        }
        compact_props = {k: v for k, v in props.items() if v is not None and v != ""}
        features.append(
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [lon, lat]},
                "properties": strip_pii(compact_props),
            }
        )

    for feat in named_feats:
        geom = feat.get("geometry")
        if not geom or geom.get("type") != "Point":
            continue
        coords = geom.get("coordinates")
        if not coords or len(coords) < 2 or coords[0] is None or coords[1] is None:
            continue
        lon = round(float(coords[0]), 5)
        lat = round(float(coords[1]), 5)
        raw_props = strip_pii(feat.get("properties") or {})
        oid = raw_props.get("OBJECTID") or feat.get("id")
        stype = (raw_props.get("Type") or "").strip()
        is_hot = "hot" in stype.lower() or "warm" in ((raw_props.get("NAME") or "").lower())
        name = (raw_props.get("NAME") or "").strip() or (raw_props.get("Group_") or "").strip()
        if not name:
            name = "Unnamed Hot Spring" if is_hot else "Unnamed Spring"
        area = assign_area(lon, lat)

        props = {
            "id": f"wsgs-spring-{oid}",
            "name": name,
            "kind": "hot_spring" if is_hot else "named_spring",
            "area": area,
            "source": "WSGS Named Springs",
        }
        features.append(
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [lon, lat]},
                "properties": strip_pii(props),
            }
        )

    return {"type": "FeatureCollection", "features": features}


def fetch_usgs_paginated(initial_url: str, cache_prefix: str, refresh: bool = False, max_pages: int = 30) -> list[dict[str, Any]]:
    features: list[dict[str, Any]] = []
    url: str | None = initial_url
    page = 0
    while url and page < max_pages:
        cache_path = CACHE_DIR / f"{cache_prefix}_page_{page}.json"
        data = fetch_json(url, cache_path, refresh=refresh)
        page_feats = data.get("features", [])
        features.extend(page_feats)
        print(f"  [{cache_prefix}] page={page}: {len(page_feats)} features (total={len(features)})")
        next_links = [lnk["href"] for lnk in data.get("links", []) if lnk.get("rel") == "next" and lnk.get("href")]
        url = next_links[0] if next_links and page_feats else None
        page += 1
    return features


def build_gw_levels(refresh: bool = False) -> dict[str, Any]:
    print("Fetching USGS OGC Monitoring Locations...")
    loc_url = f"{USGS_OGC_BASE}/monitoring-locations/items?bbox={BBOX_STR}&limit=500&f=json"
    raw_locs = fetch_usgs_paginated(loc_url, "usgs_monitoring_locations", refresh=refresh, max_pages=10)

    gw_meta: dict[str, dict[str, Any]] = {}
    all_loc_meta: dict[str, dict[str, Any]] = {}
    for feat in raw_locs:
        p = feat.get("properties") or {}
        geom = feat.get("geometry") or {}
        coords = geom.get("coordinates")
        site_id = p.get("id") or feat.get("id")
        if not site_id or not coords or len(coords) < 2:
            continue
        lon = round(float(coords[0]), 5)
        lat = round(float(coords[1]), 5)
        depth = p.get("well_constructed_depth")
        if depth is None:
            depth = p.get("hole_constructed_depth")
        depth_ft = clean_positive(depth, allow_zero=False, max_reasonable=15000)
        info = {
            "name": (p.get("monitoring_location_name") or site_id).strip(),
            "coords": [lon, lat],
            "area": assign_area(lon, lat),
            "well_depth_ft": depth_ft,
            "site_type_code": p.get("site_type_code") or "",
        }
        all_loc_meta[site_id] = info
        if info["site_type_code"].startswith("GW"):
            gw_meta[site_id] = info

    print(f"  USGS GW monitoring locations in bbox: {len(gw_meta)} (of {len(all_loc_meta)} total)")

    print("Fetching USGS OGC Groundwater Field Measurements (parameter 72019)...")
    fm_url = (
        f"{USGS_OGC_BASE}/field-measurements/items"
        f"?bbox={BBOX_STR}&parameter_code=72019&limit=500&f=json"
    )
    raw_meas = fetch_usgs_paginated(fm_url, "usgs_gw_levels", refresh=refresh, max_pages=40)

    by_site: dict[str, list[tuple[str, float]]] = {}
    fallback_coords: dict[str, list[float]] = {}

    for feat in raw_meas:
        p = feat.get("properties") or {}
        site_id = p.get("monitoring_location_id")
        raw_val = p.get("value")
        raw_time = p.get("time")
        if not site_id or raw_val is None or not raw_time:
            continue
        try:
            val_ft = round(float(raw_val), 2)
        except (TypeError, ValueError):
            continue
        date_iso = parse_date(raw_time)
        if not date_iso:
            continue
        by_site.setdefault(site_id, []).append((date_iso, val_ft))
        if site_id not in fallback_coords:
            geom = feat.get("geometry") or {}
            coords = geom.get("coordinates")
            if coords and len(coords) >= 2:
                fallback_coords[site_id] = [round(float(coords[0]), 5), round(float(coords[1]), 5)]

    sites_out: dict[str, dict[str, Any]] = {}
    for site_id in sorted(by_site.keys()):
        readings = by_site[site_id]
        # Sort chronologically and deduplicate exact (date, val) pairs
        readings.sort(key=lambda x: (x[0], x[1]))
        deduped: list[list[Any]] = []
        seen_pairs: set[tuple[str, float]] = set()
        for d_iso, val_ft in readings:
            if (d_iso, val_ft) not in seen_pairs:
                seen_pairs.add((d_iso, val_ft))
                deduped.append([d_iso, val_ft])
        if not deduped:
            continue

        meta = gw_meta.get(site_id) or all_loc_meta.get(site_id)
        if meta:
            coords = meta["coords"]
            name = meta["name"]
            area = meta["area"]
            well_depth_ft = meta["well_depth_ft"]
        else:
            coords = fallback_coords.get(site_id)
            if not coords:
                continue
            name = site_id
            area = assign_area(coords[0], coords[1])
            well_depth_ft = None

        vals = [r[1] for r in deduped]
        latest_date, latest_ft = deduped[-1]
        entry: dict[str, Any] = {
            "name": name,
            "coords": coords,
            "area": area,
            "well_depth_ft": well_depth_ft,
            "latest_ft": latest_ft,
            "latest_date": latest_date,
            "min_ft": min(vals),
            "max_ft": max(vals),
            "n": len(deduped),
            "history": deduped,
        }
        sites_out[site_id] = entry

    return {
        "generated_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "unit": "ft below land surface",
        "total_gw_locations_in_bbox": len(gw_meta),
        "total_measurements": sum(s["n"] for s in sites_out.values()),
        "sites": sites_out,
    }


def build_summary(
    wells_fc: dict[str, Any],
    springs_fc: dict[str, Any],
    gw_levels: dict[str, Any],
) -> dict[str, Any]:
    wells = wells_fc["features"]
    by_area_rows: dict[str, list[dict[str, Any]]] = {k: [] for k in AREA_LABELS}
    global_uses: Counter[str] = Counter()
    all_depths: list[float] = []

    for feat in wells:
        p = feat["properties"]
        area = p.get("area", "other_valley")
        by_area_rows.setdefault(area, []).append(p)
        for u in parse_uses(p.get("uses")):
            global_uses[u] += 1
        d = p.get("total_depth_ft")
        if d is not None:
            all_depths.append(float(d))

    by_area_summary: dict[str, Any] = {}
    for area_id, label in AREA_LABELS.items():
        rows = by_area_rows.get(area_id, [])
        depths = [float(r["total_depth_ft"]) for r in rows if r.get("total_depth_ft") is not None]
        swls = [float(r["static_water_level_ft"]) for r in rows if r.get("static_water_level_ft") is not None]
        yields = [float(r["yield_gpm"]) for r in rows if r.get("yield_gpm") is not None]
        area_uses: Counter[str] = Counter()
        for r in rows:
            for u in parse_uses(r.get("uses")):
                area_uses[u] += 1

        by_area_summary[area_id] = {
            "label": label,
            "count": len(rows),
            "depth_n": len(depths),
            "median_depth_ft": round(statistics.median(depths), 1) if depths else None,
            "max_depth_ft": round(max(depths), 1) if depths else None,
            "swl_n": len(swls),
            "median_swl_ft": round(statistics.median(swls), 1) if swls else None,
            "yield_n": len(yields),
            "median_gpm": round(statistics.median(yields), 1) if yields else None,
            "top_uses": [[u, c] for u, c in area_uses.most_common(6)],
        }

    bucket_counts = []
    for label, lo, hi in DEPTH_BUCKETS:
        if hi is None:
            cnt = sum(1 for d in all_depths if d > lo)
        else:
            cnt = sum(1 for d in all_depths if lo < d <= hi)
        bucket_counts.append({"label": label, "min_ft": lo, "max_ft": hi, "count": cnt})

    return {
        "generated_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "total_wells": len(wells),
        "total_springs": len(springs_fc["features"]),
        "total_usgs_gw_sites": len(gw_levels["sites"]),
        "by_area": by_area_summary,
        "by_use": dict(global_uses.most_common()),
        "depth_buckets": bucket_counts,
    }


def write_compact_json(path: Path, payload: Any) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
    path.write_text(text, encoding="utf-8")
    return path.stat().st_size


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch wells, springs, and USGS GW levels for powjh-water-map.")
    parser.add_argument("--refresh", action="store_true", help="Ignore cached API pages and re-fetch from upstream.")
    parser.add_argument(
        "--wells-only",
        action="store_true",
        help="Rebuild only data/wells.geojson and data/wells_summary.json using existing springs/gw_levels.",
    )
    args = parser.parse_args()

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    wells_fc = build_wells(refresh=args.refresh)
    if args.wells_only and (DATA_DIR / "springs.geojson").is_file() and (DATA_DIR / "gw_levels.json").is_file():
        springs_fc = json.loads((DATA_DIR / "springs.geojson").read_text(encoding="utf-8"))
        gw_levels = json.loads((DATA_DIR / "gw_levels.json").read_text(encoding="utf-8"))
        summary = build_summary(wells_fc, springs_fc, gw_levels)
        outputs = [
            (DATA_DIR / "wells.geojson", wells_fc),
            (DATA_DIR / "wells_summary.json", summary),
        ]
    else:
        springs_fc = build_springs(refresh=args.refresh)
        gw_levels = build_gw_levels(refresh=args.refresh)
        summary = build_summary(wells_fc, springs_fc, gw_levels)
        outputs = [
            (DATA_DIR / "wells.geojson", wells_fc),
            (DATA_DIR / "springs.geojson", springs_fc),
            (DATA_DIR / "gw_levels.json", gw_levels),
            (DATA_DIR / "wells_summary.json", summary),
        ]
    print("\nWrote output files:")
    for out_path, payload in outputs:
        sz = write_compact_json(out_path, payload)
        print(f"  {out_path} ({sz:,} bytes)")

    print("\nSummary:")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
