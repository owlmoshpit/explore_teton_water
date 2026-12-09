#!/usr/bin/env python3
"""
Build Verified Contaminant Source Catalog & GeoJSON for the 30-Year Holistic
Jackson Hole Valley 3D GPU Contaminant Model (1996-2026 + 2036 A/B).

Reads:
  - /hd2/cache/powjh-water-map/valley30yr/teton_sources_harvest.json
  - /srv/work/powjh-water-map/data/wells.geojson
  - /srv/work/powjh-water-map/data/impaired_streams.geojson
  - /srv/work/powjh-water-map/data/ecoli_jackson_story.json
  - /hd2/cache/powjh-water-map/mf6/grid_3d.npz

Writes (strict file ownership):
  - /srv/work/powjh-water-map/data/verified_sources.geojson  (ZERO personal/homeowner PII)
  - /hd2/cache/powjh-water-map/valley30yr/sources_catalog.json

Implements:
  - Carbon Section 2.2: All 6 sewered polygon masks (Town of Jackson, Rafter J
    west of Flat Creek, Melody Ranch west of Flat Creek, TVWSD, APWSD, Wilson
    commercial core post-2010)
  - Carbon Section 2.3: Full harvest cleanup, deduplication, status reconciliation
    (Wilson Gas resolved 2024-07-23, Colter Bay resolved 2018-07-25 & moved out of
    Moose, Gunsight Pass moved to WDEQ coords out of valley, Grand Targhee bad
    coords excluded, Fireside Resort Hwy 390 coord fix, Teton Pass repeater
    excluded, UIC permit-renewal deduplication, geothermal 5C2/5C3/5B4/5B6
    exclusion, strict zero-PII sanitization)
  - Explicit fairway polygons & opening years for all 5 Jackson Hole golf courses
  - WSEO DOM well growth & unsewered parcel screening table (1985-2026)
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
from shapely.geometry import Point, Polygon, mapping

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
HARVEST_JSON = Path("/hd2/cache/powjh-water-map/valley30yr/teton_sources_harvest.json")
WELLS_GEOJSON = Path("/srv/work/powjh-water-map/data/wells.geojson")
IMPAIRED_GEOJSON = Path("/srv/work/powjh-water-map/data/impaired_streams.geojson")
ECOLI_STORY_JSON = Path("/srv/work/powjh-water-map/data/ecoli_jackson_story.json")
GRID_NPZ = Path("/hd2/cache/powjh-water-map/mf6/grid_3d.npz")

OUT_GEOJSON = Path("/srv/work/powjh-water-map/data/verified_sources.geojson")
OUT_CATALOG = Path("/hd2/cache/powjh-water-map/valley30yr/sources_catalog.json")

# EPSG:3857 / WGS84 valley bounds (exact shared contract)
LAT_MIN, LAT_MAX = 43.2427882, 43.6871832
LON_MIN, LON_MAX = -110.9541547, -110.4949359

# Forbidden PII keys & personal-residence anonymization map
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
# Coordinate & Status Overrides (Carbon Section 2.3)
# ---------------------------------------------------------------------------
LUST_OVERRIDES: dict[str, dict[str, Any]] = {
    # Wilson Gas / Station 22: EPA still flags Open, WDEQ resolved 2024-07-23
    "0-001098": {
        "name": "Wilson Gas (Station 22)",
        "status": "Resolved",
        "date_resolved": "2024-07-23",
        "lat": 43.497899,
        "lon": -110.875997,
        "qa_note": "Reconciled EPA Open -> WDEQ Resolved 2024-07-23; active through mid-2024 then decaying.",
    },
    # Colter Bay Fleet Fueling: EPA had Moose Visitor Center coords & Open; WDEQ Resolved 2018-07-25 at Colter Bay
    "0-001607": {
        "name": "Colter Bay Fleet Fueling Facility",
        "status": "Resolved",
        "date_resolved": "2018-07-25",
        "lat": 43.913531,
        "lon": -110.635133,
        "qa_note": "Overrode erroneous EPA Moose coords & Open flag with WDEQ Colter Bay coords (outside valley domain).",
    },
    # Gunsight Pass Ranch: EPA geocoded into Jackson Hole; WDEQ coords are east in Gros Ventre drainage
    "0-005159": {
        "name": "Gunsight Pass Ranch",
        "status": "Open",
        "lat": 43.559444,
        "lon": -110.278611,
        "qa_note": "Overrode erroneous EPA valley geocode with WDEQ Gros Ventre coords (outside valley domain).",
    },
    # Fireside Resort: WDEQ in_project mislabeled city 'Moran' with coords in Moran/GTNP; address is 2780 N Moose Wilson Rd (Hwy 390)
    "0-004164": {
        "name": "Fireside Resort (Hwy 390)",
        "city": "Wilson",
        "status": "Open",
        "lat": 43.52660,
        "lon": -110.85480,
        "qa_note": "Overrode erroneous Moran coord (43.832,-110.402) and city tag using street address 2780 N Moose Wilson Rd (Hwy 390, Wilson).",
    },
    # Teton Pass Radio Repeater: EPA geocoded to downtown Jackson centroid; actually Teton Pass summit (resolved 1991)
    "0-002413": {
        "name": "Teton Pass Radio Repeater 754603",
        "status": "Resolved",
        "date_resolved": "1991-11-20",
        "lat": 43.49750,
        "lon": -110.95550,
        "qa_note": "Overrode Jackson centroid geocode to Teton Pass summit (outside valley alluvial domain).",
    },
    # Teton Texaco (375 N Cache St): modeled at 25 m resolution in gpu_jackson_benzene.npz
    "0-003436": {
        "name": "Teton Texaco / Downtown Cache St LUST Core",
        "status": "Open",
        "lat": 43.484706,
        "lon": -110.762408,
        "modeled_in": "gpu_jackson_benzene",
        "qa_note": "Primary source of audited 25 m gpu_jackson_benzene.npz sub-model; excluded from coarse complement to prevent double-counting.",
    },
}

WYPDES_EXCLUDED_PERMITS = {
    "WY0024708": "Grand Targhee Resort is in Alta, WY (west of Teton Range); WDEQ outfall coords (43.473,-110.575) are erroneous.",
}


def sanitize_name(raw: str | None, fallback: str) -> str:
    if not raw:
        return fallback
    s = re.sub(r"\s+", " ", str(raw)).strip()
    low = s.lower()
    for pname, repl in PERSONAL_NAME_REPLACEMENTS.items():
        if pname in low:
            return repl
    # General guard: anonymize any residual "<surname> residence" or "<surname> home" PII
    # while preserving commercial/public terms like "Mobile Home Park", "Home Depot", "Motor Home"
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
    m = re.search(r"(19\d{2}|20\d{2})", str(date_str))
    return int(m.group(1)) if m else default


def strip_pii_dict(obj: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for k, v in obj.items():
        if k in FORBIDDEN_PII_KEYS or "owner" in k.lower() or "email" in k.lower() or "phone" in k.lower():
            continue
        out[k] = v
    return out


def main() -> None:
    with open(HARVEST_JSON) as f:
        hv = json.load(f)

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

    # Seed from EPA LUST first (lowest authority on status)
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

    # Overlay WDEQ Resolved spreadsheet (authoritative closure dates!)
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

    # Overlay WDEQ in_project spreadsheet (authoritative active Open LUSTs!)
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

    # Apply explicit Section 2.3 overrides
    for aid, ov in LUST_OVERRIDES.items():
        if aid in lust_by_id:
            for k, v in ov.items():
                if k != "qa_note":
                    lust_by_id[aid][k] = v
            lust_by_id[aid]["coord_source"] = "section_2_3_override"
            qa_log["overrides_applied"].append({"id": aid, "name": ov["name"], "note": ov["qa_note"]})

    # Filter LUSTs to valley bounds & assign release/closure years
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
        # Estimate release start year: typical 5-8 yr pre-closure or 1990-1998 for legacy active
        if rec["status"] == "Open":
            start_yr = 1992 if aid in ("0-003436", "0-002019", "0-001453", "0-001061") else 1998
            if aid == "0-004164":
                start_yr = 2012
        else:
            start_yr = max(1985, (res_yr - 8) if res_yr else 1990)
        rec["start_year"] = start_yr
        rec["resolved_year"] = res_yr
        rec["mf6_active"] = is_mf6_active(lat, lon)
        rec["contaminants"] = ["benzene"]
        rec["track"] = "verified"
        rec["source_type"] = "lust_open" if rec["status"] == "Open" else "lust_resolved"
        clean_lusts.append(strip_pii_dict(rec))

    # -----------------------------------------------------------------------
    # 3. Clean & Deduplicate WDEQ Class V UICs (301 raw rows)
    # -----------------------------------------------------------------------
    excluded_sub_counts = Counter()
    uic_groups: dict[tuple[str, str, int, int], list[dict[str, Any]]] = {}
    status_rank = {"Authorized": 5, "Pending": 4, "Expired": 3, "Deficient": 2, "Terminated": 1, "Withdrawn": 0, "Denied": 0}

    for r in hv["wdeq_uic_class_v"]:
        fs = str(r.get("FederalSub") or "")
        # Extract subtype code like 5F, 5D, 5C2, 5B6, 5H1
        m = re.search(r"\b(5[A-Z]\d?)\b", fs)
        subcode = m.group(1) if m else "OTHER"
        if subcode in ("5C2", "5C3", "5B4", "5B6", "5H1", "5H3"):
            excluded_sub_counts[subcode] += 1
            continue
        lat, lon = r.get("Latitude"), r.get("Longitude")
        if not in_valley_bounds(lat, lon):
            qa_log["excluded_out_of_valley"].append({"source_type": "uic", "id": r.get("PermitNumb"), "lat": lat, "lon": lon})
            continue
        fac = str(r.get("FacilityNa") or "").strip()
        comp = str(r.get("CompanyNam") or "").strip()
        # Normalize grouping key so permit renewals & multi-well fields at same facility collapse cleanly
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

        # Skip terminated UICs replaced by sewer/MBR
        if pstat == "Terminated" and ("airport" in low or "snake river mobile home" in low):
            continue

        modeled_in = "valley_rwpt"
        if "teton village water" in low or "aspens pines" in low or "teton pines injection" in low:
            modeled_in = "gpu_fish_creek_n"

        # Assign contaminants & relative loading tier
        if subcode in ("5D", "5F"):
            contams = ["nitrate", "ammonia", "ecoli"]
            if any(k in low for k in ("wwtp", "treatment plant", "gros ventre campground", "evans mobile", "sporting club", "flat creek motel", "rv park", "teton village", "aspens pines")):
                load_tier = "high"
            else:
                load_tier = "moderate"
        else:
            # 5A / 5K industrial / motor vehicle waste
            contams = ["benzene"]
            load_tier = "low"

        clean_uics.append({
            "id": f"uic_{best.get('PermitNumb') or gkey[0]}",
            "permit_no": str(best.get("PermitNumb") or ""),
            "name": name,
            "subtype": subcode,
            "status": pstat,
            "n_wells_merged": len(rows),
            "lat": round(lat, 6),
            "lon": round(lon, 6),
            "mf6_active": is_mf6_active(lat, lon),
            "contaminants": contams,
            "load_tier": load_tier,
            "start_year": 1990 if pstat == "Authorized" else 1992,
            "end_year": 2036 if pstat in ("Authorized", "Expired", "Pending") else 2012,
            "modeled_in": modeled_in,
            "source_agency": "WDEQ Class V UIC",
            "track": "verified",
            "source_type": f"uic_{subcode.lower()}",
        })

    qa_log["excluded_uic_subtypes"] = dict(excluded_sub_counts)
    qa_log["uic_dedup_raw_to_clean"] = {"raw_rows": len(hv["wdeq_uic_class_v"]), "clean_facilities": len(clean_uics)}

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
            "start_year": max(1988, accep_yr - 4),
            "closed_year": cl_yr if cl_yr > 0 else None,
            "lat": round(lat, 6),
            "lon": round(lon, 6),
            "mf6_active": is_mf6_active(lat, lon),
            "modeled_in": "valley_rwpt",
            "source_agency": "WDEQ VRP",
            "track": "verified",
            "source_type": "vrp_site",
        })

    # -----------------------------------------------------------------------
    # 5. Clean WYPDES Outfalls (12 rows -> deduplicated by permit)
    # -----------------------------------------------------------------------
    wypdes_by_permit: dict[str, list[dict[str, Any]]] = {}
    for r in hv["wdeq_wypdes_outfalls"]:
        pno = str(r.get("WYPermitNu") or "").strip()
        if pno in WYPDES_EXCLUDED_PERMITS:
            qa_log["overrides_applied"].append({"id": pno, "name": r.get("FacilityNa"), "note": WYPDES_EXCLUDED_PERMITS[pno]})
            qa_log["excluded_out_of_valley"].append({"source_type": "wypdes", "id": pno, "name": r.get("FacilityNa")})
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
        clean_wypdes.append({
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
            "start_year": 1990 if pno != "WY0095320" else 2005,
            "modeled_in": modeled_in,
            "source_agency": "WDEQ WYPDES",
            "track": "verified",
            "source_type": "wypdes_outfall",
        })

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
            "lat": round(float(lat), 6),
            "lon": round(float(lon), 6),
            "mf6_active": is_mf6_active(float(lat), float(lon)),
            "contaminants": ["benzene"],
            "track": "estimated",
            "source_type": "ust_facility",
        })

    # -----------------------------------------------------------------------
    # 7. Sub-model verified anchors (JAC PFAS + Jackson E. coli advisory)
    # -----------------------------------------------------------------------
    with open(ECOLI_STORY_JSON) as f:
        ecoli_story = json.load(f)
    wc = ecoli_story.get("wellfield_center", [-110.7449, 43.4815])
    wc_lon, wc_lat = (float(wc[0]), float(wc[1])) if isinstance(wc, (list, tuple)) else (float(wc["lon"]), float(wc["lat"]))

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
            "modeled_in": "gpu_pfas_3d",
            "source_agency": "JAC / WDEQ / EPA",
            "track": "verified",
            "source_type": "pfas_afff_source",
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
        },
    ]

    # -----------------------------------------------------------------------
    # 8. WSEO DOM Wells Growth & Sewered-Mask Filtering (1985-2026)
    # -----------------------------------------------------------------------
    sewer_polys = {k: Polygon(v["coords"]) for k, v in SEWERED_POLYGONS.items()}
    with open(WELLS_GEOJSON) as f:
        wells_gj = json.load(f)

    total_wells_by_year = {y: 0 for y in range(1985, 2027)}
    unsewered_dom_wells: list[dict[str, Any]] = []
    sewered_dom_counts = Counter()

    for ft in wells_gj["features"]:
        props = ft["properties"]
        lon, lat = ft["geometry"]["coordinates"][:2]
        yr = parse_year(props.get("priority_date"), 2000) or 2000
        for y in range(max(1985, yr), 2027):
            total_wells_by_year[y] += 1

        uses = str(props.get("uses") or "").upper()
        if "DOM" not in uses:
            continue
        if not in_valley_bounds(lat, lon):
            continue
        pt = Point(lon, lat)
        sewer_zone = None
        sewer_eff_yr = None
        for sk, spoly in sewer_polys.items():
            if spoly.contains(pt):
                sewer_zone = sk
                sewer_eff_yr = SEWERED_POLYGONS[sk]["effective_year"]
                break
        if sewer_zone and sewer_eff_yr <= 1995:
            sewered_dom_counts[sewer_zone] += 1
            continue
        # Wilson commercial core (post-2010): active as septic before 2010, sewered >= 2010
        unsewered_dom_wells.append({
            "lon": round(float(lon), 6),
            "lat": round(float(lat), 6),
            "year": yr,
            "depth_ft": float(props.get("total_depth_ft") or 80.0),
            "sewer_cutoff_year": sewer_eff_yr if sewer_zone else None,
        })
        if sewer_zone:
            sewered_dom_counts[f"{sewer_zone}_pre_cutoff"] += 1

    # -----------------------------------------------------------------------
    # 9. Build verified_sources.geojson (ZERO PII!)
    # -----------------------------------------------------------------------
    features: list[dict[str, Any]] = []

    def add_point_feature(rec: dict[str, Any]) -> None:
        props = strip_pii_dict({k: v for k, v in rec.items() if k not in ("lat", "lon", "coords")})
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

    # Add 5 golf courses as point features (with polygon in catalog & properties)
    for gc in GOLF_COURSES:
        features.append({
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": gc["center"]},
            "properties": {
                "id": gc["id"],
                "name": gc["name"],
                "opened_year": gc["opened_year"],
                "acres_irrigated": gc["acres_irrigated"],
                "contaminants": ["nitrate", "pesticides"],
                "nitrate_modeled_in": gc["nitrate_modeled_in"],
                "pesticides_modeled_in": gc["pesticides_modeled_in"],
                "source_agency": "Teton County / USGS SIR 2013-5117",
                "track": "verified",
                "source_type": "golf_course",
                "status": "Active",
            },
        })

    # Add active Open-UST facilities (estimated screening track, non-LUST)
    for rec in clean_usts:
        if rec["open_usts"] > 0 and not rec["has_lust_record"]:
            add_point_feature(rec)

    geojson = {
        "type": "FeatureCollection",
        "metadata": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "description": "Cleaned & deduplicated Jackson Hole valley contaminant sources (Zero Personal PII).",
            "counts": {
                "verified_anchors": len(verified_anchors),
                "lust_open_in_valley": sum(1 for x in clean_lusts if x["status"] == "Open"),
                "lust_resolved_in_valley": sum(1 for x in clean_lusts if x["status"] == "Resolved"),
                "uic_clean_facilities": len(clean_uics),
                "vrp_sites": len(clean_vrps),
                "wypdes_facilities": len(clean_wypdes),
                "golf_courses": len(GOLF_COURSES),
                "ust_open_screening_non_lust": sum(1 for x in clean_usts if x["open_usts"] > 0 and not x["has_lust_record"]),
                "total_features": len(features),
            },
        },
        "features": features,
    }

    # Strict PII Audit on serialized GeoJSON!
    raw_txt = json.dumps(geojson)
    low_txt = raw_txt.lower()
    forbidden_substrings = [
        "betty parks", "james brown", "frederick w", "liesinger", "fleming residence",
        "petersen", "randy foster", "millward", "earl downs", "gwen hansen", "ian schroth",
        "\"owner\"", "\"owner_name\"", "\"applicant\"", "\"first_name\"", "\"last_name\"",
        "\"vol_email\"", "\"dbo_owners.name\"",
    ]
    for bad in forbidden_substrings:
        assert bad not in low_txt, f"PII AUDIT FAILED: found forbidden token {bad!r} in verified_sources.geojson!"
    res_match = re.search(r"\b[a-z][a-z'\-]+\s+residence\b", low_txt)
    assert not res_match, f"PII AUDIT FAILED: found residential surname pattern {res_match.group(0)!r} in verified_sources.geojson!"
    qa_log["pii_audit_passed"] = True

    OUT_GEOJSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_GEOJSON, "w") as f:
        json.dump(geojson, f, separators=(",", ":"))

    catalog = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "sewered_polygons": SEWERED_POLYGONS,
        "golf_courses": GOLF_COURSES,
        "lusts": clean_lusts,
        "uics": clean_uics,
        "vrps": clean_vrps,
        "wypdes": clean_wypdes,
        "usts": clean_usts,
        "anchors": verified_anchors,
        "unsewered_dom_wells": unsewered_dom_wells,
        "wseo_total_wells_by_year": total_wells_by_year,
        "sewered_dom_counts": dict(sewered_dom_counts),
        "harvest_qa": qa_log,
    }
    OUT_CATALOG.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CATALOG, "w") as f:
        json.dump(catalog, f)

    print("=== build_valley30yr_sources.py COMPLETE ===")
    print(f"  verified_sources.geojson: {OUT_GEOJSON.stat().st_size:,} B | {len(features)} features | PII audit PASSED")
    print(f"  LUSTs in valley: {geojson['metadata']['counts']['lust_open_in_valley']} Open, {geojson['metadata']['counts']['lust_resolved_in_valley']} Resolved")
    print(f"  UICs cleaned: {len(hv['wdeq_uic_class_v'])} raw -> {len(clean_uics)} unique facilities (excluded subtypes: {dict(excluded_sub_counts)})")
    print(f"  VRP sites: {len(clean_vrps)} | WYPDES: {len(clean_wypdes)} | Golf courses: {len(GOLF_COURSES)}")
    print(f"  Unsewered DOM wells in valley: {len(unsewered_dom_wells)} (sewered excluded: {dict(sewered_dom_counts)})")
    print(f"  Overrides applied: {len(qa_log['overrides_applied'])} | Out-of-valley excluded: {len(qa_log['excluded_out_of_valley'])}")


if __name__ == "__main__":
    main()
