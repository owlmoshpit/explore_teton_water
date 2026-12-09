#!/usr/bin/env python3
"""Enrich well datasets with public Teton County street addresses / nearest roads.

Strictly extracts ONLY physical situs street addresses and road names (zero owner names,
zero mailing addresses, zero tax values).

Updates in place:
  - data/wells.geojson (adds properties.address)
  - data/wells_3d.json (adds 'address' column)
  - data/cross_sections_presets.json (adds 'address' on each projected well)
"""

from __future__ import annotations

import io
import json
import re
import zipfile
from pathlib import Path

import pyproj
import shapefile
from shapely.geometry import Point, shape
from shapely.strtree import STRtree

ROOT = Path("/srv/work/powjh-water-map")
DATA = ROOT / "data"
CACHE = Path("/hd2/cache/powjh-water-map/tetonwy")
OWNERSHIP_ZIP = CACHE / "ownership_shp.zip"
ROADS_ZIP = CACHE / "roads_shp.zip"

DIR_TOKENS = {"N", "S", "E", "W", "NE", "NW", "SE", "SW"}
UPPER_TOKENS = {"WY", "ID", "US", "HWY", "SR", "CR", "FS", "RD", "LN", "DR", "ST", "CT", "WAY", "CIR", "TRL", "BLVD", "AVE", "PL", "PKWY", "LOOP"}
STREET_ABBR = {
    "ROAD": "Rd",
    "LANE": "Ln",
    "DRIVE": "Dr",
    "STREET": "St",
    "COURT": "Ct",
    "CIRCLE": "Cir",
    "TRAIL": "Trl",
    "AVENUE": "Ave",
    "BOULEVARD": "Blvd",
    "PLACE": "Pl",
    "HIGHWAY": "Hwy",
    "PARKWAY": "Pkwy",
    "TERRACE": "Ter",
    "WAY": "Way",
    "LOOP": "Loop",
}


def clean_address(raw: str) -> str:
    """Format an uppercase Teton County situs string into clean readable form."""
    if not raw:
        return ""
    s = re.sub(r"\s+", " ", str(raw).strip())
    if not s or s.upper() in ("NONE", "NULL", "N/A", "UNKNOWN", "0"):
        return ""
    # Strip trailing ", WY 830xx" to keep tooltips concise while preserving city
    s = re.sub(r",?\s+WY(\s+\d{5}(-\d{4})?)?$", "", s, flags=re.IGNORECASE)
    parts = [p.strip() for p in s.split(",") if p.strip()]
    out_parts = []
    for idx, part in enumerate(parts):
        words = part.split()
        formatted = []
        for w in words:
            up = w.upper().rstrip(".")
            if up in DIR_TOKENS:
                formatted.append(up)
            elif idx == 0 and up in STREET_ABBR:
                formatted.append(STREET_ABBR[up])
            elif re.match(r"^\d+(ST|ND|RD|TH)$", up):
                formatted.append(w.lower())
            elif up == "JH":
                formatted.append("JH")
            elif up == "RV":
                formatted.append("RV")
            elif up == "WY":
                formatted.append("WY")
            elif up == "US":
                formatted.append("US")
            else:
                formatted.append(w.capitalize())
        out_parts.append(" ".join(formatted))
    return ", ".join(out_parts)


def clean_road_name(label: str, city: str) -> str:
    label = re.sub(r"\s+", " ", str(label or "").strip())
    if not label:
        return ""
    words = []
    for w in label.split():
        up = w.upper()
        if up in DIR_TOKENS or up in ("US", "WY", "HWY", "NF", "FS"):
            words.append(up)
        elif up in STREET_ABBR:
            words.append(STREET_ABBR[up])
        else:
            words.append(w.capitalize())
    road = " ".join(words)
    city = re.sub(r"\s+", " ", str(city or "").strip())
    if city:
        city_clean = " ".join(w.capitalize() for w in city.split())
        return f"Near {road}, {city_clean}"
    return f"Near {road}"


def load_teton_spatial_indexes():
    """Load parcel situs polygons, address points, and road centerlines in native CRS."""
    parcel_geoms = []
    parcel_addrs = []
    addr_geoms = []
    addr_texts = []
    road_geoms = []
    road_texts = []
    crs_wkt = None

    with zipfile.ZipFile(OWNERSHIP_ZIP) as zf:
        crs_wkt = zf.read("ownership/address.prj").decode("utf-8", "ignore")

        # 1. Address points (14,147 official address points — zero owner fields)
        sf_addr = shapefile.Reader(
            shp=io.BytesIO(zf.read("ownership/address.shp")),
            shx=io.BytesIO(zf.read("ownership/address.shx")),
            dbf=io.BytesIO(zf.read("ownership/address.dbf")),
            encoding="latin1",
        )
        afields = [f[0].lower() for f in sf_addr.fields[1:]]
        idx_st = afields.index("st_address")
        for sr in sf_addr.iterShapeRecords():
            txt = clean_address(sr.record[idx_st])
            if not txt:
                continue
            pts = sr.shape.points
            if not pts:
                continue
            addr_geoms.append(Point(pts[0][0], pts[0][1]))
            addr_texts.append(txt)

        # 2. Parcel polygons — STRICTLY read ONLY 'st_address' (ignore owner/mailing/tax)
        sf_own = shapefile.Reader(
            shp=io.BytesIO(zf.read("ownership/ownership.shp")),
            shx=io.BytesIO(zf.read("ownership/ownership.shx")),
            dbf=io.BytesIO(zf.read("ownership/ownership.dbf")),
            encoding="latin1",
        )
        ofields = [f[0].lower() for f in sf_own.fields[1:]]
        idx_ost = ofields.index("st_address")
        for sr in sf_own.iterShapeRecords():
            txt = clean_address(sr.record[idx_ost])
            if not txt:
                continue
            if not sr.shape.points:
                continue
            try:
                g = shape(sr.shape.__geo_interface__)
                if not g.is_empty:
                    parcel_geoms.append(g)
                    parcel_addrs.append(txt)
            except Exception:
                continue

    with zipfile.ZipFile(ROADS_ZIP) as zf:
        sf_rd = shapefile.Reader(
            shp=io.BytesIO(zf.read("roads/roads.shp")),
            shx=io.BytesIO(zf.read("roads/roads.shx")),
            dbf=io.BytesIO(zf.read("roads/roads.dbf")),
            encoding="latin1",
        )
        rfields = [f[0].lower() for f in sf_rd.fields[1:]]
        idx_lbl = rfields.index("label")
        idx_full = rfields.index("fullname")
        idx_city = rfields.index("msag_lcity")
        idx_rcity = rfields.index("msag_rcity")
        for sr in sf_rd.iterShapeRecords():
            lbl = str(sr.record[idx_full] or sr.record[idx_lbl] or "").strip()
            if not lbl:
                continue
            city = str(sr.record[idx_city] or sr.record[idx_rcity] or "").strip()
            txt = clean_road_name(lbl, city)
            if not txt or not sr.shape.points:
                continue
            try:
                g = shape(sr.shape.__geo_interface__)
                if not g.is_empty:
                    road_geoms.append(g)
                    road_texts.append(txt)
            except Exception:
                continue

    crs_src = pyproj.CRS.from_wkt(crs_wkt)
    to_sp = pyproj.Transformer.from_crs("EPSG:4326", crs_src, always_xy=True)

    return (
        to_sp,
        STRtree(parcel_geoms),
        parcel_geoms,
        parcel_addrs,
        STRtree(addr_geoms),
        addr_geoms,
        addr_texts,
        STRtree(road_geoms),
        road_geoms,
        road_texts,
    )


def resolve_address(
    lon: float,
    lat: float,
    to_sp,
    parcel_tree,
    parcel_geoms,
    parcel_addrs,
    addr_tree,
    addr_geoms,
    addr_texts,
    road_tree,
    road_geoms,
    road_texts,
) -> tuple[str, str]:
    x, y = to_sp.transform(lon, lat)
    pt = Point(x, y)

    # 1. Exact parcel containment (situs address)
    cand = parcel_tree.query(pt, predicate="intersects")
    if len(cand) > 0:
        return parcel_addrs[int(cand[0])], "parcel"

    # 2. Nearest address point within 250 ft
    a_idx = addr_tree.nearest(pt)
    if a_idx is not None:
        d_ft = pt.distance(addr_geoms[int(a_idx)])
        if d_ft <= 250.0:
            return f"Near {addr_texts[int(a_idx)]}", "addr_pt"

    # 3. Nearest named road within 2000 ft
    r_idx = road_tree.nearest(pt)
    if r_idx is not None:
        d_ft = pt.distance(road_geoms[int(r_idx)])
        if d_ft <= 2000.0:
            return road_texts[int(r_idx)], "road"

    return "", "none"


def main() -> None:
    print("Loading Teton County Address, Parcel Situs, and Roads spatial indexes...")
    idx_bundle = load_teton_spatial_indexes()
    print(
        f"Loaded {len(idx_bundle[3]):,} parcel situs polys, "
        f"{len(idx_bundle[6]):,} address points, {len(idx_bundle[9]):,} road segments."
    )

    addr_by_id: dict[str, str] = {}
    stats = {"parcel": 0, "addr_pt": 0, "road": 0, "none": 0}

    # 1. Enrich data/wells.geojson
    wells_path = DATA / "wells.geojson"
    with wells_path.open("r", encoding="utf-8") as f:
        wells_gj = json.load(f)

    for feat in wells_gj.get("features", []):
        coords = (feat.get("geometry") or {}).get("coordinates")
        props = feat.get("properties") or {}
        if not coords or len(coords) < 2:
            continue
        addr, tier = resolve_address(float(coords[0]), float(coords[1]), *idx_bundle)
        stats[tier] += 1
        if addr:
            props["address"] = addr
        else:
            props.pop("address", None)
        wr = props.get("wr_number")
        if wr:
            addr_by_id[str(wr)] = addr

    with wells_path.open("w", encoding="utf-8") as f:
        json.dump(wells_gj, f, separators=(",", ":"), ensure_ascii=False)
    print(f"Updated wells.geojson: {stats}")

    # 2. Enrich data/wells_3d.json
    w3d_path = DATA / "wells_3d.json"
    with w3d_path.open("r", encoding="utf-8") as f:
        w3d = json.load(f)

    cols = list(w3d["columns"])
    id_i = cols.index("id")
    lon_i = cols.index("lon")
    lat_i = cols.index("lat")
    if "address" in cols:
        addr_i = cols.index("address")
        for row in w3d["rows"]:
            wid = str(row[id_i])
            if wid in addr_by_id:
                row[addr_i] = addr_by_id[wid] or None
            else:
                a, _ = resolve_address(float(row[lon_i]), float(row[lat_i]), *idx_bundle)
                row[addr_i] = a or None
                addr_by_id[wid] = a
    else:
        cols.append("address")
        w3d["columns"] = cols
        for row in w3d["rows"]:
            wid = str(row[id_i])
            if wid in addr_by_id:
                row.append(addr_by_id[wid] or None)
            else:
                a, _ = resolve_address(float(row[lon_i]), float(row[lat_i]), *idx_bundle)
                row.append(a or None)
                addr_by_id[wid] = a

    with w3d_path.open("w", encoding="utf-8") as f:
        json.dump(w3d, f, separators=(",", ":"), ensure_ascii=False)
    print(f"Updated wells_3d.json ({len(w3d['rows']):,} rows, columns={len(w3d['columns'])})")

    # 3. Enrich data/cross_sections_presets.json
    cs_path = DATA / "cross_sections_presets.json"
    with cs_path.open("r", encoding="utf-8") as f:
        cs = json.load(f)

    matched_cs = 0
    total_cs = 0
    for preset in cs.get("presets", []):
        for w in preset.get("wells", []):
            total_cs += 1
            a = addr_by_id.get(str(w.get("id", "")), "")
            if a:
                w["address"] = a
                matched_cs += 1
            else:
                w.pop("address", None)

    with cs_path.open("w", encoding="utf-8") as f:
        json.dump(cs, f, separators=(",", ":"), ensure_ascii=False)
    print(f"Updated cross_sections_presets.json ({matched_cs}/{total_cs} preset wells with address)")

    # Print a few sample addresses in Wilson / Fall Creek for sanity check
    wf_samples = [
        (f["properties"].get("wr_number"), f["properties"].get("address"), f["properties"].get("total_depth_ft"), f["properties"].get("static_water_level_ft"))
        for f in wells_gj["features"]
        if f["properties"].get("area") == "wilson_fall_creek" and f["properties"].get("address")
    ][:8]
    print("Sample Wilson/Fall Creek wells with addresses:")
    for s in wf_samples:
        print(" ", s)


if __name__ == "__main__":
    main()
