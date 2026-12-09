#!/usr/bin/env python3
"""Local web server for Jackson Hole Water & Geology (powjh-water-map).

Stdlib-only Python 3.12 server:
- Binds 127.0.0.1 on port 8140 by default (supports comma-separated --bind or POWJH_BIND).
- Never binds 0.0.0.0 or ::.
- Serves static/ at / and data/ at /data/* with optional gzip compression.
- Exposes /api/health and /api/usgs-live (15-minute TTL cache with snapshot fallback).
"""

from __future__ import annotations

import argparse
import datetime as dt
import gzip
import http.server
import json
import math
import mimetypes
import os
import posixpath
import re
import signal
import socketserver
import sqlite3
import struct
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_PORT = 8140
DEFAULT_BINDS = ("127.0.0.1",)
DISALLOWED_BINDS = {"0.0.0.0", "::", ""}

USGS_LIVE_URL = (
    "https://api.waterdata.usgs.gov/ogcapi/v0/collections/latest-continuous/items"
    "?bbox=-111.06,43.25,-110.50,43.68&limit=500&f=json"
)
USGS_CACHE_TTL_SECONDS = 900  # 15 minutes
USGS_FETCH_TIMEOUT_SECONDS = 12

EXPECTED_DATA_FILES = (
    "briefing.json",
    "docs_synthesis.json",
    "wq_stations.geojson",
    "wq_timeseries.json",
    "impaired_streams.geojson",
    "usgs_live_snapshot.json",
    "wells.geojson",
    "wells_summary.json",
    "springs.geojson",
    "gw_levels.json",
    "geology_detailed.geojson",
    "geology_bedrock.geojson",
    "geology_surficial_100k.geojson",
    "geology_legend.json",
    "aquifers.geojson",
    "faults.geojson",
    "landslides.geojson",
    "geology_analog_vectorized.geojson",
    "geology.mbtiles",
    "geology_unit_catalog.json",
    "wells_3d.json",
    "terrain_3d.json",
    "cross_sections_presets.json",
    "hydro_grid.bin",
    "hydro_grid_meta.json",
    "flow_field.bin",
    "flow_field_meta.json",
    "risk_simulations.json",
    "deploy_manifest.json",
    "pfas_airport_story.json",
    "mf6_pfas_3d.json",
    "gpu_pfas_3d.json",
    "gpu_fish_creek_n.json",
    "gpu_south_park_n.json",
    "gpu_jackson_benzene.json",
    "ecoli_jackson_story.json",
    "public_records_guide.json",
    "valley_plumes_2026_init.bin",
    "verified_sources.geojson",
    "valley_30yr_summary.json",
    "plumes/hist_nitrate.bin",
    "plumes/hist_pfas.bin",
    "plumes/hist_ammonia.bin",
    "plumes/hist_benzene.bin",
    "plumes/hist_pesticides.bin",
    "plumes/hist_ecoli.bin",
)

GEOLOGY_TILE_RE = re.compile(r"^/tiles/geology/(\d+)/(\d+)/(\d+)\.pbf$")
M_TO_MI = 1.0 / 1609.344
EARTH_RADIUS_M = 6371008.8

COMPRESSIBLE_TYPES = (
    "text/",
    "application/json",
    "application/geo+json",
    "application/javascript",
    "application/octet-stream",
    "image/svg+xml",
)

USGS_PARAM_META: dict[str, tuple[str, str]] = {
    "00060": ("Discharge", "ft³/s"),
    "00065": ("Gage height", "ft"),
    "00010": ("Water temperature", "°C"),
    "00095": ("Specific conductance", "µS/cm"),
    "00300": ("Dissolved oxygen", "mg/L"),
    "00400": ("pH", "s.u."),
    "63680": ("Turbidity", "FNU"),
    "72019": ("Depth to water", "ft bls"),
    "00045": ("Precipitation", "in"),
    "99133": ("Nitrate + nitrite", "mg/L as N"),
    "00020": ("Air temperature", "°C"),
    "00055": ("Stream velocity", "ft/s"),
    "62611": ("Groundwater level NAVD88", "ft"),
}

mimetypes.add_type("application/geo+json", ".geojson")
mimetypes.add_type("application/javascript", ".js")
mimetypes.add_type("application/json", ".json")
mimetypes.add_type("image/svg+xml", ".svg")
mimetypes.add_type("video/mp4", ".mp4")
mimetypes.add_type("video/webm", ".webm")
mimetypes.add_type("image/gif", ".gif")
mimetypes.add_type("image/png", ".png")


def _utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _normalize_site_key(raw_id: Any) -> str:
    s = str(raw_id or "").strip()
    if s.upper().startswith("USGS-"):
        return s[5:]
    return s


def _parse_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _normalize_usgs_reading(pcode_str: str, raw: Any, default_time: str = "") -> dict[str, Any]:
    label, default_unit = USGS_PARAM_META.get(pcode_str, (pcode_str, ""))
    if isinstance(raw, dict):
        return {
            "parameter_code": pcode_str,
            "label": raw.get("label") or raw.get("name") or raw.get("parameter_name") or label,
            "value": _parse_float(raw.get("value")),
            "raw_value": raw.get("value"),
            "unit": raw.get("unit") or raw.get("unit_of_measure") or default_unit,
            "time": raw.get("time") or raw.get("datetime") or raw.get("timestamp") or "",
            "approval_status": raw.get("approval_status") or "",
        }
    return {
        "parameter_code": pcode_str,
        "label": label,
        "value": _parse_float(raw),
        "raw_value": raw,
        "unit": default_unit,
        "time": default_time,
        "approval_status": "",
    }


def _extract_snapshot_sites(snapshot: Any) -> list[dict[str, Any]]:
    """Normalize any reasonable usgs_live_snapshot.json schema into a list of site dicts."""
    if not snapshot:
        return []

    raw_items: list[dict[str, Any]] = []
    if isinstance(snapshot, list):
        raw_items = [x for x in snapshot if isinstance(x, dict)]
    elif isinstance(snapshot, dict):
        if isinstance(snapshot.get("sites"), list):
            raw_items = [x for x in snapshot["sites"] if isinstance(x, dict)]
        elif isinstance(snapshot.get("sites"), dict):
            for sid, item in snapshot["sites"].items():
                if isinstance(item, dict):
                    merged = dict(item)
                    merged.setdefault("monitoring_location_id", sid)
                    raw_items.append(merged)
        elif isinstance(snapshot.get("stations"), list):
            raw_items = [x for x in snapshot["stations"] if isinstance(x, dict)]
        elif isinstance(snapshot.get("stations"), dict):
            for sid, item in snapshot["stations"].items():
                if isinstance(item, dict):
                    merged = dict(item)
                    merged.setdefault("monitoring_location_id", sid)
                    raw_items.append(merged)
        elif isinstance(snapshot.get("features"), list):
            for feat in snapshot["features"]:
                if not isinstance(feat, dict):
                    continue
                props = dict(feat.get("properties") or {})
                geom = feat.get("geometry") or {}
                coords = geom.get("coordinates") if isinstance(geom, dict) else None
                if isinstance(coords, list) and len(coords) >= 2:
                    props.setdefault("lon", coords[0])
                    props.setdefault("lat", coords[1])
                raw_items.append(props)

    normalized: list[dict[str, Any]] = []
    for item in raw_items:
        raw_id = (
            item.get("monitoring_location_id")
            or item.get("site_id")
            or item.get("site_no")
            or item.get("id")
            or ""
        )
        key = _normalize_site_key(raw_id)
        if not key:
            continue
        mlid = raw_id if str(raw_id).upper().startswith("USGS-") else f"USGS-{key}"
        coords = item.get("coords")
        lat = _parse_float(item.get("lat") if item.get("lat") is not None else item.get("latitude"))
        lon = _parse_float(item.get("lon") if item.get("lon") is not None else item.get("longitude"))
        if isinstance(coords, list) and len(coords) >= 2:
            if lon is None:
                lon = _parse_float(coords[0])
            if lat is None:
                lat = _parse_float(coords[1])

        readings: dict[str, dict[str, Any]] = {}
        raw_readings = item.get("readings") or item.get("parameters") or item.get("latest") or {}
        if isinstance(raw_readings, dict):
            fallback_time = item.get("latest_time") or ""
            for pcode, r in raw_readings.items():
                pcode_str = str(pcode)
                readings[pcode_str] = _normalize_usgs_reading(pcode_str, r, default_time=fallback_time)
        elif isinstance(raw_readings, list):
            for r in raw_readings:
                if not isinstance(r, dict):
                    continue
                pcode_str = str(
                    r.get("parameter_code")
                    or r.get("param_code")
                    or r.get("code")
                    or r.get("pcode")
                    or ""
                )
                if not pcode_str:
                    continue
                readings[pcode_str] = _normalize_usgs_reading(pcode_str, r)

        latest_time = item.get("latest_time") or ""
        if not latest_time and readings:
            times = [r["time"] for r in readings.values() if r.get("time")]
            if times:
                latest_time = max(times)

        normalized.append(
            {
                "site_id": key,
                "monitoring_location_id": mlid,
                "name": item.get("name") or item.get("station_name") or item.get("site_name") or mlid,
                "lat": lat,
                "lon": lon,
                "area": item.get("area") or item.get("subarea") or "",
                "site_type": item.get("site_type") or "Stream",
                "readings": readings,
                "latest_time": latest_time,
                "url": item.get("url")
                or f"https://waterdata.usgs.gov/monitoring-location/{key}/",
            }
        )
    return normalized


class UsgsLiveCache:
    """Thread-safe 15-minute TTL cache for USGS OGC latest-continuous observations."""

    def __init__(self, data_dir: Path, ttl_seconds: int = USGS_CACHE_TTL_SECONDS) -> None:
        self._data_dir = data_dir
        self._ttl = ttl_seconds
        self._lock = threading.Lock()
        self._cached_at: float = 0.0
        self._cached_payload: dict[str, Any] | None = None

    def _load_snapshot(self) -> tuple[Any, str | None]:
        snap_path = self._data_dir / "usgs_live_snapshot.json"
        if not snap_path.is_file():
            return None, None
        try:
            with snap_path.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
            fetched = data.get("fetched_at") if isinstance(data, dict) else None
            return data, fetched
        except (OSError, json.JSONDecodeError):
            return None, None

    def _fetch_live_ogc(self) -> dict[str, Any]:
        req = urllib.request.Request(
            USGS_LIVE_URL,
            headers={
                "Accept": "application/geo+json, application/json",
                "User-Agent": "powjh-water-map/1.0 (local dashboard)",
            },
        )
        with urllib.request.urlopen(req, timeout=USGS_FETCH_TIMEOUT_SECONDS) as resp:
            raw = resp.read()
        return json.loads(raw.decode("utf-8"))

    def get(self, force_refresh: bool = False) -> dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            if (
                not force_refresh
                and self._cached_payload is not None
                and (now - self._cached_at) < self._ttl
            ):
                payload = dict(self._cached_payload)
                payload["cache_hit"] = True
                payload["cache_age_seconds"] = round(now - self._cached_at, 1)
                return payload

        snapshot_raw, snapshot_fetched = self._load_snapshot()
        snapshot_sites = _extract_snapshot_sites(snapshot_raw)
        snap_by_key = {s["site_id"]: s for s in snapshot_sites}

        live_error: str | None = None
        sites_by_key: dict[str, dict[str, Any]] = {}
        source = "snapshot"
        fetched_at = snapshot_fetched or _utc_now_iso()

        try:
            ogc = self._fetch_live_ogc()
            features = ogc.get("features") if isinstance(ogc, dict) else None
            if not isinstance(features, list):
                raise ValueError("USGS OGC response missing features list")

            for feat in features:
                if not isinstance(feat, dict):
                    continue
                props = feat.get("properties") or {}
                mlid_raw = props.get("monitoring_location_id") or ""
                key = _normalize_site_key(mlid_raw)
                if not key:
                    continue
                mlid = mlid_raw if str(mlid_raw).upper().startswith("USGS-") else f"USGS-{key}"
                pcode = str(props.get("parameter_code") or "").strip()
                if not pcode:
                    continue
                val = _parse_float(props.get("value"))
                if val is None:
                    continue

                geom = feat.get("geometry") or {}
                coords = geom.get("coordinates") if isinstance(geom, dict) else None
                lon = _parse_float(coords[0]) if isinstance(coords, list) and len(coords) >= 2 else None
                lat = _parse_float(coords[1]) if isinstance(coords, list) and len(coords) >= 2 else None

                snap = snap_by_key.get(key)
                if key not in sites_by_key:
                    sites_by_key[key] = {
                        "site_id": key,
                        "monitoring_location_id": mlid,
                        "name": (snap["name"] if snap else None)
                        or props.get("monitoring_location_name")
                        or mlid,
                        "lat": lat if lat is not None else (snap["lat"] if snap else None),
                        "lon": lon if lon is not None else (snap["lon"] if snap else None),
                        "area": snap["area"] if snap else "",
                        "site_type": snap["site_type"] if snap else "Stream",
                        "readings": {},
                        "latest_time": "",
                        "url": (snap["url"] if snap else None)
                        or f"https://waterdata.usgs.gov/monitoring-location/{key}/",
                    }
                else:
                    if sites_by_key[key]["lat"] is None and lat is not None:
                        sites_by_key[key]["lat"] = lat
                    if sites_by_key[key]["lon"] is None and lon is not None:
                        sites_by_key[key]["lon"] = lon

                label, default_unit = USGS_PARAM_META.get(pcode, (pcode, ""))
                obs_time = str(props.get("time") or "")
                existing = sites_by_key[key]["readings"].get(pcode)
                if existing is None or obs_time >= existing.get("time", ""):
                    sites_by_key[key]["readings"][pcode] = {
                        "parameter_code": pcode,
                        "label": label,
                        "value": val,
                        "raw_value": props.get("value"),
                        "unit": props.get("unit_of_measure") or default_unit,
                        "time": obs_time,
                        "approval_status": props.get("approval_status") or "",
                    }
                if obs_time and obs_time > sites_by_key[key]["latest_time"]:
                    sites_by_key[key]["latest_time"] = obs_time

            if sites_by_key:
                # Keep snapshot sites that have coords/metadata even if temporarily absent from live
                for key, snap in snap_by_key.items():
                    if key not in sites_by_key:
                        sites_by_key[key] = snap
                source = "live"
                fetched_at = _utc_now_iso()
            else:
                live_error = "USGS OGC API returned 0 observations; using snapshot"
                sites_by_key = snap_by_key
        except (urllib.error.URLError, TimeoutError, ValueError, OSError, json.JSONDecodeError) as exc:
            live_error = f"{type(exc).__name__}: {exc}"
            sites_by_key = snap_by_key

        sites_list = [
            s
            for s in sorted(sites_by_key.values(), key=lambda x: (x.get("name") or x["site_id"]))
            if s.get("lat") is not None and s.get("lon") is not None
        ]

        result: dict[str, Any] = {
            "source": source,
            "fetched_at": fetched_at,
            "cache_ttl_seconds": self._ttl,
            "cache_hit": False,
            "cache_age_seconds": 0.0,
            "site_count": len(sites_list),
            "sites": sites_list,
        }
        if live_error:
            result["fallback_reason"] = live_error

        with self._lock:
            self._cached_at = time.monotonic()
            self._cached_payload = dict(result)

        return result


class GzipFileCache:
    """Small mtime-validated gzip cache for static/data responses."""

    def __init__(self, max_entries: int = 32) -> None:
        self._lock = threading.Lock()
        self._entries: dict[Path, tuple[float, int, bytes]] = {}
        self._max_entries = max_entries

    def get_gzip(self, path: Path, mtime: float, size: int, raw: bytes) -> bytes:
        with self._lock:
            hit = self._entries.get(path)
            if hit is not None and hit[0] == mtime and hit[1] == size:
                return hit[2]
        compressed = gzip.compress(raw, compresslevel=5)
        with self._lock:
            if len(self._entries) >= self._max_entries:
                self._entries.pop(next(iter(self._entries)))
            self._entries[path] = (mtime, size, compressed)
        return compressed


class GeologyTilesStore:
    """Thread-safe read-only MBTiles store for pre-gzipped MVT v2.1 geology tiles."""

    def __init__(self, mbtiles_path: Path) -> None:
        self._path = mbtiles_path
        self._local = threading.local()
        self._lock = threading.Lock()
        self._conns: list[sqlite3.Connection] = []
        self._mtime: float | None = None

    def _get_conn(self) -> sqlite3.Connection | None:
        if not self._path.is_file():
            return None
        try:
            cur_mtime = self._path.stat().st_mtime
        except OSError:
            return None

        conn: sqlite3.Connection | None = getattr(self._local, "conn", None)
        conn_mtime: float | None = getattr(self._local, "mtime", None)
        if conn is not None and conn_mtime == cur_mtime:
            return conn

        if conn is not None:
            try:
                conn.close()
            except sqlite3.Error:
                pass
            with self._lock:
                if conn in self._conns:
                    self._conns.remove(conn)
            self._local.conn = None

        uri = f"file:{urllib.parse.quote(str(self._path), safe='/')}?mode=ro"
        new_conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
        new_conn.execute("PRAGMA query_only=ON")
        self._local.conn = new_conn
        self._local.mtime = cur_mtime
        with self._lock:
            self._conns.append(new_conn)
            self._mtime = cur_mtime
        return new_conn

    def get_tile(self, z: int, x: int, y: int) -> bytes | None:
        if z < 9 or z > 15:
            return None
        max_coord = 1 << z
        if x < 0 or x >= max_coord or y < 0 or y >= max_coord:
            return None
        conn = self._get_conn()
        if conn is None:
            return None
        tms_y = max_coord - 1 - y
        try:
            row = conn.execute(
                "SELECT tile_data FROM tiles WHERE zoom_level=? AND tile_column=? AND tile_row=?",
                (z, x, tms_y),
            ).fetchone()
        except sqlite3.Error:
            return None
        if not row or row[0] is None:
            return None
        return bytes(row[0])

    def close(self) -> None:
        with self._lock:
            conns = list(self._conns)
            self._conns.clear()
        for conn in conns:
            try:
                conn.close()
            except sqlite3.Error:
                pass


def _haversine_m(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = phi2 - phi1
    dlam = math.radians(lon2 - lon1)
    sin_dphi = math.sin(dphi * 0.5)
    sin_dlam = math.sin(dlam * 0.5)
    a = sin_dphi * sin_dphi + math.cos(phi1) * math.cos(phi2) * sin_dlam * sin_dlam
    return 2.0 * EARTH_RADIUS_M * math.asin(min(1.0, math.sqrt(max(0.0, a))))


def _transect_direction(dx_m: float, dy_m: float) -> str:
    angle = (math.degrees(math.atan2(dx_m, dy_m)) + 360.0) % 360.0
    dirs = ("S → N", "SW → NE", "W → E", "NW → SE", "N → S", "NE → SW", "E → W", "SE → NW")
    idx = int((angle + 22.5) // 45.0) % 8
    return dirs[idx]


class HydroCrossSectionEngine:
    """Lazy-cached stdlib engine for live /api/cross-section transect computation."""

    def __init__(self, data_dir: Path) -> None:
        self._data_dir = data_dir
        self._lock = threading.Lock()
        self._loaded = False
        self._meta: dict[str, Any] | None = None
        self._grid_bytes: bytes = b""
        self._ground_off: int = 0
        self._ground_scale: float = 2.0
        self._ground_nodata: int = 0
        self._wt_off: int = 0
        self._wt_scale: float = 2.0
        self._wt_nodata: int = 0
        self._geol_off: int = 0
        self._geol_nodata: int = 65535
        self._palette: list[dict[str, Any]] = []
        self._wells: list[dict[str, Any]] = []
        self._landmarks: list[dict[str, Any]] = []
        self._faults: list[tuple[float, float, float, float, list[tuple[float, float, float, float]], str, str, Any]] = []

    def _ensure_loaded(self) -> bool:
        if self._loaded:
            return self._meta is not None
        with self._lock:
            if self._loaded:
                return self._meta is not None
            meta_path = self._data_dir / "hydro_grid_meta.json"
            bin_path = self._data_dir / "hydro_grid.bin"
            if not meta_path.is_file() or not bin_path.is_file():
                self._loaded = True
                return False

            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            grid_bytes = bin_path.read_bytes()

            layers_by_name = {lyr["name"]: lyr for lyr in meta.get("layers", [])}
            g_lyr = layers_by_name.get("ground_ft_x2", {"byte_offset": 0, "scale": 2.0, "nodata": 0})
            w_lyr = layers_by_name.get("wt_ft_x2", {"byte_offset": meta["nx"] * meta["ny"] * 2, "scale": 2.0, "nodata": 0})
            u_lyr = layers_by_name.get("geol_idx", {"byte_offset": meta["nx"] * meta["ny"] * 4, "scale": 1.0, "nodata": 65535})

            self._meta = meta
            self._grid_bytes = grid_bytes
            self._ground_off = int(g_lyr["byte_offset"])
            self._ground_scale = float(g_lyr.get("scale", 2.0))
            self._ground_nodata = int(g_lyr.get("nodata", 0))
            self._wt_off = int(w_lyr["byte_offset"])
            self._wt_scale = float(w_lyr.get("scale", 2.0))
            self._wt_nodata = int(w_lyr.get("nodata", 0))
            self._geol_off = int(u_lyr["byte_offset"])
            self._geol_nodata = int(u_lyr.get("nodata", 65535))
            self._palette = list(meta.get("geol_palette") or [])

            wells_path = self._data_dir / "wells_3d.json"
            if wells_path.is_file():
                wdoc = json.loads(wells_path.read_text(encoding="utf-8"))
                cols = wdoc.get("columns") or []
                col_idx = {name: i for i, name in enumerate(cols)}
                rows = wdoc.get("rows") or []
                parsed_wells: list[dict[str, Any]] = []
                i_lon = col_idx.get("lon")
                i_lat = col_idx.get("lat")
                i_addr = col_idx.get("address")
                if i_lon is not None and i_lat is not None:
                    for row in rows:
                        lon_v = row[i_lon]
                        lat_v = row[i_lat]
                        if lon_v is None or lat_v is None:
                            continue
                        parsed_wells.append(
                            {
                                "id": row[col_idx["id"]],
                                "src": row[col_idx["src"]],
                                "lon": float(lon_v),
                                "lat": float(lat_v),
                                "ground_elev_ft": row[col_idx["ground_elev_ft"]],
                                "bottom_elev_ft": row[col_idx["bottom_elev_ft"]],
                                "water_elev_ft": row[col_idx["water_elev_ft"]],
                                "pump_elev_ft": row[col_idx["pump_elev_ft"]],
                                "zone_top_elev_ft": row[col_idx["zone_top_elev_ft"]],
                                "zone_bot_elev_ft": row[col_idx["zone_bot_elev_ft"]],
                                "total_depth_ft": row[col_idx["total_depth_ft"]],
                                "static_water_level_ft": row[col_idx["static_water_level_ft"]],
                                "yield_gpm": row[col_idx["yield_gpm"]],
                                "uses": row[col_idx["uses"]],
                                "geol_symbol": row[col_idx["geol_symbol"]],
                                "aquifer_class": row[col_idx["aquifer_class"]],
                                "wt_eligible": row[col_idx["wt_eligible"]],
                                "address": (
                                    row[i_addr]
                                    if (i_addr is not None and i_addr < len(row))
                                    else None
                                ),
                            }
                        )
                self._wells = parsed_wells
                lm_dict = wdoc.get("landmarks") or {}
                if isinstance(lm_dict, dict):
                    self._landmarks = [
                        lm
                        for lm in lm_dict.values()
                        if isinstance(lm, dict) and lm.get("lon") is not None and lm.get("lat") is not None
                    ]

            faults_path = self._data_dir / "faults.geojson"
            if faults_path.is_file():
                fdoc = json.loads(faults_path.read_text(encoding="utf-8"))
                parsed_faults: list[
                    tuple[float, float, float, float, list[tuple[float, float, float, float]], str, str, Any]
                ] = []
                for feat in fdoc.get("features") or []:
                    geom = feat.get("geometry") or {}
                    gtype = geom.get("type")
                    coords = geom.get("coordinates")
                    if not coords:
                        continue
                    lines: list[list[list[float]]] = []
                    if gtype == "LineString":
                        lines = [coords]
                    elif gtype == "MultiLineString":
                        lines = list(coords)
                    else:
                        continue

                    segs: list[tuple[float, float, float, float]] = []
                    min_x = float("inf")
                    min_y = float("inf")
                    max_x = float("-inf")
                    max_y = float("-inf")
                    for line in lines:
                        if not line or len(line) < 2:
                            continue
                        for j in range(len(line) - 1):
                            ax, ay = float(line[j][0]), float(line[j][1])
                            bx, by = float(line[j + 1][0]), float(line[j + 1][1])
                            segs.append((ax, ay, bx, by))
                            if ax < min_x:
                                min_x = ax
                            if bx < min_x:
                                min_x = bx
                            if ax > max_x:
                                max_x = ax
                            if bx > max_x:
                                max_x = bx
                            if ay < min_y:
                                min_y = ay
                            if by < min_y:
                                min_y = by
                            if ay > max_y:
                                max_y = ay
                            if by > max_y:
                                max_y = by
                    if segs:
                        props = feat.get("properties") or {}
                        parsed_faults.append(
                            (
                                min_x,
                                min_y,
                                max_x,
                                max_y,
                                segs,
                                str(props.get("name") or props.get("fault_name") or "Mapped fault"),
                                str(props.get("fault_class") or "fault"),
                                props.get("slip_sense"),
                            )
                        )
                self._faults = parsed_faults

            self._loaded = True
            return True

    def _read_u16(self, layer_offset: int, cell_idx: int) -> int:
        pos = layer_offset + (cell_idx << 1)
        return struct.unpack_from("<H", self._grid_bytes, pos)[0]

    def _sample_continuous(
        self,
        layer_offset: int,
        scale: float,
        nodata: int,
        r_f: float,
        c_f: float,
        row_nn: int,
        col_nn: int,
        nx: int,
        ny: int,
    ) -> float | None:
        r0 = int(math.floor(r_f))
        c0 = int(math.floor(c_f))
        r1 = r0 + 1
        c1 = c0 + 1
        if 0 <= r0 and r1 < ny and 0 <= c0 and c1 < nx:
            v00 = self._read_u16(layer_offset, r0 * nx + c0)
            v01 = self._read_u16(layer_offset, r0 * nx + c1)
            v10 = self._read_u16(layer_offset, r1 * nx + c0)
            v11 = self._read_u16(layer_offset, r1 * nx + c1)
            if v00 != nodata and v01 != nodata and v10 != nodata and v11 != nodata:
                dr = r_f - r0
                dc = c_f - c0
                top = v00 * (1.0 - dc) + v01 * dc
                bot = v10 * (1.0 - dc) + v11 * dc
                return round((top * (1.0 - dr) + bot * dr) / scale, 1)

        val = self._read_u16(layer_offset, row_nn * nx + col_nn)
        if val == nodata:
            return None
        return round(val / scale, 1)

    def compute(
        self,
        lon1: float,
        lat1: float,
        lon2: float,
        lat2: float,
        *,
        corridor_m: float = 500.0,
        samples: int = 180,
    ) -> dict[str, Any]:
        if not self._ensure_loaded() or self._meta is None:
            raise FileNotFoundError("Hydro grid data unavailable")

        meta = self._meta
        west, south, east, north = meta["bbox"]
        nx = int(meta["nx"])
        ny = int(meta["ny"])
        dx_deg = float(meta["dx_deg"])
        dy_deg = float(meta["dy_deg"])

        length_m = _haversine_m(lon1, lat1, lon2, lat2)
        if length_m < 1.0:
            raise ValueError("Transect start and end points must be distinct.")
        length_mi = length_m * M_TO_MI

        # Local tangent-plane metric conversion at transect mid-latitude
        lat_mid_r = math.radians(0.5 * (lat1 + lat2))
        sin_lat = math.sin(lat_mid_r)
        cos_lat = math.cos(lat_mid_r)
        wgs_a = 6378137.0
        wgs_e2 = 0.00669437999014
        denom = math.sqrt(1.0 - wgs_e2 * sin_lat * sin_lat)
        m_per_deg_lat = (math.pi / 180.0) * wgs_a * (1.0 - wgs_e2) / (denom * denom * denom)
        m_per_deg_lon = (math.pi / 180.0) * wgs_a * cos_lat / denom

        dx_m = (lon2 - lon1) * m_per_deg_lon
        dy_m = (lat2 - lat1) * m_per_deg_lat
        plane_len_m = math.hypot(dx_m, dy_m)
        ux = dx_m / plane_len_m
        uy = dy_m / plane_len_m

        dist_mi_arr: list[float] = []
        lon_arr: list[float] = []
        lat_arr: list[float] = []
        ground_arr: list[float | None] = []
        wt_arr: list[float | None] = []
        geol_arr: list[int] = []

        step_denom = max(1, samples - 1)
        for i in range(samples):
            t = i / step_denom
            lon = lon1 + t * (lon2 - lon1)
            lat = lat1 + t * (lat2 - lat1)
            d_mi = t * length_mi

            dist_mi_arr.append(round(d_mi, 3))
            lon_arr.append(round(lon, 5))
            lat_arr.append(round(lat, 5))

            col_nn = int((lon - west) / dx_deg)
            row_nn = int((north - lat) / dy_deg)
            if 0 <= row_nn < ny and 0 <= col_nn < nx:
                r_f = (north - lat) / dy_deg - 0.5
                c_f = (lon - west) / dx_deg - 0.5
                g_val = self._sample_continuous(
                    self._ground_off, self._ground_scale, self._ground_nodata, r_f, c_f, row_nn, col_nn, nx, ny
                )
                w_val = self._sample_continuous(
                    self._wt_off, self._wt_scale, self._wt_nodata, r_f, c_f, row_nn, col_nn, nx, ny
                )
                raw_gidx = self._read_u16(self._geol_off, row_nn * nx + col_nn)
                gidx = -1 if raw_gidx == self._geol_nodata or raw_gidx >= len(self._palette) else raw_gidx
                ground_arr.append(g_val)
                wt_arr.append(w_val)
                geol_arr.append(gidx)
            else:
                ground_arr.append(None)
                wt_arr.append(None)
                geol_arr.append(-1)

        # Build contiguous geology segments
        geol_segments: list[dict[str, Any]] = []
        seg_start = 0
        for i in range(1, samples + 1):
            if i == samples or geol_arr[i] != geol_arr[seg_start]:
                gidx = geol_arr[seg_start]
                seg: dict[str, Any] = {
                    "start_mi": dist_mi_arr[seg_start],
                    "end_mi": dist_mi_arr[min(i, samples - 1)],
                    "geol_idx": gidx,
                }
                if 0 <= gidx < len(self._palette):
                    pe = self._palette[gidx]
                    seg["symbol"] = pe["symbol"]
                    seg["name"] = pe["name"]
                    seg["color_hex"] = pe["color_hex"]
                    seg["tier"] = pe["tier"]
                else:
                    seg["symbol"] = None
                    seg["name"] = None
                    seg["color_hex"] = "#d9d6ce"
                    seg["tier"] = None
                geol_segments.append(seg)
                seg_start = i

        # Fault crossings via exact 2D segment-segment intersection
        t_min_x = min(lon1, lon2)
        t_max_x = max(lon1, lon2)
        t_min_y = min(lat1, lat2)
        t_max_y = max(lat1, lat2)
        d1x = lon2 - lon1
        d1y = lat2 - lat1

        raw_crossings: list[dict[str, Any]] = []
        for fmin_x, fmin_y, fmax_x, fmax_y, segs, fname, fclass, slip_sense in self._faults:
            if fmax_x < t_min_x or fmin_x > t_max_x or fmax_y < t_min_y or fmin_y > t_max_y:
                continue
            for ax, ay, bx, by in segs:
                if max(ax, bx) < t_min_x or min(ax, bx) > t_max_x or max(ay, by) < t_min_y or min(ay, by) > t_max_y:
                    continue
                d2x = bx - ax
                d2y = by - ay
                cross = d1x * d2y - d1y * d2x
                if abs(cross) <= 1e-15:
                    continue
                qx = ax - lon1
                qy = ay - lat1
                t_hit = (qx * d2y - qy * d2x) / cross
                if t_hit < 0.0 or t_hit > 1.0:
                    continue
                u_hit = (qx * d1y - qy * d1x) / cross
                if u_hit < 0.0 or u_hit > 1.0:
                    continue
                raw_crossings.append(
                    {
                        "dist_mi": round(t_hit * length_mi, 3),
                        "name": fname,
                        "fault_class": fclass,
                        "slip_sense": slip_sense,
                    }
                )

        raw_crossings.sort(key=lambda c: (c["dist_mi"], c["fault_class"], c["name"]))
        fault_crossings: list[dict[str, Any]] = []
        for fc in raw_crossings:
            if any(
                abs(fc["dist_mi"] - prev["dist_mi"]) < 0.03
                and fc["name"] == prev["name"]
                and fc["fault_class"] == prev["fault_class"]
                for prev in fault_crossings
            ):
                continue
            fault_crossings.append(fc)

        # Project wells within corridor_m orthogonal distance
        pad_lon = (corridor_m / m_per_deg_lon) + 1e-4
        pad_lat = (corridor_m / m_per_deg_lat) + 1e-4
        w_min_x = t_min_x - pad_lon
        w_max_x = t_max_x + pad_lon
        w_min_y = t_min_y - pad_lat
        w_max_y = t_max_y + pad_lat

        projected_wells: list[dict[str, Any]] = []
        for w in self._wells:
            wlon = w["lon"]
            wlat = w["lat"]
            if wlon < w_min_x or wlon > w_max_x or wlat < w_min_y or wlat > w_max_y:
                continue
            rx = (wlon - lon1) * m_per_deg_lon
            ry = (wlat - lat1) * m_per_deg_lat
            along_m = rx * ux + ry * uy
            if along_m < 0.0 or along_m > plane_len_m:
                continue
            signed_perp_m = -rx * uy + ry * ux
            if abs(signed_perp_m) > corridor_m:
                continue
            projected_wells.append(
                {
                    "id": w["id"],
                    "src": w["src"],
                    "dist_mi": round((along_m / plane_len_m) * length_mi, 3),
                    "offset_m": round(signed_perp_m, 1),
                    "ground_elev_ft": w["ground_elev_ft"],
                    "bottom_elev_ft": w["bottom_elev_ft"],
                    "water_elev_ft": w["water_elev_ft"],
                    "pump_elev_ft": w["pump_elev_ft"],
                    "zone_top_elev_ft": w["zone_top_elev_ft"],
                    "zone_bot_elev_ft": w["zone_bot_elev_ft"],
                    "total_depth_ft": w["total_depth_ft"],
                    "static_water_level_ft": w["static_water_level_ft"],
                    "yield_gpm": w["yield_gpm"],
                    "uses": w["uses"],
                    "geol_symbol": w["geol_symbol"],
                    "aquifer_class": w["aquifer_class"],
                    "wt_eligible": w["wt_eligible"],
                    "address": w.get("address"),
                }
            )
        projected_wells.sort(key=lambda w: (w["dist_mi"], abs(w["offset_m"])))

        # Nearby landmarks (within 1,500 m)
        transect_landmarks: list[dict[str, Any]] = []
        for lm in self._landmarks:
            rx = (float(lm["lon"]) - lon1) * m_per_deg_lon
            ry = (float(lm["lat"]) - lat1) * m_per_deg_lat
            al = rx * ux + ry * uy
            pp = abs(-rx * uy + ry * ux)
            if -250.0 <= al <= plane_len_m + 250.0 and pp <= 1500.0:
                clamped_al = max(0.0, min(plane_len_m, al))
                transect_landmarks.append(
                    {
                        "id": lm["id"],
                        "label": lm["label"],
                        "dist_mi": round((clamped_al / plane_len_m) * length_mi, 3),
                        "offset_m": round(pp, 1),
                        "elev_ft": lm.get("elev_ft"),
                    }
                )
        transect_landmarks.sort(key=lambda m: (m["dist_mi"], m["offset_m"]))
        dedup_landmarks: list[dict[str, Any]] = []
        for mk in transect_landmarks:
            if dedup_landmarks and abs(mk["dist_mi"] - dedup_landmarks[-1]["dist_mi"]) < 0.18:
                if mk["offset_m"] < dedup_landmarks[-1]["offset_m"]:
                    dedup_landmarks[-1] = mk
            else:
                dedup_landmarks.append(mk)

        direction = _transect_direction(dx_m, dy_m)
        title = (
            f"Custom Transect ({lat1:.3f}°N, {abs(lon1):.3f}°W → "
            f"{lat2:.3f}°N, {abs(lon2):.3f}°W)"
        )

        return {
            "id": "custom",
            "title": title,
            "short_label": "Custom Transect",
            "direction": direction,
            "area": "custom",
            "start": [round(lon1, 5), round(lat1, 5)],
            "end": [round(lon2, 5), round(lat2, 5)],
            "length_mi": round(length_mi, 3),
            "length_m": round(length_m, 1),
            "default_corridor_m": int(round(corridor_m)),
            "max_corridor_m": int(round(corridor_m)),
            "n_samples": samples,
            "profile": {
                "dist_mi": dist_mi_arr,
                "lon": lon_arr,
                "lat": lat_arr,
                "ground_ft": ground_arr,
                "wt_ft": wt_arr,
                "geol_idx": geol_arr,
            },
            "geol_segments": geol_segments,
            "fault_crossings": fault_crossings,
            "landmarks": dedup_landmarks,
            "wells": projected_wells,
        }


def normalize_base_path(raw: str) -> str:
    cleaned = (raw or "").strip().rstrip("/")
    if not cleaned:
        return ""
    if not cleaned.startswith("/"):
        cleaned = "/" + cleaned
    cleaned = posixpath.normpath(cleaned).rstrip("/")
    return "" if cleaned in ("", "/") else cleaned


class AppContext:
    def __init__(
        self,
        base_dir: Path,
        usgs_ttl: int = USGS_CACHE_TTL_SECONDS,
        base_path: str = "",
    ) -> None:
        self.base_dir = base_dir.resolve()
        self.static_dir = (self.base_dir / "static").resolve()
        self.data_dir = (self.base_dir / "data").resolve()
        self.base_path = normalize_base_path(base_path)
        self.usgs_cache = UsgsLiveCache(self.data_dir, ttl_seconds=usgs_ttl)
        self.gzip_cache = GzipFileCache()
        self.geology_tiles = GeologyTilesStore(self.data_dir / "geology.mbtiles")
        self.cross_section = HydroCrossSectionEngine(self.data_dir)

    def close(self) -> None:
        self.geology_tiles.close()

    def health_payload(self) -> dict[str, Any]:
        files_info: dict[str, dict[str, Any]] = {}
        available: list[str] = []
        missing: list[str] = []

        present_names: set[str] = set()
        if self.data_dir.is_dir():
            for entry in sorted(self.data_dir.rglob("*")):
                if entry.is_file():
                    rel_posix = entry.relative_to(self.data_dir).as_posix()
                    if any(part.startswith(".") for part in rel_posix.split("/")):
                        continue
                    present_names.add(rel_posix)

        all_names = sorted(set(EXPECTED_DATA_FILES) | present_names)
        for name in all_names:
            p = self.data_dir / name
            if p.is_file():
                st = p.stat()
                files_info[name] = {
                    "exists": True,
                    "size_bytes": st.st_size,
                    "mtime": dt.datetime.fromtimestamp(st.st_mtime, tz=dt.timezone.utc).strftime(
                        "%Y-%m-%dT%H:%M:%SZ"
                    ),
                }
                available.append(name)
            else:
                files_info[name] = {"exists": False, "size_bytes": 0, "mtime": None}
                if name in EXPECTED_DATA_FILES:
                    missing.append(name)

        return {
            "status": "ok",
            "service": "powjh-water-map",
            "timestamp": _utc_now_iso(),
            "data_dir": str(self.data_dir),
            "expected_count": len(EXPECTED_DATA_FILES),
            "available_count": len(available),
            "missing_expected_files": missing,
            "files": files_info,
        }


def make_handler(ctx: AppContext) -> type[http.server.BaseHTTPRequestHandler]:
    class WaterMapHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            sys.stderr.write(
                f"[{_utc_now_iso()}] {self.address_string()} {fmt % args}\n"
            )

        def _accepts_gzip(self) -> bool:
            ae = self.headers.get("Accept-Encoding", "")
            return "gzip" in ae.lower()

        def _send_bytes(
            self,
            status: int,
            body: bytes,
            content_type: str,
            *,
            cache_control: str = "no-cache",
            allow_gzip: bool = True,
            head_only: bool = False,
            gzip_override: bytes | None = None,
        ) -> None:
            is_compressible = allow_gzip and any(
                content_type.startswith(prefix) for prefix in COMPRESSIBLE_TYPES
            )
            use_gzip = is_compressible and self._accepts_gzip() and len(body) > 1024
            payload = body
            if use_gzip:
                payload = gzip_override if gzip_override is not None else gzip.compress(body, compresslevel=5)

            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", cache_control)
            self.send_header("X-Content-Type-Options", "nosniff")
            if use_gzip:
                self.send_header("Content-Encoding", "gzip")
                self.send_header("Vary", "Accept-Encoding")
            else:
                self.send_header("Accept-Ranges", "bytes")
            self.end_headers()
            if not head_only:
                self.wfile.write(payload)

        def _send_json(self, status: int, obj: Any, *, head_only: bool = False) -> None:
            raw = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            self._send_bytes(
                status,
                raw,
                "application/json; charset=utf-8",
                cache_control="no-cache",
                head_only=head_only,
            )

        def _resolve_safe(self, root: Path, rel_path: str) -> Path | None:
            cleaned = posixpath.normpath("/" + rel_path).lstrip("/")
            if not cleaned or cleaned == ".":
                return None
            target = (root / cleaned).resolve()
            try:
                target.relative_to(root)
            except ValueError:
                return None
            return target

        def _parse_byte_range(self, range_header: str, total_size: int) -> tuple[int, int] | None:
            if not range_header or total_size <= 0:
                return None
            hdr = range_header.strip()
            if not hdr.lower().startswith("bytes="):
                return None
            spec = hdr[6:].split(",", 1)[0].strip()
            if "-" not in spec:
                return None
            start_s, end_s = spec.split("-", 1)
            start_s = start_s.strip()
            end_s = end_s.strip()
            try:
                if start_s == "":
                    # Suffix byte range: bytes=-N
                    suffix = int(end_s)
                    if suffix <= 0:
                        return None
                    start = max(0, total_size - suffix)
                    end = total_size - 1
                else:
                    start = int(start_s)
                    end = total_size - 1 if end_s == "" else min(int(end_s), total_size - 1)
            except ValueError:
                return None
            if start < 0 or start >= total_size or end < start:
                return None
            return start, end

        def _serve_file(self, path: Path, *, cache_control: str, head_only: bool) -> None:
            if not path.is_file():
                self._send_json(404, {"error": "Not found"}, head_only=head_only)
                return

            ctype, _ = mimetypes.guess_type(str(path))
            if not ctype:
                ctype = "application/octet-stream"
            if ctype.startswith("text/") or ctype in (
                "application/json",
                "application/geo+json",
                "application/javascript",
            ):
                ctype = f"{ctype}; charset=utf-8"

            st = path.stat()
            file_size = st.st_size
            range_hdr = self.headers.get("Range")
            is_compressible = any(ctype.startswith(prefix) for prefix in COMPRESSIBLE_TYPES)

            if range_hdr:
                byte_range = self._parse_byte_range(range_hdr, file_size)
                if byte_range is None:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{file_size}")
                    self.send_header("Content-Length", "0")
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("X-Content-Type-Options", "nosniff")
                    self.end_headers()
                    return
                start, end = byte_range
                length = end - start + 1
                chunk = b""
                if not head_only:
                    with path.open("rb") as fh:
                        fh.seek(start)
                        chunk = fh.read(length)
                self.send_response(206)
                self.send_header("Content-Type", ctype)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
                self.send_header("Content-Length", str(length))
                self.send_header("Cache-Control", cache_control)
                self.send_header("X-Content-Type-Options", "nosniff")
                self.end_headers()
                if not head_only:
                    self.wfile.write(chunk)
                return

            with path.open("rb") as fh:
                raw = fh.read()

            gzip_bytes: bytes | None = None
            if is_compressible and self._accepts_gzip() and len(raw) > 1024:
                gzip_bytes = ctx.gzip_cache.get_gzip(path, st.st_mtime, st.st_size, raw)

            self._send_bytes(
                200,
                raw,
                ctype,
                cache_control=cache_control,
                head_only=head_only,
                gzip_override=gzip_bytes,
            )

        def _send_no_content(self, *, cache_control: str = "public, max-age=300") -> None:
            self.send_response(204)
            self.send_header("Cache-Control", cache_control)
            self.send_header("Content-Length", "0")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()

        def _serve_geology_tile(self, z: int, x: int, y: int, *, head_only: bool) -> None:
            tile_data = ctx.geology_tiles.get_tile(z, x, y)
            if not tile_data:
                self._send_no_content(cache_control="public, max-age=300")
                return

            is_gzipped = len(tile_data) >= 2 and tile_data[:2] == b"\x1f\x8b"
            if is_gzipped and self._accepts_gzip():
                payload = tile_data
                send_gzip = True
            elif is_gzipped:
                payload = gzip.decompress(tile_data)
                send_gzip = False
            else:
                payload = tile_data
                send_gzip = False

            self.send_response(200)
            self.send_header("Content-Type", "application/vnd.mapbox-vector-tile")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "public, max-age=3600")
            self.send_header("Vary", "Accept-Encoding")
            self.send_header("X-Content-Type-Options", "nosniff")
            if send_gzip:
                self.send_header("Content-Encoding", "gzip")
            self.end_headers()
            if not head_only:
                self.wfile.write(payload)

        def _serve_cross_section(self, query: dict[str, list[str]], *, head_only: bool) -> None:
            def _req_float(name: str) -> float:
                raw_list = query.get(name)
                if not raw_list or raw_list[0] == "":
                    raise ValueError(f"Missing required query parameter '{name}'")
                val = float(raw_list[0])
                if not math.isfinite(val):
                    raise ValueError(f"Parameter '{name}' must be finite")
                return val

            try:
                lon1 = _req_float("lon1")
                lat1 = _req_float("lat1")
                lon2 = _req_float("lon2")
                lat2 = _req_float("lat2")
                corridor_raw = query.get("corridor_m", ["500"])[0]
                corridor_m = max(100.0, min(2500.0, float(corridor_raw)))
                samples_raw = query.get("samples", ["180"])[0]
                samples = max(40, min(300, int(float(samples_raw))))
            except ValueError as exc:
                self._send_json(400, {"error": str(exc)}, head_only=head_only)
                return

            try:
                payload = ctx.cross_section.compute(
                    lon1,
                    lat1,
                    lon2,
                    lat2,
                    corridor_m=corridor_m,
                    samples=samples,
                )
            except ValueError as exc:
                self._send_json(400, {"error": str(exc)}, head_only=head_only)
                return
            except FileNotFoundError as exc:
                self._send_json(503, {"error": str(exc)}, head_only=head_only)
                return

            self._send_json(200, payload, head_only=head_only)

        def _dispatch(self, head_only: bool = False) -> None:
            parsed = urllib.parse.urlsplit(self.path)
            path = urllib.parse.unquote(parsed.path)
            query = urllib.parse.parse_qs(parsed.query)

            if ctx.base_path:
                if path == ctx.base_path:
                    location = f"{ctx.base_path}/"
                    if parsed.query:
                        location = f"{location}?{parsed.query}"
                    self.send_response(308)
                    self.send_header("Location", location)
                    self.send_header("Content-Length", "0")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    return
                if path.startswith(ctx.base_path + "/"):
                    path = path[len(ctx.base_path) :]
                else:
                    self._send_json(404, {"error": "Not found"}, head_only=head_only)
                    return

            if path == "/api/health":
                self._send_json(200, ctx.health_payload(), head_only=head_only)
                return

            if path == "/api/usgs-live":
                force = query.get("refresh", ["0"])[0] in ("1", "true", "yes")
                payload = ctx.usgs_cache.get(force_refresh=force)
                self._send_json(200, payload, head_only=head_only)
                return

            if path == "/api/cross-section":
                self._serve_cross_section(query, head_only=head_only)
                return

            if path.startswith("/tiles/geology/"):
                m = GEOLOGY_TILE_RE.match(path)
                if not m:
                    self._send_no_content(cache_control="public, max-age=300")
                    return
                z, x, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
                self._serve_geology_tile(z, x, y, head_only=head_only)
                return

            if path.startswith("/data/"):
                rel = path[len("/data/") :]
                target = self._resolve_safe(ctx.data_dir, rel)
                if target is None:
                    self._send_json(404, {"error": "Not found"}, head_only=head_only)
                    return
                self._serve_file(target, cache_control="public, max-age=300", head_only=head_only)
                return

            if path == "/" or path == "/index.html":
                self._serve_file(
                    ctx.static_dir / "index.html",
                    cache_control="no-cache",
                    head_only=head_only,
                )
                return

            rel = path[len("/static/") :] if path.startswith("/static/") else path.lstrip("/")
            target = self._resolve_safe(ctx.static_dir, rel)
            if target is None:
                self._send_json(404, {"error": "Not found"}, head_only=head_only)
                return
            cc = "public, max-age=86400" if rel.startswith(("vendor/", "media/")) else "no-cache"
            self._serve_file(target, cache_control=cc, head_only=head_only)

        def do_GET(self) -> None:
            self._dispatch(head_only=False)

        def do_HEAD(self) -> None:
            self._dispatch(head_only=True)

    return WaterMapHandler


class ReusableThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    _app_ctx: AppContext | None = None
    base_path: str = ""

    def server_close(self) -> None:
        try:
            super().server_close()
        finally:
            if self._app_ctx is not None:
                self._app_ctx.close()


def parse_bind_list(raw: str) -> list[str]:
    ips = [part.strip() for part in raw.split(",") if part.strip()]
    if not ips:
        raise ValueError("At least one bind IP is required.")
    for ip in ips:
        if ip in DISALLOWED_BINDS:
            raise ValueError(
                f"Binding to '{ip}' is forbidden. Use explicit loopback or private IPs (e.g. 127.0.0.1)."
            )
    return ips


def create_servers(
    bind_ips: list[str],
    port: int,
    base_dir: Path | None = None,
    usgs_ttl: int = USGS_CACHE_TTL_SECONDS,
    base_path: str = "",
) -> list[ReusableThreadingHTTPServer]:
    root = (base_dir or Path(__file__).resolve().parent).resolve()
    ctx = AppContext(root, usgs_ttl=usgs_ttl, base_path=base_path)
    handler_cls = make_handler(ctx)
    servers: list[ReusableThreadingHTTPServer] = []
    try:
        for ip in bind_ips:
            srv = ReusableThreadingHTTPServer((ip, port), handler_cls)
            srv._app_ctx = ctx
            srv.base_path = ctx.base_path
            servers.append(srv)
    except OSError:
        for srv in servers:
            srv.server_close()
        raise
    return servers


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Serve Jackson Hole Water & Geology map and POWJH briefing."
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("POWJH_PORT", str(DEFAULT_PORT))),
        help=f"Port to listen on (default: {DEFAULT_PORT})",
    )
    parser.add_argument(
        "--bind",
        type=str,
        default=os.environ.get("POWJH_BIND", ",".join(DEFAULT_BINDS)),
        help="Comma-separated bind IPs (default: 127.0.0.1 or POWJH_BIND; never 0.0.0.0)",
    )
    parser.add_argument(
        "--base-path",
        type=str,
        default=os.environ.get("POWJH_BASE_PATH", ""),
        help="Optional URL mount prefix (e.g. /water; default from POWJH_BASE_PATH or root)",
    )
    args = parser.parse_args(argv)

    try:
        bind_ips = parse_bind_list(args.bind)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    servers = create_servers(bind_ips, args.port, base_path=args.base_path)
    stop_event = threading.Event()

    def _handle_signal(_signum: int, _frame: Any) -> None:
        stop_event.set()

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    bp_suffix = f"{servers[0].base_path}/" if servers and servers[0].base_path else ""
    threads: list[threading.Thread] = []
    for srv in servers:
        host, bound_port = srv.server_address[:2]
        t = threading.Thread(
            target=srv.serve_forever,
            kwargs={"poll_interval": 0.25},
            name=f"http-{host}:{bound_port}",
            daemon=True,
        )
        t.start()
        threads.append(t)
        print(f"Listening on http://{host}:{bound_port}{bp_suffix}", flush=True)

    try:
        while not stop_event.is_set():
            stop_event.wait(0.5)
    finally:
        for srv in servers:
            srv.shutdown()
            srv.server_close()
        for t in threads:
            t.join(timeout=2.0)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
