#!/usr/bin/env python3
"""Export powjh-water-map as a 100% static DigitalOcean Spaces (S3) bundle.

Stdlib-only Python 3.12 script:
- Copies runtime frontend assets from static/ (HTML, CSS, ES modules, vendor/, media/).
- Copies runtime data/ files needed by the static app (excluding server/build artifacts:
  geology.mbtiles, hydro_grid.bin, hydro_grid_meta.json, geology_analog_vectorized.geojson).
- Unpacks data/geology.mbtiles into <out>/tiles/geology/{z}/{x}/{y}.pbf using XYZ row
  numbering (y_xyz = (1 << z) - 1 - tile_row), verifying gzip headers (\x1f\x8b) so
  Spaces serves them directly with Content-Encoding: gzip and
  Content-Type: application/vnd.mapbox-vector-tile.
- Writes data/deploy_manifest.json (and copies it into <out>/data/deploy_manifest.json)
  with exact byte breakdowns, load-stage classifications, and static feature support.
"""

from __future__ import annotations

import argparse
import datetime as dt
import gzip
import json
import mimetypes
import shutil
import sqlite3
import sys
import urllib.parse
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_OUT_DIR = Path("/hd2/cache/powjh-water-map/spaces_dist")
DEFAULT_MANIFEST_PATH = ROOT_DIR / "data" / "deploy_manifest.json"

EXCLUDED_SERVER_ARTIFACTS: dict[str, str] = {
    "geology.mbtiles": "Unpacked into tiles/geology/{z}/{x}/{y}.pbf for static S3 serving",
    "geology_analog_vectorized.geojson": "Build intermediate already compiled into MVT geology tiles",
}

LEGACY_GEOLOGY_FILES: set[str] = {
    "geology_detailed.geojson",
    "geology_bedrock.geojson",
    "geology_surficial_100k.geojson",
}

INITIAL_MAP_DATA_FILES: set[str] = {
    "geology_legend.json",
    "geology_unit_catalog.json",
    "wq_stations.geojson",
    "impaired_streams.geojson",
    "usgs_live_snapshot.json",
    "wells.geojson",
    "wells_summary.json",
    "faults.geojson",
    "gw_levels.json",
}

ON_DEMAND_LAYER_FILES: set[str] = {
    "springs.geojson",
    "aquifers.geojson",
    "landslides.geojson",
    *LEGACY_GEOLOGY_FILES,
}

# Heavy tab-scoped 3D transport, 30-year plume, and transect datasets stay on_demand_tab so initial #map gzip load stays < 1 MiB.
ON_DEMAND_TAB_DATA_FILES: set[str] = {
    "wells_3d.json",
    "hydro_grid.bin",
    "hydro_grid_meta.json",
    "valley_plumes_2026_init.bin",
    "verified_sources.geojson",
    "valley_30yr_summary.json",
    "plumes/hist_nitrate.bin",
    "plumes/hist_pfas.bin",
    "plumes/hist_ammonia.bin",
    "plumes/hist_benzene.bin",
    "plumes/hist_pesticides.bin",
    "plumes/hist_ecoli.bin",
    "mf6_pfas_3d.json",
    "gpu_pfas_3d.json",
    "gpu_fish_creek_n.json",
    "gpu_south_park_n.json",
    "gpu_jackson_benzene.json",
    "public_records_guide.json",
}

SOCIAL_MEDIA_DATA_PREFIXES: tuple[str, ...] = (
    "jac_pfas_3way_compare.",
)

ON_DEMAND_VENDOR_FILES: set[str] = {
    "vendor/three.module.min.js",
    "vendor/OrbitControls.js",
}


def classify_data_file(name: str) -> tuple[str, str]:
    """Return (category, load_stage) for a runtime file under data/."""
    if name in LEGACY_GEOLOGY_FILES:
        return "lazy_geology_data", "on_demand_layer"
    if name.startswith(SOCIAL_MEDIA_DATA_PREFIXES):
        return "social_media", "on_demand_media"
    if name in INITIAL_MAP_DATA_FILES:
        return "core_data", "initial_map"
    if name in ON_DEMAND_LAYER_FILES:
        return "core_data", "on_demand_layer"
    if name in ON_DEMAND_TAB_DATA_FILES:
        return "core_data", "on_demand_tab"
    return "core_data", "on_demand_tab"

ALREADY_COMPRESSED_EXTS: set[str] = {
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".gif",
    ".mp4",
    ".webm",
    ".pbf",
    ".gz",
    ".woff2",
}

EXTRA_MIME_TYPES: dict[str, str] = {
    ".geojson": "application/geo+json",
    ".json": "application/json",
    ".js": "application/javascript",
    ".mjs": "application/javascript",
    ".css": "text/css",
    ".html": "text/html",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".gif": "image/gif",
    ".mp4": "video/mp4",
    ".webm": "video/webm",
    ".bin": "application/octet-stream",
    ".pbf": "application/vnd.mapbox-vector-tile",
}


def _utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _guess_content_type(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in EXTRA_MIME_TYPES:
        return EXTRA_MIME_TYPES[ext]
    ctype, _ = mimetypes.guess_type(str(path))
    return ctype or "application/octet-stream"


def _gzip_size(raw: bytes, suffix: str) -> int:
    if suffix.lower() in ALREADY_COMPRESSED_EXTS:
        return len(raw)
    return len(gzip.compress(raw, compresslevel=6))


def _cache_control_for(rel_path: str, category: str) -> str:
    if rel_path == "index.html":
        return "public, max-age=300, must-revalidate"
    if category == "app_shell":
        return "public, max-age=3600"
    if category == "vendor_libs":
        return "public, max-age=31536000, immutable"
    if category == "mvt_tiles":
        return "public, max-age=604800"
    if category == "social_media":
        return "public, max-age=86400"
    return "public, max-age=3600"


def _feature_matrix(static_dir: Path | None = None) -> list[dict[str, str]]:
    has_3way_media = bool(
        static_dir
        and (static_dir / "media").is_dir()
        and any((static_dir / "media").glob("jac_pfas_3way_compare.*"))
    )
    pfas_media_dep = "data/*.json + media/jac_pfas_plume.{mp4,gif}"
    if has_3way_media:
        pfas_media_dep += " + media/jac_pfas_3way_compare.*"

    return [
        {
            "feature": "Map + 1:24k MVT Geology",
            "status": "full",
            "status_label": "100% Static",
            "runtime_dependency": "Unpacked tiles/geology/{z}/{x}/{y}.pbf (gzip)",
            "explanation": "All 3,843 pre-gzipped Mapbox Vector Tiles stream straight from Spaces CDN with Content-Encoding: gzip; zero JS changes needed.",
        },
        {
            "feature": "5,847 WSEO Wells + Addresses",
            "status": "full",
            "status_label": "100% Static",
            "runtime_dependency": "data/wells.geojson + data/wells_3d.json",
            "explanation": "Full permitted-well dataset, road addresses, depth/use filters, and elevation index load as static JSON/GeoJSON.",
        },
        {
            "feature": "Live USGS Stream Gauges (direct browser CORS)",
            "status": "direct_cors",
            "status_label": "Direct Browser CORS",
            "runtime_dependency": "api.waterdata.usgs.gov + data/usgs_live_snapshot.json",
            "explanation": "USGS OGC API sends Access-Control-Allow-Origin: *; browser fetches live continuous stream readings directly and merges onto cached station metadata, with offline snapshot fallback.",
        },
        {
            "feature": "Groundwater Streamlines & Plume Simulator",
            "status": "full",
            "status_label": "100% Static",
            "runtime_dependency": "data/flow_field.bin + data/flow_field_meta.json",
            "explanation": "Darcy advection-dispersion particle transport and animated streamlines run completely client-side in browser ES modules.",
        },
        {
            "feature": "11 Risk Simulations",
            "status": "full",
            "status_label": "100% Static",
            "runtime_dependency": "data/risk_simulations.json + flow_field.bin",
            "explanation": "All 11 scenario presets, receptor tracking, validation benchmarks, and 68 POWJH risk linkages run client-side.",
        },
        {
            "feature": "5 Valley Cross-Section Presets",
            "status": "full",
            "status_label": "100% Static",
            "runtime_dependency": "data/cross_sections_presets.json",
            "explanation": "All 5 curated hydro-geologic valley transects (Wilson-Fall Creek, Fish Creek, Flat Creek, Hoback, Teton Village) with projected wells and plumes load statically.",
        },
        {
            "feature": "3D Subsurface Viewer",
            "status": "full",
            "status_label": "100% Static",
            "runtime_dependency": "vendor/three.module.min.js + data/terrain_3d.json",
            "explanation": "WebGL Three.js terrain and 3D well-casing viewer loads lazily on demand from static files.",
        },
        {
            "feature": "Briefing / Actions / Risks / PFAS Video",
            "status": "full",
            "status_label": "100% Static",
            "runtime_dependency": pfas_media_dep,
            "explanation": "All editorial tabs, 36-document POWJH synthesis, deploy guide, and HTTP Range-seekable PFAS MP4/GIF assets stream statically from Spaces.",
        },
        {
            "feature": "112-Year 3D Valley Plumes (Two-Tier VPL1 + VPH2)",
            "status": "full",
            "status_label": "100% Static",
            "runtime_dependency": "data/valley_plumes_2026_init.bin (VPL1, 452 KB) + data/plumes/hist_*.bin (6× VPH2, ~3.7 MB raw / ~1.7 MB gzip)",
            "explanation": "Full-res 360×480 8-bit 2026 snapshot (VPL1) renders immediately, while 6 compact VPH2 histories (180×240 anchored 4-bit nibble-RLE, 1915–2036 A/B) stream lazily on demand with < 10 MB tablet JS RAM.",
        },
        {
            "feature": "Custom Draw-Your-Own Cross-Section",
            "status": "full",
            "status_label": "100% Static (client-side hydro_grid.bin slicer)",
            "runtime_dependency": "data/hydro_grid.bin + data/hydro_grid_meta.json + transect_slicer.js",
            "explanation": "Arbitrary freehand transect slicing runs 100% client-side in the browser using data/hydro_grid.bin (lazy-loaded on tablet and desktop >= 760px), with zero backend required.",
        },
    ]


def _clean_output_dir(out_dir: Path) -> None:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)


def _copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def _unpack_mbtiles(mbtiles_path: Path, tiles_root: Path) -> tuple[int, int, int, dict[str, dict[str, int]]]:
    if not mbtiles_path.is_file():
        raise FileNotFoundError(f"Missing MBTiles archive: {mbtiles_path}")

    uri = f"file:{urllib.parse.quote(str(mbtiles_path.resolve()), safe='/')}?mode=ro"
    con = sqlite3.connect(uri, uri=True)
    tile_count = 0
    tile_bytes = 0
    recompressed = 0
    by_zoom: dict[str, dict[str, int]] = {}
    try:
        con.execute("PRAGMA query_only=ON")
        cur = con.execute(
            "SELECT zoom_level, tile_column, tile_row, tile_data "
            "FROM tiles ORDER BY zoom_level, tile_column, tile_row"
        )
        for z, x, tms_row, raw_blob in cur:
            z_int = int(z)
            x_int = int(x)
            y_xyz = (1 << z_int) - 1 - int(tms_row)
            blob = bytes(raw_blob)
            if len(blob) < 2 or blob[:2] != b"\x1f\x8b":
                blob = gzip.compress(blob, compresslevel=6)
                recompressed += 1
            out_tile = tiles_root / str(z_int) / str(x_int) / f"{y_xyz}.pbf"
            out_tile.parent.mkdir(parents=True, exist_ok=True)
            out_tile.write_bytes(blob)

            tile_count += 1
            tile_bytes += len(blob)
            z_key = str(z_int)
            z_entry = by_zoom.setdefault(z_key, {"count": 0, "bytes": 0})
            z_entry["count"] += 1
            z_entry["bytes"] += len(blob)
    finally:
        con.close()

    return tile_count, tile_bytes, recompressed, by_zoom


def export_static_bundle(
    *,
    root_dir: Path = ROOT_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    manifest_path: Path | None = DEFAULT_MANIFEST_PATH,
    include_legacy_geology: bool = True,
) -> dict[str, Any]:
    static_dir = root_dir / "static"
    data_dir = root_dir / "data"
    if not static_dir.is_dir() or not data_dir.is_dir():
        raise FileNotFoundError(f"Expected static/ and data/ under {root_dir}")

    out_dir = out_dir.resolve()
    _clean_output_dir(out_dir)

    file_records: list[dict[str, Any]] = []
    cat_stats: dict[str, dict[str, Any]] = {
        "app_shell": {
            "id": "app_shell",
            "label": "App Shell (HTML, CSS, ES Modules)",
            "file_count": 0,
            "raw_bytes": 0,
            "gzip_bytes": 0,
            "notes": "Zero-build static HTML/CSS and native browser ES modules.",
            "cache_control": "public, max-age=3600 (index.html: 300s)",
            "content_encoding": "CDN gzip / brotli",
        },
        "vendor_libs": {
            "id": "vendor_libs",
            "label": "Vendored Libraries (Leaflet, Three.js, PBF)",
            "file_count": 0,
            "raw_bytes": 0,
            "gzip_bytes": 0,
            "notes": "Self-hosted third-party libraries; Three.js + OrbitControls load lazily only on #3d.",
            "cache_control": "public, max-age=31536000, immutable",
            "content_encoding": "CDN gzip / brotli",
        },
        "core_data": {
            "id": "core_data",
            "label": "Core Runtime Data (JSON, GeoJSON, Flow Grid)",
            "file_count": 0,
            "raw_bytes": 0,
            "gzip_bytes": 0,
            "notes": "Initial map overlays, 5,847 WSEO wells, 3D MODFLOW 6 flow_field.bin, two-tier VPL1 (452 KB) + 6× compact VPH2 (~3.7 MB raw / ~1.7 MB gzip) valley plumes, 11 risk simulations, 5 cross-section presets, 3D terrain, on-demand 3D GPU & PFAS model datasets, and editorial datasets.",
            "cache_control": "public, max-age=3600",
            "content_encoding": "CDN gzip / brotli",
        },
        "lazy_geology_data": {
            "id": "lazy_geology_data",
            "label": "Lazy Legacy Geology Overlays (Optional GeoJSON)",
            "file_count": 0,
            "raw_bytes": 0,
            "gzip_bytes": 0,
            "notes": "Unchecked by default (1:24k MVT vector tiles are primary); kept in Spaces so every left-rail checkbox works on demand.",
            "cache_control": "public, max-age=3600",
            "content_encoding": "CDN gzip / brotli",
        },
        "mvt_tiles": {
            "id": "mvt_tiles",
            "label": "Unpacked Geology MVT Tiles (z9–z15 .pbf)",
            "file_count": 0,
            "raw_bytes": 0,
            "gzip_bytes": 0,
            "notes": "Pre-gzipped Mapbox Vector Tiles unpacked from geology.mbtiles with XYZ row paths; upload with Content-Encoding: gzip.",
            "cache_control": "public, max-age=604800",
            "content_encoding": "gzip (pre-compressed)",
        },
        "social_media": {
            "id": "social_media",
            "label": "3D GPU & PFAS Media Assets (MP4, GIF, Posters)",
            "file_count": 0,
            "raw_bytes": 0,
            "gzip_bytes": 0,
            "notes": "Loaded lazily on #pfas and #models (JAC PFAS, Fish Creek N, South Park NO3/NH3, Jackson Benzene MP4/GIF/posters); Spaces natively supports HTTP Range requests for video seeking.",
            "cache_control": "public, max-age=86400",
            "content_encoding": "identity (already compressed)",
        },
    }

    def record_file(rel_path: str, src_path: Path, category: str, load_stage: str) -> None:
        raw = src_path.read_bytes()
        raw_len = len(raw)
        gz_len = _gzip_size(raw, src_path.suffix)
        ctype = _guess_content_type(src_path)
        cc = _cache_control_for(rel_path, category)

        cat = cat_stats[category]
        cat["file_count"] += 1
        cat["raw_bytes"] += raw_len
        cat["gzip_bytes"] += gz_len

        file_records.append(
            {
                "path": rel_path,
                "category": category,
                "raw_bytes": raw_len,
                "gzip_bytes": gz_len,
                "load_stage": load_stage,
                "content_type": ctype,
                "cache_control": cc,
            }
        )

    # 1. Copy runtime frontend assets from static/
    for src in sorted(static_dir.rglob("*")):
        if not src.is_file():
            continue
        rel = src.relative_to(static_dir).as_posix()
        if rel.startswith(".") or "/." in rel or "__pycache__" in rel:
            continue

        if rel.startswith("vendor/"):
            category = "vendor_libs"
            load_stage = "on_demand_tab" if rel in ON_DEMAND_VENDOR_FILES else "initial_map"
        elif rel.startswith("media/"):
            # Includes jac_pfas_plume.* and jac_pfas_3way_compare.* when present.
            category = "social_media"
            load_stage = "on_demand_media"
        else:
            category = "app_shell"
            load_stage = "initial_map"

        _copy_file(src, out_dir / rel)
        record_file(rel, src, category, load_stage)

    # 2. Copy runtime data/ files recursively (preserving subdirectories like data/plumes/*.bin)
    excluded_report: list[dict[str, Any]] = []
    manifest_name = manifest_path.name if manifest_path else "deploy_manifest.json"
    for src in sorted(data_dir.rglob("*")):
        if not src.is_file():
            continue
        rel_name = src.relative_to(data_dir).as_posix()
        if any(part.startswith(".") for part in rel_name.split("/")):
            continue
        if rel_name in EXCLUDED_SERVER_ARTIFACTS:
            excluded_report.append(
                {
                    "path": f"data/{rel_name}",
                    "raw_bytes": src.stat().st_size,
                    "reason": EXCLUDED_SERVER_ARTIFACTS[rel_name],
                }
            )
            continue
        if rel_name == manifest_name:
            # Written after computing stats below
            continue
        if rel_name in LEGACY_GEOLOGY_FILES and not include_legacy_geology:
            excluded_report.append(
                {
                    "path": f"data/{rel_name}",
                    "raw_bytes": src.stat().st_size,
                    "reason": "Skipped optional legacy GeoJSON overlay (--skip-legacy-geology)",
                }
            )
            continue

        # Safety check: binary rasters/grids under data/ must be raw uncompressed bytes (never pre-gzipped)
        if src.suffix.lower() == ".bin":
            with src.open("rb") as fh:
                magic2 = fh.read(2)
            if magic2 == b"\x1f\x8b":
                raise ValueError(
                    f"Binary data file data/{rel_name} starts with gzip magic (\\x1f\\x8b); "
                    "data/*.bin assets must be raw uncompressed binary files."
                )

        rel = f"data/{rel_name}"
        category, load_stage = classify_data_file(rel_name)

        _copy_file(src, out_dir / rel)
        record_file(rel, src, category, load_stage)

    # 3. Unpack data/geology.mbtiles -> <out>/tiles/geology/{z}/{x}/{y}.pbf
    mbtiles_path = data_dir / "geology.mbtiles"
    tile_count, tile_bytes, tiles_recompressed, tiles_by_zoom = _unpack_mbtiles(
        mbtiles_path, out_dir / "tiles" / "geology"
    )
    cat_stats["mvt_tiles"]["file_count"] = tile_count
    cat_stats["mvt_tiles"]["raw_bytes"] = tile_bytes
    cat_stats["mvt_tiles"]["gzip_bytes"] = tile_bytes

    # 4. Compute totals & assemble manifest (then write both repo data/ and <out>/data/)
    stage_order = {
        "initial_map": 0,
        "on_demand_tab": 1,
        "on_demand_layer": 2,
        "on_demand_media": 3,
    }
    file_records.sort(key=lambda r: (stage_order.get(r["load_stage"], 9), -r["raw_bytes"], r["path"]))

    def build_manifest(self_raw_bytes: int, self_gz_bytes: int) -> dict[str, Any]:
        categories = [dict(cat_stats[cid]) for cid in (
            "app_shell",
            "vendor_libs",
            "core_data",
            "lazy_geology_data",
            "mvt_tiles",
            "social_media",
        )]
        files_with_self = list(file_records)
        if self_raw_bytes > 0:
            for c in categories:
                if c["id"] == "core_data":
                    c["file_count"] += 1
                    c["raw_bytes"] += self_raw_bytes
                    c["gzip_bytes"] += self_gz_bytes
            files_with_self.append(
                {
                    "path": f"data/{manifest_name}",
                    "category": "core_data",
                    "raw_bytes": self_raw_bytes,
                    "gzip_bytes": self_gz_bytes,
                    "load_stage": "on_demand_tab",
                    "content_type": "application/json",
                    "cache_control": "public, max-age=3600",
                }
            )
            files_with_self.sort(
                key=lambda r: (stage_order.get(r["load_stage"], 9), -r["raw_bytes"], r["path"])
            )

        total_files = sum(c["file_count"] for c in categories)
        total_raw = sum(c["raw_bytes"] for c in categories)
        total_gz = sum(c["gzip_bytes"] for c in categories)
        initial_raw = sum(f["raw_bytes"] for f in files_with_self if f["load_stage"] == "initial_map")
        initial_gz = sum(f["gzip_bytes"] for f in files_with_self if f["load_stage"] == "initial_map")
        frontend_raw = cat_stats["app_shell"]["raw_bytes"] + cat_stats["vendor_libs"]["raw_bytes"]
        frontend_gz = cat_stats["app_shell"]["gzip_bytes"] + cat_stats["vendor_libs"]["gzip_bytes"]
        core_cat = next(c for c in categories if c["id"] == "core_data")
        lazy_cat = next(c for c in categories if c["id"] == "lazy_geology_data")
        media_cat = next(c for c in categories if c["id"] == "social_media")

        return {
            "version": 1,
            "generated_at": _utc_now_iso(),
            "bundle_dir": str(out_dir),
            "target_url": "/water/",
            "spaces_region": "sfo3",
            "include_legacy_geology": include_legacy_geology,
            "totals": {
                "files": total_files,
                "non_tile_files": total_files - tile_count,
                "raw_bytes": total_raw,
                "gzip_transfer_bytes": total_gz,
                "initial_map_load_raw_bytes": initial_raw,
                "initial_map_load_gzip_bytes": initial_gz,
                "tile_count": tile_count,
                "tile_bytes": tile_bytes,
                "tiles_recompressed": tiles_recompressed,
                "tiles_by_zoom": tiles_by_zoom,
            },
            "breakdown": {
                "frontend": {
                    "files": cat_stats["app_shell"]["file_count"] + cat_stats["vendor_libs"]["file_count"],
                    "raw_bytes": frontend_raw,
                    "gzip_bytes": frontend_gz,
                },
                "core_data": {
                    "files": core_cat["file_count"],
                    "raw_bytes": core_cat["raw_bytes"],
                    "gzip_bytes": core_cat["gzip_bytes"],
                },
                "lazy_data": {
                    "files": lazy_cat["file_count"],
                    "raw_bytes": lazy_cat["raw_bytes"],
                    "gzip_bytes": lazy_cat["gzip_bytes"],
                },
                "media": {
                    "files": media_cat["file_count"],
                    "raw_bytes": media_cat["raw_bytes"],
                    "gzip_bytes": media_cat["gzip_bytes"],
                },
                "mvt_tiles": {
                    "files": tile_count,
                    "raw_bytes": tile_bytes,
                    "gzip_bytes": tile_bytes,
                },
            },
            "categories": categories,
            "files": files_with_self,
            "excluded_server_artifacts": excluded_report,
            "feature_matrix": _feature_matrix(static_dir),
        }

    # Two-pass serialize so deploy_manifest.json includes its own accurate size
    draft_bytes = json.dumps(build_manifest(0, 0), indent=2, ensure_ascii=False).encode("utf-8") + b"\n"
    final_manifest = build_manifest(len(draft_bytes), _gzip_size(draft_bytes, ".json"))
    final_bytes = json.dumps(final_manifest, indent=2, ensure_ascii=False).encode("utf-8") + b"\n"
    # Update self entry raw_bytes/gzip_bytes in one final stabilization pass
    final_manifest = build_manifest(len(final_bytes), _gzip_size(final_bytes, ".json"))
    final_bytes = json.dumps(final_manifest, indent=2, ensure_ascii=False).encode("utf-8") + b"\n"

    out_manifest = out_dir / "data" / manifest_name
    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    out_manifest.write_bytes(final_bytes)

    if manifest_path is not None:
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_bytes(final_bytes)

    return final_manifest


def _fmt_mb(num_bytes: int) -> str:
    return f"{num_bytes / (1024 * 1024):.2f} MiB"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Export powjh-water-map static bundle for DigitalOcean Spaces (S3)."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"Output directory for static Spaces bundle (default: {DEFAULT_OUT_DIR})",
    )
    parser.add_argument(
        "--write-manifest",
        type=Path,
        default=DEFAULT_MANIFEST_PATH,
        help=f"Path to write deploy_manifest.json (default: {DEFAULT_MANIFEST_PATH})",
    )
    parser.add_argument(
        "--include-legacy-geology",
        action="store_true",
        default=True,
        help="Include lazy legacy geology GeoJSON overlays in the Spaces bucket (default: True)",
    )
    parser.add_argument(
        "--skip-legacy-geology",
        action="store_true",
        default=False,
        help="Exclude optional legacy geology GeoJSON overlays for a leaner bucket",
    )
    args = parser.parse_args(argv)

    manifest_path = args.write_manifest
    if not manifest_path.is_absolute():
        manifest_path = (ROOT_DIR / manifest_path).resolve()

    include_legacy = not args.skip_legacy_geology
    manifest = export_static_bundle(
        root_dir=ROOT_DIR,
        out_dir=args.out,
        manifest_path=manifest_path,
        include_legacy_geology=include_legacy,
    )

    totals = manifest["totals"]
    print(f"Exported static Spaces bundle -> {manifest['bundle_dir']}")
    print(f"Manifest written              -> {manifest_path}")
    print(
        f"Totals: {totals['files']:,} files ({totals['non_tile_files']} runtime + "
        f"{totals['tile_count']:,} MVT tiles) | "
        f"Raw: {_fmt_mb(totals['raw_bytes'])} | "
        f"Initial #map load (gzip): {_fmt_mb(totals['initial_map_load_gzip_bytes'])}"
    )
    for cat in manifest["categories"]:
        print(
            f"  - {cat['id']:18s}: {cat['file_count']:5d} files | "
            f"raw {_fmt_mb(cat['raw_bytes']):>10s} | gz {_fmt_mb(cat['gzip_bytes']):>10s}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
