#!/usr/bin/env python3
"""Package a water visual, editorial narrative, and primary sources into a Water Brief Bundle.

Stdlib-only Python 3.12 CLI that produces a self-contained, portable bundle
directory containing:
  - ``brief.json`` (schema_version: 1) with metadata, media checksums, and sources
  - ``brief.md`` rendered Markdown with embedded relative media links and citations
  - ``media/`` copied visual assets (PNG, GIF, JPG, WebP, MP4, WebM)

Example:
    python3 scripts/build_water_brief.py \\
        --title "Depth-Resolved Groundwater Flow Vectors Across Jackson Hole" \\
        --summary "3D hydrogeologic flow paths show shallow vs. deep aquifer velocities across the valley floor." \\
        --body "Shallow alluvial flow responds rapidly to seasonal Snake River recharge..." \\
        --visual static/media/flow_vectors/flow_vectors.gif \\
        --alt "Animated depth-resolved groundwater flow vectors" \\
        --caption "Simulated shallow and deep flow vectors across the alluvial aquifer." \\
        --source "USGS NWIS Groundwater Data|Well water-level observations in Teton County, WY|https://waterdata.usgs.gov/wy/nwis/gw" \\
        --tag water --tag conservation \\
        --out-dir /tmp/water-brief-demo
"""

from __future__ import annotations

import argparse
import hashlib
import json
import mimetypes
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

SCHEMA_VERSION = 1
MAX_TITLE_LEN = 300
MAX_SUMMARY_LEN = 280
MAX_TAGS = 5
DEFAULT_JURISDICTION = "teton-county-wy"
DEFAULT_TAGS = ["water"]
DEFAULT_KIND = "water"

REPO_ROOT = Path(__file__).resolve().parent.parent
FLOW_VECTORS_MANIFEST = REPO_ROOT / "static" / "media" / "flow_vectors" / "manifest.json"

SUPPORTED_MEDIA_TYPES: dict[str, tuple[str, str]] = {
    ".gif": ("image/gif", "image"),
    ".png": ("image/png", "image"),
    ".jpg": ("image/jpeg", "image"),
    ".jpeg": ("image/jpeg", "image"),
    ".webp": ("image/webp", "image"),
    ".mp4": ("video/mp4", "video"),
    ".webm": ("video/webm", "video"),
}

PRESETS: dict[str, dict[str, Any]] = {
    "depth-vectors": {
        "manifest_path": FLOW_VECTORS_MANIFEST,
        "title": "Depth-Resolved Groundwater Flow Vectors Across Jackson Hole",
        "summary": (
            "Three-dimensional aquifer modeling maps how shallow and deep groundwater "
            "flow paths diverge across Teton County alluvial basins."
        ),
        "body_md": (
            "Three-dimensional groundwater flow modeling resolves how water moves "
            "through stacked alluvial and glacial deposits beneath Jackson Hole. "
            "Shallow flow paths respond directly to seasonal Snake River stage and "
            "irrigation recharge, while deeper horizons integrate basin-scale gradients.\n\n"
            "Inspecting depth-stratified velocity vectors helps explain why water-quality "
            "signals measured in shallow domestic wells can differ from deeper municipal "
            "supply completions."
        ),
        "tags": ["water"],
        "sources": [
            {
                "title": "USGS National Water Information System (Wyoming Groundwater)",
                "body": "Public well water-level and monitoring observations across Teton County, Wyoming.",
                "source_url": "https://waterdata.usgs.gov/wy/nwis/gw",
            },
            {
                "title": "Teton Conservation District Water Resources Program",
                "body": "Regional groundwater quality monitoring, aquifer characterization, and watershed data for Teton County.",
                "source_url": "https://www.tetonconservation.org/water-resources",
            },
        ],
    }
}


class BriefBuildError(ValueError):
    """Raised when CLI arguments, media files, or bundle fields fail validation."""


def slugify(text: str, max_len: int = 80) -> str:
    """Convert an arbitrary headline or identifier into a URL-safe ASCII slug."""
    s = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    s = re.sub(r"-{2,}", "-", s)
    if max_len > 0 and len(s) > max_len:
        s = s[:max_len].rstrip("-")
    return s or "water-brief"


def sha256_file(path: Path) -> str:
    """Compute the lowercase hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def detect_media_type(path: Path) -> tuple[str, str]:
    """Return ``(mime_type, kind)`` for a supported image or video file."""
    ext = path.suffix.lower()
    if ext in SUPPORTED_MEDIA_TYPES:
        return SUPPORTED_MEDIA_TYPES[ext]
    guessed, _ = mimetypes.guess_type(path.name)
    if guessed and guessed.startswith("image/"):
        return guessed, "image"
    if guessed and guessed.startswith("video/"):
        return guessed, "video"
    supported = ", ".join(sorted(SUPPORTED_MEDIA_TYPES))
    raise BriefBuildError(
        f"Unsupported visual file type {ext or '(none)'!r} for {path.name!r} "
        f"(supported: {supported})"
    )


def validate_http_url(url: str) -> str:
    """Validate that a source URL uses http:// or https:// with a host."""
    cleaned = url.strip()
    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise BriefBuildError(
            f"Source URL must be an absolute http(s) URL, got {url!r}"
        )
    return cleaned


def parse_source_arg(raw: str) -> dict[str, str | None]:
    """Parse ``Title|Body summary|https://source-url`` into a source dict."""
    parts = [p.strip() for p in raw.split("|")]
    if len(parts) < 2 or len(parts) > 3:
        raise BriefBuildError(
            f"Invalid --source format {raw!r}; expected 'Title|Body summary|https://source-url'"
        )
    title, body = parts[0], parts[1]
    url_raw = parts[2] if len(parts) == 3 else ""
    if not title:
        raise BriefBuildError(f"Source title must not be empty in {raw!r}")
    if len(title) > MAX_TITLE_LEN:
        raise BriefBuildError(
            f"Source title exceeds {MAX_TITLE_LEN} characters ({len(title)} chars)"
        )
    if not body:
        raise BriefBuildError(f"Source body summary must not be empty in {raw!r}")
    source_url = validate_http_url(url_raw) if url_raw else None
    return {"title": title, "body": body, "source_url": source_url}


def normalize_tags(raw_tags: list[str] | None) -> list[str]:
    """Normalize, deduplicate, and enforce the maximum tag count."""
    tags_in = raw_tags if raw_tags else list(DEFAULT_TAGS)
    out: list[str] = []
    seen: set[str] = set()
    for raw in tags_in:
        tag = raw.strip().lower()
        if not tag:
            continue
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", tag):
            raise BriefBuildError(f"Invalid tag slug {raw!r}")
        if tag not in seen:
            seen.add(tag)
            out.append(tag)
    if not out:
        out = list(DEFAULT_TAGS)
    if len(out) > MAX_TAGS:
        raise BriefBuildError(
            f"At most {MAX_TAGS} tags are allowed, got {len(out)}: {out}"
        )
    return out


def _resolve_manifest_path(raw_path: str, manifest_dir: Path) -> Path | None:
    """Resolve a media path from a manifest relative to manifest dir or repo root."""
    p = Path(raw_path)
    if p.is_absolute():
        return p if p.is_file() else None
    for base in (manifest_dir, REPO_ROOT / "static", REPO_ROOT):
        cand = base / p
        if cand.is_file():
            return cand
    return None


def load_preset_manifest(manifest_path: Path) -> dict[str, Any]:
    """Load optional visuals and metadata from a preset manifest JSON file."""
    if not manifest_path.is_file():
        return {"visuals": []}

    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BriefBuildError(f"Failed to read manifest {manifest_path}: {exc}") from exc

    if not isinstance(data, dict):
        raise BriefBuildError(f"Manifest {manifest_path} must contain a JSON object")

    manifest_dir = manifest_path.parent
    visuals: list[dict[str, str]] = []
    seen_paths: set[Path] = set()

    def _add_visual(raw_p: Any, alt: str = "", caption: str = "") -> None:
        if not isinstance(raw_p, str) or not raw_p.strip():
            return
        resolved = _resolve_manifest_path(raw_p.strip(), manifest_dir)
        if resolved is None:
            return
        canon = resolved.resolve()
        if canon in seen_paths:
            return
        if canon.suffix.lower() not in SUPPORTED_MEDIA_TYPES:
            return
        seen_paths.add(canon)
        visuals.append({"path": str(canon), "alt": alt.strip(), "caption": caption.strip()})

    for list_key in ("visuals", "media", "assets", "outputs", "files"):
        items = data.get(list_key)
        if isinstance(items, list):
            for item in items:
                if isinstance(item, str):
                    _add_visual(item)
                elif isinstance(item, dict):
                    raw_p = (
                        item.get("path")
                        or item.get("file")
                        or item.get("filename")
                        or item.get("rel_path")
                    )
                    _add_visual(
                        raw_p,
                        alt=str(item.get("alt") or ""),
                        caption=str(item.get("caption") or ""),
                    )

    comp = data.get("composite")
    if isinstance(comp, dict) and isinstance(comp.get("files"), dict):
        cfiles = comp["files"]
        depths_lbl = ", ".join(f"{int(d)} ft" for d in comp.get("depths_ft", []))
        alt_base = (
            f"Layered 3D groundwater flow vectors across Jackson Hole ({depths_lbl} below surface)"
            if depths_lbl
            else "Layered 3D groundwater flow vectors across Jackson Hole"
        )
        for ext_key in ("gif", "png", "mp4"):
            if cfiles.get(ext_key):
                _add_visual(cfiles[ext_key], alt=alt_base)

    for key in ("gif", "hero", "poster", "png", "mp4", "video", "image"):
        val = data.get(key)
        if isinstance(val, str):
            _add_visual(val)
        elif isinstance(val, dict):
            raw_p = val.get("path") or val.get("file") or val.get("filename")
            _add_visual(
                raw_p,
                alt=str(val.get("alt") or ""),
                caption=str(val.get("caption") or ""),
            )

    result: dict[str, Any] = {"visuals": visuals}
    for field in ("title", "summary", "body_md", "body", "jurisdiction"):
        if isinstance(data.get(field), str) and data[field].strip():
            result[field] = data[field].strip()
    if isinstance(data.get("tags"), list) and data["tags"]:
        result["tags"] = [str(t) for t in data["tags"]]
    if isinstance(data.get("sources"), list) and data["sources"]:
        result["sources"] = data["sources"]
    return result


def _sanitize_filename(name: str) -> str:
    """Keep a clean, portable filename with safe characters."""
    stem = Path(name).stem
    suffix = Path(name).suffix.lower()
    safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._-") or "visual"
    return f"{safe_stem}{suffix}"


def _unique_dest_filename(desired: str, used: set[str]) -> str:
    """Ensure copied media filenames never collide inside ``media/``."""
    if desired not in used:
        used.add(desired)
        return desired
    stem = Path(desired).stem
    suffix = Path(desired).suffix
    idx = 2
    while True:
        cand = f"{stem}_{idx}{suffix}"
        if cand not in used:
            used.add(cand)
            return cand
        idx += 1


def render_brief_markdown(brief: dict[str, Any]) -> str:
    """Render portable Markdown with embedded relative media and source citations."""
    lines: list[str] = [f"# {brief['title']}", ""]

    summary = (brief.get("summary") or "").strip()
    if summary:
        lines.extend([summary, ""])

    media_items: list[dict[str, Any]] = brief.get("media") or []
    images = [m for m in media_items if m.get("kind") == "image"]
    videos = [m for m in media_items if m.get("kind") == "video"]

    for img in images:
        alt = (img.get("alt") or brief["title"]).replace("\n", " ").strip()
        lines.append(f"![{alt}]({img['rel_path']})")
        caption = (img.get("caption") or "").strip()
        if caption:
            lines.append(f"*{caption}*")
        lines.append("")

    for vid in videos:
        label = "Watch HD MP4" if vid.get("mime_type") == "video/mp4" else f"Watch video ({vid['filename']})"
        caption = (vid.get("caption") or "").strip()
        if caption:
            lines.append(f"[{label}]({vid['rel_path']}) — {caption}")
        else:
            lines.append(f"[{label}]({vid['rel_path']})")
        lines.append("")

    body_md = (brief.get("body_md") or "").strip()
    if body_md:
        lines.extend([body_md, ""])

    lines.append("## Primary Sources")
    lines.append("")
    for src in brief.get("sources") or []:
        title = src["title"].strip()
        body = src["body"].strip()
        url = src.get("source_url")
        if url:
            lines.append(f"- **[{title}]({url})** — {body}")
        else:
            lines.append(f"- **{title}** — {body}")
    lines.append("")
    return "\n".join(lines)


def build_bundle(
    *,
    title: str,
    summary: str,
    body_md: str,
    visuals: list[dict[str, str]],
    sources: list[dict[str, str | None]],
    out_dir: Path,
    tags: list[str] | None = None,
    jurisdiction: str = DEFAULT_JURISDICTION,
    slug: str | None = None,
    created_at: str | None = None,
) -> dict[str, Any]:
    """Validate inputs, copy media assets, and write ``brief.json`` and ``brief.md``."""
    clean_title = title.strip()
    if not clean_title:
        raise BriefBuildError("Title is required and cannot be empty")
    if len(clean_title) > MAX_TITLE_LEN:
        raise BriefBuildError(
            f"Title must be at most {MAX_TITLE_LEN} characters (got {len(clean_title)})"
        )

    clean_summary = summary.strip()
    if len(clean_summary) > MAX_SUMMARY_LEN:
        raise BriefBuildError(
            f"Summary must be at most {MAX_SUMMARY_LEN} characters (got {len(clean_summary)})"
        )

    clean_body = body_md.strip()
    if not clean_body:
        raise BriefBuildError("Body narrative is required (--body or --body-file)")

    if not sources:
        raise BriefBuildError("At least one primary --source is required")

    validated_sources: list[dict[str, str | None]] = []
    for src in sources:
        s_title = str(src.get("title") or "").strip()
        s_body = str(src.get("body") or "").strip()
        s_url_raw = src.get("source_url")
        if not s_title or not s_body:
            raise BriefBuildError("Each source must have non-empty title and body")
        if len(s_title) > MAX_TITLE_LEN:
            raise BriefBuildError(
                f"Source title must be at most {MAX_TITLE_LEN} characters"
            )
        s_url = validate_http_url(str(s_url_raw)) if s_url_raw else None
        validated_sources.append(
            {"title": s_title, "body": s_body, "source_url": s_url}
        )

    clean_tags = normalize_tags(tags)
    clean_jurisdiction = (jurisdiction or DEFAULT_JURISDICTION).strip().lower()
    if not clean_jurisdiction:
        raise BriefBuildError("Jurisdiction must not be empty")

    clean_slug = slugify(slug) if slug else slugify(clean_title)
    timestamp = created_at or datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")

    # Validate all visuals before creating output directory.
    staged_visuals: list[tuple[Path, str, str, str, str]] = []
    for item in visuals:
        src_path = Path(item["path"])
        if not src_path.is_file():
            raise BriefBuildError(f"Visual file not found: {src_path}")
        mime_type, kind = detect_media_type(src_path)
        alt = (item.get("alt") or "").strip() or f"{clean_title} ({src_path.stem.replace('_', ' ')})"
        caption = (item.get("caption") or "").strip()
        staged_visuals.append((src_path, mime_type, kind, alt, caption))

    out_dir.mkdir(parents=True, exist_ok=True)
    media_dir = out_dir / "media"
    media_dir.mkdir(parents=True, exist_ok=True)

    used_names: set[str] = set()
    media_entries: list[dict[str, Any]] = []
    for src_path, mime_type, kind, alt, caption in staged_visuals:
        dest_name = _unique_dest_filename(_sanitize_filename(src_path.name), used_names)
        dest_path = media_dir / dest_name
        if src_path.resolve() != dest_path.resolve():
            shutil.copy2(src_path, dest_path)
        media_entries.append(
            {
                "filename": dest_name,
                "rel_path": f"media/{dest_name}",
                "mime_type": mime_type,
                "kind": kind,
                "bytes": dest_path.stat().st_size,
                "sha256": sha256_file(dest_path),
                "alt": alt,
                "caption": caption,
            }
        )

    brief: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "slug": clean_slug,
        "created_at": timestamp,
        "title": clean_title,
        "summary": clean_summary,
        "body_md": clean_body,
        "tags": clean_tags,
        "jurisdiction": clean_jurisdiction,
        "kind": DEFAULT_KIND,
        "media": media_entries,
        "sources": validated_sources,
    }

    (out_dir / "brief.json").write_text(
        json.dumps(brief, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (out_dir / "brief.md").write_text(
        render_brief_markdown(brief),
        encoding="utf-8",
    )
    return brief


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Build a portable Water Brief Bundle (brief.json, brief.md, media/)."
    )
    p.add_argument("--title", help="Brief headline (1..300 chars)")
    p.add_argument("--summary", help="Concise dek / summary (<= 280 chars)")
    body_group = p.add_mutually_exclusive_group()
    body_group.add_argument("--body", help="Markdown narrative body")
    body_group.add_argument("--body-file", type=Path, help="Path to Markdown file for narrative body")
    p.add_argument(
        "--visual",
        action="append",
        default=[],
        help="Path to visual asset (PNG/GIF/JPG/WebP/MP4/WebM); repeatable",
    )
    p.add_argument(
        "--alt",
        action="append",
        default=[],
        help="Alt text for corresponding --visual (repeatable, positional match)",
    )
    p.add_argument(
        "--caption",
        action="append",
        default=[],
        help="Caption for corresponding --visual (repeatable, positional match)",
    )
    p.add_argument(
        "--source",
        action="append",
        default=[],
        help="Primary source as 'Title|Body summary|https://source-url' (repeatable; >= 1 required)",
    )
    p.add_argument(
        "--tag",
        action="append",
        default=[],
        help="Topic tag slug (repeatable, max 5, default: water)",
    )
    p.add_argument(
        "--jurisdiction",
        default=DEFAULT_JURISDICTION,
        help=f"Jurisdiction slug (default: {DEFAULT_JURISDICTION})",
    )
    p.add_argument(
        "--preset",
        choices=sorted(PRESETS.keys()),
        help="Optional helper preset (e.g. depth-vectors auto-loads flow_vectors/manifest.json if present)",
    )
    p.add_argument(
        "--manifest",
        type=Path,
        help="Optional explicit manifest JSON path when using --preset",
    )
    p.add_argument("--slug", help="Custom URL slug (auto-slugified from title if omitted)")
    p.add_argument("--out-dir", type=Path, required=True, help="Output directory for the bundle")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        if len(args.alt) > len(args.visual):
            raise BriefBuildError(
                f"Got {len(args.alt)} --alt flag(s) for only {len(args.visual)} --visual flag(s)"
            )
        if len(args.caption) > len(args.visual):
            raise BriefBuildError(
                f"Got {len(args.caption)} --caption flag(s) for only {len(args.visual)} --visual flag(s)"
            )

        preset_data: dict[str, Any] = {}
        manifest_data: dict[str, Any] = {"visuals": []}
        if args.preset:
            preset_data = dict(PRESETS[args.preset])
            manifest_path = args.manifest or preset_data.get("manifest_path")
            if isinstance(manifest_path, Path):
                manifest_data = load_preset_manifest(manifest_path)

        title = args.title if args.title is not None else (
            manifest_data.get("title") or preset_data.get("title") or ""
        )
        summary = args.summary if args.summary is not None else (
            manifest_data.get("summary") or preset_data.get("summary") or ""
        )

        if args.body_file is not None:
            if not args.body_file.is_file():
                raise BriefBuildError(f"Body file not found: {args.body_file}")
            body_md = args.body_file.read_text(encoding="utf-8")
        elif args.body is not None:
            body_md = args.body
        else:
            body_md = (
                manifest_data.get("body_md")
                or manifest_data.get("body")
                or preset_data.get("body_md")
                or ""
            )

        visuals: list[dict[str, str]] = []
        if args.visual:
            for idx, v_path in enumerate(args.visual):
                visuals.append(
                    {
                        "path": v_path,
                        "alt": args.alt[idx] if idx < len(args.alt) else "",
                        "caption": args.caption[idx] if idx < len(args.caption) else "",
                    }
                )
        elif manifest_data.get("visuals"):
            visuals = list(manifest_data["visuals"])

        if args.source:
            sources = [parse_source_arg(raw) for raw in args.source]
        elif manifest_data.get("sources"):
            sources = list(manifest_data["sources"])
        elif preset_data.get("sources"):
            sources = list(preset_data["sources"])
        else:
            sources = []

        tags = (
            args.tag
            if args.tag
            else (manifest_data.get("tags") or preset_data.get("tags") or list(DEFAULT_TAGS))
        )

        brief = build_bundle(
            title=title,
            summary=summary,
            body_md=body_md,
            visuals=visuals,
            sources=sources,
            out_dir=args.out_dir,
            tags=tags,
            jurisdiction=args.jurisdiction,
            slug=args.slug,
        )
    except BriefBuildError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(
        f"Built Water Brief bundle '{brief['slug']}' -> {args.out_dir} "
        f"({len(brief['media'])} media file(s), {len(brief['sources'])} source(s))"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
