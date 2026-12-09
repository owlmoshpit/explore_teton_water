#!/usr/bin/env python3
"""Pure-Python Mapbox Vector Tile (MVT) v2.1 protobuf encoder and decoder.

Implements the official Mapbox Vector Tile Specification v2.1 using only
Python 3.12 stdlib (`struct`, `math`, `sys`, `argparse`) plus optional
Shapely geometry input helpers. Zero third-party protobuf dependencies.

Key MVT v2.1 invariants enforced:
- Layer version = 2, default extent = 4096
- Tile-pixel coordinates: x right [0..extent], y DOWN [0..extent]
- Polygon winding order in y-down tile coordinates:
  * Exterior rings: CLOCKWISE (positive signed shoelace area: sum(x1*y2 - x2*y1) > 0)
  * Interior hole rings: COUNTER-CLOCKWISE (negative signed shoelace area < 0)
- Degenerate rings (< 3 distinct integer vertices or zero area) are dropped
- Cursor (cx, cy) persists across all rings/parts of a feature and is NOT
  reset by ClosePath (MVT v2.1 §4.3.3.3).

Run self-test:
    python3 scripts/mvt_encoder.py --self-test
"""

from __future__ import annotations

import argparse
import math
import struct
import sys
from typing import Any, Iterable, Sequence

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MVT_VERSION = 2
EXTENT = 4096

# Web Mercator (EPSG:3857) constants
EARTH_RADIUS_M = 6378137.0
HALF_WORLD = math.pi * EARTH_RADIUS_M  # 20037508.342789244
WORLD_SIZE = 2.0 * HALF_WORLD
MAX_MERCATOR_LAT = 85.0511287798066

# Protobuf wire types
WIRE_VARINT = 0
WIRE_64BIT = 1
WIRE_LEN = 2
WIRE_32BIT = 5

# MVT GeomType enum
GEOM_UNKNOWN = 0
GEOM_POINT = 1
GEOM_LINESTRING = 2
GEOM_POLYGON = 3

# MVT command IDs
CMD_MOVE_TO = 1
CMD_LINE_TO = 2
CMD_CLOSE_PATH = 7
CLOSE_PATH_CMD = (1 << 3) | CMD_CLOSE_PATH  # 15


# ---------------------------------------------------------------------------
# Coordinate & Tile Math (WGS84 <-> EPSG:3857 <-> XYZ / TMS tiles)
# ---------------------------------------------------------------------------


def lonlat_to_mercator(lon: float, lat: float) -> tuple[float, float]:
    """Convert WGS84 (lon, lat) degrees to EPSG:3857 Web Mercator (x, y) meters."""
    lat_c = max(-MAX_MERCATOR_LAT, min(MAX_MERCATOR_LAT, lat))
    x = EARTH_RADIUS_M * math.radians(lon)
    y = EARTH_RADIUS_M * math.log(math.tan(math.pi / 4.0 + math.radians(lat_c) / 2.0))
    return x, y


def mercator_to_lonlat(mx: float, my: float) -> tuple[float, float]:
    """Convert EPSG:3857 Web Mercator (x, y) meters to WGS84 (lon, lat) degrees."""
    lon = math.degrees(mx / EARTH_RADIUS_M)
    lat = math.degrees(2.0 * math.atan(math.exp(my / EARTH_RADIUS_M)) - math.pi / 2.0)
    return lon, lat


def lonlat_to_tile(lon: float, lat: float, z: int) -> tuple[int, int]:
    """Convert WGS84 (lon, lat) to XYZ tile indices (x, y) at zoom z (y=0 north)."""
    n = 1 << z
    x = int((lon + 180.0) / 360.0 * n)
    lat_c = max(-MAX_MERCATOR_LAT, min(MAX_MERCATOR_LAT, lat))
    lat_r = math.radians(lat_c)
    y = int((1.0 - math.asinh(math.tan(lat_r)) / math.pi) / 2.0 * n)
    x = max(0, min(n - 1, x))
    y = max(0, min(n - 1, y))
    return x, y


def xyz_to_tms_y(z: int, xyz_y: int) -> int:
    """Convert XYZ tile row (y=0 north) to MBTiles TMS tile_row (y=0 south)."""
    return ((1 << z) - 1) - xyz_y


def tile_bounds_mercator(z: int, x: int, y: int) -> tuple[float, float, float, float]:
    """Return (min_x, min_y, max_x, max_y) in EPSG:3857 meters for XYZ tile (z, x, y)."""
    tile_span = WORLD_SIZE / (1 << z)
    min_x = -HALF_WORLD + x * tile_span
    max_x = min_x + tile_span
    max_y = HALF_WORLD - y * tile_span
    min_y = max_y - tile_span
    return min_x, min_y, max_x, max_y


# ---------------------------------------------------------------------------
# Protobuf Wire Primitives
# ---------------------------------------------------------------------------


def encode_varint(value: int) -> bytes:
    """Encode an integer as unsigned protobuf base-128 varint.

    Negative values are encoded as two's-complement 64-bit integers per the
    protobuf int64 specification.
    """
    if value < 0:
        value &= 0xFFFFFFFFFFFFFFFF
    if value < 0x80:
        return bytes((value,))
    out = bytearray()
    while value >= 0x80:
        out.append((value & 0x7F) | 0x80)
        value >>= 7
    out.append(value)
    return bytes(out)


def decode_varint(buf: bytes | memoryview, pos: int) -> tuple[int, int]:
    """Decode an unsigned protobuf varint starting at `pos`. Returns (value, new_pos)."""
    result = 0
    shift = 0
    n = len(buf)
    while pos < n:
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not (b & 0x80):
            return result, pos
        shift += 7
        if shift > 70:
            raise ValueError("Malformed protobuf varint (>10 bytes)")
    raise ValueError("Truncated protobuf varint")


def zigzag_encode_32(n: int) -> int:
    """ZigZag encode a signed 32-bit integer (MVT geometry parameter integer)."""
    return ((n << 1) ^ (n >> 31)) & 0xFFFFFFFF


def zigzag_decode_32(z: int) -> int:
    """ZigZag decode a 32-bit unsigned integer to signed int."""
    return (z >> 1) ^ -(z & 1)


def zigzag_encode_64(n: int) -> int:
    """ZigZag encode a signed 64-bit integer (protobuf sint64)."""
    return ((n << 1) ^ (n >> 63)) & 0xFFFFFFFFFFFFFFFF


def zigzag_decode_64(z: int) -> int:
    """ZigZag decode a 64-bit unsigned integer to signed int."""
    return (z >> 1) ^ -(z & 1)


def encode_tag(field_number: int, wire_type: int) -> bytes:
    """Encode a protobuf field key tag."""
    return encode_varint((field_number << 3) | wire_type)


def encode_len_delimited(field_number: int, payload: bytes) -> bytes:
    """Encode a length-delimited field (string, bytes, submessage, packed repeated)."""
    return encode_tag(field_number, WIRE_LEN) + encode_varint(len(payload)) + payload


def encode_packed_uint32(field_number: int, values: Sequence[int]) -> bytes:
    """Encode a packed repeated uint32 field."""
    if not values:
        return b""
    buf = bytearray()
    for v in values:
        if v < 0:
            v &= 0xFFFFFFFF
        if v < 0x80:
            buf.append(v)
        else:
            while v >= 0x80:
                buf.append((v & 0x7F) | 0x80)
                v >>= 7
            buf.append(v)
    return encode_len_delimited(field_number, bytes(buf))


def encode_value(val: Any) -> bytes:
    """Encode a Tile.Value message (without outer Layer.values length prefix).

    Fields:
      1: string_value (string, wire 2)
      2: float_value  (float, wire 5)
      3: double_value (double, wire 1)
      4: int_value    (int64, wire 0)
      5: uint_value   (uint64, wire 0)
      6: sint_value   (sint64, wire 0)
      7: bool_value   (bool, wire 0)
    """
    if isinstance(val, bool):
        return encode_tag(7, WIRE_VARINT) + (b"\x01" if val else b"\x00")
    if isinstance(val, int):
        if val >= 0:
            return encode_tag(4, WIRE_VARINT) + encode_varint(val)
        return encode_tag(6, WIRE_VARINT) + encode_varint(zigzag_encode_64(val))
    if isinstance(val, float):
        return encode_tag(3, WIRE_64BIT) + struct.pack("<d", val)
    if isinstance(val, str):
        raw = val.encode("utf-8")
        return encode_len_delimited(1, raw)
    # Fallback: stringify unknown scalar types
    raw = str(val).encode("utf-8")
    return encode_len_delimited(1, raw)


def _value_dedup_key(val: Any) -> tuple[str, Any] | None:
    """Return a type-safe deduplication key for a property value (None to skip)."""
    if val is None:
        return None
    if isinstance(val, bool):
        return ("bool", val)
    if isinstance(val, int):
        return ("int", val)
    if isinstance(val, float):
        if not math.isfinite(val):
            return None
        return ("float", val)
    if isinstance(val, str):
        return ("str", val)
    return ("str", str(val))


# ---------------------------------------------------------------------------
# MVT v2.1 Geometry Command Stream Encoding
# ---------------------------------------------------------------------------


def command_int(cmd_id: int, count: int) -> int:
    """Build an MVT CommandInteger = (cmd_id & 0x7) | (count << 3)."""
    return (cmd_id & 0x7) | (count << 3)


def signed_area2(ring: Sequence[tuple[int, int]]) -> int:
    """Return 2x the signed shoelace area of a closed tile-pixel ring.

    Formula: sum_{i=0..n-1} (x_i * y_{i+1} - x_{i+1} * y_i).

    In y-down MVT tile coordinates (x right, y down):
      - Positive (> 0): CLOCKWISE on screen -> EXTERIOR ring (MVT v2.1 §4.3.4.4)
      - Negative (< 0): COUNTER-CLOCKWISE on screen -> INTERIOR hole ring
      - Zero (== 0): Degenerate ring (must be dropped)
    """
    n = len(ring)
    if n < 3:
        return 0
    total = 0
    x_prev, y_prev = ring[-1]
    for x_curr, y_curr in ring:
        total += x_prev * y_curr - x_curr * y_prev
        x_prev, y_prev = x_curr, y_curr
    return total


def clean_ring(coords: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    """Clean an integer tile-pixel ring: drop closing duplicate, consecutive dupes, and 0-width spikes."""
    if not coords:
        return []
    # Deduplicate consecutive vertices
    pts: list[tuple[int, int]] = []
    prev = None
    for pt in coords:
        if pt != prev:
            pts.append(pt)
            prev = pt
    # Drop closing vertex if identical to start
    if len(pts) > 1 and pts[-1] == pts[0]:
        pts.pop()
    if len(pts) < 3:
        return []
    # Remove immediate zero-width spikes (A -> B -> A) iteratively
    changed = True
    while changed and len(pts) >= 3:
        changed = False
        n = len(pts)
        cleaned: list[tuple[int, int]] = []
        i = 0
        while i < n:
            prev_pt = cleaned[-1] if cleaned else pts[-1]
            next_pt = pts[(i + 1) % n]
            if pts[i] == prev_pt:
                changed = True
                i += 1
                continue
            if prev_pt == next_pt:
                # Spike at pts[i]
                changed = True
                i += 1
                continue
            cleaned.append(pts[i])
            i += 1
        # Check wrap-around consecutive duplicate
        while len(cleaned) > 1 and cleaned[-1] == cleaned[0]:
            cleaned.pop()
            changed = True
        pts = cleaned
    return pts if len(pts) >= 3 else []


def encode_points(points: Sequence[tuple[int, int]]) -> list[int]:
    """Encode a Point or MultiPoint as an MVT v2.1 geometry command stream."""
    n = len(points)
    if n == 0:
        return []
    out = [command_int(CMD_MOVE_TO, n)]
    cx = 0
    cy = 0
    for x, y in points:
        out.append(zigzag_encode_32(x - cx))
        out.append(zigzag_encode_32(y - cy))
        cx = x
        cy = y
    return out


def encode_linestrings(lines: Sequence[Sequence[tuple[int, int]]]) -> list[int]:
    """Encode a LineString or MultiLineString as an MVT v2.1 geometry command stream."""
    out: list[int] = []
    cx = 0
    cy = 0
    for raw_line in lines:
        # Collapse consecutive duplicate vertices
        pts: list[tuple[int, int]] = []
        prev = None
        for pt in raw_line:
            if pt != prev:
                pts.append(pt)
                prev = pt
        if len(pts) < 2:
            continue
        x0, y0 = pts[0]
        out.append(command_int(CMD_MOVE_TO, 1))
        out.append(zigzag_encode_32(x0 - cx))
        out.append(zigzag_encode_32(y0 - cy))
        cx, cy = x0, y0
        out.append(command_int(CMD_LINE_TO, len(pts) - 1))
        for x, y in pts[1:]:
            out.append(zigzag_encode_32(x - cx))
            out.append(zigzag_encode_32(y - cy))
            cx, cy = x, y
    return out


def encode_polygons(
    polygons: Sequence[tuple[Sequence[tuple[int, int]], Sequence[Sequence[tuple[int, int]]]]]
) -> list[int]:
    """Encode a Polygon or MultiPolygon as an MVT v2.1 geometry command stream.

    Each element of `polygons` is `(exterior_ring, [hole_ring_1, ...])` in
    integer y-down tile-pixel coordinates.

    Enforces MVT v2.1 §4.3.4.4 winding order:
      - Exterior ring: CW in y-down (`signed_area2 > 0`)
      - Interior hole rings: CCW in y-down (`signed_area2 < 0`)
    Drops degenerate rings (< 3 vertices or zero area) and keeps cursor `(cx, cy)`
    persistent across rings without resetting on ClosePath.
    """
    out: list[int] = []
    cx = 0
    cy = 0

    def _emit_ring(ring: list[tuple[int, int]]) -> None:
        nonlocal cx, cy
        x0, y0 = ring[0]
        out.append(command_int(CMD_MOVE_TO, 1))
        out.append(zigzag_encode_32(x0 - cx))
        out.append(zigzag_encode_32(y0 - cy))
        cx, cy = x0, y0
        out.append(command_int(CMD_LINE_TO, len(ring) - 1))
        for x, y in ring[1:]:
            out.append(zigzag_encode_32(x - cx))
            out.append(zigzag_encode_32(y - cy))
            cx, cy = x, y
        out.append(CLOSE_PATH_CMD)
        # NOTE: Per MVT v2.1 §4.3.3.3, ClosePath does NOT modify cursor (cx, cy).

    for ext_raw, holes_raw in polygons:
        ext = clean_ring(ext_raw)
        if not ext:
            continue
        area2 = signed_area2(ext)
        if area2 == 0:
            continue
        if area2 < 0:
            ext.reverse()
        _emit_ring(ext)

        for hole_raw in holes_raw:
            hole = clean_ring(hole_raw)
            if not hole:
                continue
            h_area2 = signed_area2(hole)
            if h_area2 == 0:
                continue
            if h_area2 > 0:
                hole.reverse()
            _emit_ring(hole)

    return out


# ---------------------------------------------------------------------------
# Shapely -> Tile-Pixel MVT Geometry Helper
# ---------------------------------------------------------------------------


def _quantize_ring(
    coords: Iterable[tuple[float, ...]],
    min_x: float,
    max_y: float,
    scale: float,
) -> list[tuple[int, int]]:
    return [(round((c[0] - min_x) * scale), round((max_y - c[1]) * scale)) for c in coords]


def encode_shapely_geometry(
    geom: Any,
    tile_bounds: tuple[float, float, float, float],
    extent: int = EXTENT,
) -> tuple[int, list[int]] | None:
    """Quantize and encode a Shapely geometry (in EPSG:3857) for a tile.

    Args:
        geom: Shapely Point, MultiPoint, LineString, MultiLineString,
              Polygon, MultiPolygon, or GeometryCollection.
        tile_bounds: (min_x, min_y, max_x, max_y) in EPSG:3857 meters.
        extent: Tile coordinate extent (default 4096).

    Returns:
        (geom_type, command_stream) or None if geometry is empty/degenerate.
    """
    if geom is None or geom.is_empty:
        return None
    min_x, _min_y, max_x, max_y = tile_bounds
    tile_span = max_x - min_x
    if tile_span <= 0:
        return None
    scale = extent / tile_span

    gtype = geom.geom_type

    if gtype == "Point":
        pt = (round((geom.x - min_x) * scale), round((max_y - geom.y) * scale))
        return GEOM_POINT, encode_points([pt])

    if gtype == "MultiPoint":
        pts = [
            (round((p.x - min_x) * scale), round((max_y - p.y) * scale))
            for p in geom.geoms
            if not p.is_empty
        ]
        cmds = encode_points(pts)
        return (GEOM_POINT, cmds) if cmds else None

    if gtype == "LineString":
        line = _quantize_ring(geom.coords, min_x, max_y, scale)
        cmds = encode_linestrings([line])
        return (GEOM_LINESTRING, cmds) if cmds else None

    if gtype == "MultiLineString":
        lines = [_quantize_ring(ls.coords, min_x, max_y, scale) for ls in geom.geoms if not ls.is_empty]
        cmds = encode_linestrings(lines)
        return (GEOM_LINESTRING, cmds) if cmds else None

    if gtype == "Polygon":
        ext = _quantize_ring(geom.exterior.coords, min_x, max_y, scale)
        holes = [_quantize_ring(r.coords, min_x, max_y, scale) for r in geom.interiors]
        cmds = encode_polygons([(ext, holes)])
        return (GEOM_POLYGON, cmds) if cmds else None

    if gtype == "MultiPolygon":
        polys = []
        for p in geom.geoms:
            if p.is_empty:
                continue
            ext = _quantize_ring(p.exterior.coords, min_x, max_y, scale)
            holes = [_quantize_ring(r.coords, min_x, max_y, scale) for r in p.interiors]
            polys.append((ext, holes))
        cmds = encode_polygons(polys)
        return (GEOM_POLYGON, cmds) if cmds else None

    if gtype == "GeometryCollection":
        # Prefer highest-dimensional non-empty geometry type (Polygon > LineString > Point)
        polys = []
        lines = []
        pts = []
        for sub in geom.geoms:
            if sub.is_empty:
                continue
            st = sub.geom_type
            if st == "Polygon":
                polys.append(
                    (
                        _quantize_ring(sub.exterior.coords, min_x, max_y, scale),
                        [_quantize_ring(r.coords, min_x, max_y, scale) for r in sub.interiors],
                    )
                )
            elif st == "MultiPolygon":
                for p in sub.geoms:
                    if not p.is_empty:
                        polys.append(
                            (
                                _quantize_ring(p.exterior.coords, min_x, max_y, scale),
                                [_quantize_ring(r.coords, min_x, max_y, scale) for r in p.interiors],
                            )
                        )
            elif st == "LineString":
                lines.append(_quantize_ring(sub.coords, min_x, max_y, scale))
            elif st == "MultiLineString":
                for ls in sub.geoms:
                    if not ls.is_empty:
                        lines.append(_quantize_ring(ls.coords, min_x, max_y, scale))
            elif st == "Point":
                pts.append((round((sub.x - min_x) * scale), round((max_y - sub.y) * scale)))
            elif st == "MultiPoint":
                for p in sub.geoms:
                    if not p.is_empty:
                        pts.append((round((p.x - min_x) * scale), round((max_y - p.y) * scale)))
        if polys:
            cmds = encode_polygons(polys)
            return (GEOM_POLYGON, cmds) if cmds else None
        if lines:
            cmds = encode_linestrings(lines)
            return (GEOM_LINESTRING, cmds) if cmds else None
        if pts:
            cmds = encode_points(pts)
            return (GEOM_POINT, cmds) if cmds else None
        return None

    return None


# ---------------------------------------------------------------------------
# Layer & Tile Protobuf Serialization
# ---------------------------------------------------------------------------


def encode_layer(
    name: str,
    features: Iterable[dict[str, Any]],
    *,
    tile_bounds: tuple[float, float, float, float] | None = None,
    extent: int = EXTENT,
) -> bytes:
    """Serialize a single MVT v2.1 Layer message (without outer Tile.layers wrapper).

    Each feature dict may provide:
      - `geom_type` (int: 1/2/3) + `geometry` (list[int] command stream), OR
      - `shapely` (Shapely geometry in EPSG:3857, requires `tile_bounds`)
      - `properties`: dict[str, Any] (optional)
      - `id`: int (optional positive uint64)
    Returns b"" if no non-empty features were encoded.
    """
    keys: list[str] = []
    key_index: dict[str, int] = {}
    values: list[bytes] = []
    val_index: dict[tuple[str, Any], int] = {}
    encoded_features: list[bytes] = []

    for feat in features:
        if "geometry" in feat and "geom_type" in feat:
            gtype = feat["geom_type"]
            cmds = feat["geometry"]
            if not cmds:
                continue
        elif "shapely" in feat:
            if tile_bounds is None:
                raise ValueError("tile_bounds is required when encoding shapely geometries")
            res = encode_shapely_geometry(feat["shapely"], tile_bounds, extent=extent)
            if res is None:
                continue
            gtype, cmds = res
        else:
            continue

        # Build packed tags
        tags: list[int] = []
        props = feat.get("properties")
        if props:
            for k, v in props.items():
                vkey = _value_dedup_key(v)
                if vkey is None:
                    continue
                k_idx = key_index.get(k)
                if k_idx is None:
                    k_idx = len(keys)
                    keys.append(k)
                    key_index[k] = k_idx
                v_idx = val_index.get(vkey)
                if v_idx is None:
                    v_idx = len(values)
                    values.append(encode_value(v))
                    val_index[vkey] = v_idx
                tags.append(k_idx)
                tags.append(v_idx)

        fbuf = bytearray()
        fid = feat.get("id")
        if fid is not None and fid > 0:
            fbuf += encode_tag(1, WIRE_VARINT)
            fbuf += encode_varint(int(fid))
        if tags:
            fbuf += encode_packed_uint32(2, tags)
        fbuf += encode_tag(3, WIRE_VARINT)
        fbuf += encode_varint(gtype)
        fbuf += encode_packed_uint32(4, cmds)
        encoded_features.append(bytes(fbuf))

    if not encoded_features:
        return b""

    lbuf = bytearray()
    # Field 15: version = 2
    lbuf += encode_tag(15, WIRE_VARINT)
    lbuf += encode_varint(MVT_VERSION)
    # Field 1: name
    lbuf += encode_len_delimited(1, name.encode("utf-8"))
    # Field 2: repeated features
    for fb in encoded_features:
        lbuf += encode_len_delimited(2, fb)
    # Field 3: repeated keys
    for k in keys:
        lbuf += encode_len_delimited(3, k.encode("utf-8"))
    # Field 4: repeated values
    for vb in values:
        lbuf += encode_len_delimited(4, vb)
    # Field 5: extent
    lbuf += encode_tag(5, WIRE_VARINT)
    lbuf += encode_varint(extent)
    return bytes(lbuf)


def encode_tile(
    layers: dict[str, Iterable[dict[str, Any]]],
    *,
    tile_bounds: tuple[float, float, float, float] | None = None,
    extent: int = EXTENT,
) -> bytes:
    """Serialize a complete MVT v2.1 Tile message containing one or more named layers."""
    tbuf = bytearray()
    for layer_name, feats in layers.items():
        layer_bytes = encode_layer(
            layer_name,
            feats,
            tile_bounds=tile_bounds,
            extent=extent,
        )
        if layer_bytes:
            tbuf += encode_len_delimited(3, layer_bytes)
    return bytes(tbuf)


# ---------------------------------------------------------------------------
# Pure-Python MVT v2.1 Decoder (for verification & self-tests)
# ---------------------------------------------------------------------------


def _read_fields(buf: bytes | memoryview) -> list[tuple[int, int, Any]]:
    """Parse raw protobuf fields into [(field_number, wire_type, value), ...]."""
    fields: list[tuple[int, int, Any]] = []
    pos = 0
    end = len(buf)
    while pos < end:
        key, pos = decode_varint(buf, pos)
        field_num = key >> 3
        wire_type = key & 0x7
        if wire_type == WIRE_VARINT:
            val, pos = decode_varint(buf, pos)
            fields.append((field_num, wire_type, val))
        elif wire_type == WIRE_64BIT:
            if pos + 8 > end:
                raise ValueError("Truncated 64-bit field")
            val = bytes(buf[pos : pos + 8])
            pos += 8
            fields.append((field_num, wire_type, val))
        elif wire_type == WIRE_LEN:
            length, pos = decode_varint(buf, pos)
            if pos + length > end:
                raise ValueError("Truncated length-delimited field")
            val = bytes(buf[pos : pos + length])
            pos += length
            fields.append((field_num, wire_type, val))
        elif wire_type == WIRE_32BIT:
            if pos + 4 > end:
                raise ValueError("Truncated 32-bit field")
            val = bytes(buf[pos : pos + 4])
            pos += 4
            fields.append((field_num, wire_type, val))
        else:
            raise ValueError(f"Unsupported protobuf wire type: {wire_type}")
    return fields


def _decode_packed_uint32(payload: bytes) -> list[int]:
    out: list[int] = []
    pos = 0
    end = len(payload)
    while pos < end:
        v, pos = decode_varint(payload, pos)
        out.append(v)
    return out


def _decode_value(payload: bytes) -> Any:
    for fnum, wtype, val in _read_fields(payload):
        if fnum == 1 and wtype == WIRE_LEN:
            return val.decode("utf-8")
        if fnum == 2 and wtype == WIRE_32BIT:
            return struct.unpack("<f", val)[0]
        if fnum == 3 and wtype == WIRE_64BIT:
            return struct.unpack("<d", val)[0]
        if fnum == 4 and wtype == WIRE_VARINT:
            return val - (1 << 64) if val >= (1 << 63) else val
        if fnum == 5 and wtype == WIRE_VARINT:
            return val
        if fnum == 6 and wtype == WIRE_VARINT:
            return zigzag_decode_64(val)
        if fnum == 7 and wtype == WIRE_VARINT:
            return bool(val)
    return None


def decode_geometry(geom_type: int, cmds: Sequence[int]) -> list[Any]:
    """Decode an MVT v2.1 command stream into absolute integer tile-pixel coordinates.

    Returns:
      - POINT: [(x, y), ...]
      - LINESTRING: [[(x, y), ...], ...]
      - POLYGON: list of rings [[(x, y), ...], ...] (each ring without repeated closing pt)
    """
    cx = 0
    cy = 0
    i = 0
    n = len(cmds)

    if geom_type == GEOM_POINT:
        pts: list[tuple[int, int]] = []
        while i < n:
            cmd = cmds[i]
            i += 1
            cid = cmd & 0x7
            cnt = cmd >> 3
            if cid != CMD_MOVE_TO:
                raise ValueError(f"Unexpected command {cid} in POINT geometry")
            for _ in range(cnt):
                dx = zigzag_decode_32(cmds[i])
                dy = zigzag_decode_32(cmds[i + 1])
                i += 2
                cx += dx
                cy += dy
                pts.append((cx, cy))
        return pts

    if geom_type == GEOM_LINESTRING:
        lines: list[list[tuple[int, int]]] = []
        current: list[tuple[int, int]] = []
        while i < n:
            cmd = cmds[i]
            i += 1
            cid = cmd & 0x7
            cnt = cmd >> 3
            if cid == CMD_MOVE_TO:
                if cnt != 1:
                    raise ValueError(f"LINESTRING MoveTo count must be 1, got {cnt}")
                if current:
                    lines.append(current)
                dx = zigzag_decode_32(cmds[i])
                dy = zigzag_decode_32(cmds[i + 1])
                i += 2
                cx += dx
                cy += dy
                current = [(cx, cy)]
            elif cid == CMD_LINE_TO:
                for _ in range(cnt):
                    dx = zigzag_decode_32(cmds[i])
                    dy = zigzag_decode_32(cmds[i + 1])
                    i += 2
                    cx += dx
                    cy += dy
                    current.append((cx, cy))
            else:
                raise ValueError(f"Unexpected command {cid} in LINESTRING geometry")
        if current:
            lines.append(current)
        return lines

    if geom_type == GEOM_POLYGON:
        rings: list[list[tuple[int, int]]] = []
        current = []
        while i < n:
            cmd = cmds[i]
            i += 1
            cid = cmd & 0x7
            cnt = cmd >> 3
            if cid == CMD_MOVE_TO:
                if cnt != 1:
                    raise ValueError(f"POLYGON MoveTo count must be 1, got {cnt}")
                dx = zigzag_decode_32(cmds[i])
                dy = zigzag_decode_32(cmds[i + 1])
                i += 2
                cx += dx
                cy += dy
                current = [(cx, cy)]
            elif cid == CMD_LINE_TO:
                for _ in range(cnt):
                    dx = zigzag_decode_32(cmds[i])
                    dy = zigzag_decode_32(cmds[i + 1])
                    i += 2
                    cx += dx
                    cy += dy
                    current.append((cx, cy))
            elif cid == CMD_CLOSE_PATH:
                if cnt != 1:
                    raise ValueError(f"POLYGON ClosePath count must be 1, got {cnt}")
                rings.append(current)
                current = []
            else:
                raise ValueError(f"Unexpected command {cid} in POLYGON geometry")
        if current:
            raise ValueError("Unclosed POLYGON ring (missing ClosePath)")
        return rings

    raise ValueError(f"Unknown geom_type {geom_type}")


def classify_polygon_rings(rings: Sequence[Sequence[tuple[int, int]]]) -> list[tuple[list[tuple[int, int]], list[list[tuple[int, int]]]]]:
    """Classify decoded MVT v2.1 polygon rings into [(exterior, [holes...]), ...].

    Per MVT v2.1 §4.3.4.4, exterior rings have positive signed_area2 (> 0, CW in y-down)
    and immediately following interior holes have negative signed_area2 (< 0, CCW in y-down).
    """
    polygons: list[tuple[list[tuple[int, int]], list[list[tuple[int, int]]]]] = []
    for ring in rings:
        area2 = signed_area2(ring)
        if area2 > 0:
            polygons.append((list(ring), []))
        elif area2 < 0:
            if not polygons:
                raise ValueError("Interior hole ring encountered before any exterior ring")
            polygons[-1][1].append(list(ring))
        else:
            raise ValueError("Zero-area degenerate ring found in encoded polygon")
    return polygons


def decode_tile(data: bytes) -> dict[str, dict[str, Any]]:
    """Decode a serialized MVT v2.1 Tile into a dictionary keyed by layer name."""
    layers: dict[str, dict[str, Any]] = {}
    for fnum, wtype, payload in _read_fields(data):
        if fnum != 3 or wtype != WIRE_LEN:
            continue
        version = 1
        name = ""
        extent = 4096
        keys: list[str] = []
        values: list[Any] = []
        raw_features: list[bytes] = []
        for lf, lw, lval in _read_fields(payload):
            if lf == 15 and lw == WIRE_VARINT:
                version = lval
            elif lf == 1 and lw == WIRE_LEN:
                name = lval.decode("utf-8")
            elif lf == 2 and lw == WIRE_LEN:
                raw_features.append(lval)
            elif lf == 3 and lw == WIRE_LEN:
                keys.append(lval.decode("utf-8"))
            elif lf == 4 and lw == WIRE_LEN:
                values.append(_decode_value(lval))
            elif lf == 5 and lw == WIRE_VARINT:
                extent = lval

        decoded_features = []
        for fbytes in raw_features:
            fid = 0
            tags: list[int] = []
            gtype = GEOM_UNKNOWN
            geom_cmds: list[int] = []
            for ff, fw, fval in _read_fields(fbytes):
                if ff == 1 and fw == WIRE_VARINT:
                    fid = fval
                elif ff == 2 and fw == WIRE_LEN:
                    tags.extend(_decode_packed_uint32(fval))
                elif ff == 2 and fw == WIRE_VARINT:
                    tags.append(fval)
                elif ff == 3 and fw == WIRE_VARINT:
                    gtype = fval
                elif ff == 4 and fw == WIRE_LEN:
                    geom_cmds.extend(_decode_packed_uint32(fval))
                elif ff == 4 and fw == WIRE_VARINT:
                    geom_cmds.append(fval)
            if len(tags) % 2 != 0:
                raise ValueError("Odd number of feature tag indices")
            props = {keys[tags[i]]: values[tags[i + 1]] for i in range(0, len(tags), 2)}
            decoded_geom = decode_geometry(gtype, geom_cmds)
            decoded_features.append(
                {
                    "id": fid,
                    "type": gtype,
                    "properties": props,
                    "geometry": decoded_geom,
                    "raw_geometry": geom_cmds,
                }
            )
        layers[name] = {
            "version": version,
            "extent": extent,
            "keys": keys,
            "values": values,
            "features": decoded_features,
        }
    return layers


# ---------------------------------------------------------------------------
# Self-Test Suite
# ---------------------------------------------------------------------------


def run_self_test() -> None:
    """Verify protobuf wire encoding, MVT v2.1 spec vectors, winding order, and round-trip."""
    # 1. Varint & ZigZag round-trip
    for n in [0, 1, -1, 2, -2, 127, -128, 4096, -4096, 1000000, -1000000, 2**31 - 1, -(2**31)]:
        z = zigzag_encode_32(n)
        assert zigzag_decode_32(z) == n, f"ZigZag32 failed for {n}: z={z}"
        vb = encode_varint(z)
        dv, pos = decode_varint(vb, 0)
        assert pos == len(vb) and dv == z, f"Varint failed for {z}"
    for n in [0, 1, -1, 2**50, -(2**50)]:
        z64 = zigzag_encode_64(n)
        assert zigzag_decode_64(z64) == n, f"ZigZag64 failed for {n}"

    # 2. Exact MVT v2.1 Spec §4.3.5.6 MultiPolygon-with-hole command stream check!
    # Exterior 1: (0,0)->(10,0)->(10,10)->(0,10) (CW in y-down, area2=+200)
    # Exterior 2: (11,11)->(20,11)->(20,20)->(11,20) (CW in y-down, area2=+162)
    # Hole inside 2: (13,13)->(13,17)->(17,17)->(17,13) (CCW in y-down, area2=-32)
    spec_mp_cmds = encode_polygons(
        [
            ([(0, 0), (10, 0), (10, 10), (0, 10)], []),
            (
                [(11, 11), (20, 11), (20, 20), (11, 20)],
                [[(13, 13), (13, 17), (17, 17), (17, 13)]],
            ),
        ]
    )
    expected_spec_cmds = [
        9, 0, 0, 26, 20, 0, 0, 20, 19, 0, 15,
        9, 22, 2, 26, 18, 0, 0, 18, 17, 0, 15,
        9, 4, 13, 26, 0, 8, 8, 0, 0, 7, 15,
    ]
    assert spec_mp_cmds == expected_spec_cmds, (
        f"MVT v2.1 §4.3.5.6 spec vector mismatch!\n  got:      {spec_mp_cmds}\n  expected: {expected_spec_cmds}"
    )

    # 3. Winding order auto-correction test: pass CCW exterior and CW hole, verify fixed!
    ccw_ext = [(0, 0), (0, 100), (100, 100), (100, 0)]  # area2 = -20000 (wrong for ext)
    cw_hole = [(20, 20), (80, 20), (80, 80), (20, 80)]  # area2 = +7200 (wrong for hole)
    degen_hole = [(40, 40), (45, 40), (40, 40)]  # 0 area -> must drop
    fixed_cmds = encode_polygons([(ccw_ext, [cw_hole, degen_hole])])
    decoded_rings = decode_geometry(GEOM_POLYGON, fixed_cmds)
    assert len(decoded_rings) == 2, f"Expected 2 rings (degenerate dropped), got {len(decoded_rings)}"
    assert signed_area2(decoded_rings[0]) == 20000, f"Exterior area2 wrong: {signed_area2(decoded_rings[0])}"
    assert signed_area2(decoded_rings[1]) == -7200, f"Hole area2 wrong: {signed_area2(decoded_rings[1])}"
    classified = classify_polygon_rings(decoded_rings)
    assert len(classified) == 1 and len(classified[0][1]) == 1

    # 4. Full multi-layer Tile round-trip with Point, MultiLineString, Polygon+Hole, MultiPolygon,
    #    and string/int/negative-int/float/bool/None properties (including bool vs int dedup!).
    tile_bytes = encode_tile(
        {
            "points": [
                {
                    "id": 1,
                    "geom_type": GEOM_POINT,
                    "geometry": encode_points([(512, 1024), (2048, 3072)]),
                    "properties": {
                        "name": "Jackson",
                        "flag_true": True,
                        "flag_false": False,
                        "int_one": 1,
                        "int_zero": 0,
                        "neg": -42,
                        "flt": 43.4799,
                        "empty_val": None,
                    },
                }
            ],
            "lines": [
                {
                    "id": 2,
                    "geom_type": GEOM_LINESTRING,
                    "geometry": encode_linestrings(
                        [
                            [(10, 20), (10, 20), (100, 200), (300, 400)],
                            [(500, 600), (700, 500)],
                            [(999, 999)],  # degenerate -> dropped
                        ]
                    ),
                    "properties": {"fault_class": "teton_scarp", "slip_mm": 1.5},
                }
            ],
            "polys": [
                {
                    "id": 3,
                    "geom_type": GEOM_POLYGON,
                    "geometry": fixed_cmds,
                    "properties": {"symbol": "Qa", "min_zoom": 10},
                },
                {
                    "id": 4,
                    "geom_type": GEOM_POLYGON,
                    "geometry": spec_mp_cmds,
                    "properties": {"symbol": "Qgl", "min_zoom": 12},
                },
            ],
        }
    )

    decoded = decode_tile(tile_bytes)
    assert set(decoded.keys()) == {"points", "lines", "polys"}
    for lname, layer in decoded.items():
        assert layer["version"] == 2, f"{lname} version != 2"
        assert layer["extent"] == 4096, f"{lname} extent != 4096"

    # Check Point & property type fidelity (True != 1, False != 0, None omitted!)
    pf = decoded["points"]["features"][0]
    assert pf["id"] == 1 and pf["type"] == GEOM_POINT
    assert pf["geometry"] == [(512, 1024), (2048, 3072)]
    p = pf["properties"]
    assert p["name"] == "Jackson"
    assert p["flag_true"] is True and type(p["flag_true"]) is bool
    assert p["flag_false"] is False and type(p["flag_false"]) is bool
    assert p["int_one"] == 1 and type(p["int_one"]) is int
    assert p["int_zero"] == 0 and type(p["int_zero"]) is int
    assert p["neg"] == -42
    assert abs(p["flt"] - 43.4799) < 1e-12
    assert "empty_val" not in p

    # Check MultiLineString cursor persistence & duplicate/degenerate cleanup
    lf = decoded["lines"]["features"][0]
    assert lf["id"] == 2 and lf["type"] == GEOM_LINESTRING
    assert lf["geometry"] == [[(10, 20), (100, 200), (300, 400)], [(500, 600), (700, 500)]]
    assert lf["properties"] == {"fault_class": "teton_scarp", "slip_mm": 1.5}

    # Check Polygons & MultiPolygon
    poly0, poly1 = decoded["polys"]["features"]
    assert poly0["id"] == 3 and poly0["type"] == GEOM_POLYGON
    c0 = classify_polygon_rings(poly0["geometry"])
    assert len(c0) == 1 and len(c0[0][1]) == 1
    assert poly1["id"] == 4 and poly1["type"] == GEOM_POLYGON
    c1 = classify_polygon_rings(poly1["geometry"])
    assert len(c1) == 2 and len(c1[0][1]) == 0 and len(c1[1][1]) == 1
    assert c1[1][1][0] == [(13, 13), (13, 17), (17, 17), (17, 13)]

    # 5. Optional Shapely integration check (if shapely is available in this interpreter)
    try:
        from shapely.geometry import LineString, MultiPolygon, Point, Polygon

        tb = tile_bounds_mercator(12, 787, 1498)
        min_x, min_y, max_x, max_y = tb
        dx = max_x - min_x
        dy = max_y - min_y
        # Standard GeoJSON/Shapely CCW square in y-up Mercator with CW hole
        poly_merc = Polygon(
            [
                (min_x + 0.1 * dx, min_y + 0.1 * dy),
                (min_x + 0.9 * dx, min_y + 0.1 * dy),
                (min_x + 0.9 * dx, min_y + 0.9 * dy),
                (min_x + 0.1 * dx, min_y + 0.9 * dy),
            ],
            [
                [
                    (min_x + 0.3 * dx, min_y + 0.3 * dy),
                    (min_x + 0.3 * dx, min_y + 0.7 * dy),
                    (min_x + 0.7 * dx, min_y + 0.7 * dy),
                    (min_x + 0.7 * dx, min_y + 0.3 * dy),
                ]
            ],
        )
        t_shapely = encode_tile(
            {
                "geo": [
                    {"id": 10, "shapely": poly_merc, "properties": {"symbol": "Qa"}},
                    {
                        "id": 11,
                        "shapely": LineString([(min_x + 0.2 * dx, min_y + 0.5 * dy), (min_x + 0.8 * dx, min_y + 0.5 * dy)]),
                        "properties": {"kind": "contact"},
                    },
                    {
                        "id": 12,
                        "shapely": Point(min_x + 0.5 * dx, min_y + 0.5 * dy),
                        "properties": {"label": "Qa"},
                    },
                ]
            },
            tile_bounds=tb,
        )
        d_shapely = decode_tile(t_shapely)
        gfeats = d_shapely["geo"]["features"]
        assert len(gfeats) == 3
        p_rings = gfeats[0]["geometry"]
        assert signed_area2(p_rings[0]) > 0, "Shapely exterior ring not CW in y-down!"
        assert signed_area2(p_rings[1]) < 0, "Shapely hole ring not CCW in y-down!"
        assert gfeats[2]["geometry"] == [(2048, 2048)]
        shapely_status = "PASS (with Shapely)"
    except ImportError:
        shapely_status = "PASS (stdlib only; shapely not installed in this interpreter)"

    print(f"mvt_encoder.py --self-test: {shapely_status} | tile_bytes={len(tile_bytes)}B")


def main() -> int:
    parser = argparse.ArgumentParser(description="MVT v2.1 pure-Python encoder")
    parser.add_argument("--self-test", action="store_true", help="Run MVT v2.1 encoder/decoder self-test")
    args = parser.parse_args()
    if args.self_test:
        run_self_test()
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
