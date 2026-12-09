#!/usr/bin/env python3
"""
Build Two-Tier Compact Long-Timespan Valley Plumes (VPH2-L1WS).

Repacks the 6 Tier 2 historical/projection plume binaries (data/plumes/hist_*.bin)
from full-res 8-bit 132/134-step VPH1 (~23.3 MB raw / ~16.8 MB gzip) into
Carbon's VPH2-L1WS compact format (<= 4.0 MB raw / <= 1.8 MB gzip) while keeping
Tier 1 VPL1 (data/valley_plumes_2026_init.bin, 360x480 8-bit 4-horizon) 100%
byte-identical.

VPH2-L1WS Binary Specification:
  - 80 B Header (<4sHHHHHHHHHBB2sffffIII16s10s):
      magic = b"VPH2"
      version = 2 (u16), cid (u16), n_horizons = 4 (u16), n_tracks = 2 (u16),
      quant_bits = 4 (u16), n_steps (u16), t_fork_idx (u16), nx = 180 (u16),
      ny = 240 (u16), q_adv_bin = 6 (u8), q_mcl_bin = 11 (u8), pad (2B),
      c_min, c_max, c_adv, c_mcl (4 x f32),
      steps_meta_off (u32), toc_off (u32), payload_off (u32),
      u4_to_u8[16] (16 B), pad (10 B)
  - steps_meta (n_steps x 12 B, <fBBBBI):
      year (f32), quarter (u8), scenario_tag (u8), h_mask (u8), pad (u8),
      toc_base_idx (u32)
  - toc (total_stored_planes x 12 B, <III):
      offset (u32), byte_len (u32), n_runs (u32)
      ordered by toc_base_idx + rank(h, h_mask) * n_tracks + tr
  - payload:
      u16_le start_pix + u8 run_len (1..255) + ceil(run_len / 2) nibble-packed bytes
      (lo nibble = q0 & 0x0F, hi nibble = (q1 & 0x0F) << 4)
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import shutil
import struct
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
PLUMES_DIR = DATA_DIR / "plumes"
SUMMARY_JSON = DATA_DIR / "valley_30yr_summary.json"
INIT_VPL1_BIN = DATA_DIR / "valley_plumes_2026_init.bin"
DEFAULT_ARCHIVE_DIR = Path("/hd2/cache/powjh-water-map/valley1915/vph1_archive")

VPH2_HEADER_FMT = "<4sHHHHHHHHHBB2sffffIII16s10s"
VPH2_STEP_FMT = "<fBBBBI"
VPH2_TOC_FMT = "<III"
assert struct.calcsize(VPH2_HEADER_FMT) == 80
assert struct.calcsize(VPH2_STEP_FMT) == 12
assert struct.calcsize(VPH2_TOC_FMT) == 12

VPH1_HEADER_FMT = "<4sHBBBBHHHHHffffIII32s"
assert struct.calcsize(VPH1_HEADER_FMT) == 80

NX_FULL = 360
NY_FULL = 480
NX_VPH2 = 180
NY_VPH2 = 240
N_PIX_VPH2 = NX_VPH2 * NY_VPH2  # 43,200 <= 65,535

Q_ADV_BIN = 6
Q_MCL_BIN = 11

# Exact temporal cadence:
#   - 1915..1975 every 5 years (13 steps)
#   - 1976..1994 every 2 years (10 steps)
#   - Explicit milestones: 1918, 1919, 1945, 1946, 1978, 1979, 1995 (+5 unique)
#   - 1996..2026 annual (31 steps)
# Total historical (tag=0) = 59 steps (t_fork_idx=59, t_2026_idx=58)
# + 10 Scenario A (2027..2036, tag=1) + 10 Scenario B (2027..2036, tag=2) = 79 std steps
# + 2 Benzene dewatering (2026 150/400 GPM, tag=3/4) = 81 benzene steps
VPH2_HIST_YEARS: tuple[int, ...] = tuple(
    sorted(
        set(range(1915, 1976, 5))
        | set(range(1976, 1995, 2))
        | {1918, 1919, 1945, 1946, 1978, 1979, 1995}
        | set(range(1996, 2027))
    )
)
VPH2_PROJ_YEARS: tuple[int, ...] = tuple(range(2027, 2037))
VPH2_T_FORK_IDX = len(VPH2_HIST_YEARS)  # 59
VPH2_T_2026_IDX = VPH2_T_FORK_IDX - 1   # 58
VPH2_N_STEPS_STD = VPH2_T_FORK_IDX + 2 * len(VPH2_PROJ_YEARS)  # 79
VPH2_N_STEPS_BZ = VPH2_N_STEPS_STD + 2  # 81

CONTAMINANT_NAMES: tuple[str, ...] = (
    "nitrate",
    "pfas",
    "ammonia",
    "benzene",
    "pesticides",
    "ecoli",
)


def align4(n: int) -> int:
    return (n + 3) & ~3


def popcount4(mask: int) -> int:
    m = mask & 0x0F
    return ((m >> 0) & 1) + ((m >> 1) & 1) + ((m >> 2) & 1) + ((m >> 3) & 1)


def horizon_rank(h: int, h_mask: int) -> int:
    """Return dense rank of horizon bit `h` inside `h_mask`, or -1 if absent."""
    if not (h_mask & (1 << h)):
        return -1
    return popcount4(h_mask & ((1 << h) - 1))


def build_anchored_u4_tables(
    c_min: float,
    c_max: float,
    c_adv: float,
    c_mcl: float,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """
    Build exact anchored 4-bit quantization LUTs for a species:
      - u8_to_u4: uint8[256] mapping 0 -> 0, 1..q_adv-1 -> 1..5,
        q_adv..q_mcl-1 -> 6..10, q_mcl..255 -> 11..15.
      - u4_to_u8: uint8[16] inverse representative table strictly preserving
        u4_to_u8[0] == 0, u4_to_u8[5] < q_adv_u8 <= u4_to_u8[6],
        u4_to_u8[10] < q_mcl_u8 <= u4_to_u8[11].
    """
    lmin = math.log10(c_min)
    lspan = math.log10(c_max) - lmin
    q_adv = int(max(2, min(253, round(1.0 + 254.0 * (math.log10(c_adv) - lmin) / lspan))))
    q_mcl = int(max(q_adv + 5, min(254, round(1.0 + 254.0 * (math.log10(c_mcl) - lmin) / lspan))))

    u8_to_u4 = np.zeros(256, dtype=np.uint8)
    for q in range(1, 256):
        if q < q_adv:
            b = 1 + min(4, int(5 * (q - 1) / max(1, q_adv - 1)))
        elif q < q_mcl:
            b = Q_ADV_BIN + min(4, int(5 * (q - q_adv) / max(1, q_mcl - q_adv)))
        else:
            b = Q_MCL_BIN + min(4, int(5 * (q - q_mcl) / max(1, 256 - q_mcl)))
        u8_to_u4[q] = b

    u4_to_u8 = np.zeros(16, dtype=np.uint8)
    for b in range(1, 16):
        qs = np.nonzero(u8_to_u4 == b)[0]
        if qs.size > 0:
            rep = (int(qs[0]) + int(qs[-1]) + 1) // 2
            u4_to_u8[b] = max(1, min(255, rep))

    assert u4_to_u8[0] == 0
    assert u4_to_u8[Q_ADV_BIN - 1] < q_adv <= u4_to_u8[Q_ADV_BIN]
    assert u4_to_u8[Q_MCL_BIN - 1] < q_mcl <= u4_to_u8[Q_MCL_BIN]
    return u8_to_u4, u4_to_u8, q_adv, q_mcl


def downsample_2x2_max(q_full: np.ndarray) -> np.ndarray:
    """Peak-preserving 2x2 block max from (480, 360) -> (240, 180)."""
    if q_full.shape == (NY_VPH2, NX_VPH2):
        return q_full
    assert q_full.shape == (NY_FULL, NX_FULL), f"Unexpected plane shape: {q_full.shape}"
    return q_full.reshape(NY_VPH2, 2, NX_VPH2, 2).max(axis=(1, 3))


def encode_vph2_nibble_rle(q4_2d: np.ndarray) -> tuple[bytes, int]:
    """
    Pack nonzero 4-bit runs on 180x240 grid:
      <HB (u16_le start_pix, u8 run_len in 1..255)
      + (run_len + 1) // 2 bytes (lo nibble = q0 & 0xF, hi nibble = (q1 & 0xF) << 4)
    """
    flat = q4_2d.reshape(-1)
    assert flat.size == N_PIX_VPH2
    nz = flat > 0
    if not np.any(nz):
        return b"", 0

    padded = np.empty(flat.size + 2, dtype=np.uint8)
    padded[0] = 0
    padded[1:-1] = nz
    padded[-1] = 0
    diff = np.diff(padded.astype(np.int8))
    starts = np.nonzero(diff == 1)[0]
    ends = np.nonzero(diff == -1)[0]

    parts: list[bytes] = []
    n_runs = 0
    for s, e in zip(starts.tolist(), ends.tolist()):
        cur = s
        while cur < e:
            rlen = min(255, e - cur)
            run_vals = flat[cur : cur + rlen]
            if rlen & 1:
                padded_run = np.empty(rlen + 1, dtype=np.uint8)
                padded_run[:-1] = run_vals
                padded_run[-1] = 0
                packed = (padded_run[0::2] & 0x0F) | ((padded_run[1::2] & 0x0F) << 4)
            else:
                packed = (run_vals[0::2] & 0x0F) | ((run_vals[1::2] & 0x0F) << 4)
            parts.append(struct.pack("<HB", cur, rlen))
            parts.append(packed.tobytes())
            cur += rlen
            n_runs += 1
    return b"".join(parts), n_runs


def decode_vph2_nibble_rle(
    raw: bytes,
    offset: int,
    byte_len: int,
    n_runs: int,
    u4_to_u8: np.ndarray | None = None,
) -> np.ndarray:
    """Decode VPH2 nibble-packed RLE plane into uint8[240, 180] (u4 or mapped u8)."""
    out = np.zeros(N_PIX_VPH2, dtype=np.uint8)
    if byte_len == 0 or n_runs == 0:
        return out.reshape(NY_VPH2, NX_VPH2)
    p = offset
    end = min(len(raw), offset + byte_len)
    for _ in range(n_runs):
        if p + 3 > end:
            break
        start_pix, rlen = struct.unpack_from("<HB", raw, p)
        p += 3
        n_bytes = (rlen + 1) >> 1
        if p + n_bytes > end:
            break
        chunk = np.frombuffer(raw, dtype=np.uint8, count=n_bytes, offset=p)
        p += n_bytes
        nibbles = np.empty(n_bytes * 2, dtype=np.uint8)
        nibbles[0::2] = chunk & 0x0F
        nibbles[1::2] = (chunk >> 4) & 0x0F
        vals = nibbles[:rlen]
        if u4_to_u8 is not None:
            vals = u4_to_u8[vals]
        lim = min(rlen, N_PIX_VPH2 - start_pix)
        if lim > 0:
            out[start_pix : start_pix + lim] = vals[:lim]
    return out.reshape(NY_VPH2, NX_VPH2)


def decode_vph1_rle(raw: bytes, offset: int, byte_len: int, n_runs: int, nx: int, ny: int) -> np.ndarray:
    """Decode VPH1 u24+u8 sparse RLE plane into uint8[ny, nx]."""
    out = np.zeros(nx * ny, dtype=np.uint8)
    if byte_len == 0 or n_runs == 0:
        return out.reshape(ny, nx)
    p = offset
    end = min(len(raw), offset + byte_len)
    for _ in range(n_runs):
        if p + 4 > end:
            break
        pix = raw[p] | (raw[p + 1] << 8) | (raw[p + 2] << 16)
        rlen = raw[p + 3]
        p += 4
        if p + rlen > end:
            break
        lim = min(rlen, out.size - pix)
        if lim > 0:
            out[pix : pix + lim] = np.frombuffer(raw, dtype=np.uint8, count=lim, offset=p)
        p += rlen
    return out.reshape(ny, nx)


def build_vph2_step_schedule(n_steps_full: int) -> list[tuple[int, float, int, int, int]]:
    """
    Return list of (src_slot_idx, year, quarter, scenario_tag, h_mask) for VPH2
    from full 132-step (std) or 134-step (benzene) 1915..2036 arrays.
    """
    schedule: list[tuple[int, float, int, int, int]] = []
    for yr in VPH2_HIST_YEARS:
        src_slot = yr - 1915
        h_mask = 0b1001 if yr < 1996 else 0b1111
        schedule.append((src_slot, float(yr), 4, 0, h_mask))
    for i, yr in enumerate(VPH2_PROJ_YEARS):
        schedule.append((112 + i, float(yr), 4, 1, 0b1111))
    for i, yr in enumerate(VPH2_PROJ_YEARS):
        schedule.append((122 + i, float(yr), 4, 2, 0b1111))
    if n_steps_full >= 134:
        schedule.append((132, 2026.0, 4, 3, 0b1111))
        schedule.append((133, 2026.0, 4, 4, 0b1111))
    return schedule


def write_tier2_vph2(
    path: Path,
    cinfo: dict[str, Any],
    q_hist: np.ndarray,
) -> dict[str, Any]:
    """
    Write Tier 2 data/plumes/hist_<name>.bin in VPH2-L1WS compact format
    from full 132/134-step 360x480 uint8 array `q_hist` of shape (n_steps_full, 4, 2, 480, 360).
    """
    cid = int(cinfo["cid"])
    c_min = float(cinfo["c_min"])
    c_max = float(cinfo["c_max"])
    c_adv = float(cinfo["c_adv"])
    c_mcl = float(cinfo["c_mcl"])
    n_steps_full = int(q_hist.shape[0])

    u8_to_u4, u4_to_u8, _, _ = build_anchored_u4_tables(c_min, c_max, c_adv, c_mcl)
    schedule = build_vph2_step_schedule(n_steps_full)
    n_steps = len(schedule)

    # First pass: compute toc_base_idx per step & total stored planes
    step_meta_records: list[tuple[float, int, int, int, int]] = []
    toc_base = 0
    for _, yr, qtr, tag, h_mask in schedule:
        step_meta_records.append((yr, qtr, tag, h_mask, toc_base))
        toc_base += popcount4(h_mask) * 2
    total_planes = toc_base

    steps_meta_off = 80
    toc_off = align4(steps_meta_off + n_steps * 12)
    payload_off = align4(toc_off + total_planes * 12)

    steps_meta_bytes = b"".join(
        struct.pack(VPH2_STEP_FMT, yr, qtr, tag, h_mask, 0, t_base)
        for yr, qtr, tag, h_mask, t_base in step_meta_records
    )

    payload_parts: list[bytes] = []
    toc_entries: list[tuple[int, int, int]] = []
    cur_off = payload_off
    total_runs = 0

    for src_slot, _, _, _, h_mask in schedule:
        for h in range(4):
            if not (h_mask & (1 << h)):
                continue
            for tr in range(2):
                q_coarse = downsample_2x2_max(q_hist[src_slot, h, tr])
                q4 = u8_to_u4[q_coarse]
                chunk, n_runs = encode_vph2_nibble_rle(q4)
                if n_runs > 0:
                    toc_entries.append((cur_off, len(chunk), n_runs))
                    payload_parts.append(chunk)
                    cur_off += len(chunk)
                    total_runs += n_runs
                else:
                    toc_entries.append((0, 0, 0))

    assert len(toc_entries) == total_planes

    header = struct.pack(
        VPH2_HEADER_FMT,
        b"VPH2",
        2,
        cid,
        4,
        2,
        4,
        n_steps,
        VPH2_T_FORK_IDX,
        NX_VPH2,
        NY_VPH2,
        Q_ADV_BIN,
        Q_MCL_BIN,
        b"\x00\x00",
        c_min,
        c_max,
        c_adv,
        c_mcl,
        steps_meta_off,
        toc_off,
        payload_off,
        u4_to_u8.tobytes(),
        b"\x00" * 10,
    )
    assert len(header) == 80

    toc_bytes = b"".join(struct.pack(VPH2_TOC_FMT, o, l, r) for o, l, r in toc_entries)

    buf = bytearray()
    buf += header
    buf += steps_meta_bytes
    buf += b"\x00" * (toc_off - len(buf))
    buf += toc_bytes
    buf += b"\x00" * (payload_off - len(buf))
    for part in payload_parts:
        buf += part

    path.parent.mkdir(parents=True, exist_ok=True)
    raw = bytes(buf)
    path.write_bytes(raw)
    gz_len = len(gzip.compress(raw, compresslevel=6))

    return {
        "path": str(path),
        "format": "VPH2",
        "n_steps": n_steps,
        "t_fork_idx": VPH2_T_FORK_IDX,
        "nx": NX_VPH2,
        "ny": NY_VPH2,
        "quant_bits": 4,
        "stored_planes": total_planes,
        "raw_bytes": len(raw),
        "gzip_bytes": gz_len,
        "total_runs": total_runs,
    }


def load_vph1_to_array(vph1_path: Path) -> tuple[dict[str, Any], np.ndarray, int, int]:
    """Read a VPH1 file into a full (n_steps, 4, 2, 480, 360) uint8 array + header metadata."""
    raw = vph1_path.read_bytes()
    hdr = struct.unpack_from(VPH1_HEADER_FMT, raw, 0)
    magic, ver, cid, n_h, n_tr, _, n_steps, t_fork, nx, ny = hdr[:10]
    c_min, c_max, c_adv, c_mcl = hdr[11:15]
    steps_meta_off, toc_off, payload_off = hdr[15:18]
    if magic != b"VPH1":
        raise ValueError(f"Expected VPH1 in {vph1_path}, got {magic!r}")
    assert (n_h, n_tr, nx, ny) == (4, 2, NX_FULL, NY_FULL)

    # Verify standard 112+20 (or +22) slot layout
    q_hist = np.zeros((n_steps, 4, 2, ny, nx), dtype=np.uint8)
    for s in range(n_steps):
        for h in range(4):
            for tr in range(2):
                ti = (s * 4 + h) * 2 + tr
                off, length, n_runs = struct.unpack_from("<III", raw, toc_off + ti * 12)
                if n_runs > 0 and length > 0:
                    q_hist[s, h, tr] = decode_vph1_rle(raw, off, length, n_runs, nx, ny)

    cinfo = {
        "cid": cid,
        "c_min": c_min,
        "c_max": c_max,
        "c_adv": c_adv,
        "c_mcl": c_mcl,
    }
    gz_len = len(gzip.compress(raw, compresslevel=6))
    return cinfo, q_hist, len(raw), gz_len


def archive_vph1_files(plumes_dir: Path, archive_dir: Path) -> None:
    """Copy existing VPH1 binaries to archive_dir before replacing with VPH2."""
    archive_dir.mkdir(parents=True, exist_ok=True)
    for name in CONTAMINANT_NAMES:
        src = plumes_dir / f"hist_{name}.bin"
        dst = archive_dir / f"hist_{name}.bin"
        if dst.is_file() and dst.read_bytes()[:4] == b"VPH1":
            continue
        if src.is_file() and src.read_bytes()[:4] == b"VPH1":
            shutil.copy2(src, dst)
        else:
            raise FileNotFoundError(
                f"Neither {dst} nor {src} contains a VPH1 source binary for {name}"
            )


def update_summary_json(
    summary_path: Path,
    tier2_meta: dict[str, dict[str, Any]],
    vph1_raw_total: int,
    vph1_gz_total: int,
) -> None:
    """Update valley_30yr_summary.json export_stats, binary_manifest, and historical_invariants for VPH2."""
    if not summary_path.is_file():
        return
    with summary_path.open("r", encoding="utf-8") as fh:
        summary = json.load(fh)

    total_vph2_raw = sum(m["raw_bytes"] for m in tier2_meta.values())
    total_vph2_gz = sum(m["gzip_bytes"] for m in tier2_meta.values())
    est_tablet_ram = total_vph2_raw + 4_000_000

    summary["tier2_format"] = "VPH2"
    summary["tier2_n_steps_std"] = VPH2_N_STEPS_STD
    summary["tier2_n_steps_bz"] = VPH2_N_STEPS_BZ
    summary["tier2_t_fork_idx"] = VPH2_T_FORK_IDX
    summary["tier2_t_2026_idx"] = VPH2_T_2026_IDX

    bm = summary.setdefault("binary_manifest", {})
    bm["tier2_format"] = "VPH2"
    bm["tier2"] = tier2_meta

    exp = summary.setdefault("export_stats", {})
    exp["tier2_format"] = "VPH2"
    exp["tier2_total_raw_bytes"] = total_vph2_raw
    exp["tier2_total_gzip_bytes"] = total_vph2_gz
    exp["vph1_baseline_raw_bytes"] = vph1_raw_total
    exp["vph1_baseline_gzip_bytes"] = vph1_gz_total
    exp["vph2_raw_reduction_factor"] = round(vph1_raw_total / max(1, total_vph2_raw), 2)
    exp["vph2_gzip_reduction_factor"] = round(vph1_gz_total / max(1, total_vph2_gz), 2)
    exp["estimated_tablet_ram_bytes"] = est_tablet_ram

    inv = summary.setdefault("historical_invariants", {})
    inv["tier2_format"] = "VPH2"
    inv["total_vph2_raw_bytes"] = total_vph2_raw
    inv["total_vph2_gzip_bytes"] = total_vph2_gz
    inv["total_vph1_raw_bytes"] = vph1_raw_total
    inv["total_vph1_gzip_bytes"] = vph1_gz_total
    inv["estimated_tablet_ram_bytes"] = est_tablet_ram

    with summary_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
        fh.write("\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Repack Tier 2 VPH1 valley plumes into compact VPH2-L1WS format."
    )
    parser.add_argument(
        "--plumes-dir",
        type=Path,
        default=PLUMES_DIR,
        help=f"Output directory for hist_*.bin (default: {PLUMES_DIR})",
    )
    parser.add_argument(
        "--archive-dir",
        type=Path,
        default=DEFAULT_ARCHIVE_DIR,
        help=f"Archive directory holding original VPH1 files (default: {DEFAULT_ARCHIVE_DIR})",
    )
    parser.add_argument(
        "--summary-json",
        type=Path,
        default=SUMMARY_JSON,
        help=f"Path to valley_30yr_summary.json to update (default: {SUMMARY_JSON})",
    )
    parser.add_argument(
        "--no-update-summary",
        action="store_true",
        default=False,
        help="Skip updating valley_30yr_summary.json",
    )
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    # Verify Tier 1 VPL1 untouched before and after
    vpl1_before = INIT_VPL1_BIN.read_bytes() if INIT_VPL1_BIN.is_file() else None

    archive_vph1_files(args.plumes_dir, args.archive_dir)
    print(f"VPH1 archive verified at: {args.archive_dir}")

    tier2_meta: dict[str, dict[str, Any]] = {}
    vph1_raw_total = 0
    vph1_gz_total = 0
    vph2_raw_total = 0
    vph2_gz_total = 0

    print(
        f"Repacking 6x hist_*.bin -> VPH2-L1WS "
        f"(180x240, 4-bit anchored, {VPH2_N_STEPS_STD}/{VPH2_N_STEPS_BZ} steps, t_fork={VPH2_T_FORK_IDX}):"
    )
    for name in CONTAMINANT_NAMES:
        src_vph1 = args.archive_dir / f"hist_{name}.bin"
        dst_vph2 = args.plumes_dir / f"hist_{name}.bin"
        cinfo, q_hist, raw1, gz1 = load_vph1_to_array(src_vph1)
        meta = write_tier2_vph2(dst_vph2, cinfo, q_hist)
        tier2_meta[name] = meta
        vph1_raw_total += raw1
        vph1_gz_total += gz1
        vph2_raw_total += meta["raw_bytes"]
        vph2_gz_total += meta["gzip_bytes"]
        print(
            f"  {name:11s}: VPH1 {raw1/1024:7.1f} KB raw ({gz1/1024:7.1f} KB gz) -> "
            f"VPH2 {meta['raw_bytes']/1024:6.1f} KB raw ({meta['gzip_bytes']/1024:6.1f} KB gz) | "
            f"steps={meta['n_steps']} planes={meta['stored_planes']} runs={meta['total_runs']:,} | "
            f"{raw1/meta['raw_bytes']:.2f}x raw / {gz1/meta['gzip_bytes']:.2f}x gz"
        )

    if not args.no_update_summary:
        update_summary_json(args.summary_json, tier2_meta, vph1_raw_total, vph1_gz_total)

    if vpl1_before is not None:
        assert INIT_VPL1_BIN.read_bytes() == vpl1_before, "Tier 1 VPL1 unexpectedly modified!"

    dt_s = time.perf_counter() - t0
    print(
        f"\nTOTAL VPH1 -> VPH2 in {dt_s:.2f}s:\n"
        f"  Raw : {vph1_raw_total:,} B ({vph1_raw_total/1024**2:.2f} MiB) -> "
        f"{vph2_raw_total:,} B ({vph2_raw_total/1024**2:.2f} MiB) [{vph1_raw_total/vph2_raw_total:.2f}x]\n"
        f"  Gzip: {vph1_gz_total:,} B ({vph1_gz_total/1024**2:.2f} MiB) -> "
        f"{vph2_gz_total:,} B ({vph2_gz_total/1024**2:.2f} MiB) [{vph1_gz_total/vph2_gz_total:.2f}x]\n"
        f"  Tier 1 VPL1: {len(vpl1_before):,} B (100% byte-identical)"
    )

    assert vph2_raw_total <= 4_000_000, f"VPH2 raw total {vph2_raw_total:,} exceeded 4.0 MB target!"
    assert vph2_gz_total <= 1_800_000, f"VPH2 gzip total {vph2_gz_total:,} exceeded 1.8 MB target!"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
