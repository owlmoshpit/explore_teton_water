#!/usr/bin/env python3
"""
Pack 3D GPU MODFLOW flow caches (gpu_flow_*.npz) into active-only compact format.

Compresses dense 4D (n_sp, nlay, nrow, ncol) float32 flow caches (~3.3-3.7 GiB each;
~7.01 GiB combined) into active-only float16 fluxes (qx, qy, qz, sat_l1_3) +
active-only float32 heads (h_l1) + preserved auxiliary arrays (q_riv, kh, kv,
delta_log_k, h_ss) via np.savez_compressed (~8x smaller, < 0.05% relative flux
error, bit-exact float32 heads).

Usage:
  python3 scripts/pack_compact_flow_cache.py \\
      --input /hd2/cache/powjh-water-map/mf6/gpu/gpu_flow_233sp.npz \\
      --output /hd2/cache/powjh-water-map/mf6/gpu/gpu_flow_233sp_compact.npz \\
      --verify
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_GRID_NPZ = Path("/hd2/cache/powjh-water-map/mf6/grid_3d.npz")
DEFAULT_INPUT_NPZ = Path("/hd2/cache/powjh-water-map/mf6/gpu/gpu_flow_233sp.npz")
DEFAULT_OUTPUT_NPZ = Path("/hd2/cache/powjh-water-map/mf6/gpu/gpu_flow_233sp_compact.npz")

FLOAT16_FLUX_KEYS = ("qx", "qy", "qz", "sat_l1_3")
FLOAT32_HEAD_KEYS = ("h_l1",)
PASSTHROUGH_KEYS = ("q_riv", "kh", "kv", "delta_log_k", "h_ss")


def load_active_mask_2d(grid_npz: Path) -> np.ndarray:
    """Load 2D active mask (nrow, ncol) bool from grid_3d.npz and verify layer uniformity."""
    with np.load(grid_npz) as g:
        idom = g["idomain"] > 0
    act2d = idom[0].astype(bool)
    for k in range(1, idom.shape[0]):
        if not np.array_equal(act2d, idom[k]):
            raise ValueError(f"Layer {k} active mask differs from Layer 0 in {grid_npz}")
    return act2d


def pack_flow_cache(
    input_npz: Path,
    output_npz: Path,
    grid_npz: Path = DEFAULT_GRID_NPZ,
) -> dict[str, Any]:
    """Pack a dense gpu_flow_*.npz into an active-only compact npz archive."""
    t0 = time.perf_counter()
    act2d = load_active_mask_2d(grid_npz)
    nrow, ncol = act2d.shape
    n_active_2d = int(act2d.sum())

    payload: dict[str, np.ndarray] = {
        "compact_format_version": np.array([1], dtype=np.int32),
        "grid_shape_2d": np.array([nrow, ncol], dtype=np.int32),
        "active_mask_2d": act2d,
    }

    with np.load(input_npz) as src:
        src_keys = list(src.files)
        for key in FLOAT16_FLUX_KEYS:
            if key not in src:
                continue
            arr = src[key]
            # Shape: (n_sp, nlay_k, nrow, ncol) -> (n_sp, nlay_k, n_active_2d) float16
            if arr.ndim != 4 or arr.shape[2:] != (nrow, ncol):
                raise ValueError(f"Unexpected shape for {key}: {arr.shape}")
            act_vals = arr[:, :, act2d]
            payload[f"{key}_act_f16"] = act_vals.astype(np.float16)

        for key in FLOAT32_HEAD_KEYS:
            if key not in src:
                continue
            arr = src[key]
            # Shape: (n_sp, nrow, ncol) -> (n_sp, n_active_2d) float32
            if arr.ndim != 3 or arr.shape[1:] != (nrow, ncol):
                raise ValueError(f"Unexpected shape for {key}: {arr.shape}")
            payload[f"{key}_act_f32"] = arr[:, act2d].astype(np.float32)

        for key in src_keys:
            if key in FLOAT16_FLUX_KEYS or key in FLOAT32_HEAD_KEYS:
                continue
            payload[key] = src[key]

    output_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_npz, **payload)

    in_bytes = input_npz.stat().st_size
    out_bytes = output_npz.stat().st_size
    elapsed = time.perf_counter() - t0
    return {
        "input_path": str(input_npz),
        "output_path": str(output_npz),
        "grid_shape_2d": [nrow, ncol],
        "n_active_2d": n_active_2d,
        "input_bytes": in_bytes,
        "output_bytes": out_bytes,
        "compression_ratio": round(in_bytes / max(1, out_bytes), 2),
        "pack_seconds": round(elapsed, 2),
    }


def unpack_compact_array(compact_npz: Any, key: str) -> np.ndarray:
    """Reconstruct a dense array from a compact flow cache archive."""
    act2d = compact_npz["active_mask_2d"].astype(bool)
    nrow, ncol = act2d.shape
    f16_key = f"{key}_act_f16"
    f32_key = f"{key}_act_f32"
    if f16_key in compact_npz:
        a = compact_npz[f16_key].astype(np.float32)
        n_sp, nlay_k, _ = a.shape
        out = np.zeros((n_sp, nlay_k, nrow, ncol), dtype=np.float32)
        out[:, :, act2d] = a
        return out
    if f32_key in compact_npz:
        a = compact_npz[f32_key].astype(np.float32)
        n_sp, _ = a.shape
        out = np.full((n_sp, nrow, ncol), np.nan, dtype=np.float32)
        out[:, act2d] = a
        return out
    return compact_npz[key]


def verify_compact_flow_cache(
    input_npz: Path,
    compact_npz: Path,
    grid_npz: Path = DEFAULT_GRID_NPZ,
    max_rel_err_limit: float = 0.0005,
) -> dict[str, Any]:
    """Round-trip verify compact flow cache against original dense float32 npz."""
    t0 = time.perf_counter()
    act2d = load_active_mask_2d(grid_npz)
    metrics: dict[str, Any] = {}

    with np.load(input_npz) as orig, np.load(compact_npz) as comp:
        assert np.array_equal(comp["active_mask_2d"].astype(bool), act2d), "Active mask mismatch!"

        for key in FLOAT16_FLUX_KEYS:
            if key not in orig:
                continue
            ref = orig[key][:, :, act2d].astype(np.float32)
            rec = comp[f"{key}_act_f16"].astype(np.float32)
            assert ref.shape == rec.shape, f"Shape mismatch for {key}: {ref.shape} vs {rec.shape}"

            abs_diff = np.abs(rec - ref)
            max_abs = float(abs_diff.max())
            # Significant values where float16 is in normal range (>= 1e-3, well above f16 subnormal floor 6.1e-5)
            sig_floor = 1e-3 if key != "sat_l1_3" else 1e-3
            sig_mask = np.abs(ref) >= sig_floor
            max_rel = float((abs_diff[sig_mask] / np.abs(ref[sig_mask])).max()) if np.any(sig_mask) else 0.0
            mean_rel = float((abs_diff[sig_mask] / np.abs(ref[sig_mask])).mean()) if np.any(sig_mask) else 0.0

            rec_metrics: dict[str, Any] = {
                "max_abs_err": max_abs,
                "max_rel_err": max_rel,
                "max_rel_err_pct": round(max_rel * 100.0, 5),
                "mean_rel_err_pct": round(mean_rel * 100.0, 5),
            }
            if key == "sat_l1_3":
                wet_ref = np.isfinite(ref) & (ref > 1e-3)
                wet_rec = np.isfinite(rec) & (rec > 1e-3)
                wet_mismatch = int(np.count_nonzero(wet_ref != wet_rec))
                rec_metrics["wet_mask_mismatch_cells"] = wet_mismatch
                rec_metrics["wet_mask_parity_pct"] = round(100.0 * (1.0 - wet_mismatch / max(1, wet_ref.size)), 6)

            metrics[key] = rec_metrics
            assert max_rel < max_rel_err_limit, (
                f"{key} max_rel_err {max_rel*100:.4f}% >= {max_rel_err_limit*100:.4f}% limit!"
            )

        for key in FLOAT32_HEAD_KEYS:
            if key not in orig:
                continue
            ref = orig[key][:, act2d].astype(np.float32)
            rec = comp[f"{key}_act_f32"].astype(np.float32)
            fin_ref = np.isfinite(ref)
            fin_rec = np.isfinite(rec)
            assert np.array_equal(fin_ref, fin_rec), f"Finite mask mismatch in {key}!"
            max_abs = float(np.abs(rec[fin_ref] - ref[fin_ref]).max()) if np.any(fin_ref) else 0.0
            metrics[key] = {"max_abs_err": max_abs, "bit_exact": bool(max_abs == 0.0)}
            assert max_abs == 0.0, f"{key} float32 round-trip not bit-exact: max_abs={max_abs}"

        for key in PASSTHROUGH_KEYS:
            if key in orig:
                assert np.array_equal(orig[key], comp[key], equal_nan=True), f"Passthrough mismatch: {key}"

    metrics["verify_seconds"] = round(time.perf_counter() - t0, 2)
    metrics["passed"] = True
    return metrics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Pack dense 3D GPU flow cache (.npz) into active-only float16/float32 compact archive."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_NPZ,
        help=f"Input dense gpu_flow_*.npz (default: {DEFAULT_INPUT_NPZ})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_NPZ,
        help=f"Output compact .npz path (default: {DEFAULT_OUTPUT_NPZ})",
    )
    parser.add_argument(
        "--grid",
        type=Path,
        default=DEFAULT_GRID_NPZ,
        help=f"Path to grid_3d.npz for active mask (default: {DEFAULT_GRID_NPZ})",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        default=False,
        help="Run full round-trip accuracy verification against input .npz",
    )
    args = parser.parse_args(argv)

    pack_info = pack_flow_cache(args.input, args.output, args.grid)
    print(
        f"Packed {pack_info['input_path']} -> {pack_info['output_path']}\n"
        f"  Size : {pack_info['input_bytes']/1024**3:.3f} GiB -> "
        f"{pack_info['output_bytes']/1024**3:.3f} GiB ({pack_info['compression_ratio']:.2f}x smaller) "
        f"in {pack_info['pack_seconds']:.2f}s"
    )

    if args.verify:
        v_info = verify_compact_flow_cache(args.input, args.output, args.grid)
        print("Round-trip verification PASSED:")
        print(json.dumps(v_info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
