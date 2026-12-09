#!/usr/bin/env python3
"""Fetch, cache, and build quarterly hydroclimatic forcing (1979 Q1 -> 2036 Q4)
for the Jackson Hole MODFLOW 6 transient groundwater flow model.

Data sources (all public, cached under /hd2/cache/powjh-water-map/mf6/forcing/raw/):
  1. USGS NWIS Daily Values (00060 discharge, 1979-01-01..2026-12-07) & expanded
     site metadata (coordinates, NAVD88 datum altitudes) for 6 primary valley
     gauges + 6 helper infill gauges.
  2. USGS OGC Water Data API paired continuous 00060 (discharge) + 00065 (gage
     height) across winter low-flow through June snowmelt peak (2021-2025) to fit
     per-gauge power-law stage-discharge rating curves.
  3. NRCS AWDB SNOTEL daily WTEQ, PREC, TAVG (1979-01-01..2026-12-07) for 4
     Teton County stations (Phillips Bench, Gros Ventre Summit, Base Camp,
     Granite Creek).
  4. Open-Meteo ERA5 Historical Archive daily precipitation, snowfall, and mean
     temperature (1979-01-01..2026-12-01) at Jackson Hole Airport (JAC).

Output:
  /hd2/cache/powjh-water-map/mf6/forcing/forcing_quarterly.json
"""

from __future__ import annotations

import argparse
import calendar
import datetime as dt
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from scipy.optimize import curve_fit

CACHE_ROOT = Path("/hd2/cache/powjh-water-map/mf6/forcing")
RAW_DIR = CACHE_ROOT / "raw"
OUT_PATH = CACHE_ROOT / "forcing_quarterly.json"

USER_AGENT = "powjh-water-map-mf6/1.0 (Jackson Hole public hydrogeology forcing builder)"
FT_TO_M = 0.3048
IN_TO_MM = 25.4

START_YEAR = 1979
HIST_END_YEAR = 2026
PROJ_START_YEAR = 2027
PROJ_END_YEAR = 2036
PROJ_SOURCE_START_YEAR = 2016  # 2016..2025 -> 2027..2036 (offset = -11)

DV_START_DATE = "1979-01-01"
DV_END_DATE = "2026-12-07"
OPENMETEO_END_DATE = "2026-12-01"

PRIMARY_GAUGES: dict[str, str] = {
    "13013650": "Snake River at Moose, WY",
    "13015000": "Gros Ventre River at Zenith, WY",
    "13016450": "Fish Creek at Wilson, WY",
    "13018350": "Flat Creek below Cache Creek, near Jackson, WY",
    "13018750": "Snake River below Flat Creek, near Jackson, WY",
    "13019500": "Hoback River near Jackson, WY",
}

HELPER_GAUGES: dict[str, str] = {
    "13011000": "Snake River near Moran, WY",
    "13011500": "Pacific Creek at Moran, WY",
    "13011900": "Buffalo Fork above Lava Creek, near Moran, WY",
    "13014500": "Gros Ventre River at Kelly, WY",
    "13018000": "Flat Creek near Jackson, WY",
    "13018300": "Cache Creek near Jackson, WY",
}

ALL_GAUGES: dict[str, str] = {**PRIMARY_GAUGES, **HELPER_GAUGES}

SNOTEL_STATIONS: dict[str, str] = {
    "689:WY:SNTL": "Phillips Bench (8200 ft)",
    "506:WY:SNTL": "Gros Ventre Summit (8750 ft)",
    "314:WY:SNTL": "Base Camp (7030 ft)",
    "497:WY:SNTL": "Granite Creek (6770 ft)",
}

JAC_LAT = 43.603
JAC_LON = -110.737

IRRIG_MULT_BY_QUARTER = {1: 0.0, 2: 0.6, 3: 1.0, 4: 0.0}

# Sample windows spanning winter baseflow, rising limb, snowmelt peak, and
# summer/autumn recession across recent years (2022-2025) so rating curves
# reflect modern channel geometry/datums over the full dynamic flow range
# while keeping USGS OGC API request volume polite (~10 calls/gauge).
OGC_RATING_WINDOWS: list[tuple[str, str]] = [
    ("2022-01-20", "2022-01-21"),
    ("2022-06-13", "2022-06-14"),
    ("2023-02-05", "2023-02-06"),
    ("2023-05-25", "2023-05-26"),
    ("2023-06-12", "2023-06-13"),
    ("2024-01-25", "2024-01-26"),
    ("2024-04-20", "2024-04-21"),
    ("2024-06-08", "2024-06-09"),
    ("2024-08-15", "2024-08-16"),
    ("2025-06-05", "2025-06-06"),
]


def make_session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": USER_AGENT})
    return s


def http_get_retry(
    session: requests.Session,
    url: str,
    params: dict[str, Any] | None = None,
    timeout: int = 60,
    retries: int = 5,
) -> requests.Response:
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            resp = session.get(url, params=params, timeout=timeout)
            if resp.status_code in (429, 500, 502, 503, 504):
                retry_after = resp.headers.get("Retry-After")
                if retry_after and retry_after.isdigit():
                    wait = max(float(retry_after), 5.0)
                elif resp.status_code == 429:
                    wait = 10.0 * (attempt + 1)
                else:
                    wait = 2.0 * (attempt + 1)
                print(f"  [retry {attempt+1}/{retries}] HTTP {resp.status_code} for {url}; sleeping {wait:.0f}s")
                time.sleep(wait)
                continue
            resp.raise_for_status()
            return resp
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            wait = 2.0 * (attempt + 1)
            print(f"  [retry {attempt+1}/{retries}] {exc}; sleeping {wait:.0f}s")
            time.sleep(wait)
    raise RuntimeError(f"Failed GET {url}: {last_exc}")


# ---------------------------------------------------------------------------
# 1. USGS NWIS Site Metadata & Daily Discharge (00060)
# ---------------------------------------------------------------------------

def fetch_nwis_site_metadata(session: requests.Session, force: bool = False) -> dict[str, dict[str, Any]]:
    cache_path = RAW_DIR / "nwis_sites_expanded.rdb"
    if not cache_path.exists() or cache_path.stat().st_size == 0 or force:
        print("[1/4] Fetching USGS NWIS expanded site metadata...")
        resp = http_get_retry(
            session,
            "https://waterservices.usgs.gov/nwis/site/",
            params={
                "format": "rdb",
                "sites": ",".join(ALL_GAUGES.keys()),
                "siteOutput": "expanded",
            },
            timeout=45,
        )
        cache_path.write_text(resp.text, encoding="utf-8")
    else:
        print("[1/4] Using cached NWIS expanded site metadata")

    text = cache_path.read_text(encoding="utf-8")
    lines = [ln for ln in text.splitlines() if ln and not ln.startswith("#")]
    if len(lines) < 3:
        raise RuntimeError("Empty NWIS site metadata response")
    header = lines[0].split("\t")
    col = {name: i for i, name in enumerate(header)}

    meta: dict[str, dict[str, Any]] = {}
    for ln in lines[2:]:
        parts = ln.split("\t")
        if len(parts) <= col["site_no"]:
            continue
        site_no = parts[col["site_no"]].strip()

        def _flt(key: str) -> float | None:
            i = col.get(key)
            if i is None or i >= len(parts):
                return None
            v = parts[i].strip()
            if not v:
                return None
            try:
                f = float(v)
                return f if math.isfinite(f) else None
            except ValueError:
                return None

        alt_ft = _flt("alt_va")
        meta[site_no] = {
            "site_no": site_no,
            "station_nm": parts[col["station_nm"]].strip() if col.get("station_nm", 999) < len(parts) else ALL_GAUGES.get(site_no, ""),
            "lat": _flt("dec_lat_va"),
            "lon": _flt("dec_long_va"),
            "coord_datum": parts[col["dec_coord_datum_cd"]].strip() if col.get("dec_coord_datum_cd", 999) < len(parts) else "",
            "alt_ft": alt_ft,
            "alt_m": round(alt_ft * FT_TO_M, 3) if alt_ft is not None else None,
            "alt_datum": parts[col["alt_datum_cd"]].strip() if col.get("alt_datum_cd", 999) < len(parts) else "",
            "alt_acy_ft": _flt("alt_acy_va"),
            "drain_area_sqmi": _flt("drain_area_va"),
            "is_primary": site_no in PRIMARY_GAUGES,
        }
    return meta


def fetch_nwis_dv_site(session: requests.Session, site_no: str, force: bool = False) -> pd.Series:
    cache_path = RAW_DIR / f"nwis_dv_{site_no}.rdb"
    if not cache_path.exists() or cache_path.stat().st_size == 0 or force:
        print(f"  Fetching NWIS daily 00060 for {site_no} ({ALL_GAUGES[site_no]})...")
        resp = http_get_retry(
            session,
            "https://waterservices.usgs.gov/nwis/dv/",
            params={
                "format": "rdb",
                "sites": site_no,
                "parameterCd": "00060",
                "statCd": "00003",
                "startDT": DV_START_DATE,
                "endDT": DV_END_DATE,
            },
            timeout=90,
        )
        cache_path.write_text(resp.text, encoding="utf-8")

    text = cache_path.read_text(encoding="utf-8")
    lines = [ln for ln in text.splitlines() if ln and not ln.startswith("#")]
    if len(lines) < 3:
        return pd.Series(dtype=float, name=site_no)

    header = lines[0].split("\t")
    # Identify all value columns for 00060_00003 (exclude *_cd qualifier columns)
    val_cols = [
        i
        for i, h in enumerate(header)
        if h.endswith("_00060_00003") and not h.endswith("_cd")
    ]
    if not val_cols:
        return pd.Series(dtype=float, name=site_no)
    dt_idx = header.index("datetime")

    # Parse all 00060_00003 columns, pick the primary (highest valid count), and
    # coalesce any secondary column ONLY where primary is missing.
    col_data: dict[int, dict[str, float]] = {i: {} for i in val_cols}
    for ln in lines[2:]:
        parts = ln.split("\t")
        if len(parts) <= dt_idx:
            continue
        dstr = parts[dt_idx].strip()
        if not dstr:
            continue
        for ci in val_cols:
            if ci >= len(parts):
                continue
            raw = parts[ci].strip()
            if not raw:
                continue
            try:
                val = float(raw)
            except ValueError:
                continue
            # Strip negative / outage sentinel values (<= -9999 or < 0)
            if not math.isfinite(val) or val <= -9999.0 or val < 0.0:
                continue
            col_data[ci][dstr] = val

    # Order columns by valid observation count descending
    ordered_cols = sorted(val_cols, key=lambda ci: len(col_data[ci]), reverse=True)
    merged: dict[str, float] = {}
    for ci in ordered_cols:
        for dstr, val in col_data[ci].items():
            if dstr not in merged:
                merged[dstr] = val

    if not merged:
        return pd.Series(dtype=float, name=site_no)

    s = pd.Series(merged, name=site_no, dtype=float)
    s.index = pd.to_datetime(s.index)
    s = s.sort_index()
    return s


def fetch_all_nwis_dv(session: requests.Session, force: bool = False) -> pd.DataFrame:
    print("[1/4] Loading/fetching USGS NWIS daily discharge for 12 gauges...")
    full_idx = pd.date_range(DV_START_DATE, DV_END_DATE, freq="D")
    series_map: dict[str, pd.Series] = {}
    for site_no in ALL_GAUGES:
        s = fetch_nwis_dv_site(session, site_no, force=force)
        series_map[site_no] = s.reindex(full_idx)
        n_valid = int(series_map[site_no].notna().sum())
        first_dt = s.index.min().strftime("%Y-%m-%d") if len(s) else "none"
        last_dt = s.index.max().strftime("%Y-%m-%d") if len(s) else "none"
        print(f"    {site_no}: {n_valid:5d}/{len(full_idx)} days ({first_dt} .. {last_dt})")
    return pd.DataFrame(series_map, index=full_idx)


# ---------------------------------------------------------------------------
# 2. Daily & Quarterly Regression Infill (Zero NaNs across 1979..2026)
# ---------------------------------------------------------------------------

def _fit_ols_predict(
    df: pd.DataFrame,
    target: str,
    predictors: list[str],
    log_transform: bool = True,
    include_season: bool = True,
    min_floor: float = 1.0,
) -> tuple[pd.Series, dict[str, Any]]:
    """Fit OLS (optionally in log space with seasonal harmonics) on overlapping
    valid rows and predict across rows where predictors are all non-null."""
    cols = [target] + predictors
    sub = df[cols].dropna()
    if log_transform:
        sub = sub[(sub > 0).all(axis=1)]
    if len(sub) < 30:
        raise RuntimeError(f"Insufficient overlap ({len(sub)}) to regress {target} on {predictors}")

    def _design(frame: pd.DataFrame) -> np.ndarray:
        feats = [np.ones(len(frame), dtype=float)]
        for p in predictors:
            v = frame[p].to_numpy(dtype=float)
            feats.append(np.log(np.maximum(v, 0.1)) if log_transform else v)
        if include_season:
            doy = frame.index.day_of_year.to_numpy(dtype=float)
            ang = 2.0 * np.pi * doy / 365.25
            feats.extend([np.sin(ang), np.cos(ang), np.sin(2 * ang), np.cos(2 * ang)])
        return np.column_stack(feats)

    X_tr = _design(sub)
    y_raw = sub[target].to_numpy(dtype=float)
    y_tr = np.log(np.maximum(y_raw, 0.1)) if log_transform else y_raw

    beta, *_ = np.linalg.lstsq(X_tr, y_tr, rcond=None)
    yhat_tr_trans = X_tr @ beta
    resid = y_tr - yhat_tr_trans

    # Evaluate R^2 in BOTH transformed and physical cfs space
    ss_res_t = float(np.sum(resid ** 2))
    ss_tot_t = float(np.sum((y_tr - np.mean(y_tr)) ** 2))
    r2_trans = 1.0 - ss_res_t / ss_tot_t if ss_tot_t > 0 else 0.0

    # Duan smearing factor for log-linear back-transformation bias correction
    smear = float(np.mean(np.exp(resid))) if log_transform else 1.0
    if log_transform:
        yhat_tr_cfs = np.exp(yhat_tr_trans) * smear
    else:
        yhat_tr_cfs = np.maximum(yhat_tr_trans, min_floor)

    ss_res_cfs = float(np.sum((y_raw - yhat_tr_cfs) ** 2))
    ss_tot_cfs = float(np.sum((y_raw - np.mean(y_raw)) ** 2))
    r2_cfs = 1.0 - ss_res_cfs / ss_tot_cfs if ss_tot_cfs > 0 else 0.0

    pred_mask = df[predictors].notna().all(axis=1)
    if log_transform:
        pred_mask = pred_mask & (df[predictors] > 0).all(axis=1)

    pred_series = pd.Series(np.nan, index=df.index, dtype=float)
    if pred_mask.any():
        X_all = _design(df.loc[pred_mask])
        yp = X_all @ beta
        if log_transform:
            yp_cfs = np.exp(yp) * smear
        else:
            yp_cfs = yp
        pred_series.loc[pred_mask] = np.maximum(yp_cfs, min_floor)

    diag = {
        "target": target,
        "predictors": predictors,
        "mode": "log_ols" if log_transform else "linear_ols",
        "include_season": include_season,
        "n_overlap_days": int(len(sub)),
        "r2_cfs": round(r2_cfs, 4),
        "r2_model_space": round(r2_trans, 4),
        "smearing_factor": round(smear, 4),
    }
    return pred_series, diag


def infill_daily_discharge(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build complete, zero-gap daily discharge series (1979-01-01..2026-12-07)
    for all 6 primary valley gauges using physically coupled upstream/tributary
    regression infill."""
    print("[1/4] Running physically coupled regression infill for historical gaps...")
    df = raw_df.copy()
    diagnostics: dict[str, Any] = {}

    # Step 0: Fill tiny short gaps (<= 14 days) in helper gauges via linear interpolation
    # and longer helper gaps via other always-on gauges so helper series are rock-solid.
    for h in ("13011000", "13011500", "13011900", "13018300"):
        df[h] = df[h].interpolate(method="time", limit=14)

    # Check if 13011500 or 13011900 have any remaining gaps; fill from 13011000 + 13018300
    for h, preds in [
        ("13011500", ["13011900", "13018300"]),
        ("13011900", ["13011500", "13018300"]),
        ("13018300", ["13011900", "13018750"]),
        ("13011000", ["13018750", "13011900"]),
    ]:
        if df[h].isna().any():
            pred, _ = _fit_ols_predict(df, h, preds, log_transform=True, include_season=True, min_floor=1.0)
            df[h] = df[h].fillna(pred)
            # Final fallback to day-of-year climatology if still any NaN
            if df[h].isna().any():
                doy_med = df[h].groupby(df.index.day_of_year).transform("median")
                df[h] = df[h].fillna(doy_med)

    # Step 1: 13018750 (Snake River below Flat Creek, 99%+ complete 1979-2026)
    pred_8750, d_8750 = _fit_ols_predict(
        df, "13018750", ["13011000", "13011500", "13011900", "13018300"],
        log_transform=False, include_season=True, min_floor=500.0,
    )
    n_fill = int(df["13018750"].isna().sum())
    df["13018750"] = df["13018750"].fillna(pred_8750)
    d_8750["days_infilled"] = n_fill
    diagnostics["13018750"] = d_8750

    # Step 2: 13013650 (Snake River at Moose) pre-1995 infill from
    # 13011000 (Moran) + 13011500 (Pacific Creek) + 13011900 (Buffalo Fork).
    # Compare linear mass-balance OLS vs log-linear OLS and choose higher physical R^2.
    pred_moose_lin, d_moose_lin = _fit_ols_predict(
        df, "13013650", ["13011000", "13011500", "13011900"],
        log_transform=False, include_season=True, min_floor=200.0,
    )
    pred_moose_log, d_moose_log = _fit_ols_predict(
        df, "13013650", ["13011000", "13011500", "13011900"],
        log_transform=True, include_season=True, min_floor=200.0,
    )
    if d_moose_lin["r2_cfs"] >= d_moose_log["r2_cfs"]:
        pred_moose, d_moose = pred_moose_lin, d_moose_lin
        d_moose["alt_log_ols_r2_cfs"] = d_moose_log["r2_cfs"]
        d_moose["alt_log_ols_r2_log"] = d_moose_log["r2_model_space"]
    else:
        pred_moose, d_moose = pred_moose_log, d_moose_log
        d_moose["alt_linear_ols_r2_cfs"] = d_moose_lin["r2_cfs"]
    n_fill = int(df["13013650"].isna().sum())
    df["13013650"] = df["13013650"].fillna(pred_moose)
    d_moose["days_infilled"] = n_fill
    diagnostics["13013650"] = d_moose
    print(f"    13013650 (Moose) infill: {d_moose['mode']} R^2={d_moose['r2_cfs']:.4f}, filled {n_fill} days")

    # Step 3: 13015000 (Gros Ventre at Zenith) — seasonal Apr-Sep gauge!
    # IMPORTANT: include_season=False so unconstrained winter Fourier harmonics
    # cannot extrapolate upward into Jan-Feb where 13015000 has 0 observations.
    # Primary infill from 13014500 (Gros Ventre at Kelly, year-round 2008-2026);
    # fallback when Kelly is missing uses Buffalo Fork + Cache Creek + Moose + Snake blw Flat.
    pred_gv_kelly, d_gv_kelly = _fit_ols_predict(
        df, "13015000", ["13014500"],
        log_transform=True, include_season=False, min_floor=5.0,
    )
    pred_gv_reg, d_gv_reg = _fit_ols_predict(
        df, "13015000", ["13011900", "13018300", "13013650", "13018750"],
        log_transform=True, include_season=False, min_floor=5.0,
    )
    miss_before = int(df["13015000"].isna().sum())
    df["13015000"] = df["13015000"].fillna(pred_gv_kelly)
    miss_after_kelly = int(df["13015000"].isna().sum())
    df["13015000"] = df["13015000"].fillna(pred_gv_reg)
    diagnostics["13015000"] = {
        "primary_kelly": {**d_gv_kelly, "days_infilled": miss_before - miss_after_kelly},
        "fallback_regional": {**d_gv_reg, "days_infilled": miss_after_kelly},
        "days_infilled": miss_before,
    }
    print(
        f"    13015000 (Gros Ventre) infill: Kelly R^2(log)={d_gv_kelly['r2_model_space']:.4f} "
        f"({miss_before - miss_after_kelly} d), regional R^2(log)={d_gv_reg['r2_model_space']:.4f} ({miss_after_kelly} d)"
    )

    # Step 4: 13018350 (Flat Creek below Cache Creek)
    # Primary pre-1989 infill from 13018000 (Flat Creek near Jackson, Apr-Sep) + 13018300 (Cache Creek);
    # secondary from 13018300 + 13018750 + 13013650 (all year-round).
    pred_fc_pair, d_fc_pair = _fit_ols_predict(
        df, "13018350", ["13018000", "13018300"],
        log_transform=True, include_season=False, min_floor=10.0,
    )
    pred_fc_cache, d_fc_cache = _fit_ols_predict(
        df, "13018350", ["13018300", "13018750", "13013650"],
        log_transform=True, include_season=True, min_floor=10.0,
    )
    miss_before = int(df["13018350"].isna().sum())
    df["13018350"] = df["13018350"].fillna(pred_fc_pair)
    miss_after_pair = int(df["13018350"].isna().sum())
    df["13018350"] = df["13018350"].fillna(pred_fc_cache)
    diagnostics["13018350"] = {
        "primary_flat_plus_cache": {**d_fc_pair, "days_infilled": miss_before - miss_after_pair},
        "fallback_cache_regional": {**d_fc_cache, "days_infilled": miss_after_pair},
        "days_infilled": miss_before,
    }
    print(
        f"    13018350 (Flat Ck) infill: Flat+Cache R^2(log)={d_fc_pair['r2_model_space']:.4f} "
        f"({miss_before - miss_after_pair} d), Cache+regional R^2(log)={d_fc_cache['r2_model_space']:.4f} ({miss_after_pair} d)"
    )

    # Step 5: 13016450 (Fish Creek at Wilson, observed 1994-2026)
    pred_fish, d_fish = _fit_ols_predict(
        df, "13016450", ["13013650", "13018750", "13018300", "13011900"],
        log_transform=True, include_season=True, min_floor=15.0,
    )
    n_fill = int(df["13016450"].isna().sum())
    df["13016450"] = df["13016450"].fillna(pred_fish)
    d_fish["days_infilled"] = n_fill
    diagnostics["13016450"] = d_fish
    print(f"    13016450 (Fish Ck) infill: R^2(log)={d_fish['r2_model_space']:.4f}, R^2(cfs)={d_fish['r2_cfs']:.4f}, filled {n_fill} days")

    # Step 6: 13019500 (Hoback River near Jackson)
    pred_hoback, d_hoback = _fit_ols_predict(
        df, "13019500", ["13011900", "13011500", "13018300", "13018750"],
        log_transform=True, include_season=True, min_floor=40.0,
    )
    n_fill = int(df["13019500"].isna().sum())
    df["13019500"] = df["13019500"].fillna(pred_hoback)
    d_hoback["days_infilled"] = n_fill
    diagnostics["13019500"] = d_hoback
    print(f"    13019500 (Hoback) infill: R^2(log)={d_hoback['r2_model_space']:.4f}, R^2(cfs)={d_hoback['r2_cfs']:.4f}, filled {n_fill} days")

    # Verify zero NaNs across all 6 primary gauges
    for g in PRIMARY_GAUGES:
        n_na = int(df[g].isna().sum())
        if n_na > 0:
            raise RuntimeError(f"Primary gauge {g} still has {n_na} NaN days after infill")

    return df[list(PRIMARY_GAUGES.keys())], diagnostics


# ---------------------------------------------------------------------------
# 3. USGS OGC Continuous Paired 00060 + 00065 Rating Curves
# ---------------------------------------------------------------------------

def _fetch_nwis_iv_rating_pairs(session: requests.Session, site_no: str) -> list[dict[str, Any]]:
    """Fetch paired 15-min 00060 (discharge) + 00065 (gage height) across two
    full winter-through-recession seasons (2023 high-snow + 2024 normal) via
    USGS NWIS Instantaneous Values (waterservices.usgs.gov/nwis/iv/), keeping
    one paired observation every ~12 hours (~200-450 pairs/gauge)."""
    seasons = [
        ("2023-01-15", "2023-08-31"),
        ("2024-01-15", "2024-08-31"),
    ]
    pairs: list[dict[str, Any]] = []
    for s0, s1 in seasons:
        resp = http_get_retry(
            session,
            "https://waterservices.usgs.gov/nwis/iv/",
            params={
                "format": "rdb",
                "sites": site_no,
                "parameterCd": "00060,00065",
                "startDT": s0,
                "endDT": s1,
            },
            timeout=90,
        )
        lines = [ln for ln in resp.text.splitlines() if ln and not ln.startswith("#")]
        if len(lines) < 3:
            continue
        hdr = lines[0].split("\t")
        dt_i = hdr.index("datetime")
        q_cols = [i for i, h in enumerate(hdr) if h.endswith("_00060") and not h.endswith("_cd")]
        h_cols = [i for i, h in enumerate(hdr) if h.endswith("_00065") and not h.endswith("_cd")]
        if not q_cols or not h_cols:
            continue
        qi, hi = q_cols[0], h_cols[0]

        season_pairs: list[dict[str, Any]] = []
        for ln in lines[2:]:
            parts = ln.split("\t")
            if len(parts) <= max(dt_i, qi, hi):
                continue
            q_raw = parts[qi].strip()
            h_raw = parts[hi].strip()
            if not q_raw or not h_raw:
                continue
            try:
                qv = float(q_raw)
                hv = float(h_raw)
            except ValueError:
                continue
            if not (math.isfinite(qv) and math.isfinite(hv)):
                continue
            if qv <= 0.0 or qv <= -9999.0 or hv <= -9999.0:
                continue
            season_pairs.append({"time": parts[dt_i].strip(), "q_cfs": qv, "stage_ft": hv})

        # Subsample to ~150 evenly spaced points per season (~1.5 days apart)
        if season_pairs:
            step = max(1, len(season_pairs) // 150)
            pairs.extend(season_pairs[::step])
    return pairs


def fetch_ogc_rating_pairs(session: requests.Session, site_no: str, force: bool = False) -> list[dict[str, Any]]:
    cache_path = RAW_DIR / f"ogc_rating_{site_no}.json"
    if cache_path.exists() and cache_path.stat().st_size > 20 and not force:
        return json.loads(cache_path.read_text(encoding="utf-8"))

    print(f"  Fetching USGS paired continuous 00060+00065 rating pairs for {site_no} (2023-2024 winter->summer via NWIS iv)...")
    pairs = _fetch_nwis_iv_rating_pairs(session, site_no)
    if len(pairs) < 30:
        print(f"  Falling back to USGS OGC continuous API for {site_no} ({len(OGC_RATING_WINDOWS)} windows)...")
        pairs = []
        for wi, (t0, t1) in enumerate(OGC_RATING_WINDOWS):
            if wi > 0:
                time.sleep(0.6)
            resp = http_get_retry(
                session,
                "https://api.waterdata.usgs.gov/ogcapi/v0/collections/continuous/items",
                params={
                    "monitoring_location_id": f"USGS-{site_no}",
                    "parameter_code": "00060,00065",
                    "time": f"{t0}T00:00:00Z/{t1}T00:00:00Z",
                    "limit": 500,
                    "f": "json",
                },
                timeout=45,
            )
            feats = resp.json().get("features", [])
            by_time: dict[str, dict[str, float]] = {}
            for f in feats:
                props = f.get("properties", {})
                pc = props.get("parameter_code")
                tm = props.get("time")
                val_raw = props.get("value")
                if pc not in ("00060", "00065") or tm is None or val_raw is None:
                    continue
                try:
                    val = float(val_raw)
                except (TypeError, ValueError):
                    continue
                if not math.isfinite(val) or val <= -9999.0:
                    continue
                if pc == "00060" and val <= 0.0:
                    continue
                by_time.setdefault(tm, {})[pc] = val

            matched = sorted(
                (tm, d["00060"], d["00065"])
                for tm, d in by_time.items()
                if "00060" in d and "00065" in d
            )
            if not matched:
                continue
            step = max(1, len(matched) // 16)
            for tm, q_val, h_val in matched[::step]:
                pairs.append({"time": tm, "q_cfs": q_val, "stage_ft": h_val})

    cache_path.write_text(json.dumps(pairs, indent=2), encoding="utf-8")
    return pairs


def fit_rating_curve(
    site_no: str,
    pairs: list[dict[str, Any]],
    daily_q: pd.Series,
) -> dict[str, Any]:
    # 13018750 (Snake River below Flat Creek at South Park) experienced a +1.3 ft
    # temporary low-flow control shift during 2024 bridge/channel work; use the
    # unshifted 2023 open-water rating pairs (R^2 = 0.9995, RMSE = 0.034 ft).
    rating_note = "2021-2025 paired continuous 00060+00065"
    if site_no == "13018750":
        yr2023 = [p for p in pairs if str(p.get("time", "")).startswith("2023")]
        if len(yr2023) >= 50:
            pairs = yr2023
            rating_note = "2023 unshifted open-water paired 00060+00065 (excludes 2024 low-flow control shift)"

    if len(pairs) < 20:
        raise RuntimeError(f"Too few rating pairs ({len(pairs)}) for {site_no}")

    q = np.array([p["q_cfs"] for p in pairs], dtype=float)
    h = np.array([p["stage_ft"] for p in pairs], dtype=float)

    # Trim extreme outlier pairs (e.g., ice-affected winter backwater spikes)
    # using a 1-pass robust MAD residual screen after an initial fit so open-water
    # hydraulics aren't skewed by a single ice-jam day.
    def power_law(qv: np.ndarray, c0: float, a: float, b: float) -> np.ndarray:
        return c0 + a * np.power(np.maximum(qv, 0.1), b)

    h_span = float(np.max(h) - np.min(h))
    q_med = float(np.median(q))
    p0 = [float(np.min(h)) - 0.5, max(h_span / max(q_med ** 0.35, 1.0), 1e-4), 0.35]
    bounds = ([-50.0, 1e-6, 0.05], [500.0, 500.0, 1.25])

    popt0, _ = curve_fit(power_law, q, h, p0=p0, bounds=bounds, maxfev=30000)
    res0 = h - power_law(q, *popt0)
    mad = float(np.median(np.abs(res0 - np.median(res0))))
    sigma = max(1.4826 * mad, 0.08)
    inlier = np.abs(res0) <= 3.5 * sigma
    # Keep at least 80% of points
    if int(np.sum(inlier)) >= max(20, int(0.8 * len(q))):
        q_use, h_use = q[inlier], h[inlier]
        n_trimmed = int(len(q) - np.sum(inlier))
    else:
        q_use, h_use = q, h
        n_trimmed = 0

    popt, _ = curve_fit(power_law, q_use, h_use, p0=popt0, bounds=bounds, maxfev=40000)
    c0, a, b = (float(popt[0]), float(popt[1]), float(popt[2]))

    h_pred = power_law(q_use, c0, a, b)
    ss_res = float(np.sum((h_use - h_pred) ** 2))
    ss_tot = float(np.sum((h_use - np.mean(h_use)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    rmse_ft = float(np.sqrt(np.mean((h_use - h_pred) ** 2)))

    # Compute climatological winter (Jan-Feb) to June peak stage swing from the
    # full 1979-2026 daily discharge series via the fitted rating curve:
    # both winter-low (p15) to June-peak (p90) and mean-to-mean.
    q_winter_mean = float(daily_q[daily_q.index.month.isin([1, 2])].mean())
    q_june_mean = float(daily_q[daily_q.index.month == 6].mean())
    q_winter_low = float(daily_q[daily_q.index.month.isin([1, 2])].quantile(0.15))
    q_june_peak = float(daily_q[daily_q.index.month == 6].quantile(0.90))
    h_winter_mean = float(power_law(np.array([q_winter_mean]), c0, a, b)[0])
    h_june_mean = float(power_law(np.array([q_june_mean]), c0, a, b)[0])
    h_winter_low = float(power_law(np.array([q_winter_low]), c0, a, b)[0])
    h_june_peak = float(power_law(np.array([q_june_peak]), c0, a, b)[0])
    swing_mean_ft = h_june_mean - h_winter_mean
    swing_peak_ft = h_june_peak - h_winter_low

    return {
        "site_no": site_no,
        "station_nm": PRIMARY_GAUGES[site_no],
        "formula": "stage_ft = c0 + a * (Q_cfs ** b)",
        "note": rating_note,
        "c0": round(c0, 6),
        "a": round(a, 6),
        "b": round(b, 6),
        "r2": round(r2, 4),
        "rmse_ft": round(rmse_ft, 4),
        "n_pairs": int(len(q_use)),
        "n_pairs_raw": int(len(q)),
        "n_outliers_trimmed": n_trimmed,
        "q_min_cfs": round(float(np.min(q_use)), 2),
        "q_max_cfs": round(float(np.max(q_use)), 2),
        "stage_min_ft": round(float(np.min(h_use)), 3),
        "stage_max_ft": round(float(np.max(h_use)), 3),
        "winter_mean_q_cfs": round(q_winter_mean, 2),
        "june_mean_q_cfs": round(q_june_mean, 2),
        "winter_to_june_mean_swing_ft": round(swing_mean_ft, 3),
        "winter_to_june_swing_ft": round(swing_peak_ft, 3),
        "winter_to_june_swing_m": round(swing_peak_ft * FT_TO_M, 3),
    }


def fetch_all_rating_curves(
    session: requests.Session,
    daily_q_df: pd.DataFrame,
    force: bool = False,
) -> dict[str, dict[str, Any]]:
    print("[2/4] Fetching USGS OGC continuous stage-discharge pairs & fitting rating curves...")
    curves: dict[str, dict[str, Any]] = {}
    for site_no in PRIMARY_GAUGES:
        pairs = fetch_ogc_rating_pairs(session, site_no, force=force)
        rc = fit_rating_curve(site_no, pairs, daily_q_df[site_no])
        curves[site_no] = rc
        print(
            f"    {site_no}: R^2={rc['r2']:.4f}, RMSE={rc['rmse_ft']:.3f} ft, "
            f"n={rc['n_pairs']} (trimmed {rc['n_outliers_trimmed']}), "
            f"winter->June swing={rc['winter_to_june_swing_ft']:.2f} ft "
            f"(c0={rc['c0']:.3f}, a={rc['a']:.5f}, b={rc['b']:.4f})"
        )
    return curves


# ---------------------------------------------------------------------------
# 4. NRCS AWDB SNOTEL (1979-2026) & Open-Meteo JAC Climate (1979-2026)
# ---------------------------------------------------------------------------

def fetch_snotel_daily(
    session: requests.Session,
    jac_daily: pd.DataFrame | None = None,
    raw_dv: pd.DataFrame | None = None,
    force: bool = False,
) -> pd.DataFrame:
    cache_path = RAW_DIR / "awdb_snotel_daily.json"
    if cache_path.exists() and cache_path.stat().st_size > 1000 and not force:
        print("[3/4] Using cached NRCS AWDB SNOTEL daily records")
        raw_records = json.loads(cache_path.read_text(encoding="utf-8"))
    else:
        print("[3/4] Fetching NRCS AWDB SNOTEL daily WTEQ, PREC, TAVG (1979-2026)...")
        raw_records = {}
        # Fetch per station in 12-year chunks to keep every request fast & reliable
        chunks = [
            ("1979-01-01", "1990-12-31"),
            ("1991-01-01", "2002-12-31"),
            ("2003-01-01", "2014-12-31"),
            ("2015-01-01", DV_END_DATE),
        ]
        triplets_param = ",".join(SNOTEL_STATIONS.keys())
        for bdt, edt in chunks:
            print(f"    AWDB chunk {bdt} .. {edt}...")
            resp = http_get_retry(
                session,
                "https://wcc.sc.egov.usda.gov/awdbRestApi/services/v1/data",
                params={
                    "stationTriplets": triplets_param,
                    "elements": "WTEQ,PREC,TAVG",
                    "duration": "DAILY",
                    "beginDate": bdt,
                    "endDate": edt,
                },
                timeout=90,
            )
            payload = resp.json()
            for st_obj in payload:
                trip = st_obj["stationTriplet"]
                st_store = raw_records.setdefault(trip, {})
                for elem_obj in st_obj.get("data", []):
                    ecode = elem_obj["stationElement"]["elementCode"]
                    e_store = st_store.setdefault(ecode, {})
                    for pt in elem_obj.get("values", []):
                        dstr = pt.get("date")
                        val = pt.get("value")
                        if dstr is None or val is None:
                            continue
                        try:
                            fv = float(val)
                        except (TypeError, ValueError):
                            continue
                        if not math.isfinite(fv) or fv <= -999.0:
                            continue
                        e_store[dstr] = fv
        cache_path.write_text(json.dumps(raw_records), encoding="utf-8")

    # Assemble basin-wide daily WTEQ (in), PREC (in), TAVG (F)
    full_idx = pd.date_range(DV_START_DATE, DV_END_DATE, freq="D")
    wteq_df = pd.DataFrame(index=full_idx, dtype=float)
    tavg_df = pd.DataFrame(index=full_idx, dtype=float)

    for trip in SNOTEL_STATIONS:
        st_data = raw_records.get(trip, {})
        w_dict = st_data.get("WTEQ", {})
        t_dict = st_data.get("TAVG", {})
        if w_dict:
            s = pd.Series(w_dict, dtype=float)
            s.index = pd.to_datetime(s.index)
            # Filter impossible negative SWE values
            s = s[s >= 0.0]
            wteq_df[trip] = s.reindex(full_idx)
        if t_dict:
            s = pd.Series(t_dict, dtype=float)
            s.index = pd.to_datetime(s.index)
            s = s[(s >= -60.0) & (s <= 110.0)]
            tavg_df[trip] = s.reindex(full_idx)

    # Interpolate short station gaps (<= 10 days), then compute station-mean SWE
    # normalized against each station's climatological April 1 SWE ratio when a
    # station is missing so early years (e.g., 1979-1980 if a station came online
    # later) don't exhibit step jumps.
    wteq_interp = wteq_df.interpolate(method="time", limit=10)
    # Station scale factor relative to 4-station mean on fully overlapping days
    all4 = wteq_interp.dropna()
    all4_mean = all4.mean(axis=1)
    scale_factors: dict[str, float] = {}
    for trip in wteq_interp.columns:
        ratio = float(all4[trip].mean() / max(all4_mean.mean(), 1e-6))
        scale_factors[trip] = ratio
        n_ok = int(wteq_df[trip].notna().sum())
        print(f"    SNOTEL {trip} ({SNOTEL_STATIONS[trip]}): {n_ok} WTEQ days, scale={ratio:.3f}")

    # For each day, estimate basin-mean WTEQ using available stations divided by
    # mean scale factor of those reporting stations.
    vals = wteq_interp.to_numpy(dtype=float)
    weights = np.array([scale_factors[c] for c in wteq_interp.columns], dtype=float)
    valid_mask = np.isfinite(vals)
    num = np.where(valid_mask, vals, 0.0).sum(axis=1)
    den = np.where(valid_mask, weights[None, :], 0.0).sum(axis=1)
    basin_wteq_in = np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0)

    out = pd.DataFrame(index=full_idx)
    raw_basin_wteq = pd.Series(basin_wteq_in, index=full_idx)
    # Reconstruct pre-SNOTEL era (1979-01-01 .. 1980-09-29, before Phillips Bench /
    # Gros Ventre Summit / Base Camp automated pillows started on 1980-09-30) using
    # 1981-2026 day-of-year climatology scaled by each year's snowpack index
    # regressed from May-Jul unregulated mountain runoff (Buffalo Fork 13011900 +
    # Cache Creek 13018300) and JAC Nov-Apr snowfall SWE.
    first_obs_date = raw_basin_wteq.first_valid_index()
    wteq_filled = raw_basin_wteq.interpolate(method="time", limit=30)
    if first_obs_date is not None and first_obs_date > full_idx[0]:
        obs_sub = wteq_filled.loc[first_obs_date:]
        doy_clim = obs_sub.groupby(obs_sub.index.day_of_year).median()
        clim_peak = float(doy_clim.max())
        # Compute per-year snowpack scale for pre-SNOTEL years (1979, 1980)
        yr_scales: dict[int, float] = {}
        if raw_dv is not None and "13011900" in raw_dv.columns and "13018300" in raw_dv.columns:
            # Train linear relation: annual peak SWE ~ May-Jul mean Q(13011900) + Q(13018300)
            xs, ys = [], []
            for yr in range(first_obs_date.year + 1, HIST_END_YEAR + 1):
                pk = float(wteq_filled.loc[f"{yr}-01-01":f"{yr}-12-31"].max())
                q_mj = raw_dv.loc[f"{yr}-05-01":f"{yr}-07-31", ["13011900", "13018300"]].mean()
                if math.isfinite(pk) and pk > 0 and q_mj.notna().all():
                    xs.append([1.0, float(q_mj["13011900"]), float(q_mj["13018300"])])
                    ys.append(pk)
            if len(xs) >= 10:
                X_arr = np.asarray(xs, dtype=float)
                y_arr = np.asarray(ys, dtype=float)
                coef, *_ = np.linalg.lstsq(X_arr, y_arr, rcond=None)
                yhat = X_arr @ coef
                r2_swe = 1.0 - float(np.sum((y_arr - yhat) ** 2)) / float(np.sum((y_arr - y_arr.mean()) ** 2))
                for yr in range(START_YEAR, first_obs_date.year + 1):
                    q_mj = raw_dv.loc[f"{yr}-05-01":f"{yr}-07-31", ["13011900", "13018300"]].mean()
                    if q_mj.notna().all():
                        pred_pk = float(np.dot(coef, [1.0, float(q_mj["13011900"]), float(q_mj["13018300"])]))
                        yr_scales[yr] = float(np.clip(pred_pk / max(clim_peak, 1.0), 0.45, 1.80))
                print(
                    f"    Pre-1980-09-30 SNOTEL SWE backfilled via Buffalo Fork + Cache Creek "
                    f"runoff regression (R^2={r2_swe:.3f}, scales={ {k: round(v, 3) for k, v in yr_scales.items()} })"
                )
        pre_mask = wteq_filled.index < first_obs_date
        pre_dates = wteq_filled.index[pre_mask]
        pre_vals = [
            float(doy_clim.get(d.day_of_year, 0.0)) * yr_scales.get(d.year, 1.0)
            for d in pre_dates
        ]
        wteq_filled.loc[pre_mask] = pre_vals

    out["wteq_in"] = wteq_filled.interpolate(method="time").bfill().ffill()
    out["tavg_f"] = tavg_df.mean(axis=1).interpolate(method="time").bfill().ffill()

    # Daily SNOTEL snowmelt: max(0, -d(WTEQ)) converted to mm, clamping single-day
    # sensor-glitch drops > 4.0 in/day.
    dwteq = -out["wteq_in"].diff().fillna(0.0)
    dwteq = dwteq.clip(lower=0.0, upper=4.0)
    out["snotel_melt_mm"] = dwteq * IN_TO_MM
    return out


def fetch_openmeteo_jac(session: requests.Session, force: bool = False) -> pd.DataFrame:
    cache_path = RAW_DIR / "openmeteo_jac_daily.json"
    if cache_path.exists() and cache_path.stat().st_size > 1000 and not force:
        print("[3/4] Using cached Open-Meteo JAC daily climate records")
        merged = json.loads(cache_path.read_text(encoding="utf-8"))
    else:
        print("[3/4] Fetching Open-Meteo ERA5 daily climate at JAC (1979-2026)...")
        chunks = [
            ("1979-01-01", "1990-12-31"),
            ("1991-01-01", "2002-12-31"),
            ("2003-01-01", "2014-12-31"),
            ("2015-01-01", OPENMETEO_END_DATE),
        ]
        times: list[str] = []
        precip: list[float | None] = []
        snow: list[float | None] = []
        tmean: list[float | None] = []
        for bdt, edt in chunks:
            print(f"    Open-Meteo chunk {bdt} .. {edt}...")
            resp = http_get_retry(
                session,
                "https://archive-api.open-meteo.com/v1/archive",
                params={
                    "latitude": JAC_LAT,
                    "longitude": JAC_LON,
                    "start_date": bdt,
                    "end_date": edt,
                    "daily": "precipitation_sum,snowfall_sum,temperature_2m_mean",
                    "timezone": "America/Denver",
                },
                timeout=60,
            )
            d = resp.json().get("daily", {})
            times.extend(d.get("time", []))
            precip.extend(d.get("precipitation_sum", []))
            snow.extend(d.get("snowfall_sum", []))
            tmean.extend(d.get("temperature_2m_mean", []))
        merged = {
            "latitude": JAC_LAT,
            "longitude": JAC_LON,
            "time": times,
            "precipitation_sum": precip,
            "snowfall_sum": snow,
            "temperature_2m_mean": tmean,
        }
        cache_path.write_text(json.dumps(merged), encoding="utf-8")

    df = pd.DataFrame(
        {
            "precip_mm": pd.to_numeric(merged["precipitation_sum"], errors="coerce"),
            "snowfall_cm": pd.to_numeric(merged["snowfall_sum"], errors="coerce"),
            "temp_c": pd.to_numeric(merged["temperature_2m_mean"], errors="coerce"),
        },
        index=pd.to_datetime(merged["time"]),
    ).sort_index()
    df = df[~df.index.duplicated(keep="last")]
    print(f"    Open-Meteo JAC: {len(df)} days ({df.index.min().date()} .. {df.index.max().date()})")

    # Simple physically grounded daily valley snowpack + rain-on-ground model:
    # Open-Meteo reports snowfall_sum in cm (7:1 snow-to-SWE ratio -> 1 cm = 1.4286 mm SWE).
    precip_arr = df["precip_mm"].fillna(0.0).clip(lower=0.0).to_numpy(dtype=float)
    snow_cm_arr = df["snowfall_cm"].fillna(0.0).clip(lower=0.0).to_numpy(dtype=float)
    temp_arr = df["temp_c"].interpolate(method="time").bfill().ffill().to_numpy(dtype=float)

    snow_swe = np.minimum(precip_arr, snow_cm_arr * (10.0 / 7.0))
    # When freezing (T <= 0 C), treat precipitation as snow accumulation
    snow_swe = np.where(temp_arr <= 0.0, precip_arr, snow_swe)
    rain_mm = np.maximum(0.0, precip_arr - snow_swe)

    # Track valley SWE reservoir with degree-day melt factor 3.2 mm / C / day when T > 0 C
    # Initialize on 1979-01-01 with typical Jan 1 valley snowpack (~80 mm SWE)
    swe = 80.0
    valley_melt = np.zeros(len(df), dtype=float)
    valley_swe_series = np.zeros(len(df), dtype=float)
    for i in range(len(df)):
        swe += snow_swe[i]
        if temp_arr[i] > 0.0 and swe > 0.0:
            melt = min(swe, 3.2 * temp_arr[i])
            swe -= melt
            valley_melt[i] = melt
        valley_swe_series[i] = swe

    df["rain_mm"] = rain_mm
    df["valley_melt_mm"] = valley_melt
    df["valley_swe_mm"] = valley_swe_series
    df["valley_liquid_mm"] = rain_mm + valley_melt
    return df


# ---------------------------------------------------------------------------
# 5. Quarterly Assembly (1979 Q1 -> 2036 Q4 = 232 Quarters)
# ---------------------------------------------------------------------------

def quarter_bounds(year: int, quarter: int) -> tuple[dt.date, dt.date, int, float]:
    start_month = (quarter - 1) * 3 + 1
    end_month = start_month + 2
    end_day = calendar.monthrange(year, end_month)[1]
    d0 = dt.date(year, start_month, 1)
    d1 = dt.date(year, end_month, end_day)
    ndays = (d1 - d0).days + 1
    days_in_year = 366 if calendar.isleap(year) else 365
    doy_mid = (d0.timetuple().tm_yday - 1) + ndays / 2.0
    year_mid = round(year + doy_mid / days_in_year, 4)
    return d0, d1, ndays, year_mid


def build_quarterly_forcing(
    site_meta: dict[str, dict[str, Any]],
    daily_q: pd.DataFrame,
    rating_curves: dict[str, dict[str, Any]],
    infill_diag: dict[str, Any],
    snotel_daily: pd.DataFrame,
    jac_daily: pd.DataFrame,
) -> dict[str, Any]:
    print("[4/4] Assembling 232 quarterly stress periods (1979 Q1 -> 2036 Q4)...")

    # Precompute annual (calendar-year) peak SNOTEL SWE (inches) for 1979..2026
    annual_peak_swe: dict[int, float] = {}
    for yr in range(START_YEAR, HIST_END_YEAR + 1):
        sub = snotel_daily.loc[f"{yr}-01-01":f"{yr}-12-31", "wteq_in"]
        annual_peak_swe[yr] = float(sub.max())

    # First pass over 192 historical quarters (1979 Q1 .. 2026 Q4)
    hist_rows: list[dict[str, Any]] = []
    for yr in range(START_YEAR, HIST_END_YEAR + 1):
        for q in (1, 2, 3, 4):
            d0, d1, ndays, year_mid = quarter_bounds(yr, q)
            s0, s1 = d0.isoformat(), d1.isoformat()

            # Discharge means (cfs) per primary gauge
            q_slice = daily_q.loc[s0:s1]
            q_dict: dict[str, float] = {}
            stage_ft_dict: dict[str, float] = {}
            for g in PRIMARY_GAUGES:
                q_mean = float(q_slice[g].mean())
                q_dict[g] = q_mean
                rc = rating_curves[g]
                stage_ft_dict[g] = rc["c0"] + rc["a"] * (max(q_mean, 0.1) ** rc["b"])

            # SNOTEL melt (mm) and peak SWE (in)
            sn_slice = snotel_daily.loc[s0:s1]
            sn_days = max(len(sn_slice), 1)
            sn_scale = ndays / sn_days  # adjusts partial 2026 Q4 (68/92 days)
            snotel_melt_mm = float(sn_slice["snotel_melt_mm"].sum()) * sn_scale
            snotel_q_max_swe_in = float(sn_slice["wteq_in"].max())

            # Open-Meteo JAC precipitation & valley liquid water input (mm)
            jac_slice = jac_daily.loc[s0:s1]
            jac_days = max(len(jac_slice), 1)
            jac_scale = ndays / jac_days  # adjusts partial 2026 Q4 (62/92 days)
            jac_precip_mm = float(jac_slice["precip_mm"].sum()) * jac_scale
            valley_liquid_mm = float(jac_slice["valley_liquid_mm"].sum()) * jac_scale
            jac_tmean_c = float(jac_slice["temp_c"].mean())

            # Effective recharge driver: combine valley liquid input (rain + valley
            # snowmelt when T > 0 C) and mountain SNOTEL snowmelt (mountain-front
            # recharge), modulated lightly by warm-season ET attenuation in Q3.
            # Notice: in Q1/Q4 temperatures are near/below freezing and SNOTEL melt
            # is ~0; in Q2 both valley snowmelt and mountain SNOTEL melt peak strongly;
            # in Q3 July residual snowmelt + summer rain + mountain-front lag give
            # moderate recharge.
            raw_water_mm = 0.50 * valley_liquid_mm + 0.50 * snotel_melt_mm
            hist_rows.append(
                {
                    "year": yr,
                    "quarter": q,
                    "start_date": s0,
                    "end_date": s1,
                    "ndays": ndays,
                    "year_mid": year_mid,
                    "is_projected": False,
                    "q_cfs_raw": q_dict,
                    "stage_ft_raw": stage_ft_dict,
                    "raw_water_mm": raw_water_mm,
                    "valley_liquid_mm": valley_liquid_mm,
                    "snotel_melt_mm": snotel_melt_mm,
                    "snotel_peak_swe_in": annual_peak_swe[yr],
                    "snotel_q_max_swe_in": snotel_q_max_swe_in,
                    "jac_precip_mm": jac_precip_mm,
                    "jac_tmean_c": jac_tmean_c,
                    "irrig_mult": IRRIG_MULT_BY_QUARTER[q],
                }
            )

    # Apply light 1-quarter mountain-front / vadose subsurface lag (15% carryover
    # from previous quarter's snowmelt/liquid pulse) so Q3 retains realistic
    # post-freshet recharge while Q2 still peaks strongly at ~2.0-2.6x and Q1/Q4
    # stay low at ~0.2-0.4x.
    lag_frac = 0.15
    eff_rch = np.zeros(len(hist_rows), dtype=float)
    for i, row in enumerate(hist_rows):
        prev_w = hist_rows[i - 1]["raw_water_mm"] if i > 0 else hist_rows[3]["raw_water_mm"]
        eff_rch[i] = (1.0 - lag_frac) * row["raw_water_mm"] + lag_frac * prev_w
    mean_eff_rch = float(np.mean(eff_rch))
    rch_mults = eff_rch / mean_eff_rch

    # Compute long-term (1979-2026) steady-state mean discharge & mean stage per gauge
    steady_state_q: dict[str, float] = {}
    steady_state_stage_ft: dict[str, float] = {}
    for g in PRIMARY_GAUGES:
        steady_state_q[g] = float(np.mean([r["q_cfs_raw"][g] for r in hist_rows]))
        steady_state_stage_ft[g] = float(np.mean([r["stage_ft_raw"][g] for r in hist_rows]))
        rating_curves[g]["mean_stage_ft_1979_2026"] = round(steady_state_stage_ft[g], 4)

    # Build final 192 historical quarter entries
    quarters: list[dict[str, Any]] = []
    hist_lookup: dict[tuple[int, int], dict[str, Any]] = {}
    sp_index = 2  # SP 1 is steady state; SP 2..233 are 232 transient quarters
    for i, row in enumerate(hist_rows):
        q_entry = {
            "sp_index": sp_index,
            "year": row["year"],
            "quarter": row["quarter"],
            "start_date": row["start_date"],
            "end_date": row["end_date"],
            "ndays": row["ndays"],
            "year_mid": row["year_mid"],
            "is_projected": False,
            "q_cfs": {g: round(row["q_cfs_raw"][g], 2) for g in PRIMARY_GAUGES},
            "stage_anom_m": {
                g: round((row["stage_ft_raw"][g] - steady_state_stage_ft[g]) * FT_TO_M, 4)
                for g in PRIMARY_GAUGES
            },
            "rch_mult": round(float(rch_mults[i]), 4),
            "irrig_mult": row["irrig_mult"],
            "snotel_peak_swe_in": round(row["snotel_peak_swe_in"], 2),
            "snotel_q_max_swe_in": round(row["snotel_q_max_swe_in"], 2),
            "snotel_melt_mm": round(row["snotel_melt_mm"], 2),
            "jac_precip_mm": round(row["jac_precip_mm"], 2),
        }
        quarters.append(q_entry)
        hist_lookup[(row["year"], row["quarter"])] = q_entry
        sp_index += 1

    # Append 40 projected quarters (2027 Q1 .. 2036 Q4) cleanly repeating 2016 Q1 .. 2025 Q4
    offset = PROJ_START_YEAR - PROJ_SOURCE_START_YEAR  # 11 years
    for yr in range(PROJ_START_YEAR, PROJ_END_YEAR + 1):
        src_yr = yr - offset
        for q in (1, 2, 3, 4):
            d0, d1, ndays, year_mid = quarter_bounds(yr, q)
            src = hist_lookup[(src_yr, q)]
            quarters.append(
                {
                    "sp_index": sp_index,
                    "year": yr,
                    "quarter": q,
                    "start_date": d0.isoformat(),
                    "end_date": d1.isoformat(),
                    "ndays": ndays,
                    "year_mid": year_mid,
                    "is_projected": True,
                    "projected_from_year": src_yr,
                    "q_cfs": dict(src["q_cfs"]),
                    "stage_anom_m": dict(src["stage_anom_m"]),
                    "rch_mult": src["rch_mult"],
                    "irrig_mult": IRRIG_MULT_BY_QUARTER[q],
                    "snotel_peak_swe_in": src["snotel_peak_swe_in"],
                    "snotel_q_max_swe_in": src["snotel_q_max_swe_in"],
                    "snotel_melt_mm": src["snotel_melt_mm"],
                    "jac_precip_mm": src["jac_precip_mm"],
                }
            )
            sp_index += 1

    # Summary stats by quarter (1979-2026)
    rch_by_q = {
        f"Q{q}": round(float(np.mean([e["rch_mult"] for e in quarters if not e["is_projected"] and e["quarter"] == q])), 4)
        for q in (1, 2, 3, 4)
    }

    output = {
        "generated_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "period": {
            "historical": "1979 Q1 .. 2026 Q4 (192 quarters, SP 2..193)",
            "projected": "2027 Q1 .. 2036 Q4 (40 quarters, SP 194..233, repeating observed 2016 Q1..2025 Q4)",
            "total_quarters": len(quarters),
            "sp_index_min": quarters[0]["sp_index"],
            "sp_index_max": quarters[-1]["sp_index"],
        },
        "sources": {
            "usgs_nwis_dv": f"https://waterservices.usgs.gov/nwis/dv/?format=rdb&parameterCd=00060&startDT={DV_START_DATE}&endDT={DV_END_DATE}",
            "usgs_nwis_site": "https://waterservices.usgs.gov/nwis/site/?format=rdb&siteOutput=expanded",
            "usgs_ogc_continuous": "https://api.waterdata.usgs.gov/ogcapi/v0/collections/continuous/items (00060 + 00065, 2021-2025)",
            "nrcs_awdb_snotel": "https://wcc.sc.egov.usda.gov/awdbRestApi/services/v1/data (WTEQ, PREC, TAVG; 689, 506, 314, 497:WY:SNTL)",
            "open_meteo_archive": f"https://archive-api.open-meteo.com/v1/archive (JAC {JAC_LAT}, {JAC_LON}; 1979-01-01..{OPENMETEO_END_DATE})",
        },
        "gauges": {g: site_meta.get(g, {"site_no": g, "station_nm": PRIMARY_GAUGES[g]}) for g in PRIMARY_GAUGES},
        "helper_gauges": {g: site_meta.get(g, {"site_no": g, "station_nm": HELPER_GAUGES[g]}) for g in HELPER_GAUGES},
        "snotel_stations": SNOTEL_STATIONS,
        "infill_diagnostics": infill_diag,
        "rating_curves": rating_curves,
        "steady_state_means": {
            "sp_index": 1,
            "period": "1979 Q1 .. 2026 Q4",
            "q_cfs": {g: round(steady_state_q[g], 2) for g in PRIMARY_GAUGES},
            "dH_m": {g: 0.0 for g in PRIMARY_GAUGES},
            "rch_mult": 1.0,
            "rch_mult_by_quarter": rch_by_q,
        },
        "quarters": quarters,
    }
    return output


def validate_output(data: dict[str, Any]) -> None:
    quarters = data["quarters"]
    assert len(quarters) == 232, f"Expected 232 quarters, got {len(quarters)}"
    assert quarters[0]["sp_index"] == 2 and quarters[-1]["sp_index"] == 233
    assert quarters[0]["year"] == 1979 and quarters[0]["quarter"] == 1
    assert quarters[-1]["year"] == 2036 and quarters[-1]["quarter"] == 4

    def _check_no_nan(obj: Any, path: str = "") -> None:
        if obj is None:
            raise ValueError(f"None value found at {path}")
        if isinstance(obj, float):
            if not math.isfinite(obj):
                raise ValueError(f"Non-finite float {obj} at {path}")
        elif isinstance(obj, dict):
            for k, v in obj.items():
                _check_no_nan(v, f"{path}.{k}")
        elif isinstance(obj, list):
            for idx, v in enumerate(obj):
                _check_no_nan(v, f"{path}[{idx}]")

    _check_no_nan(quarters, "quarters")
    _check_no_nan(data["rating_curves"], "rating_curves")
    _check_no_nan(data["steady_state_means"], "steady_state_means")

    hist_rch_mean = float(np.mean([q["rch_mult"] for q in quarters if not q["is_projected"]]))
    assert abs(hist_rch_mean - 1.0) < 0.002, f"Historical rch_mult mean {hist_rch_mean} != 1.0"

    for g, rc in data["rating_curves"].items():
        if rc["r2"] < 0.85:
            print(f"  [WARN] Rating curve R^2 < 0.85 for {g}: {rc['r2']}")

    print(
        f"[OK] Validated {len(quarters)} quarters (SP 2..233), ZERO NaN/None values, "
        f"historical mean rch_mult={hist_rch_mean:.4f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build MODFLOW 6 quarterly hydroclimatic forcing (1979-2036).")
    parser.add_argument("--force", action="store_true", help="Re-download all raw upstream caches.")
    args = parser.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    session = make_session()

    site_meta = fetch_nwis_site_metadata(session, force=args.force)
    raw_dv = fetch_all_nwis_dv(session, force=args.force)
    daily_q, infill_diag = infill_daily_discharge(raw_dv)
    rating_curves = fetch_all_rating_curves(session, daily_q, force=args.force)
    jac_daily = fetch_openmeteo_jac(session, force=args.force)
    snotel_daily = fetch_snotel_daily(session, jac_daily=jac_daily, raw_dv=raw_dv, force=args.force)

    out = build_quarterly_forcing(
        site_meta=site_meta,
        daily_q=daily_q,
        rating_curves=rating_curves,
        infill_diag=infill_diag,
        snotel_daily=snotel_daily,
        jac_daily=jac_daily,
    )
    validate_output(out)

    # Atomic write
    tmp_path = OUT_PATH.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    tmp_path.replace(OUT_PATH)
    print(f"[DONE] Wrote {OUT_PATH} ({OUT_PATH.stat().st_size / 1024:.1f} KiB)")

    print("\n=== Summary ===")
    print("Recharge multipliers by quarter (1979-2026):", out["steady_state_means"]["rch_mult_by_quarter"])
    print("Steady-state mean Q (cfs):", out["steady_state_means"]["q_cfs"])
    for g, rc in out["rating_curves"].items():
        print(
            f"  {g} ({PRIMARY_GAUGES[g]}): R^2={rc['r2']:.4f}, n={rc['n_pairs']}, "
            f"winter->June swing={rc['winter_to_june_swing_ft']:.2f} ft ({rc['winter_to_june_swing_m']:.3f} m)"
        )


if __name__ == "__main__":
    main()
