# Teton County Water Explorer (`explore_teton_water`)

An open hydrogeologic web atlas for **Jackson Hole and Teton County, Wyoming**, combining **112 years (1915–2026) + 10-year outlook (2027–2036 A/B)** of verified public agency records (WDEQ, EPA, USGS, WSEO) with historical USGS Snake River hydrology and a calibrated 6-layer 3D GPU groundwater flow and contaminant transport model.

Built with zero frontend build steps (plain HTML, CSS, native ES modules, Leaflet) and a Python 3.12 stdlib-only local server, exportable to a 100% static CDN / S3 / DigitalOcean Spaces bundle (`0.80 MiB` gzip initial load, `< 35 MB` tablet JS RAM).

## Features

- **Home (`#home`):** Valley-wide KPIs, calibrated 3D plume highlight cards, and direct entry points into the Explorer, Story Posts, and Model Guide.
- **112-Year Explorer (`#explore`):**
  - Interactive 6-contaminant plume overlay (**Nitrate**, **PFAS**, **Ammonia**, **Benzene / LUST**, **Pesticides / Turf**, ***E. coli***) across **1915–2026** + **2027–2036 Baseline (A) vs. Mitigated (B)** and Downtown Jackson dewatering scenarios (`150 / 400 GPM`).
  - **Verified Only** vs. **Verified + Estimated** toggle (solid fill for agency-confirmed records; hatched stipple for screening proxies), 4 depth horizons (`Well Screen`, `Water Table`, `Mid L2`, `Deep L3`), Light basemap default with 1-click `Geology: Off / On`, and permanent town labels (`Teton Village`, `Wilson`, `Jackson`, `Hoback`).
  - **Interactive Subsurface Transect Modal:** Draw any `A → B` line across the valley (desktop & tablet; hidden on phones `< 760px`) to slice 3DEP elevation, surficial/bedrock geology, faults, WSEO well depths/screens, water table, and L1/L2/L3 contaminant plumes.
  - **Agency Overlays:** `126` verified source pins (WYDEQ LUSTs/UICs/VRPs/WYPDES), `5,847` WSEO permitted wells (zero owner PII), `645` WQP stations with sparklines, `20` EPA § 303(d) impaired streams, live/cached USGS gauges, and vector-tiled geology.
- **Story Posts (`#posts`):** Short-form explainers and animations for the Jackson Hole Airport PFAS plume (`1979–2036`), West Bank / Fish Creek nitrogen, South Park nitrate & ammonia, Downtown Jackson benzene dewatering, and the Sep 2026 Town of Jackson *E. coli* boil advisory.
- **Research Wiki (`#wiki`):**
  - **How the Model Works (`#wiki/how-it-works`):** Plain-English guide with inline SVG diagrams (Part I), technical specification with MODFLOW 6 / PEST++ / RWPT parity benchmarks (Part II), and pollutant-by-pollutant calibration data & primary sources.
  - **Watershed Briefing, POWJH Actions, Documented Risks (68), Public Records (`W.S. § 16-4-201` copy-ready drafts), 3D Methodology, and Static Deployment Playbook.**

## Quick Start

Requires Python 3.12 stdlib only to serve (once `data/` and `static/media/` are populated locally or generated via `scripts/`):

```bash
python3 server.py
```

By default, `server.py` binds `127.0.0.1` on port `8140` (`http://localhost:8140`). It refuses `0.0.0.0` and `::`. Pass explicit bind IPs or a subpath mount if needed:

```bash
python3 server.py --port 8140 --bind 127.0.0.1
python3 server.py --base-path /water
```

## Data & Media Pipeline

Precomputed normalized datasets (`data/`, using the compact `VPH2` 112-year plume format at `3.74 MB` raw / `1.67 MB` gzip) and rendered story animations (`static/media/`) are included so the app runs out-of-the-box locally and on GitHub Pages. To regenerate them from upstream public APIs and 3D GPU models:

### 1. Public Data & Geology Refresh
```bash
python3 scripts/fetch_wq.py
python3 scripts/fetch_wells.py
python3 scripts/fetch_geology.py
python3 scripts/build_hydro_3d.py
```

### 2. 3D GPU Groundwater Flow & 112-Year Transport (PyTorch + CUDA)
```bash
# 1979-2036 3D GPU flow + IFT adjoint spatial-K inversion (MODFLOW 6 parity: 0.0014 ft L1 wet MedAE)
python scripts/build_gpu_flow_3d.py

# 1915-1978 historical 3D GPU flow (256 quarterly stress periods from USGS Moran/Alpine/Flat Ck)
python scripts/build_gpu_flow_1915_1978.py

# Fine-grid calibrated sub-models (25-50 m)
python scripts/run_gpu_pfas_3d.py
python scripts/run_gpu_fish_creek_n.py
python scripts/run_gpu_south_park_n.py
python scripts/run_gpu_jackson_benzene.py

# 1915-2026 (+ 2027-2036 A/B) holistic 6-contaminant catalog, GPU transport & VPL1/VPH1 export
python scripts/build_valley1915_sources.py
python scripts/run_gpu_valley_1915_2026.py
```

### 3. Static CDN / S3 / DigitalOcean Spaces Bundle
```bash
python3 scripts/export_static_bundle.py \
  --out ./dist/spaces_dist \
  --write-manifest data/deploy_manifest.json
```

## Verification & Tests

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -W error::ResourceWarning -m unittest discover -s tests -p "*_test.py" -v
node --test tests/flow_model_node_test.mjs
node --test tests/ecoli_model_node_test.mjs
```

## Primary Data Sources

- **USGS:** NWIS monthly & continuous stream gauges (`13011000`, `13022500`, `13018750`, `13013650`, `13016450`, `13018350`, `13019500`, `13015000`), SIR 2013-5172 (Fish Creek N), SIR 2013-5184 (JAC aquifer), WRI 95-4204, 3DEP 10 m DEM.
- **WYDEQ & EPA:** SHWD LUST (`52` sites), Class V UIC (`36` non-geothermal facilities), VRP (`7` sites), WYPDES (`6`), UST (`124`), SDWIS / RTCR / GWR notices, CWA § 303(d) impaired streams (`20`), Water Quality Portal (`645` stations).
- **WSEO & WSGS:** Permitted groundwater wells (`5,847`, owner PII stripped), 1:24k / 1:100k surficial & 1:500k bedrock geology, Quaternary faults & landslides.
- **Local Partners:** Protect Our Water Jackson Hole (POWJH), Teton Conservation District (TCD), Jackson Hole Airport Board (JAC), Town of Jackson.
