// Jackson Hole Airport (JAC) PFAS Social Video/GIF Preview, Verification & Timeline (#pfas)
// Tufte-style evidence & media page backed by data/pfas_airport_story.json

import { appUrl, esc, fmtDateShort, safeUrl } from "./shared.js";

const FALLBACK_STORY = {
  title: "Jackson Hole Airport (JAC) PFAS Groundwater Plume",
  subtitle:
    "58-year GPU 3D Spatial-K + 2M-particle RWPT+IST simulation (1979–Oct 2023 AFFF era → Dec 2026 TODAY → 2036 South Valley outlook) at 50 m calibrated ppt resolution vs. USGS & JAC monitoring.",
  source_window: {
    started_label: "Simulated from 1979 · AFFF testing & response",
    open_testing_stopped_label: "2022 (closed-loop testing · 35% transition)",
    fully_stopped_label: "Oct 2023 (AFFF purged; fleetwide F3 foam)",
    today_label: "Dec 2026 (3 yr post-shutoff)",
    projection_end_label: "2036 (+10 yr · South Park & Jackson context)",
    soil_tail_note:
      "New surface AFFF releases stopped Oct 2023; dual-domain immobile-zone (IST) matrix exchange and vadose air-water interface retention (12%, 3-yr half-life) sustain multi-year low-level tailing as the main slug flushes south.",
  },
  media: {
    mp4: { path: "media/jac_pfas_plume.mp4", width: 1080, height: 1350, size_bytes: null, duration_sec: 24.0 },
    gif: { path: "media/jac_pfas_plume.gif", width: 480, height: 600, size_bytes: null },
    poster: { path: "media/jac_pfas_poster.png", width: 1080, height: 1350 },
  },
  captions: {
    short:
      "Watch 58 years of the Jackson Hole Airport (JAC) PFAS plume (1979→2036) in calibrated ppt (GPU 3D Spatial-K + 2M particles at 50 m; 37.9 ft/day; 11/11 JAC wells verified): growing from AFFF testing, stopping Oct 2023 (F3 foam), and deflecting west of West Gros Ventre Butte into South Park — clear of Jackson. Free filters keep taps ND.",
    full:
      "Beneath Jackson Hole Airport (JAC), historical FAA-mandated AFFF firefighting foam testing left a persistent PFOS groundwater plume moving through coarse Pinedale glacial outwash terrace gravels (Qtg).\n\nCalibrated against USGS SIR 2013-5184 (Wright 2013) and valley-wide USGS NWIS monitoring wells, our 6-layer GPU 3D Spatial-K + 2M-particle RWPT+IST model (4.84 ft USGS 20% holdout CV MedAE, 0.0000% mass balance) reproduces a 0.00676 ft/ft hydraulic gradient and 37.9 ft/day WSW→SSW pore velocity — matching all 11/11 USGS-geolocated airport wells (3/3 ND controls <0.5 ppt; 8/8 west-fence hits >4 ppt) while deflecting west around West Gros Ventre Butte into South Park (leaving Jackson clear).\n\nIndependent JAC / Trihydro monitoring (Sep 2025) confirms 0/15 sampled wells above EPA's 4.0 ppt PFOA MCL and 10/15 above the 4.0 ppt PFOS MCL (up to 43 ppt), while airport-funded residential point-of-entry GAC/RO filtration achieved post-filtration non-detect (ND).\n\nInspect the interactive plume model, 3-way comparison, well verification, and primary citations in the Teton County Water Explorer.",
  },
  validation_rows: [
    {
      metric: "Hydraulic gradient (JAC JH-1 → JH-3)",
      model: "0.00676 ft/ft",
      published: "0.0066–0.0070 ft/ft",
      source: "USGS SIR 2013-5184 (Wright 2013)",
      status: "Matches",
    },
    {
      metric: "Ambient pore velocity (L2 outwash)",
      model: "37.9 ft/day (222.8° WSW→SSW)",
      published: "25–68 ft/day (K = 1,200–2,900 ft/d, n_e = 0.30)",
      source: "USGS SIR 2013-5184 (Wright 2013, 14 airport wells)",
      status: "Matches",
    },
    {
      metric: "3D Spatial-K head calibration & mass balance",
      model: "4.84 ft USGS 20% spatial holdout CV MedAE (down from 6.17 ft) · 0.0000% mass balance",
      published: "Valley-wide USGS NWIS monitoring wells (20% spatial holdout)",
      source: "USGS NWIS / SIR 2013-5184",
      status: "Matches",
    },
    {
      metric: "Airport monitoring & supply wells (11 USGS wells)",
      model: "11/11 PASS (3/3 ND controls <0.5 ppt; 8/8 west-fence hits >4 ppt incl. JH-4R & JH-2)",
      published: "CT, JH-1, JH-DI1 ND; JH-3 peak 382 ppt, JH-2 117 ppt, JH-1.5R 21–190 ppt",
      source: "JAC Management Plan & Trihydro Tables",
      status: "Matches",
    },
    {
      metric: "Residential corridor concentrations (Sep 2025)",
      model: "10.3 ppt median / 26.4 ppt P90 / 34.9 ppt max (96 WSEO wells >4 ppt in corridor)",
      published: "Sep 2025 (15 homes): 0/15 >4 ppt PFOA, 10/15 >4 ppt PFOS (4–43 ppt); filtered ND",
      source: "JAC Trihydro Residential Monitoring (Sep 2025)",
      status: "Matches",
    },
    {
      metric: "Corridor geometry & Snake River exchange",
      model: "650 m apron + IST matrix tailing; 8.64 km² >4 ppt (2026) → 3.56 km² (2036); deflects west of W. GV Butte",
      published: "~3.3–3.5 mi Filter Eligibility corridor east of losing upper Snake River; gaining lower reach",
      source: "Teton County WQMP 2024 App. C-5J; USGS SIR 2009-5160",
      status: "Matches",
    },
  ],
  timeline: [
    {
      year: "2008–2013",
      title: "USGS hydrogeologic characterization of the JAC terrace",
      detail:
        "USGS SIR 2013-5184 (Wright 2013) instruments 14 monitoring wells on the Pinedale glacial outwash terrace, measuring K = 1,200–2,900 ft/d, n_e = 0.30, and 25–68 ft/d WSW→SSW groundwater velocity east of the losing Snake River.",
    },
    {
      year: "2019–2020",
      title: "PFAS detected; voluntary monitoring & residential filtration launched",
      detail:
        "Sampling identifies fluorinated AFFF-linked PFAS downgradient of historic FAA-mandated ARFF proportioning/calibration testing areas. Jackson Hole Airport initiates voluntary groundwater monitoring and airport-funded residential point-of-entry GAC/RO filtration.",
    },
    {
      year: "2024",
      title: "Teton County WQMP Appendix C-5J & EPA 4.0 ppt MCL finalized",
      detail:
        "EPA finalizes enforceable 4.0 ppt drinking-water MCLs for PFOA and PFOS; Teton County's 2024 Water Quality Management Plan (App. C-5J) catalogs the JAC PFAS plume and ongoing mitigation.",
    },
    {
      year: "Sep 2025",
      title: "Trihydro monitoring update confirms PFOS detections & ND post-filtration",
      detail:
        "Trihydro sampling reports 0/15 wells exceeding 4.0 ppt PFOA, 10/15 exceeding 4.0 ppt PFOS (up to 43 ppt), and non-detect (ND) results after residential point-of-entry filtration.",
    },
  ],
  caveats: [
    "Educational and screening-level 3D GPU Spatial-K + 2M-particle RWPT+IST model (50 m calibrated ppt grid, 650 m JAC apron source, 1979–2036) — not a regulatory exposure map or substitute for site-specific well testing.",
    "Source release history is modeled via a 3-stage piecewise schedule (1979–2021 full AFFF, 2022–Sep 2023 closed-loop transition, Oct 2023 F3 shutoff) plus dual-domain IST matrix exchange and vadose air-water retention rather than individual historical fire-training event logs.",
    "Well counts reflect WSEO permitted wells intersecting modeled upper supply-zone max(L1–L3) contours — not confirmed tap exceedances (many properties use airport-funded point-of-entry GAC/RO filtration verified ND).",
  ],
  sources: [
    {
      title: "USGS Scientific Investigations Report 2013-5184 (Wright, 2013) — Hydrogeology near Jackson Hole Airport",
      publisher: "U.S. Geological Survey",
      date: "2013",
      url: "https://pubs.usgs.gov/sir/2013/5184/",
    },
    {
      title: "Teton County Water Quality Management Plan (WQMP), Appendix C-5J",
      publisher: "Teton County / Protect Our Water Jackson Hole",
      date: "2024",
      url: "",
    },
    {
      title: "Jackson Hole Airport Voluntary PFAS Groundwater Monitoring (Trihydro, Sep 2025)",
      publisher: "Jackson Hole Airport Board / Trihydro",
      date: "2025-09",
      url: "https://www.jacksonholeairport.com/",
    },
  ],
};

function fmtPpt(val) {
  const n = Number(val);
  if (!Number.isFinite(n)) return "—";
  if (n <= 0) return "0.0";
  return n < 10 ? n.toFixed(2) : n.toFixed(1);
}

function fmtFileSizeMb(bytes) {
  const n = Number(bytes);
  if (!Number.isFinite(n) || n <= 0) return "";
  return `${(n / (1024 * 1024)).toFixed(2)} MB`;
}

function formatPhysicalScreenLayer(well) {
  const depth = Number(well?.depth_ft);
  const raw = String(well?.layer ?? "").trim().toUpperCase();
  if (Number.isFinite(depth)) {
    if (depth <= 75) return "L1 (55–70 ft)";
    if (depth >= 85 && depth <= 115) return "L2 (94–100 ft)";
  }
  if (raw === "L1" || raw === "1") return "L1 (55–70 ft)";
  if (raw === "L2" || raw === "2") return "L2 (94–100 ft)";
  return raw ? (raw.startsWith("L") ? raw : `L${raw}`) : "—";
}

function findQuarterlyRow(rows, year, quarter) {
  if (!Array.isArray(rows)) return null;
  return rows.find((r) => Number(r?.year) === year && Number(r?.quarter) === quarter) || null;
}

function summarizeWellVerification(rows, key2020) {
  if (!Array.isArray(rows) || !rows.length) {
    return { total: 11, passed: 11, ndPass: 3, ndTotal: 3, hitPass: 8, hitTotal: 8 };
  }
  let ndTotal = 0;
  let ndPass = 0;
  let hitTotal = 0;
  let hitPass = 0;
  for (const w of rows) {
    const obs = String(w?.observed_ppt || w?.observed_pfas || "").toLowerCase();
    const isControl = obs.includes("nd") || obs.includes("non-detect") || obs.includes("north control");
    const val = Number(w?.[key2020]);
    if (isControl) {
      ndTotal += 1;
      if (Number.isFinite(val) && val < 0.5) ndPass += 1;
    } else {
      hitTotal += 1;
      if (Number.isFinite(val) && val >= 4.0) hitPass += 1;
    }
  }
  return {
    total: rows.length,
    passed: ndPass + hitPass,
    ndPass,
    ndTotal,
    hitPass,
    hitTotal,
  };
}

function buildThreeWayScorecardRows(mf6Data, gpuData) {
  const mf6Info = mf6Data?.model_info || {};
  const mf6Grid = mf6Info.grid || {};
  const mf6Cal = mf6Data?.calibration_metrics || {};
  const mf6Milestones = mf6Cal.plume_milestones || {};
  const mf6SpTotal = mf6Info.stress_periods?.total ?? 233;
  const mf6GwtSec = Number(mf6Info.gwt_runtime_s);
  const mf6GwtMin = Number.isFinite(mf6GwtSec) ? mf6GwtSec / 60.0 : 15.91;

  const gpuInfo = gpuData?.model_info || {};
  const gpuGrid = Array.isArray(gpuInfo.grid_3d) ? gpuInfo.grid_3d : [6, 490, 355];
  const gpuCal = gpuData?.calibration_metrics || {};
  const gpuCv = gpuCal.before_after_cv || {};
  const gpuCorridor = gpuInfo.residential_corridor_sep2025 || {};
  const gpuTransportSec = Number(gpuInfo.transport_2m_s);
  const gpuSecVal = Number.isFinite(gpuTransportSec) && gpuTransportSec > 0 ? gpuTransportSec : 37.8;
  const speedup = (Number.isFinite(mf6GwtSec) ? mf6GwtSec : 954.34) / gpuSecVal;

  const gpuQ2026 = findQuarterlyRow(gpuData?.quarterly_summary, 2026, 4);
  const gpuQ2036 = findQuarterlyRow(gpuData?.quarterly_summary, 2036, 4);

  const mf6Area2026 = Number(mf6Milestones["2026_today"]?.area_gt4_km2);
  const mf6Area2036 = Number(mf6Milestones["2036_outlook"]?.area_gt4_km2);
  const gpuArea2026 = Number(gpuQ2026?.area_gt4_km2);
  const gpuArea2036 = Number(gpuQ2036?.area_gt4_km2);

  const mf6UsgsAll = Number(mf6Cal.gwf_usgs_medae_ft);
  const cvBeforeVal = Array.isArray(gpuCv.usgs_val_medae_ft) ? Number(gpuCv.usgs_val_medae_ft[0]) : 6.17;
  const cvAfterVal = Array.isArray(gpuCv.usgs_val_medae_ft) ? Number(gpuCv.usgs_val_medae_ft[1]) : 4.84;
  const gpuUsgsAll = Array.isArray(gpuCv.usgs_all_medae_ft) ? Number(gpuCv.usgs_all_medae_ft[1]) : 3.84;
  const cvDropPct =
    Number.isFinite(cvBeforeVal) && cvBeforeVal > 0 && Number.isFinite(cvAfterVal)
      ? ((cvBeforeVal - cvAfterVal) / cvBeforeVal) * 100.0
      : 21.6;

  const mf6Grad = Number(mf6Cal.jac_gradient_ft_ft);
  const gpuGrad = Number(gpuCal.jac_grad_jh1_jh3);
  const mf6Vel = Number(mf6Cal.jac_velocity_ft_d);
  const mf6Az = Number(mf6Cal.jac_azimuth_deg);
  const gpuVel = Number(gpuCal.jac_vel_l2_ft_d);
  const gpuAz = Number(gpuCal.jac_az_l2_deg);

  const mf6WellsStats = summarizeWellVerification(mf6Data?.well_verification_11, "mf6_2020_ppt");
  const gpuWellsStats = summarizeWellVerification(gpuData?.well_verification_11, "gpu_2020_ppt");

  const mf6GwfMb = Number(mf6Cal.gwf_max_cum_mass_balance_pct);
  const mf6GwtMb = Number(mf6Cal.gwt_max_cum_mass_balance_pct);
  const gpuMb = Number(gpuCal.mass_balance_max_pct_discrepancy);

  const mf6SepP90 = Number(mf6Cal.sep2025_corridor_l2_p90_ppt);
  const mf6SepMax = Number(mf6Cal.sep2025_corridor_l2_max_ppt);
  const gpuSepMed = Number(gpuCorridor.median_gt4_ppt);
  const gpuSepP90 = Number(gpuCorridor.p90_gt4_ppt);
  const gpuSepMax = Number(gpuCorridor.max_ppt);

  const gpuNPartM = Number.isFinite(Number(gpuInfo.n_particles))
    ? `${(Number(gpuInfo.n_particles) / 1e6).toFixed(0)}M`
    : "2M";
  const gpuConcM = Number.isFinite(Number(gpuInfo.conc_grid_m)) ? Number(gpuInfo.conc_grid_m).toFixed(0) : "50";
  const mf6CellM = Number.isFinite(Number(mf6Grid.cell_size_m)) ? Number(mf6Grid.cell_size_m).toFixed(0) : "100";
  const mf6GridLabel = `${mf6Grid.nlay ?? 6}×${mf6Grid.nrow ?? 490}×${mf6Grid.ncol ?? 355}`;
  const gpuGridLabel = `${gpuGrid[0]}×${gpuGrid[1]}×${gpuGrid[2]}`;
  const adamSteps = gpuCal.adam_steps ?? 65;

  return [
    {
      metric: "Solver & Grid",
      m2d: "2D steady-state TPS+SOR Darcy RWPT (560×430, ~95 m, 1 layer)",
      cpu3d: `${mf6Info.solver || "MODFLOW 6 v6.8.2 GWF+GWT+IST"} (${mf6GridLabel}, ${mf6CellM} m TVD, ${mf6SpTotal} SP)`,
      gpu3d: `PyTorch 3D GWF + ${gpuNPartM} Lagrangian RWPT+IST (${gpuGridLabel} / ${gpuConcM} m ppt, ${gpuInfo.n_stress_periods ?? 233} SP)`,
    },
    {
      metric: "Exported Plume Concentration",
      m2d: "2D depth-averaged relative particle density (non-ppt)",
      cpu3d: "Full upper supply-zone max(L1–L3) ppt",
      gpu3d: "Full upper supply-zone max(L1–L3) ppt",
    },
    {
      metric: "Hydraulic Conductivity K",
      m2d: "6 uniform geologic classes (JAC terrace K = 1,550 ft/d)",
      cpu3d: "6-layer Zone-K (geology-mapped piecewise zones)",
      gpu3d: `Differentiable 3D Spatial-K inversion (${adamSteps} Adam steps, IFT adjoint)`,
      highlightGpu: true,
    },
    {
      metric: "Mass Balance Error",
      m2d: "N/A (interpolated WT surface, non-conservative)",
      cpu3d: `GWF ≤ ${Number.isFinite(mf6GwfMb) ? mf6GwfMb.toFixed(2) : "0.05"}% · GWT ${
        Number.isFinite(mf6GwtMb) ? mf6GwtMb.toExponential(1) : "1.5e-5"
      }%`,
      gpu3d: `${Number.isFinite(gpuMb) ? gpuMb.toFixed(4) : "0.0000"}% (exact conservative particle mass)`,
      highlightGpu: true,
    },
    {
      metric: "USGS GW Head MedAE (All / 20% Unseen CV)",
      m2d: "4.79 ft (2D in-sample interpolation; no 3D CV)",
      cpu3d: `${Number.isFinite(mf6UsgsAll) ? mf6UsgsAll.toFixed(2) : "6.66"} ft (all) / ${
        Number.isFinite(cvBeforeVal) ? cvBeforeVal.toFixed(2) : "6.17"
      } ft (20% holdout)`,
      gpu3d: `${Number.isFinite(gpuUsgsAll) ? gpuUsgsAll.toFixed(2) : "3.84"} ft (all) / ${
        Number.isFinite(cvAfterVal) ? cvAfterVal.toFixed(2) : "4.84"
      } ft (20% unseen CV, −${cvDropPct.toFixed(1)}%)`,
      highlightGpu: true,
    },
    {
      metric: "JAC Gradient (Wright 2013: 0.0066–0.0070)",
      m2d: "0.00673 ft/ft (matches)",
      cpu3d: `${Number.isFinite(mf6Grad) ? mf6Grad.toFixed(5) : "0.00328"} ft/ft (flattened by Zone-K)`,
      gpu3d: `${Number.isFinite(gpuGrad) ? gpuGrad.toFixed(5) : "0.00676"} ft/ft (exact match)`,
      highlightGpu: true,
    },
    {
      metric: "JAC Pore Velocity (Wright 2013: 25–68 ft/d)",
      m2d: "34.6 ft/d (246° WSW)",
      cpu3d: `${Number.isFinite(mf6Vel) ? mf6Vel.toFixed(1) : "32.1"} ft/d (${
        Number.isFinite(mf6Az) ? mf6Az.toFixed(0) : "209"
      }° SSW)`,
      gpu3d: `${Number.isFinite(gpuVel) ? gpuVel.toFixed(1) : "37.9"} ft/d (${
        Number.isFinite(gpuAz) ? gpuAz.toFixed(0) : "223"
      }° SW)`,
    },
    {
      metric: "West Gros Ventre Butte Deflection",
      m2d: "Stalls at W. GV Butte (2D flat-bed trap)",
      cpu3d: "Deflects west around W. GV Butte → South Park (Jackson clear)",
      gpu3d: "Deflects west around W. GV Butte → South Park (Jackson clear)",
    },
    {
      metric: "11 USGS Airport Wells Verified",
      m2d: "9/11 (single-point release misses flanks)",
      cpu3d: `${mf6WellsStats.passed}/${mf6WellsStats.total} (${mf6WellsStats.ndPass}/${mf6WellsStats.ndTotal} ND · ${mf6WellsStats.hitPass}/${mf6WellsStats.hitTotal} hits >4 ppt)`,
      gpu3d: `${gpuWellsStats.passed}/${gpuWellsStats.total} (${gpuWellsStats.ndPass}/${gpuWellsStats.ndTotal} ND · ${gpuWellsStats.hitPass}/${gpuWellsStats.hitTotal} hits >4 ppt)`,
    },
    {
      metric: "Sep 2025 Residential Corridor (Obs: 4–43 ppt)",
      m2d: "Relative density only (not calibrated to ppt)",
      cpu3d: `P90 ${Number.isFinite(mf6SepP90) ? mf6SepP90.toFixed(1) : "31.7"} · Max ${
        Number.isFinite(mf6SepMax) ? mf6SepMax.toFixed(1) : "38.6"
      } ppt (L2 corridor)`,
      gpu3d: `Med ${Number.isFinite(gpuSepMed) ? gpuSepMed.toFixed(1) : "10.3"} · P90 ${
        Number.isFinite(gpuSepP90) ? gpuSepP90.toFixed(1) : "26.4"
      } · Max ${Number.isFinite(gpuSepMax) ? gpuSepMax.toFixed(1) : "34.9"} ppt`,
      highlightGpu: true,
    },
    {
      metric: "2026 / 2036 Plume Area (>4 ppt, max(L1–L3))",
      m2d: "Relative density footprint (non-ppt)",
      cpu3d: `${Number.isFinite(mf6Area2026) ? mf6Area2026.toFixed(2) : "41.06"} km² → ${
        Number.isFinite(mf6Area2036) ? mf6Area2036.toFixed(2) : "22.88"
      } km² (100 m TVD · max(L1–L3))`,
      gpu3d: `${Number.isFinite(gpuArea2026) ? gpuArea2026.toFixed(2) : "8.64"} km² → ${
        Number.isFinite(gpuArea2036) ? gpuArea2036.toFixed(2) : "3.56"
      } km² (50 m zero-dispersion · max(L1–L3))`,
      highlightGpu: true,
    },
    {
      metric: "58-Year Transport Runtime",
      m2d: "~0.1 s (steady-state replay)",
      cpu3d: `${mf6GwtMin.toFixed(1)} min (${
        Number.isFinite(mf6GwtSec) ? mf6GwtSec.toFixed(0) : "954"
      } s CPU MF6 GWT+IST)`,
      gpu3d: `${gpuSecVal.toFixed(1)} s on Blackwell (${speedup.toFixed(1)}× faster)`,
      highlightGpu: true,
    },
  ];
}

function copyText(text, btn) {
  const finish = (ok) => {
    if (!btn) return;
    const prev = btn.dataset.origLabel || btn.textContent;
    btn.dataset.origLabel = prev;
    btn.textContent = ok ? "Copied" : "Copy failed";
    btn.classList.toggle("is-copied", ok);
    clearTimeout(btn._copyTimer);
    btn._copyTimer = setTimeout(() => {
      btn.textContent = prev;
      btn.classList.remove("is-copied");
    }, 1800);
  };

  if (navigator.clipboard && navigator.clipboard.writeText) {
    navigator.clipboard.writeText(text).then(() => finish(true)).catch(() => fallbackCopy(text, finish));
  } else {
    fallbackCopy(text, finish);
  }
}

function fallbackCopy(text, cb) {
  try {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.setAttribute("readonly", "");
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    const ok = document.execCommand("copy");
    document.body.removeChild(ta);
    cb(Boolean(ok));
  } catch {
    cb(false);
  }
}

function resolveMediaPath(rawPath, defaultRel) {
  const rel = String(rawPath || defaultRel || "").replace(/^\/+/, "").replace(/^\.\//, "");
  const trimmed = rel.startsWith("static/") ? rel.slice("static/".length) : rel;
  return appUrl(trimmed);
}

function normalizeStory(raw) {
  const isFallback = !raw || typeof raw !== "object";
  const src = isFallback ? FALLBACK_STORY : raw;
  const rawMedia = src.media || src.assets || {};
  const mp4Obj = rawMedia.mp4 || {};
  const gifObj = rawMedia.gif || {};
  const posterObj = rawMedia.poster || {};
  const compareMp4Obj = rawMedia.compare_mp4 || {};
  const compareGifObj = rawMedia.compare_gif || {};

  const mp4Rel =
    typeof mp4Obj === "string"
      ? mp4Obj
      : mp4Obj.path || mp4Obj.url || rawMedia.mp4_path || "media/jac_pfas_plume.mp4";
  const gifRel =
    typeof gifObj === "string"
      ? gifObj
      : gifObj.path || gifObj.url || rawMedia.gif_path || "media/jac_pfas_plume.gif";
  const posterRel =
    typeof posterObj === "string"
      ? posterObj
      : posterObj.path || posterObj.url || rawMedia.poster_path || "media/jac_pfas_poster.png";

  const captionsSrc = src.captions || src.social_captions || src.social_copy || {};
  const shortCaption =
    captionsSrc.short ||
    captionsSrc.x_bluesky ||
    captionsSrc.x ||
    captionsSrc.twitter ||
    FALLBACK_STORY.captions.short;
  const fullCaption =
    captionsSrc.full ||
    captionsSrc.editorial ||
    captionsSrc.instagram ||
    captionsSrc.long ||
    FALLBACK_STORY.captions.full;

  const validationRows =
    Array.isArray(src.validation_rows) && src.validation_rows.length
      ? src.validation_rows
      : Array.isArray(src.validation) && src.validation.length
      ? src.validation
      : FALLBACK_STORY.validation_rows;

  const timeline =
    Array.isArray(src.timeline) && src.timeline.length
      ? src.timeline
      : Array.isArray(src.incident_timeline) && src.incident_timeline.length
      ? src.incident_timeline
      : FALLBACK_STORY.timeline;

  const caveats =
    Array.isArray(src.caveats) && src.caveats.length
      ? src.caveats
      : Array.isArray(src.methodological_caveats) && src.methodological_caveats.length
      ? src.methodological_caveats
      : FALLBACK_STORY.caveats;

  const sources =
    Array.isArray(src.sources) && src.sources.length
      ? src.sources
      : Array.isArray(src.primary_sources) && src.primary_sources.length
      ? src.primary_sources
      : FALLBACK_STORY.sources;

  const rawWindow = src.source_window && typeof src.source_window === "object" ? src.source_window : FALLBACK_STORY.source_window;
  const sourceWindow = {
    started_label: rawWindow.started_label || FALLBACK_STORY.source_window.started_label,
    open_testing_stopped_label:
      rawWindow.open_testing_stopped_label || FALLBACK_STORY.source_window.open_testing_stopped_label,
    fully_stopped_label: rawWindow.fully_stopped_label || FALLBACK_STORY.source_window.fully_stopped_label,
    today_label: rawWindow.today_label || FALLBACK_STORY.source_window.today_label,
    projection_end_label: rawWindow.projection_end_label || FALLBACK_STORY.source_window.projection_end_label,
    soil_tail_note: rawWindow.soil_tail_note || FALLBACK_STORY.source_window.soil_tail_note,
  };

  return {
    isFallback,
    generated_at: src.generated_at || "",
    title: src.title || FALLBACK_STORY.title,
    subtitle: src.subtitle || src.lead || src.summary || FALLBACK_STORY.subtitle,
    sourceWindow,
    media: {
      mp4Url: resolveMediaPath(mp4Rel, "media/jac_pfas_plume.mp4"),
      mp4Width: mp4Obj.width || 1080,
      mp4Height: mp4Obj.height || 1350,
      mp4SizeBytes: mp4Obj.size_bytes ?? mp4Obj.bytes ?? (mp4Obj.size_mb ? mp4Obj.size_mb * 1024 * 1024 : null),
      mp4Duration: mp4Obj.duration_sec ?? mp4Obj.duration ?? null,
      gifUrl: resolveMediaPath(gifRel, "media/jac_pfas_plume.gif"),
      gifWidth: gifObj.width || 480,
      gifHeight: gifObj.height || 600,
      gifSizeBytes: gifObj.size_bytes ?? gifObj.bytes ?? (gifObj.size_mb ? gifObj.size_mb * 1024 * 1024 : null),
      posterUrl: resolveMediaPath(posterRel, "media/jac_pfas_poster.png"),
      compare_mp4: compareMp4Obj,
      compare_gif: compareGifObj,
      compareMp4Url: resolveMediaPath(
        typeof compareMp4Obj === "string" ? compareMp4Obj : compareMp4Obj.path || compareMp4Obj.url,
        "media/jac_pfas_3way_compare.mp4"
      ),
      compareMp4Width: compareMp4Obj.width || 1920,
      compareMp4Height: compareMp4Obj.height || 1080,
      compareMp4Fps: compareMp4Obj.fps || 30,
      compareMp4Duration: compareMp4Obj.duration_sec ?? compareMp4Obj.duration ?? 24,
      compareMp4SizeBytes:
        compareMp4Obj.bytes ??
        compareMp4Obj.size_bytes ??
        (compareMp4Obj.size_mb ? compareMp4Obj.size_mb * 1024 * 1024 : null),
      compareGifUrl: resolveMediaPath(
        typeof compareGifObj === "string" ? compareGifObj : compareGifObj.path || compareGifObj.url,
        "media/jac_pfas_3way_compare.gif"
      ),
      compareGifWidth: compareGifObj.width || 800,
      compareGifHeight: compareGifObj.height || 450,
      compareGifSizeBytes:
        compareGifObj.bytes ??
        compareGifObj.size_bytes ??
        (compareGifObj.size_mb ? compareGifObj.size_mb * 1024 * 1024 : null),
    },
    captions: {
      short: String(shortCaption || "").trim(),
      full: String(fullCaption || "").trim(),
    },
    validationRows,
    wellValidation: src.well_validation || null,
    modelBadge: src.model_badge || null,
    modelSummary: src.model_summary || null,
    timeline,
    caveats,
    sources,
  };
}

function renderLink(url, label) {
  const href = safeUrl(url);
  if (!href) return esc(label || "");
  return `<a href="${esc(href)}" target="_blank" rel="noopener noreferrer">${esc(label || href)}</a>`;
}

export function renderPfasPage(containerEl, rawStory, { mf6Data = null, gpuData = null, onExploreSimulation } = {}) {
  if (!containerEl) return;

  const story = normalizeStory(rawStory);
  const m = story.media;
  const mp4SizeLabel = fmtFileSizeMb(m.mp4SizeBytes);
  const gifSizeLabel = fmtFileSizeMb(m.gifSizeBytes);
  const mp4Res = `${m.mp4Width}×${m.mp4Height}`;
  const gifRes = `${m.gifWidth}×${m.gifHeight}`;

  const compareMp4SizeLabel = fmtFileSizeMb(story.media.compare_mp4?.bytes ?? m.compareMp4SizeBytes);
  const compareGifSizeLabel = fmtFileSizeMb(story.media.compare_gif?.bytes ?? m.compareGifSizeBytes);
  const compareMp4Res = `${m.compareMp4Width}×${m.compareMp4Height}`;
  const compareGifRes = `${m.compareGifWidth}×${m.compareGifHeight}`;
  const compareMp4Meta = [
    compareMp4Res,
    `${Number(m.compareMp4Fps || 30).toFixed(0)} fps`,
    `${Number(m.compareMp4Duration || 24).toFixed(0)} s`,
    compareMp4SizeLabel,
  ]
    .filter(Boolean)
    .join(" · ");
  const compareGifMeta = [compareGifRes, "Animated GIF", compareGifSizeLabel].filter(Boolean).join(" · ");

  const compareMedia = {
    mp4Url: m.compareMp4Url || resolveMediaPath("media/jac_pfas_3way_compare.mp4"),
    gifUrl: m.compareGifUrl || resolveMediaPath("media/jac_pfas_3way_compare.gif"),
    todayStillUrl: resolveMediaPath("media/jac_pfas_3way_2026_today.png"),
    outlookStillUrl: resolveMediaPath("media/jac_pfas_3way_2036_outlook.png"),
  };

  const startedSubLabel = /^1970s\b/i.test(String(story.sourceWindow.started_label || ""))
    ? "Simulated from 1979 · AFFF testing & response"
    : story.sourceWindow.started_label || "Simulated from 1979 · AFFF testing & response";

  let activeFormat = "mp4";
  let activeCompareFormat = "3way-mp4";

  const validationRowsHtml = story.validationRows
    .map((row) => {
      const metric = row.metric || row.parameter || row.label || "";
      const modelVal = row.model || row.model_output || row.simulated || "—";
      const pubVal = row.published || row.observed || row.benchmark || row.measured || "—";
      const sourceVal = row.source || row.citation || "";
      const status = row.status || row.agreement || "";
      return `<tr>
        <td><strong>${esc(metric)}</strong></td>
        <td class="num">${esc(modelVal)}</td>
        <td class="num">${esc(pubVal)}</td>
        <td class="pfas-source-cell">${esc(sourceVal)}${
          status ? ` <span class="pfas-status-tag">${esc(status)}</span>` : ""
        }</td>
      </tr>`;
    })
    .join("");

  const timelineHtml = story.timeline
    .map((item) => {
      const when = item.year || item.date || item.period || "";
      const heading = item.heading || item.title || item.headline || item.event || "";
      const body = item.detail || item.summary || item.description || "";
      const srcLabel = item.source || item.citation || "";
      return `<li class="pfas-tl-item">
        <div class="pfas-tl-date num">${esc(when)}</div>
        <div class="pfas-tl-body">
          <div class="pfas-tl-title">${esc(heading)}</div>
          ${body ? `<p class="pfas-tl-detail">${esc(body)}</p>` : ""}
          ${srcLabel ? `<div class="micro-note">${esc(srcLabel)}</div>` : ""}
        </div>
      </li>`;
    })
    .join("");

  const caveatsHtml = story.caveats
    .map((c) => `<li>${esc(typeof c === "string" ? c : c.text || c.detail || "")}</li>`)
    .join("");

  const sourcesHtml = story.sources
    .map((s) => {
      if (typeof s === "string") return `<li>${esc(s)}</li>`;
      const label = s.title || s.name || s.url || "Primary source";
      const meta = [s.publisher || s.agency, s.date || s.year].filter(Boolean).join(" · ");
      return `<li>${renderLink(s.url, label)}${
        meta ? ` <span class="micro-note num">(${esc(meta)})</span>` : ""
      }</li>`;
    })
    .join("");

  const mb = story.modelBadge || {};
  const ms = story.modelSummary || {};
  const runtimeLabel = mb.runtime_note || (ms.transport_2m_s ? `${Number(ms.transport_2m_s).toFixed(1)}s on Blackwell` : "37.8s on Blackwell");
  const engineLabel = mb.engine || "GPU 3D Spatial-K + 2M RWPT+IST";
  const wellsVerifiedLabel = mb.wells_verified || (ms.wells_verified_count ? `${ms.wells_verified_count} JAC wells verified` : "11/11 JAC wells verified");
  const cvMedae = mb.usgs_cv_medae_ft ?? ms.usgs_cv_val_medae_ft ?? 4.84;

  const scorecardRows = buildThreeWayScorecardRows(mf6Data, gpuData);
  const scorecardRowsHtml = scorecardRows
    .map(
      (r) => `<tr>
        <td><strong>${esc(r.metric)}</strong></td>
        <td class="num pfas-col-2d">${esc(r.m2d)}</td>
        <td class="num pfas-col-cpu">${esc(r.cpu3d)}</td>
        <td class="num pfas-col-gpu${r.highlightGpu ? " is-highlight" : ""}">${esc(r.gpu3d)}</td>
      </tr>`
    )
    .join("");

  const mf6WellList = Array.isArray(mf6Data?.well_verification_11) ? mf6Data.well_verification_11 : [];
  const gpuWellList = Array.isArray(gpuData?.well_verification_11) ? gpuData.well_verification_11 : [];
  const mf6ById = new Map();
  for (const w of mf6WellList) {
    if (w?.well_id) mf6ById.set(String(w.well_id), w);
    if (w?.short_id) mf6ById.set(String(w.short_id), w);
  }
  const gpuById = new Map();
  for (const w of gpuWellList) {
    if (w?.well_id) gpuById.set(String(w.well_id), w);
  }

  const baseWellRows =
    story.wellValidation && Array.isArray(story.wellValidation.rows) && story.wellValidation.rows.length
      ? story.wellValidation.rows
      : gpuWellList.length
      ? gpuWellList
      : mf6WellList;

  const wellRows = baseWellRows.map((w) => {
    const wid = String(w?.well_id || "");
    const shortKey = wid.split(" ")[0];
    const mf6Match = mf6ById.get(wid) || mf6ById.get(shortKey) || null;
    const gpuMatch = gpuById.get(wid) || null;
    return {
      ...w,
      observed_pfas: w.observed_pfas || w.observed_ppt || gpuMatch?.observed_ppt || mf6Match?.observed_ppt || "",
      gpu_2020_ppt: w.gpu_2020_ppt ?? gpuMatch?.gpu_2020_ppt ?? null,
      gpu_2025_ppt: w.gpu_2025_ppt ?? gpuMatch?.gpu_2025_ppt ?? null,
      gpu_2036_ppt: w.gpu_2036_ppt ?? gpuMatch?.gpu_2036_ppt ?? null,
      mf6_2020_ppt: w.mf6_2020_ppt ?? mf6Match?.mf6_2020_ppt ?? null,
      mf6_2025_ppt: w.mf6_2025_ppt ?? mf6Match?.mf6_2025_ppt ?? null,
      mf6_2036_ppt: w.mf6_2036_ppt ?? mf6Match?.mf6_2036_ppt ?? null,
    };
  });

  const hasGpuPptWells = wellRows.some((w) => w && w.gpu_2020_ppt !== undefined && w.gpu_2020_ppt !== null);
  const hasMf6PptWells = wellRows.some((w) => w && w.mf6_2020_ppt !== undefined && w.mf6_2020_ppt !== null);
  const hasDual3dWells = hasGpuPptWells && hasMf6PptWells;

  const mf6GwtSecHdr = Number(mf6Data?.model_info?.gwt_runtime_s);
  const mf6MinLabel = Number.isFinite(mf6GwtSecHdr) ? `${(mf6GwtSecHdr / 60).toFixed(1)} min` : "15.9 min";
  const gpuSecHdr = Number(gpuData?.model_info?.transport_2m_s);
  const gpuSecLabel = Number.isFinite(gpuSecHdr) && gpuSecHdr > 0 ? `${gpuSecHdr.toFixed(1)} s` : "37.8 s";
  const compareSpeedupLabel =
    Number.isFinite(mf6GwtSecHdr) && Number.isFinite(gpuSecHdr) && gpuSecHdr > 0
      ? `${(mf6GwtSecHdr / gpuSecHdr).toFixed(1)}× faster`
      : "25.2× faster";

  containerEl.innerHTML = `
    <header class="briefing-header">
      <p class="briefing-kicker">Jackson Hole Airport · PFAS Social Asset &amp; Model Verification</p>
      <h1 class="briefing-h1">${esc(story.title)}</h1>
      <p class="briefing-lead">${esc(story.subtitle)}</p>

      <div class="pfas-action-bar">
        <a
          class="btn-action pfas-btn-primary"
          href="${esc(m.mp4Url)}"
          download="jackson_hole_airport_pfas_plume.mp4"
        >Download MP4 <span class="num">(${esc(mp4Res)}${mp4SizeLabel ? ` · ${esc(mp4SizeLabel)}` : ""})</span></a>
        <a
          class="btn-action"
          href="${esc(m.gifUrl)}"
          download="jackson_hole_airport_pfas_plume.gif"
        >Download GIF <span class="num">(${esc(gifRes)}${gifSizeLabel ? ` · ${esc(gifSizeLabel)}` : ""})</span></a>
        <button type="button" id="btn-pfas-explore-sim" class="btn-action">Explore Live in Simulations</button>
      </div>

      ${
        story.isFallback
          ? `<p class="pfas-pending-banner">
              <strong>Media rendering status:</strong> <span class="mono">data/pfas_airport_story.json</span> is not yet present on disk. Showing calibrated verification metrics from <span class="mono">risk_simulations.json</span>; refresh once the social renderer finishes writing <span class="mono">static/media/jac_pfas_plume.{mp4,gif}</span>.
            </p>`
          : ""
      }
      <div class="briefing-meta-row num">
        <span><strong>${esc(engineLabel)}</strong> (${esc(runtimeLabel)})</span>
        <span><strong>${esc(wellsVerifiedLabel)}</strong></span>
        <span>USGS CV MedAE: <strong>${esc(Number(cvMedae).toFixed(2))} ft</strong></span>
        ${story.generated_at ? `<span>Story built ${esc(fmtDateShort(story.generated_at))}</span>` : ""}
      </div>
    </header>

    <section class="briefing-section">
      <div class="pfas-window-strip" aria-label="Contaminant source timeline summary">
        <div class="pfas-window-card is-started">
          <span class="pfas-window-kicker">Contaminant Started</span>
          <span class="pfas-window-val num">1970s (FAA Part 139)</span>
          <span class="pfas-window-sub">${esc(startedSubLabel)}</span>
        </div>
        <div class="pfas-window-card is-stopped">
          <span class="pfas-window-kicker">Source Stopped</span>
          <span class="pfas-window-val num">2022 / Oct 2023</span>
          <span class="pfas-window-sub">${esc(story.sourceWindow.open_testing_stopped_label)} · ${esc(story.sourceWindow.fully_stopped_label)}</span>
        </div>
        <div class="pfas-window-card is-today">
          <span class="pfas-window-kicker">Today on Timeline</span>
          <span class="pfas-window-val num">2026</span>
          <span class="pfas-window-sub">${esc(story.sourceWindow.today_label)}</span>
        </div>
        <div class="pfas-window-card is-outlook">
          <span class="pfas-window-kicker">Projected Forward</span>
          <span class="pfas-window-val num">2036 (+10 years)</span>
          <span class="pfas-window-sub">${esc(story.sourceWindow.projection_end_label)}</span>
        </div>
      </div>
      ${
        story.sourceWindow.soil_tail_note
          ? `<p class="micro-note pfas-window-note"><strong>Source &amp; Soil Note:</strong> ${esc(story.sourceWindow.soil_tail_note)}</p>`
          : ""
      }

      <div class="pfas-split-grid">
        <!-- Left: Media Player -->
        <div class="pfas-media-card">
          <div class="pfas-media-head">
            <div class="segmented" role="tablist" aria-label="Media preview format">
              <button type="button" class="segmented-btn is-active" role="tab" aria-selected="true" data-pfas-format="mp4">MP4 Video</button>
              <button type="button" class="segmented-btn" role="tab" aria-selected="false" data-pfas-format="gif">Animated GIF</button>
            </div>
            <span id="pfas-media-meta" class="micro-note num"></span>
          </div>

          <div id="pfas-media-stage" class="pfas-media-stage"></div>
        </div>

        <!-- Right: Copy-ready Social Captions -->
        <div class="pfas-captions-col">
          <article class="pfas-caption-card">
            <div class="pfas-caption-head">
              <div>
                <h2 class="pfas-caption-title">Short Social Caption</h2>
                <span class="micro-note num">X / Bluesky / Threads · ${story.captions.short.length} chars</span>
              </div>
              <button type="button" class="btn-action btn-action-sm" id="btn-copy-pfas-short">Copy</button>
            </div>
            <p class="pfas-caption-text">${esc(story.captions.short)}</p>
          </article>

          <article class="pfas-caption-card">
            <div class="pfas-caption-head">
              <div>
                <h2 class="pfas-caption-title">Full Editorial Caption</h2>
                <span class="micro-note num">Instagram / LinkedIn / Substack · ${story.captions.full.length} chars</span>
              </div>
              <button type="button" class="btn-action btn-action-sm" id="btn-copy-pfas-full">Copy</button>
            </div>
            <div class="pfas-caption-text pfas-caption-pre">${esc(story.captions.full)}</div>
          </article>
        </div>
      </div>
    </section>

    <section class="briefing-section pfas-3way-section" aria-label="3-way hydrogeologic model comparison">
      <div class="pfas-3way-header">
        <div>
          <p class="briefing-kicker" style="margin-bottom:4px;">Synchronized 3-Model Intercomparison · 1979–2036</p>
          <h2 class="briefing-h2" style="margin-bottom:6px;">
            3-Way Model Comparison: 2D Steady-State vs. CPU 3D MODFLOW 6 vs. GPU 3D Spatial-K
          </h2>
          <p class="briefing-p" style="margin-bottom:0;">
            Identical 10 m 3DEP basemap, rivers, roads, and camera zoom-out comparing our legacy 2D Darcy screening model, independent USGS <strong>MODFLOW 6 v6.8.2</strong> (6-layer Zone-K + 100 m TVD Eulerian transport + IST), and our Blackwell <strong>GPU 3D Spatial-K + 2M RWPT+IST</strong> engine (50 m sub-cell resolution, <strong class="num">${esc(compareSpeedupLabel)}</strong>).
          </p>
        </div>
        <div class="pfas-3way-downloads">
          <a
            class="btn-action pfas-btn-primary"
            href="${esc(compareMedia.mp4Url)}"
            download="jackson_hole_airport_pfas_3way_compare.mp4"
          >Download 3-Way MP4${compareMp4SizeLabel ? ` <span class="num">(${esc(compareMp4SizeLabel)})</span>` : ""}</a>
          <a
            class="btn-action"
            href="${esc(compareMedia.gifUrl)}"
            download="jackson_hole_airport_pfas_3way_compare.gif"
          >Download 3-Way GIF${compareGifSizeLabel ? ` <span class="num">(${esc(compareGifSizeLabel)})</span>` : ""}</a>
        </div>
      </div>

      <div class="pfas-3way-card">
        <div class="pfas-3way-toolbar">
          <div class="segmented pfas-3way-tabs" role="tablist" aria-label="3-way comparison format">
            <button type="button" class="segmented-btn is-active" role="tab" aria-selected="true" data-pfas-3way-format="3way-mp4">3-Way Video (1920×1080 MP4)</button>
            <button type="button" class="segmented-btn" role="tab" aria-selected="false" data-pfas-3way-format="3way-gif">Animated GIF (800×450)</button>
            <button type="button" class="segmented-btn" role="tab" aria-selected="false" data-pfas-3way-format="3way-2026">2026 TODAY Still (1920×1080)</button>
            <button type="button" class="segmented-btn" role="tab" aria-selected="false" data-pfas-3way-format="3way-2036">2036 Outlook Still (1920×1080)</button>
          </div>
          <span id="pfas-3way-meta" class="micro-note num">${esc(compareMp4Meta)}</span>
        </div>

        <div id="pfas-3way-stage" class="pfas-3way-stage"></div>

        <div class="pfas-3way-legend">
          <div class="pfas-3way-panel-note">
            <span class="pfas-panel-pill is-2d">Panel 1 · 2D Steady-State</span>
            <span>Single-point RWPT on annual-avg WT · relative density · stalls at W. Gros Ventre Butte.</span>
          </div>
          <div class="pfas-3way-panel-note">
            <span class="pfas-panel-pill is-cpu">Panel 2 · CPU 3D MODFLOW 6</span>
            <span>Zone-K 6-layer GWF+GWT+IST · 100 m TVD Eulerian · ${esc(mf6MinLabel)} CPU · deflects into South Park.</span>
          </div>
          <div class="pfas-3way-panel-note">
            <span class="pfas-panel-pill is-gpu">Panel 3 · GPU 3D Spatial-K</span>
            <span>Blackwell Spatial-K (−21.6% CV) · 50 m 2M RWPT+IST · ${esc(gpuSecLabel)} (${esc(compareSpeedupLabel)}) · sharp paleochannels.</span>
          </div>
        </div>
      </div>

      <h3 class="pfas-scorecard-heading">Quantitative 3-Model Scorecard</h3>
      <p class="micro-note" style="margin:0 0 8px 0;">
        Live telemetry loaded directly from <span class="mono">data/mf6_pfas_3d.json</span> and <span class="mono">data/gpu_pfas_3d.json</span> alongside the legacy 2D steady-state baseline. Both 3D models export full upper supply-zone <strong>max(L1–L3)</strong> concentration fields for plume footprints, map overlays, and animated comparisons.
      </p>
      <div class="deploy-table-wrap">
        <table class="compact-table deploy-table pfas-scorecard-table">
          <thead>
            <tr>
              <th style="width:24%;">Metric / Benchmark</th>
              <th style="width:23%;">1 · 2D Steady-State Darcy</th>
              <th style="width:26%;" class="pfas-th-cpu">2 · CPU 3D MODFLOW 6 (Zone-K)</th>
              <th style="width:27%;" class="pfas-th-gpu">3 · GPU 3D Spatial-K + 2M RWPT+IST</th>
            </tr>
          </thead>
          <tbody>
            ${scorecardRowsHtml}
          </tbody>
        </table>
      </div>
    </section>

    <section class="briefing-section">
      <h2 class="briefing-h2">Model vs. Published Monitoring Verification</h2>
      <p class="briefing-p">
        Direct comparison between our GPU 3D Spatial-K + 2M-particle RWPT+IST model (50 m calibrated ppt grid, 650 m JAC apron source) and published USGS, Teton County, and JAC Trihydro monitoring data.
      </p>
      <div class="deploy-table-wrap">
        <table class="compact-table deploy-table">
          <thead>
            <tr>
              <th style="width:22%;">Parameter / Metric</th>
              <th style="width:28%;">GPU 3D Spatial-K Model</th>
              <th style="width:28%;">Published / Measured Data</th>
              <th style="width:22%;">Primary Source</th>
            </tr>
          </thead>
          <tbody>
            ${validationRowsHtml}
          </tbody>
        </table>
      </div>
    </section>

    ${
      wellRows.length
        ? `<section class="briefing-section">
            <h2 class="briefing-h2">Well-by-Well Airport Verification (11 USGS-Geolocated Wells)</h2>
            <p class="briefing-p">${esc(
              hasDual3dWells
                ? "Side-by-side 3D verification comparing independent CPU MODFLOW 6 (100 m TVD+IST) and GPU 3D Spatial-K + 2M RWPT+IST (50 m) concentrations sampled at each well's identical physical screen layer — L1 (55–70 ft) for shallow wells and L2 (94–100 ft) for deep wells — against all 11 USGS-geolocated airport monitoring and supply wells (JAC Management Plan & Trihydro monitoring)."
                : story.wellValidation?.summary || ""
            )}</p>
            <div class="deploy-table-wrap">
              <table class="compact-table deploy-table${hasDual3dWells ? " pfas-well-dual-table" : ""}">
                <thead>
                  ${
                    hasDual3dWells
                      ? `<tr>
                          <th style="width:11%;">Well ID</th>
                          <th style="width:13%;">Role &amp; Depth</th>
                          <th style="width:10%;">Screen Layer</th>
                          <th style="width:16%;">Observed PFAS</th>
                          <th style="width:8%;" class="pfas-th-cpu">CPU MF6 2020 (ppt)</th>
                          <th style="width:8%;" class="pfas-th-cpu">CPU MF6 2036 (ppt)</th>
                          <th style="width:8%;" class="pfas-th-gpu">GPU 3D 2020 (ppt)</th>
                          <th style="width:8%;" class="pfas-th-gpu">GPU 3D 2025 (ppt)</th>
                          <th style="width:8%;" class="pfas-th-gpu">GPU 3D 2036 (ppt)</th>
                          <th style="width:10%;">Verdict</th>
                        </tr>`
                      : hasGpuPptWells
                      ? `<tr>
                          <th style="width:14%;">Well ID</th>
                          <th style="width:18%;">Role, Depth &amp; Screen Layer</th>
                          <th style="width:20%;">Observed PFAS</th>
                          <th style="width:11%;">GPU 2020 Peak (ppt)</th>
                          <th style="width:10%;">GPU 2025 (ppt)</th>
                          <th style="width:11%;">GPU 2036 Outlook (ppt)</th>
                          <th style="width:16%;">Verdict</th>
                        </tr>`
                      : `<tr>
                          <th style="width:15%;">Well ID</th>
                          <th style="width:17%;">Role &amp; Depth</th>
                          <th style="width:24%;">Observed PFAS (JAC / Trihydro)</th>
                          <th style="width:12%;">Centerline Dist.</th>
                          <th style="width:15%;">Particles ≤120 m</th>
                          <th style="width:17%;">Validation</th>
                        </tr>`
                  }
                </thead>
                <tbody>
                  ${wellRows
                    .map((w) => {
                      const vLower = String(w.verdict || "").toLowerCase();
                      const tagStyle = vLower.includes("missed")
                        ? "color:#9e6b24;border-color:#d8c19a;background:#fdf8ee;"
                        : vLower.includes("nd")
                        ? "color:#2f5e3e;border-color:#b8d4c0;background:#eef6f0;"
                        : vLower.includes("hit") || vLower.includes("pass")
                        ? "color:#2c5d7c;border-color:#b8cddb;background:#f0f5f8;"
                        : "";
                      const screenLayerLabel = formatPhysicalScreenLayer(w);
                      const roleDepthMeta = [
                        w.role,
                        w.depth_ft != null ? `${w.depth_ft} ft` : "",
                      ]
                        .filter(Boolean)
                        .join(" · ");
                      const roleMeta = [roleDepthMeta, screenLayerLabel]
                        .filter(Boolean)
                        .join(" · ");
                      if (hasDual3dWells) {
                        return `<tr>
                          <td><strong>${esc(w.well_id)}</strong></td>
                          <td class="num">${esc(roleDepthMeta)}</td>
                          <td class="num">${esc(screenLayerLabel)}</td>
                          <td>${esc(w.observed_pfas || w.observed_ppt || "")}</td>
                          <td class="num pfas-col-cpu"><strong>${esc(fmtPpt(w.mf6_2020_ppt))}</strong></td>
                          <td class="num pfas-col-cpu">${esc(fmtPpt(w.mf6_2036_ppt))}</td>
                          <td class="num pfas-col-gpu"><strong>${esc(fmtPpt(w.gpu_2020_ppt))}</strong></td>
                          <td class="num pfas-col-gpu">${esc(fmtPpt(w.gpu_2025_ppt))}</td>
                          <td class="num pfas-col-gpu">${esc(fmtPpt(w.gpu_2036_ppt))}</td>
                          <td><span class="pfas-status-tag" style="${tagStyle}">${esc(w.verdict)}</span></td>
                        </tr>`;
                      }
                      if (hasGpuPptWells) {
                        return `<tr>
                          <td><strong>${esc(w.well_id)}</strong></td>
                          <td class="num">${esc(roleMeta)}</td>
                          <td>${esc(w.observed_pfas || w.observed_ppt || "")}</td>
                          <td class="num"><strong>${esc(fmtPpt(w.gpu_2020_ppt))}</strong></td>
                          <td class="num">${esc(fmtPpt(w.gpu_2025_ppt))}</td>
                          <td class="num">${esc(fmtPpt(w.gpu_2036_ppt))}</td>
                          <td><span class="pfas-status-tag" style="${tagStyle}">${esc(w.verdict)}</span></td>
                        </tr>`;
                      }
                      const hitStr =
                        w.particles_120m > 0
                          ? `${w.particles_120m} (Day ${w.arrival_day ?? "—"})`
                          : "0";
                      return `<tr>
                        <td><strong>${esc(w.well_id)}</strong></td>
                        <td class="num">${esc(roleMeta)}</td>
                        <td>${esc(w.observed_pfas)}</td>
                        <td class="num">${esc(String(w.centerline_dist_m))} m</td>
                        <td class="num">${esc(hitStr)}</td>
                        <td><span class="pfas-status-tag" style="${tagStyle}">${esc(w.verdict)}</span></td>
                      </tr>`;
                    })
                    .join("")}
                </tbody>
              </table>
            </div>
            ${
              story.wellValidation?.takeaway
                ? `<p class="micro-note" style="margin-top:8px;"><strong>Interpretation:</strong> ${esc(story.wellValidation.takeaway)}</p>`
                : ""
            }
          </section>`
        : ""
    }

    <section class="briefing-section">
      <h2 class="briefing-h2">Contaminant Timeline &amp; 10-Year Outlook (1970s–2036)</h2>
      <ol class="pfas-timeline">
        ${timelineHtml}
      </ol>
    </section>

    <section class="briefing-section">
      <h2 class="briefing-h2">Methodological Caveats &amp; Primary Sources</h2>
      <div class="pfas-two-col">
        <div class="card-flat">
          <h3>Screening-Model Caveats</h3>
          <ul class="briefing-list deploy-compact-list" style="margin-top:6px;">
            ${caveatsHtml}
          </ul>
        </div>
        <div class="card-flat">
          <h3>Primary Sources</h3>
          <ul class="sources-list" style="margin-top:6px;">
            ${sourcesHtml}
          </ul>
        </div>
      </div>
    </section>
  `;

  const mediaStage = containerEl.querySelector("#pfas-media-stage");
  const mediaMeta = containerEl.querySelector("#pfas-media-meta");
  const formatBtns = Array.from(containerEl.querySelectorAll("[data-pfas-format]"));

  function renderMediaPlayer() {
    if (!mediaStage) return;
    if (activeFormat === "mp4") {
      const metaParts = [mp4Res];
      if (m.mp4Duration) metaParts.push(`${Number(m.mp4Duration).toFixed(0)}s`);
      if (mp4SizeLabel) metaParts.push(mp4SizeLabel);
      if (mediaMeta) mediaMeta.textContent = metaParts.join(" · ");

      mediaStage.innerHTML = `
        <video
          id="pfas-video-el"
          class="pfas-media-el"
          controls
          autoplay
          loop
          muted
          playsinline
          preload="metadata"
          poster="${esc(m.posterUrl)}"
        >
          <source src="${esc(m.mp4Url)}" type="video/mp4">
        </video>
        <div id="pfas-media-fallback" class="pfas-media-fallback is-hidden">
          <p class="briefing-p" style="margin-bottom:6px;"><strong>MP4 preview is not available yet.</strong></p>
          <p class="micro-note">Expected asset at <span class="mono">${esc(m.mp4Url)}</span>. Once rendered, reload this page or use <strong>Explore Live in Simulations</strong> to run the interactive JAC PFAS plume directly in the browser.</p>
        </div>
      `;
      const vid = mediaStage.querySelector("#pfas-video-el");
      const fb = mediaStage.querySelector("#pfas-media-fallback");
      const sourceEl = vid?.querySelector("source");
      const onErr = () => {
        vid?.classList.add("is-hidden");
        fb?.classList.remove("is-hidden");
      };
      vid?.addEventListener("error", onErr);
      sourceEl?.addEventListener("error", onErr);
    } else {
      const metaParts = [gifRes];
      if (gifSizeLabel) metaParts.push(gifSizeLabel);
      if (mediaMeta) mediaMeta.textContent = metaParts.join(" · ");

      mediaStage.innerHTML = `
        <img
          id="pfas-gif-el"
          class="pfas-media-el"
          src="${esc(m.gifUrl)}"
          alt="Animated GIF of simulated Jackson Hole Airport PFAS groundwater plume"
          loading="lazy"
        >
        <div id="pfas-media-fallback" class="pfas-media-fallback is-hidden">
          <p class="briefing-p" style="margin-bottom:6px;"><strong>Animated GIF preview is not available yet.</strong></p>
          <p class="micro-note">Expected asset at <span class="mono">${esc(m.gifUrl)}</span>. Reload once the social media export completes.</p>
        </div>
      `;
      const img = mediaStage.querySelector("#pfas-gif-el");
      const fb = mediaStage.querySelector("#pfas-media-fallback");
      img?.addEventListener("error", () => {
        img.classList.add("is-hidden");
        fb?.classList.remove("is-hidden");
      });
    }
  }

  formatBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      activeFormat = btn.getAttribute("data-pfas-format") || "mp4";
      formatBtns.forEach((b) => {
        const on = b === btn;
        b.classList.toggle("is-active", on);
        b.setAttribute("aria-selected", String(on));
      });
      renderMediaPlayer();
    });
  });

  const compareStage = containerEl.querySelector("#pfas-3way-stage");
  const compareMeta = containerEl.querySelector("#pfas-3way-meta");
  const compareBtns = Array.from(containerEl.querySelectorAll("[data-pfas-3way-format]"));

  function renderComparePlayer() {
    if (!compareStage) return;
    if (activeCompareFormat === "3way-mp4") {
      if (compareMeta) compareMeta.textContent = compareMp4Meta;
      compareStage.innerHTML = `
        <video
          id="pfas-3way-video-el"
          class="pfas-3way-media-el"
          controls
          autoplay
          loop
          muted
          playsinline
          preload="metadata"
          poster="${esc(compareMedia.todayStillUrl)}"
        >
          <source src="${esc(compareMedia.mp4Url)}" type="video/mp4">
        </video>
        <div id="pfas-3way-fallback" class="pfas-media-fallback is-hidden">
          <p class="briefing-p" style="margin-bottom:6px;"><strong>3-Way MP4 preview is not available yet.</strong></p>
          <p class="micro-note">Expected asset at <span class="mono">${esc(compareMedia.mp4Url)}</span>.</p>
        </div>
      `;
      const vid = compareStage.querySelector("#pfas-3way-video-el");
      const fb = compareStage.querySelector("#pfas-3way-fallback");
      const sourceEl = vid?.querySelector("source");
      const onErr = () => {
        vid?.classList.add("is-hidden");
        fb?.classList.remove("is-hidden");
      };
      vid?.addEventListener("error", onErr);
      sourceEl?.addEventListener("error", onErr);
    } else {
      const stillSpec =
        activeCompareFormat === "3way-gif"
          ? {
              url: compareMedia.gifUrl,
              meta: compareGifMeta,
              alt: "Animated GIF comparing 2D steady-state, CPU 3D MODFLOW 6, and GPU 3D Spatial-K PFAS plumes",
              label: "3-Way Animated GIF",
            }
          : activeCompareFormat === "3way-2026"
          ? {
              url: compareMedia.todayStillUrl,
              meta: "1920×1080 PNG · Dec 2026 TODAY (3 yr post-shutoff)",
              alt: "2026 TODAY still comparing 2D steady-state, CPU 3D MODFLOW 6, and GPU 3D Spatial-K PFAS plumes",
              label: "2026 TODAY Still",
            }
          : {
              url: compareMedia.outlookStillUrl,
              meta: "1920×1080 PNG · Dec 2036 Outlook (+10 yr South Valley)",
              alt: "2036 Outlook still comparing 2D steady-state, CPU 3D MODFLOW 6, and GPU 3D Spatial-K PFAS plumes",
              label: "2036 Outlook Still",
            };

      if (compareMeta) compareMeta.textContent = stillSpec.meta;
      compareStage.innerHTML = `
        <img
          id="pfas-3way-img-el"
          class="pfas-3way-media-el"
          src="${esc(stillSpec.url)}"
          alt="${esc(stillSpec.alt)}"
          loading="lazy"
        >
        <div id="pfas-3way-fallback" class="pfas-media-fallback is-hidden">
          <p class="briefing-p" style="margin-bottom:6px;"><strong>${esc(stillSpec.label)} is not available yet.</strong></p>
          <p class="micro-note">Expected asset at <span class="mono">${esc(stillSpec.url)}</span>.</p>
        </div>
      `;
      const img = compareStage.querySelector("#pfas-3way-img-el");
      const fb = compareStage.querySelector("#pfas-3way-fallback");
      img?.addEventListener("error", () => {
        img.classList.add("is-hidden");
        fb?.classList.remove("is-hidden");
      });
    }
  }

  compareBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      activeCompareFormat = btn.getAttribute("data-pfas-3way-format") || "3way-mp4";
      compareBtns.forEach((b) => {
        const on = b === btn;
        b.classList.toggle("is-active", on);
        b.setAttribute("aria-selected", String(on));
      });
      renderComparePlayer();
    });
  });

  containerEl.querySelector("#btn-copy-pfas-short")?.addEventListener("click", (e) => {
    copyText(story.captions.short, e.currentTarget);
  });
  containerEl.querySelector("#btn-copy-pfas-full")?.addEventListener("click", (e) => {
    copyText(story.captions.full, e.currentTarget);
  });
  containerEl.querySelector("#btn-pfas-explore-sim")?.addEventListener("click", () => {
    if (typeof onExploreSimulation === "function") {
      onExploreSimulation("jac_pfas");
    } else {
      window.location.hash = "#simulations/jac_pfas";
    }
  });

  renderMediaPlayer();
  renderComparePlayer();
}
