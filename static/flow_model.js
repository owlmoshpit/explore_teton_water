// Pure zero-dependency ES module for Jackson Hole groundwater flow field sampling,
// deterministic 3D random-walk contaminant plume transport, drinking-water well
// interception, and shared reactive state between Map and Cross-Section views.

export const M_TO_FT = 3.280839895013123;
export const FT_TO_M = 0.3048;

const DEG_TO_RAD = Math.PI / 180;
const RAD_TO_DEG = 180 / Math.PI;
const WELL_CAPTURE_RADIUS_M = 85.0;
const WELL_VERTICAL_TOL_FT = 6.0;
const MIN_ACTIVE_PARTICLE_MASS = 0.02;

export const DEFAULT_HYDRO_CLASSES = Object.freeze({
  1: Object.freeze({
    id: 1,
    label: "Floodplain / Active Alluvium",
    kFtDay: 350,
    ne: 0.25,
    vVadFtDay: 6.0,
  }),
  2: Object.freeze({
    id: 2,
    label: "Terrace Gravel / Glacial Outwash",
    kFtDay: 220,
    ne: 0.22,
    vVadFtDay: 4.0,
  }),
  3: Object.freeze({
    id: 3,
    label: "Alluvial Fan / Colluvium",
    kFtDay: 90,
    ne: 0.18,
    vVadFtDay: 2.0,
  }),
  4: Object.freeze({
    id: 4,
    label: "Glacial Till / Moraine",
    kFtDay: 25,
    ne: 0.15,
    vVadFtDay: 0.8,
  }),
  5: Object.freeze({
    id: 5,
    label: "Loess / Swamp / Fine Valley Fill",
    kFtDay: 8,
    ne: 0.12,
    vVadFtDay: 0.35,
  }),
  6: Object.freeze({
    id: 6,
    label: "Bedrock / Upland Fractured Rock",
    kFtDay: 2,
    ne: 0.05,
    vVadFtDay: 0.15,
  }),
});

export const DEFAULT_CONTAMINANTS = Object.freeze({
  nitrate: Object.freeze({
    id: "nitrate",
    label: "Nitrate (NO₃-N)",
    shortLabel: "Nitrate",
    halfLifeDays: Infinity,
    retardationByClass: Object.freeze({ 1: 1.0, 2: 1.0, 3: 1.0, 4: 1.0, 5: 1.0, 6: 1.0 }),
    maxPlumeThicknessFt: null,
    color: "#a84a28",
    mclLabel: "10 mg/L EPA MCL",
    summary: "Conservative in oxic alluvial gravel; minimal sorption (R = 1.0).",
  }),
  ecoli: Object.freeze({
    id: "ecoli",
    label: "E. coli / Septic Pathogens",
    shortLabel: "E. coli",
    halfLifeDays: 14.0,
    retardationByClass: Object.freeze({ 1: 1.2, 2: 1.2, 3: 1.2, 4: 1.2, 5: 1.2, 6: 1.2 }),
    maxPlumeThicknessFt: null,
    color: "#8b3a62",
    mclLabel: "0 CFU/100 mL EPA MCL",
    summary: "Strong vadose filtration and biological die-off; highest risk where water table is shallow.",
  }),
  phosphorus: Object.freeze({
    id: "phosphorus",
    label: "Phosphorus (PO₄)",
    shortLabel: "Phosphorus",
    halfLifeDays: Infinity,
    retardationByClass: Object.freeze({ 1: 3.5, 2: 3.5, 3: 9.0, 4: 9.0, 5: 9.0, 6: 9.0 }),
    maxPlumeThicknessFt: null,
    color: "#9e6b24",
    mclLabel: "Eutrophication nutrient",
    summary: "Strongly retarded by mineral sorption (R = 3.5 in coarse gravel, 9.0 in finer units).",
  }),
  benzene: Object.freeze({
    id: "benzene",
    label: "Benzene / Fuel LNAPL",
    shortLabel: "Benzene",
    halfLifeDays: 180,
    retardationByClass: Object.freeze({ 1: 1.5, 2: 1.5, 3: 1.5, 4: 1.5, 5: 1.5, 6: 1.5 }),
    maxPlumeThicknessFt: 40,
    color: "#5b4a7a",
    mclLabel: "5 µg/L EPA MCL",
    summary: "Light hydrocarbon plume remaining near the upper saturated zone with aerobic biodegradation.",
  }),
  pfas: Object.freeze({
    id: "pfas",
    label: "PFAS (PFOA/PFOS)",
    shortLabel: "PFAS",
    halfLifeDays: Infinity,
    retardationByClass: Object.freeze({ 1: 1.4, 2: 1.4, 3: 1.4, 4: 2.0, 5: 2.0, 6: 1.5 }),
    maxPlumeThicknessFt: null,
    color: "#6b4c9a",
    mclLabel: "4.0 ppt EPA MCL (Apr 2024)",
    summary:
      "Per- and polyfluoroalkyl substances (AFFF legacy); persistent (no biotic decay), mild sorption in coarse glacial outwash (R=1.4), EPA 4.0 ppt MCL (Apr 2024).",
  }),
});

export const DEFAULT_SCENARIOS = Object.freeze([
  Object.freeze({
    id: "wilson_septic",
    label: "Wilson Residential Septic",
    shortLabel: "Wilson Septic",
    lon: -110.8755,
    lat: 43.4998,
    releaseLevel: "surface_4ft",
    customDepthFt: 4,
    contaminantId: "nitrate",
    timeDays: 365,
  }),
  Object.freeze({
    id: "tvwsd_uic",
    label: "Teton Village Class V UIC",
    shortLabel: "Teton Village UIC",
    lon: -110.8279,
    lat: 43.5828,
    releaseLevel: "deep_custom",
    customDepthFt: 20,
    contaminantId: "phosphorus",
    timeDays: 365,
  }),
  Object.freeze({
    id: "hoback_septic",
    label: "Hoback Junction Septic Bench",
    shortLabel: "Hoback Septic",
    lon: -110.7295,
    lat: 43.3245,
    releaseLevel: "surface_4ft",
    customDepthFt: 4,
    contaminantId: "nitrate",
    timeDays: 365,
  }),
  Object.freeze({
    id: "pub_place",
    label: "S. Hwy 89 / Pub Place Corridor",
    shortLabel: "Pub Place / S. Hwy 89",
    lon: -110.77593,
    lat: 43.42017,
    releaseLevel: "surface_4ft",
    customDepthFt: 4,
    contaminantId: "nitrate",
    timeDays: 365,
  }),
  Object.freeze({
    id: "mogul_benzene",
    label: "Mogul / N. Cache St. Plume",
    shortLabel: "Mogul / N. Cache",
    lon: -110.76298,
    lat: 43.48271,
    releaseLevel: "water_table",
    customDepthFt: 5,
    contaminantId: "benzene",
    timeDays: 365,
  }),
  Object.freeze({
    id: "jac_pfas",
    label: "Jackson Hole Airport (JAC) — AFFF PFAS",
    shortLabel: "JAC Airport PFAS",
    lon: -110.7370,
    lat: 43.6030,
    releaseLevel: "surface_4ft",
    customDepthFt: 4,
    contaminantId: "pfas",
    timeDays: 365,
  }),
]);

export const DEFAULT_STREAM_REGIMES = Object.freeze({
  0: Object.freeze({
    code: 0,
    key: "none",
    streamId: null,
    label: "No stream capture",
    gaining: false,
    dCapFt: 0.0,
    baseProb: 0.0,
  }),
  1: Object.freeze({
    code: 1,
    key: "fish_creek_upper",
    streamId: "fish_creek",
    label: "Fish Creek (Teton Village Reach 1)",
    gaining: true,
    dCapFt: 30.0,
    baseProb: 0.72,
  }),
  2: Object.freeze({
    code: 2,
    key: "fish_creek_wilson",
    streamId: "fish_creek",
    label: "Fish Creek (Resor's–Wilson Reach 2–6)",
    gaining: true,
    dCapFt: 18.0,
    baseProb: 0.65,
  }),
  3: Object.freeze({
    code: 3,
    key: "flat_creek_gaining",
    streamId: "flat_creek",
    label: "Flat Creek (Lower Refuge–Jackson–South Park)",
    gaining: true,
    dCapFt: 24.0,
    baseProb: 0.62,
  }),
  4: Object.freeze({
    code: 4,
    key: "snake_river_sink",
    streamId: "snake_river",
    label: "Snake River (South Park–Hoback Canyon)",
    gaining: true,
    dCapFt: 150.0,
    baseProb: 0.92,
  }),
  5: Object.freeze({
    code: 5,
    key: "hoback_river_sink",
    streamId: "hoback_river",
    label: "Hoback River (Hoback Junction)",
    gaining: true,
    dCapFt: 150.0,
    baseProb: 0.92,
  }),
  6: Object.freeze({
    code: 6,
    key: "snake_river_losing",
    streamId: "snake_river",
    label: "Snake River (Moose–Wilson Bridge, losing)",
    gaining: false,
    dCapFt: 0.0,
    baseProb: 0.0,
  }),
  7: Object.freeze({
    code: 7,
    key: "snake_river_trans",
    streamId: "snake_river",
    label: "Snake River (Wilson Bridge–Upper South Park)",
    gaining: true,
    dCapFt: 45.0,
    baseProb: 0.18,
  }),
  8: Object.freeze({
    code: 8,
    key: "flat_creek_losing",
    streamId: "flat_creek",
    label: "Flat Creek (Upper Elk Refuge, losing)",
    gaining: false,
    dCapFt: 0.0,
    baseProb: 0.0,
  }),
});

const STREAM_DISPLAY_LABELS = Object.freeze({
  fish_creek: "Fish Creek",
  flat_creek: "Flat Creek",
  snake_river: "Snake River",
  hoback_river: "Hoback River",
});

export const FLOW_CADENCE_STOPS = Object.freeze([
  0, 1, 2, 3, 4, 5, 6, 7, 14, 21, 30, 60, 90, 120, 150, 180, 210, 240, 270, 300,
  330, 365, 730, 1095, 1460, 1825,
]);

export const FLOW_TIMELINE_SEGMENTS = Object.freeze([
  Object.freeze({ u0: 0.0, u1: 0.28, d0: 0, d1: 7 }),
  Object.freeze({ u0: 0.28, u1: 0.50, d0: 7, d1: 30 }),
  Object.freeze({ u0: 0.50, u1: 0.82, d0: 30, d1: 365 }),
  Object.freeze({ u0: 0.82, u1: 1.00, d0: 365, d1: 1825 }),
]);

export const FLOW_TIMELINE_TICKS = Object.freeze([
  Object.freeze({ day: 0, label: "0" }),
  Object.freeze({ day: 1, label: "1d" }),
  Object.freeze({ day: 7, label: "7d" }),
  Object.freeze({ day: 30, label: "1m" }),
  Object.freeze({ day: 180, label: "6m" }),
  Object.freeze({ day: 365, label: "1y" }),
  Object.freeze({ day: 1825, label: "5y" }),
]);

// --- Utility helpers ---

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

export function sliderToDays(u) {
  const x = clamp(Number(u) || 0, 0, 1);
  for (let i = 0; i < FLOW_TIMELINE_SEGMENTS.length; i++) {
    const seg = FLOW_TIMELINE_SEGMENTS[i];
    if (x <= seg.u1 || i === FLOW_TIMELINE_SEGMENTS.length - 1) {
      const span = seg.u1 - seg.u0;
      const t = span > 0 ? clamp((x - seg.u0) / span, 0, 1) : 0;
      return seg.d0 + t * (seg.d1 - seg.d0);
    }
  }
  return 1825;
}

export function daysToSlider(days) {
  const d = clamp(Number(days) || 0, 0, 1825);
  for (let i = 0; i < FLOW_TIMELINE_SEGMENTS.length; i++) {
    const seg = FLOW_TIMELINE_SEGMENTS[i];
    if (d <= seg.d1 || i === FLOW_TIMELINE_SEGMENTS.length - 1) {
      const span = seg.d1 - seg.d0;
      const t = span > 0 ? clamp((d - seg.d0) / span, 0, 1) : 0;
      return seg.u0 + t * (seg.u1 - seg.u0);
    }
  }
  return 1.0;
}

export function advancePlaybackDays(currentDays, dtSec, playSpeed = 1, baseFullCycleSec = 36) {
  const dt = Math.max(0, Number(dtSec) || 0);
  const speed = Math.max(0.05, Number(playSpeed) || 1);
  const cycle = Math.max(1, Number(baseFullCycleSec) || 36);
  const cur = clamp(Number(currentDays) || 0, 0, 1825);
  const uNext = daysToSlider(cur) + (dt * speed) / cycle;
  if (uNext >= 1.0) return 1825;
  return sliderToDays(uNext);
}

export function getCadenceAdjacentDay(currentDays, direction = 1) {
  const d = clamp(Number(currentDays) || 0, 0, 1825);
  const dir = Number(direction) >= 0 ? 1 : -1;
  const eps = 1e-4;
  if (dir > 0) {
    for (let i = 0; i < FLOW_CADENCE_STOPS.length; i++) {
      if (FLOW_CADENCE_STOPS[i] > d + eps) return FLOW_CADENCE_STOPS[i];
    }
    return FLOW_CADENCE_STOPS[FLOW_CADENCE_STOPS.length - 1];
  }
  for (let i = FLOW_CADENCE_STOPS.length - 1; i >= 0; i--) {
    if (FLOW_CADENCE_STOPS[i] < d - eps) return FLOW_CADENCE_STOPS[i];
  }
  return FLOW_CADENCE_STOPS[0];
}

export function formatFlowTimeLabel(days) {
  const d = clamp(Number(days) || 0, 0, 1825);
  if (d < 0.05) return "Day 0";
  if (d < 7 - 1e-4) {
    const rounded = Math.abs(d - Math.round(d)) < 0.08 ? String(Math.round(d)) : d.toFixed(1);
    return `Day ${rounded}`;
  }
  if (Math.abs(d - 7) < 0.08) return "Day 7 (1 wk)";
  if (d < 30 - 1e-4) {
    const dInt = Math.round(d);
    if (dInt === 14 || dInt === 21 || dInt === 28) {
      return `Day ${dInt} (${dInt / 7} wk)`;
    }
    return `Day ${dInt}`;
  }
  if (d < 365 - 0.5) {
    const dInt = Math.round(d);
    const mo = dInt / 30;
    const moStr = Math.abs(mo - Math.round(mo)) < 0.08 ? String(Math.round(mo)) : mo.toFixed(1);
    return `Day ${dInt} (${moStr} mo)`;
  }
  const dInt = Math.round(d);
  const yr = d / 365;
  const yrStr = Math.abs(yr - Math.round(yr)) < 0.03 ? String(Math.round(yr)) : yr.toFixed(1);
  return `Year ${yrStr} (${dInt} d)`;
}

export function formatStreamDischargeSummary(stats, source = null) {
  if (!stats || typeof stats !== "object") return "No discharge data";
  const byStream = Array.isArray(stats.byStream) ? stats.byStream : [];
  const streamPct = Number(stats.streamDischargedPct) || 0;
  const underflowPct = Number(stats.underflowPct) || 0;
  const boundaryCount = Number(stats.boundaryExitCount) || 0;

  if (byStream.length > 0 && streamPct > 0) {
    const parts = byStream.map((s) => {
      const pctStr = s.pct >= 10 ? `${Math.round(s.pct)}%` : `${s.pct.toFixed(1)}%`;
      const arr =
        isFiniteNum(s.earliestDay)
          ? ` (1st arrival Day ${s.earliestDay < 10 ? s.earliestDay.toFixed(1) : Math.round(s.earliestDay)})`
          : "";
      return `${pctStr} ${s.label}${arr}`;
    });
    if (underflowPct >= 0.5) {
      parts.push(`${Math.round(underflowPct)}% underflow`);
    }
    return parts.join("; ");
  }

  if (underflowPct >= 0.5) {
    return `0% stream capture (${Math.round(underflowPct)}% underflow past gaining stream)`;
  }
  if (source && source.streamCode > 0 && !source.streamGaining) {
    return `0% stream capture (${source.streamLabel || "losing reach"})`;
  }
  if (boundaryCount > 0) {
    return `0% stream capture (${Math.round(stats.dischargedPct || 0)}% exited modeled domain)`;
  }
  return "0% stream capture (in aquifer)";
}

function isFiniteNum(v) {
  return typeof v === "number" && Number.isFinite(v);
}

function toFiniteOrNull(v) {
  if (v === null || v === undefined || v === "") return null;
  const n = Number(v);
  return Number.isFinite(n) ? n : null;
}

function metersPerDegLat(latDeg) {
  const rad = latDeg * DEG_TO_RAD;
  return 111132.92 - 559.82 * Math.cos(2 * rad) + 1.175 * Math.cos(4 * rad);
}

function metersPerDegLon(latDeg) {
  const rad = latDeg * DEG_TO_RAD;
  return 111412.84 * Math.cos(rad) - 93.5 * Math.cos(3 * rad);
}

/**
 * Deterministic 32-bit seeded PRNG (Mulberry32) yielding floats in [0, 1).
 */
export function mulberry32(seed) {
  let a = (Number(seed) >>> 0) || 1;
  return function nextRand() {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function createGaussianRng(rng) {
  let hasSpare = false;
  let spare = 0;
  return function nextGaussian() {
    if (hasSpare) {
      hasSpare = false;
      return spare;
    }
    const u1 = Math.max(1e-12, rng());
    const u2 = rng();
    const mag = Math.sqrt(-2.0 * Math.log(u1));
    const theta = 2.0 * Math.PI * u2;
    spare = mag * Math.sin(theta);
    hasSpare = true;
    return mag * Math.cos(theta);
  };
}

// --- Metadata normalization ---

function normalizeHydroClasses(meta) {
  const classes = {};
  for (const [k, def] of Object.entries(DEFAULT_HYDRO_CLASSES)) {
    classes[Number(k)] = { ...def };
  }
  const raw = meta?.hydro_classes ?? meta?.hydroClasses ?? meta?.geol_classes ?? meta?.classes;
  if (!raw) return classes;

  const entries = Array.isArray(raw)
    ? raw.map((item, idx) => [Number(item?.id ?? item?.class_id ?? idx), item])
    : Object.entries(raw).map(([k, item]) => [Number(item?.id ?? k), item]);

  for (const [id, item] of entries) {
    if (!Number.isInteger(id) || id <= 0 || !item || typeof item !== "object") continue;
    const base = classes[id] || {
      id,
      label: `Hydro Class ${id}`,
      kFtDay: 50,
      ne: 0.2,
      vVadFtDay: 1.5,
    };
    const kVal = toFiniteOrNull(
      item.k_ft_day ?? item.kFtDay ?? item.K_ft_day ?? item.k_ft_d ?? item.hydraulic_conductivity_ft_day
    );
    const neVal = toFiniteOrNull(
      item.ne ?? item.n_e ?? item.effective_porosity ?? item.porosity
    );
    const vadVal = toFiniteOrNull(
      item.v_vad_ft_day ?? item.vVadFtDay ?? item.vadose_ft_day ?? item.vadose_rate_ft_day ?? item.infiltration_ft_day
    );
    classes[id] = {
      id,
      label: String(item.label ?? item.name ?? base.label),
      kFtDay: kVal !== null && kVal > 0 ? kVal : base.kFtDay,
      ne: neVal !== null && neVal > 0 ? neVal : base.ne,
      vVadFtDay: vadVal !== null && vadVal > 0 ? vadVal : base.vVadFtDay,
    };
  }
  return classes;
}

export function getHydroClassInfo(geolClass, meta = null) {
  const id = Number(geolClass) | 0;
  if (id <= 0) {
    return { id: 0, label: "Outside modeled aquifer", kFtDay: 0, ne: 0, vVadFtDay: 0 };
  }
  const table = meta?._hydroClasses || normalizeHydroClasses(meta);
  return table[id] || DEFAULT_HYDRO_CLASSES[id] || {
    id,
    label: `Hydro Class ${id}`,
    kFtDay: 50,
    ne: 0.2,
    vVadFtDay: 1.5,
  };
}

function normalizeContaminants(meta) {
  const result = {};
  for (const [id, def] of Object.entries(DEFAULT_CONTAMINANTS)) {
    result[id] = {
      ...def,
      retardationByClass: { ...def.retardationByClass },
    };
  }
  const raw = meta?.contaminant_presets ?? meta?.contaminants;
  if (!raw) return result;

  const list = Array.isArray(raw)
    ? raw
    : Object.entries(raw).map(([k, v]) => ({ id: k, ...(v || {}) }));

  for (const item of list) {
    if (!item || typeof item !== "object") continue;
    const id = String(item.id ?? item.contaminant_id ?? "").toLowerCase();
    if (!id) continue;
    const base = result[id] || {
      id,
      label: item.label || item.name || id,
      shortLabel: item.short_label || item.label || id,
      halfLifeDays: Infinity,
      retardationByClass: { 1: 1.0, 2: 1.0, 3: 1.0, 4: 1.0, 5: 1.0, 6: 1.0 },
      maxPlumeThicknessFt: null,
      color: "#a84a28",
      mclLabel: "",
      summary: "",
    };

    let halfLifeDays = base.halfLifeDays;
    if ("half_life_days" in item || "halfLifeDays" in item) {
      const rawHl = item.half_life_days ?? item.halfLifeDays;
      if (rawHl === null || rawHl === 0 || rawHl === "none" || rawHl === "inf") {
        halfLifeDays = Infinity;
      } else {
        const parsed = Number(rawHl);
        if (Number.isFinite(parsed) && parsed > 0) halfLifeDays = parsed;
      }
    }

    const rMap = { ...base.retardationByClass };
    const rawR = item.retardation_by_class ?? item.retardationByClass ?? item.retardation;
    if (isFiniteNum(rawR) && rawR >= 1) {
      for (let c = 1; c <= 6; c++) rMap[c] = rawR;
    } else if (rawR && typeof rawR === "object") {
      for (const [ck, cv] of Object.entries(rawR)) {
        const ci = Number(ck);
        const rv = Number(cv);
        if (Number.isInteger(ci) && ci >= 1 && Number.isFinite(rv) && rv >= 1) {
          rMap[ci] = rv;
        }
      }
    }

    const maxThick =
      "max_plume_thickness_ft" in item || "maxPlumeThicknessFt" in item
        ? toFiniteOrNull(item.max_plume_thickness_ft ?? item.maxPlumeThicknessFt)
        : base.maxPlumeThicknessFt;

    result[id] = {
      ...base,
      id,
      label: String(item.label ?? item.name ?? base.label),
      shortLabel: String(item.short_label ?? item.shortLabel ?? base.shortLabel),
      halfLifeDays,
      retardationByClass: rMap,
      maxPlumeThicknessFt: maxThick,
      color: String(item.color_hex ?? item.color ?? base.color),
      mclLabel: String(item.mcl_label ?? item.mclLabel ?? base.mclLabel),
      summary: String(item.local_evidence ?? item.summary ?? item.description ?? base.summary),
    };
  }
  return result;
}

export function getContaminantPreset(contaminantId, meta = null) {
  const key = String(contaminantId || "nitrate").toLowerCase();
  const table = meta?._contaminants || normalizeContaminants(meta);
  return table[key] || table.nitrate || DEFAULT_CONTAMINANTS.nitrate;
}

function normalizeStreamRegimes(meta) {
  const regimes = {};
  for (const [k, def] of Object.entries(DEFAULT_STREAM_REGIMES)) {
    regimes[Number(k)] = { ...def };
  }
  const raw = meta?.stream_regimes ?? meta?.streamRegimes;
  if (!raw) return regimes;

  const entries = Array.isArray(raw)
    ? raw.map((item, idx) => [Number(item?.code ?? idx), item])
    : Object.entries(raw).map(([k, item]) => [Number(item?.code ?? k), item]);

  for (const [code, item] of entries) {
    if (!Number.isInteger(code) || code < 0 || !item || typeof item !== "object") continue;
    const base = regimes[code] || {
      code,
      key: `regime_${code}`,
      streamId: null,
      label: `Stream Regime ${code}`,
      gaining: false,
      dCapFt: 0.0,
      baseProb: 0.0,
    };
    const dCap = toFiniteOrNull(item.d_cap_ft ?? item.dCapFt);
    const bProb = toFiniteOrNull(item.base_prob ?? item.baseProb);
    regimes[code] = {
      code,
      key: String(item.key ?? base.key),
      streamId: item.stream_id !== undefined ? item.stream_id : (item.streamId !== undefined ? item.streamId : base.streamId),
      label: String(item.label ?? base.label),
      gaining: Boolean(item.gaining !== undefined ? item.gaining : base.gaining),
      dCapFt: dCap !== null ? Math.max(0, dCap) : base.dCapFt,
      baseProb: bProb !== null ? clamp(bProb, 0, 1) : base.baseProb,
    };
  }
  return regimes;
}

export function getStreamRegimeInfo(streamCode, meta = null) {
  const code = Number(streamCode) | 0;
  const table = meta?._streamRegimes || normalizeStreamRegimes(meta);
  return table[code] || DEFAULT_STREAM_REGIMES[code] || DEFAULT_STREAM_REGIMES[0];
}

function normalizeScenarioItem(item, fallbackIdx = 0) {
  if (!item || typeof item !== "object") return null;
  const lon = toFiniteOrNull(item.lon ?? item.center?.[0]);
  const lat = toFiniteOrNull(item.lat ?? item.center?.[1]);
  if (lon === null || lat === null) return null;
  return {
    ...item,
    id: String(item.id ?? `scenario_${fallbackIdx}`),
    label: String(item.label ?? item.title ?? item.name ?? item.id ?? "Scenario"),
    shortLabel: String(item.short_label ?? item.shortLabel ?? item.label ?? item.title ?? item.id ?? "Scenario"),
    area: String(item.area ?? ""),
    description: String(item.narrative ?? item.description ?? item.summary ?? ""),
    lon,
    lat,
    releaseLevel: String(item.default_release_level ?? item.release_level ?? item.releaseLevel ?? "surface_4ft"),
    customDepthFt: toFiniteOrNull(item.default_depth_ft ?? item.custom_depth_ft ?? item.customDepthFt) ?? 25,
    contaminantId: String(
      item.default_contaminant ?? item.contaminant_id ?? item.contaminantId ?? "nitrate"
    ).toLowerCase(),
    timeDays: toFiniteOrNull(item.default_days ?? item.time_days ?? item.timeDays) ?? 365,
  };
}

function normalizeScenarios(meta) {
  const raw = meta?.release_scenarios ?? meta?.scenarios;
  if (!raw) return DEFAULT_SCENARIOS.map((s) => ({ ...s }));
  const list = Array.isArray(raw)
    ? raw
    : Object.entries(raw).map(([k, v]) => ({ id: k, ...(v || {}) }));
  const normalized = [];
  for (const item of list) {
    const sc = normalizeScenarioItem(item, normalized.length);
    if (sc) normalized.push(sc);
  }
  return normalized.length ? normalized : DEFAULT_SCENARIOS.map((s) => ({ ...s }));
}

function computeVadoseAttenuation(contaminantId, vadoseDepthFt) {
  const depth = Math.max(0, Number(vadoseDepthFt) || 0);
  switch (contaminantId) {
    case "nitrate":
      return depth >= 4.0 ? 0.68 : 1.0;
    case "ecoli":
      return Math.exp(-depth / 2.5);
    case "phosphorus":
      return depth >= 4.0 ? 0.28 : 1.0;
    case "benzene":
      return 0.85;
    case "pfas":
      return 1.0;
    default:
      return 1.0;
  }
}

// --- 1. Flow Field Binary Reader & Sampler ---

function resolveLayerSpec(metaLayers, name, fallback) {
  let found = null;
  if (Array.isArray(metaLayers)) {
    found = metaLayers.find((l) => l && l.name === name) || null;
  } else if (metaLayers && typeof metaLayers === "object") {
    found = metaLayers[name] || null;
  }
  const spec = { ...fallback, ...(found || {}) };
  const offset = Number(spec.byte_offset ?? spec.byteOffset ?? spec.offset ?? fallback.byte_offset);
  const dtype = String(spec.dtype ?? fallback.dtype).toLowerCase();

  // Support both divisor-style scale (e.g. hydro_grid_meta scale: 2.0 => raw / 2.0)
  // and multiplicative scale (e.g. 0.01 => raw * 0.01) or explicit divisor.
  let mult;
  if (isFiniteNum(spec.divisor) && spec.divisor > 0) {
    mult = 1.0 / spec.divisor;
  } else if (isFiniteNum(spec.multiplier) && spec.multiplier > 0) {
    mult = spec.multiplier;
  } else if (isFiniteNum(spec.scale) && spec.scale > 0) {
    mult = spec.scale >= 1.0 ? 1.0 / spec.scale : spec.scale;
  } else {
    mult = 1.0 / fallback.scale;
  }

  return {
    name,
    dtype,
    byteOffset: offset,
    byteLength: toFiniteOrNull(spec.byte_length ?? spec.byteLength),
    mult,
    nodata: spec.nodata ?? fallback.nodata,
  };
}

function makeTypedView(baseBuf, baseOffset, baseLength, spec, cellCount) {
  let Ctor;
  let bpe;
  if (spec.dtype === "int16" || spec.dtype === "i2" || spec.dtype === "<h") {
    Ctor = Int16Array;
    bpe = 2;
  } else if (spec.dtype === "uint16" || spec.dtype === "u2" || spec.dtype === "<H") {
    Ctor = Uint16Array;
    bpe = 2;
  } else if (spec.dtype === "uint8" || spec.dtype === "u1" || spec.dtype === "B") {
    Ctor = Uint8Array;
    bpe = 1;
  } else if (spec.dtype === "float32" || spec.dtype === "f4") {
    Ctor = Float32Array;
    bpe = 4;
  } else {
    throw new Error(`Unsupported layer dtype "${spec.dtype}" for layer "${spec.name}"`);
  }

  const requiredBytes = cellCount * bpe;
  const absOffset = baseOffset + spec.byteOffset;
  if (spec.byteOffset < 0 || spec.byteOffset + requiredBytes > baseLength) {
    throw new Error(
      `Flow field buffer too small for layer "${spec.name}": need ${spec.byteOffset + requiredBytes} bytes, got ${baseLength}`
    );
  }
  if (absOffset % bpe === 0) {
    return new Ctor(baseBuf, absOffset, cellCount);
  }
  // Unaligned slice fallback (e.g. unusual Node Buffer offset)
  const copy = baseBuf.slice(absOffset, absOffset + requiredBytes);
  return new Ctor(copy);
}

/**
 * Wrap flow_field_meta.json + flow_field.bin ArrayBuffer into a fast spatial sampler.
 */
export function createFlowField(meta, arrayBuffer) {
  if (!meta || typeof meta !== "object") {
    throw new Error("createFlowField requires a metadata object");
  }
  if (!arrayBuffer) {
    throw new Error("createFlowField requires an ArrayBuffer or TypedArray");
  }

  const nx = Number(meta.nx ?? 560);
  const ny = Number(meta.ny ?? 430);
  const bbox = Array.isArray(meta.bbox) && meta.bbox.length === 4
    ? meta.bbox.map(Number)
    : [-111.06, 43.25, -110.50, 43.68];
  const [west, south, east, north] = bbox;
  const dxDeg = Number(meta.dx_deg ?? meta.dxDeg ?? (east - west) / nx);
  const dyDeg = Number(meta.dy_deg ?? meta.dyDeg ?? (north - south) / ny);
  const cellCount = nx * ny;

  const baseBuf = ArrayBuffer.isView(arrayBuffer) ? arrayBuffer.buffer : arrayBuffer;
  const baseOffset = ArrayBuffer.isView(arrayBuffer) ? arrayBuffer.byteOffset : 0;
  const baseLength = ArrayBuffer.isView(arrayBuffer) ? arrayBuffer.byteLength : arrayBuffer.byteLength;

  const defaultByte2 = cellCount * 2;
  const vxSpec = resolveLayerSpec(meta.layers, "vx_cm_day", {
    dtype: "int16",
    byte_offset: 0,
    scale: 100.0,
    nodata: 0,
  });
  const vySpec = resolveLayerSpec(meta.layers, "vy_cm_day", {
    dtype: "int16",
    byte_offset: defaultByte2,
    scale: 100.0,
    nodata: 0,
  });
  const wtSpec = resolveLayerSpec(meta.layers, "wt_ft_x2", {
    dtype: "uint16",
    byte_offset: defaultByte2 * 2,
    scale: 2.0,
    nodata: 0,
  });
  const vadSpec = resolveLayerSpec(meta.layers, "vadose_ft_x4", {
    dtype: "uint16",
    byte_offset: defaultByte2 * 3,
    scale: 4.0,
    nodata: 0,
  });
  const geolSpec = resolveLayerSpec(meta.layers, "geol_class", {
    dtype: "uint8",
    byte_offset: defaultByte2 * 4,
    scale: 1.0,
    nodata: 0,
  });

  const vxRaw = makeTypedView(baseBuf, baseOffset, baseLength, vxSpec, cellCount);
  const vyRaw = makeTypedView(baseBuf, baseOffset, baseLength, vySpec, cellCount);
  const wtRaw = makeTypedView(baseBuf, baseOffset, baseLength, wtSpec, cellCount);
  const vadRaw = makeTypedView(baseBuf, baseOffset, baseLength, vadSpec, cellCount);
  const geolRaw = makeTypedView(baseBuf, baseOffset, baseLength, geolSpec, cellCount);

  // Optional Layer 5: stream_capture (backward-compatible with 5-layer synthetic buffers)
  const hasStreamMeta = Array.isArray(meta.layers)
    ? meta.layers.some((l) => l && l.name === "stream_capture")
    : Boolean(meta.layers && typeof meta.layers === "object" && meta.layers.stream_capture);
  let streamRaw;
  if (hasStreamMeta || baseLength >= cellCount * 10) {
    const streamSpec = resolveLayerSpec(meta.layers, "stream_capture", {
      dtype: "uint8",
      byte_offset: cellCount * 9,
      scale: 1.0,
      nodata: 0,
    });
    streamRaw = makeTypedView(baseBuf, baseOffset, baseLength, streamSpec, cellCount);
  } else {
    streamRaw = new Uint8Array(cellCount);
  }

  const vxMult = vxSpec.mult;
  const vyMult = vySpec.mult;
  const wtMult = wtSpec.mult;
  const vadMult = vadSpec.mult;

  const hydroClasses = normalizeHydroClasses(meta);
  const streamRegimes = normalizeStreamRegimes(meta);
  const contaminants = normalizeContaminants(meta);
  const scenarios = normalizeScenarios(meta);

  // Build compact list of active cells for reliable viewport random sampling fallback
  let activeCount = 0;
  for (let i = 0; i < cellCount; i++) {
    if (geolRaw[i] > 0 && wtRaw[i] > 0) activeCount++;
  }
  const activeIndices = new Int32Array(activeCount);
  let ptr = 0;
  for (let i = 0; i < cellCount; i++) {
    if (geolRaw[i] > 0 && wtRaw[i] > 0) activeIndices[ptr++] = i;
  }

  function sampleAt(lon, lat) {
    if (
      !Number.isFinite(lon) ||
      !Number.isFinite(lat) ||
      lon < west ||
      lon > east ||
      lat < south ||
      lat > north
    ) {
      return { active: false };
    }

    const fx = (lon - west) / dxDeg - 0.5;
    const fy = (north - lat) / dyDeg - 0.5;
    const c0 = Math.floor(fx);
    const r0 = Math.floor(fy);
    const tx = fx - c0;
    const ty = fy - r0;
    const c1 = c0 + 1;
    const r1 = r0 + 1;

    let wSum = 0;
    let vxSum = 0;
    let vySum = 0;
    let wtSum = 0;
    let vadSum = 0;
    let bestW = -1;
    let bestGeol = 0;

    // Corner (r0, c0)
    if (r0 >= 0 && r0 < ny && c0 >= 0 && c0 < nx) {
      const idx = r0 * nx + c0;
      const g = geolRaw[idx];
      const wv = wtRaw[idx];
      if (g > 0 && wv > 0) {
        const w = (1 - tx) * (1 - ty);
        wSum += w;
        vxSum += w * vxRaw[idx];
        vySum += w * vyRaw[idx];
        wtSum += w * wv;
        vadSum += w * vadRaw[idx];
        if (w > bestW) {
          bestW = w;
          bestGeol = g;
        }
      }
    }
    // Corner (r0, c1)
    if (r0 >= 0 && r0 < ny && c1 >= 0 && c1 < nx) {
      const idx = r0 * nx + c1;
      const g = geolRaw[idx];
      const wv = wtRaw[idx];
      if (g > 0 && wv > 0) {
        const w = tx * (1 - ty);
        wSum += w;
        vxSum += w * vxRaw[idx];
        vySum += w * vyRaw[idx];
        wtSum += w * wv;
        vadSum += w * vadRaw[idx];
        if (w > bestW) {
          bestW = w;
          bestGeol = g;
        }
      }
    }
    // Corner (r1, c0)
    if (r1 >= 0 && r1 < ny && c0 >= 0 && c0 < nx) {
      const idx = r1 * nx + c0;
      const g = geolRaw[idx];
      const wv = wtRaw[idx];
      if (g > 0 && wv > 0) {
        const w = (1 - tx) * ty;
        wSum += w;
        vxSum += w * vxRaw[idx];
        vySum += w * vyRaw[idx];
        wtSum += w * wv;
        vadSum += w * vadRaw[idx];
        if (w > bestW) {
          bestW = w;
          bestGeol = g;
        }
      }
    }
    // Corner (r1, c1)
    if (r1 >= 0 && r1 < ny && c1 >= 0 && c1 < nx) {
      const idx = r1 * nx + c1;
      const g = geolRaw[idx];
      const wv = wtRaw[idx];
      if (g > 0 && wv > 0) {
        const w = tx * ty;
        wSum += w;
        vxSum += w * vxRaw[idx];
        vySum += w * vyRaw[idx];
        wtSum += w * wv;
        vadSum += w * vadRaw[idx];
        if (w > bestW) {
          bestW = w;
          bestGeol = g;
        }
      }
    }

    if (wSum <= 0 || bestGeol <= 0) {
      return { active: false };
    }

    const invW = 1.0 / wSum;
    const vxMDay = vxSum * invW * vxMult;
    const vyMDay = vySum * invW * vyMult;
    const wtFt = wtSum * invW * wtMult;
    const vadoseFt = vadSum * invW * vadMult;
    const groundFt = wtFt + vadoseFt;
    const speedMDay = Math.hypot(vxMDay, vyMDay);
    const speedFtDay = speedMDay * M_TO_FT;
    const azimuthDeg =
      speedMDay > 1e-12
        ? ((Math.atan2(vxMDay, vyMDay) * RAD_TO_DEG) + 360) % 360
        : 0;
    const cls = hydroClasses[bestGeol] || DEFAULT_HYDRO_CLASSES[bestGeol] || {
      id: bestGeol,
      label: `Hydro Class ${bestGeol}`,
      kFtDay: 50,
      ne: 0.2,
      vVadFtDay: 1.5,
    };

    const cNN = clamp(Math.floor((lon - west) / dxDeg), 0, nx - 1);
    const rNN = clamp(Math.floor((north - lat) / dyDeg), 0, ny - 1);
    const streamCode = streamRaw[rNN * nx + cNN];
    const sReg = streamRegimes[streamCode] || DEFAULT_STREAM_REGIMES[0];

    return {
      active: true,
      lon,
      lat,
      vxMDay,
      vyMDay,
      speedMDay,
      speedFtDay,
      azimuthDeg,
      wtFt,
      vadoseFt,
      groundFt,
      geolClass: bestGeol,
      classLabel: cls.label,
      kFtDay: cls.kFtDay,
      ne: cls.ne,
      vVadFtDay: cls.vVadFtDay,
      streamCode,
      streamId: sReg.streamId,
      streamLabel: sReg.label,
      streamGaining: sReg.gaining,
      streamCaptureDepthFt: sReg.dCapFt,
    };
  }

  function sampleActiveRandom(rng = Math.random, viewportBbox = null) {
    if (activeCount === 0) return null;
    const rand = typeof rng === "function" ? rng : Math.random;

    let minLon = west;
    let minLat = south;
    let maxLon = east;
    let maxLat = north;

    if (viewportBbox) {
      if (Array.isArray(viewportBbox) && viewportBbox.length === 4) {
        minLon = Math.max(west, Number(viewportBbox[0]));
        minLat = Math.max(south, Number(viewportBbox[1]));
        maxLon = Math.min(east, Number(viewportBbox[2]));
        maxLat = Math.min(north, Number(viewportBbox[3]));
      } else if (typeof viewportBbox === "object") {
        minLon = Math.max(west, Number(viewportBbox.west ?? west));
        minLat = Math.max(south, Number(viewportBbox.south ?? south));
        maxLon = Math.min(east, Number(viewportBbox.east ?? east));
        maxLat = Math.min(north, Number(viewportBbox.north ?? north));
      }
    }

    if (!(maxLon > minLon && maxLat > minLat)) return null;

    const spanLon = maxLon - minLon;
    const spanLat = maxLat - minLat;

    // Fast rejection sampling inside viewport bbox
    const maxAttempts = 48;
    for (let k = 0; k < maxAttempts; k++) {
      const lon = minLon + rand() * spanLon;
      const lat = minLat + rand() * spanLat;
      const col = clamp(Math.floor((lon - west) / dxDeg), 0, nx - 1);
      const row = clamp(Math.floor((north - lat) / dyDeg), 0, ny - 1);
      const idx = row * nx + col;
      if (geolRaw[idx] > 0 && wtRaw[idx] > 0) {
        const s = sampleAt(lon, lat);
        if (s.active) return s;
      }
    }

    // Fallback: if full domain, draw directly from prebuilt active cell index
    if (!viewportBbox) {
      const idx = activeIndices[Math.floor(rand() * activeCount)];
      const row = Math.floor(idx / nx);
      const col = idx - row * nx;
      const lon = west + (col + rand()) * dxDeg;
      const lat = north - (row + rand()) * dyDeg;
      const s = sampleAt(lon, lat);
      return s.active ? s : null;
    }

    // Fallback for sparse viewport: reservoir-sample active cells inside clamped bbox
    const cMin = clamp(Math.floor((minLon - west) / dxDeg), 0, nx - 1);
    const cMax = clamp(Math.floor((maxLon - west) / dxDeg), 0, nx - 1);
    const rMin = clamp(Math.floor((north - maxLat) / dyDeg), 0, ny - 1);
    const rMax = clamp(Math.floor((north - minLat) / dyDeg), 0, ny - 1);

    let chosenIdx = -1;
    let seen = 0;
    for (let r = rMin; r <= rMax; r++) {
      const rowOff = r * nx;
      for (let c = cMin; c <= cMax; c++) {
        const idx = rowOff + c;
        if (geolRaw[idx] > 0 && wtRaw[idx] > 0) {
          seen++;
          if (rand() * seen < 1) chosenIdx = idx;
        }
      }
    }
    if (chosenIdx < 0) return null;
    const row = Math.floor(chosenIdx / nx);
    const col = chosenIdx - row * nx;
    const lon = clamp(west + (col + 0.5) * dxDeg, minLon, maxLon);
    const lat = clamp(north - (row + 0.5) * dyDeg, minLat, maxLat);
    const s = sampleAt(lon, lat);
    return s.active ? s : null;
  }

  function sampleTransectFlow(profile) {
    if (!profile) return [];

    // Support both columnar { dist_mi, lon, lat, ground_ft, wt_ft } and array-of-objects
    let lons;
    let lats;
    let dists;
    let grounds;
    let wts;
    let n;

    if (Array.isArray(profile)) {
      n = profile.length;
      lons = new Array(n);
      lats = new Array(n);
      dists = new Array(n);
      grounds = new Array(n);
      wts = new Array(n);
      for (let i = 0; i < n; i++) {
        const pt = profile[i] || {};
        lons[i] = Number(pt.lon);
        lats[i] = Number(pt.lat);
        dists[i] = toFiniteOrNull(pt.dist_mi ?? pt.distMi) ?? 0;
        grounds[i] = toFiniteOrNull(pt.ground_ft ?? pt.groundFt);
        wts[i] = toFiniteOrNull(pt.wt_ft ?? pt.wtFt);
      }
    } else if (Array.isArray(profile.lon) && Array.isArray(profile.lat)) {
      n = Math.min(profile.lon.length, profile.lat.length);
      lons = profile.lon;
      lats = profile.lat;
      dists = profile.dist_mi || profile.distMi || [];
      grounds = profile.ground_ft || profile.groundFt || [];
      wts = profile.wt_ft || profile.wtFt || [];
    } else {
      return [];
    }

    if (n === 0) return [];

    const out = new Array(n);
    for (let i = 0; i < n; i++) {
      const lon = Number(lons[i]);
      const lat = Number(lats[i]);

      // Local unit tangent along transect (start -> end) in meters (east, north)
      const iPrev = i > 0 ? i - 1 : 0;
      const iNext = i < n - 1 ? i + 1 : n - 1;
      const mLon = metersPerDegLon(lat);
      const mLat = metersPerDegLat(lat);
      const dxM = (Number(lons[iNext]) - Number(lons[iPrev])) * mLon;
      const dyM = (Number(lats[iNext]) - Number(lats[iPrev])) * mLat;
      const segLen = Math.hypot(dxM, dyM);
      const tx = segLen > 1e-9 ? dxM / segLen : 1;
      const ty = segLen > 1e-9 ? dyM / segLen : 0;
      // Unit cross-transect vector (90° clockwise from transect direction)
      const cx = ty;
      const cy = -tx;

      const s = sampleAt(lon, lat);
      const distMi = toFiniteOrNull(dists[i]) ?? 0;
      const profGround = toFiniteOrNull(grounds[i]);
      const profWt = toFiniteOrNull(wts[i]);

      if (s.active) {
        const vParallelMDay = s.vxMDay * tx + s.vyMDay * ty;
        const vParallelFtDay = vParallelMDay * M_TO_FT;
        const vCrossMDay = s.vxMDay * cx + s.vyMDay * cy;
        const vCrossFtDay = vCrossMDay * M_TO_FT;
        out[i] = {
          index: i,
          distMi,
          lon,
          lat,
          groundFt: profGround !== null ? profGround : s.groundFt,
          wtFt: profWt !== null ? profWt : s.wtFt,
          active: true,
          vxMDay: s.vxMDay,
          vyMDay: s.vyMDay,
          vParallelMDay,
          vParallelFtDay,
          vCrossMDay,
          vCrossFtDay,
          speedMDay: s.speedMDay,
          speedFtDay: s.speedFtDay,
          azimuthDeg: s.azimuthDeg,
          vadoseFt: s.vadoseFt,
          vVadFtDay: s.vVadFtDay,
          geolClass: s.geolClass,
          classLabel: s.classLabel,
          kFtDay: s.kFtDay,
          ne: s.ne,
        };
      } else {
        out[i] = {
          index: i,
          distMi,
          lon,
          lat,
          groundFt: profGround,
          wtFt: profWt,
          active: false,
          vxMDay: 0,
          vyMDay: 0,
          vParallelMDay: 0,
          vParallelFtDay: 0,
          vCrossMDay: 0,
          vCrossFtDay: 0,
          speedMDay: 0,
          speedFtDay: 0,
          azimuthDeg: 0,
          vadoseFt: 0,
          vVadFtDay: 0,
          geolClass: 0,
          classLabel: "Outside modeled aquifer",
          kFtDay: 0,
          ne: 0,
        };
      }
    }
    return out;
  }

  // Precomputed vVad lookup array by geolClass (index 0..16) for hot particle loop
  const vVadByClass = new Float64Array(16);
  for (let c = 1; c < 16; c++) {
    vVadByClass[c] = (hydroClasses[c] || DEFAULT_HYDRO_CLASSES[c] || { vVadFtDay: 1.5 }).vVadFtDay;
  }

  // Zero-allocation bilinear sampler for hot particle integration loop:
  // writes [vxMDay, vyMDay, wtFt, vadoseFt, geolClass, vVadFtDay] into out6.
  const invDx = 1.0 / dxDeg;
  const invDy = 1.0 / dyDeg;
  function _sampleFast(lon, lat, out6) {
    if (lon < west || lon > east || lat < south || lat > north) return false;
    const fx = (lon - west) * invDx - 0.5;
    const fy = (north - lat) * invDy - 0.5;
    const c0 = Math.floor(fx);
    const r0 = Math.floor(fy);
    const tx = fx - c0;
    const ty = fy - r0;
    const c1 = c0 + 1;
    const r1 = r0 + 1;

    let wSum = 0;
    let vxSum = 0;
    let vySum = 0;
    let wtSum = 0;
    let vadSum = 0;
    let bestW = -1;
    let bestGeol = 0;

    if (r0 >= 0 && r0 < ny) {
      const rowOff = r0 * nx;
      const omy = 1 - ty;
      if (c0 >= 0 && c0 < nx) {
        const idx = rowOff + c0;
        const g = geolRaw[idx];
        const wv = wtRaw[idx];
        if (g > 0 && wv > 0) {
          const w = (1 - tx) * omy;
          wSum += w;
          vxSum += w * vxRaw[idx];
          vySum += w * vyRaw[idx];
          wtSum += w * wv;
          vadSum += w * vadRaw[idx];
          if (w > bestW) { bestW = w; bestGeol = g; }
        }
      }
      if (c1 >= 0 && c1 < nx) {
        const idx = rowOff + c1;
        const g = geolRaw[idx];
        const wv = wtRaw[idx];
        if (g > 0 && wv > 0) {
          const w = tx * omy;
          wSum += w;
          vxSum += w * vxRaw[idx];
          vySum += w * vyRaw[idx];
          wtSum += w * wv;
          vadSum += w * vadRaw[idx];
          if (w > bestW) { bestW = w; bestGeol = g; }
        }
      }
    }
    if (r1 >= 0 && r1 < ny) {
      const rowOff = r1 * nx;
      if (c0 >= 0 && c0 < nx) {
        const idx = rowOff + c0;
        const g = geolRaw[idx];
        const wv = wtRaw[idx];
        if (g > 0 && wv > 0) {
          const w = (1 - tx) * ty;
          wSum += w;
          vxSum += w * vxRaw[idx];
          vySum += w * vyRaw[idx];
          wtSum += w * wv;
          vadSum += w * vadRaw[idx];
          if (w > bestW) { bestW = w; bestGeol = g; }
        }
      }
      if (c1 >= 0 && c1 < nx) {
        const idx = rowOff + c1;
        const g = geolRaw[idx];
        const wv = wtRaw[idx];
        if (g > 0 && wv > 0) {
          const w = tx * ty;
          wSum += w;
          vxSum += w * vxRaw[idx];
          vySum += w * vyRaw[idx];
          wtSum += w * wv;
          vadSum += w * vadRaw[idx];
          if (w > bestW) { bestW = w; bestGeol = g; }
        }
      }
    }

    if (wSum <= 0 || bestGeol <= 0) return false;
    const invW = 1.0 / wSum;
    out6[0] = vxSum * invW * vxMult;
    out6[1] = vySum * invW * vyMult;
    out6[2] = wtSum * invW * wtMult;
    out6[3] = vadSum * invW * vadMult;
    out6[4] = bestGeol;
    out6[5] = bestGeol < 16 ? vVadByClass[bestGeol] : 1.5;
    if (out6.length >= 7) {
      const cNN = clamp(Math.floor((lon - west) * invDx), 0, nx - 1);
      const rNN = clamp(Math.floor((north - lat) * invDy), 0, ny - 1);
      out6[6] = streamRaw[rNN * nx + cNN];
    }
    return true;
  }

  return {
    meta,
    nx,
    ny,
    bbox,
    dxDeg,
    dyDeg,
    activeCount,
    hydroClasses,
    streamRegimes,
    contaminants,
    scenarios,
    _hydroClasses: hydroClasses,
    _streamRegimes: streamRegimes,
    _contaminants: contaminants,
    _sampleFast,
    sampleAt,
    sampleActiveRandom,
    sampleTransectFlow,
  };
}

const _flowFieldPromiseCache = new Map();

/**
 * Memoized browser loader fetching /data/flow_field_meta.json and /data/flow_field.bin.
 */
export function loadFlowField(baseUrl = "") {
  const prefix = String(baseUrl || "").replace(/\/+$/, "");
  if (_flowFieldPromiseCache.has(prefix)) {
    return _flowFieldPromiseCache.get(prefix);
  }
  const metaUrl = prefix
    ? `${prefix}/data/flow_field_meta.json`
    : new URL("./data/flow_field_meta.json", import.meta.url).href;
  const binUrl = prefix
    ? `${prefix}/data/flow_field.bin`
    : new URL("./data/flow_field.bin", import.meta.url).href;

  const promise = Promise.all([
    fetch(metaUrl, { headers: { Accept: "application/json" } }).then((resp) => {
      if (!resp.ok) throw new Error(`HTTP ${resp.status} loading ${metaUrl}`);
      return resp.json();
    }),
    fetch(binUrl).then((resp) => {
      if (!resp.ok) throw new Error(`HTTP ${resp.status} loading ${binUrl}`);
      return resp.arrayBuffer();
    }),
  ])
    .then(([meta, arrayBuffer]) => createFlowField(meta, arrayBuffer))
    .catch((err) => {
      _flowFieldPromiseCache.delete(prefix);
      throw err;
    });

  _flowFieldPromiseCache.set(prefix, promise);
  return promise;
}

// --- 2. Deterministic 3D Random-Walk Contaminant Plume Engine ---

function percentileSorted(sortedArr, p) {
  const n = sortedArr.length;
  if (n === 0) return 0;
  if (n === 1) return sortedArr[0];
  const idx = clamp(p, 0, 1) * (n - 1);
  const lo = Math.floor(idx);
  const hi = Math.ceil(idx);
  if (lo === hi) return sortedArr[lo];
  const t = idx - lo;
  return sortedArr[lo] + t * (sortedArr[hi] - sortedArr[lo]);
}

function emptyStats(day, lon, lat) {
  return {
    day,
    meanTravelM: 0,
    p90TravelM: 0,
    leadingEdgeM: 0,
    vadoseCount: 0,
    saturatedCount: 0,
    dischargedCount: 0,
    dischargedPct: 0,
    streamDischargedCount: 0,
    streamDischargedPct: 0,
    boundaryExitCount: 0,
    underflowCount: 0,
    underflowPct: 0,
    byStream: [],
    meanMass: 0,
    medianBreakthroughDay: null,
    centerLon: lon,
    centerLat: lat,
    meanZFt: null,
    minZFt: null,
    maxZFt: null,
  };
}

function buildMultiScaleSnapshotDays(maxDays) {
  const raw = [0, 1, 2, 3, 4, 5, 6, 7, 10, 14, 17, 21, 24, 28, 30];
  for (let d = 45; d < 365; d += 15) {
    raw.push(d);
  }
  raw.push(365);
  for (let y = 1; y <= 4; y++) {
    const start = y * 365;
    const end = (y + 1) * 365;
    for (let d = start + 15; d < end; d += 15) {
      raw.push(d);
    }
    raw.push(end);
  }
  const out = [];
  for (let i = 0; i < raw.length; i++) {
    if (raw[i] <= maxDays) out.push(raw[i]);
  }
  while (out[out.length - 1] + 15 < maxDays) {
    out.push(out[out.length - 1] + 15);
  }
  if (out[out.length - 1] < maxDays) {
    out.push(maxDays);
  }
  return out;
}

/**
 * Create and pre-simulate a deterministic 3D random-walk contaminant plume.
 */
export function createPlumeSimulation(flowField, userConfig = {}) {
  const tStartMs = typeof performance !== "undefined" ? performance.now() : Date.now();

  const config = {
    lon: Number(userConfig.lon ?? -110.8755),
    lat: Number(userConfig.lat ?? 43.4998),
    releaseLevel: String(userConfig.releaseLevel ?? "surface_4ft"),
    customDepthFt: Number(userConfig.customDepthFt ?? 25),
    contaminantId: String(userConfig.contaminantId ?? "nitrate").toLowerCase(),
    numParticles: Math.max(1, Math.floor(Number(userConfig.numParticles ?? 360))),
    maxDays: Math.max(1, Number(userConfig.maxDays ?? 1825)),
    dtDays: Math.max(0.25, Number(userConfig.dtDays ?? 2)),
    snapshotStepDays: Math.max(1, Number(userConfig.snapshotStepDays ?? 15)),
    seed: Number(userConfig.seed ?? 20260401) >>> 0,
  };

  const contaminant = getContaminantPreset(config.contaminantId, flowField);
  const s0 = flowField ? flowField.sampleAt(config.lon, config.lat) : { active: false };

  if (!s0 || !s0.active) {
    const reason = "Selected point is outside the modeled valley aquifer domain";
    return {
      valid: false,
      reason,
      config,
      contaminant,
      source: { lon: config.lon, lat: config.lat, active: false },
      numParticles: 0,
      maxDays: config.maxDays,
      dtDays: config.dtDays,
      snapshotStepDays: config.snapshotStepDays,
      snapshotDays: [0],
      snapshots: [],
      snapshotStats: [emptyStats(0, config.lon, config.lat)],
      computeMs: 0,
      getFrameAtDay(day = 0) {
        const d = clamp(Number(day) || 0, 0, config.maxDays);
        return {
          valid: false,
          reason,
          day: d,
          count: 0,
          stride: 5,
          particles: new Float32Array(0),
          streamCodes: new Uint8Array(0),
          stats: emptyStats(d, config.lon, config.lat),
        };
      },
      getSnapshots() {
        return { snapshotDays: [0], snapshots: [], snapshotStats: [] };
      },
    };
  }

  const N = config.numParticles;
  const maxDays = config.maxDays;
  const dtBase = config.dtDays;
  const snapStep = config.snapshotStepDays;
  const rng = mulberry32(config.seed);
  const randn = createGaussianRng(rng);

  // Determine release elevation and initial phase
  let z0BaseFt;
  let initPhase;
  if (config.releaseLevel === "water_table") {
    z0BaseFt = s0.wtFt - 1.0;
    initPhase = 1;
  } else if (config.releaseLevel === "deep_custom") {
    const customDepth = Math.max(4.0, Number.isFinite(config.customDepthFt) ? config.customDepthFt : 25.0);
    z0BaseFt = Math.min(s0.wtFt - 1.0, s0.groundFt - customDepth);
    initPhase = 1;
  } else {
    // "surface_4ft"
    if (s0.vadoseFt > 4.0) {
      z0BaseFt = Math.max(s0.wtFt - 0.5, s0.groundFt - 4.0);
      initPhase = 0;
    } else {
      z0BaseFt = s0.wtFt - 0.5;
      initPhase = 1;
    }
  }

  // Float64 working state arrays for zero rounding drift during integration
  const pLon = new Float64Array(N);
  const pLat = new Float64Array(N);
  const pZ = new Float64Array(N);
  const pZStart = new Float64Array(N);
  const pMass = new Float64Array(N);
  const pPhase = new Uint8Array(N); // 0 = vadose, 1 = saturated, 2 = discharged
  const pStreamCode = new Uint8Array(N); // 0 = none/boundary exit, 1..8 = stream capture regime
  const pCrossedGaining = new Uint8Array(N); // 1 = encountered a gaining stream without capture
  const pTravelM = new Float64Array(N);
  const pBreakthrough = new Float64Array(N);

  const streamRegimeMap = flowField?._streamRegimes || normalizeStreamRegimes(flowField?.meta);
  const streamRegimeList = new Array(16).fill(null);
  for (let code = 0; code < 16; code++) {
    streamRegimeList[code] = streamRegimeMap[code] || DEFAULT_STREAM_REGIMES[code] || null;
  }
  const streamFirstDay = new Map(); // streamId -> earliest exact discharge day

  const mLon0 = metersPerDegLon(config.lat);
  const mLat0 = metersPerDegLat(config.lat);

  for (let i = 0; i < N; i++) {
    const jxM = (rng() * 2.0 - 1.0) * 4.0;
    const jyM = (rng() * 2.0 - 1.0) * 4.0;
    const jzFt = (rng() * 2.0 - 1.0) * 0.5;

    pLon[i] = config.lon + jxM / mLon0;
    pLat[i] = config.lat + jyM / mLat0;
    let zi = z0BaseFt + jzFt;
    if (initPhase === 0) {
      if (zi <= s0.wtFt + 0.05) zi = s0.wtFt + 0.05;
      pBreakthrough[i] = NaN;
    } else {
      if (zi > s0.wtFt - 0.2) zi = s0.wtFt - 0.2;
      pBreakthrough[i] = 0.0;
    }
    pZ[i] = zi;
    pZStart[i] = zi;
    pMass[i] = 1.0;
    pPhase[i] = initPhase;
    pStreamCode[i] = 0;
    pCrossedGaining[i] = 0;
    pTravelM[i] = 0.0;
  }

  // Multi-scale default snapshot schedule (daily 0..7, <=4d 7..30, 15d+monthly 30..365, 15d+yearly 365..1825)
  let snapshotDays;
  if (userConfig.snapshotStepDays !== undefined) {
    snapshotDays = [0];
    for (let d = snapStep; d < maxDays; d += snapStep) {
      snapshotDays.push(d);
    }
    if (snapshotDays[snapshotDays.length - 1] < maxDays) {
      snapshotDays.push(maxDays);
    }
  } else {
    snapshotDays = buildMultiScaleSnapshotDays(maxDays);
  }

  const numSnaps = snapshotDays.length;
  const snapshots = new Array(numSnaps);
  const snapshotStreamCodes = new Array(numSnaps);
  const snapshotStats = new Array(numSnaps);

  const travelScratch = new Float64Array(N);
  const btScratch = [];
  const srcLon = config.lon;
  const srcLat = config.lat;
  const invMLon = 1.0 / mLon0;
  const invMLat = 1.0 / mLat0;

  function recordSnapshot(snapIdx, day) {
    const arr = new Float32Array(N * 5);
    const scArr = new Uint8Array(N);
    let vadoseCount = 0;
    let saturatedCount = 0;
    let dischargedCount = 0;
    let streamDischargedCount = 0;
    let boundaryExitCount = 0;
    let underflowCount = 0;
    let massSum = 0;
    let travelSum = 0;
    let wLonSum = 0;
    let wLatSum = 0;
    let rawLonSum = 0;
    let rawLatSum = 0;
    let zSum = 0;
    let zMin = Infinity;
    let zMax = -Infinity;
    const byStreamCounts = new Map();
    btScratch.length = 0;

    for (let i = 0; i < N; i++) {
      const off = i * 5;
      const lon = pLon[i];
      const lat = pLat[i];
      const z = pZ[i];
      const m = pMass[i];
      const ph = pPhase[i];
      const sc = pStreamCode[i];

      arr[off] = lon;
      arr[off + 1] = lat;
      arr[off + 2] = z;
      arr[off + 3] = m;
      arr[off + 4] = ph;
      scArr[i] = sc;

      if (ph === 0) vadoseCount++;
      else if (ph === 1) saturatedCount++;
      else {
        dischargedCount++;
        if (sc > 0) {
          streamDischargedCount++;
          const reg = sc < streamRegimeList.length ? streamRegimeList[sc] : null;
          const sid = reg?.streamId || `stream_${sc}`;
          byStreamCounts.set(sid, (byStreamCounts.get(sid) || 0) + 1);
        } else {
          boundaryExitCount++;
        }
      }

      if (sc === 0 && pCrossedGaining[i] === 1) {
        underflowCount++;
      }

      massSum += m;
      // Report horizontal distance from release point (matches map ruler and plume extent)
      const dxSrc = (lon - srcLon) * mLon0;
      const dySrc = (lat - srcLat) * mLat0;
      const distSrc = Math.sqrt(dxSrc * dxSrc + dySrc * dySrc);
      travelSum += distSrc;
      travelScratch[i] = distSrc;

      wLonSum += lon * m;
      wLatSum += lat * m;
      rawLonSum += lon;
      rawLatSum += lat;

      zSum += z;
      if (z < zMin) zMin = z;
      if (z > zMax) zMax = z;

      const bt = pBreakthrough[i];
      if (!Number.isNaN(bt)) btScratch.push(bt);
    }

    const byStream = [];
    for (const [sid, cnt] of byStreamCounts.entries()) {
      const firstD = streamFirstDay.get(sid);
      byStream.push({
        id: sid,
        label: STREAM_DISPLAY_LABELS[sid] || sid,
        count: cnt,
        pct: Math.round((cnt / N) * 1000) / 10,
        earliestDay: firstD !== undefined ? Math.round(firstD * 10) / 10 : null,
      });
    }
    byStream.sort((a, b) => b.count - a.count || (a.earliestDay ?? Infinity) - (b.earliestDay ?? Infinity));

    travelScratch.sort();
    const meanTravelM = travelSum / N;
    const p90TravelM = percentileSorted(travelScratch, 0.90);
    const leadingEdgeM = percentileSorted(travelScratch, 0.98);

    let medianBreakthroughDay = null;
    if (btScratch.length > 0) {
      btScratch.sort((a, b) => a - b);
      medianBreakthroughDay = percentileSorted(btScratch, 0.50);
    }

    const centerLon = massSum > 1e-9 ? wLonSum / massSum : rawLonSum / N;
    const centerLat = massSum > 1e-9 ? wLatSum / massSum : rawLatSum / N;

    snapshots[snapIdx] = arr;
    snapshotStreamCodes[snapIdx] = scArr;
    snapshotStats[snapIdx] = {
      day,
      meanTravelM,
      p90TravelM,
      leadingEdgeM,
      vadoseCount,
      saturatedCount,
      dischargedCount,
      dischargedPct: (dischargedCount / N) * 100,
      streamDischargedCount,
      streamDischargedPct: (streamDischargedCount / N) * 100,
      boundaryExitCount,
      underflowCount,
      underflowPct: (underflowCount / N) * 100,
      byStream,
      meanMass: massSum / N,
      medianBreakthroughDay,
      centerLon,
      centerLat,
      meanZFt: zSum / N,
      minZFt: zMin,
      maxZFt: zMax,
    };
  }

  // Record t = 0
  recordSnapshot(0, 0);

  const halfLife = contaminant.halfLifeDays;
  const hasDecay = isFiniteNum(halfLife) && halfLife > 0;
  const rByClassObj = contaminant.retardationByClass || DEFAULT_CONTAMINANTS.nitrate.retardationByClass;
  const rTable = new Float64Array(16);
  for (let c = 0; c < 16; c++) {
    rTable[c] = Math.max(1.0, Number(rByClassObj[c]) || 1.0);
  }
  const contaminantId = contaminant.id;
  // Upper-aquifer LNAPL buoyancy cap applies to light hydrocarbons (benzene)
  const applyBuoyancyCap = contaminantId === "benzene";
  const buoyancyDepthFt = applyBuoyancyCap
    ? Math.min(45.0, Math.max(20.0, (contaminant.maxPlumeThicknessFt || 40.0) + 5.0))
    : 0;

  const sampleFast = typeof flowField._sampleFast === "function" ? flowField._sampleFast : null;
  const sBuf = new Float64Array(7);
  const sNextBuf = new Float64Array(7);

  function fillSample(lon, lat, out7) {
    if (sampleFast) return sampleFast(lon, lat, out7);
    const s = flowField.sampleAt(lon, lat);
    if (!s || !s.active) return false;
    out7[0] = s.vxMDay;
    out7[1] = s.vyMDay;
    out7[2] = s.wtFt;
    out7[3] = s.vadoseFt;
    out7[4] = s.geolClass;
    out7[5] = s.vVadFtDay;
    out7[6] = s.streamCode || 0;
    return true;
  }

  let curDay = 0;
  for (let snapIdx = 1; snapIdx < numSnaps; snapIdx++) {
    const targetDay = snapshotDays[snapIdx];
    while (curDay < targetDay - 1e-9) {
      // Adaptive variable dt: 0.5 d for day <= 7, 1.0 d for 7 < day <= 30, min(dtBase, 2.0) for day > 30
      const dtLimit =
        curDay < 7.0 - 1e-9
          ? Math.min(dtBase, 0.5)
          : curDay < 30.0 - 1e-9
            ? Math.min(dtBase, 1.0)
            : Math.min(dtBase, 2.0);
      const stepDt = Math.min(dtLimit, targetDay - curDay);
      const nextDay = curDay + stepDt;
      const sqrtDt = Math.sqrt(stepDt);

      for (let i = 0; i < N; i++) {
        const ph = pPhase[i];
        if (ph === 2) continue;

        const lon = pLon[i];
        const lat = pLat[i];

        if (ph === 0) {
          // Vadose vertical percolation + minor capillary spread
          const ok = fillSample(lon, lat, sBuf);
          const wtHere = ok ? sBuf[2] : s0.wtFt;
          const vVad = ok ? sBuf[5] : s0.vVadFtDay;

          const prevZ = pZ[i];
          const dz = vVad * stepDt * (0.85 + 0.30 * rng());
          const latSigmaM = 0.15 * sqrtDt;
          const dxM = randn() * latSigmaM;
          const dyM = randn() * latSigmaM;

          pLon[i] = lon + dxM * invMLon;
          pLat[i] = lat + dyM * invMLat;
          const newZ = prevZ - dz;

          if (newZ <= wtHere) {
            const frac = clamp((prevZ - wtHere) / Math.max(1e-6, prevZ - newZ), 0, 1);
            pBreakthrough[i] = curDay + stepDt * frac;
            pPhase[i] = 1;
            pZ[i] = wtHere - 0.25;

            const vadoseDepthFt = Math.max(0, pZStart[i] - wtHere);
            pMass[i] *= computeVadoseAttenuation(contaminantId, vadoseDepthFt);
          } else {
            pZ[i] = newZ;
          }
          continue;
        }

        // Phase === 1: Saturated 3D advection + scale-dependent RWPT dispersion + decay
        if (!fillSample(lon, lat, sBuf)) {
          pPhase[i] = 2;
          continue;
        }

        const vxRawM = sBuf[0];
        const vyRawM = sBuf[1];
        const wtHere = sBuf[2];
        const gCls = sBuf[4] | 0;
        const prevStreamCode = sBuf[6] | 0;
        const R = gCls < 16 ? rTable[gCls] : 1.0;

        const depthBelowWt = Math.max(0, wtHere - pZ[i]);
        const depthScale = 1.0 / (1.0 + depthBelowWt / 140.0);
        const effFactor = depthScale / R;

        const vxEff = vxRawM * effFactor;
        const vyEff = vyRawM * effFactor;
        const vMag = Math.sqrt(vxEff * vxEff + vyEff * vyEff);

        // Xu & Eckstein (1995) scale-dependent dispersivity
        const L = pTravelM[i] > 10.0 ? pTravelM[i] : 10.0;
        const logL = Math.log10(L);
        let alphaL = 0.83 * Math.pow(logL, 2.414);
        if (alphaL < 3.0) alphaL = 3.0;
        else if (alphaL > 30.0) alphaL = 30.0;
        const alphaT = 0.10 * alphaL;
        const alphaV = 0.01 * alphaL;

        const nL = randn();
        const nT = randn();
        const nV = randn();

        const advM = vMag * stepDt;
        const twoAdv = 2.0 * advM;
        const sigmaL = Math.sqrt(alphaL * twoAdv);
        const sigmaT = Math.sqrt(alphaT * twoAdv);
        const sigmaVM = Math.sqrt(alphaV * twoAdv);

        let dxM;
        let dyM;
        if (vMag > 1e-9) {
          const dsL = advM + nL * sigmaL;
          const dsT = nT * sigmaT;
          const invV = 1.0 / vMag;
          const ux = vxEff * invV;
          const uy = vyEff * invV;
          dxM = dsL * ux - dsT * uy;
          dyM = dsL * uy + dsT * ux;
        } else {
          dxM = nL * 0.05 * sqrtDt;
          dyM = nT * 0.05 * sqrtDt;
        }

        const dzFt = nV * sigmaVM * M_TO_FT;
        const nextLon = lon + dxM * invMLon;
        const nextLat = lat + dyM * invMLat;

        const nextActive = fillSample(nextLon, nextLat, sNextBuf);
        const wtRef = nextActive ? sNextBuf[2] : wtHere;
        // Follow sloping valley water table while applying vertical transverse dispersion
        let nextZ = pZ[i] + (wtRef - wtHere) + dzFt;

        // Reflect/clamp top boundary at wt - 0.2 ft
        const topBound = wtRef - 0.2;
        if (nextZ > topBound) {
          const over = nextZ - topBound;
          nextZ = topBound - (over < 2.0 ? over : 2.0);
        }

        // Light hydrocarbon (benzene) upper-aquifer buoyancy bound
        if (applyBuoyancyCap) {
          const botBound = wtRef - buoyancyDepthFt;
          if (nextZ < botBound) {
            const under = botBound - nextZ;
            nextZ = botBound + (under < 3.0 ? under : 3.0);
          }
        }

        pLon[i] = nextLon;
        pLat[i] = nextLat;
        pZ[i] = nextZ;
        pTravelM[i] += advM;

        if (hasDecay) {
          pMass[i] *= Math.pow(0.5, stepDt / (halfLife * R));
        }

        if (nextActive) {
          const ncode = sNextBuf[6] | 0;
          if (ncode > 0 && ncode < streamRegimeList.length) {
            const reg = streamRegimeList[ncode];
            if (reg && reg.gaining && reg.dCapFt > 0 && reg.baseProb > 0) {
              const dBelowWt = Math.max(0, wtRef - nextZ);
              let captured = false;
              if (dBelowWt <= reg.dCapFt) {
                const pRaw = reg.baseProb * (1.0 - 0.70 * (dBelowWt / reg.dCapFt));
                const stepNorm = clamp(advM / 45.0, 0.08, 1.5);
                const pCap = 1.0 - Math.pow(1.0 - pRaw, stepNorm);
                if (rng() < pCap) {
                  captured = true;
                  pPhase[i] = 2;
                  pStreamCode[i] = ncode;
                  if (reg.streamId) {
                    const prevFirst = streamFirstDay.get(reg.streamId);
                    if (prevFirst === undefined || nextDay < prevFirst) {
                      streamFirstDay.set(reg.streamId, nextDay);
                    }
                  }
                }
              }
              if (!captured) {
                pCrossedGaining[i] = 1;
              }
            }
          }
        } else {
          pPhase[i] = 2;
          if (prevStreamCode > 0 && prevStreamCode < streamRegimeList.length) {
            const prevReg = streamRegimeList[prevStreamCode];
            if (prevReg && prevReg.gaining) {
              pStreamCode[i] = prevStreamCode;
              if (prevReg.streamId) {
                const prevFirst = streamFirstDay.get(prevReg.streamId);
                if (prevFirst === undefined || nextDay < prevFirst) {
                  streamFirstDay.set(prevReg.streamId, nextDay);
                }
              }
            }
          }
        }
      }

      curDay = nextDay;
    }

    recordSnapshot(snapIdx, targetDay);
  }

  const computeMs = (typeof performance !== "undefined" ? performance.now() : Date.now()) - tStartMs;

  function interpolateByStream(list0, list1, alpha, invAlpha) {
    if ((!list0 || list0.length === 0) && (!list1 || list1.length === 0)) return [];
    const map = new Map();
    if (list0) {
      for (let i = 0; i < list0.length; i++) {
        const s = list0[i];
        map.set(s.id, {
          id: s.id,
          label: s.label,
          count: s.count * invAlpha,
          earliestDay: s.earliestDay,
        });
      }
    }
    if (list1) {
      for (let i = 0; i < list1.length; i++) {
        const s = list1[i];
        const cur = map.get(s.id);
        if (cur) {
          cur.count += s.count * alpha;
          if (cur.earliestDay === null || (s.earliestDay !== null && s.earliestDay < cur.earliestDay)) {
            cur.earliestDay = s.earliestDay;
          }
        } else {
          map.set(s.id, {
            id: s.id,
            label: s.label,
            count: s.count * alpha,
            earliestDay: s.earliestDay,
          });
        }
      }
    }
    const merged = [];
    for (const item of map.values()) {
      const cnt = Math.round(item.count);
      if (cnt <= 0) continue;
      merged.push({
        id: item.id,
        label: item.label,
        count: cnt,
        pct: Math.round((cnt / N) * 1000) / 10,
        earliestDay: item.earliestDay,
      });
    }
    merged.sort((a, b) => b.count - a.count || (a.earliestDay ?? Infinity) - (b.earliestDay ?? Infinity));
    return merged;
  }

  function getFrameAtDay(day = 0) {
    const d = clamp(Number(day) || 0, 0, maxDays);

    // Binary search for bracketing snapshots
    let lo = 0;
    let hi = numSnaps - 1;
    while (lo < hi - 1) {
      const mid = (lo + hi) >> 1;
      if (snapshotDays[mid] <= d) lo = mid;
      else hi = mid;
    }

    const t0 = snapshotDays[lo];
    const t1 = snapshotDays[hi];

    if (Math.abs(d - t0) < 1e-6 || t1 === t0) {
      return {
        valid: true,
        reason: null,
        day: d,
        count: N,
        stride: 5,
        particles: snapshots[lo],
        streamCodes: snapshotStreamCodes[lo],
        stats: snapshotStats[lo],
      };
    }
    if (Math.abs(d - t1) < 1e-6) {
      return {
        valid: true,
        reason: null,
        day: d,
        count: N,
        stride: 5,
        particles: snapshots[hi],
        streamCodes: snapshotStreamCodes[hi],
        stats: snapshotStats[hi],
      };
    }

    const alpha = (d - t0) / (t1 - t0);
    const invAlpha = 1.0 - alpha;
    const a0 = snapshots[lo];
    const a1 = snapshots[hi];
    const out = new Float32Array(N * 5);

    for (let i = 0; i < N; i++) {
      const off = i * 5;
      out[off] = a0[off] * invAlpha + a1[off] * alpha;
      out[off + 1] = a0[off + 1] * invAlpha + a1[off + 1] * alpha;
      out[off + 2] = a0[off + 2] * invAlpha + a1[off + 2] * alpha;
      out[off + 3] = a0[off + 3] * invAlpha + a1[off + 3] * alpha;
      out[off + 4] = alpha < 0.5 ? a0[off + 4] : a1[off + 4];
    }

    const st0 = snapshotStats[lo];
    const st1 = snapshotStats[hi];
    const vadC = Math.round(st0.vadoseCount * invAlpha + st1.vadoseCount * alpha);
    const disC = Math.round(st0.dischargedCount * invAlpha + st1.dischargedCount * alpha);
    const satC = Math.max(0, N - vadC - disC);
    const streamDisC = Math.round(st0.streamDischargedCount * invAlpha + st1.streamDischargedCount * alpha);
    const boundaryExitC = Math.max(0, disC - streamDisC);
    const underflowC = Math.round(st0.underflowCount * invAlpha + st1.underflowCount * alpha);

    let medBt = null;
    if (st0.medianBreakthroughDay !== null && st1.medianBreakthroughDay !== null) {
      medBt = st0.medianBreakthroughDay * invAlpha + st1.medianBreakthroughDay * alpha;
    } else if (st1.medianBreakthroughDay !== null && alpha >= 0.5) {
      medBt = st1.medianBreakthroughDay;
    } else {
      medBt = st0.medianBreakthroughDay;
    }

    const stats = {
      day: d,
      meanTravelM: st0.meanTravelM * invAlpha + st1.meanTravelM * alpha,
      p90TravelM: st0.p90TravelM * invAlpha + st1.p90TravelM * alpha,
      leadingEdgeM: st0.leadingEdgeM * invAlpha + st1.leadingEdgeM * alpha,
      vadoseCount: vadC,
      saturatedCount: satC,
      dischargedCount: disC,
      dischargedPct: (disC / N) * 100,
      streamDischargedCount: streamDisC,
      streamDischargedPct: (streamDisC / N) * 100,
      boundaryExitCount: boundaryExitC,
      underflowCount: underflowC,
      underflowPct: (underflowC / N) * 100,
      byStream: interpolateByStream(st0.byStream, st1.byStream, alpha, invAlpha),
      meanMass: st0.meanMass * invAlpha + st1.meanMass * alpha,
      medianBreakthroughDay: medBt,
      centerLon: st0.centerLon * invAlpha + st1.centerLon * alpha,
      centerLat: st0.centerLat * invAlpha + st1.centerLat * alpha,
      meanZFt: st0.meanZFt * invAlpha + st1.meanZFt * alpha,
      minZFt: st0.minZFt * invAlpha + st1.minZFt * alpha,
      maxZFt: st0.maxZFt * invAlpha + st1.maxZFt * alpha,
    };

    return {
      valid: true,
      reason: null,
      day: d,
      count: N,
      stride: 5,
      particles: out,
      streamCodes: alpha < 0.5 ? snapshotStreamCodes[lo] : snapshotStreamCodes[hi],
      stats,
    };
  }

  return {
    valid: true,
    reason: null,
    config,
    contaminant,
    source: {
      ...s0,
      z0Ft: z0BaseFt,
      initialPhase: initPhase,
    },
    numParticles: N,
    maxDays,
    dtDays: dtBase,
    snapshotStepDays: snapStep,
    snapshotDays,
    snapshots,
    snapshotStreamCodes,
    snapshotStats,
    computeMs,
    getFrameAtDay,
    getSnapshots() {
      return { snapshotDays, snapshots, snapshotStreamCodes, snapshotStats };
    },
  };
}

// --- 3. Downgradient Drinking-Water Well Interception ---

function isDrinkingWaterUse(uses) {
  if (!uses) return false;
  const upper = String(uses).toUpperCase();
  return upper.includes("DOM") || upper.includes("MUN") || upper.includes("PUB");
}

function normalizeWellRecord(rec) {
  const lon = toFiniteOrNull(rec.lon);
  const lat = toFiniteOrNull(rec.lat);
  if (lon === null || lat === null) return null;
  if (!isDrinkingWaterUse(rec.uses)) return null;

  const ground_elev_ft = toFiniteOrNull(rec.ground_elev_ft);
  const bottom_elev_ft = toFiniteOrNull(rec.bottom_elev_ft);
  const water_elev_ft = toFiniteOrNull(rec.water_elev_ft);
  const zone_top_elev_ft = toFiniteOrNull(rec.zone_top_elev_ft);
  const zone_bot_elev_ft = toFiniteOrNull(rec.zone_bot_elev_ft);

  let screenBotFt = null;
  let screenTopFt = null;
  let screenSource = "unknown";

  if (zone_bot_elev_ft !== null && zone_top_elev_ft !== null) {
    screenBotFt = Math.min(zone_bot_elev_ft, zone_top_elev_ft);
    screenTopFt = Math.max(zone_bot_elev_ft, zone_top_elev_ft);
    screenSource = "zone";
  } else if (bottom_elev_ft !== null) {
    const fallbackTop =
      water_elev_ft !== null
        ? Math.min(water_elev_ft, bottom_elev_ft + 40.0)
        : bottom_elev_ft + 40.0;
    screenBotFt = Math.min(bottom_elev_ft, fallbackTop);
    screenTopFt = Math.max(bottom_elev_ft, fallbackTop);
    screenSource = "fallback_bottom";
  } else if (water_elev_ft !== null) {
    screenBotFt = water_elev_ft - 60.0;
    screenTopFt = water_elev_ft;
    screenSource = "fallback_wt";
  } else if (ground_elev_ft !== null) {
    screenBotFt = ground_elev_ft - 120.0;
    screenTopFt = ground_elev_ft;
    screenSource = "estimated_shallow";
  }

  return {
    id: String(rec.id ?? ""),
    lon,
    lat,
    address: rec.address ? String(rec.address) : "",
    uses: String(rec.uses ?? ""),
    total_depth_ft: toFiniteOrNull(rec.total_depth_ft),
    static_water_level_ft: toFiniteOrNull(rec.static_water_level_ft),
    ground_elev_ft,
    bottom_elev_ft,
    water_elev_ft,
    zone_top_elev_ft,
    zone_bot_elev_ft,
    geol_symbol: rec.geol_symbol ? String(rec.geol_symbol) : "",
    yield_gpm: toFiniteOrNull(rec.yield_gpm),
    _screenBotFt: screenBotFt,
    _screenTopFt: screenTopFt,
    _screenSource: screenSource,
  };
}

/**
 * Extract all DOM / MUN / PUB drinking-water wells from wells_3d.json (or array/GeoJSON)
 * and index them into a spatial hash grid for fast interception queries.
 */
export function buildDrinkingWellIndex(wells3d) {
  const wells = [];
  const cellDeg = 0.002; // ~160m E-W, ~220m N-S (>= 85m capture radius)

  if (wells3d && Array.isArray(wells3d.columns) && Array.isArray(wells3d.rows)) {
    const colIdx = {};
    for (let i = 0; i < wells3d.columns.length; i++) {
      colIdx[wells3d.columns[i]] = i;
    }
    const iId = colIdx.id;
    const iLon = colIdx.lon;
    const iLat = colIdx.lat;
    const iAddr = colIdx.address;
    const iUses = colIdx.uses;
    const iTd = colIdx.total_depth_ft;
    const iSwl = colIdx.static_water_level_ft;
    const iGnd = colIdx.ground_elev_ft;
    const iBot = colIdx.bottom_elev_ft;
    const iWt = colIdx.water_elev_ft;
    const iZt = colIdx.zone_top_elev_ft;
    const iZb = colIdx.zone_bot_elev_ft;
    const iGeol = colIdx.geol_symbol;
    const iYield = colIdx.yield_gpm;

    for (let r = 0; r < wells3d.rows.length; r++) {
      const row = wells3d.rows[r];
      if (!row) continue;
      const uses = iUses !== undefined ? row[iUses] : null;
      if (!isDrinkingWaterUse(uses)) continue;

      const w = normalizeWellRecord({
        id: iId !== undefined ? row[iId] : "",
        lon: iLon !== undefined ? row[iLon] : null,
        lat: iLat !== undefined ? row[iLat] : null,
        address: iAddr !== undefined ? row[iAddr] : "",
        uses,
        total_depth_ft: iTd !== undefined ? row[iTd] : null,
        static_water_level_ft: iSwl !== undefined ? row[iSwl] : null,
        ground_elev_ft: iGnd !== undefined ? row[iGnd] : null,
        bottom_elev_ft: iBot !== undefined ? row[iBot] : null,
        water_elev_ft: iWt !== undefined ? row[iWt] : null,
        zone_top_elev_ft: iZt !== undefined ? row[iZt] : null,
        zone_bot_elev_ft: iZb !== undefined ? row[iZb] : null,
        geol_symbol: iGeol !== undefined ? row[iGeol] : "",
        yield_gpm: iYield !== undefined ? row[iYield] : null,
      });
      if (w) wells.push(w);
    }
  } else if (Array.isArray(wells3d)) {
    for (let i = 0; i < wells3d.length; i++) {
      const w = normalizeWellRecord(wells3d[i] || {});
      if (w) wells.push(w);
    }
  } else if (wells3d && Array.isArray(wells3d.features)) {
    for (let i = 0; i < wells3d.features.length; i++) {
      const f = wells3d.features[i];
      const props = f?.properties || {};
      const coords = f?.geometry?.coordinates || [];
      const w = normalizeWellRecord({
        ...props,
        lon: props.lon ?? coords[0],
        lat: props.lat ?? coords[1],
      });
      if (w) wells.push(w);
    }
  }

  // Spatial hash: key = `${gx},${gy}` -> array of well indices
  const grid = new Map();
  let minLon = Infinity;
  let minLat = Infinity;
  let maxLon = -Infinity;
  let maxLat = -Infinity;

  for (let i = 0; i < wells.length; i++) {
    const w = wells[i];
    if (w.lon < minLon) minLon = w.lon;
    if (w.lon > maxLon) maxLon = w.lon;
    if (w.lat < minLat) minLat = w.lat;
    if (w.lat > maxLat) maxLat = w.lat;

    const gx = Math.floor(w.lon / cellDeg);
    const gy = Math.floor(w.lat / cellDeg);
    const key = `${gx},${gy}`;
    let bucket = grid.get(key);
    if (!bucket) {
      bucket = [];
      grid.set(key, bucket);
    }
    bucket.push(i);
  }

  function queryRadius(lon, lat, radiusM = WELL_CAPTURE_RADIUS_M) {
    const mLon = metersPerDegLon(lat);
    const mLat = metersPerDegLat(lat);
    const dLon = radiusM / mLon;
    const dLat = radiusM / mLat;
    const gx0 = Math.floor((lon - dLon) / cellDeg);
    const gx1 = Math.floor((lon + dLon) / cellDeg);
    const gy0 = Math.floor((lat - dLat) / cellDeg);
    const gy1 = Math.floor((lat + dLat) / cellDeg);
    const r2 = radiusM * radiusM;
    const matches = [];

    for (let gy = gy0; gy <= gy1; gy++) {
      for (let gx = gx0; gx <= gx1; gx++) {
        const bucket = grid.get(`${gx},${gy}`);
        if (!bucket) continue;
        for (let k = 0; k < bucket.length; k++) {
          const idx = bucket[k];
          const w = wells[idx];
          const dxM = (w.lon - lon) * mLon;
          const dyM = (w.lat - lat) * mLat;
          const d2 = dxM * dxM + dyM * dyM;
          if (d2 <= r2) {
            matches.push({ well: w, index: idx, distM: Math.sqrt(d2) });
          }
        }
      }
    }
    return matches;
  }

  return {
    count: wells.length,
    wells,
    cellDeg,
    bbox: wells.length ? [minLon, minLat, maxLon, maxLat] : null,
    grid,
    queryRadius,
  };
}

// WeakMap cache: plumeSim -> WeakMap(wellIndex -> precomputed timeline)
const _wellImpactCache = new WeakMap();

function precomputeWellTimeline(wellIndex, plumeSim) {
  const { wells, cellDeg, grid } = wellIndex;
  const { snapshotDays, snapshots, numParticles } = plumeSim;
  const numSnaps = snapshots.length;
  const r2Max = WELL_CAPTURE_RADIUS_M * WELL_CAPTURE_RADIUS_M;
  const normScale = Math.max(1, numParticles * 0.12);

  // Map<wellIdx, Array<{ day, relConcPct, minDistM }>>
  const eventsByWell = new Map();

  // Reusable per-snapshot accumulators
  const snapMass = new Map();
  const snapMinDist = new Map();

  for (let si = 0; si < numSnaps; si++) {
    const arr = snapshots[si];
    if (!arr || arr.length === 0) continue;
    const snapDay = snapshotDays[si];
    snapMass.clear();
    snapMinDist.clear();

    for (let i = 0; i < numParticles; i++) {
      const off = i * 5;
      const ph = arr[off + 4];
      if (ph !== 1) continue; // active saturated only
      const mass = arr[off + 3];
      if (mass < MIN_ACTIVE_PARTICLE_MASS) continue;

      const lon = arr[off];
      const lat = arr[off + 1];
      const zFt = arr[off + 2];

      const gx = Math.floor(lon / cellDeg);
      const gy = Math.floor(lat / cellDeg);
      const mLon = metersPerDegLon(lat);
      const mLat = metersPerDegLat(lat);

      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          const bucket = grid.get(`${gx + dx},${gy + dy}`);
          if (!bucket) continue;
          for (let k = 0; k < bucket.length; k++) {
            const wIdx = bucket[k];
            const w = wells[wIdx];
            if (w._screenBotFt === null || w._screenTopFt === null) continue;

            // Vertical overlap check against screened water-bearing zone
            if (zFt < w._screenBotFt - WELL_VERTICAL_TOL_FT || zFt > w._screenTopFt + WELL_VERTICAL_TOL_FT) {
              continue;
            }

            const dxM = (w.lon - lon) * mLon;
            const dyM = (w.lat - lat) * mLat;
            const d2 = dxM * dxM + dyM * dyM;
            if (d2 > r2Max) continue;

            const distM = Math.sqrt(d2);
            snapMass.set(wIdx, (snapMass.get(wIdx) || 0) + mass);
            const prevMin = snapMinDist.get(wIdx);
            if (prevMin === undefined || distM < prevMin) {
              snapMinDist.set(wIdx, distM);
            }
          }
        }
      }
    }

    for (const [wIdx, massSum] of snapMass.entries()) {
      const relConcPct = Math.min(100, Math.round((massSum / normScale) * 1000) / 10);
      const minDistM = Math.round(snapMinDist.get(wIdx) * 10) / 10;
      let list = eventsByWell.get(wIdx);
      if (!list) {
        list = [];
        eventsByWell.set(wIdx, list);
      }
      list.push({ day: snapDay, relConcPct, minDistM });
    }
  }

  return eventsByWell;
}

/**
 * Evaluate all downgradient drinking-water wells intercepted by a plume up to `day`.
 * Cached per (plumeSim, wellIndex) so time-scrubbing runs in <0.1 ms.
 */
export function evaluateImpactedWells(wellIndex, plumeSim, day = 365) {
  if (!plumeSim || !plumeSim.valid) {
    return {
      count: 0,
      earliestDay: null,
      maxRelConcPct: 0,
      dischargedPct: 0,
      wells: [],
    };
  }

  const d = clamp(Number(day) || 0, 0, plumeSim.maxDays);
  const frame = plumeSim.getFrameAtDay(d);
  const dischargedPct = Math.round((frame?.stats?.dischargedPct || 0) * 10) / 10;

  if (!wellIndex || !wellIndex.wells || wellIndex.wells.length === 0) {
    return {
      count: 0,
      earliestDay: null,
      maxRelConcPct: 0,
      dischargedPct,
      wells: [],
    };
  }

  let byIndex = _wellImpactCache.get(plumeSim);
  if (!byIndex) {
    byIndex = new WeakMap();
    _wellImpactCache.set(plumeSim, byIndex);
  }
  let eventsByWell = byIndex.get(wellIndex);
  if (!eventsByWell) {
    eventsByWell = precomputeWellTimeline(wellIndex, plumeSim);
    byIndex.set(wellIndex, eventsByWell);
  }

  const impacted = [];
  let maxRelConcPct = 0;

  for (const [wIdx, events] of eventsByWell.entries()) {
    let firstArrivalDay = null;
    let peakRelConcPct = 0;
    let minDistM = Infinity;

    for (let i = 0; i < events.length; i++) {
      const ev = events[i];
      if (ev.day > d + 1e-6) break;
      if (firstArrivalDay === null) firstArrivalDay = ev.day;
      if (ev.relConcPct > peakRelConcPct) peakRelConcPct = ev.relConcPct;
      if (ev.minDistM < minDistM) minDistM = ev.minDistM;
    }

    if (firstArrivalDay === null) continue;

    if (peakRelConcPct > maxRelConcPct) maxRelConcPct = peakRelConcPct;
    const w = wellIndex.wells[wIdx];
    impacted.push({
      id: w.id,
      lon: w.lon,
      lat: w.lat,
      address: w.address,
      uses: w.uses,
      total_depth_ft: w.total_depth_ft,
      static_water_level_ft: w.static_water_level_ft,
      ground_elev_ft: w.ground_elev_ft,
      bottom_elev_ft: w.bottom_elev_ft,
      water_elev_ft: w.water_elev_ft,
      zone_top_elev_ft: w.zone_top_elev_ft,
      zone_bot_elev_ft: w.zone_bot_elev_ft,
      geol_symbol: w.geol_symbol,
      yield_gpm: w.yield_gpm,
      firstArrivalDay,
      peakRelConcPct,
      minDistM,
      depthOverlap: true,
    });
  }

  impacted.sort((a, b) => {
    if (a.firstArrivalDay !== b.firstArrivalDay) return a.firstArrivalDay - b.firstArrivalDay;
    if (b.peakRelConcPct !== a.peakRelConcPct) return b.peakRelConcPct - a.peakRelConcPct;
    return a.minDistM - b.minDistM;
  });

  return {
    count: impacted.length,
    earliestDay: impacted.length > 0 ? impacted[0].firstArrivalDay : null,
    maxRelConcPct,
    dischargedPct,
    wells: impacted,
  };
}

// --- 4. Shared Pub-Sub Store ---

/**
 * Shared reactive state store coordinating Map View and Cross-Section View.
 */
export function createFlowStore(meta = null) {
  const scenarios = normalizeScenarios(meta);
  const contaminants = normalizeContaminants(meta);
  const scenarioById = new Map(scenarios.map((s) => [s.id, s]));

  const defaultScen = scenarioById.get("wilson_septic") || scenarios[0] || DEFAULT_SCENARIOS[0];

  let state = {
    streamlinesEnabled: false,
    plumeEnabled: false,
    pickMode: false,
    scenarioId: defaultScen ? defaultScen.id : "wilson_septic",
    lon: defaultScen ? defaultScen.lon : -110.8755,
    lat: defaultScen ? defaultScen.lat : 43.4998,
    releaseLevel: defaultScen ? defaultScen.releaseLevel : "surface_4ft",
    customDepthFt: defaultScen ? defaultScen.customDepthFt : 25,
    contaminantId: defaultScen ? defaultScen.contaminantId : "nitrate",
    timeDays: defaultScen ? defaultScen.timeDays : 365,
    playing: false,
    playSpeed: 1,
  };

  const listeners = new Set();

  function getState() {
    return { ...state };
  }

  function setState(patchOrFn) {
    const patch = typeof patchOrFn === "function" ? patchOrFn(getState()) : patchOrFn;
    if (!patch || typeof patch !== "object") return getState();

    const prev = state;
    const next = { ...state };
    const changedKeys = [];

    for (const [k, rawVal] of Object.entries(patch)) {
      let v = rawVal;
      if (k === "timeDays" && isFiniteNum(Number(v))) {
        v = clamp(Number(v), 0, 1825);
      } else if (k === "customDepthFt" && isFiniteNum(Number(v))) {
        v = Math.max(4, Number(v));
      } else if (k === "playSpeed" && isFiniteNum(Number(v))) {
        v = Math.max(0.1, Number(v));
      } else if ((k === "lon" || k === "lat") && isFiniteNum(Number(v))) {
        v = Number(v);
      } else if (k === "contaminantId" && typeof v === "string") {
        v = v.toLowerCase();
      }
      if (!Object.is(next[k], v)) {
        next[k] = v;
        changedKeys.push(k);
      }
    }

    if (changedKeys.length === 0) return getState();
    state = next;

    const snapshot = getState();
    for (const fn of Array.from(listeners)) {
      fn(snapshot, prev, changedKeys);
    }
    return snapshot;
  }

  function registerScenarios(list) {
    if (!Array.isArray(list)) return scenarios.length;
    for (let i = 0; i < list.length; i++) {
      const norm = normalizeScenarioItem(list[i], scenarios.length + i);
      if (!norm) continue;
      if (scenarioById.has(norm.id)) {
        const idx = scenarios.findIndex((s) => s.id === norm.id);
        if (idx >= 0) scenarios[idx] = norm;
      } else {
        scenarios.push(norm);
      }
      scenarioById.set(norm.id, norm);
    }
    return scenarios.length;
  }

  function applyScenarioConfig(cfg) {
    const norm = normalizeScenarioItem(cfg, scenarios.length);
    if (!norm) return false;
    if (norm.id) {
      if (scenarioById.has(norm.id)) {
        const idx = scenarios.findIndex((s) => s.id === norm.id);
        if (idx >= 0) scenarios[idx] = norm;
      } else {
        scenarios.push(norm);
      }
      scenarioById.set(norm.id, norm);
    }
    setState({
      scenarioId: norm.id,
      lon: norm.lon,
      lat: norm.lat,
      releaseLevel: norm.releaseLevel,
      customDepthFt: norm.customDepthFt,
      contaminantId: norm.contaminantId,
      timeDays: norm.timeDays,
      plumeEnabled: true,
      pickMode: false,
      playing: false,
    });
    return true;
  }

  function applyScenario(scenarioId) {
    const scen = scenarioById.get(String(scenarioId || ""));
    if (!scen) return false;
    setState({
      scenarioId: scen.id,
      lon: scen.lon,
      lat: scen.lat,
      releaseLevel: scen.releaseLevel,
      customDepthFt: scen.customDepthFt,
      contaminantId: scen.contaminantId,
      timeDays: scen.timeDays,
      plumeEnabled: true,
      pickMode: false,
      playing: false,
    });
    return true;
  }

  function dropAt(lon, lat, opts = {}) {
    if (!Number.isFinite(Number(lon)) || !Number.isFinite(Number(lat))) return false;
    const patch = {
      lon: Number(lon),
      lat: Number(lat),
      scenarioId: opts.scenarioId ?? "custom",
      plumeEnabled: opts.plumeEnabled ?? true,
      pickMode: opts.pickMode ?? false,
    };
    if (opts.releaseLevel !== undefined) patch.releaseLevel = opts.releaseLevel;
    if (opts.customDepthFt !== undefined) patch.customDepthFt = opts.customDepthFt;
    if (opts.contaminantId !== undefined) patch.contaminantId = opts.contaminantId;
    if (opts.timeDays !== undefined) patch.timeDays = opts.timeDays;
    if (opts.playing !== undefined) patch.playing = opts.playing;
    setState(patch);
    return true;
  }

  function subscribe(fn) {
    if (typeof fn !== "function") {
      throw new Error("subscribe requires a callback function");
    }
    listeners.add(fn);
    return function unsubscribe() {
      listeners.delete(fn);
    };
  }

  return {
    getState,
    setState,
    registerScenarios,
    applyScenarioConfig,
    applyScenario,
    dropAt,
    subscribe,
    getScenarios: () => scenarios.map((s) => ({ ...s })),
    getContaminants: () => Object.values(contaminants).map((c) => ({ ...c, retardationByClass: { ...c.retardationByClass } })),
  };
}
