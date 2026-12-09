// Interactive Valley Cross-Section Explorer for Jackson Hole Water & Geology
// Tufte-style SVG profile with surface geology ribbon, masked unconfined water table,
// fault crossings, reference datums, projected wellbores, and custom corridor drawing.

import {
  METERS_PER_DEG_LAT,
  WILSON_DATUM_FT,
  appUrl,
  esc,
  fmtElev,
  fmtNum,
  fmtSignedFt,
  formatAquiferClass,
  hexToRgb,
  metersPerDegLon,
  positionFloatingTip,
  renderWellTooltipCard,
  unpackWells3dRows,
} from "./shared.js";
import {
  M_TO_FT,
  buildDrinkingWellIndex,
  createFlowStore,
  createPlumeSimulation,
  evaluateImpactedWells,
  formatStreamDischargeSummary,
  getContaminantPreset,
  loadFlowField,
} from "./flow_model.js";
import { attachFlowPlaybackClock, mountFlowTimeline } from "./flow_controls.js";
import { createBasemapTileLayers } from "./map_layers.js";
import { createTransectSlicer } from "./transect_slicer.js";

const SNAKE_BRIDGE_DATUM_FT = 6160.7;
const FEET_PER_MILE = 5280.0;
const METERS_PER_MILE = 1609.344;
const PLUME_MAX_DAYS = 1825;
const SAT_PARTICLE_COUNT = 130;
const VAD_PARTICLE_COUNT = 30;
const DEFAULT_SEED_BY_PRESET = {
  wilson_teton_pass: { lon: -110.8755, lat: 43.4998, scenarioId: "wilson_septic" },
  fall_creek_corridor: { lon: -110.8755, lat: 43.4998, scenarioId: "wilson_septic" },
  fish_creek_tvwsd: { lon: -110.8279, lat: 43.5828, scenarioId: "tvwsd_uic" },
  south_park_hoback: { lon: -110.77593, lat: 43.42017, scenarioId: "pub_place" },
  jackson_flat_creek: { lon: -110.76298, lat: 43.48271, scenarioId: "mogul_benzene" },
};

const AREA_TABLE_ORDER = [
  "wilson_fall_creek",
  "fish_creek",
  "flat_creek",
  "hoback",
  "other_valley",
];

function fmtDepth(val) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return "—";
  return `${fmtNum(val, 1)} ft`;
}

function fmtTravelDistance(meters) {
  if (!Number.isFinite(meters) || meters <= 0) return "0 ft";
  const ft = meters * M_TO_FT;
  if (ft >= 2640) {
    return `${Math.round(ft).toLocaleString("en-US")} ft (${(ft / FEET_PER_MILE).toFixed(2)} mi)`;
  }
  return `${Math.round(ft).toLocaleString("en-US")} ft`;
}

function fmtSignedVelocity(ftDay) {
  if (ftDay === null || ftDay === undefined || !Number.isFinite(Number(ftDay))) return "—";
  const n = Number(ftDay);
  if (Math.abs(n) < 0.05) return "0.0 ft/day";
  const sign = n > 0 ? "+" : "−";
  return `${sign}${Math.abs(n).toFixed(1)} ft/day`;
}

function projectPointOntoTransect(transect, lon, lat) {
  if (!transect?.start || !transect?.end || !Number.isFinite(lon) || !Number.isFinite(lat)) {
    return null;
  }
  const [lon1, lat1] = transect.start;
  const [lon2, lat2] = transect.end;
  const midLat = (lat1 + lat2) / 2;
  const mLon = metersPerDegLon(midLat);
  const dx = (lon2 - lon1) * mLon;
  const dy = (lat2 - lat1) * METERS_PER_DEG_LAT;
  const lenM = Math.hypot(dx, dy);
  if (lenM < 1e-6) return null;

  const ux = dx / lenM;
  const uy = dy / lenM;
  // Perpendicular vector (90° clockwise from A->B)
  const nx = uy;
  const ny = -ux;

  const px = (lon - lon1) * mLon;
  const py = (lat - lat1) * METERS_PER_DEG_LAT;
  const alongM = px * ux + py * uy;
  const offsetM = px * nx + py * ny;
  const frac = alongM / lenM;
  const totalMi = Number(transect.length_mi) || lenM / METERS_PER_MILE;
  const alongMi = frac * totalMi;
  const clampedAlongM = Math.max(0, Math.min(lenM, alongM));
  const distToSegM = Math.hypot(alongM - clampedAlongM, offsetM);

  return {
    alongM,
    alongMi,
    frac,
    offsetM,
    distToSegM,
    lenM,
  };
}

function sampleProfileAtDistMi(transect, distMi) {
  if (!transect) return null;
  const p = transect.profile || {};
  const distArr = p.dist_mi || [];
  const lonArr = p.lon || [];
  const latArr = p.lat || [];
  const groundArr = p.ground_ft || [];
  const wtArr = p.wt_ft || [];
  const totalMi = Math.max(0.05, Number(transect.length_mi) || (distArr.length ? distArr[distArr.length - 1] : 1));
  const target = Math.max(0, Math.min(totalMi, Number(distMi) || 0));

  if (distArr.length >= 2) {
    let lo = 0;
    let hi = distArr.length - 1;
    while (lo + 1 < hi) {
      const mid = (lo + hi) >> 1;
      if (distArr[mid] <= target) lo = mid;
      else hi = mid;
    }
    const d0 = distArr[lo];
    const d1 = distArr[hi];
    const frac = d1 > d0 ? (target - d0) / (d1 - d0) : 0;
    const hasCoords = lonArr.length === distArr.length && latArr.length === distArr.length;
    const linFrac = totalMi > 0 ? target / totalMi : 0;
    const lon = hasCoords
      ? lonArr[lo] + (lonArr[hi] - lonArr[lo]) * frac
      : transect.start[0] + (transect.end[0] - transect.start[0]) * linFrac;
    const lat = hasCoords
      ? latArr[lo] + (latArr[hi] - latArr[lo]) * frac
      : transect.start[1] + (transect.end[1] - transect.start[1]) * linFrac;
    const g0 = groundArr[lo];
    const g1 = groundArr[hi];
    const groundFt = g0 != null && g1 != null ? g0 + (g1 - g0) * frac : (g0 ?? g1 ?? null);
    const w0 = wtArr[lo];
    const w1 = wtArr[hi];
    const wtFt = w0 != null && w1 != null ? Number(w0) + (Number(w1) - Number(w0)) * frac : null;
    return { distMi: target, lon, lat, groundFt, wtFt };
  }

  const frac = totalMi > 0 ? target / totalMi : 0;
  const lon = transect.start[0] + (transect.end[0] - transect.start[0]) * frac;
  const lat = transect.start[1] + (transect.end[1] - transect.start[1]) * frac;
  return { distMi: target, lon, lat, groundFt: null, wtFt: null };
}

function wellMatchesFilter(w, filterKey) {
  if (filterKey === "all") return true;
  const uses = String(w.uses || "").toUpperCase();
  if (filterKey === "domestic") return uses.includes("DOM");
  if (filterKey === "monitoring") return uses.includes("MON") || w.src === "usgs";
  if (filterKey === "with_swl") {
    return w.water_elev_ft !== null && w.water_elev_ft !== undefined;
  }
  return true;
}

function computeCorridorPolygon(startLonLat, endLonLat, halfWidthM) {
  const [lon1, lat1] = startLonLat;
  const [lon2, lat2] = endLonLat;
  const midLat = (lat1 + lat2) / 2;
  const mLon = metersPerDegLon(midLat);
  const dx = (lon2 - lon1) * mLon;
  const dy = (lat2 - lat1) * METERS_PER_DEG_LAT;
  const len = Math.hypot(dx, dy);
  if (len < 1e-6) return null;
  // Unit perpendicular vector in meters
  const px = (-dy / len) * halfWidthM;
  const py = (dx / len) * halfWidthM;
  const dLon = px / mLon;
  const dLat = py / METERS_PER_DEG_LAT;
  return [
    [lat1 + dLat, lon1 + dLon],
    [lat2 + dLat, lon2 + dLon],
    [lat2 - dLat, lon2 - dLon],
    [lat1 - dLat, lon1 - dLon],
  ];
}

function transectBbox(transect) {
  const s = transect.start || [-110.935, 43.497];
  const e = transect.end || [-110.81, 43.502];
  const padLon = Math.max(0.015, Math.abs(e[0] - s[0]) * 0.15);
  const padLat = Math.max(0.012, Math.abs(e[1] - s[1]) * 0.15);
  return [
    Math.min(s[0], e[0]) - padLon,
    Math.min(s[1], e[1]) - padLat,
    Math.max(s[0], e[0]) + padLon,
    Math.max(s[1], e[1]) + padLat,
  ];
}

function niceStep(range, targetTicks = 6) {
  if (!Number.isFinite(range) || range <= 0) return 100;
  const raw = range / targetTicks;
  const mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const norm = raw / mag;
  if (norm <= 1.2) return 1 * mag;
  if (norm <= 2.4) return 2 * mag;
  if (norm <= 3.5) return 2.5 * mag;
  if (norm <= 6.5) return 5 * mag;
  return 10 * mag;
}

function normalizeTransectPayload(raw, fallbackTitle = "Custom Transect") {
  if (!raw || typeof raw !== "object") return null;
  const profile = raw.profile || {};
  const distMi = Array.isArray(profile.dist_mi) ? profile.dist_mi : [];
  const lengthMi =
    Number(raw.length_mi) ||
    (distMi.length ? Number(distMi[distMi.length - 1]) : 1.0);
  const start = Array.isArray(raw.start)
    ? raw.start
    : profile.lon?.length && profile.lat?.length
      ? [profile.lon[0], profile.lat[0]]
      : [-110.9, 43.5];
  const end = Array.isArray(raw.end)
    ? raw.end
    : profile.lon?.length && profile.lat?.length
      ? [profile.lon[profile.lon.length - 1], profile.lat[profile.lat.length - 1]]
      : [-110.82, 43.5];
  return {
    id: raw.id || "custom",
    title: raw.title || fallbackTitle,
    short_label: raw.short_label || raw.title || fallbackTitle,
    direction: raw.direction || inferDirection(start, end),
    area: raw.area || "custom",
    start,
    end,
    length_mi: lengthMi,
    length_m: Number(raw.length_m) || lengthMi * 1609.344,
    default_corridor_m: Number(raw.default_corridor_m || raw.corridor_m || 500),
    max_corridor_m: Number(raw.max_corridor_m || raw.corridor_m || 1000),
    profile: {
      dist_mi: distMi,
      lon: Array.isArray(profile.lon) ? profile.lon : [],
      lat: Array.isArray(profile.lat) ? profile.lat : [],
      ground_ft: Array.isArray(profile.ground_ft) ? profile.ground_ft : [],
      wt_ft: Array.isArray(profile.wt_ft) ? profile.wt_ft : [],
      geol_idx: Array.isArray(profile.geol_idx) ? profile.geol_idx : [],
    },
    geol_segments: Array.isArray(raw.geol_segments) ? raw.geol_segments : [],
    fault_crossings: Array.isArray(raw.fault_crossings) ? raw.fault_crossings : [],
    landmarks: Array.isArray(raw.landmarks) ? raw.landmarks : [],
    wells: Array.isArray(raw.wells) ? raw.wells : [],
    isCustom: Boolean(raw.isCustom || !raw.id || raw.id === "custom"),
  };
}

function inferDirection(start, end) {
  const dx = end[0] - start[0];
  const dy = end[1] - start[1];
  const angle = (Math.atan2(dy, dx) * 180) / Math.PI;
  const dirs = ["E", "NE", "N", "NW", "W", "SW", "S", "SE"];
  const idxTo = Math.round(((angle + 360) % 360) / 45) % 8;
  const idxFrom = (idxTo + 4) % 8;
  return `${dirs[idxFrom]} → ${dirs[idxTo]}`;
}

export function createCrossSectionView(
  rootEl,
  { loadPresets, loadWells3d, onViewOnMap, flowStore, ensureFlowField } = {}
) {
  const store = flowStore || createFlowStore();
  const ownPlaybackClock = !flowStore ? attachFlowPlaybackClock(store, { baseFullCycleSec: 36 }) : null;
  const clientSlicer = createTransectSlicer({ loadWells3d });

  const state = {
    initialized: false,
    loading: false,
    isActive: false,
    presetsData: null,
    wells3dData: null,
    geolBySymbol: new Map(),
    activeTransect: null,
    activePresetId: null,
    corridorM: 500,
    ve: 10,
    wellFilter: "all",
    showWaterTable: true,
    showDatums: true,
    showWellDetails: true,
    selectedWellId: null,
    hoveredWellId: null,
    drawMode: false,
    drawPointA: null,
    dropMode: false,
    customBusy: false,
    customError: "",
    minimap: null,
    minimapBasemap: "roads",
    minimapExpanded: false,
    minimapBaseLayers: [],
    minimapLayers: {
      corridor: null,
      line: null,
      wells: null,
      endpoints: null,
      drawPreview: null,
      plumeSource: null,
    },
    wellsById: new Map(),
    wells3dCoords: new Map(),
    wells3dAddresses: new Map(),
    visibleWells: [],

    // Flow field & 3D contaminant plume state
    flowField: null,
    wellIndex: null,
    flowLoading: false,
    flowLoadPromise: null,
    flowLoadError: "",
    transectFlow: null,
    transectFlowId: null,
    transectActiveSamples: [],
    transectVadSamples: [],
    plumeSim: null,
    plumeSimKey: "",
    impactedWellMap: new Map(),
    impactedWellsKey: "",
    corridorImpactedCount: 0,
    corridorEarliestDay: null,
    totalImpactedCount: 0,
    outsideCorridorPct: 0,
    chartProj: null,
    canvasMetrics: null,
    flowParticles: [],
    rafId: null,
    lastFrameMs: 0,
    resizeObserver: null,
    unsubscribeFlow: null,
    timelineCtrl: null,
  };

  let els = {};

  function buildPaletteMap(palette) {
    state.geolBySymbol.clear();
    if (!Array.isArray(palette)) return;
    for (const item of palette) {
      if (item && item.symbol && !state.geolBySymbol.has(item.symbol)) {
        state.geolBySymbol.set(item.symbol, item);
      }
    }
  }

  function renderShell() {
    rootEl.innerHTML = `
      <div class="cs-layout">
        <!-- Preset Transect Selector Bar -->
        <div class="cs-preset-bar">
          <div id="cs-preset-buttons" class="cs-preset-buttons" role="group" aria-label="Named valley transects"></div>
          <div class="cs-preset-actions">
            <button type="button" id="cs-btn-draw" class="btn-action btn-action-sm">Draw Custom Transect</button>
            <button type="button" id="cs-btn-view-map" class="btn-action btn-action-sm">View on Map</button>
          </div>
        </div>

        <!-- Mini-Map + Controls Strip -->
        <div id="cs-top-grid" class="cs-top-grid">
          <div class="cs-minimap-card">
            <div class="cs-minimap-head">
              <span class="cs-card-kicker">Transect Corridor Plan</span>
              <div class="cs-minimap-tools">
                <div class="segmented cs-mini-seg" id="cs-mini-basemap" role="group" aria-label="Corridor map style">
                  <button type="button" class="segmented-btn is-active" data-mb="roads">Roads</button>
                  <button type="button" class="segmented-btn" data-mb="topo">Topo</button>
                  <button type="button" class="segmented-btn" data-mb="sat">Sat</button>
                </div>
                <button type="button" id="cs-mini-expand" class="btn-action btn-action-xs" title="Expand map for easier transect placement">Expand</button>
              </div>
            </div>
            <div id="cs-draw-hint" class="cs-draw-hint-bar"></div>
            <div id="cs-minimap" class="cs-minimap" aria-label="Cross-section transect locator mini-map"></div>
          </div>

          <div class="cs-controls-card">
            <div class="cs-controls-grid">
              <div class="cs-control-group">
                <span class="cs-control-label">Corridor half-width (±)</span>
                <div class="segmented cs-seg" id="cs-corridor-group" role="group" aria-label="Corridor half-width">
                  <button type="button" class="segmented-btn" data-corridor="250">250 m</button>
                  <button type="button" class="segmented-btn is-active" data-corridor="500">500 m</button>
                  <button type="button" class="segmented-btn" data-corridor="1000">1,000 m</button>
                </div>
              </div>

              <div class="cs-control-group">
                <span class="cs-control-label">Vertical Exaggeration</span>
                <div class="segmented cs-seg" id="cs-ve-group" role="group" aria-label="Vertical exaggeration">
                  <button type="button" class="segmented-btn" data-ve="2">2×</button>
                  <button type="button" class="segmented-btn" data-ve="5">5×</button>
                  <button type="button" class="segmented-btn is-active" data-ve="10">10×</button>
                  <button type="button" class="segmented-btn" data-ve="20">20×</button>
                </div>
              </div>

              <div class="cs-control-group">
                <label class="cs-control-label" for="cs-well-filter">Well filter</label>
                <select id="cs-well-filter" class="select-full">
                  <option value="all">All Wells</option>
                  <option value="domestic">Domestic</option>
                  <option value="monitoring">Monitoring</option>
                  <option value="with_swl">With Water Level</option>
                </select>
              </div>
            </div>

            <div class="cs-toggles-row">
              <label class="cs-check">
                <input type="checkbox" id="cs-toggle-wt" checked>
                <span>Water Table Line</span>
              </label>
              <label class="cs-check">
                <input type="checkbox" id="cs-toggle-datums" checked>
                <span>Wilson &amp; River Datums</span>
              </label>
              <label class="cs-check">
                <input type="checkbox" id="cs-toggle-details" checked>
                <span>Well Details (Pump &amp; Water Zone)</span>
              </label>
              <label class="cs-check">
                <input type="checkbox" id="cs-toggle-flow">
                <span>Flow Streamlines</span>
              </label>
              <label class="cs-check">
                <input type="checkbox" id="cs-toggle-plume">
                <span>Drop Contaminant</span>
              </label>
            </div>

            <div id="cs-stats-strip" class="cs-stats-strip num"></div>
            <div id="cs-status-msg" class="cs-status-msg is-hidden" role="status"></div>
          </div>
        </div>

        <!-- Main SVG Cross-Section Chart Card -->
        <div class="cs-chart-card">
          <div class="cs-chart-head">
            <div>
              <h2 id="cs-transect-title" class="cs-transect-title">Loading cross-section…</h2>
              <div id="cs-transect-sub" class="cs-transect-sub num"></div>
            </div>
            <div class="cs-chart-key" aria-label="Chart symbol key">
              <span class="cs-key-item"><span class="cs-key-line cs-key-ground"></span>Ground</span>
              <span class="cs-key-item"><span class="cs-key-line cs-key-wt"></span>Water table</span>
              <span class="cs-key-item"><span class="cs-key-line cs-key-fault"></span>Fault</span>
              <span class="cs-key-item"><span class="cs-key-stem cs-key-dry"></span>Dry casing</span>
              <span class="cs-key-item"><span class="cs-key-stem cs-key-sat"></span>Water column</span>
              <span class="cs-key-item"><span class="cs-key-stem cs-key-zone"></span>Water zone</span>
              <span class="cs-key-item"><span class="cs-key-tick cs-key-pump"></span>Pump</span>
            </div>
          </div>

          <div id="cs-plume-bar" class="cs-plume-bar is-hidden" aria-label="Groundwater flow and contaminant plume controls">
            <div class="cs-plume-controls">
              <label class="cs-plume-field">
                <span class="cs-plume-label">Contaminant</span>
                <select id="cs-plume-contaminant" class="select-compact">
                  <option value="nitrate">Nitrate</option>
                  <option value="ecoli">E. coli</option>
                  <option value="phosphorus">Phosphorus</option>
                  <option value="benzene">Benzene</option>
                  <option value="pfas">PFAS</option>
                </select>
              </label>

              <label class="cs-plume-field">
                <span class="cs-plume-label">Release</span>
                <select id="cs-plume-level" class="select-compact">
                  <option value="surface_4ft">Surface 4 ft</option>
                  <option value="water_table">Water Table</option>
                  <option value="deep_custom">Deep (ft)</option>
                </select>
              </label>

              <label id="cs-plume-depth-wrap" class="cs-plume-field cs-plume-depth-wrap is-hidden">
                <span class="cs-plume-label">Depth</span>
                <input type="number" id="cs-plume-depth" class="cs-plume-depth-input num" min="4" max="400" step="1" value="25">
                <span class="cs-plume-unit">ft</span>
              </label>

              <button type="button" id="cs-btn-drop-profile" class="btn-action btn-action-sm">Click Profile to Drop</button>

              <div id="cs-plume-timeline" class="cs-plume-timeline"></div>

              <button type="button" id="cs-btn-view-plume-map" class="btn-action btn-action-sm">View Plume on Map</button>
            </div>
            <div id="cs-plume-metrics" class="cs-plume-metrics num"></div>
            <div id="cs-plume-note" class="cs-plume-note is-hidden"></div>
          </div>

          <div id="cs-svg-wrap" class="cs-svg-wrap">
            <div id="cs-svg-stage" class="cs-svg-stage">
              <canvas id="cs-flow-canvas" class="cs-flow-canvas" style="pointer-events:none;" aria-hidden="true"></canvas>
              <div id="cs-hover-tip" class="well-float-tip is-hidden" aria-hidden="true"></div>
            </div>
          </div>
          <div id="cs-geol-legend" class="cs-geol-legend"></div>
        </div>

        <!-- Selected / Hovered Well Detail Strip -->
        <div id="cs-well-detail" class="cs-well-detail">
          <p class="micro-note" style="margin:0;">
            Hover or click any projected wellbore on the profile (or mini-map) to inspect permit ID, elevations (NAVD88 ft), static water level, pump depth, water-bearing zone, and rock unit.
          </p>
        </div>

        <!-- Valley Elevation Comparison Table & Methodology -->
        <div id="cs-comparison-wrap" class="cs-comparison-card"></div>
      </div>
    `;

    els = {
      presetButtons: rootEl.querySelector("#cs-preset-buttons"),
      btnDraw: rootEl.querySelector("#cs-btn-draw"),
      btnViewMap: rootEl.querySelector("#cs-btn-view-map"),
      topGrid: rootEl.querySelector("#cs-top-grid"),
      miniBasemapGroup: rootEl.querySelector("#cs-mini-basemap"),
      btnMiniExpand: rootEl.querySelector("#cs-mini-expand"),
      drawHint: rootEl.querySelector("#cs-draw-hint"),
      minimapEl: rootEl.querySelector("#cs-minimap"),
      corridorGroup: rootEl.querySelector("#cs-corridor-group"),
      veGroup: rootEl.querySelector("#cs-ve-group"),
      wellFilter: rootEl.querySelector("#cs-well-filter"),
      toggleWt: rootEl.querySelector("#cs-toggle-wt"),
      toggleDatums: rootEl.querySelector("#cs-toggle-datums"),
      toggleDetails: rootEl.querySelector("#cs-toggle-details"),
      toggleFlow: rootEl.querySelector("#cs-toggle-flow"),
      togglePlume: rootEl.querySelector("#cs-toggle-plume"),
      plumeBar: rootEl.querySelector("#cs-plume-bar"),
      plumeContaminant: rootEl.querySelector("#cs-plume-contaminant"),
      plumeLevel: rootEl.querySelector("#cs-plume-level"),
      plumeDepthWrap: rootEl.querySelector("#cs-plume-depth-wrap"),
      plumeDepth: rootEl.querySelector("#cs-plume-depth"),
      btnDropProfile: rootEl.querySelector("#cs-btn-drop-profile"),
      plumeTimeline: rootEl.querySelector("#cs-plume-timeline"),
      btnViewPlumeMap: rootEl.querySelector("#cs-btn-view-plume-map"),
      plumeMetrics: rootEl.querySelector("#cs-plume-metrics"),
      plumeNote: rootEl.querySelector("#cs-plume-note"),
      statsStrip: rootEl.querySelector("#cs-stats-strip"),
      statusMsg: rootEl.querySelector("#cs-status-msg"),
      titleEl: rootEl.querySelector("#cs-transect-title"),
      subEl: rootEl.querySelector("#cs-transect-sub"),
      svgWrap: rootEl.querySelector("#cs-svg-wrap"),
      svgStage: rootEl.querySelector("#cs-svg-stage"),
      flowCanvas: rootEl.querySelector("#cs-flow-canvas"),
      hoverTip: rootEl.querySelector("#cs-hover-tip"),
      geolLegend: rootEl.querySelector("#cs-geol-legend"),
      wellDetail: rootEl.querySelector("#cs-well-detail"),
      comparisonWrap: rootEl.querySelector("#cs-comparison-wrap"),
    };

    bindEvents();
    if (els.plumeTimeline) {
      state.timelineCtrl = mountFlowTimeline(els.plumeTimeline, store, {
        compact: true,
        onInteract: () => {
          if (!state.flowField) {
            ensureFlowDataLoaded();
          }
        },
      });
    }
    initMinimap();
    setupCanvasObserver();
    syncFlowUiFromStore();
  }

  function bindEvents() {
    els.corridorGroup.addEventListener("click", (e) => {
      const btn = e.target.closest("button[data-corridor]");
      if (!btn) return;
      const val = Number(btn.getAttribute("data-corridor"));
      if (!val || val === state.corridorM) return;
      state.corridorM = val;
      updateSegActive(els.corridorGroup, "data-corridor", String(val));
      if (state.activeTransect?.isCustom && state.activeTransect.start && state.activeTransect.end) {
        fetchCustomTransect(state.activeTransect.start, state.activeTransect.end, val);
      } else {
        renderActiveTransect();
      }
    });

    els.veGroup.addEventListener("click", (e) => {
      const btn = e.target.closest("button[data-ve]");
      if (!btn) return;
      const val = Number(btn.getAttribute("data-ve"));
      if (!val || val === state.ve) return;
      state.ve = val;
      updateSegActive(els.veGroup, "data-ve", String(val));
      renderSvgChart();
    });

    els.wellFilter.addEventListener("change", () => {
      state.wellFilter = els.wellFilter.value;
      renderActiveTransect();
    });

    els.toggleWt.addEventListener("change", () => {
      state.showWaterTable = els.toggleWt.checked;
      renderSvgChart();
    });

    els.toggleDatums.addEventListener("change", () => {
      state.showDatums = els.toggleDatums.checked;
      renderSvgChart();
    });

    els.toggleDetails.addEventListener("change", () => {
      state.showWellDetails = els.toggleDetails.checked;
      renderSvgChart();
    });

    if (els.toggleFlow) {
      els.toggleFlow.addEventListener("change", () => {
        const on = els.toggleFlow.checked;
        store.setState({ streamlinesEnabled: on });
        if (on) {
          ensureFlowDataLoaded();
        }
      });
    }

    if (els.togglePlume) {
      els.togglePlume.addEventListener("change", () => {
        handlePlumeToggle(els.togglePlume.checked);
      });
    }

    if (els.plumeContaminant) {
      els.plumeContaminant.addEventListener("change", () => {
        store.setState({ contaminantId: els.plumeContaminant.value });
      });
    }

    if (els.plumeLevel) {
      els.plumeLevel.addEventListener("change", () => {
        store.setState({ releaseLevel: els.plumeLevel.value });
      });
    }

    if (els.plumeDepth) {
      const commitDepth = () => {
        const val = Math.max(4, Math.min(400, Number(els.plumeDepth.value) || 25));
        store.setState({ customDepthFt: val });
      };
      els.plumeDepth.addEventListener("change", commitDepth);
      els.plumeDepth.addEventListener("input", () => {
        const val = Number(els.plumeDepth.value);
        if (Number.isFinite(val) && val >= 4 && val <= 400) {
          store.setState({ customDepthFt: val });
        }
      });
    }

    if (els.btnDropProfile) {
      els.btnDropProfile.addEventListener("click", () => {
        const nextDrop = !state.dropMode;
        setDropMode(nextDrop);
        if (nextDrop) {
          ensureFlowDataLoaded();
        }
      });
    }

    if (els.btnViewPlumeMap) {
      els.btnViewPlumeMap.addEventListener("click", () => {
        const fs = store.getState();
        store.setState({ plumeEnabled: true, streamlinesEnabled: true });
        if (typeof onViewOnMap === "function") {
          const lon = Number.isFinite(fs.lon) ? fs.lon : state.activeTransect?.start?.[0] ?? -110.8755;
          const lat = Number.isFinite(fs.lat) ? fs.lat : state.activeTransect?.start?.[1] ?? 43.4998;
          onViewOnMap({
            center: [lon, lat],
            zoom: 13,
          });
        }
      });
    }

    if (els.svgStage) {
      els.svgStage.addEventListener("click", handleProfileClickToDrop);
    }

    els.btnDraw.addEventListener("click", () => {
      setDrawMode(!state.drawMode);
    });

    els.miniBasemapGroup.addEventListener("click", (e) => {
      const btn = e.target.closest("button[data-mb]");
      if (!btn) return;
      const key = btn.getAttribute("data-mb") || "roads";
      setMinimapBasemap(key);
    });

    els.btnMiniExpand.addEventListener("click", () => {
      state.minimapExpanded = !state.minimapExpanded;
      els.topGrid.classList.toggle("is-expanded", state.minimapExpanded);
      els.minimapEl.classList.toggle("is-expanded", state.minimapExpanded);
      els.btnMiniExpand.textContent = state.minimapExpanded ? "Compact" : "Expand";
      if (state.minimap) {
        requestAnimationFrame(() => {
          state.minimap.invalidateSize();
          updateMinimap();
        });
      }
    });

    els.btnViewMap.addEventListener("click", () => {
      if (!state.activeTransect || typeof onViewOnMap !== "function") return;
      onViewOnMap({
        id: state.activeTransect.area || "all",
        bbox: transectBbox(state.activeTransect),
      });
    });

    if (els.svgWrap) {
      els.svgWrap.addEventListener("mouseleave", () => {
        hideHoverTip();
        if (state.hoveredWellId) {
          state.hoveredWellId = null;
          if (!state.selectedWellId) {
            renderWellDetail(null, false);
          }
        }
      });
    }
  }

  function wellAddressOf(w) {
    if (!w) return "";
    return w.address || state.wells3dAddresses?.get(w.id) || "";
  }

  function buildWellTooltipHtml(w, { includeOffset = true } = {}) {
    const fs = store.getState();
    const impactInfo = fs.plumeEnabled ? state.impactedWellMap.get(w.id) : null;
    return renderWellTooltipCard(w, {
      address: wellAddressOf(w),
      includeOffset,
      showBottomElev: true,
      deltaWilson: true,
      fallbackLabel: "Projected Well",
      inPlumeDay: impactInfo?.firstArrivalDay ?? null,
    });
  }

  function hideHoverTip() {
    if (els.hoverTip) {
      els.hoverTip.classList.add("is-hidden");
    }
  }

  function updateSegActive(container, attr, value) {
    container.querySelectorAll("button").forEach((b) => {
      b.classList.toggle("is-active", b.getAttribute(attr) === value);
    });
  }

  function setStatusMessage(msg, isError = false) {
    if (!els.statusMsg) return;
    if (!msg) {
      els.statusMsg.classList.add("is-hidden");
      els.statusMsg.textContent = "";
      return;
    }
    els.statusMsg.textContent = msg;
    els.statusMsg.classList.remove("is-hidden");
    els.statusMsg.classList.toggle("is-error", isError);
  }

  function setDrawMode(enabled) {
    state.drawMode = Boolean(enabled);
    state.drawPointA = null;
    if (state.minimapLayers.drawPreview) {
      state.minimapLayers.drawPreview.clearLayers();
    }
    els.btnDraw.classList.toggle("is-active-draw", state.drawMode);
    els.btnDraw.textContent = state.drawMode ? "Cancel Draw" : "Draw Custom Transect";
    if (els.minimapEl) {
      els.minimapEl.classList.toggle("is-drawing", state.drawMode);
    }
    els.drawHint.textContent = state.drawMode
      ? "Click point A on map, then point B"
      : "Click Draw Custom Transect to slice anywhere";
  }

  function setMinimapBasemap(key) {
    state.minimapBasemap = key;
    if (els.miniBasemapGroup) {
      updateSegActive(els.miniBasemapGroup, "data-mb", key);
    }
    const map = state.minimap;
    if (!map || typeof window.L === "undefined") return;
    for (const lyr of state.minimapBaseLayers) {
      map.removeLayer(lyr);
    }
    state.minimapBaseLayers = createBasemapTileLayers(window.L, key).map((l) => l.addTo(map));
  }

  function initMinimap() {
    if (!els.minimapEl || typeof window.L === "undefined") return;
    const L = window.L;
    const map = L.map(els.minimapEl, {
      center: [43.485, -110.84],
      zoom: 11,
      zoomControl: true,
      attributionControl: false,
      preferCanvas: true,
    });

    state.minimap = map;
    setMinimapBasemap(state.minimapBasemap);
    state.minimapLayers.corridor = L.layerGroup().addTo(map);
    state.minimapLayers.wells = L.layerGroup().addTo(map);
    state.minimapLayers.line = L.layerGroup().addTo(map);
    state.minimapLayers.endpoints = L.layerGroup().addTo(map);
    state.minimapLayers.drawPreview = L.layerGroup().addTo(map);
    state.minimapLayers.plumeSource = L.layerGroup().addTo(map);

    map.on("click", (e) => {
      if (!state.drawMode) return;
      const pt = [Number(e.latlng.lng.toFixed(5)), Number(e.latlng.lat.toFixed(5))];
      if (!state.drawPointA) {
        state.drawPointA = pt;
        state.minimapLayers.drawPreview.clearLayers();
        L.circleMarker([pt[1], pt[0]], {
          radius: 5,
          color: "#a84a28",
          fillColor: "#ffffff",
          fillOpacity: 1,
          weight: 2,
        })
          .bindTooltip("A", { permanent: true, direction: "top", offset: [0, -5], className: "cs-ab-tip" })
          .addTo(state.minimapLayers.drawPreview);
        els.drawHint.textContent = "Point A set — now click point B";
      } else {
        const ptA = state.drawPointA;
        const ptB = pt;
        setDrawMode(false);
        fetchCustomTransect(ptA, ptB, state.corridorM);
      }
    });

    els.drawHint.textContent = "Click Draw Custom Transect to slice anywhere";
  }

  async function fetchCustomTransect(startLonLat, endLonLat, corridorM) {
    state.customBusy = true;
    setStatusMessage("Slicing custom transect across 10m DEM & water table…");
    try {
      let data = null;
      try {
        data = await clientSlicer.computeTransect({
          lon1: startLonLat[0],
          lat1: startLonLat[1],
          lon2: endLonLat[0],
          lat2: endLonLat[1],
          corridorM,
          samples: 180,
        });
      } catch (clientErr) {
        const qs = new URLSearchParams({
          lon1: startLonLat[0].toFixed(5),
          lat1: startLonLat[1].toFixed(5),
          lon2: endLonLat[0].toFixed(5),
          lat2: endLonLat[1].toFixed(5),
          corridor_m: String(corridorM),
          samples: "180",
        });
        const resp = await fetch(appUrl(`api/cross-section?${qs.toString()}`), {
          headers: { Accept: "application/json" },
        });
        if (!resp.ok) {
          throw clientErr;
        }
        data = await resp.json();
      }
      const label = `Custom Transect (${startLonLat[1].toFixed(3)}°N, ${Math.abs(startLonLat[0]).toFixed(3)}°W → ${endLonLat[1].toFixed(3)}°N, ${Math.abs(endLonLat[0]).toFixed(3)}°W)`;
      const norm = normalizeTransectPayload({ ...data, id: "custom", isCustom: true }, label);
      state.activePresetId = "custom";
      state.activeTransect = norm;
      state.selectedWellId = null;
      state.hoveredWellId = null;
      setStatusMessage("");
      renderPresetButtons();
      renderActiveTransect();
    } catch (err) {
      setStatusMessage(`Custom cross-section failed: ${err.message}`, true);
    } finally {
      state.customBusy = false;
    }
  }

  function renderPresetButtons() {
    if (!els.presetButtons || !state.presetsData) return;
    const presets = state.presetsData.presets || [];
    const btns = presets
      .map((p) => {
        const active = p.id === state.activePresetId;
        return `<button type="button" class="cs-preset-btn${active ? " is-active" : ""}" data-preset-id="${esc(p.id)}" title="${esc(p.title)}">
          <span class="cs-preset-name">${esc(p.short_label || p.title)}</span>
          <span class="cs-preset-dir num">${esc(p.direction || "")} · ${fmtNum(p.length_mi, 1)} mi</span>
        </button>`;
      })
      .join("");

    const customPill =
      state.activePresetId === "custom"
        ? `<button type="button" class="cs-preset-btn is-active is-custom" data-preset-id="custom">
             <span class="cs-preset-name">Custom Corridor</span>
             <span class="cs-preset-dir num">${fmtNum(state.activeTransect?.length_mi, 1)} mi</span>
           </button>`
        : "";

    els.presetButtons.innerHTML = btns + customPill;
    els.presetButtons.querySelectorAll("button[data-preset-id]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const id = btn.getAttribute("data-preset-id");
        if (id === "custom") return;
        selectPreset(id);
      });
    });
  }

  function selectPreset(presetId) {
    const presets = state.presetsData?.presets || [];
    const found = presets.find((p) => p.id === presetId) || presets[0];
    if (!found) return;
    state.activePresetId = found.id;
    state.activeTransect = normalizeTransectPayload(found, found.title);
    state.activeTransect.isCustom = false;
    state.selectedWellId = null;
    state.hoveredWellId = null;
    setStatusMessage("");
    renderPresetButtons();
    renderActiveTransect();
  }

  function computeVisibleWells() {
    const t = state.activeTransect;
    if (!t || !Array.isArray(t.wells)) return [];
    const maxOff = state.corridorM;
    return t.wells.filter((w) => {
      const off = w.offset_m != null ? Math.abs(Number(w.offset_m)) : 0;
      if (off > maxOff + 0.5) return false;
      return wellMatchesFilter(w, state.wellFilter);
    });
  }

  function updateMinimap() {
    const map = state.minimap;
    const t = state.activeTransect;
    if (!map || !t || typeof window.L === "undefined") return;
    const L = window.L;

    state.minimapLayers.corridor.clearLayers();
    state.minimapLayers.line.clearLayers();
    state.minimapLayers.endpoints.clearLayers();
    state.minimapLayers.wells.clearLayers();

    const [lon1, lat1] = t.start;
    const [lon2, lat2] = t.end;

    const poly = computeCorridorPolygon(t.start, t.end, state.corridorM);
    if (poly) {
      L.polygon(poly, {
        color: "#1b4965",
        weight: 1.4,
        opacity: 0.78,
        fillColor: "#2c5d7c",
        fillOpacity: 0.16,
        interactive: false,
      }).addTo(state.minimapLayers.corridor);
    }

    L.polyline(
      [
        [lat1, lon1],
        [lat2, lon2],
      ],
      {
        color: "#ffffff",
        weight: 4.5,
        opacity: 0.85,
        interactive: false,
      }
    ).addTo(state.minimapLayers.line);

    const line = L.polyline(
      [
        [lat1, lon1],
        [lat2, lon2],
      ],
      {
        color: "#1d2320",
        weight: 2.5,
        opacity: 0.95,
        interactive: false,
      }
    ).addTo(state.minimapLayers.line);

    // A & B labels
    const makeEndpoint = (lat, lon, label) =>
      L.circleMarker([lat, lon], {
        radius: 4.5,
        color: "#1d2320",
        fillColor: "#ffffff",
        fillOpacity: 1,
        weight: 2,
        interactive: false,
      })
        .bindTooltip(label, { permanent: true, direction: "top", offset: [0, -5], className: "cs-ab-tip" })
        .addTo(state.minimapLayers.endpoints);

    makeEndpoint(lat1, lon1, "A");
    makeEndpoint(lat2, lon2, "B");

    plotMinimapWells();
    updateMinimapPlumeSource();

    const bounds = line.getBounds().pad(0.28);
    map.fitBounds(bounds, { animate: false, maxZoom: 13 });
  }

  function updateMinimapPlumeSource() {
    const layer = state.minimapLayers.plumeSource;
    if (!layer || typeof window.L === "undefined") return;
    layer.clearLayers();
    const fs = store.getState();
    if (!fs.plumeEnabled || !Number.isFinite(fs.lon) || !Number.isFinite(fs.lat)) return;
    const L = window.L;
    const preset = getContaminantPreset(fs.contaminantId, state.flowField);
    const col = preset?.color || "#a84a28";
    L.circleMarker([fs.lat, fs.lon], {
      radius: 6.5,
      color: "#ffffff",
      fillColor: col,
      fillOpacity: 0.95,
      weight: 2.2,
      interactive: false,
    })
      .bindTooltip(`${preset?.shortLabel || "Plume"} release`, {
        permanent: false,
        direction: "top",
        offset: [0, -6],
        className: "cs-ab-tip",
      })
      .addTo(layer);
  }

  function plotMinimapWells() {
    const map = state.minimap;
    if (!map || typeof window.L === "undefined") return;
    const L = window.L;
    state.minimapLayers.wells.clearLayers();
    const wellCoordMap = state.wells3dCoords;
    for (const w of state.visibleWells.slice(0, 600)) {
      const coords =
        w.lon != null && w.lat != null
          ? [w.lat, w.lon]
          : wellCoordMap?.get(w.id) || null;
      if (!coords) continue;
      const isSelected = w.id === state.selectedWellId;
      const m = L.circleMarker(coords, {
        radius: isSelected ? 5 : 2.3,
        color: isSelected ? "#a84a28" : "#2c5d7c",
        fillColor: isSelected ? "#a84a28" : w.water_elev_ft != null ? "#2c5d7c" : "#7e827d",
        fillOpacity: isSelected ? 0.95 : 0.72,
        weight: isSelected ? 1.8 : 0.6,
      });
      m.bindTooltip(() => buildWellTooltipHtml(w, { includeOffset: false }), {
        className: "well-hover-tip",
        sticky: false,
        direction: "top",
        offset: [0, -4],
      });
      m.on("click", () => {
        state.selectedWellId = w.id;
        renderSvgChart();
        renderWellDetail(w, true);
        updateMinimapSelection();
      });
      m.addTo(state.minimapLayers.wells);
    }
  }

  function updateMinimapSelection() {
    // Lightweight re-plot of mini-map wells when selection changes without resetting zoom
    plotMinimapWells();
  }

  function renderActiveTransect() {
    const t = state.activeTransect;
    if (!t) return;
    state.visibleWells = computeVisibleWells();
    state.wellsById.clear();
    for (const w of state.visibleWells) {
      state.wellsById.set(w.id, w);
    }
    if (state.selectedWellId && !state.wellsById.has(state.selectedWellId)) {
      state.selectedWellId = null;
    }

    const groundVals = t.profile.ground_ft.filter((v) => v !== null && v !== undefined);
    const gMin = groundVals.length ? Math.min(...groundVals) : 6000;
    const gMax = groundVals.length ? Math.max(...groundVals) : 7000;
    const depths = state.visibleWells
      .map((w) => w.total_depth_ft)
      .filter((v) => v !== null && v !== undefined)
      .sort((a, b) => a - b);
    const medDepth = depths.length ? depths[Math.floor(depths.length / 2)] : null;

    els.titleEl.textContent = t.title;
    els.subEl.textContent = `${t.direction} · ${fmtNum(t.length_mi, 2)} mi (${Math.round(t.length_m).toLocaleString("en-US")} m) · Corridor ±${state.corridorM.toLocaleString("en-US")} m · Vertical datum: NAVD88 (ft)`;

    els.statsStrip.innerHTML = `
      <div class="cs-stat"><span class="cs-stat-k">Ground</span><span class="cs-stat-v">${fmtNum(gMin, 0)}–${fmtNum(gMax, 0)} ft</span></div>
      <div class="cs-stat"><span class="cs-stat-k">Wells in corridor</span><span class="cs-stat-v">${state.visibleWells.length.toLocaleString("en-US")}</span></div>
      <div class="cs-stat"><span class="cs-stat-k">Med well depth</span><span class="cs-stat-v">${medDepth != null ? `${fmtNum(medDepth, 0)} ft` : "—"}</span></div>
      <div class="cs-stat"><span class="cs-stat-k">Fault crossings</span><span class="cs-stat-v">${t.fault_crossings.length}</span></div>
    `;

    renderSvgChart();
    renderGeolLegend();
    updateMinimap();

    if (state.flowField) {
      refreshTransectFlow();
      refreshPlumeAndImpacts();
      drawFlowCanvas();
    } else {
      const fs = store.getState();
      if (fs.streamlinesEnabled || fs.plumeEnabled) {
        ensureFlowDataLoaded();
      } else {
        renderPlumeMetrics();
      }
    }

    if (state.selectedWellId && state.wellsById.has(state.selectedWellId)) {
      renderWellDetail(state.wellsById.get(state.selectedWellId), true);
    } else {
      renderWellDetail(null, false);
    }
  }

  // ---- Flow Streamlines & 3D Contaminant Plume Projection ----

  function setDropMode(enabled) {
    state.dropMode = Boolean(enabled);
    if (els.svgWrap) {
      els.svgWrap.classList.toggle("is-drop-mode", state.dropMode);
    }
    if (els.btnDropProfile) {
      els.btnDropProfile.classList.toggle("is-active-draw", state.dropMode);
      els.btnDropProfile.textContent = state.dropMode ? "Click on Profile…" : "Click Profile to Drop";
    }
  }

  function pickDefaultSeedForTransect(transect, flowField) {
    if (!transect) return null;
    const pref = DEFAULT_SEED_BY_PRESET[transect.id];
    if (pref) {
      const proj = projectPointOntoTransect(transect, pref.lon, pref.lat);
      const activeOk = !flowField || flowField.sampleAt(pref.lon, pref.lat)?.active;
      if (proj && proj.distToSegM <= 1500 && activeOk) {
        return pref;
      }
    }

    // Scan transect profile for active aquifer points biased toward higher-WT upstream side
    const samples = flowField && transect.profile ? flowField.sampleTransectFlow(transect.profile) : [];
    const activePts = samples.filter((pt) => pt && pt.active && pt.wtFt != null);
    if (activePts.length > 0) {
      const firstWt = activePts[0].wtFt;
      const lastWt = activePts[activePts.length - 1].wtFt;
      // Pick ~32% from the higher-WT side so the plume travels into the transect
      const frac = firstWt >= lastWt ? 0.32 : 0.68;
      const pick = activePts[Math.min(activePts.length - 1, Math.max(0, Math.floor(activePts.length * frac)))];
      return { lon: pick.lon, lat: pick.lat, scenarioId: "custom" };
    }

    const mid = sampleProfileAtDistMi(transect, (transect.length_mi || 1) * 0.45);
    return mid ? { lon: mid.lon, lat: mid.lat, scenarioId: "custom" } : null;
  }

  function ensureSourceNearActiveTransectIfNeeded() {
    const t = state.activeTransect;
    if (!t) return;
    const fs = store.getState();
    const proj = projectPointOntoTransect(t, fs.lon, fs.lat);
    const nearTransect = proj && proj.distToSegM <= 1500;
    const activeAtSource = !state.flowField || Boolean(state.flowField.sampleAt(fs.lon, fs.lat)?.active);
    if (nearTransect && activeAtSource) {
      return;
    }
    const seed = pickDefaultSeedForTransect(t, state.flowField);
    if (seed) {
      store.dropAt(seed.lon, seed.lat, {
        plumeEnabled: true,
        scenarioId: seed.scenarioId || "custom",
        pickMode: false,
      });
    }
  }

  function handlePlumeToggle(enabled) {
    if (!enabled) {
      setDropMode(false);
      store.setState({ plumeEnabled: false, playing: false });
      return;
    }
    if (state.flowField) {
      const t = state.activeTransect;
      const fs = store.getState();
      const proj = t ? projectPointOntoTransect(t, fs.lon, fs.lat) : null;
      const near = proj && proj.distToSegM <= 1500;
      const activeOk = Boolean(state.flowField.sampleAt(fs.lon, fs.lat)?.active);
      if (near && activeOk) {
        store.setState({ plumeEnabled: true });
      } else {
        const seed = pickDefaultSeedForTransect(t, state.flowField);
        if (seed) {
          store.dropAt(seed.lon, seed.lat, {
            plumeEnabled: true,
            scenarioId: seed.scenarioId || "custom",
            pickMode: false,
          });
        } else {
          store.setState({ plumeEnabled: true });
        }
      }
    } else {
      store.setState({ plumeEnabled: true });
      ensureFlowDataLoaded().then(() => {
        if (store.getState().plumeEnabled) {
          ensureSourceNearActiveTransectIfNeeded();
        }
      });
    }
  }

  function handleProfileClickToDrop(e) {
    if (!state.dropMode || !state.chartProj || !state.activeTransect) return;
    const svgEl = els.svgStage?.querySelector("#cs-svg");
    if (!svgEl) return;
    const rect = svgEl.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;

    const proj = state.chartProj;
    const vx = ((e.clientX - rect.left) / rect.width) * proj.width;
    const vy = ((e.clientY - rect.top) / rect.height) * proj.height;
    if (
      vx < proj.padL - 12 ||
      vx > proj.padL + proj.plotW + 12 ||
      vy < proj.padT - 12 ||
      vy > proj.padT + proj.plotH + 12
    ) {
      return;
    }

    const clampedVx = Math.max(proj.padL, Math.min(proj.padL + proj.plotW, vx));
    const clampedVy = Math.max(proj.padT, Math.min(proj.padT + proj.plotH, vy));
    const distMi = ((clampedVx - proj.padL) / proj.plotW) * (proj.xMax - proj.xMin);
    const clickedZFt = proj.yMax - ((clampedVy - proj.padT) / proj.plotH) * (proj.yMax - proj.yMin);

    const pt = sampleProfileAtDistMi(state.activeTransect, distMi);
    if (!pt || !Number.isFinite(pt.lon) || !Number.isFinite(pt.lat)) return;

    const fs = store.getState();
    const dropOpts = {
      plumeEnabled: true,
      scenarioId: "custom",
      pickMode: false,
    };

    if (fs.releaseLevel === "deep_custom" && pt.groundFt != null) {
      const belowWt = pt.wtFt != null && clickedZFt <= pt.wtFt;
      const belowSurface = clickedZFt < pt.groundFt - 4;
      if (belowWt || belowSurface) {
        dropOpts.customDepthFt = Math.max(4, Math.min(400, Math.round(pt.groundFt - clickedZFt)));
      }
    }

    e.preventDefault();
    e.stopPropagation();
    setDropMode(false);
    store.dropAt(pt.lon, pt.lat, dropOpts);
    if (!state.flowField) {
      ensureFlowDataLoaded();
    }
  }

  function ensureFlowDataLoaded() {
    if (state.flowField) {
      if (!state.wellIndex && state.wells3dData) {
        state.wellIndex = buildDrinkingWellIndex(state.wells3dData);
      }
      return Promise.resolve({ flowField: state.flowField, wellIndex: state.wellIndex });
    }
    if (state.flowLoadPromise) return state.flowLoadPromise;

    state.flowLoading = true;
    state.flowLoadError = "";
    renderPlumeMetrics();

    const loader =
      typeof ensureFlowField === "function"
        ? ensureFlowField()
        : loadFlowField().then((flowField) => ({
            flowField,
            wellIndex: state.wells3dData ? buildDrinkingWellIndex(state.wells3dData) : null,
          }));

    state.flowLoadPromise = Promise.resolve(loader)
      .then((res) => {
        state.flowField = res?.flowField || res || null;
        state.wellIndex =
          res?.wellIndex ||
          state.wellIndex ||
          (state.wells3dData ? buildDrinkingWellIndex(state.wells3dData) : null);
        state.flowLoading = false;
        refreshTransectFlow();
        refreshPlumeAndImpacts();
        resizeFlowCanvas();
        drawFlowCanvas();
        updateAnimationLoop();
        return { flowField: state.flowField, wellIndex: state.wellIndex };
      })
      .catch((err) => {
        state.flowLoading = false;
        state.flowLoadPromise = null;
        state.flowLoadError = err?.message || "Failed to load groundwater flow field";
        renderPlumeMetrics();
        return null;
      });

    return state.flowLoadPromise;
  }

  function refreshTransectFlow() {
    const t = state.activeTransect;
    if (!state.flowField || !t?.profile) {
      state.transectFlow = null;
      state.transectFlowId = null;
      state.flowParticles = [];
      return;
    }
    const key = `${t.id}:${t.start?.join(",")}:${t.end?.join(",")}:${t.profile.dist_mi?.length || 0}`;
    if (state.transectFlowId === key && Array.isArray(state.transectFlow)) {
      return;
    }
    state.transectFlow = state.flowField.sampleTransectFlow(t.profile);
    state.transectFlowId = key;
    state.transectActiveSamples = state.transectFlow.filter((pt) => pt && pt.active && pt.wtFt != null);
    state.transectVadSamples = state.transectActiveSamples.filter(
      (pt) => pt.vadoseFt >= 4 && pt.groundFt != null
    );
    seedFlowParticles();
  }

  function sampleTransectFlowAtMi(mi) {
    const arr = state.transectFlow;
    if (!arr || arr.length === 0) return null;
    if (mi <= arr[0].distMi) return arr[0];
    if (mi >= arr[arr.length - 1].distMi) return arr[arr.length - 1];
    let lo = 0;
    let hi = arr.length - 1;
    while (lo + 1 < hi) {
      const mid = (lo + hi) >> 1;
      if (arr[mid].distMi <= mi) lo = mid;
      else hi = mid;
    }
    const a = arr[lo];
    const b = arr[hi];
    if (!a.active && !b.active) return a;
    if (!a.active) return b;
    if (!b.active) return a;
    const span = b.distMi - a.distMi;
    const f = span > 1e-9 ? (mi - a.distMi) / span : 0;
    return {
      active: true,
      distMi: mi,
      vParallelFtDay: a.vParallelFtDay + (b.vParallelFtDay - a.vParallelFtDay) * f,
      vCrossMDay: a.vCrossMDay + (b.vCrossMDay - a.vCrossMDay) * f,
      vadoseFt: a.vadoseFt + (b.vadoseFt - a.vadoseFt) * f,
      vVadFtDay: a.vVadFtDay + (b.vVadFtDay - a.vVadFtDay) * f,
      wtFt: a.wtFt != null && b.wtFt != null ? a.wtFt + (b.wtFt - a.wtFt) * f : (a.wtFt ?? b.wtFt),
      groundFt:
        a.groundFt != null && b.groundFt != null
          ? a.groundFt + (b.groundFt - a.groundFt) * f
          : (a.groundFt ?? b.groundFt),
    };
  }

  function spawnSatParticle(activeSamples, randomAge = false) {
    if (!activeSamples.length) return null;
    const pick = activeSamples[Math.floor(Math.random() * activeSamples.length)];
    const jitterMi = (Math.random() - 0.5) * 0.04;
    const totalMi = state.activeTransect?.length_mi || 1;
    const distMi = Math.max(0, Math.min(totalMi, pick.distMi + jitterMi));
    const depthBelowWt = 4 + Math.pow(Math.random(), 1.15) * 176;
    const maxAge = 2.6 + Math.random() * 3.4;
    const zFt = (pick.wtFt ?? 6200) - depthBelowWt;
    return {
      kind: "sat",
      distMi,
      depthBelowWt,
      age: randomAge ? Math.random() * maxAge : 0,
      maxAge,
      trail: [{ mi: distMi, z: zFt }],
    };
  }

  function spawnVadParticle(vadSamples, randomProgress = false) {
    if (!vadSamples.length) return null;
    const pick = vadSamples[Math.floor(Math.random() * vadSamples.length)];
    const jitterMi = (Math.random() - 0.5) * 0.03;
    const totalMi = state.activeTransect?.length_mi || 1;
    const distMi = Math.max(0, Math.min(totalMi, pick.distMi + jitterMi));
    const topZ = (pick.groundFt ?? (pick.wtFt + pick.vadoseFt)) - 1.5;
    const botZ = pick.wtFt;
    const span = Math.max(2, topZ - botZ);
    const prog = randomProgress ? Math.random() : 0;
    const zFt = topZ - prog * span;
    return {
      kind: "vad",
      distMi,
      zFt,
      topZ,
      botZ,
      vVadFtDay: pick.vVadFtDay || 2.0,
      age: prog,
    };
  }

  function seedFlowParticles() {
    const activeSamples = state.transectActiveSamples || [];
    const vadSamples = state.transectVadSamples || [];
    const particles = [];
    for (let i = 0; i < SAT_PARTICLE_COUNT; i++) {
      const p = spawnSatParticle(activeSamples, true);
      if (p) particles.push(p);
    }
    for (let i = 0; i < VAD_PARTICLE_COUNT; i++) {
      const p = spawnVadParticle(vadSamples, true);
      if (p) particles.push(p);
    }
    state.flowParticles = particles;
  }

  function stepFlowParticles(dtSec) {
    const arr = state.transectFlow;
    if (!arr || !arr.length || !state.flowParticles.length) return;
    const activeSamples = state.transectActiveSamples || [];
    const vadSamples = state.transectVadSamples || [];
    const totalMi = Math.max(0.05, state.activeTransect?.length_mi || 1);
    const visualDaysPerSec = Math.max(14, Math.min(85, (totalMi * FEET_PER_MILE) / 140));
    const maxStepMiPerSec = totalMi * 0.075;

    for (let i = 0; i < state.flowParticles.length; i++) {
      const p = state.flowParticles[i];
      if (p.kind === "sat") {
        p.age += dtSec;
        const s = sampleTransectFlowAtMi(p.distMi);
        if (!s || !s.active || s.wtFt == null || p.age >= p.maxAge || p.distMi < 0 || p.distMi > totalMi) {
          const fresh = spawnSatParticle(activeSamples, false);
          if (fresh) state.flowParticles[i] = fresh;
          continue;
        }
        const depthScale = 1.0 / (1.0 + p.depthBelowWt / 140.0);
        const vParFtDay = s.vParallelFtDay * depthScale;
        let dMi = (vParFtDay * visualDaysPerSec * dtSec) / FEET_PER_MILE;
        const maxD = maxStepMiPerSec * dtSec;
        if (dMi > maxD) dMi = maxD;
        else if (dMi < -maxD) dMi = -maxD;

        p.distMi += dMi;
        const sNext = sampleTransectFlowAtMi(p.distMi);
        if (!sNext || !sNext.active || sNext.wtFt == null || p.distMi < 0 || p.distMi > totalMi) {
          const fresh = spawnSatParticle(activeSamples, false);
          if (fresh) state.flowParticles[i] = fresh;
          continue;
        }
        const zFt = sNext.wtFt - p.depthBelowWt;
        p.trail.push({ mi: p.distMi, z: zFt });
        if (p.trail.length > 12) p.trail.shift();
      } else {
        // Vadose vertical percolation droplet
        const span = Math.max(2, p.topZ - p.botZ);
        const speedNorm = Math.max(0.28, Math.min(1.15, (p.vVadFtDay || 2.0) / 4.5));
        p.zFt -= span * speedNorm * 0.42 * dtSec;
        p.age = (p.topZ - p.zFt) / span;
        if (p.zFt <= p.botZ || p.age >= 1) {
          const fresh = spawnVadParticle(vadSamples, false);
          if (fresh) state.flowParticles[i] = fresh;
        }
      }
    }
  }

  function ensurePlumeSimulation() {
    const fs = store.getState();
    if (!fs.plumeEnabled || !state.flowField) {
      state.plumeSim = null;
      state.plumeSimKey = "";
      return null;
    }
    const key = [
      Number(fs.lon).toFixed(6),
      Number(fs.lat).toFixed(6),
      fs.releaseLevel,
      Math.round(Number(fs.customDepthFt) || 25),
      fs.contaminantId,
    ].join("|");
    if (state.plumeSim && state.plumeSimKey === key) {
      return state.plumeSim;
    }
    state.plumeSim = createPlumeSimulation(state.flowField, {
      lon: fs.lon,
      lat: fs.lat,
      releaseLevel: fs.releaseLevel,
      customDepthFt: fs.customDepthFt,
      contaminantId: fs.contaminantId,
      numParticles: 360,
      maxDays: PLUME_MAX_DAYS,
      dtDays: 2,
      snapshotStepDays: 15,
    });
    state.plumeSimKey = key;
    return state.plumeSim;
  }

  function refreshPlumeAndImpacts() {
    const fs = store.getState();
    const t = state.activeTransect;
    if (!fs.plumeEnabled || !state.flowField || !t) {
      state.impactedWellMap.clear();
      state.corridorImpactedCount = 0;
      state.corridorEarliestDay = null;
      state.totalImpactedCount = 0;
      state.outsideCorridorPct = 0;
      syncImpactedWellHighlights();
      renderPlumeMetrics();
      updateMinimapPlumeSource();
      return;
    }

    const sim = ensurePlumeSimulation();
    if (!sim || !sim.valid) {
      state.impactedWellMap.clear();
      state.corridorImpactedCount = 0;
      state.corridorEarliestDay = null;
      state.totalImpactedCount = 0;
      state.outsideCorridorPct = 0;
      syncImpactedWellHighlights();
      renderPlumeMetrics();
      updateMinimapPlumeSource();
      return;
    }

    const frame = sim.getFrameAtDay(fs.timeDays);
    // Compute % of particles outside ±corridorM of active transect plane
    let outCount = 0;
    const totalP = frame.count || 0;
    const arr = frame.particles;
    const stride = frame.stride || 5;
    if (totalP > 0 && arr) {
      for (let i = 0; i < totalP; i++) {
        const off = i * stride;
        const pProj = projectPointOntoTransect(t, arr[off], arr[off + 1]);
        if (!pProj || Math.abs(pProj.offsetM) > state.corridorM) {
          outCount++;
        }
      }
      state.outsideCorridorPct = (outCount / totalP) * 100;
    } else {
      state.outsideCorridorPct = 0;
    }

    // Evaluate impacted drinking-water wells
    const impact = evaluateImpactedWells(state.wellIndex, sim, fs.timeDays);
    state.impactedWellMap.clear();
    let corridorCount = 0;
    let corridorEarliest = null;
    const totalMi = t.length_mi || 1;
    for (const iw of impact.wells || []) {
      state.impactedWellMap.set(iw.id, iw);
      const wp = projectPointOntoTransect(t, iw.lon, iw.lat);
      if (
        wp &&
        Math.abs(wp.offsetM) <= state.corridorM + 0.5 &&
        wp.alongMi >= -0.05 &&
        wp.alongMi <= totalMi + 0.05
      ) {
        corridorCount++;
        if (corridorEarliest === null || iw.firstArrivalDay < corridorEarliest) {
          corridorEarliest = iw.firstArrivalDay;
        }
      }
    }
    state.corridorImpactedCount = corridorCount;
    state.corridorEarliestDay = corridorEarliest;
    state.totalImpactedCount = impact.count || 0;

    syncImpactedWellHighlights();
    renderPlumeMetrics(frame);
    updateMinimapPlumeSource();
  }

  function syncImpactedWellHighlights() {
    const fs = store.getState();
    const activeIds = [];
    if (fs.plumeEnabled && state.impactedWellMap.size > 0) {
      for (const w of state.visibleWells) {
        if (state.impactedWellMap.has(w.id)) activeIds.push(w.id);
      }
    }
    const nextKey = activeIds.sort().join(",");
    if (nextKey === state.impactedWellsKey) return;
    state.impactedWellsKey = nextKey;

    const wellsLayer = els.svgStage?.querySelector("#cs-wells-layer");
    if (!wellsLayer) return;
    const hitSet = new Set(activeIds);
    wellsLayer.querySelectorAll("g.cs-well").forEach((g) => {
      const wid = g.getAttribute("data-well-id");
      const hit = hitSet.has(wid);
      g.classList.toggle("cs-well-impacted", hit);
      const halo = g.querySelector(".cs-well-impact-halo");
      if (halo) {
        halo.setAttribute("stroke-opacity", hit ? "0.34" : "0");
      }
    });

    // Refresh pinned well detail panel if open
    if (state.selectedWellId && state.wellsById.has(state.selectedWellId)) {
      renderWellDetail(state.wellsById.get(state.selectedWellId), true);
    }
  }

  function syncFlowUiFromStore() {
    if (!els.plumeBar) return;
    const fs = store.getState();
    const activeAny = Boolean(fs.streamlinesEnabled || fs.plumeEnabled);

    if (els.toggleFlow) els.toggleFlow.checked = Boolean(fs.streamlinesEnabled);
    if (els.togglePlume) els.togglePlume.checked = Boolean(fs.plumeEnabled);
    els.plumeBar.classList.toggle("is-hidden", !activeAny);

    if (els.plumeContaminant && els.plumeContaminant.value !== fs.contaminantId) {
      els.plumeContaminant.value = fs.contaminantId;
    }
    if (els.plumeLevel && els.plumeLevel.value !== fs.releaseLevel) {
      els.plumeLevel.value = fs.releaseLevel;
    }
    if (els.plumeDepthWrap) {
      els.plumeDepthWrap.classList.toggle("is-hidden", fs.releaseLevel !== "deep_custom");
    }
    if (els.plumeDepth && document.activeElement !== els.plumeDepth) {
      els.plumeDepth.value = String(Math.round(Number(fs.customDepthFt) || 25));
    }
    if (state.timelineCtrl) {
      state.timelineCtrl.sync(fs);
    }
  }

  function renderPlumeMetrics(cachedFrame = null) {
    if (!els.plumeMetrics || !els.plumeNote) return;
    const fs = store.getState();
    if (!fs.streamlinesEnabled && !fs.plumeEnabled) {
      els.plumeMetrics.innerHTML = "";
      els.plumeNote.classList.add("is-hidden");
      els.plumeNote.textContent = "";
      return;
    }

    if (state.flowLoading) {
      els.plumeMetrics.innerHTML = `<span>Loading groundwater flow field…</span>`;
      els.plumeNote.classList.add("is-hidden");
      return;
    }

    if (state.flowLoadError) {
      els.plumeMetrics.innerHTML = "";
      els.plumeNote.textContent = `Flow field unavailable: ${state.flowLoadError}`;
      els.plumeNote.classList.remove("is-hidden");
      return;
    }

    if (!fs.plumeEnabled) {
      const activePts = (state.transectFlow || []).filter((p) => p && p.active);
      if (!activePts.length) {
        els.plumeMetrics.innerHTML = `<span>No modeled alluvial aquifer along this transect.</span>`;
      } else {
        const vParAvg =
          activePts.reduce((acc, p) => acc + p.vParallelFtDay, 0) / activePts.length;
        const vMax = Math.max(...activePts.map((p) => Math.abs(p.vParallelFtDay)));
        const vadMin = Math.min(...activePts.map((p) => p.vadoseFt));
        const vadMax = Math.max(...activePts.map((p) => p.vadoseFt));
        els.plumeMetrics.innerHTML = `
          <span><strong>Avg parallel flow:</strong> ${esc(fmtSignedVelocity(vParAvg))} (peak ${fmtNum(vMax, 1)} ft/day)</span>
          <span><strong>Vadose depth:</strong> ${fmtNum(vadMin, 0)}–${fmtNum(vadMax, 0)} ft</span>
          <span>Enable <strong>Drop Contaminant</strong> or click <strong>Click Profile to Drop</strong> to simulate transport.</span>
        `;
      }
      els.plumeNote.classList.add("is-hidden");
      els.plumeNote.textContent = "";
      return;
    }

    const sim = state.plumeSim;
    if (!sim || !sim.valid) {
      els.plumeMetrics.innerHTML = `
        <span><strong>Source:</strong> ${fs.lat.toFixed(4)}°N, ${Math.abs(fs.lon).toFixed(4)}°W (outside modeled valley aquifer)</span>
      `;
      els.plumeNote.textContent =
        "Selected release point is outside the modeled alluvial aquifer — click 'Click Profile to Drop' and click along the valley floor.";
      els.plumeNote.classList.remove("is-hidden");
      return;
    }

    const frame = cachedFrame || sim.getFrameAtDay(fs.timeDays);
    const st = frame.stats || {};
    const src = sim.source || {};
    const srcProj = projectPointOntoTransect(state.activeTransect, fs.lon, fs.lat);
    const localFlow = srcProj ? sampleTransectFlowAtMi(srcProj.alongMi) : null;
    const vParLocal = localFlow?.active ? localFlow.vParallelFtDay : null;

    let btStr = "—";
    if (st.medianBreakthroughDay != null) {
      btStr =
        st.medianBreakthroughDay < 0.5
          ? "Immediate (sat.)"
          : `${fmtNum(st.medianBreakthroughDay, 0)} d`;
    } else if (st.vadoseCount > 0) {
      btStr = "In vadose…";
    }

    const travelStr = fmtTravelDistance(st.p90TravelM ?? st.meanTravelM ?? 0);
    const remMassPct = Math.round(Math.max(0, Math.min(1, st.meanMass ?? 1)) * 100);

    let wellsStr = `${state.corridorImpactedCount}`;
    if (state.corridorImpactedCount > 0 && state.corridorEarliestDay != null) {
      wellsStr += ` (earliest ~${Math.max(1, Math.round(state.corridorEarliestDay))}d)`;
    }
    if (state.totalImpactedCount > state.corridorImpactedCount) {
      wellsStr += ` · ${state.totalImpactedCount} total 3D`;
    }

    els.plumeMetrics.innerHTML = `
      <span><strong>Source:</strong> ${fs.lat.toFixed(4)}°N, ${Math.abs(fs.lon).toFixed(4)}°W · ${fmtElev(src.groundFt, 0)} · Vadose ${fmtNum(src.vadoseFt, 1)} ft</span>
      <span><strong>Breakthrough:</strong> ${esc(btStr)}</span>
      <span><strong>Transect flow:</strong> ${esc(fmtSignedVelocity(vParLocal))}</span>
      <span><strong>3D travel (P90):</strong> ${esc(travelStr)}</span>
      <span><strong>Mass:</strong> ${remMassPct}%</span>
      <span><strong>Stream baseflow:</strong> ${esc(formatStreamDischargeSummary(st, sim.source))}</span>
      <span><strong>Corridor drinking wells:</strong> ${esc(wellsStr)}</span>
    `;

    // Honest 2D-slice out-of-plane / cross-flow note
    const notes = [];
    if (srcProj && srcProj.distToSegM > 1500) {
      notes.push(
        `Current plume source is ${fmtNum(srcProj.distToSegM / 1000, 1)} km from this transect — click 'Click Profile to Drop' to place a release on this slice, or View Plume on Map.`
      );
    } else if (state.outsideCorridorPct > 35) {
      notes.push(
        `Cross-flow carries ${Math.round(state.outsideCorridorPct)}% of particles outside this ±${state.corridorM.toLocaleString("en-US")} m slice — click View Plume on Map for full 2D path.`
      );
    }

    if (notes.length) {
      els.plumeNote.textContent = notes.join(" ");
      els.plumeNote.classList.remove("is-hidden");
    } else {
      els.plumeNote.textContent = "";
      els.plumeNote.classList.add("is-hidden");
    }
  }

  function setupCanvasObserver() {
    if (state.resizeObserver) {
      state.resizeObserver.disconnect();
      state.resizeObserver = null;
    }
    if (typeof ResizeObserver === "undefined" || !els.svgStage) return;
    state.resizeObserver = new ResizeObserver(() => {
      resizeFlowCanvas();
      drawFlowCanvas();
    });
    state.resizeObserver.observe(els.svgStage);
  }

  function resizeFlowCanvas() {
    const canvas = els.flowCanvas;
    const svgEl = els.svgStage?.querySelector("#cs-svg");
    const proj = state.chartProj;
    if (!canvas || !svgEl || !proj) return false;
    const rect = svgEl.getBoundingClientRect();
    const cssW = Math.round(svgEl.clientWidth || rect.width);
    const cssH = Math.round(svgEl.clientHeight || rect.height);
    if (cssW <= 0 || cssH <= 0) return false;

    const dpr = Math.min(window.devicePixelRatio || 1, 2.5);
    const targetW = Math.round(cssW * dpr);
    const targetH = Math.round(cssH * dpr);

    canvas.style.width = `${cssW}px`;
    canvas.style.height = `${cssH}px`;
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }

    state.canvasMetrics = {
      cssW,
      cssH,
      dpr,
      scaleX: cssW / proj.width,
      scaleY: cssH / proj.height,
    };
    return true;
  }

  function drawFlowCanvas() {
    const canvas = els.flowCanvas;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    const fs = store.getState();
    const proj = state.chartProj;
    if ((!fs.streamlinesEnabled && !fs.plumeEnabled) || !proj || !state.flowField) {
      return;
    }
    if (!state.canvasMetrics && !resizeFlowCanvas()) {
      return;
    }
    const { dpr, scaleX, scaleY } = state.canvasMetrics;
    ctx.setTransform(dpr * scaleX, 0, 0, dpr * scaleY, 0, 0);

    ctx.save();
    ctx.beginPath();
    ctx.rect(proj.padL, proj.padT, proj.plotW, proj.plotH);
    ctx.clip();

    // 1. Animated Vertical-Slice Flow Streamlines
    if (fs.streamlinesEnabled && state.flowParticles.length > 0) {
      ctx.lineCap = "round";
      ctx.lineJoin = "round";

      for (let i = 0; i < state.flowParticles.length; i++) {
        const p = state.flowParticles[i];
        if (p.kind === "sat") {
          const lifeFrac = p.maxAge > 0 ? p.age / p.maxAge : 0;
          const fadeIn = Math.min(1, lifeFrac / 0.16);
          const fadeOut = Math.min(1, (1 - lifeFrac) / 0.22);
          const baseAlpha = Math.max(0, Math.min(1, fadeIn * fadeOut)) * 0.56;
          if (baseAlpha <= 0.01) continue;

          const tr = p.trail;
          if (tr.length >= 2) {
            for (let k = 1; k < tr.length; k++) {
              const segFrac = k / (tr.length - 1);
              const x0 = proj.xOf(tr[k - 1].mi);
              const y0 = proj.yOf(tr[k - 1].z);
              const x1 = proj.xOf(tr[k].mi);
              const y1 = proj.yOf(tr[k].z);
              ctx.strokeStyle = `rgba(34, 98, 140, ${(baseAlpha * segFrac * 0.85).toFixed(3)})`;
              ctx.lineWidth = 0.8 + segFrac * 1.1;
              ctx.beginPath();
              ctx.moveTo(x0, y0);
              ctx.lineTo(x1, y1);
              ctx.stroke();
            }
          }
          const head = tr[tr.length - 1];
          if (head) {
            const hx = proj.xOf(head.mi);
            const hy = proj.yOf(head.z);
            ctx.fillStyle = `rgba(27, 82, 120, ${(baseAlpha * 1.05).toFixed(3)})`;
            ctx.beginPath();
            ctx.arc(hx, hy, 1.35, 0, Math.PI * 2);
            ctx.fill();
          }
        } else {
          // Vertical vadose percolation droplet
          const fade = Math.sin(Math.max(0, Math.min(1, p.age)) * Math.PI);
          const alpha = fade * 0.48;
          if (alpha <= 0.01) continue;
          const vx = proj.xOf(p.distMi);
          const vy = proj.yOf(p.zFt);
          ctx.strokeStyle = `rgba(176, 118, 38, ${(alpha * 0.85).toFixed(3)})`;
          ctx.lineWidth = 1.25;
          ctx.beginPath();
          ctx.moveTo(vx, vy - 5.5);
          ctx.lineTo(vx, vy);
          ctx.stroke();
          ctx.fillStyle = `rgba(176, 118, 38, ${alpha.toFixed(3)})`;
          ctx.beginPath();
          ctx.arc(vx, vy, 1.2, 0, Math.PI * 2);
          ctx.fill();
        }
      }
    }

    // 2. Projected 3D Contaminant Plume Particles & Source Drop Marker
    if (fs.plumeEnabled && state.plumeSim?.valid && state.activeTransect) {
      const sim = state.plumeSim;
      const frame = sim.getFrameAtDay(fs.timeDays);
      const arr = frame.particles;
      const count = frame.count || 0;
      const stride = frame.stride || 5;
      const streamCodes = frame.streamCodes || null;
      const sliceHalfM = Math.max(state.corridorM * 1.5, 600);
      const preset = sim.contaminant || getContaminantPreset(fs.contaminantId, state.flowField);
      const [cr, cg, cb] = hexToRgb(preset?.color || "#a84a28");

      for (let i = 0; i < count; i++) {
        const off = i * stride;
        const pLon = arr[off];
        const pLat = arr[off + 1];
        const pZ = arr[off + 2];
        const pMass = arr[off + 3];
        const pPhase = arr[off + 4];
        const sc = streamCodes ? streamCodes[i] : 0;
        if (pPhase === 2 && sc <= 0) continue;
        if (pPhase !== 2 && pMass < 0.015) continue;

        const pProj = projectPointOntoTransect(state.activeTransect, pLon, pLat);
        if (!pProj) continue;
        const absOff = Math.abs(pProj.offsetM);
        if (absOff > sliceHalfM) continue;

        const px = proj.xOf(pProj.alongMi);
        const py = proj.yOf(pZ);
        if (
          px < proj.padL - 8 ||
          px > proj.padL + proj.plotW + 8 ||
          py < proj.padT - 8 ||
          py > proj.padT + proj.plotH + 8
        ) {
          continue;
        }

        const planeFade = 1.0 - (absOff / sliceHalfM) * 0.72;
        const massAlpha = Math.max(0.12, Math.min(1, pMass));

        if (pPhase === 2 && sc > 0) {
          // Stream baseflow discharge near streambed/water table: crisp river-blue hollow ring
          ctx.beginPath();
          ctx.arc(px, py, 3.2, 0, Math.PI * 2);
          ctx.fillStyle = `rgba(255, 255, 255, ${(0.78 * Math.max(0.45, planeFade)).toFixed(3)})`;
          ctx.fill();
          ctx.lineWidth = 1.45;
          ctx.strokeStyle = `rgba(44, 93, 124, ${(0.90 * Math.max(0.5, planeFade)).toFixed(3)})`;
          ctx.stroke();
        } else if (pPhase === 0) {
          // Vadose vertical droplet (warm amber)
          const a = Math.min(0.9, 0.75 * planeFade * massAlpha);
          ctx.strokeStyle = `rgba(217, 119, 6, ${(a * 0.75).toFixed(3)})`;
          ctx.lineWidth = 1.6;
          ctx.beginPath();
          ctx.moveTo(px, py - 4.5);
          ctx.lineTo(px, py + 0.5);
          ctx.stroke();

          ctx.fillStyle = `rgba(217, 119, 6, ${a.toFixed(3)})`;
          ctx.beginPath();
          ctx.arc(px, py, 2.0, 0, Math.PI * 2);
          ctx.fill();
        } else {
          // Saturated plume particle
          const haloAlpha = 0.2 * planeFade * massAlpha;
          const coreAlpha = Math.min(0.92, 0.78 * planeFade * massAlpha);
          ctx.fillStyle = `rgba(${cr}, ${cg}, ${cb}, ${haloAlpha.toFixed(3)})`;
          ctx.beginPath();
          ctx.arc(px, py, 4.6, 0, Math.PI * 2);
          ctx.fill();

          ctx.fillStyle = `rgba(${cr}, ${cg}, ${cb}, ${coreAlpha.toFixed(3)})`;
          ctx.beginPath();
          ctx.arc(px, py, 2.25, 0, Math.PI * 2);
          ctx.fill();
        }
      }

      // Draw crisp Source Drop Marker if near transect
      const srcProj = projectPointOntoTransect(state.activeTransect, fs.lon, fs.lat);
      const totalMi = state.activeTransect.length_mi || 1;
      if (
        srcProj &&
        Math.abs(srcProj.offsetM) <= Math.max(state.corridorM * 2, 1600) &&
        srcProj.alongMi >= -0.15 &&
        srcProj.alongMi <= totalMi + 0.15
      ) {
        const sx = proj.xOf(srcProj.alongMi);
        const releaseZFt = sim.source?.z0Ft ?? proj.groundAtMi(srcProj.alongMi) - 4;
        const gFt = sim.source?.groundFt ?? proj.groundAtMi(srcProj.alongMi);
        const sy = proj.yOf(releaseZFt);
        const gy = proj.yOf(gFt);

        // Dashed vertical guide from ground surface to release elevation
        ctx.save();
        ctx.setLineDash([3, 2.5]);
        ctx.strokeStyle = `rgba(${cr}, ${cg}, ${cb}, 0.78)`;
        ctx.lineWidth = 1.3;
        ctx.beginPath();
        ctx.moveTo(sx, gy);
        ctx.lineTo(sx, sy);
        ctx.stroke();
        ctx.restore();

        // Target ring + diamond at release elevation
        ctx.fillStyle = "#ffffff";
        ctx.beginPath();
        ctx.arc(sx, sy, 6.2, 0, Math.PI * 2);
        ctx.fill();

        ctx.strokeStyle = `rgb(${cr}, ${cg}, ${cb})`;
        ctx.lineWidth = 2.1;
        ctx.beginPath();
        ctx.arc(sx, sy, 5.2, 0, Math.PI * 2);
        ctx.stroke();

        ctx.fillStyle = `rgb(${cr}, ${cg}, ${cb})`;
        ctx.beginPath();
        ctx.arc(sx, sy, 2.3, 0, Math.PI * 2);
        ctx.fill();

        // Subtle crisp release label
        const levelLabel =
          fs.releaseLevel === "water_table"
            ? "Release: Water Table"
            : fs.releaseLevel === "deep_custom"
              ? `Release: Deep ${Math.round(Number(fs.customDepthFt) || 25)} ft`
              : "Release: Surface 4 ft";

        ctx.font = "600 10px system-ui, -apple-system, sans-serif";
        const textW = ctx.measureText(levelLabel).width;
        const padX = 5;
        const boxW = textW + padX * 2;
        const boxH = 16;
        const placeLeft = sx + 10 + boxW > proj.padL + proj.plotW - 4;
        const bx = placeLeft ? Math.max(proj.padL + 4, sx - 10 - boxW) : sx + 10;
        const by = Math.max(proj.padT + 4, Math.min(proj.padT + proj.plotH - boxH - 4, sy - boxH / 2));

        ctx.fillStyle = "rgba(255, 255, 255, 0.92)";
        ctx.strokeStyle = `rgba(${cr}, ${cg}, ${cb}, 0.65)`;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.rect(bx, by, boxW, boxH);
        ctx.fill();
        ctx.stroke();

        ctx.fillStyle = "#1d2320";
        ctx.textBaseline = "middle";
        ctx.textAlign = "left";
        ctx.fillText(levelLabel, bx + padX, by + boxH / 2 + 0.5);
      }
    }

    ctx.restore();
  }

  function needsAnimation() {
    if (!state.initialized || !state.isActive || document.hidden || !state.flowField) {
      return false;
    }
    const fs = store.getState();
    return Boolean(fs.streamlinesEnabled || (fs.plumeEnabled && fs.playing));
  }

  function stopAnimationLoop() {
    if (state.rafId !== null) {
      cancelAnimationFrame(state.rafId);
      state.rafId = null;
    }
    state.lastFrameMs = 0;
  }

  function updateAnimationLoop() {
    if (needsAnimation()) {
      if (state.rafId === null) {
        state.lastFrameMs = performance.now();
        state.rafId = requestAnimationFrame(onAnimationFrame);
      }
    } else {
      stopAnimationLoop();
      drawFlowCanvas();
    }
  }

  function onAnimationFrame(nowMs) {
    state.rafId = null;
    if (!needsAnimation()) {
      drawFlowCanvas();
      return;
    }
    const dtSec = Math.min(0.05, Math.max(0.001, (nowMs - (state.lastFrameMs || nowMs)) / 1000));
    state.lastFrameMs = nowMs;

    const fs = store.getState();
    if (fs.streamlinesEnabled) {
      stepFlowParticles(dtSec);
    }

    drawFlowCanvas();
    if (needsAnimation()) {
      state.rafId = requestAnimationFrame(onAnimationFrame);
    }
  }

  function handleFlowStoreChange(next, prev, changedKeys) {
    if (!state.initialized) return;
    if (!state.isActive) {
      stopAnimationLoop();
      return;
    }
    syncFlowUiFromStore();

    const anyActive = Boolean(next.streamlinesEnabled || next.plumeEnabled);
    if (!anyActive) {
      setDropMode(false);
      state.impactedWellMap.clear();
      state.corridorImpactedCount = 0;
      state.corridorEarliestDay = null;
      state.totalImpactedCount = 0;
      state.outsideCorridorPct = 0;
      syncImpactedWellHighlights();
      renderPlumeMetrics();
      updateMinimapPlumeSource();
      stopAnimationLoop();
      drawFlowCanvas();
      return;
    }

    if (!state.flowField) {
      ensureFlowDataLoaded();
      return;
    }

    if (next.streamlinesEnabled && !state.transectFlow) {
      refreshTransectFlow();
    }

    const plumeRelevant = changedKeys.some((k) =>
      ["plumeEnabled", "lon", "lat", "releaseLevel", "customDepthFt", "contaminantId", "timeDays"].includes(k)
    );
    if (plumeRelevant || changedKeys.includes("streamlinesEnabled")) {
      refreshPlumeAndImpacts();
    }

    resizeFlowCanvas();
    drawFlowCanvas();
    updateAnimationLoop();
  }

  function onVisibilityChange() {
    if (document.hidden) {
      stopAnimationLoop();
    } else if (state.isActive) {
      updateAnimationLoop();
    }
  }

  function onKeyDown(e) {
    if (e.key === "Escape" && state.dropMode) {
      setDropMode(false);
    }
  }

  function renderSvgChart() {
    const t = state.activeTransect;
    if (!t || !els.svgWrap) return;

    const distArr = t.profile.dist_mi || [];
    const groundArr = t.profile.ground_ft || [];
    const wtArr = t.profile.wt_ft || [];
    const totalMi = Math.max(0.05, Number(t.length_mi) || (distArr.length ? distArr[distArr.length - 1] : 1));

    const validGround = groundArr.filter((v) => v !== null && v !== undefined);
    const validWt = wtArr.filter((v) => v !== null && v !== undefined);
    const gMin = validGround.length ? Math.min(...validGround) : 6000;
    const gMax = validGround.length ? Math.max(...validGround) : 7000;

    // Robust well bottom floor (2nd percentile so one 1,500 ft outlier doesn't squash 98% of wells)
    const botElevs = state.visibleWells
      .map((w) => w.bottom_elev_ft)
      .filter((v) => v !== null && v !== undefined)
      .sort((a, b) => a - b);
    const p2Bot = botElevs.length ? botElevs[Math.max(0, Math.floor(botElevs.length * 0.02))] : gMin - 150;
    const wtMin = validWt.length ? Math.min(...validWt) : gMin;

    const dataZMin = Math.floor((Math.min(gMin - 140, wtMin - 100, p2Bot - 55)) / 50) * 50;
    const dataZMax = Math.ceil((gMax + 90) / 50) * 50;
    const dataSpanFt = Math.max(250, dataZMax - dataZMin);

    // SVG layout dimensions
    const svgW = 1040;
    const padL = 70;
    const padR = 54;
    const padT = 56;
    const padB = 46;
    const plotW = svgW - padL - padR;

    // True physical vertical exaggeration: pxPerFt = (plotW / (totalMi * 5280)) * VE
    const totalFt = totalMi * FEET_PER_MILE;
    const pxPerFtTarget = (plotW / totalFt) * state.ve;
    const neededH = dataSpanFt * pxPerFtTarget;

    let plotH;
    let yMin = dataZMin;
    let yMax = dataZMax;
    let clippedTop = false;

    if (neededH < 290) {
      // Expand vertical elevation window around data so exact VE holds cleanly
      plotH = 290;
      const windowSpanFt = plotH / pxPerFtTarget;
      const midZ = (dataZMin + dataZMax) / 2;
      yMin = Math.floor((midZ - windowSpanFt / 2) / 50) * 50;
      yMax = yMin + windowSpanFt;
      if (yMin > dataZMin) {
        yMin = dataZMin;
        yMax = yMin + windowSpanFt;
      }
    } else if (neededH <= 560) {
      plotH = Math.round(neededH);
    } else {
      // At high VE (e.g. 20x on steep mountain transect), keep crisp 560px plot focused on valley floor & wells
      plotH = 560;
      const windowSpanFt = plotH / pxPerFtTarget;
      yMin = dataZMin;
      yMax = yMin + windowSpanFt;
      if (yMax < gMax) {
        clippedTop = true;
      }
    }

    const svgH = padT + plotH + padB;
    const xOf = (mi) => padL + (mi / totalMi) * plotW;
    const yOf = (ft) => padT + ((yMax - ft) / (yMax - yMin)) * plotH;
    const clampY = (py) => Math.max(padT, Math.min(padT + plotH, py));

    // Effective vertical exaggeration displayed
    const effectiveVe = ((plotH / (yMax - yMin)) / (plotW / totalFt));

    const groundAtMi = (mi) => sampleProfileAtDistMi(t, mi)?.groundFt ?? gMin;
    const wtAtMi = (mi) => sampleProfileAtDistMi(t, mi)?.wtFt ?? null;

    state.chartProj = {
      width: svgW,
      height: svgH,
      padL,
      padR,
      padT,
      padB,
      plotW,
      plotH,
      xMin: 0,
      xMax: totalMi,
      yMin,
      yMax,
      xOf,
      yOf,
      groundAtMi,
      wtAtMi,
    };

    // Build ground profile path & subsurface background polygon
    const groundPts = [];
    for (let i = 0; i < distArr.length; i++) {
      if (groundArr[i] === null || groundArr[i] === undefined) continue;
      groundPts.push([xOf(distArr[i]), yOf(groundArr[i])]);
    }
    const groundLineD = groundPts
      .map((p, i) => `${i === 0 ? "M" : "L"}${p[0].toFixed(1)},${p[1].toFixed(1)}`)
      .join(" ");

    const subsurfacePolyD = groundPts.length
      ? `${groundLineD} L${groundPts[groundPts.length - 1][0].toFixed(1)},${(padT + plotH).toFixed(1)} L${groundPts[0][0].toFixed(1)},${(padT + plotH).toFixed(1)} Z`
      : "";

    // Build surface geology ribbon directly beneath ground profile (height 18px)
    const ribbonDepthPx = 18;
    const geolSegments = t.geol_segments || [];
    const ribbonPaths = [];
    const contactLines = [];
    const ribbonLabels = [];

    for (let sIdx = 0; sIdx < geolSegments.length; sIdx++) {
      const seg = geolSegments[sIdx];
      const s0 = Math.max(0, Number(seg.start_mi));
      const s1 = Math.min(totalMi, Number(seg.end_mi));
      if (s1 <= s0) continue;

      const ptsTop = [];
      ptsTop.push([xOf(s0), yOf(groundAtMi(s0))]);
      for (let i = 0; i < distArr.length; i++) {
        if (distArr[i] > s0 && distArr[i] < s1 && groundArr[i] != null) {
          ptsTop.push([xOf(distArr[i]), yOf(groundArr[i])]);
        }
      }
      ptsTop.push([xOf(s1), yOf(groundAtMi(s1))]);

      const topStr = ptsTop
        .map((p, i) => `${i === 0 ? "M" : "L"}${p[0].toFixed(1)},${p[1].toFixed(1)}`)
        .join(" ");
      const botStr = ptsTop
        .slice()
        .reverse()
        .map((p) => `L${p[0].toFixed(1)},${(p[1] + ribbonDepthPx).toFixed(1)}`)
        .join(" ");
      const color = seg.color_hex || "#c8beaa";

      ribbonPaths.push(
        `<path d="${topStr} ${botStr} Z" fill="${esc(color)}" fill-opacity="0.82" stroke="none"><title>${esc(seg.symbol || "")} — ${esc(seg.name || "")} (${fmtNum(s0, 2)}–${fmtNum(s1, 2)} mi)</title></path>`
      );

      if (sIdx > 0) {
        const cx = xOf(s0);
        const cy = yOf(groundAtMi(s0));
        contactLines.push(
          `<line x1="${cx.toFixed(1)}" y1="${cy.toFixed(1)}" x2="${cx.toFixed(1)}" y2="${(cy + ribbonDepthPx + 14).toFixed(1)}" stroke="#434a46" stroke-opacity="0.32" stroke-width="0.7" />`
        );
      }

      const segPxW = xOf(s1) - xOf(s0);
      if (segPxW >= 26 && seg.symbol) {
        const midMi = (s0 + s1) / 2;
        const lx = xOf(midMi);
        const ly = yOf(groundAtMi(midMi)) + 12.5;
        if (ly > padT + 10 && ly < padT + plotH - 8) {
          ribbonLabels.push(
            `<text x="${lx.toFixed(1)}" y="${ly.toFixed(1)}" text-anchor="middle" class="cs-geol-code">${esc(seg.symbol)}</text>`
          );
        }
      }
    }

    // Build masked water table line segments (cleanly breaking wherever wt_ft[i] is null)
    let wtPathsHtml = "";
    if (state.showWaterTable && wtArr.length) {
      const segs = [];
      let cur = [];
      for (let i = 0; i < distArr.length; i++) {
        const v = wtArr[i];
        if (v !== null && v !== undefined && Number.isFinite(Number(v))) {
          cur.push([xOf(distArr[i]), yOf(Number(v))]);
        } else if (cur.length) {
          if (cur.length >= 2) segs.push(cur);
          cur = [];
        }
      }
      if (cur.length >= 2) segs.push(cur);

      wtPathsHtml = segs
        .map((pts) => {
          const d = pts
            .map((p, i) => `${i === 0 ? "M" : "L"}${p[0].toFixed(1)},${p[1].toFixed(1)}`)
            .join(" ");
          return `<path d="${d}" fill="none" stroke="#ffffff" stroke-width="3.6" stroke-opacity="0.75" />
                  <path d="${d}" fill="none" stroke="#2c5d7c" stroke-width="2" stroke-dasharray="6 3" />`;
        })
        .join("");
    }

    // Horizontal elevation grid & ticks
    const yStep = niceStep(yMax - yMin, 6);
    const firstTick = Math.ceil(yMin / yStep) * yStep;
    let yGridHtml = "";
    for (let z = firstTick; z <= yMax + 0.01; z += yStep) {
      const py = yOf(z);
      if (py < padT - 1 || py > padT + plotH + 1) continue;
      yGridHtml += `
        <line x1="${padL}" y1="${py.toFixed(1)}" x2="${padL + plotW}" y2="${py.toFixed(1)}" stroke="#d8d5cd" stroke-width="0.7" />
        <text x="${padL - 8}" y="${(py + 3.5).toFixed(1)}" text-anchor="end" class="cs-axis-tick">${Math.round(z).toLocaleString("en-US")}'</text>
      `;
    }

    // Vertical distance grid & ticks (Miles)
    const xStep = niceStep(totalMi, 7);
    let xGridHtml = "";
    for (let m = 0; m <= totalMi + 1e-6; m += xStep) {
      const px = xOf(m);
      xGridHtml += `
        <line x1="${px.toFixed(1)}" y1="${padT}" x2="${px.toFixed(1)}" y2="${padT + plotH}" stroke="#e4e1d8" stroke-width="0.6" />
        <line x1="${px.toFixed(1)}" y1="${padT + plotH}" x2="${px.toFixed(1)}" y2="${padT + plotH + 5}" stroke="#8e8a80" stroke-width="1" />
        <text x="${px.toFixed(1)}" y="${padT + plotH + 18}" text-anchor="middle" class="cs-axis-tick">${fmtNum(m, xStep < 1 ? 1 : 0)}</text>
      `;
    }

    // Reference datum hairlines (Wilson 6,151 ft & Snake River @ Wilson Bridge 6,161 ft)
    let datumsHtml = "";
    if (state.showDatums) {
      const datums = [
        { elev: WILSON_DATUM_FT, label: "Wilson 6,151'", color: "#9e6b24", dy: 11 },
        { elev: SNAKE_BRIDGE_DATUM_FT, label: "Snake R. 6,161'", color: "#2c5d7c", dy: -4 },
      ];
      for (const dm of datums) {
        if (dm.elev < yMin || dm.elev > yMax) continue;
        const py = yOf(dm.elev);
        datumsHtml += `
          <line x1="${padL}" y1="${py.toFixed(1)}" x2="${padL + plotW}" y2="${py.toFixed(1)}" stroke="${dm.color}" stroke-width="1" stroke-dasharray="2 3" stroke-opacity="0.82" />
          <text x="${padL + plotW - 4}" y="${(py + dm.dy).toFixed(1)}" text-anchor="end" class="cs-datum-label" fill="${dm.color}">${esc(dm.label)}</text>
        `;
      }
    }

    // Fault crossings (amber vertical dashed lines with staggered labels)
    let faultsHtml = "";
    const faults = (t.fault_crossings || []).slice().sort((a, b) => a.dist_mi - b.dist_mi);
    let lastFaultLabelX = -1e9;
    let faultRow = 0;
    for (const f of faults) {
      const fx = xOf(f.dist_mi);
      const fyGround = yOf(groundAtMi(f.dist_mi));
      const fyTop = Math.max(padT + 2, fyGround - 12);
      const fyBot = Math.min(padT + plotH, Math.max(fyGround + 65, padT + plotH - 12));
      if (fx - lastFaultLabelX < 88) {
        faultRow = (faultRow + 1) % 2;
      } else {
        faultRow = 0;
      }
      lastFaultLabelX = fx;
      const labelY = padT + 14 + faultRow * 12;
      const shortFault = String(f.name || "Fault").replace(/ Fault$/i, " F.");
      const nearRight = fx > padL + plotW - 125;
      const faultLabelX = nearRight ? Math.min(padL + plotW - 4, fx - 4) : Math.max(padL + 4, fx + 3);
      const faultAnchor = nearRight ? "end" : "start";
      faultsHtml += `
        <g class="cs-fault-marker">
          <line x1="${fx.toFixed(1)}" y1="${fyTop.toFixed(1)}" x2="${fx.toFixed(1)}" y2="${fyBot.toFixed(1)}" stroke="#9e6b24" stroke-width="1.2" stroke-dasharray="4 3" stroke-opacity="0.85" />
          <text x="${faultLabelX.toFixed(1)}" y="${labelY.toFixed(1)}" text-anchor="${faultAnchor}" class="cs-fault-label"><title>${esc(f.name || "Fault")} (${esc(f.slip_sense || "")})</title>${esc(shortFault)}</text>
        </g>
      `;
    }

    // Landmark callouts in top margin (with collision staggering)
    let landmarksHtml = "";
    const landmarks = (t.landmarks || []).slice().sort((a, b) => a.dist_mi - b.dist_mi);
    let lastLmX = -1e9;
    let lmRow = 0;
    for (const lm of landmarks) {
      const lx = xOf(lm.dist_mi);
      const gElev = groundAtMi(lm.dist_mi);
      const ly = clampY(yOf(gElev));
      if (lx - lastLmX < 115) {
        lmRow = (lmRow + 1) % 2;
      } else {
        lmRow = 0;
      }
      lastLmX = lx;
      const textY = padT - 12 - lmRow * 14;
      const anchor = lx < padL + 55 ? "start" : lx > padL + plotW - 55 ? "end" : "middle";
      const shortLm = String(lm.label || lm.id || "");
      landmarksHtml += `
        <g class="cs-landmark">
          <line x1="${lx.toFixed(1)}" y1="${(textY + 3).toFixed(1)}" x2="${lx.toFixed(1)}" y2="${ly.toFixed(1)}" stroke="#5a625e" stroke-width="0.8" stroke-dasharray="1.5 2" />
          <circle cx="${lx.toFixed(1)}" cy="${ly.toFixed(1)}" r="2.4" fill="#1d2320" />
          <text x="${lx.toFixed(1)}" y="${textY.toFixed(1)}" text-anchor="${anchor}" class="cs-landmark-label">${esc(shortLm)}</text>
        </g>
      `;
    }

    // Projected wellbores
    const wellsHtmlParts = [];
    // Sort so selected well renders last (on top)
    const sortedWells = state.visibleWells.slice().sort((a, b) => {
      if (a.id === state.selectedWellId) return 1;
      if (b.id === state.selectedWellId) return -1;
      return Math.abs(b.offset_m || 0) - Math.abs(a.offset_m || 0);
    });

    const fsNow = store.getState();
    const renderedImpactedIds = [];
    for (const w of sortedWells) {
      if (w.ground_elev_ft == null) continue;
      const wx = xOf(w.dist_mi);
      const yGround = yOf(w.ground_elev_ft);
      const hasBot = w.bottom_elev_ft != null;
      const hasWat = w.water_elev_ft != null;
      const yBotRaw = hasBot ? yOf(w.bottom_elev_ft) : hasWat ? yOf(w.water_elev_ft) : yGround + 4;
      const yWatRaw = hasWat ? yOf(w.water_elev_ft) : null;
      const clippedBot = yBotRaw > padT + plotH;
      const yTopC = clampY(yGround);
      const yBotC = clampY(yBotRaw);
      const isSelected = w.id === state.selectedWellId;
      const isImpacted = Boolean(fsNow.plumeEnabled && state.impactedWellMap.has(w.id));
      if (isImpacted) renderedImpactedIds.push(w.id);

      if (yGround > padT + plotH + 10 && yBotRaw > padT + plotH + 10) continue;
      if (yGround < padT - 10 && yBotRaw < padT - 10) continue;

      let inner = "";
      // Subtle terracotta halo for wells intercepted by the simulated plume
      inner += `<line class="cs-well-impact-halo" x1="${wx.toFixed(1)}" y1="${yTopC.toFixed(1)}" x2="${wx.toFixed(1)}" y2="${yBotC.toFixed(1)}" stroke="#a84a28" stroke-width="6.5" stroke-linecap="round" stroke-opacity="${isImpacted ? "0.34" : "0"}" />`;
      if (isSelected) {
        inner += `<line x1="${wx.toFixed(1)}" y1="${padT}" x2="${wx.toFixed(1)}" y2="${padT + plotH}" stroke="#a84a28" stroke-width="1" stroke-dasharray="2 2" stroke-opacity="0.55" />`;
      }

      if (hasWat && hasBot && w.water_elev_ft > w.bottom_elev_ft) {
        const yWatC = clampY(yWatRaw);
        // Dry upper casing
        inner += `<line x1="${wx.toFixed(1)}" y1="${yTopC.toFixed(1)}" x2="${wx.toFixed(1)}" y2="${yWatC.toFixed(1)}" stroke="${isSelected ? "#a84a28" : "#8d8a82"}" stroke-width="${isSelected ? 2.4 : 1.3}" />`;
        // Saturated water column
        inner += `<line x1="${wx.toFixed(1)}" y1="${yWatC.toFixed(1)}" x2="${wx.toFixed(1)}" y2="${yBotC.toFixed(1)}" stroke="${isSelected ? "#a84a28" : "#2c5d7c"}" stroke-width="${isSelected ? 2.8 : 1.7}" />`;
      } else {
        inner += `<line x1="${wx.toFixed(1)}" y1="${yTopC.toFixed(1)}" x2="${wx.toFixed(1)}" y2="${yBotC.toFixed(1)}" stroke="${isSelected ? "#a84a28" : "#8d8a82"}" stroke-width="${isSelected ? 2.4 : 1.3}" />`;
      }

      // Water-bearing zone highlight
      if (state.showWellDetails && w.zone_top_elev_ft != null && w.zone_bot_elev_ft != null) {
        const yZt = clampY(yOf(w.zone_top_elev_ft));
        const yZb = clampY(yOf(w.zone_bot_elev_ft));
        if (Math.abs(yZb - yZt) >= 1) {
          inner += `<line x1="${wx.toFixed(1)}" y1="${yZt.toFixed(1)}" x2="${wx.toFixed(1)}" y2="${yZb.toFixed(1)}" stroke="#c47a2c" stroke-width="${isSelected ? 4.2 : 3}" stroke-linecap="round" stroke-opacity="0.9" />`;
          inner += `<line x1="${wx.toFixed(1)}" y1="${yZt.toFixed(1)}" x2="${wx.toFixed(1)}" y2="${yZb.toFixed(1)}" stroke="#1b4965" stroke-width="${isSelected ? 2.0 : 1.4}" stroke-linecap="round" />`;
        }
      }

      // Static water level inverted triangle tick
      if (hasWat && yWatRaw >= padT && yWatRaw <= padT + plotH) {
        const wy = yWatRaw;
        if (state.showWellDetails || isSelected) {
          inner += `<polygon points="${(wx - 2.6).toFixed(1)},${(wy - 3.2).toFixed(1)} ${(wx + 2.6).toFixed(1)},${(wy - 3.2).toFixed(1)} ${wx.toFixed(1)},${(wy + 0.8).toFixed(1)}" fill="${isSelected ? "#a84a28" : "#2c5d7c"}" />`;
        }
      }

      // Pump depth terracotta horizontal tick
      if (state.showWellDetails && w.pump_elev_ft != null) {
        const yPump = yOf(w.pump_elev_ft);
        if (yPump >= padT && yPump <= padT + plotH) {
          inner += `<line x1="${(wx - 3.5).toFixed(1)}" y1="${yPump.toFixed(1)}" x2="${(wx + 3.5).toFixed(1)}" y2="${yPump.toFixed(1)}" stroke="#a84a28" stroke-width="${isSelected ? 2.2 : 1.5}" />`;
        }
      }

      // Wellhead cap dot
      inner += `<circle cx="${wx.toFixed(1)}" cy="${yTopC.toFixed(1)}" r="${isSelected ? 3.5 : 1.6}" fill="${isSelected ? "#a84a28" : "#434a46"}" />`;

      // Downward chevron if deeper than chart bottom
      if (clippedBot) {
        inner += `<polygon points="${(wx - 2.5).toFixed(1)},${(padT + plotH - 4).toFixed(1)} ${(wx + 2.5).toFixed(1)},${(padT + plotH - 4).toFixed(1)} ${wx.toFixed(1)},${(padT + plotH).toFixed(1)}" fill="#2c5d7c" />`;
      }

      // Invisible generous hit target
      inner += `<line class="cs-well-hit" x1="${wx.toFixed(1)}" y1="${Math.max(padT, yTopC - 4).toFixed(1)}" x2="${wx.toFixed(1)}" y2="${Math.min(padT + plotH, Math.max(yBotC + 4, yTopC + 10)).toFixed(1)}" stroke="transparent" stroke-width="8" />`;

      wellsHtmlParts.push(
        `<g class="cs-well cs-well-hit${isSelected ? " is-selected" : ""}${isImpacted ? " cs-well-impacted" : ""}" data-well-id="${esc(w.id)}">${inner}</g>`
      );
    }
    state.impactedWellsKey = renderedImpactedIds.sort().join(",");

    const clipNote = clippedTop
      ? `<text x="${padL + 6}" y="${padT + 14}" class="cs-clip-note">Peaks up to ${Math.round(gMax).toLocaleString("en-US")}' extend above 20× valley focus</text>`
      : "";

    const svgHtml = `
      <svg id="cs-svg" class="cs-svg" viewBox="0 0 ${svgW} ${svgH}" role="img" aria-label="Geological and hydrological valley cross-section">
        <defs>
          <clipPath id="cs-plot-clip">
            <rect x="${padL}" y="${padT}" width="${plotW}" height="${plotH}" />
          </clipPath>
        </defs>

        <!-- Plot frame background -->
        <rect x="${padL}" y="${padT}" width="${plotW}" height="${plotH}" fill="#ffffff" stroke="#d8d5cd" stroke-width="1" />

        <!-- Gridlines & axes -->
        ${yGridHtml}
        ${xGridHtml}

        <!-- Clipped geological & hydrogeological profile -->
        <g clip-path="url(#cs-plot-clip)">
          ${subsurfacePolyD ? `<path d="${subsurfacePolyD}" fill="#f1efe8" />` : ""}
          ${ribbonPaths.join("")}
          ${contactLines.join("")}
          ${ribbonLabels.join("")}
          ${datumsHtml}
          ${faultsHtml}
          ${wtPathsHtml}
          ${groundLineD ? `<path d="${groundLineD}" fill="none" stroke="#1d2320" stroke-width="1.8" stroke-linejoin="round" />` : ""}
          <g id="cs-wells-layer">${wellsHtmlParts.join("")}</g>
          ${clipNote}
        </g>

        <!-- Landmark callouts in top margin -->
        ${landmarksHtml}

        <!-- Endpoint A & B labels -->
        <text x="${padL}" y="${padT - 34}" text-anchor="start" class="cs-ab-label">A (${esc(t.direction.split("→")[0]?.trim() || "Start")})</text>
        <text x="${padL + plotW}" y="${padT - 34}" text-anchor="end" class="cs-ab-label">B (${esc(t.direction.split("→")[1]?.trim() || "End")})</text>

        <!-- V:H exaggeration badge -->
        <text x="${padL + plotW - 4}" y="${padT + plotH - 6}" text-anchor="end" class="cs-ve-badge">V:H = ${fmtNum(effectiveVe, 1)}×</text>

        <!-- Axis titles -->
        <text x="16" y="${(padT + plotH / 2).toFixed(1)}" transform="rotate(-90 16 ${(padT + plotH / 2).toFixed(1)})" text-anchor="middle" class="cs-axis-title">Elevation (ft NAVD88)</text>
        <text x="${(padL + plotW / 2).toFixed(1)}" y="${svgH - 8}" text-anchor="middle" class="cs-axis-title">Distance along transect (miles)</text>
      </svg>
    `;

    if (els.svgStage) {
      const oldSvg = els.svgStage.querySelector("#cs-svg");
      if (oldSvg) oldSvg.remove();
      if (els.flowCanvas && els.flowCanvas.parentNode === els.svgStage) {
        els.flowCanvas.insertAdjacentHTML("beforebegin", svgHtml);
      } else {
        els.svgStage.insertAdjacentHTML("afterbegin", svgHtml);
      }
    } else {
      els.svgWrap.innerHTML = svgHtml;
    }
    hideHoverTip();

    const wellsLayer = els.svgWrap.querySelector("#cs-wells-layer");
    if (wellsLayer) {
      wellsLayer.addEventListener("mousemove", (e) => {
        const g = e.target.closest("g.cs-well");
        if (!g) {
          hideHoverTip();
          state.hoveredWellId = null;
          return;
        }
        const wid = g.getAttribute("data-well-id");
        const well = state.wellsById.get(wid);
        if (!well) return;
        if (wid !== state.hoveredWellId) {
          state.hoveredWellId = wid;
          if (els.hoverTip) {
            els.hoverTip.innerHTML = buildWellTooltipHtml(well, { includeOffset: true });
            els.hoverTip.classList.remove("is-hidden");
          }
          if (!state.selectedWellId) {
            renderWellDetail(well, false);
          }
        }
        positionFloatingTip(els.hoverTip, els.svgWrap, e.clientX, e.clientY);
      });

      wellsLayer.addEventListener("mouseleave", () => {
        hideHoverTip();
        state.hoveredWellId = null;
        if (!state.selectedWellId) {
          renderWellDetail(null, false);
        }
      });

      wellsLayer.addEventListener("click", (e) => {
        if (state.dropMode) return;
        const g = e.target.closest("g.cs-well");
        if (!g) return;
        const wid = g.getAttribute("data-well-id");
        const well = state.wellsById.get(wid);
        if (!well) return;
        state.selectedWellId = state.selectedWellId === wid ? null : wid;
        renderSvgChart();
        updateMinimapSelection();
        if (state.selectedWellId) {
          renderWellDetail(well, true);
        } else {
          renderWellDetail(null, false);
        }
      });
    }

    state.canvasMetrics = null;
    if (resizeFlowCanvas()) {
      drawFlowCanvas();
    } else {
      requestAnimationFrame(() => {
        if (resizeFlowCanvas()) drawFlowCanvas();
      });
    }
  }

  function renderGeolLegend() {
    const t = state.activeTransect;
    if (!els.geolLegend || !t) return;
    const segs = t.geol_segments || [];
    if (!segs.length) {
      els.geolLegend.innerHTML = "";
      return;
    }

    const bySym = new Map();
    for (const seg of segs) {
      const sym = seg.symbol || "?";
      const len = Math.max(0, Number(seg.end_mi) - Number(seg.start_mi));
      if (!bySym.has(sym)) {
        bySym.set(sym, {
          symbol: sym,
          name: seg.name || state.geolBySymbol.get(sym)?.name || sym,
          color_hex: seg.color_hex || "#c8beaa",
          length_mi: 0,
        });
      }
      bySym.get(sym).length_mi += len;
    }

    const items = Array.from(bySym.values())
      .sort((a, b) => b.length_mi - a.length_mi)
      .slice(0, 12);

    els.geolLegend.innerHTML = `
      <div class="cs-geol-legend-title">Surface Rock Units Along Transect</div>
      <div class="cs-geol-pills">
        ${items
          .map(
            (u) => `<span class="cs-geol-pill" title="${esc(u.symbol)}: ${esc(u.name)} (${fmtNum(u.length_mi, 2)} mi)">
              <span class="cs-geol-swatch" style="background:${esc(u.color_hex)}"></span>
              <span class="mono cs-geol-sym">${esc(u.symbol)}</span>
              <span class="cs-geol-name">${esc(u.name)}</span>
              <span class="num cs-geol-len">${fmtNum(u.length_mi, 1)} mi</span>
            </span>`
          )
          .join("")}
      </div>
    `;
  }

  function renderWellDetail(w, locked) {
    if (!els.wellDetail) return;
    if (!w) {
      els.wellDetail.innerHTML = `
        <p class="micro-note" style="margin:0;">
          Hover or click any projected wellbore on the profile (or mini-map) to inspect WR#, ground &amp; bottom elevation (NAVD88 ft), static water level vs. Wilson (6,151 ft), pump depth, water-bearing zone, yield, and rock unit.
        </p>
      `;
      return;
    }

    const deltaWilson = w.water_elev_ft != null ? w.water_elev_ft - WILSON_DATUM_FT : null;
    const groundDeltaWilson = w.ground_elev_ft != null ? w.ground_elev_ft - WILSON_DATUM_FT : null;
    const unitInfo = w.geol_symbol ? state.geolBySymbol.get(w.geol_symbol) : null;
    const rockLabel = w.geol_symbol
      ? `${w.geol_symbol}${unitInfo?.name ? ` — ${unitInfo.name}` : ""}`
      : "—";

    const zoneDepthStr =
      w.zone_top_elev_ft != null && w.zone_bot_elev_ft != null && w.ground_elev_ft != null
        ? `${fmtNum(w.ground_elev_ft - w.zone_top_elev_ft, 0)}–${fmtNum(w.ground_elev_ft - w.zone_bot_elev_ft, 0)} ft bls (${fmtNum(w.zone_top_elev_ft, 0)}–${fmtNum(w.zone_bot_elev_ft, 0)}' ASL)`
        : "Not reported";

    const pumpStr =
      w.pump_elev_ft != null && w.ground_elev_ft != null
        ? `${fmtNum(w.ground_elev_ft - w.pump_elev_ft, 0)} ft bls (${fmtElev(w.pump_elev_ft)})`
        : "Not reported";

    const srcBadge = w.src === "usgs" ? "USGS GW Site" : "WSEO Permit";
    const addr = wellAddressOf(w);
    const fsDetail = store.getState();
    const detailImpact = fsDetail.plumeEnabled ? state.impactedWellMap.get(w.id) : null;

    els.wellDetail.innerHTML = `
      <div class="cs-wd-head">
        <div class="cs-wd-title-wrap">
          <span class="cs-wd-badge">${esc(srcBadge)}</span>
          ${
            detailImpact
              ? `<span class="cs-wd-badge" style="background:rgba(168,74,40,0.14);color:#a84a28;">⚠ Plume path (~${Math.max(1, Math.round(detailImpact.firstArrivalDay))}d)</span>`
              : ""
          }
          ${addr ? `<strong class="cs-wd-address">${esc(addr)}</strong>` : ""}
          <strong class="mono cs-wd-id${addr ? " is-sub" : ""}">${esc(w.id)}</strong>
          ${w.uses ? `<span class="cs-wd-uses">${esc(w.uses)}</span>` : ""}
          <span class="cs-wd-offset num">${fmtNum(w.dist_mi, 2)} mi along transect · ${fmtNum(Math.abs(w.offset_m || 0), 0)} m off-line</span>
        </div>
        ${
          locked
            ? `<button type="button" id="cs-clear-well" class="btn-text">Clear selection</button>`
            : `<span class="micro-note" style="margin:0;">Click wellbore to pin</span>`
        }
      </div>

      <div class="cs-wd-grid num">
        <div class="cs-wd-cell">
          <div class="cs-wd-k">Ground Elev (ASL)</div>
          <div class="cs-wd-v">${fmtElev(w.ground_elev_ft, 1)} <span class="cs-wd-sub">(${fmtSignedFt(groundDeltaWilson)} vs Wilson)</span></div>
        </div>
        <div class="cs-wd-cell">
          <div class="cs-wd-k">Total Depth / Bottom</div>
          <div class="cs-wd-v">${fmtDepth(w.total_depth_ft)} <span class="cs-wd-sub">(${fmtElev(w.bottom_elev_ft, 1)} ASL)</span></div>
        </div>
        <div class="cs-wd-cell">
          <div class="cs-wd-k">Static Water Level / Elev</div>
          <div class="cs-wd-v">
            ${w.static_water_level_ft != null ? `${fmtNum(w.static_water_level_ft, 1)} ft bls` : "—"}
            ${w.water_elev_ft != null ? `<span class="cs-wd-sub">· ${fmtElev(w.water_elev_ft, 1)} (${fmtSignedFt(deltaWilson)} vs Wilson)</span>` : ""}
          </div>
        </div>
        <div class="cs-wd-cell">
          <div class="cs-wd-k">Pump Depth</div>
          <div class="cs-wd-v">${esc(pumpStr)}</div>
        </div>
        <div class="cs-wd-cell">
          <div class="cs-wd-k">Water-Bearing Zone</div>
          <div class="cs-wd-v">${esc(zoneDepthStr)}</div>
        </div>
        <div class="cs-wd-cell">
          <div class="cs-wd-k">Yield / Rock Unit</div>
          <div class="cs-wd-v">
            ${w.yield_gpm != null ? `${fmtNum(w.yield_gpm, 1)} gpm` : "—"}
            <span class="cs-wd-sub">· ${esc(rockLabel)} (${esc(formatAquiferClass(w.aquifer_class))})</span>
          </div>
        </div>
      </div>
    `;

    const clearBtn = els.wellDetail.querySelector("#cs-clear-well");
    if (clearBtn) {
      clearBtn.addEventListener("click", () => {
        state.selectedWellId = null;
        renderSvgChart();
        updateMinimapSelection();
        renderWellDetail(null, false);
      });
    }
  }

  function renderComparisonTable() {
    if (!els.comparisonWrap) return;
    const summary = state.wells3dData?.summary;
    const stats = state.wells3dData?.wt_model_stats || state.presetsData?.wt_model_stats;

    if (!summary || !summary.by_area) {
      els.comparisonWrap.innerHTML = `<p class="micro-note">Valley elevation comparison table unavailable.</p>`;
      return;
    }

    const rowsHtml = AREA_TABLE_ORDER.filter((k) => summary.by_area[k])
      .map((k) => {
        const a = summary.by_area[k];
        const isWilson = k === "wilson_fall_creek";
        return `<tr class="${isWilson ? "is-highlight-row" : ""}">
          <td><strong>${esc(a.label || k)}</strong></td>
          <td class="num">${Number(a.count || 0).toLocaleString("en-US")}</td>
          <td class="num">${fmtElev(a.median_ground_elev_ft, 0)}</td>
          <td class="num">${a.median_depth_ft != null ? `${fmtNum(a.median_depth_ft, 0)} ft` : "—"}</td>
          <td class="num">${a.median_swl_ft != null ? `${fmtNum(a.median_swl_ft, 1)} ft` : "—"}</td>
          <td class="num">${fmtElev(a.median_unconfined_wt_ft ?? a.median_water_elev_ft, 0)}</td>
          <td class="num cs-delta-cell">${fmtSignedFt(a.unconfined_wt_vs_wilson_ft ?? a.water_vs_wilson_ft)}</td>
        </tr>`;
      })
      .join("");

    const ov = summary.overall;
    const footerRow = ov
      ? `<tr class="cs-total-row">
          <td><strong>${esc(ov.label || "All Jackson Hole Study Area")}</strong></td>
          <td class="num"><strong>${Number(ov.count || 0).toLocaleString("en-US")}</strong></td>
          <td class="num"><strong>${fmtElev(ov.median_ground_elev_ft, 0)}</strong></td>
          <td class="num"><strong>${ov.median_depth_ft != null ? `${fmtNum(ov.median_depth_ft, 0)} ft` : "—"}</strong></td>
          <td class="num"><strong>${ov.median_swl_ft != null ? `${fmtNum(ov.median_swl_ft, 1)} ft` : "—"}</strong></td>
          <td class="num"><strong>${fmtElev(ov.median_unconfined_wt_ft ?? ov.median_water_elev_ft, 0)}</strong></td>
          <td class="num"><strong>${fmtSignedFt(ov.unconfined_wt_vs_wilson_ft ?? ov.water_vs_wilson_ft)}</strong></td>
        </tr>`
      : "";

    const methodHtml = stats
      ? `<p class="cs-method-note num">
          <strong>Water-table surface &amp; uncertainty:</strong>
          Thin-Plate-Spline RBF fitted to ${Number(stats.eligible_wells || 0).toLocaleString("en-US")} unconfined valley wells
          (${Number(stats.eligible_wseo || 0).toLocaleString("en-US")} WSEO + ${Number(stats.eligible_usgs || 0).toLocaleString("en-US")} USGS GW sites;
          ${Number(stats.rejected_mad_outliers || 0)} MAD outliers &amp; ${Number(stats.rejected_isolated_wells || 0)} isolated wells excluded).
          ${stats.cv_folds || 5}-fold cross-validation median error is <strong>${fmtNum(stats.cv_median_ae_ft, 1)} ft</strong>
          (MAE ${fmtNum(stats.cv_mae_ft, 1)} ft, P90 ${fmtNum(stats.cv_p90_ae_ft, 1)} ft).
          The interpolated water table is strictly masked wherever &gt;${fmtNum((stats.max_dist_m || 1600) / 1000, 1)} km from valley wells,
          ground elevation &gt;${Number(stats.max_ground_ft || 7000).toLocaleString("en-US")} ft NAVD88, or predicted depth &gt;${Number(stats.max_depth_to_wt_ft || 300)} ft
          so mountain bedrock never displays an artificial water table.
          Ground elevations are sampled from USGS 3DEP 1/3 arc-second (~10 m) Float32 DEM (NAVD88).
        </p>`
      : "";

    els.comparisonWrap.innerHTML = `
      <div class="cs-comparison-head">
        <h3 class="cs-comparison-title">Valley Sub-Area Groundwater &amp; Elevation Comparison</h3>
        <span class="micro-note num" style="margin:0;">Datum reference: Wilson (Hwy 22) = 6,151 ft NAVD88 · Snake River Bridge = 6,161 ft</span>
      </div>
      <div class="table-wrap">
        <table class="data-table cs-comp-table">
          <thead>
            <tr>
              <th>Valley Sub-Area</th>
              <th class="num">Wells</th>
              <th class="num">Med Ground Elev</th>
              <th class="num">Med Depth</th>
              <th class="num">Med SWL</th>
              <th class="num">Med Water Table Elev</th>
              <th class="num">Δ vs Wilson (6,151 ft)</th>
            </tr>
          </thead>
          <tbody>
            ${rowsHtml}
            ${footerRow}
          </tbody>
        </table>
      </div>
      ${methodHtml}
    `;
  }

  function buildWellsIndexMaps(wells3d) {
    const coords = new Map();
    const addresses = new Map();
    for (const w of unpackWells3dRows(wells3d)) {
      if (w.id == null) continue;
      if (w.lat != null && w.lon != null) coords.set(w.id, [w.lat, w.lon]);
      if (w.address) addresses.set(w.id, w.address);
    }
    return { coords, addresses };
  }

  async function init() {
    if (state.initialized || state.loading) return;
    state.loading = true;
    rootEl.innerHTML = `<p class="micro-note">Loading cross-section profiles and well elevation index…</p>`;
    try {
      const [presetsData, wells3dData] = await Promise.all([
        loadPresets(),
        loadWells3d().catch(() => null),
      ]);
      state.presetsData = presetsData;
      state.wells3dData = wells3dData;
      const idxMaps = buildWellsIndexMaps(wells3dData);
      state.wells3dCoords = idxMaps.coords;
      state.wells3dAddresses = idxMaps.addresses;
      buildPaletteMap(presetsData?.geol_palette || wells3dData?.geol_palette || []);

      renderShell();
      state.initialized = true;

      if (!state.unsubscribeFlow) {
        state.unsubscribeFlow = store.subscribe(handleFlowStoreChange);
      }
      document.addEventListener("visibilitychange", onVisibilityChange);
      document.addEventListener("keydown", onKeyDown);

      const defaultPreset =
        (presetsData?.presets || []).find((p) => p.id === "wilson_teton_pass") ||
        (presetsData?.presets || [])[0];
      if (defaultPreset) {
        selectPreset(defaultPreset.id);
      }
      renderComparisonTable();

      const fsInit = store.getState();
      syncFlowUiFromStore();
      if (fsInit.streamlinesEnabled || fsInit.plumeEnabled) {
        ensureFlowDataLoaded();
      }
    } catch (err) {
      rootEl.innerHTML = `<div class="empty-state"><p>Unable to load valley cross-sections (${esc(err.message)}).</p></div>`;
    } finally {
      state.loading = false;
    }
  }

  function setActive(active) {
    state.isActive = Boolean(active);
    if (!state.isActive) {
      stopAnimationLoop();
      setDropMode(false);
      return;
    }

    if (state.minimap) {
      requestAnimationFrame(() => {
        state.minimap.invalidateSize();
        if (state.activeTransect) {
          const [lon1, lat1] = state.activeTransect.start;
          const [lon2, lat2] = state.activeTransect.end;
          state.minimap.fitBounds(
            [
              [Math.min(lat1, lat2), Math.min(lon1, lon2)],
              [Math.max(lat1, lat2), Math.max(lon1, lon2)],
            ],
            { padding: [20, 20], animate: false, maxZoom: 13 }
          );
        }
      });
    }

    if (state.initialized) {
      syncFlowUiFromStore();
      const fs = store.getState();
      if ((fs.streamlinesEnabled || fs.plumeEnabled) && !state.flowField) {
        ensureFlowDataLoaded();
      } else if (state.flowField) {
        refreshTransectFlow();
        refreshPlumeAndImpacts();
      } else {
        renderPlumeMetrics();
      }
      requestAnimationFrame(() => {
        resizeFlowCanvas();
        drawFlowCanvas();
        updateAnimationLoop();
      });
    }
  }

  function destroy() {
    state.isActive = false;
    stopAnimationLoop();
    if (state.resizeObserver) {
      state.resizeObserver.disconnect();
      state.resizeObserver = null;
    }
    if (state.timelineCtrl) {
      state.timelineCtrl.destroy();
      state.timelineCtrl = null;
    }
    if (state.unsubscribeFlow) {
      state.unsubscribeFlow();
      state.unsubscribeFlow = null;
    }
    if (ownPlaybackClock) {
      ownPlaybackClock.destroy();
    }
    document.removeEventListener("visibilitychange", onVisibilityChange);
    document.removeEventListener("keydown", onKeyDown);
    if (state.minimap) {
      state.minimap.remove();
      state.minimap = null;
    }
    state.initialized = false;
  }

  return {
    init,
    setActive,
    selectPreset,
    destroy,
  };
}
