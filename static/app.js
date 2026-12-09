// Main ES module entry point for Teton County Water Explorer (4-Tab Unified Architecture)

import {
  FOCUS_AREAS,
  createMemoLoader,
  esc,
  fetchJson,
  fmtTimestamp,
  showToast,
} from "./shared.js";
import {
  createFlowReadout,
  renderGeologyLegend,
  renderWellsSummary,
} from "./flow_readout.js";
import { createWaterMap } from "./map.js";
import { createInspector } from "./inspector.js";
import { renderHomePage } from "./home.js";
import { createPostsView } from "./posts.js";
import { createWikiView } from "./wiki.js";
import { createValleyPlumesController } from "./valley_plumes.js";
import { createVerifiedSourcesLayer } from "./verified_sources.js";
import {
  buildDrinkingWellIndex,
  createFlowStore,
  loadFlowField,
} from "./flow_model.js";
import { attachFlowPlaybackClock, mountFlowTimeline } from "./flow_controls.js";
import { createMapFlowOverlay } from "./flow_overlay.js";

const $ = (id) => document.getElementById(id);

const PHONE_MEDIA_QUERY = "(max-width: 759px)";
const VALID_VIEWS = ["home", "explore", "posts", "wiki"];
const PLUME_IDS = ["nitrate", "pfas", "ammonia", "benzene", "pesticides", "ecoli"];

const SCENARIO_EXPLORE_PRESETS = {
  jac_pfas: {
    contaminants: ["pfas"],
    focusArea: "all",
    center: [-110.737, 43.603],
    zoom: 12,
    flowScenarioId: "jac_pfas",
  },
  tvwsd_uic: {
    contaminants: ["nitrate"],
    focusArea: "fish_creek",
    center: [-110.8279, 43.5828],
    zoom: 13,
    flowScenarioId: "tvwsd_uic",
  },
  apwsd_uic: {
    contaminants: ["nitrate"],
    focusArea: "fish_creek",
    center: [-110.83946, 43.52522],
    zoom: 13,
    flowScenarioId: "apwsd_uic",
  },
  wilson_septic: {
    contaminants: ["nitrate"],
    focusArea: "wilson_fall_creek",
    center: [-110.8755, 43.4998],
    zoom: 13,
    flowScenarioId: "wilson_septic",
  },
  wilson_edmiston_ecoli: {
    contaminants: ["ecoli"],
    focusArea: "wilson_fall_creek",
    center: [-110.87424, 43.49986],
    zoom: 14,
    flowScenarioId: "wilson_edmiston_ecoli",
  },
  evans_mhp: {
    contaminants: ["nitrate"],
    focusArea: "flat_creek",
    center: [-110.74402, 43.37647],
    zoom: 13,
    flowScenarioId: "evans_mhp",
  },
  hoback_septic: {
    contaminants: ["nitrate"],
    focusArea: "hoback",
    center: [-110.7295, 43.3245],
    zoom: 13,
    flowScenarioId: "hoback_septic",
  },
  pub_place: {
    contaminants: ["nitrate", "ammonia"],
    focusArea: "flat_creek",
    center: [-110.77593, 43.42017],
    zoom: 13,
    flowScenarioId: "pub_place",
  },
  jackson_wwtp: {
    contaminants: ["ammonia", "nitrate"],
    focusArea: "flat_creek",
    center: [-110.77566, 43.39834],
    zoom: 13,
    flowScenarioId: "jackson_wwtp",
  },
  wwtp_lagoon: {
    contaminants: ["ammonia", "nitrate"],
    focusArea: "flat_creek",
    center: [-110.77566, 43.39834],
    zoom: 13,
    flowScenarioId: "jackson_wwtp",
  },
  northern_south_park: {
    contaminants: ["nitrate"],
    focusArea: "flat_creek",
    center: [-110.795, 43.455],
    zoom: 13,
    flowScenarioId: "northern_south_park",
  },
  mogul_benzene: {
    contaminants: ["benzene"],
    focusArea: "jackson",
    center: [-110.76298, 43.48271],
    zoom: 14,
    flowScenarioId: "mogul_benzene",
  },
  wilson_gas: {
    contaminants: ["benzene"],
    focusArea: "wilson_fall_creek",
    center: [-110.876, 43.4979],
    zoom: 15,
    flowScenarioId: "wilson_septic",
  },
  elk_refuge_ecoli: {
    contaminants: ["ecoli"],
    focusArea: "flat_creek",
    center: [-110.7449, 43.4815],
    zoom: 14,
    flowScenarioId: null,
  },
};

const USGS_LIVE_OGC_URL =
  "https://api.waterdata.usgs.gov/ogcapi/v0/collections/latest-continuous/items?bbox=-111.06,43.25,-110.50,43.68&limit=500&f=json";

const USGS_PARAM_META = {
  "00060": ["Discharge", "ft³/s"],
  "00065": ["Gage height", "ft"],
  "00010": ["Water temperature", "°C"],
  "00095": ["Specific conductance", "µS/cm"],
  "00300": ["Dissolved oxygen", "mg/L"],
  "00400": ["pH", "s.u."],
  "63680": ["Turbidity", "FNU"],
  "72019": ["Depth to water", "ft bls"],
  "00045": ["Precipitation", "in"],
  "99133": ["Nitrate + nitrite", "mg/L as N"],
  "00020": ["Air temperature", "°C"],
  "00055": ["Stream velocity", "ft/s"],
  "62611": ["Groundwater level NAVD88", "ft"],
};

const TETON_CENSUS_POP = [
  [1915, 1500],
  [1920, 1600],
  [1927, 1900],
  [1930, 2003],
  [1940, 2543],
  [1950, 2593],
  [1960, 3062],
  [1970, 4823],
  [1979, 8900],
  [1980, 9355],
  [1990, 11172],
  [1996, 15600],
  [2000, 18251],
  [2010, 21294],
  [2020, 23331],
  [2026, 23600],
  [2036, 25400],
];

const FALLBACK_ERA_MILESTONES = [
  { start: 1915, end: 1915, text: "Homesteads & National Elk Refuge era" },
  { start: 1916, end: 1918, text: "Jackson Lake Dam enlarged — Snake River regulated" },
  { start: 1919, end: 1926, text: "First Town of Jackson sewer discharges to Flat Creek" },
  { start: 1927, end: 1927, text: "Kelly Flood resets Gros Ventre fan" },
  { start: 1928, end: 1933, text: "Post-Kelly Flood ranching & Flat Creek sewer era" },
  { start: 1934, end: 1940, text: "Dust Bowl drought — low Snake River snowpack" },
  { start: 1941, end: 1945, text: "Jackson Hole Airport opens (no AFFF yet)" },
  { start: 1946, end: 1949, text: "Postwar 2,4-D & DDT ranch/ag era begins" },
  { start: 1950, end: 1958, text: "Grand Teton National Park expanded to valley floor" },
  { start: 1959, end: 1963, text: "USACE 24.5-mi Snake River levee buildout (1959–64)" },
  { start: 1964, end: 1964, text: "USACE levees complete · Jackson Hole Golf opens" },
  { start: 1965, end: 1968, text: "Teton Village opens; West Bank buildout starts" },
  { start: 1969, end: 1971, text: "TVWSD Class V UIC online in Teton Village" },
  { start: 1972, end: 1977, text: "DDT ban · The Aspens & APWSD UIC online" },
  { start: 1978, end: 1978, text: "South Park WWTP lagoons & sewered Rafter J online" },
  { start: 1979, end: 1986, text: "JAC AFFF PFAS starts · South Park WWTP online" },
  { start: 1987, end: 1994, text: "Teton Pines opens · valley UST leak peak" },
  { start: 1995, end: 1997, text: "Pub Place nitrate climb · pre-1998 UST era" },
  { start: 1998, end: 2003, text: "Federal UST upgrade deadline · tank replacements" },
  { start: 2004, end: 2009, text: "Golf & suburban West Bank / South Park buildout" },
  { start: 2010, end: 2022, text: "Modern monitoring era · active WDEQ/USGS tracking" },
  { start: 2023, end: 2023, text: "JAC purges AFFF to F3 foam (Oct 2023)" },
  { start: 2024, end: 2025, text: "Wilson Gas LUST resolved (2024) · Pub Place 14.8 mg/L" },
  { start: 2026, end: 2026, text: "" },
];

function estimateTetonPopulation(year) {
  const yr = Number(year) || 2026;
  if (yr <= TETON_CENSUS_POP[0][0]) return TETON_CENSUS_POP[0][1];
  const last = TETON_CENSUS_POP[TETON_CENSUS_POP.length - 1];
  if (yr >= last[0]) return last[1];
  for (let i = 0; i < TETON_CENSUS_POP.length - 1; i++) {
    const [y0, p0] = TETON_CENSUS_POP[i];
    const [y1, p1] = TETON_CENSUS_POP[i + 1];
    if (yr >= y0 && yr <= y1) {
      const frac = y1 > y0 ? (yr - y0) / (y1 - y0) : 0;
      const raw = p0 + frac * (p1 - p0);
      return Math.round(raw / 100) * 100;
    }
  }
  return 23600;
}

function getEraMilestoneText(year, summary) {
  const yr = Math.round(Number(year) || 2026);
  const src = summary?.era_milestones;

  if (Array.isArray(src) && src.length) {
    // Prefer exact year match, then range match, then most recent milestone <= yr
    let rangeHit = null;
    let prevHit = null;
    for (const item of src) {
      if (!item || typeof item !== "object") continue;
      const text = String(item.caption || item.headline || item.label || item.text || item.note || "").trim();
      if (!text) continue;
      const itemYr = item.year != null ? Math.round(Number(item.year)) : null;
      const sYr = item.start_year != null ? Math.round(Number(item.start_year)) : itemYr;
      const eYr = item.end_year != null ? Math.round(Number(item.end_year)) : itemYr;
      if (itemYr === yr) return text;
      if (sYr != null && eYr != null && yr >= sYr && yr <= eYr) {
        rangeHit = text;
      } else if (sYr != null && sYr <= yr) {
        if (!prevHit || sYr >= prevHit.year) prevHit = { year: sYr, text };
      }
    }
    if (rangeHit) return rangeHit;
    if (prevHit && yr < 2026) return prevHit.text;
  } else if (src && typeof src === "object") {
    const exact = src[String(yr)] ?? src[yr];
    if (typeof exact === "string" && exact.trim()) return exact.trim();
    if (exact && typeof exact === "object") {
      const t = String(exact.caption || exact.headline || exact.label || exact.text || exact.note || "").trim();
      if (t) return t;
    }
  }

  for (const m of FALLBACK_ERA_MILESTONES) {
    if (yr >= m.start && yr <= m.end) return m.text;
  }
  return "";
}

function isPhoneViewport() {
  if (typeof window === "undefined" || typeof window.matchMedia !== "function") {
    return false;
  }
  return window.matchMedia(PHONE_MEDIA_QUERY).matches;
}

function normalizeSiteKey(rawId) {
  return String(rawId || "").trim().replace(/^USGS-/i, "");
}

function normalizeUsgsSnapshot(raw) {
  if (!raw || typeof raw !== "object") {
    return { source: "snapshot", fetched_at: "", sites: [] };
  }
  if (Array.isArray(raw.sites)) {
    return { source: raw.source || "snapshot", fetched_at: raw.fetched_at || "", sites: raw.sites };
  }
  const sites = [];
  for (const [mlid, st] of Object.entries(raw.stations || {})) {
    const coords = st?.coords;
    if (!Array.isArray(coords) || coords.length < 2) continue;
    const siteId = normalizeSiteKey(mlid);
    const readings = {};
    let latestTime = "";
    for (const r of Array.isArray(st.readings) ? st.readings : []) {
      const code = String(r.param_code || r.parameter_code || "");
      if (!code) continue;
      const meta = USGS_PARAM_META[code] || [code, ""];
      readings[code] = {
        parameter_code: code,
        label: r.label || r.parameter || meta[0],
        parameter: r.label || r.parameter || meta[0],
        value: r.value,
        unit: r.unit || meta[1],
        time: r.time || "",
      };
      if (r.time && r.time > latestTime) latestTime = r.time;
    }
    sites.push({
      site_id: siteId,
      monitoring_location_id: mlid,
      name: st.name || mlid,
      lat: coords[1],
      lon: coords[0],
      site_type: st.site_type || "Stream",
      readings,
      latest_time: latestTime,
      url: `https://waterdata.usgs.gov/monitoring-location/${siteId}/`,
    });
  }
  return { source: "snapshot", fetched_at: raw.fetched_at || "", sites };
}

function mergeUsgsOgcDirect(ogcPayload, snapshotPayload) {
  const features = Array.isArray(ogcPayload?.features) ? ogcPayload.features : [];
  const snapSites = Array.isArray(snapshotPayload?.sites) ? snapshotPayload.sites : [];
  const snapByKey = new Map(snapSites.map((s) => [normalizeSiteKey(s.site_id || s.monitoring_location_id), s]));
  const sitesByKey = new Map();

  for (const feat of features) {
    if (!feat || typeof feat !== "object") continue;
    const props = feat.properties || {};
    const mlidRaw = String(props.monitoring_location_id || "").trim();
    const key = normalizeSiteKey(mlidRaw);
    if (!key) continue;
    const mlid = /^USGS-/i.test(mlidRaw) ? mlidRaw : `USGS-${key}`;
    const pcode = String(props.parameter_code || "").trim();
    if (!pcode) continue;
    const val = Number(props.value);
    if (props.value === null || props.value === "" || !Number.isFinite(val)) continue;

    const coords = Array.isArray(feat.geometry?.coordinates) ? feat.geometry.coordinates : null;
    const lon = coords && coords.length >= 2 && Number.isFinite(Number(coords[0])) ? Number(coords[0]) : null;
    const lat = coords && coords.length >= 2 && Number.isFinite(Number(coords[1])) ? Number(coords[1]) : null;

    const snap = snapByKey.get(key) || null;
    let site = sitesByKey.get(key);
    if (!site) {
      site = {
        site_id: key,
        monitoring_location_id: mlid,
        name: snap?.name || props.monitoring_location_name || mlid,
        lat: lat ?? snap?.lat ?? null,
        lon: lon ?? snap?.lon ?? null,
        area: snap?.area || "",
        site_type: snap?.site_type || "Stream",
        readings: {},
        latest_time: "",
        url: snap?.url || `https://waterdata.usgs.gov/monitoring-location/${key}/`,
      };
      sitesByKey.set(key, site);
    } else {
      if (site.lat == null && lat != null) site.lat = lat;
      if (site.lon == null && lon != null) site.lon = lon;
    }

    const [metaLabel, metaUnit] = USGS_PARAM_META[pcode] || [pcode, ""];
    const obsTime = String(props.time || "");
    const existing = site.readings[pcode];
    if (!existing || obsTime >= (existing.time || "")) {
      site.readings[pcode] = {
        parameter_code: pcode,
        label: metaLabel,
        parameter: metaLabel,
        value: val,
        raw_value: props.value,
        unit: props.unit_of_measure || metaUnit,
        time: obsTime,
        approval_status: props.approval_status || "",
      };
    }
    if (obsTime && obsTime > site.latest_time) site.latest_time = obsTime;
  }

  if (!sitesByKey.size) return null;

  for (const [key, snap] of snapByKey.entries()) {
    if (!sitesByKey.has(key)) sitesByKey.set(key, snap);
  }

  const sites = Array.from(sitesByKey.values())
    .filter((s) => s.lat != null && s.lon != null)
    .sort((a, b) => String(a.name || a.site_id).localeCompare(String(b.name || b.site_id)));

  return {
    source: "live-direct",
    fetched_at: new Date().toISOString(),
    site_count: sites.length,
    sites,
  };
}

async function fetchDirectUsgsOgc(timeoutMs = 10000) {
  const controller = typeof AbortController !== "undefined" ? new AbortController() : null;
  const timer = controller ? setTimeout(() => controller.abort(), timeoutMs) : null;
  try {
    const resp = await fetch(USGS_LIVE_OGC_URL, {
      headers: { Accept: "application/geo+json, application/json" },
      signal: controller ? controller.signal : undefined,
    });
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    return await resp.json();
  } finally {
    if (timer) clearTimeout(timer);
  }
}

function fmtConc(val) {
  if (val == null || !Number.isFinite(val) || val <= 0) return "0";
  if (val >= 100) return Math.round(val).toLocaleString("en-US");
  if (val >= 10) return val.toFixed(1).replace(/\.0$/, "");
  if (val >= 1) return val.toFixed(2).replace(/0+$/, "").replace(/\.$/, "");
  return val.toFixed(3).replace(/0+$/, "").replace(/\.$/, "");
}

function parseHashRoute() {
  const raw = (window.location.hash || "").replace(/^#/, "").trim();
  const lower = raw.toLowerCase();

  if (!lower || lower === "home") {
    return { view: "home" };
  }

  // Explorer & legacy map / simulation / subsurface aliases
  if (lower === "explore" || lower === "map") {
    return { view: "explore" };
  }
  if (lower === "simulations" || lower.startsWith("simulations/")) {
    const parts = raw.split("/");
    return {
      view: "explore",
      scenarioId: parts[1] ? decodeURIComponent(parts[1]).trim() : null,
    };
  }
  if (lower === "sections" || lower === "subsurface") {
    return { view: "explore", openTransect: true };
  }
  if (lower === "3d") {
    return { view: "explore", open3d: true };
  }

  // Posts & legacy story aliases
  if (lower === "posts" || lower.startsWith("posts/")) {
    const parts = raw.split("/");
    const slug = parts[1] ? decodeURIComponent(parts[1]).trim().toLowerCase() : "all";
    return { view: "posts", postSlug: slug || "all" };
  }
  if (lower === "pfas") {
    return { view: "posts", postSlug: "pfas" };
  }
  if (lower === "ecoli" || lower === "town-water") {
    return { view: "posts", postSlug: "ecoli" };
  }
  if (lower === "models" || lower.startsWith("models/")) {
    const parts = raw.split("/");
    const slug = parts[1] ? decodeURIComponent(parts[1]).trim().toLowerCase() : "fish-creek";
    return { view: "posts", postSlug: slug || "fish-creek" };
  }

  // Wiki & legacy editorial aliases
  if (lower === "wiki" || lower.startsWith("wiki/")) {
    const parts = raw.split("/");
    const sec = parts[1] ? decodeURIComponent(parts[1]).trim().toLowerCase() : "briefing";
    return { view: "wiki", wikiSection: sec || "briefing" };
  }
  if (lower === "briefing") return { view: "wiki", wikiSection: "briefing" };
  if (lower === "actions") return { view: "wiki", wikiSection: "actions" };
  if (lower === "risks") return { view: "wiki", wikiSection: "risks" };
  if (lower === "records" || lower === "data-requests" || lower === "prr") {
    return { view: "wiki", wikiSection: "records" };
  }
  if (lower === "how-it-works" || lower === "model-guide") {
    return { view: "wiki", wikiSection: "how-it-works" };
  }
  if (lower === "methodology") return { view: "wiki", wikiSection: "methodology" };
  if (lower === "deploy") return { view: "wiki", wikiSection: "deploy" };

  return { view: "home" };
}

function init() {
  // Memoized relative-path dataset loaders (base-path & static-host safe)
  const loadWqTimeseries = createMemoLoader("data/wq_timeseries.json");
  const loadWqpStations = createMemoLoader("data/wq_stations.geojson");
  const loadImpairedStreams = createMemoLoader("data/impaired_streams.geojson");
  const loadUnitCatalog = createMemoLoader("data/geology_unit_catalog.json");
  const loadGwLevels = createMemoLoader("data/gw_levels.json");
  const loadSprings = createMemoLoader("data/springs.geojson");
  const loadFaults = createMemoLoader("data/faults.geojson");
  const loadDetailedGeol = createMemoLoader("data/geology_detailed.geojson");
  const loadBedrockGeol = createMemoLoader("data/geology_bedrock.geojson");
  const loadSurficialGeol = createMemoLoader("data/geology_surficial_100k.geojson");
  const loadAquifers = createMemoLoader("data/aquifers.geojson");
  const loadLandslides = createMemoLoader("data/landslides.geojson");
  const loadBriefing = createMemoLoader("data/briefing.json");
  const loadDocsSynthesis = createMemoLoader("data/docs_synthesis.json");
  const loadPfasStory = createMemoLoader("data/pfas_airport_story.json");
  const loadMf6Pfas3d = createMemoLoader("data/mf6_pfas_3d.json");
  const loadGpuPfas3d = createMemoLoader("data/gpu_pfas_3d.json");
  const loadGpuFishCreek = createMemoLoader("data/gpu_fish_creek_n.json");
  const loadGpuSouthPark = createMemoLoader("data/gpu_south_park_n.json");
  const loadGpuJacksonBenzene = createMemoLoader("data/gpu_jackson_benzene.json");
  const loadEcoliStory = createMemoLoader("data/ecoli_jackson_story.json");
  const loadPublicRecordsGuide = createMemoLoader("data/public_records_guide.json");
  const loadDeployManifest = createMemoLoader("data/deploy_manifest.json");
  const loadRiskSimulationsRaw = createMemoLoader("data/risk_simulations.json");
  const loadCrossSectionPresets = createMemoLoader("data/cross_sections_presets.json");
  const loadTerrain3d = createMemoLoader("data/terrain_3d.json");
  const loadWells3dRaw = createMemoLoader("data/wells_3d.json");
  const loadValleySummary = createMemoLoader("data/valley_30yr_summary.json");

  const views = Object.fromEntries(VALID_VIEWS.map((k) => [k, $(`view-${k}`)]));
  const tabs = Object.fromEntries(VALID_VIEWS.map((k) => [k, $(`tab-${k}`)]));
  const focusSelect = $("focus-area-select");
  const btnLayers = $("btn-layers");
  const btnCloseRail = $("btn-close-rail");
  const layerRail = $("layer-rail");
  const railBackdrop = $("rail-backdrop");

  let currentView = "home";
  let explorerInitialized = false;
  let waterMap = null;
  let valleyPlumes = null;
  let verifiedSources = null;
  let transectModal = null;
  let transectModalPromise = null;
  let subsurface3DView = null;
  let subsurface3DModalOpen = false;
  let mapFlowOverlay = null;
  let valleySummaryCache = null;

  // Scrubber & explorer UI state
  let currentScenarioKey = "historical"; // "historical" | "baseline_2036" | "mitigated_2036" | "dewatering"
  let currentDewateringGpm = 0;
  let currentYear = 2026;
  let scrubberTimer = null;
  let cursorPinned = false;
  let cursorRaf = null;
  let pendingCursorLatLng = null;

  // Flow particle drop (optional collapsible screening tool)
  const flowStore = createFlowStore();
  let loadedFlowField = null;
  let loadedWellIndex = null;
  let flowFieldPromise = null;
  let flowFieldLoading = false;
  let flowFieldError = null;
  let riskSimsRegistered = false;
  let wells3dSyncedToMap = false;

  const countEls = {
    verifiedSources: $("count-verified-sources"),
    wqp: $("count-wqp"),
    impaired: $("count-impaired"),
    usgsLive: $("count-usgs-live"),
    wells: $("count-wells"),
    gwLevels: $("count-gw-levels"),
    springs: $("count-springs"),
    unifiedGeol: $("count-geol-unified"),
    detailed: $("count-geol-detailed"),
    bedrock: $("count-geol-bedrock"),
    surficial: $("count-geol-surficial"),
    aquifers: $("count-aquifers"),
    faults: $("count-faults"),
    landslides: $("count-landslides"),
  };

  function setMobileRailOpen(open) {
    layerRail?.classList.toggle("is-open", open);
    railBackdrop?.classList.toggle("is-hidden", !open);
    btnLayers?.setAttribute("aria-expanded", String(open));
  }
  const openMobileRail = () => setMobileRailOpen(true);
  const closeMobileRail = () => setMobileRailOpen(false);

  const loadRiskSimulations = async () => {
    const data = await loadRiskSimulationsRaw();
    if (!riskSimsRegistered && data && Array.isArray(data.scenarios)) {
      riskSimsRegistered = true;
      flowStore.registerScenarios(data.scenarios);
      syncMapScenarioDropdown(data.scenarios);
    }
    return data;
  };

  const loadWells3d = async () => {
    const data = await loadWells3dRaw();
    if (!wells3dSyncedToMap && waterMap) {
      wells3dSyncedToMap = true;
      waterMap.setWellsElevationIndex?.(data);
    }
    return data;
  };

  function syncMapScenarioDropdown(scenarios) {
    const sel = $("select-flow-scenario");
    if (!sel || !Array.isArray(scenarios) || !scenarios.length) return;
    const prevVal = flowStore.getState().scenarioId || sel.value;
    const opts = scenarios.map((s) => {
      const depthStr =
        s.default_release_level === "water_table"
          ? "WT"
          : `${Math.round(Number(s.default_depth_ft) || 4)} ft`;
      return `<option value="${esc(s.id)}">${esc(s.short_label || s.label)} (${esc(depthStr)})</option>`;
    });
    opts.push(`<option value="custom">Custom (Click Map to Drop)</option>`);
    sel.innerHTML = opts.join("");
    const hasPrev = Array.from(sel.options).some((o) => o.value === prevVal);
    sel.value = hasPrev ? prevVal : "custom";
  }

  function ensureFlowField() {
    if (loadedFlowField) return Promise.resolve(loadedFlowField);
    if (!flowFieldPromise) {
      flowFieldLoading = true;
      flowFieldError = null;
      loadRiskSimulations().catch(() => null);
      flowFieldPromise = Promise.all([
        loadFlowField(),
        loadWells3d().catch(() => null),
      ])
        .then(([ff, wells3d]) => {
          loadedWellIndex = wells3d ? buildDrinkingWellIndex(wells3d) : null;
          loadedFlowField = Object.assign(ff, { flowField: ff, wellIndex: loadedWellIndex });
          flowFieldLoading = false;
          const cntStream = $("count-flow-streamlines");
          if (cntStream) cntStream.textContent = flowStore.getState().streamlinesEnabled ? "On" : "Off";
          if (mapFlowOverlay) mapFlowOverlay.refreshPlume(true);
          return loadedFlowField;
        })
        .catch((err) => {
          flowFieldLoading = false;
          flowFieldError = err;
          flowFieldPromise = null;
          const cntStream = $("count-flow-streamlines");
          if (cntStream && flowStore.getState().streamlinesEnabled) cntStream.textContent = "err";
          throw err;
        });
    }
    return flowFieldPromise;
  }

  const inspector = createInspector({
    rootEl: $("inspector"),
    kindEl: $("inspector-kind"),
    titleEl: $("inspector-title"),
    bodyEl: $("inspector-body"),
    closeBtn: $("btn-close-inspector"),
    loadWqTimeseries,
    onClose: () => {
      if (waterMap) waterMap.clearSelectionHighlight();
    },
    onOpenRecords: () => {
      setActiveView("wiki", { wikiSection: "records", updateHash: true });
    },
  });

  // ---- Scrubber & Plume Helpers ----

  function stopScrubberPlayback() {
    if (scrubberTimer !== null) {
      clearInterval(scrubberTimer);
      scrubberTimer = null;
    }
    const btn = $("btn-scrubber-play");
    if (btn) {
      btn.textContent = "▶";
      btn.setAttribute("aria-pressed", "false");
      btn.setAttribute("aria-label", "Play 112-year timeline");
      btn.classList.remove("is-playing");
    }
  }

  function getCheckedContaminants() {
    const list = [];
    for (const id of PLUME_IDS) {
      const cb = $(`toggle-plume-${id}`);
      if (cb && cb.checked) list.push(id);
    }
    return list;
  }

  function setCheckedContaminants(ids) {
    const want = new Set(Array.isArray(ids) ? ids.map((s) => String(s).toLowerCase()) : []);
    for (const id of PLUME_IDS) {
      const cb = $(`toggle-plume-${id}`);
      if (cb) cb.checked = want.has(id);
    }
  }

  function formatYearLabel(year, scenarioKey) {
    const yr = Math.round(Number(year) || 2026);
    if (scenarioKey === "dewatering") {
      return currentDewateringGpm > 0 ? `2026 Dewatering (${currentDewateringGpm} GPM)` : "2026 Dewatering (0 GPM)";
    }
    if (yr === 2026) return "2026 Today";
    if (yr > 2026) {
      return scenarioKey === "mitigated_2036" ? `${yr} Mitigated` : `${yr} Status Quo`;
    }
    return String(yr);
  }

  function setScrubberLocked(locked) {
    const isLocked = Boolean(locked);
    const tip = isLocked ? "2026 Dewatering Stress Test (150/400 GPM)" : "";
    const scrubberEl = $("valley-scrubber");
    const sliderEl = $("valley-year-slider");
    const playBtn = $("btn-scrubber-play");
    const chipsWrap = $("valley-year-chips");

    if (scrubberEl) {
      scrubberEl.classList.toggle("is-locked", isLocked);
      if (tip) scrubberEl.title = tip;
      else scrubberEl.removeAttribute("title");
    }
    if (sliderEl) {
      sliderEl.disabled = isLocked;
      sliderEl.setAttribute("aria-disabled", String(isLocked));
      if (tip) sliderEl.title = tip;
      else sliderEl.removeAttribute("title");
    }
    if (playBtn) {
      playBtn.disabled = isLocked;
      playBtn.setAttribute("aria-disabled", String(isLocked));
      if (tip) playBtn.title = tip;
      else playBtn.removeAttribute("title");
    }
    if (chipsWrap) {
      chipsWrap.querySelectorAll(".year-chip, .scrubber-chip").forEach((chip) => {
        chip.disabled = isLocked;
        chip.setAttribute("aria-disabled", String(isLocked));
        if (tip) chip.title = tip;
        else chip.removeAttribute("title");
      });
    }
  }

  function lookupYearSummary(year, scenarioKey) {
    const sum = valleySummaryCache;
    if (!sum) return null;
    const yr = Math.round(Number(year) || 2026);
    let arr = sum.annual_history_1915_2026 || sum.annual_history_1996_2026;
    if (yr > 2026) {
      arr =
        scenarioKey === "mitigated_2036"
          ? sum.annual_scenario_b_2027_2036
          : sum.annual_scenario_a_2027_2036;
    }
    if (!Array.isArray(arr) || !arr.length) return null;
    let best = arr[0];
    let bestDiff = Math.abs(Number(best.year) - yr);
    for (let i = 1; i < arr.length; i++) {
      const diff = Math.abs(Number(arr[i].year) - yr);
      if (diff < bestDiff) {
        best = arr[i];
        bestDiff = diff;
      }
    }
    return bestDiff <= 1 ? best : null;
  }

  function updateScrubberReadout() {
    const labelEl = $("valley-year-label");
    const statsEl = $("valley-year-stats");
    const sliderEl = $("valley-year-slider");
    const chipsWrap = $("valley-year-chips");

    if (sliderEl) sliderEl.value = String(currentYear);
    if (labelEl) labelEl.textContent = formatYearLabel(currentYear, currentScenarioKey);

    if (chipsWrap) {
      chipsWrap.querySelectorAll(".year-chip").forEach((chip) => {
        chip.classList.toggle("is-active", Number(chip.getAttribute("data-year")) === currentYear);
      });
    }

    if (!statsEl) return;

    if (currentScenarioKey === "dewatering" && valleySummaryCache?.dewatering_2026_benzene) {
      const dw = valleySummaryCache.dewatering_2026_benzene;
      const rec =
        currentDewateringGpm === 400
          ? dw.dewater_400gpm
          : currentDewateringGpm === 150
            ? dw.dewater_150gpm
            : dw.ambient_0gpm;
      if (rec) {
        const mclWellWord = Number(rec.wells_gt5_ppb) === 1 ? "well" : "wells";
        statsEl.textContent = `Downtown Benzene L1 peak: ${Math.round(rec.peak_l1_ppb).toLocaleString("en-US")} ppb · ${rec.wells_gt5_ppb} ${mclWellWord} > 5 ppb MCL · ${rec.area_gt5_ppb_km2.toFixed(2)} km² > MCL`;
        return;
      }
    }

    const yrRow = lookupYearSummary(currentYear, currentScenarioKey);
    const loadingList = valleyPlumes?.getState()?.loadingContaminants || [];
    const loadingSuffix = loadingList.length ? ` · Loading ${loadingList.join(", ")}…` : "";

    const parts = [formatYearLabel(currentYear, currentScenarioKey)];
    const milestoneText =
      (yrRow && (yrRow.era_note || yrRow.milestone || yrRow.headline)) ||
      getEraMilestoneText(currentYear, valleySummaryCache);
    if (milestoneText && currentYear !== 2026) {
      parts.push(String(milestoneText).trim());
    }

    const popRaw = yrRow?.population ?? yrRow?.teton_population ?? estimateTetonPopulation(currentYear);
    if (Number.isFinite(Number(popRaw)) && Number(popRaw) > 0) {
      parts.push(`pop ~${Math.round(Number(popRaw)).toLocaleString("en-US")}`);
    }

    if (yrRow && yrRow.wseo_wells_total != null) {
      const wellsNum = Number(yrRow.wseo_wells_total);
      const wellsTxt = wellsNum.toLocaleString("en-US");
      const wellWord = wellsNum === 1 ? "well" : "wells";
      parts.push(
        currentYear < 1957
          ? `${wellsTxt} WSEO ${wellWord} (pre-1957 permit act)`
          : `${wellsTxt} ${wellWord}`
      );
    } else if (currentYear < 1957) {
      parts.push("pre-1957 permit act");
    }

    if (currentYear < 1979) {
      parts.push("0 PFAS");
    } else if (yrRow && (yrRow.lust_open_count != null || yrRow.lust_resolved_count != null)) {
      const openLust = Number(yrRow.lust_open_count ?? 0);
      const resLust = Number(yrRow.lust_resolved_count ?? 0);
      if (openLust > 0 || resLust > 0 || currentYear >= 1986) {
        parts.push(`${openLust} open / ${resLust} resolved LUSTs`);
      }
    }

    statsEl.textContent = `${parts.join(" · ")}${loadingSuffix}`;
  }

  function updateQuickYearChips(maxYear) {
    const chipsWrap = $("valley-year-chips");
    if (!chipsWrap) return;
    const years =
      maxYear > 2026
        ? [1915, 1959, 1979, 1996, 2026, 2036]
        : [1915, 1959, 1979, 1996, 2026];
    chipsWrap.innerHTML = years
      .map(
        (yr) =>
          `<button type="button" class="year-chip${yr === currentYear ? " is-active" : ""}" data-year="${yr}">${yr}</button>`
      )
      .join("");
  }

  function mapScenarioToPlumeState(scenarioKey, dewateringGpm) {
    if (scenarioKey === "baseline_2036") return { scenario: "baseline", dewateringGpm: 0 };
    if (scenarioKey === "mitigated_2036") return { scenario: "mitigated", dewateringGpm: 0 };
    if (scenarioKey === "dewatering") {
      if (dewateringGpm === 400) return { scenario: "dewatering_400", dewateringGpm: 400 };
      if (dewateringGpm === 150) return { scenario: "dewatering_150", dewateringGpm: 150 };
      return { scenario: "historical", dewateringGpm: 0 };
    }
    return { scenario: "historical", dewateringGpm: 0 };
  }

  function syncYearToLayers(year, { scrubbing = false } = {}) {
    currentYear = Math.round(Number(year) || 2026);
    const mapped = mapScenarioToPlumeState(currentScenarioKey, currentDewateringGpm);
    if (valleyPlumes) {
      valleyPlumes.setState({
        year: currentYear,
        scenario: mapped.scenario,
        dewateringGpm: mapped.dewateringGpm,
        scrubbing,
      });
    }
    if (verifiedSources) {
      verifiedSources.setFilter({ year: Math.min(2026, currentYear) });
    }
    if ($("toggle-sync-wells-year")?.checked && waterMap) {
      waterMap.setWellPriorityYearFilter(currentYear);
    }
    updateScrubberReadout();
  }

  function setDewateringGpm(gpm, { syncPlumes = true } = {}) {
    currentDewateringGpm = Number(gpm) || 0;
    const grp = $("dewatering-gpm-group");
    if (grp) {
      grp.querySelectorAll("button[data-gpm]").forEach((btn) => {
        const active = Number(btn.getAttribute("data-gpm")) === currentDewateringGpm;
        btn.classList.toggle("is-active", active);
        btn.setAttribute("aria-pressed", String(active));
      });
    }
    if (syncPlumes) {
      syncYearToLayers(2026, { scrubbing: false });
    }
  }

  function applyValleyScenario(scenarioKey, { flyToDewatering = true } = {}) {
    stopScrubberPlayback();
    const validKeys = ["historical", "baseline_2036", "mitigated_2036", "dewatering"];
    const next = validKeys.includes(scenarioKey) ? scenarioKey : "historical";
    currentScenarioKey = next;

    const sel = $("select-valley-scenario");
    if (sel && sel.value !== next) sel.value = next;

    const sliderEl = $("valley-year-slider");
    const dewWrap = $("dewatering-gpm-wrap");
    const is2036 = next === "baseline_2036" || next === "mitigated_2036";
    const isDewater = next === "dewatering";

    if (dewWrap) dewWrap.classList.toggle("is-hidden", !isDewater);

    if (is2036) {
      if (sliderEl) sliderEl.max = "2036";
      currentYear = 2036;
      updateQuickYearChips(2036);
      setScrubberLocked(false);
      setDewateringGpm(0, { syncPlumes: false });
    } else if (isDewater) {
      if (sliderEl) sliderEl.max = "2026";
      currentYear = 2026;
      updateQuickYearChips(2026);
      setScrubberLocked(true);
      // Automatically enable Benzene for Downtown Dewatering Stress Test
      const benzCb = $("toggle-plume-benzene");
      if (benzCb && !benzCb.checked) {
        benzCb.checked = true;
      }
      const checked = getCheckedContaminants();
      if (valleyPlumes) valleyPlumes.setState({ contaminants: checked });
      if (verifiedSources) verifiedSources.setFilter({ activeContaminants: checked });
      if (currentDewateringGpm === 0) {
        setDewateringGpm(150, { syncPlumes: false });
      }
      if (flyToDewatering && waterMap) {
        waterMap.flyToLatLng(43.4815, -110.7625, 14);
      }
    } else {
      if (sliderEl) sliderEl.max = "2026";
      if (currentYear > 2026) currentYear = 2026;
      updateQuickYearChips(2026);
      setScrubberLocked(false);
      setDewateringGpm(0, { syncPlumes: false });
    }

    syncYearToLayers(currentYear, { scrubbing: false });
  }

  function renderCursorReadout(latlng) {
    const pill = $("plume-cursor-pill");
    if (!pill || !valleyPlumes || !latlng) return;
    const sample = valleyPlumes.sampleAtLatLng(latlng.lat, latlng.lng);
    if (!sample || !sample.active || !sample.activeContaminants.length) {
      if (!cursorPinned) {
        pill.classList.add("is-hidden");
      } else {
        pill.innerHTML = `<span class="plume-cursor-muted">No active plume above display floor (${latlng.lat.toFixed(4)}°N, ${Math.abs(latlng.lng).toFixed(4)}°W)</span>`;
        pill.classList.remove("is-hidden");
      }
      return;
    }

    const items = sample.activeContaminants.slice(0, 3).map((rec) => {
      const mclTag = rec.exceedsMcl
        ? ` <span class="plume-cursor-mcl">${rec.mclMultiple.toFixed(1)}× MCL</span>`
        : "";
      const estTag = rec.isEstimatedOnly ? ` <span class="plume-cursor-est">est.</span>` : "";
      return `<span class="plume-cursor-item">
        <span class="plume-cursor-dot" style="background:${esc(rec.color)};"></span>
        <strong>${esc(rec.label)}</strong> ${fmtConc(rec.displayValue)} ${esc(rec.unit)}${mclTag}${estTag}
      </span>`;
    });

    pill.innerHTML = `
      <span class="plume-cursor-horizon">${esc(sample.horizon)} · ${Math.round(sample.year)}</span>
      ${items.join("")}
    `;
    pill.classList.remove("is-hidden");
  }

  // ---- Lazy Transect Modal (STRICT >= 760px GUARD — never loads hydro_grid.bin on phone!) ----

  async function ensureTransectModal() {
    if (isPhoneViewport()) return null;
    if (transectModal) return transectModal;
    if (!explorerInitialized || !waterMap) return null;
    if (!transectModalPromise) {
      transectModalPromise = import("./transect_modal.js")
        .then(({ createTransectModal }) => {
          if (isPhoneViewport()) return null;
          transectModal = createTransectModal({
            map: waterMap.map,
            valleyPlumes,
            loadPresets: loadCrossSectionPresets,
            loadWells3d,
            loadFaults,
            container: $("transect-modal"),
            onDrawModeChange: (active) => {
              const btn = $("btn-draw-transect");
              if (btn) {
                btn.classList.toggle("is-active", active);
                btn.setAttribute("aria-pressed", String(active));
                btn.textContent = active ? "Cancel Draw" : "Draw Transect";
              }
            },
          });
          return transectModal;
        })
        .catch((err) => {
          transectModalPromise = null;
          console.error("[app] Failed to load transect_modal.js:", err);
          showToast("Unable to load cross-section tool.");
          return null;
        });
    }
    return transectModalPromise;
  }

  // ---- Lazy 3D Subsurface Modal (Three.js loads ONLY when opened!) ----

  async function open3DSubsurfaceModal() {
    const modal = $("subsurface-3d-modal");
    const root = $("subsurface-3d-root");
    if (!modal || !root) return;
    subsurface3DModalOpen = true;
    modal.classList.remove("is-hidden");
    try {
      if (!subsurface3DView) {
        const { createSubsurface3DView } = await import("./subsurface_3d.js");
        subsurface3DView = createSubsurface3DView(root, {
          loadTerrain3d,
          loadWells3d,
        });
      }
      subsurface3DView.setActive(true);
      await subsurface3DView.init();
    } catch (err) {
      root.innerHTML = `<p class="briefing-p">Unable to load 3D subsurface viewer (${esc(err?.message || "unknown error")}).</p>`;
    }
  }

  function close3DSubsurfaceModal() {
    const modal = $("subsurface-3d-modal");
    subsurface3DModalOpen = false;
    modal?.classList.add("is-hidden");
    subsurface3DView?.setActive?.(false);
  }

  // ---- Lazy Explorer Initialization ----

  function ensureExplorerInitialized() {
    if (explorerInitialized) return;
    explorerInitialized = true;

    waterMap = createWaterMap({
      containerId: "map",
      inspector,
      onCountsChange: (key, text) => {
        if (countEls[key]) countEls[key].textContent = text;
      },
      onPlumeDropClick: (latlng) => {
        if (!latlng) return;
        flowStore.dropAt(latlng.lng, latlng.lat, {
          scenarioId: "custom",
          plumeEnabled: true,
          pickMode: false,
        });
        triggerFlowFieldLoad();
        showToast(`Particle drop set to ${latlng.lat.toFixed(4)}° N, ${Math.abs(latlng.lng).toFixed(4)}° W.`);
      },
    });

    // 0. Explorer Data Loading Gate — hold interaction until plumes, sources & wells finish loading
    const exploreViewEl = views.explore;
    const mapStageEl = $("map-stage");
    let loadingGateEl = null;
    const gateSteps = { plumes: "pending", sources: "pending", wells: "pending" };
    let gateDismissed = false;

    function renderLoadingGate() {
      if (!loadingGateEl) return;
      const doneCount = Object.values(gateSteps).filter((s) => s === "done" || s === "error").length;
      const pct = Math.round((doneCount / 3) * 100);
      const iconFor = (st) => (st === "done" ? "✓" : st === "error" ? "!" : "…");
      const clsFor = (st) => (st === "done" ? "is-done" : st === "error" ? "is-err" : "is-wait");
      const bar = loadingGateEl.querySelector(".elg-bar-fill");
      if (bar) bar.style.width = `${Math.max(12, pct)}%`;
      for (const [k, st] of Object.entries(gateSteps)) {
        const row = loadingGateEl.querySelector(`[data-elg-step="${k}"]`);
        if (row) {
          row.className = `elg-step ${clsFor(st)}`;
          const badge = row.querySelector(".elg-badge");
          if (badge) badge.textContent = iconFor(st);
        }
      }
    }

    function dismissLoadingGate() {
      if (gateDismissed) return;
      gateDismissed = true;
      exploreViewEl?.classList.remove("is-loading-data");
      if (loadingGateEl) {
        const el = loadingGateEl;
        el.classList.add("is-fading");
        loadingGateEl = null;
        setTimeout(() => el.remove(), 220);
      }
      waterMap?.invalidateSize();
    }

    function markGateStep(key, status) {
      gateSteps[key] = status;
      renderLoadingGate();
      const allDone = Object.values(gateSteps).every((s) => s === "done" || s === "error");
      if (allDone) {
        requestAnimationFrame(() => dismissLoadingGate());
      }
    }

    if (mapStageEl) {
      exploreViewEl?.classList.add("is-loading-data");
      loadingGateEl = document.createElement("div");
      loadingGateEl.className = "explorer-loading-gate";
      loadingGateEl.setAttribute("role", "status");
      loadingGateEl.setAttribute("aria-live", "polite");
      loadingGateEl.innerHTML = `
        <div class="elg-card">
          <p class="elg-kicker">Teton County Water Explorer</p>
          <h3 class="elg-title">Loading 3D Groundwater Model &amp; Agency Data</h3>
          <div class="elg-bar"><div class="elg-bar-fill" style="width:12%"></div></div>
          <ul class="elg-steps">
            <li class="elg-step is-wait" data-elg-step="plumes"><span class="elg-badge">…</span><span>3D Contaminant Plumes (1915–2026)</span></li>
            <li class="elg-step is-wait" data-elg-step="sources"><span class="elg-badge">…</span><span>Verified Source Sites (WDEQ / EPA)</span></li>
            <li class="elg-step is-wait" data-elg-step="wells"><span class="elg-badge">…</span><span>WSEO Wells &amp; Water Quality Stations</span></li>
          </ul>
        </div>
      `;
      mapStageEl.appendChild(loadingGateEl);
      // Safety ceiling so slow networks never permanently lock the UI
      setTimeout(() => dismissLoadingGate(), 15000);
    }

    // 1. 112-Year Contaminant Plumes Engine
    valleyPlumes = createValleyPlumesController();
    const initialContams = getCheckedContaminants();
    valleyPlumes.setState({
      contaminants: initialContams.length ? initialContams : ["nitrate", "pfas"],
      confidence: "holistic",
      horizon: "WS",
      scenario: "historical",
      year: 2026,
      dewateringGpm: 0,
    });
    valleyPlumes.attachToMap(waterMap.map);
    valleyPlumes.subscribe(() => {
      updateScrubberReadout();
    });
    valleyPlumes
      .init()
      .then(({ summary }) => {
        if (summary) valleySummaryCache = summary;
        updateScrubberReadout();
        markGateStep("plumes", "done");
      })
      .catch((err) => {
        console.warn("[app] Failed to initialize valley plumes:", err);
        markDataUnavailable();
        const statsEl = $("valley-year-stats");
        if (statsEl) statsEl.textContent = "Datasets not hosted on this preview · see How the Model Works";
        markGateStep("plumes", "error");
      });

    // 2. Verified Contamination Source Pins
    verifiedSources = createVerifiedSourcesLayer({
      map: waterMap.map,
      onSelectSource: (props, latlng) => {
        waterMap.highlightPoint(latlng);
        inspector.showVerifiedSource(props);
      },
      onCountsChange: (counts) => {
        if (countEls.verifiedSources) {
          countEls.verifiedSources.textContent = counts.visible
            ? counts.visible.toLocaleString("en-US")
            : "0";
        }
      },
    });
    const initialConfMode =
      $("btn-conf-verified")?.classList.contains("is-active") ? "verified" : "holistic";
    verifiedSources.setFilter({
      visible: Boolean($("toggle-verified-sources")?.checked ?? true),
      status: $("filter-source-status")?.value || "all",
      confidence: initialConfMode,
      year: currentYear,
      activeContaminants: initialContams,
    });
    verifiedSources
      .load()
      .then(() => {
        markGateStep("sources", "done");
      })
      .catch((err) => {
        console.warn("[app] Failed to load verified sources:", err);
        if (countEls.verifiedSources) countEls.verifiedSources.textContent = "—";
        markDataUnavailable();
        markGateStep("sources", "error");
      });

    // 3. Cursor & tap concentration readout on Leaflet map
    waterMap.map.on("mousemove", (e) => {
      if (!e?.latlng) return;
      pendingCursorLatLng = e.latlng;
      if (cursorRaf !== null) return;
      cursorRaf = requestAnimationFrame(() => {
        cursorRaf = null;
        if (pendingCursorLatLng) {
          cursorPinned = false;
          renderCursorReadout(pendingCursorLatLng);
        }
      });
    });
    waterMap.map.on("mouseout", () => {
      pendingCursorLatLng = null;
      if (!cursorPinned) {
        $("plume-cursor-pill")?.classList.add("is-hidden");
      }
    });
    waterMap.map.on("click", (e) => {
      if (e?.latlng) {
        cursorPinned = true;
        renderCursorReadout(e.latlng);
      }
    });

    // 4. Wire 6 Plume Checkboxes
    for (const id of PLUME_IDS) {
      const cb = $(`toggle-plume-${id}`);
      if (!cb) continue;
      cb.addEventListener("change", () => {
        const activeList = getCheckedContaminants();
        valleyPlumes.setState({ contaminants: activeList });
        verifiedSources.setFilter({ activeContaminants: activeList });
      });
    }

    // 5. Confidence Mode Toggle
    const confBtns = [$("btn-conf-holistic"), $("btn-conf-verified")].filter(Boolean);
    confBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        const mode = btn.getAttribute("data-conf") || "holistic";
        confBtns.forEach((b) => {
          const active = b === btn;
          b.classList.toggle("is-active", active);
          b.setAttribute("aria-pressed", String(active));
        });
        valleyPlumes.setState({ confidence: mode });
        verifiedSources.setFilter({ confidence: mode });
      });
    });

    // 6. Depth Horizon Selector
    const depthBtns = [
      $("btn-depth-ws"),
      $("btn-depth-l1"),
      $("btn-depth-l2"),
      $("btn-depth-l3"),
    ].filter(Boolean);
    depthBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        const depth = btn.getAttribute("data-depth") || "WS";
        depthBtns.forEach((b) => {
          const active = b === btn;
          b.classList.toggle("is-active", active);
          b.setAttribute("aria-pressed", String(active));
        });
        valleyPlumes.setState({ horizon: depth });
      });
    });

    // 7. Scenario Selector & Dewatering GPM buttons
    $("select-valley-scenario")?.addEventListener("change", (e) => {
      applyValleyScenario(e.target.value, { flyToDewatering: true });
    });

    $("dewatering-gpm-group")?.addEventListener("click", (e) => {
      const btn = e.target.closest("button[data-gpm]");
      if (!btn) return;
      setDewateringGpm(Number(btn.getAttribute("data-gpm")) || 0, { syncPlumes: true });
    });

    // 8. Verified Sources & Well-Year Sync Controls
    $("toggle-verified-sources")?.addEventListener("change", (e) => {
      verifiedSources.setFilter({ visible: e.target.checked });
    });
    $("filter-source-status")?.addEventListener("change", (e) => {
      verifiedSources.setFilter({ status: e.target.value });
    });
    $("toggle-sync-wells-year")?.addEventListener("change", (e) => {
      waterMap.setWellPriorityYearFilter(e.target.checked ? currentYear : null);
    });

    // 9. 112-Year Time Scrubber, Play/Pause, and Quick Year Chips
    const yearSlider = $("valley-year-slider");
    yearSlider?.addEventListener("input", () => {
      if (currentScenarioKey === "dewatering") {
        yearSlider.value = "2026";
        return;
      }
      stopScrubberPlayback();
      syncYearToLayers(Number(yearSlider.value), { scrubbing: true });
    });
    yearSlider?.addEventListener("change", () => {
      if (currentScenarioKey === "dewatering") {
        yearSlider.value = "2026";
        return;
      }
      syncYearToLayers(Number(yearSlider.value), { scrubbing: false });
    });

    $("valley-year-chips")?.addEventListener("click", (e) => {
      if (currentScenarioKey === "dewatering") return;
      const btn = e.target.closest("button[data-year]");
      if (!btn || btn.disabled) return;
      stopScrubberPlayback();
      syncYearToLayers(Number(btn.getAttribute("data-year")), { scrubbing: false });
    });

    $("btn-scrubber-play")?.addEventListener("click", () => {
      if (currentScenarioKey === "dewatering") return;
      if (scrubberTimer !== null) {
        stopScrubberPlayback();
        return;
      }
      const btn = $("btn-scrubber-play");
      const minYear = Number($("valley-year-slider")?.min || 1915);
      const maxYr = Number($("valley-year-slider")?.max || 2026);
      if (currentYear >= maxYr) {
        syncYearToLayers(minYear, { scrubbing: false });
      }
      if (btn) {
        btn.textContent = "❚❚";
        btn.setAttribute("aria-pressed", "true");
        btn.setAttribute("aria-label", "Pause timeline");
        btn.classList.add("is-playing");
      }
      scrubberTimer = setInterval(() => {
        const minNow = Number($("valley-year-slider")?.min || 1915);
        const maxNow = Number($("valley-year-slider")?.max || 2026);
        const nextYr = currentYear >= maxNow ? minNow : currentYear + 1;
        syncYearToLayers(nextYr, { scrubbing: false });
      }, 340);
    });

    // 10. Top-Right Transect & 3D Modal Buttons (strict <760px guard on transect!)
    $("btn-draw-transect")?.addEventListener("click", async () => {
      if (isPhoneViewport()) return;
      const modal = await ensureTransectModal();
      modal?.toggleDrawMode();
    });
    $("btn-open-presets")?.addEventListener("click", async () => {
      if (isPhoneViewport()) return;
      const modal = await ensureTransectModal();
      modal?.openPreset();
    });
    $("btn-open-3d-modal")?.addEventListener("click", () => {
      open3DSubsurfaceModal();
    });
    $("btn-close-3d-modal")?.addEventListener("click", close3DSubsurfaceModal);
    $("subsurface-3d-modal")?.addEventListener("click", (e) => {
      if (e.target === $("subsurface-3d-modal")) close3DSubsurfaceModal();
    });

    // 11. Collapsible Custom Particle Drop (flow_overlay.js)
    const flowToggleStreamlines = $("toggle-flow-streamlines");
    const flowTogglePlume = $("toggle-flow-plume");
    const flowCountStreamlines = $("count-flow-streamlines");
    const flowCountPlume = $("count-flow-plume");
    const flowScenarioSelect = $("select-flow-scenario");
    const flowDropBtn = $("btn-flow-drop");
    const flowContaminantSelect = $("select-flow-contaminant");
    const flowLevelSelect = $("select-flow-level");
    const flowDepthWrap = $("flow-depth-wrap");
    const flowDepthInput = $("input-flow-depth");
    const flowTimelineSlot = $("flow-timeline-slot");
    const flowReadoutEl = $("flow-readout");

    function handleImpactedWellClick(well) {
      if (!well) return;
      closeMobileRail();
      waterMap.flyToLatLng(well.lat, well.lon, 15);
      waterMap.highlightPoint([well.lat, well.lon]);
      const fullProps = waterMap.findWellPropsById(well.id);
      inspector.showWell(
        fullProps || {
          id: well.id,
          wr_number: well.id,
          address: well.address,
          uses: well.uses,
          total_depth_ft: well.total_depth_ft,
          static_water_level_ft: well.static_water_level_ft,
          yield_gpm: well.yield_gpm,
        }
      );
    }

    const flowReadout = createFlowReadout(flowReadoutEl, {
      onWellClick: handleImpactedWellClick,
      maxWells: 8,
      compact: true,
    });

    function updateFlowReadout(sim, frame, impacted, { force = false } = {}) {
      const st = flowStore.getState();
      if (flowCountStreamlines) {
        flowCountStreamlines.textContent = st.streamlinesEnabled ? (flowFieldLoading ? "…" : "On") : "Off";
      }
      if (!st.plumeEnabled) {
        if (flowCountPlume) flowCountPlume.textContent = "Off";
        flowReadout.clear();
        return;
      }
      if (flowFieldLoading && !loadedFlowField) {
        if (flowCountPlume) flowCountPlume.textContent = "…";
        flowReadout.clear("Loading Jackson Hole Darcy flow grid…");
        return;
      }
      if (flowFieldError && !loadedFlowField) {
        if (flowCountPlume) flowCountPlume.textContent = "err";
        flowReadout.clear(`Unable to load flow field (${flowFieldError.message || "network error"}).`);
        return;
      }
      if (!sim) return;
      if (!sim.valid) {
        if (flowCountPlume) flowCountPlume.textContent = "0 wells";
        flowReadout.render({ sim, state: st, force });
        return;
      }
      const count = impacted?.count ?? 0;
      if (flowCountPlume) flowCountPlume.textContent = `${count} well${count === 1 ? "" : "s"}`;
      flowReadout.render({ sim, frame, impacted, state: st, force });
    }

    function triggerFlowFieldLoad() {
      if (loadedFlowField) return;
      updateFlowReadout(null, null, null, { force: true });
      ensureFlowField().catch(() => {
        updateFlowReadout(null, null, null, { force: true });
        showToast("Failed to load groundwater flow field.");
      });
    }

    mapFlowOverlay = createMapFlowOverlay({
      map: waterMap.map,
      flowStore,
      getFlowField: () => loadedFlowField,
      getWellIndex: () => loadedWellIndex,
      onWellClick: handleImpactedWellClick,
      onPlumeUpdate: ({ sim, frame, impacted }) => updateFlowReadout(sim, frame, impacted),
    });
    mapFlowOverlay.setActive(currentView === "explore");

    function syncFlowControlsFromStore(st) {
      if (flowToggleStreamlines) flowToggleStreamlines.checked = Boolean(st.streamlinesEnabled);
      if (flowTogglePlume) flowTogglePlume.checked = Boolean(st.plumeEnabled);
      if (flowScenarioSelect) {
        const hasOpt = Array.from(flowScenarioSelect.options).some((o) => o.value === st.scenarioId);
        flowScenarioSelect.value = hasOpt ? st.scenarioId : "custom";
      }
      if (flowDropBtn) {
        flowDropBtn.classList.toggle("is-active", Boolean(st.pickMode));
        flowDropBtn.setAttribute("aria-pressed", String(Boolean(st.pickMode)));
        flowDropBtn.textContent = st.pickMode ? "Click Map…" : "Drop on Map";
      }
      waterMap.setPlumePickMode(Boolean(st.pickMode));
      if (flowContaminantSelect) flowContaminantSelect.value = st.contaminantId || "nitrate";
      if (flowLevelSelect) flowLevelSelect.value = st.releaseLevel || "surface_4ft";
      flowDepthWrap?.classList.toggle("is-hidden", st.releaseLevel !== "deep_custom");
      if (flowDepthInput && document.activeElement !== flowDepthInput) {
        flowDepthInput.value = String(Math.round(Number(st.customDepthFt) || 20));
      }
    }

    attachFlowPlaybackClock(flowStore, { baseFullCycleSec: 36 });
    if (flowTimelineSlot) {
      mountFlowTimeline(flowTimelineSlot, flowStore, { compact: true, onInteract: triggerFlowFieldLoad });
    }

    flowStore.subscribe((next, _prev, changedKeys) => {
      syncFlowControlsFromStore(next);
      if ((next.streamlinesEnabled || next.plumeEnabled) && !loadedFlowField) triggerFlowFieldLoad();
      if (
        (!next.plumeEnabled && changedKeys.includes("plumeEnabled")) ||
        (changedKeys.includes("streamlinesEnabled") && !next.plumeEnabled)
      ) {
        updateFlowReadout(null, null, null, { force: true });
      } else if (changedKeys.includes("playing") && !next.playing && next.plumeEnabled) {
        const sim = mapFlowOverlay.getCurrentSimulation();
        if (sim) {
          updateFlowReadout(sim, sim.getFrameAtDay(next.timeDays), mapFlowOverlay.getImpactedSummary(), { force: true });
        }
      }
    });
    syncFlowControlsFromStore(flowStore.getState());

    flowToggleStreamlines?.addEventListener("change", () => {
      const on = flowToggleStreamlines.checked;
      flowStore.setState({ streamlinesEnabled: on });
      if (on) triggerFlowFieldLoad();
    });
    flowTogglePlume?.addEventListener("change", () => {
      const on = flowTogglePlume.checked;
      const cur = flowStore.getState();
      flowStore.setState({ plumeEnabled: on, pickMode: on ? cur.pickMode : false, playing: on ? cur.playing : false });
      if (on) triggerFlowFieldLoad();
    });
    flowScenarioSelect?.addEventListener("change", () => {
      const val = flowScenarioSelect.value;
      if (val === "custom") {
        flowStore.setState({ scenarioId: "custom", plumeEnabled: true, pickMode: true, playing: false });
        triggerFlowFieldLoad();
        closeMobileRail();
        showToast("Click anywhere on the map to drop a contaminant plume.");
        return;
      }
      if (flowStore.applyScenario(val)) {
        const st = flowStore.getState();
        triggerFlowFieldLoad();
        waterMap.flyToLatLng(st.lat, st.lon, 13);
      }
    });
    flowDropBtn?.addEventListener("click", () => {
      const cur = flowStore.getState();
      const nextPick = !cur.pickMode;
      flowStore.setState({ pickMode: nextPick, plumeEnabled: nextPick ? true : cur.plumeEnabled, playing: false });
      if (nextPick) {
        triggerFlowFieldLoad();
        closeMobileRail();
        showToast("Click anywhere on the map to drop a contaminant release.");
      }
    });
    flowContaminantSelect?.addEventListener("change", () => {
      flowStore.setState({ contaminantId: flowContaminantSelect.value, plumeEnabled: true });
      triggerFlowFieldLoad();
    });
    flowLevelSelect?.addEventListener("change", () => {
      flowStore.setState({ releaseLevel: flowLevelSelect.value, plumeEnabled: true });
      triggerFlowFieldLoad();
    });
    if (flowDepthInput) {
      const applyDepth = () => {
        const val = Number(flowDepthInput.value);
        if (!Number.isFinite(val)) return;
        flowStore.setState({ customDepthFt: Math.max(4, Math.min(500, val)), plumeEnabled: true });
        triggerFlowFieldLoad();
      };
      flowDepthInput.addEventListener("change", applyDepth);
      flowDepthInput.addEventListener("input", applyDepth);
    }

    // 12. Existing Water Quality, Wells, Geology & Basemap Layers
    const LAZY_LAYERS = {
      gwLevels: [loadGwLevels, "setGwLevelsData", null],
      springs: [loadSprings, "setSpringsData", "springs"],
      detailed: [loadDetailedGeol, "setDetailedData", "detailed geology"],
      bedrock: [loadBedrockGeol, "setBedrockData", "bedrock geology"],
      surficial: [loadSurficialGeol, "setSurficialData", "surficial geology"],
      aquifers: [loadAquifers, "setAquifersData", "aquifers"],
      landslides: [loadLandslides, "setLandslidesData", "landslides"],
    };

    const lazyLoaded = new Set();
    async function ensureLazyLayer(key) {
      const spec = LAZY_LAYERS[key];
      if (!spec || lazyLoaded.has(key)) return;
      const [loader, setterName, label] = spec;
      const countEl = countEls[key];
      lazyLoaded.add(key);
      if (countEl) countEl.textContent = "…";
      try {
        waterMap[setterName](await loader());
      } catch {
        lazyLoaded.delete(key);
        if (countEl) countEl.textContent = "err";
        if (label) showToast(`Failed to load ${label} layer.`);
      }
    }

    const GEOL_LAYER_BINDINGS = [
      ["toggle-geol-unified", "unifiedGeol"],
      ["toggle-ngmdb-24k", "ngmdb24k"],
      ["toggle-ngmdb-63k", "ngmdb63k"],
      ["toggle-geol-detailed", "detailed"],
      ["toggle-geol-bedrock", "bedrock"],
      ["toggle-geol-surficial", "surficial"],
      ["toggle-aquifers", "aquifers"],
      ["toggle-faults", "faults"],
      ["toggle-landslides", "landslides"],
    ];
    const GEOL_LAYER_SET = new Set(GEOL_LAYER_BINDINGS.map(([, k]) => k));
    let savedGeolIds = ["toggle-geol-unified", "toggle-faults"];

    const btnToggleGeology = $("btn-toggle-geology");
    const cbGeologyQuick = $("toggle-geology-quick");

    function isAnyGeologyVisible() {
      return GEOL_LAYER_BINDINGS.some(([elId]) => Boolean($(elId)?.checked));
    }

    function syncGeologyQuickUI() {
      const on = isAnyGeologyVisible();
      if (btnToggleGeology) {
        btnToggleGeology.classList.toggle("is-active", on);
        btnToggleGeology.setAttribute("aria-pressed", String(on));
        btnToggleGeology.textContent = on ? "Geology: On" : "Geology: Off";
      }
      if (cbGeologyQuick) cbGeologyQuick.checked = on;
    }

    function setAllGeologyVisible(show) {
      if (!show) {
        const active = GEOL_LAYER_BINDINGS.filter(([elId]) => Boolean($(elId)?.checked)).map(([elId]) => elId);
        if (active.length) savedGeolIds = active;
        for (const [elId, layerKey] of GEOL_LAYER_BINDINGS) {
          const cb = $(elId);
          if (cb) cb.checked = false;
          waterMap.setLayerVisible(layerKey, false);
        }
      } else {
        const toRestore = savedGeolIds.length ? savedGeolIds : ["toggle-geol-unified", "toggle-faults"];
        for (const [elId, layerKey] of GEOL_LAYER_BINDINGS) {
          if (!toRestore.includes(elId)) continue;
          const cb = $(elId);
          if (cb) cb.checked = true;
          waterMap.setLayerVisible(layerKey, true);
          if (LAZY_LAYERS[layerKey]) ensureLazyLayer(layerKey);
        }
      }
      syncGeologyQuickUI();
    }

    btnToggleGeology?.addEventListener("click", () => {
      setAllGeologyVisible(!isAnyGeologyVisible());
    });
    cbGeologyQuick?.addEventListener("change", () => {
      setAllGeologyVisible(Boolean(cbGeologyQuick.checked));
    });

    for (const [elId, layerKey] of [
      ["toggle-wqp", "wqp"],
      ["toggle-impaired", "impaired"],
      ["toggle-usgs-live", "usgsLive"],
      ["toggle-wells", "wells"],
      ["toggle-gw-levels", "gwLevels"],
      ["toggle-springs", "springs"],
      ...GEOL_LAYER_BINDINGS,
    ]) {
      const cb = $(elId);
      if (!cb) continue;
      cb.addEventListener("change", () => {
        waterMap.setLayerVisible(layerKey, cb.checked);
        if (cb.checked && LAZY_LAYERS[layerKey]) ensureLazyLayer(layerKey);
        if (GEOL_LAYER_SET.has(layerKey)) syncGeologyQuickUI();
      });
    }
    syncGeologyQuickUI();

    const wqpSelect = $("filter-wqp-param");
    const wqpScaleNote = $("wqp-scale-note");
    if (wqpScaleNote) wqpScaleNote.textContent = waterMap.WQP_PARAM_SCALE_NOTES.all || "";
    wqpSelect?.addEventListener("change", () => {
      if (wqpScaleNote) wqpScaleNote.textContent = waterMap.setWqpParamFilter(wqpSelect.value);
    });

    $("filter-well-use")?.addEventListener("change", (e) => waterMap.setWellFilters({ use: e.target.value }));
    $("filter-well-depth")?.addEventListener("change", (e) => waterMap.setWellFilters({ depth: e.target.value }));

    const opacitySlider = $("slider-geol-opacity");
    const opacityVal = $("geol-opacity-val");
    opacitySlider?.addEventListener("input", () => {
      const pct = Number(opacitySlider.value);
      if (opacityVal) opacityVal.textContent = `${pct}%`;
      waterMap.setGeologyOpacity(pct / 100);
    });

    const basemapBtns = Array.from(document.querySelectorAll(".basemap-btn"));
    basemapBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        waterMap.setBasemap(btn.getAttribute("data-basemap") || "light");
        basemapBtns.forEach((b) => {
          const active = b === btn;
          b.classList.toggle("is-active", active);
          b.setAttribute("aria-pressed", String(active));
        });
      });
    });

    // 13. Bootstrap default Explorer overlays (NO wells_3d.json — stays < 1.0 MiB initial gzip!)
    (async () => {
      const [legend, unitCatalog] = await Promise.all([
        fetchJson("data/geology_legend.json").catch(() => null),
        loadUnitCatalog().catch(() => null),
      ]);
      if (unitCatalog) waterMap.setGeologyUnitCatalog?.(unitCatalog);
      if (legend) {
        waterMap.setLegendColorMap(legend);
        renderGeologyLegend($("geol-legend-container"), legend);
      } else {
        const legEl = $("geol-legend-container");
        if (legEl) legEl.innerHTML = `<p class="micro-note">Legend file not available.</p>`;
      }

      waterMap.setLayerVisible("unifiedGeol", Boolean($("toggle-geol-unified")?.checked));
      waterMap.setLayerVisible("faults", Boolean($("toggle-faults")?.checked));
      waterMap.setLayerVisible("ngmdb24k", Boolean($("toggle-ngmdb-24k")?.checked));

      const loadUsgsLive = async () => {
        try {
          return await fetchJson("api/usgs-live");
        } catch {
          const [snapRaw, ogcRaw] = await Promise.all([
            fetchJson("data/usgs_live_snapshot.json").catch(() => null),
            fetchDirectUsgsOgc().catch(() => null),
          ]);
          const normalizedSnap = normalizeUsgsSnapshot(snapRaw);
          if (ogcRaw) {
            const merged = mergeUsgsOgcDirect(ogcRaw, normalizedSnap);
            if (merged && merged.sites.length) return merged;
          }
          if (normalizedSnap.sites.length) return normalizedSnap;
          throw new Error("USGS feed unavailable");
        }
      };

      const jobs = [
        loadWqpStations()
          .then((d) => waterMap.setWqpData(d))
          .catch(() => {
            if (countEls.wqp) countEls.wqp.textContent = "—";
          }),
        loadImpairedStreams()
          .then((d) => waterMap.setImpairedStreamsData(d))
          .catch(() => {
            if (countEls.impaired) countEls.impaired.textContent = "—";
          }),
        loadUsgsLive()
          .then((payload) => {
            waterMap.setUsgsLiveData(payload);
            const noteEl = $("usgs-status-note");
            if (noteEl) {
              if (payload.source === "live-direct") {
                noteEl.textContent = `Live USGS OGC (direct · ${fmtTimestamp(payload.fetched_at)})`;
              } else if (payload.source === "live") {
                noteEl.textContent = `Live USGS OGC (${fmtTimestamp(payload.fetched_at)})`;
              } else {
                noteEl.textContent = `Cached snapshot (${fmtTimestamp(payload.fetched_at)})`;
              }
            }
          })
          .catch(() => {
            const noteEl = $("usgs-status-note");
            if (noteEl) noteEl.textContent = "USGS feed unavailable";
          }),
        fetchJson("data/wells.geojson")
          .then((d) => {
            waterMap.setWellsData(d);
            markGateStep("wells", "done");
          })
          .catch(() => {
            if (countEls.wells) countEls.wells.textContent = "—";
            markGateStep("wells", "error");
          }),
        fetchJson("data/wells_summary.json")
          .then((s) => renderWellsSummary($("wells-summary-container"), s))
          .catch(() => {
            const el = $("wells-summary-container");
            if (el) el.innerHTML = `<p class="micro-note">Summary unavailable.</p>`;
          }),
        loadFaults()
          .then((d) => waterMap.setFaultsData(d))
          .catch(() => {
            if (countEls.faults) countEls.faults.textContent = "—";
          }),
      ];

      if ($("toggle-gw-levels")?.checked) jobs.push(ensureLazyLayer("gwLevels"));
      await Promise.allSettled(jobs);
    })();
  }

  // ---- Cross-Tab Explorer Deep-Link Handler ----

  function openExplore(opts = {}) {
    setActiveView("explore", { updateHash: true });
    ensureExplorerInitialized();

    const {
      contaminants = null,
      focusArea = null,
      center = null,
      zoom = null,
      bbox = null,
      scenario = null,
      scenarioId = null,
      variantId = null,
      year = null,
      showWells = false,
      showSources = false,
      openCrossSection = false,
      transectPreset = null,
      dropPlume = false,
    } = opts || {};

    const scenKey = scenarioId ? String(scenarioId).trim() : null;
    const scenPreset = scenKey ? SCENARIO_EXPLORE_PRESETS[scenKey] || null : null;

    const effContaminants =
      Array.isArray(contaminants) && contaminants.length
        ? contaminants
        : scenPreset?.contaminants || null;
    const effFocusArea = focusArea || scenPreset?.focusArea || null;
    const effCenter = center || scenPreset?.center || null;
    const effZoom = zoom ?? scenPreset?.zoom ?? null;

    if (Array.isArray(effContaminants) && effContaminants.length) {
      setCheckedContaminants(effContaminants);
      const checked = getCheckedContaminants();
      valleyPlumes?.setState({ contaminants: checked });
      verifiedSources?.setFilter({ activeContaminants: checked });
    }

    if (scenario) {
      applyValleyScenario(scenario, { flyToDewatering: !effCenter && !bbox && !effFocusArea });
    }

    if (year != null && Number.isFinite(Number(year))) {
      syncYearToLayers(Number(year), { scrubbing: false });
    }

    if (showWells) {
      const cb = $("toggle-wells");
      if (cb && !cb.checked) {
        cb.checked = true;
        waterMap?.setLayerVisible("wells", true);
      }
    }

    if (showSources) {
      const cb = $("toggle-verified-sources");
      if (cb && !cb.checked) {
        cb.checked = true;
        verifiedSources?.setFilter({ visible: true });
      }
    }

    if (focusSelect && effFocusArea) {
      const hasOpt = Array.from(focusSelect.options).some((o) => o.value === effFocusArea);
      focusSelect.value = hasOpt ? effFocusArea : "all";
    }

    requestAnimationFrame(() => {
      waterMap?.invalidateSize();
      if (bbox) {
        waterMap?.flyToArea({ bbox });
      } else if (effCenter) {
        waterMap?.flyToArea({ center: effCenter, zoom: effZoom || 13 });
      } else if (effFocusArea && FOCUS_AREAS[effFocusArea]) {
        waterMap?.flyToArea(effFocusArea);
      }

      if (openCrossSection && !isPhoneViewport()) {
        ensureTransectModal().then((m) => m?.openPreset(transectPreset || null));
      }

      if (scenKey) {
        const flowTargetId = scenPreset?.flowScenarioId ?? scenKey;
        const det = $("flow-model-details");
        if (det) det.open = true;
        loadRiskSimulations()
          .then((simData) => {
            const applied = flowTargetId ? flowStore.applyScenario(flowTargetId) : false;
            if (applied) {
              if (variantId && typeof flowStore.applyVariant === "function") {
                flowStore.applyVariant(variantId);
              }
              flowStore.setState({ plumeEnabled: true, streamlinesEnabled: true, pickMode: false });
              const st = flowStore.getState();
              ensureFlowField().catch(() => null);
              if (!effCenter && Number.isFinite(st.lat) && Number.isFinite(st.lon)) {
                waterMap?.flyToLatLng(st.lat, st.lon, 13);
              }
              const scenObj = simData?.scenarios?.find((s) => s.id === flowTargetId);
              showToast(`Simulating ${scenObj?.short_label || scenObj?.label || scenKey} in Explorer.`);
            } else if (Array.isArray(effCenter) && effCenter.length >= 2) {
              flowStore.dropAt(effCenter[0], effCenter[1], {
                scenarioId: "custom",
                contaminantId: Array.isArray(effContaminants) && effContaminants[0] ? effContaminants[0] : "nitrate",
                releaseLevel: "surface_4ft",
                plumeEnabled: true,
                streamlinesEnabled: true,
                pickMode: false,
              });
              ensureFlowField().catch(() => null);
              showToast(`Highlighted ${scenKey.replaceAll("_", " ")} in Explorer.`);
            }
          })
          .catch(() => null);
      } else if (dropPlume && Array.isArray(effCenter) && effCenter.length >= 2) {
        const det = $("flow-model-details");
        if (det) det.open = true;
        flowStore.dropAt(effCenter[0], effCenter[1], {
          scenarioId: "custom",
          contaminantId: Array.isArray(effContaminants) && effContaminants[0] ? effContaminants[0] : "ecoli",
          releaseLevel: "surface_4ft",
          plumeEnabled: true,
          streamlinesEnabled: true,
          pickMode: false,
        });
        ensureFlowField().catch(() => null);
        showToast("Dropped screening plume on map.");
      }
    });
  }

  // ---- Home, Posts & Wiki Views ----

  let homeRendered = false;
  let homeSummaryRequested = false;
  let dataUnavailable = false;
  let mapDataNoticeEl = null;

  function showMapDataNotice() {
    const stage = $("map-stage");
    if (!stage || mapDataNoticeEl) return;
    const el = document.createElement("div");
    el.className = "map-data-notice";
    el.setAttribute("role", "status");
    el.innerHTML = `
      <div class="map-data-notice-text">
        <strong>Model datasets not hosted on this code preview.</strong>
        Large 3D plume binaries (<code>data/</code>) are excluded from GitHub; basemap and town labels work here, and the full explainer is available offline.
      </div>
      <div class="map-data-notice-actions">
        <button type="button" class="btn-action btn-action-sm" data-notice-hiw="1">How the Model Works →</button>
        <button type="button" class="btn-link" data-notice-close="1" aria-label="Dismiss notice">Dismiss</button>
      </div>
    `;
    el.addEventListener("click", (ev) => {
      if (ev.target.closest?.("[data-notice-hiw]")) {
        setActiveView("wiki", { wikiSection: "how-it-works", updateHash: true });
      } else if (ev.target.closest?.("[data-notice-close]")) {
        el.remove();
        mapDataNoticeEl = null;
      }
    });
    stage.appendChild(el);
    mapDataNoticeEl = el;
  }

  function markDataUnavailable() {
    if (dataUnavailable) return;
    dataUnavailable = true;
    if (typeof document !== "undefined") {
      document.documentElement.dataset.dataUnavailable = "1";
    }
    if (homeRendered) renderHomeWithSummary();
    const statsEl = $("valley-year-stats");
    if (statsEl && /Loading 112-year/i.test(statsEl.textContent || "")) {
      statsEl.textContent = "Datasets not hosted on this preview · see How the Model Works";
    }
    if (currentView === "explore") showMapDataNotice();
  }

  function renderHomeWithSummary() {
    renderHomePage($("home-root"), {
      summary: valleySummaryCache,
      dataUnavailable,
      onOpenExplore: (opts) => openExplore(opts),
      onOpenPost: (slug) => setActiveView("posts", { postSlug: slug || "all", updateHash: true }),
      onOpenWiki: (sec) => setActiveView("wiki", { wikiSection: sec || "how-it-works", updateHash: true }),
    });
  }
  function ensureHomeRendered() {
    if (!homeRendered) {
      homeRendered = true;
      renderHomeWithSummary();
    }
    if (!valleySummaryCache && !homeSummaryRequested) {
      homeSummaryRequested = true;
      loadValleySummary()
        .then((sum) => {
          if (sum) {
            valleySummaryCache = sum;
            renderHomeWithSummary();
          }
        })
        .catch(() => {
          markDataUnavailable();
        });
    }
  }

  const postsView = createPostsView($("posts-root"), {
    loadPfasStory,
    loadMf6Pfas3d,
    loadGpuPfas3d,
    loadEcoliStory,
    loadGpuFishCreek,
    loadGpuSouthPark,
    loadGpuJacksonBenzene,
    onOpenExplore: (opts) => openExplore(opts),
    onOpenWiki: (sec) => setActiveView("wiki", { wikiSection: sec || "how-it-works", updateHash: true }),
    onPostChange: (slug) => {
      const nextHash = slug && slug !== "all" ? `#posts/${encodeURIComponent(slug)}` : "#posts";
      if (window.location.hash !== nextHash) {
        window.history.replaceState(null, "", nextHash);
      }
    },
  });

  const wikiView = createWikiView($("wiki-root"), {
    loadBriefing,
    loadDocsSynthesis,
    loadRiskSimulations,
    loadPublicRecordsGuide,
    loadValleySummary,
    loadDeployManifest,
    onOpenExplore: (opts) => openExplore(opts),
    onOpenPost: (slug) => setActiveView("posts", { postSlug: slug || "all", updateHash: true }),
    onSectionChange: (sec) => {
      const nextHash = sec ? `#wiki/${encodeURIComponent(sec)}` : "#wiki";
      if (window.location.hash !== nextHash) {
        window.history.replaceState(null, "", nextHash);
      }
    },
  });

  // ---- View Switching & Hash Sync ----

  function setActiveView(
    viewName,
    {
      updateHash = true,
      postSlug = null,
      wikiSection = null,
      openTransect = false,
      open3d = false,
    } = {}
  ) {
    const targetView = VALID_VIEWS.includes(viewName) ? viewName : "home";
    currentView = targetView;
    const isExplore = targetView === "explore";
    const isPosts = targetView === "posts";
    const isWiki = targetView === "wiki";
    const isHome = targetView === "home";

    for (const key of VALID_VIEWS) {
      const active = key === targetView;
      views[key]?.classList.toggle("is-hidden", !active);
      tabs[key]?.classList.toggle("is-active", active);
      tabs[key]?.setAttribute("aria-selected", String(active));
    }

    btnLayers?.classList.toggle("is-hidden", !isExplore);
    document.body.classList.toggle("is-non-map", !isExplore);

    if (!isExplore) {
      stopScrubberPlayback();
      closeMobileRail();
      close3DSubsurfaceModal();
      mapFlowOverlay?.setActive(false);
      if (flowStore.getState().pickMode) flowStore.setState({ pickMode: false });
    }
    if (isPosts && postSlug) {
      postsView.selectPost(postSlug, { notifyParent: false });
    }
    if (isWiki && wikiSection) {
      wikiView.selectSection(wikiSection, { notifyParent: false });
    }

    postsView.setActive(isPosts);
    wikiView.setActive(isWiki);

    if (updateHash) {
      let nextHash = `#${targetView}`;
      if (isPosts) {
        const slug = postSlug || postsView.getActivePost();
        nextHash = slug && slug !== "all" ? `#posts/${encodeURIComponent(slug)}` : "#posts";
      } else if (isWiki) {
        const sec = wikiSection || wikiView.getActiveSection();
        nextHash = sec ? `#wiki/${encodeURIComponent(sec)}` : "#wiki";
      }
      if (window.location.hash !== nextHash) {
        window.history.replaceState(null, "", nextHash);
      }
    }

    if (isHome) {
      ensureHomeRendered();
    } else if (isExplore) {
      ensureExplorerInitialized();
      if (dataUnavailable) showMapDataNotice();
      requestAnimationFrame(() => {
        waterMap?.invalidateSize();
        mapFlowOverlay?.setActive(true);
        if (openTransect && !isPhoneViewport()) {
          ensureTransectModal().then((m) => m?.openPreset());
        }
        if (open3d) {
          open3DSubsurfaceModal();
        }
      });
    }
  }

  // ---- Topbar & Global Event Listeners ----

  for (const key of VALID_VIEWS) {
    tabs[key]?.addEventListener("click", () => setActiveView(key, { updateHash: true }));
  }

  focusSelect?.addEventListener("change", () => {
    const val = focusSelect.value;
    if (!FOCUS_AREAS[val]) return;
    openExplore({ focusArea: val });
    closeMobileRail();
  });

  btnLayers?.addEventListener("click", () => {
    if (layerRail?.classList.contains("is-open")) {
      closeMobileRail();
    } else {
      if (currentView !== "explore") setActiveView("explore", { updateHash: true });
      openMobileRail();
    }
  });
  btnCloseRail?.addEventListener("click", closeMobileRail);
  railBackdrop?.addEventListener("click", closeMobileRail);

  window.addEventListener("hashchange", () => {
    const route = parseHashRoute();
    if (route.view === "explore" && route.scenarioId) {
      openExplore({ scenarioId: route.scenarioId });
      return;
    }
    setActiveView(route.view, {
      updateHash: false,
      postSlug: route.postSlug || null,
      wikiSection: route.wikiSection || null,
      openTransect: Boolean(route.openTransect),
      open3d: Boolean(route.open3d),
    });
  });

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      if (subsurface3DModalOpen) {
        close3DSubsurfaceModal();
        return;
      }
      if (flowStore.getState().pickMode) flowStore.setState({ pickMode: false });
      closeMobileRail();
      inspector.hide();
    }
  });

  // Boot initial route (default: #home when data/ exists; auto-route bare URL to #wiki/how-it-works on code-only preview)
  const hadInitialHash = Boolean(window.location.hash);
  const initialRoute = parseHashRoute();
  if (initialRoute.view === "explore" && initialRoute.scenarioId) {
    openExplore({ scenarioId: initialRoute.scenarioId });
  } else {
    setActiveView(initialRoute.view, {
      updateHash: hadInitialHash,
      postSlug: initialRoute.postSlug || null,
      wikiSection: initialRoute.wikiSection || null,
      openTransect: Boolean(initialRoute.openTransect),
      open3d: Boolean(initialRoute.open3d),
    });
    if (!hadInitialHash && initialRoute.view === "home") {
      loadValleySummary().catch(() => {
        markDataUnavailable();
        if (currentView === "home" && !window.location.hash) {
          setActiveView("wiki", { wikiSection: "how-it-works", updateHash: true });
        }
      });
    }
  }
}

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", init);
} else {
  init();
}
