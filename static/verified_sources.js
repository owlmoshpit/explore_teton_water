// Verified Contamination Sources Layer for Leaflet (Canvas-accelerated for tablet speed)
// Renders WYDEQ / EPA / County verified point sources color-coded by regulatory category
// with temporal LUST resolution awareness, geothermal Class V UIC filtering, and contaminant syncing.

import { esc, fetchJson } from "./shared.js";

export const SOURCE_CATEGORIES = Object.freeze({
  pfas: Object.freeze({
    id: "pfas",
    label: "PFAS / AFFF Site",
    shortLabel: "PFAS",
    color: "#2b5c8f",
    stroke: "#ffffff",
    radius: 6.4,
    weight: 1.8,
    defaultContaminants: ["pfas"],
  }),
  lust_open: Object.freeze({
    id: "lust_open",
    label: "Active LUST (Open Release)",
    shortLabel: "LUST Open",
    color: "#8c2d52",
    stroke: "#ffffff",
    radius: 5.8,
    weight: 1.6,
    defaultContaminants: ["benzene"],
  }),
  lust_resolved: Object.freeze({
    id: "lust_resolved",
    label: "Resolved LUST (NFA / Closed)",
    shortLabel: "LUST Closed",
    color: "#a8778a",
    stroke: "#ffffff",
    radius: 4.3,
    weight: 1.1,
    dashArray: "2 2",
    defaultContaminants: ["benzene"],
  }),
  ust: Object.freeze({
    id: "ust",
    label: "Underground Storage Tank (UST)",
    shortLabel: "UST",
    color: "#7a5e52",
    stroke: "#ffffff",
    radius: 4.1,
    weight: 1.1,
    defaultContaminants: ["benzene"],
  }),
  uic: Object.freeze({
    id: "uic",
    label: "Class V Injection Well (UIC)",
    shortLabel: "UIC",
    color: "#b8821c",
    stroke: "#ffffff",
    radius: 5.0,
    weight: 1.3,
    defaultContaminants: ["nitrate", "ammonia", "ecoli"],
  }),
  vrp: Object.freeze({
    id: "vrp",
    label: "WYDEQ Remediation / VRP",
    shortLabel: "VRP",
    color: "#6b3f73",
    stroke: "#ffffff",
    radius: 5.8,
    weight: 1.6,
    defaultContaminants: ["benzene", "pfas", "nitrate"],
  }),
  wypdes: Object.freeze({
    id: "wypdes",
    label: "WYPDES Permitted Discharge",
    shortLabel: "WYPDES",
    color: "#1d7a74",
    stroke: "#ffffff",
    radius: 5.2,
    weight: 1.4,
    defaultContaminants: ["nitrate", "ammonia", "ecoli"],
  }),
  golf: Object.freeze({
    id: "golf",
    label: "Golf Course / Turf Facility",
    shortLabel: "Golf",
    color: "#4a7342",
    stroke: "#ffffff",
    radius: 5.4,
    weight: 1.4,
    defaultContaminants: ["nitrate", "pesticides"],
  }),
  wwtp: Object.freeze({
    id: "wwtp",
    label: "Wastewater Treatment / Lagoon",
    shortLabel: "WWTP",
    color: "#a84a28",
    stroke: "#ffffff",
    radius: 6.0,
    weight: 1.6,
    defaultContaminants: ["nitrate", "ammonia", "ecoli"],
  }),
});

function extractYear(raw) {
  if (raw === null || raw === undefined || raw === "") return null;
  if (typeof raw === "number" && Number.isFinite(raw)) {
    return raw >= 1900 && raw <= 2100 ? Math.trunc(raw) : null;
  }
  const m = String(raw).match(/\b(19\d{2}|20\d{2})\b/);
  return m ? Number(m[1]) : null;
}

function isResolvedStatusRaw(raw) {
  const s = String(raw || "").trim().toLowerCase();
  if (!s) return false;
  return (
    s === "resolved" ||
    s === "closed" ||
    s === "nfa" ||
    s === "no further action" ||
    s === "remediated" ||
    s === "inactive" ||
    s.includes("closed") ||
    s.includes("resolved") ||
    s.includes("nfa")
  );
}

function normalizeCategory(props) {
  const raw = String(
    props.category || props.source_category || props.type || props.source_type || ""
  )
    .trim()
    .toLowerCase()
    .replace(/[\s-]+/g, "_");

  if (raw in SOURCE_CATEGORIES) return raw;
  if (raw.includes("pfas") || raw.includes("afff") || raw.includes("airport")) return "pfas";
  if (raw.includes("lust") || raw.includes("leaking")) {
    const resolved =
      raw.includes("resolved") ||
      raw.includes("closed") ||
      raw.includes("nfa") ||
      isResolvedStatusRaw(props.status) ||
      Boolean(props.date_resolved || props.resolved_year || props.date_closed);
    return resolved ? "lust_resolved" : "lust_open";
  }
  if (raw === "ust" || raw.includes("storage_tank")) return "ust";
  if (raw.includes("uic") || raw.includes("injection")) return "uic";
  if (raw.includes("vrp") || raw.includes("voluntary_remediation") || raw.includes("brownfield")) return "vrp";
  if (raw.includes("wypdes") || raw.includes("npdes") || raw.includes("discharge")) return "wypdes";
  if (raw.includes("golf") || raw.includes("turf")) return "golf";
  if (raw.includes("wwtp") || raw.includes("wastewater") || raw.includes("sewer") || raw.includes("lagoon")) {
    return "wwtp";
  }
  return "uic";
}

function detectGeothermal(props, category) {
  if (props.is_geothermal === true || props.geothermal === true) return true;
  if (props.is_geothermal === false || props.geothermal === false) return false;
  if (category !== "uic") return false;
  const hay = [
    props.subtype,
    props.uic_type,
    props.uic_class,
    props.well_type,
    props.facility_type,
    props.description,
    props.name,
    props.site_name,
  ]
    .filter(Boolean)
    .join(" ");
  return /geothermal|heat\s*pump|ground[\s-]*source|closed[\s-]*loop\s*heat/i.test(hay);
}

function extractContaminants(props, category) {
  const raw = props.contaminants ?? props.contaminant_ids ?? props.contaminant;
  const list = [];
  if (Array.isArray(raw)) {
    for (const item of raw) {
      const k = String(item || "").trim().toLowerCase();
      if (k) list.push(k);
    }
  } else if (typeof raw === "string" && raw.trim()) {
    for (const part of raw.split(/[;,|/]+/)) {
      const k = part.trim().toLowerCase();
      if (k) list.push(k);
    }
  }
  if (list.length) return list;
  const def = SOURCE_CATEGORIES[category];
  return def ? def.defaultContaminants.slice() : [];
}

function markHandled(e) {
  if (e && e.originalEvent) {
    e.originalEvent._waterMapHandled = true;
  }
  if (typeof L !== "undefined" && L.DomEvent) {
    L.DomEvent.stopPropagation(e);
  }
}

export function createVerifiedSourcesLayer({
  map = null,
  pane = "verifiedSourcesPane",
  paneZIndex = 450,
  url = "data/verified_sources.geojson",
  onSelectSource = null,
  onCountsChange = null,
} = {}) {
  let attachedMap = null;
  let canvasRenderer = null;
  let layerGroup = null;
  let loadPromise = null;
  let rawGeojson = null;
  let normalizedFeatures = [];

  const filter = {
    visible: true,
    status: "all", // "all" | "active" | "resolved"
    confidence: "holistic", // "holistic" | "verified"
    hideGeothermal: true,
    year: 2026,
    activeContaminants: null, // Set<string> | null
    categories: null, // Set<string> | null (optional explicit category whitelist)
    filterByContaminant: false, // false = dim non-matching; true = hide non-matching
    hideResolvedAfterYear: false, // false = dim resolved LUSTs after date_resolved; true = hide
  };

  let lastCounts = {
    total: 0,
    visible: 0,
    active: 0,
    resolved: 0,
    geothermalHidden: 0,
    estimatedHidden: 0,
    byCategory: {},
  };

  function ensurePaneAndGroup(targetMap) {
    if (!targetMap || typeof L === "undefined") return;
    let paneEl = targetMap.getPane(pane);
    if (!paneEl) {
      paneEl = targetMap.createPane(pane);
      paneEl.style.zIndex = String(paneZIndex);
    }
    if (!canvasRenderer) {
      canvasRenderer = L.canvas({ pane, padding: 0.5 });
    }
    if (!layerGroup) {
      layerGroup = L.layerGroup();
    }
  }

  function normalizeFeatures(geojson) {
    const feats = Array.isArray(geojson?.features) ? geojson.features : [];
    const out = [];
    for (let i = 0; i < feats.length; i++) {
      const f = feats[i];
      const coords = f?.geometry?.coordinates;
      if (!Array.isArray(coords) || coords.length < 2) continue;
      const lon = Number(coords[0]);
      const lat = Number(coords[1]);
      if (!Number.isFinite(lon) || !Number.isFinite(lat)) continue;

      const props = f.properties || {};
      const baseCategory = normalizeCategory(props);
      const isGeothermal = detectGeothermal(props, baseCategory);
      const resolvedYear = extractYear(
        props.date_resolved ?? props.resolved_year ?? props.date_closed ?? props.closed_year ?? props.closure_date
      );
      const startYear = extractYear(
        props.date_discovered ?? props.start_year ?? props.release_year ?? props.year_opened ?? props.year_start
      );
      const baseResolved =
        baseCategory === "lust_resolved" ||
        isResolvedStatusRaw(props.status) ||
        resolvedYear !== null;
      const contaminants = extractContaminants(props, baseCategory);
      const trackVal = String(props.track || props.confidence || "").trim().toLowerCase();
      const isEstimated = trackVal === "estimated";

      out.push({
        feature: f,
        props,
        latlng: [lat, lon],
        baseCategory,
        isGeothermal,
        isEstimated,
        resolvedYear,
        startYear,
        baseResolved,
        contaminants,
      });
    }
    return out;
  }

  function evaluateRecordAtYear(rec, yr) {
    // Temporal resolution awareness for LUSTs:
    // Before or during date_resolved, treat a now-resolved LUST as active in that historical year!
    let effectiveResolved = rec.baseResolved;
    let effectiveCategory = rec.baseCategory;
    let statusNote = "";

    if (rec.resolvedYear !== null) {
      if (yr <= rec.resolvedYear) {
        effectiveResolved = false;
        if (effectiveCategory === "lust_resolved") effectiveCategory = "lust_open";
        statusNote = `Active in ${yr} (resolved ${rec.resolvedYear})`;
      } else {
        effectiveResolved = true;
        if (effectiveCategory === "lust_open") effectiveCategory = "lust_resolved";
        statusNote = `Resolved ${rec.resolvedYear}`;
      }
    } else if (effectiveResolved) {
      statusNote = "Resolved / Closed";
    } else {
      statusNote = String(rec.props.status || "Active").trim();
    }

    const notYetOpened = rec.startYear !== null && yr < rec.startYear;
    if (notYetOpened) {
      statusNote = `Opened ${rec.startYear}`;
    }

    return { effectiveResolved, effectiveCategory, statusNote, notYetOpened };
  }

  function render() {
    const counts = {
      total: normalizedFeatures.length,
      visible: 0,
      active: 0,
      resolved: 0,
      geothermalHidden: 0,
      estimatedHidden: 0,
      byCategory: {},
    };

    if (!layerGroup) {
      lastCounts = counts;
      if (typeof onCountsChange === "function") onCountsChange(counts);
      return;
    }

    layerGroup.clearLayers();

    if (!attachedMap) {
      lastCounts = counts;
      if (typeof onCountsChange === "function") onCountsChange(counts);
      return;
    }

    if (!filter.visible) {
      if (attachedMap.hasLayer(layerGroup)) {
        attachedMap.removeLayer(layerGroup);
      }
      lastCounts = counts;
      if (typeof onCountsChange === "function") onCountsChange(counts);
      return;
    }

    if (!attachedMap.hasLayer(layerGroup)) {
      layerGroup.addTo(attachedMap);
    }

    const yr = Number(filter.year) || 2026;
    const activeContamSet = filter.activeContaminants;
    const catWhitelist = filter.categories;

    for (let i = 0; i < normalizedFeatures.length; i++) {
      const rec = normalizedFeatures[i];

      if (filter.hideGeothermal && rec.isGeothermal) {
        counts.geothermalHidden++;
        continue;
      }

      if (filter.confidence === "verified" && rec.isEstimated) {
        counts.estimatedHidden++;
        continue;
      }

      const { effectiveResolved, effectiveCategory, statusNote, notYetOpened } = evaluateRecordAtYear(rec, yr);

      if (effectiveResolved) counts.resolved++;
      else counts.active++;

      if (filter.status === "active" && effectiveResolved) continue;
      if (filter.status === "resolved" && !effectiveResolved) continue;
      if (filter.hideResolvedAfterYear && effectiveResolved && rec.resolvedYear !== null && yr > rec.resolvedYear) {
        continue;
      }
      if (catWhitelist && catWhitelist.size > 0 && !catWhitelist.has(effectiveCategory)) {
        continue;
      }

      let matchesContam = true;
      if (activeContamSet && activeContamSet.size > 0 && rec.contaminants.length > 0) {
        matchesContam = rec.contaminants.some((c) => activeContamSet.has(c));
        if (filter.filterByContaminant && !matchesContam) continue;
      }

      const catDef = SOURCE_CATEGORIES[effectiveCategory] || SOURCE_CATEGORIES.uic;
      counts.visible++;
      counts.byCategory[effectiveCategory] = (counts.byCategory[effectiveCategory] || 0) + 1;

      let fillOpacity = effectiveResolved ? 0.45 : 0.92;
      let strokeOpacity = effectiveResolved ? 0.65 : 0.96;
      let radius = catDef.radius;

      if (notYetOpened) {
        fillOpacity = 0.22;
        strokeOpacity = 0.38;
        radius = Math.max(3.2, radius - 1.0);
      } else if (!matchesContam) {
        fillOpacity *= 0.32;
        strokeOpacity *= 0.45;
      }

      const marker = L.circleMarker(rec.latlng, {
        pane,
        renderer: canvasRenderer,
        radius,
        color: catDef.stroke,
        weight: catDef.weight,
        opacity: strokeOpacity,
        fillColor: catDef.color,
        fillOpacity,
        dashArray: effectiveResolved ? (catDef.dashArray || "2 2") : null,
      });

      const p = rec.props;
      const title = p.name || p.site_name || p.facility_name || p.title || p.id || catDef.label;
      const agency = p.agency || p.source_agency || p.registry || "";
      const tipParts = [title, catDef.shortLabel];
      if (statusNote) tipParts.push(statusNote);
      if (agency) tipParts.push(agency);
      marker.bindTooltip(esc(tipParts.join(" · ")), {
        direction: "top",
        offset: [0, -Math.ceil(radius)],
      });

      marker.on("click", (e) => {
        markHandled(e);
        if (typeof onSelectSource === "function") {
          onSelectSource(
            {
              ...p,
              _category: effectiveCategory,
              _categoryLabel: catDef.label,
              _color: catDef.color,
              _resolved: effectiveResolved,
              _statusNote: statusNote,
              _isGeothermal: rec.isGeothermal,
              _contaminants: rec.contaminants,
            },
            rec.latlng,
            rec.feature
          );
        }
      });

      layerGroup.addLayer(marker);
    }

    lastCounts = counts;
    if (typeof onCountsChange === "function") onCountsChange(counts);
  }

  function attachToMap(leafletMap) {
    if (!leafletMap) return;
    if (attachedMap === leafletMap) return;
    detachFromMap();
    attachedMap = leafletMap;
    ensurePaneAndGroup(leafletMap);
    render();
  }

  function detachFromMap() {
    if (attachedMap && layerGroup && attachedMap.hasLayer(layerGroup)) {
      attachedMap.removeLayer(layerGroup);
    }
    attachedMap = null;
    canvasRenderer = null;
  }

  async function load() {
    if (rawGeojson) return rawGeojson;
    if (loadPromise) return loadPromise;
    loadPromise = fetchJson(url)
      .then((geojson) => {
        setData(geojson);
        return geojson;
      })
      .catch((err) => {
        loadPromise = null;
        throw err;
      });
    return loadPromise;
  }

  function setData(geojson) {
    rawGeojson = geojson || { type: "FeatureCollection", features: [] };
    normalizedFeatures = normalizeFeatures(rawGeojson);
    render();
  }

  function setFilter(patch = {}) {
    if (!patch || typeof patch !== "object") return getFilter();
    if (patch.visible !== undefined) filter.visible = Boolean(patch.visible);
    if (patch.status !== undefined) {
      const s = String(patch.status).toLowerCase();
      filter.status = s === "active" || s === "resolved" ? s : "all";
    }
    if (patch.confidence !== undefined) {
      const c = String(patch.confidence).trim().toLowerCase();
      filter.confidence = c === "verified" || c === "verified_only" ? "verified" : "holistic";
    }
    if (patch.hideGeothermal !== undefined) filter.hideGeothermal = Boolean(patch.hideGeothermal);
    if (patch.year !== undefined) filter.year = Number(patch.year) || 2026;
    if (patch.filterByContaminant !== undefined) {
      filter.filterByContaminant = Boolean(patch.filterByContaminant);
    }
    if (patch.hideResolvedAfterYear !== undefined) {
      filter.hideResolvedAfterYear = Boolean(patch.hideResolvedAfterYear);
    }
    if (patch.activeContaminants !== undefined) {
      if (patch.activeContaminants === null) {
        filter.activeContaminants = null;
      } else if (patch.activeContaminants instanceof Set) {
        filter.activeContaminants = new Set(Array.from(patch.activeContaminants, (s) => String(s).toLowerCase()));
      } else if (Array.isArray(patch.activeContaminants)) {
        filter.activeContaminants = new Set(patch.activeContaminants.map((s) => String(s).toLowerCase()));
      }
    }
    if (patch.categories !== undefined) {
      if (patch.categories === null) {
        filter.categories = null;
      } else if (patch.categories instanceof Set || Array.isArray(patch.categories)) {
        filter.categories = new Set(Array.from(patch.categories, (s) => String(s).toLowerCase()));
      }
    }
    render();
    return getFilter();
  }

  function getFilter() {
    return {
      visible: filter.visible,
      status: filter.status,
      confidence: filter.confidence,
      hideGeothermal: filter.hideGeothermal,
      year: filter.year,
      activeContaminants: filter.activeContaminants ? Array.from(filter.activeContaminants) : null,
      categories: filter.categories ? Array.from(filter.categories) : null,
      filterByContaminant: filter.filterByContaminant,
      hideResolvedAfterYear: filter.hideResolvedAfterYear,
    };
  }

  function getCounts() {
    return {
      ...lastCounts,
      byCategory: { ...lastCounts.byCategory },
    };
  }

  function getFeatures() {
    return normalizedFeatures.map((r) => r.feature);
  }

  function getCategories() {
    return SOURCE_CATEGORIES;
  }

  function destroy() {
    if (layerGroup) layerGroup.clearLayers();
    detachFromMap();
    layerGroup = null;
    normalizedFeatures = [];
    rawGeojson = null;
  }

  if (map) {
    attachToMap(map);
  }

  return {
    load,
    setData,
    attachToMap,
    detachFromMap,
    setFilter,
    getFilter,
    getCounts,
    getFeatures,
    getCategories,
    destroy,
  };
}
