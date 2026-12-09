// Shared Leaflet basemap configurations, standard pane stacking, and well/WQP/stream layer helpers
// Reused by both main Map view (map.js) and Risk Simulations Lab (simulations.js).

import { esc, fmtNum } from "./shared.js";

export const BASEMAPS = {
  light: {
    label: "Light",
    layers: [
      {
        url: "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}",
        options: {
          maxNativeZoom: 16,
          maxZoom: 18,
          attribution: "Tiles &copy; Esri, HERE, Garmin, OpenStreetMap contributors",
        },
      },
      {
        url: "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Reference/MapServer/tile/{z}/{y}/{x}",
        options: {
          maxNativeZoom: 16,
          maxZoom: 18,
          pane: "overlayPane",
          opacity: 0.92,
        },
      },
    ],
  },
  roads: {
    label: "Roads",
    layers: [
      {
        url: "https://tile.openstreetmap.org/{z}/{x}/{y}.png",
        options: {
          maxZoom: 18,
          attribution: "&copy; OpenStreetMap contributors",
        },
      },
    ],
  },
  usgs: {
    label: "USGS Topo",
    layers: [
      {
        url: "https://basemap.nationalmap.gov/arcgis/rest/services/USGSTopo/MapServer/tile/{z}/{y}/{x}",
        options: {
          maxNativeZoom: 16,
          maxZoom: 18,
          attribution: 'Tiles &copy; <a href="https://www.usgs.gov/">USGS National Map</a>',
        },
      },
    ],
  },
  terrain: {
    label: "Topo",
    layers: [
      {
        url: "https://server.arcgisonline.com/ArcGIS/rest/services/World_Topo_Map/MapServer/tile/{z}/{y}/{x}",
        options: {
          maxZoom: 18,
          attribution: "Tiles &copy; Esri, USGS, NOAA",
        },
      },
    ],
  },
  satellite: {
    label: "Satellite",
    layers: [
      {
        url: "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        options: {
          maxZoom: 18,
          attribution: "Tiles &copy; Esri, Maxar, Earthstar Geographics",
        },
      },
      {
        url: "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Reference/MapServer/tile/{z}/{y}/{x}",
        options: {
          maxNativeZoom: 16,
          maxZoom: 18,
          pane: "overlayPane",
          opacity: 0.9,
        },
      },
    ],
  },
};

const BASEMAP_ALIASES = {
  topo: "terrain",
  sat: "satellite",
};

export const WQP_PARAM_SCALE_NOTES = {
  all: "Blue: monitored stations. Terracotta: stations with E. coli, arsenic, or elevated nitrate alerts.",
  ecoli: "Green <63, Amber 63–126, Terracotta >126 CFU/100mL (WY recreation criterion).",
  nitrate: "Green <1, Blue 1–2, Amber 2–10 (elevated), Terracotta ≥10 mg/L as N (EPA MCL).",
  phosphorus: "Orthophosphate / Total P: Green <0.02, Amber 0.02–0.10, Terracotta >0.10 mg/L.",
  arsenic: "Green <5, Amber 5–10, Terracotta ≥10 µg/L (EPA drinking water MCL).",
  fluoride: "Green <1, Blue 1–2, Amber 2–4 (2ndary), Terracotta ≥4 mg/L (EPA MCL).",
  conductance: "Green <250, Blue 250–500, Amber 500–1000, Terracotta >1000 µS/cm.",
  alerts: "Showing only stations with recorded E. coli, arsenic, or elevated nitrate alerts.",
};

export const STANDARD_PANES = [
  ["geolRasterPane", 305],
  ["geolBedrockPane", 310],
  ["geolSurficialPane", 320],
  ["geolDetailedPane", 325],
  ["aquiferPane", 330],
  ["landslidePane", 340],
  ["faultPane", 360],
  ["streamsPane", 380],
  ["flowPane", 395],
  ["wellsPane", 410],
  ["springsPane", 420],
  ["gwPane", 430],
  ["wqpPane", 440],
  ["gaugesPane", 460],
  ["townLabelsPane", 560],
];

export const VALLEY_TOWNS = [
  { name: "Teton Village", lat: 43.5828, lon: -110.8278, align: "left", primary: true, minZoom: 0 },
  { name: "Wilson", lat: 43.5005, lon: -110.8755, align: "left", primary: true, minZoom: 0 },
  { name: "Jackson", lat: 43.4799, lon: -110.7624, align: "right", primary: true, minZoom: 0 },
  { name: "Hoback", lat: 43.3170, lon: -110.7425, align: "right", primary: true, minZoom: 0 },
  { name: "Moose", lat: 43.6552, lon: -110.7176, align: "right", primary: false, minZoom: 10 },
  { name: "Kelly", lat: 43.6231, lon: -110.6235, align: "right", primary: false, minZoom: 10 },
];

/**
 * Create Leaflet tile layers for a named basemap key ("light", "roads", "usgs", "terrain"/"topo", "satellite"/"sat").
 * Returns an array of L.TileLayer instances ready to be added to a map.
 */
export function createBasemapTileLayers(L, key = "light") {
  const resolved = BASEMAP_ALIASES[key] || key;
  const cfg = BASEMAPS[resolved] || BASEMAPS.light;
  return (cfg.layers || []).map((spec) => L.tileLayer(spec.url, spec.options));
}

/**
 * Create the standard z-indexed Leaflet pane stack used across Jackson Hole maps.
 */
export function createStandardPanes(map) {
  const created = {};
  for (const [name, z] of STANDARD_PANES) {
    let pane = map.getPane(name);
    if (!pane) {
      pane = map.createPane(name);
    }
    pane.style.zIndex = String(z);
    if (name === "geolRasterPane" || name === "flowPane" || name === "townLabelsPane") {
      pane.style.pointerEvents = "none";
    }
    created[name] = pane;
  }
  return created;
}

/**
 * Color-code a well marker by total drilled depth (ft).
 */
export function wellDepthColor(depth) {
  if (depth === null || depth === undefined || Number.isNaN(Number(depth))) {
    return "#7e827d";
  }
  const d = Number(depth);
  if (d < 50) return "#6d8a74";
  if (d <= 150) return "#4f6b7d";
  return "#324047";
}

/**
 * Compute marker visibility, color, radius, and active metric key for a WQP station feature.
 */
export function wqpStyleForParam(props, paramFilter = "all") {
  const metrics = (props && props.metrics) || {};

  if (paramFilter === "all") {
    const isAlert = Boolean(props && props.primary_alert);
    return {
      visible: true,
      color: isAlert ? "#a84a28" : "#2c5d7c",
      radius: isAlert ? 5.5 : 4.2,
      metricKey: null,
    };
  }

  if (paramFilter === "alerts") {
    const isAlert = Boolean(props && props.primary_alert);
    return {
      visible: isAlert,
      color: "#a84a28",
      radius: 5.8,
      metricKey: null,
    };
  }

  if (paramFilter === "ecoli") {
    const m = metrics.ecoli;
    if (!m) return { visible: false };
    const v = Number(m.max ?? m.latest);
    const color = v > 126 ? "#a84a28" : v >= 63 ? "#9e6b24" : "#4a6b53";
    return { visible: true, color, radius: v > 126 ? 5.8 : 4.5, metricKey: "ecoli" };
  }

  if (paramFilter === "nitrate") {
    const m = metrics.nitrate_n;
    if (!m) return { visible: false };
    const v = Number(m.max ?? m.latest);
    const color =
      v >= 10 ? "#a84a28" : v >= 2 ? "#9e6b24" : v >= 1 ? "#2c5d7c" : "#4a6b53";
    return { visible: true, color, radius: v >= 2 ? 5.4 : 4.4, metricKey: "nitrate_n" };
  }

  if (paramFilter === "phosphorus") {
    const key = metrics.orthophosphate ? "orthophosphate" : metrics.total_p ? "total_p" : null;
    if (!key) return { visible: false };
    const m = metrics[key];
    const v = Number(m.max ?? m.latest);
    const color = v > 0.1 ? "#a84a28" : v >= 0.02 ? "#9e6b24" : "#4a6b53";
    return { visible: true, color, radius: v > 0.1 ? 5.4 : 4.4, metricKey: key };
  }

  if (paramFilter === "arsenic") {
    const m = metrics.arsenic;
    if (!m) return { visible: false };
    const v = Number(m.max ?? m.latest);
    const color = v >= 10 ? "#a84a28" : v >= 5 ? "#9e6b24" : "#4a6b53";
    return { visible: true, color, radius: v >= 10 ? 5.8 : 4.5, metricKey: "arsenic" };
  }

  if (paramFilter === "fluoride") {
    const m = metrics.fluoride;
    if (!m) return { visible: false };
    const v = Number(m.max ?? m.latest);
    const color =
      v >= 4 ? "#a84a28" : v >= 2 ? "#9e6b24" : v >= 1 ? "#2c5d7c" : "#4a6b53";
    return { visible: true, color, radius: v >= 2 ? 5.4 : 4.4, metricKey: "fluoride" };
  }

  if (paramFilter === "conductance") {
    const m = metrics.spec_cond;
    if (!m) return { visible: false };
    const v = Number(m.median ?? m.latest);
    const color =
      v > 1000 ? "#a84a28" : v >= 500 ? "#9e6b24" : v >= 250 ? "#2c5d7c" : "#4a6b53";
    return { visible: true, color, radius: 4.5, metricKey: "spec_cond" };
  }

  return { visible: true, color: "#2c5d7c", radius: 4.2, metricKey: null };
}

/**
 * Create a non-interactive selection highlight ring at a map latlng.
 */
export function createHighlightMarker(L, map, latlng, radius = 9) {
  return L.circleMarker(latlng, {
    pane: "gaugesPane",
    radius,
    color: "#1d2320",
    weight: 2,
    fillColor: "#ffffff",
    fillOpacity: 0.25,
    interactive: false,
  }).addTo(map);
}

/**
 * Populate a Leaflet LayerGroup with EPA 303(d) impaired stream polylines.
 * Returns { layer, count }.
 */
export function addImpairedStreamsLayer(
  L,
  group,
  geojson,
  {
    pane = "streamsPane",
    renderer = undefined,
    impairedWeight = 3.5,
    normalWeight = 2.2,
    impairedOpacity = 0.92,
    normalOpacity = 0.72,
    clear = true,
    onClick = null,
  } = {}
) {
  if (clear) group.clearLayers();
  const features = (geojson && geojson.features) || [];
  if (!features.length) {
    return { layer: null, count: 0 };
  }

  const layer = L.geoJSON(geojson, {
    pane,
    renderer,
    style: (feature) => {
      const p = (feature && feature.properties) || {};
      const impaired = p.on_303d || p.is_impaired;
      return {
        color: impaired ? "#a84a28" : "#5c7a8c",
        weight: impaired ? impairedWeight : normalWeight,
        opacity: impaired ? impairedOpacity : normalOpacity,
      };
    },
    onEachFeature: (feature, lyr) => {
      const p = feature.properties || {};
      const tip = `${p.name || p.au_id || "Stream"}${p.on_303d ? " · 303(d) Impaired" : ""}`;
      lyr.bindTooltip(esc(tip), { sticky: true });
      if (typeof onClick === "function") {
        lyr.on("click", (e) => onClick(p, e, feature));
      }
    },
  });
  group.addLayer(layer);
  return { layer, count: features.length };
}

/**
 * Populate a Leaflet LayerGroup with WQP monitoring station circle markers.
 * Returns { visibleCount, totalCount }.
 */
export function addWqpMarkersLayer(
  L,
  group,
  geojson,
  {
    paramFilter = "all",
    pane = "wqpPane",
    renderer = undefined,
    radiusScale = 1,
    weight = 1.1,
    fillOpacity = 0.9,
    clear = true,
    showAlertInTooltip = false,
    onClick = null,
  } = {}
) {
  if (clear) group.clearLayers();
  const features = (geojson && geojson.features) || [];
  if (!features.length) {
    return { visibleCount: 0, totalCount: 0 };
  }

  let visibleCount = 0;
  for (const f of features) {
    const coords = f.geometry && f.geometry.coordinates;
    if (!Array.isArray(coords) || coords.length < 2) continue;
    const props = f.properties || {};
    const st = wqpStyleForParam(props, paramFilter);
    if (!st.visible) continue;
    visibleCount++;

    const latlng = [coords[1], coords[0]];
    const marker = L.circleMarker(latlng, {
      pane,
      renderer,
      radius: st.radius * radiusScale,
      color: "#ffffff",
      weight,
      fillColor: st.color,
      fillOpacity,
    });

    let tip = props.name || props.id || "WQP Station";
    if (st.metricKey && props.metrics && props.metrics[st.metricKey]) {
      const m = props.metrics[st.metricKey];
      tip += ` · max ${fmtNum(m.max, 2)} ${m.unit || ""}`;
    } else if (showAlertInTooltip && props.primary_alert) {
      tip += ` · ${props.primary_alert}`;
    }
    marker.bindTooltip(esc(tip), { direction: "top", offset: [0, -4] });
    if (typeof onClick === "function") {
      marker.on("click", (e) => onClick(props, st, latlng, e));
    }
    group.addLayer(marker);
  }
  return { visibleCount, totalCount: features.length };
}

/**
 * Add permanent, click-through town labels (Teton Village, Jackson, Wilson, Hoback, plus
 * Moose/Kelly at valley zoom) that stay legible above wells and plumes even when zoomed out.
 */
export function addValleyTownLabelsLayer(L, map, { pane = "townLabelsPane", towns = VALLEY_TOWNS } = {}) {
  if (!L || !map) return null;
  let paneEl = map.getPane(pane);
  if (!paneEl) {
    paneEl = map.createPane(pane);
    paneEl.style.zIndex = "560";
    paneEl.style.pointerEvents = "none";
  }
  const group = L.layerGroup().addTo(map);
  const entries = [];

  for (const town of towns) {
    const alignClass = town.align === "left" ? "is-left" : "is-right";
    const tierClass = town.primary ? "is-primary" : "is-secondary";
    const icon = L.divIcon({
      className: `valley-town-marker ${alignClass} ${tierClass}`,
      html: `<span class="valley-town-anchor" aria-hidden="true"><span class="valley-town-dot"></span><span class="valley-town-label">${esc(town.name)}</span></span>`,
      iconSize: [0, 0],
      iconAnchor: [0, 0],
    });
    const marker = L.marker([town.lat, town.lon], {
      pane,
      icon,
      interactive: false,
      keyboard: false,
    });
    entries.push({ town, marker });
  }

  function syncZoom() {
    const z = map.getZoom();
    for (const { town, marker } of entries) {
      const shouldShow = z >= (town.minZoom || 0);
      if (shouldShow && !group.hasLayer(marker)) {
        group.addLayer(marker);
      } else if (!shouldShow && group.hasLayer(marker)) {
        group.removeLayer(marker);
      }
    }
  }

  syncZoom();
  map.on("zoomend", syncZoom);
  return { group, syncZoom };
}
