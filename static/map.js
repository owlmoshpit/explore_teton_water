// Interactive Leaflet map engine for Jackson Hole Water & Geology

import { buildWellsElevationMap } from "./inspector.js";
import { createGeologyTileLayer } from "./vector_tiles.js";
import {
  WQP_PARAM_SCALE_NOTES,
  addImpairedStreamsLayer,
  addValleyTownLabelsLayer,
  addWqpMarkersLayer,
  createBasemapTileLayers,
  createHighlightMarker,
  createStandardPanes,
  wellDepthColor,
} from "./map_layers.js";
import {
  FOCUS_AREAS,
  appUrl,
  esc,
  fmtNum,
  renderWellTooltipCard,
} from "./shared.js";

export { FOCUS_AREAS };

const MUTED_GEOL_PALETTE = [
  "#c9be9e", "#b8aa88", "#a8b59f", "#9db0b8", "#c4a88e",
  "#b59b84", "#9ca894", "#b8b09c", "#a39887", "#8da0a8",
  "#c6b793", "#9b937f", "#b29c92", "#8e9f8b", "#c1ae98",
  "#a6a394", "#91a2ad", "#bca684", "#a0958a", "#9aa99e",
];

function hashString(str) {
  let h = 2166136261;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return Math.abs(h);
}

function unitSymbolOf(props) {
  return (
    props.unit_symbol ||
    props.symbol ||
    props.map_unit ||
    props.hs_unit ||
    props.unit ||
    props.code ||
    props.label ||
    props.name ||
    ""
  );
}

function ringContainsPoint(ring, lng, lat) {
  let inside = false;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const xi = ring[i][0];
    const yi = ring[i][1];
    const xj = ring[j][0];
    const yj = ring[j][1];
    const intersect =
      yi > lat !== yj > lat &&
      lng < ((xj - xi) * (lat - yi)) / (yj - yi + 1e-15) + xi;
    if (intersect) inside = !inside;
  }
  return inside;
}

function polygonContainsPoint(rings, lng, lat) {
  if (!rings || !rings.length) return false;
  if (!ringContainsPoint(rings[0], lng, lat)) return false;
  for (let i = 1; i < rings.length; i++) {
    if (ringContainsPoint(rings[i], lng, lat)) return false; // inside hole
  }
  return true;
}

function computeGeometryBbox(geom) {
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;

  const visitRing = (ring) => {
    for (let i = 0; i < ring.length; i++) {
      const x = ring[i][0];
      const y = ring[i][1];
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
    }
  };

  if (geom.type === "Polygon") {
    if (geom.coordinates && geom.coordinates[0]) visitRing(geom.coordinates[0]);
  } else if (geom.type === "MultiPolygon") {
    for (const poly of geom.coordinates || []) {
      if (poly && poly[0]) visitRing(poly[0]);
    }
  }
  return [minX, minY, maxX, maxY];
}

function featureContainsPoint(indexedFeature, lng, lat) {
  const [minX, minY, maxX, maxY] = indexedFeature.bbox;
  if (lng < minX || lng > maxX || lat < minY || lat > maxY) return false;
  const geom = indexedFeature.feature.geometry;
  if (!geom) return false;
  if (geom.type === "Polygon") {
    return polygonContainsPoint(geom.coordinates, lng, lat);
  }
  if (geom.type === "MultiPolygon") {
    for (const poly of geom.coordinates || []) {
      if (polygonContainsPoint(poly, lng, lat)) return true;
    }
  }
  return false;
}

function wellMatchesUse(props, filterVal) {
  if (filterVal === "all") return true;
  const raw = String(props.uses || "").toUpperCase();
  if (filterVal === "domestic") return raw.includes("DOM");
  if (filterVal === "monitoring") return raw.includes("MON");
  if (filterVal === "stock_irrigation") return raw.includes("STK") || raw.includes("IRR");
  if (filterVal === "municipal") return raw.includes("MUN") || raw.includes("PUB");
  return true;
}

function wellMatchesDepth(props, filterVal) {
  if (filterVal === "all") return true;
  const d = props.total_depth_ft;
  if (d === null || d === undefined || Number.isNaN(Number(d))) return false;
  const num = Number(d);
  if (filterVal === "shallow") return num < 50;
  if (filterVal === "mid") return num >= 50 && num <= 150;
  if (filterVal === "deep") return num > 150;
  return true;
}

function wellMatchesPriorityYear(props, maxYear) {
  if (maxYear === null || maxYear === undefined || !Number.isFinite(Number(maxYear))) return true;
  const raw = props.priority_date;
  if (raw === null || raw === undefined || raw === "") return true;
  const m = String(raw).match(/\b(1[89]\d{2}|20\d{2})\b/);
  if (!m) return true;
  return Number(m[1]) <= Number(maxYear);
}

export function createWaterMap({ containerId, inspector, onCountsChange, onPlumeDropClick }) {
  const map = L.map(containerId, {
    center: FOCUS_AREAS.all.center,
    zoom: FOCUS_AREAS.all.zoom,
    minZoom: 9,
    maxZoom: 18,
    preferCanvas: true,
    zoomControl: true,
  });

  // Explicit pane stacking: geology rasters & polygons at bottom, lines middle, points on top
  createStandardPanes(map);

  // Shared canvas renderers per pane for fast 60fps panning
  const renderers = {
    wells: L.canvas({ pane: "wellsPane", padding: 0.5 }),
    springs: L.canvas({ pane: "springsPane", padding: 0.5 }),
    gw: L.canvas({ pane: "gwPane", padding: 0.5 }),
    wqp: L.canvas({ pane: "wqpPane", padding: 0.5 }),
    bedrock: L.canvas({ pane: "geolBedrockPane", padding: 0.4 }),
    surficial: L.canvas({ pane: "geolSurficialPane", padding: 0.4 }),
    detailed: L.canvas({ pane: "geolDetailedPane", padding: 0.4 }),
    aquifer: L.canvas({ pane: "aquiferPane", padding: 0.4 }),
    landslide: L.canvas({ pane: "landslidePane", padding: 0.4 }),
    fault: L.canvas({ pane: "faultPane", padding: 0.4 }),
    streams: L.canvas({ pane: "streamsPane", padding: 0.4 }),
  };

  // Basemap tiles
  let currentTileLayers = [];
  function setBasemap(key) {
    for (const lyr of currentTileLayers) {
      map.removeLayer(lyr);
    }
    currentTileLayers = createBasemapTileLayers(L, key).map((lyr) => lyr.addTo(map));
  }
  setBasemap("light");

  // Permanent click-through town labels (Teton Village, Wilson, Jackson, Hoback) visible at all zooms
  addValleyTownLabelsLayer(L, map);

  // Seamless multi-tier vector tile geology layer + USGS NGMDB scanned paper sheet rasters
  const defaultGeolOpacity = 0.55;
  const unifiedGeolLayer = createGeologyTileLayer({
    tileUrl: appUrl("tiles/geology/{z}/{x}/{y}.pbf"),
    opacity: defaultGeolOpacity,
    maxNativeZoom: 15,
    maxZoom: 18,
    minZoom: 9,
    pane: "geolRasterPane",
    zIndex: 3,
  });
  const ngmdb24kLayer = L.tileLayer(
    "https://ngmdb.usgs.gov/imagery/rest/services/mvCaches/mvCache24K/ImageServer/tile/{z}/{y}/{x}",
    {
      pane: "geolRasterPane",
      zIndex: 2,
      minZoom: 4,
      maxNativeZoom: 15,
      maxZoom: 18,
      opacity: defaultGeolOpacity,
      attribution: 'Geologic quads: <a href="https://ngmdb.usgs.gov/mapview/">USGS NGMDB 1:24k</a>',
    }
  );
  const ngmdb63kLayer = L.tileLayer(
    "https://ngmdb.usgs.gov/imagery/rest/services/mvCaches/mvCache63K/ImageServer/tile/{z}/{y}/{x}",
    {
      pane: "geolRasterPane",
      zIndex: 1,
      minZoom: 4,
      maxNativeZoom: 14,
      maxZoom: 18,
      opacity: defaultGeolOpacity,
      attribution: 'Geology: <a href="https://ngmdb.usgs.gov/mapview/">USGS I-2031 (1:62.5k)</a>',
    }
  );

  // State
  const state = {
    geolOpacity: defaultGeolOpacity,
    wqpParam: "all",
    wellUse: "all",
    wellDepth: "all",
    wellMaxPriorityYear: null,
    legendColors: new Map(),
    geologyCatalog: null,
    wellsElevationIndex: null,
    wellsElevMap: new Map(),
    enabled: {
      wqp: true,
      impaired: true,
      usgsLive: true,
      wells: true,
      gwLevels: true,
      springs: false,
      unifiedGeol: false,
      ngmdb24k: false,
      ngmdb63k: false,
      detailed: false,
      bedrock: false,
      surficial: false,
      aquifers: false,
      faults: false,
      landslides: false,
    },
    rawData: {
      wqp: null,
      impaired: null,
      usgsLive: null,
      wells: null,
      gwLevels: null,
      springs: null,
      detailed: null,
      bedrock: null,
      surficial: null,
      aquifers: null,
      faults: null,
      landslides: null,
    },
    layers: {
      wqp: L.layerGroup().addTo(map),
      impaired: L.layerGroup().addTo(map),
      usgsLive: L.layerGroup().addTo(map),
      wells: L.layerGroup().addTo(map),
      gwLevels: L.layerGroup().addTo(map),
      springs: L.layerGroup(),
      unifiedGeol: unifiedGeolLayer,
      ngmdb24k: ngmdb24kLayer,
      ngmdb63k: ngmdb63kLayer,
      detailed: L.layerGroup(),
      bedrock: L.layerGroup(),
      surficial: L.layerGroup(),
      aquifers: L.layerGroup(),
      faults: L.layerGroup(),
      landslides: L.layerGroup(),
    },
    polyIndex: {
      detailed: [],
      bedrock: [],
      surficial: [],
      aquifers: [],
      landslides: [],
    },
    selectedHighlight: null,
    plumePickMode: false,
  };
  let geolClickToken = 0;
  let plumeDropHandler = typeof onPlumeDropClick === "function" ? onPlumeDropClick : null;

  function setPlumeDropHandler(fn) {
    plumeDropHandler = typeof fn === "function" ? fn : null;
  }

  function setPlumePickMode(enabled) {
    state.plumePickMode = Boolean(enabled);
    const el = map.getContainer();
    if (el) {
      el.classList.toggle("is-pick-plume", state.plumePickMode);
    }
  }

  function markHandled(e) {
    if (e && e.originalEvent) {
      e.originalEvent._waterMapHandled = true;
    }
    L.DomEvent.stopPropagation(e);
  }

  function interceptPlumePick(e) {
    if (!state.plumePickMode) return false;
    markHandled(e);
    if (typeof plumeDropHandler === "function" && e && e.latlng) {
      plumeDropHandler(e.latlng);
    }
    return true;
  }

  function clearSelectionHighlight() {
    if (state.selectedHighlight) {
      map.removeLayer(state.selectedHighlight);
      state.selectedHighlight = null;
    }
  }

  function highlightPoint(latlng) {
    clearSelectionHighlight();
    state.selectedHighlight = createHighlightMarker(L, map, latlng, 9);
  }

  function colorForGeolFeature(props, fallbackLayer = "bedrock") {
    const direct =
      props.color_hex ||
      props.color ||
      props.fill_color ||
      props.hex_color ||
      props.hex;
    if (direct && /^#[0-9a-fA-F]{3,8}$/.test(String(direct))) {
      return String(direct);
    }
    const sym = unitSymbolOf(props);
    if (sym && state.legendColors.has(sym)) {
      return state.legendColors.get(sym);
    }
    if (fallbackLayer === "aquifer" || fallbackLayer === "aquifers") return "#4d7894";
    if (fallbackLayer === "landslide" || fallbackLayer === "landslides") return "#b06246";
    return MUTED_GEOL_PALETTE[hashString(sym || fallbackLayer) % MUTED_GEOL_PALETTE.length];
  }

  function setLegendColorMap(legendData) {
    state.legendColors.clear();
    if (!legendData) return;
    const register = (code, color) => {
      if (code && color) state.legendColors.set(String(code), String(color));
    };
    const registerItem = (item) => {
      if (!item || typeof item !== "object") return;
      register(
        item.symbol ||
          item.map_unit ||
          item.hs_unit ||
          item.unit_symbol ||
          item.code ||
          item.unit,
        item.color_hex || item.color || item.hex
      );
    };

    if (Array.isArray(legendData)) {
      for (const item of legendData) registerItem(item);
    } else if (typeof legendData === "object") {
      const lists = [
        legendData.units,
        legendData.detailed,
        legendData.detailed_units,
        legendData.bedrock,
        legendData.surficial,
        legendData.aquifers,
        legendData.bedrock_units,
        legendData.surficial_units,
        legendData.items,
      ];
      for (const list of lists) {
        if (Array.isArray(list)) {
          for (const item of list) registerItem(item);
        } else if (list && typeof list === "object") {
          for (const [k, v] of Object.entries(list)) {
            if (typeof v === "string") register(k, v);
            else if (v && typeof v === "object") register(k, v.color_hex || v.color || v.hex);
          }
        }
      }
      if (legendData.colors && typeof legendData.colors === "object") {
        for (const [k, v] of Object.entries(legendData.colors)) {
          register(k, v);
        }
      }
    }
  }

  function reportCount(key, text) {
    if (typeof onCountsChange === "function") onCountsChange(key, text);
  }

  // ---- Polygon Layers (Bedrock, Surficial, Aquifers, Landslides) ----
  function renderPolygonLayer(layerKey, geojson, paneName, renderer, strokeColor) {
    state.rawData[layerKey] = geojson;
    const group = state.layers[layerKey];
    group.clearLayers();
    state.polyIndex[layerKey] = [];

    const features = (geojson && geojson.features) || [];
    if (!features.length) {
      reportCount(layerKey, "0");
      return;
    }

    const indexList = [];
    for (const f of features) {
      if (!f || !f.geometry) continue;
      indexList.push({
        feature: f,
        bbox: computeGeometryBbox(f.geometry),
        color: colorForGeolFeature(f.properties || {}, layerKey),
      });
    }
    state.polyIndex[layerKey] = indexList;

    const geoLayer = L.geoJSON(geojson, {
      pane: paneName,
      renderer,
      interactive: false, // Handled cleanly by unified map click so overlapping stacks work!
      style: (feature) => {
        const props = (feature && feature.properties) || {};
        const fill = colorForGeolFeature(props, layerKey);
        return {
          fillColor: fill,
          fillOpacity: state.geolOpacity,
          color: strokeColor || "#434a46",
          weight: layerKey === "detailed" || layerKey === "surficial" ? 0.65 : 0.5,
          opacity: Math.min(0.85, state.geolOpacity + 0.15),
        };
      },
    });
    group.addLayer(geoLayer);
    reportCount(layerKey, features.length.toLocaleString("en-US"));
  }

  function setDetailedData(geojson) {
    renderPolygonLayer("detailed", geojson, "geolDetailedPane", renderers.detailed, "#37423a");
  }

  function setBedrockData(geojson) {
    renderPolygonLayer("bedrock", geojson, "geolBedrockPane", renderers.bedrock, "#5a564c");
  }

  function setSurficialData(geojson) {
    renderPolygonLayer("surficial", geojson, "geolSurficialPane", renderers.surficial, "#3f463f");
  }

  function setAquifersData(geojson) {
    renderPolygonLayer("aquifers", geojson, "aquiferPane", renderers.aquifer, "#2c5d7c");
  }

  function setLandslidesData(geojson) {
    renderPolygonLayer("landslides", geojson, "landslidePane", renderers.landslide, "#a84a28");
  }

  function setGeologyUnitCatalog(catalog) {
    state.geologyCatalog = catalog || null;
    unifiedGeolLayer.setCatalog(state.geologyCatalog);
    if (inspector && typeof inspector.setGeologyUnitCatalog === "function") {
      inspector.setGeologyUnitCatalog(state.geologyCatalog);
    }
  }

  function setWellsElevationIndex(wells3d) {
    state.wellsElevationIndex = wells3d || null;
    state.wellsElevMap = buildWellsElevationMap(wells3d);
    if (inspector && typeof inspector.setWellsElevationIndex === "function") {
      inspector.setWellsElevationIndex(state.wellsElevationIndex);
    }
  }

  function setGeologyOpacity(opacityFraction) {
    state.geolOpacity = Math.max(0, Math.min(1, opacityFraction));
    unifiedGeolLayer.setOpacity(state.geolOpacity);
    ngmdb24kLayer.setOpacity(state.geolOpacity);
    ngmdb63kLayer.setOpacity(state.geolOpacity);
    for (const key of ["detailed", "bedrock", "surficial", "aquifers", "landslides"]) {
      state.layers[key].eachLayer((geoLayer) => {
        if (typeof geoLayer.setStyle === "function") {
          geoLayer.setStyle({
            fillOpacity: state.geolOpacity,
            opacity: Math.min(0.85, state.geolOpacity + 0.15),
          });
        }
      });
    }
  }

  // ---- Faults Layer ----
  function setFaultsData(geojson) {
    state.rawData.faults = geojson;
    const group = state.layers.faults;
    group.clearLayers();
    const features = (geojson && geojson.features) || [];
    if (!features.length) {
      reportCount("faults", "0");
      return;
    }

    const layer = L.geoJSON(geojson, {
      pane: "faultPane",
      renderer: renderers.fault,
      pointToLayer: (_f, latlng) =>
        L.circleMarker(latlng, {
          pane: "faultPane",
          renderer: renderers.fault,
          radius: 4.5,
          color: "#8c3d1e",
          weight: 1.5,
          fillColor: "#f7f6f2",
          fillOpacity: 0.9,
        }),
      style: (feature) => {
        const p = (feature && feature.properties) || {};
        const name = String(p.name || p.fault_name || "").toLowerCase();
        const fclass = String(p.fault_class || "").toLowerCase();
        const isTeton = name.includes("teton") || fclass.includes("teton");
        return {
          color: isTeton ? "#8c3d1e" : "#9e6b24",
          weight: isTeton ? 2.4 : 1.5,
          dashArray: isTeton ? null : "5 4",
          opacity: 0.88,
        };
      },
      onEachFeature: (feature, lyr) => {
        const p = feature.properties || {};
        const label = p.name || p.fault_name || "Mapped Fault";
        lyr.bindTooltip(esc(label), { sticky: true });
        lyr.on("click", async (e) => {
          if (interceptPlumePick(e)) return;
          markHandled(e);
          clearSelectionHighlight();
          const token = ++geolClickToken;
          const hits = await collectGeologyAt(e.latlng);
          if (token !== geolClickToken) return;
          hits.unshift({ layerType: "fault", props: p, color: "#9e6b24" });
          inspector.showGeologyStack(hits, e.latlng);
        });
      },
    });
    group.addLayer(layer);
    reportCount("faults", features.length.toLocaleString("en-US"));
  }

  // ---- EPA 303(d) Impaired Streams ----
  function setImpairedStreamsData(geojson) {
    state.rawData.impaired = geojson;
    const { count } = addImpairedStreamsLayer(L, state.layers.impaired, geojson, {
      pane: "streamsPane",
      renderer: renderers.streams,
      onClick: (p, e) => {
        if (interceptPlumePick(e)) return;
        markHandled(e);
        clearSelectionHighlight();
        inspector.showImpairedStream(p);
      },
    });
    reportCount("impaired", count.toLocaleString("en-US"));
  }

  // ---- Water Quality Stations (WQP) ----
  function renderWqpStations() {
    const { visibleCount, totalCount } = addWqpMarkersLayer(
      L,
      state.layers.wqp,
      state.rawData.wqp,
      {
        paramFilter: state.wqpParam,
        pane: "wqpPane",
        renderer: renderers.wqp,
        onClick: (props, st, latlng, e) => {
          if (interceptPlumePick(e)) return;
          markHandled(e);
          highlightPoint(latlng);
          inspector.showWqpStation(props, st.metricKey);
        },
      }
    );

    reportCount(
      "wqp",
      !totalCount
        ? "0"
        : visibleCount === totalCount
        ? visibleCount.toLocaleString("en-US")
        : `${visibleCount.toLocaleString("en-US")}/${totalCount.toLocaleString("en-US")}`
    );
  }

  function setWqpData(geojson) {
    state.rawData.wqp = geojson;
    renderWqpStations();
  }

  function setWqpParamFilter(paramVal) {
    state.wqpParam = paramVal;
    renderWqpStations();
    return WQP_PARAM_SCALE_NOTES[paramVal] || "";
  }

  // ---- Live USGS Stream Gauges ----
  function setUsgsLiveData(payload) {
    state.rawData.usgsLive = payload;
    const group = state.layers.usgsLive;
    group.clearLayers();
    const sites = (payload && payload.sites) || [];
    if (!sites.length) {
      reportCount("usgsLive", "0");
      return;
    }

    for (const site of sites) {
      if (site.lat == null || site.lon == null) continue;
      const latlng = [site.lat, site.lon];
      const icon = L.divIcon({
        className: "",
        html: `<div class="gauge-marker" aria-hidden="true"></div>`,
        iconSize: [12, 12],
        iconAnchor: [6, 6],
      });
      const marker = L.marker(latlng, { pane: "gaugesPane", icon });
      const flow = site.readings && site.readings["00060"];
      const tip = flow
        ? `${site.name} · ${fmtNum(flow.value, 1)} ${flow.unit || "cfs"}`
        : site.name || site.monitoring_location_id;
      marker.bindTooltip(esc(tip), { direction: "top", offset: [0, -6] });
      marker.on("click", (e) => {
        if (interceptPlumePick(e)) return;
        markHandled(e);
        highlightPoint(latlng);
        inspector.showUsgsGauge(site, payload);
      });
      group.addLayer(marker);
    }
    reportCount("usgsLive", sites.length.toLocaleString("en-US"));
  }

  // ---- WSEO Permitted Wells (Canvas for ~5,847 points) ----
  function renderWells() {
    const geojson = state.rawData.wells;
    const group = state.layers.wells;
    group.clearLayers();
    const features = (geojson && geojson.features) || [];
    if (!features.length) {
      reportCount("wells", "0");
      return;
    }

    const radius = map.getZoom() >= 13 ? 3.5 : 2.5;
    let visible = 0;

    for (const f of features) {
      const coords = f.geometry && f.geometry.coordinates;
      if (!Array.isArray(coords) || coords.length < 2) continue;
      const props = f.properties || {};
      if (!wellMatchesUse(props, state.wellUse)) continue;
      if (!wellMatchesDepth(props, state.wellDepth)) continue;
      if (!wellMatchesPriorityYear(props, state.wellMaxPriorityYear)) continue;
      visible++;

      const latlng = [coords[1], coords[0]];
      const marker = L.circleMarker(latlng, {
        pane: "wellsPane",
        renderer: renderers.wells,
        radius,
        color: "#ffffff",
        weight: 0.4,
        fillColor: wellDepthColor(props.total_depth_ft),
        fillOpacity: 0.72,
      });

      marker.bindTooltip(
        () => {
          const wrKey = props.wr_number || props.id || "";
          const elev = wrKey ? state.wellsElevMap.get(String(wrKey)) || null : null;
          return renderWellTooltipCard(props, { elev });
        },
        {
          className: "well-hover-tip",
          sticky: false,
          direction: "top",
          offset: [0, -5],
        }
      );
      marker.on("click", (e) => {
        if (interceptPlumePick(e)) return;
        markHandled(e);
        highlightPoint(latlng);
        inspector.showWell(props);
      });
      group.addLayer(marker);
    }

    reportCount(
      "wells",
      visible === features.length
        ? visible.toLocaleString("en-US")
        : `${visible.toLocaleString("en-US")}/${features.length.toLocaleString("en-US")}`
    );
  }

  function setWellsData(geojson) {
    state.rawData.wells = geojson;
    renderWells();
  }

  function setWellFilters({ use, depth }) {
    if (use !== undefined) state.wellUse = use;
    if (depth !== undefined) state.wellDepth = depth;
    renderWells();
  }

  function setWellPriorityYearFilter(maxYear) {
    const next =
      maxYear === null || maxYear === undefined || maxYear === "" || !Number.isFinite(Number(maxYear))
        ? null
        : Math.trunc(Number(maxYear));
    if (state.wellMaxPriorityYear === next) return;
    state.wellMaxPriorityYear = next;
    renderWells();
  }

  // ---- USGS Groundwater Level Wells (72019) ----
  function setGwLevelsData(data) {
    state.rawData.gwLevels = data;
    const group = state.layers.gwLevels;
    group.clearLayers();
    const sitesObj = (data && data.sites) || {};
    const entries = Object.entries(sitesObj);
    if (!entries.length) {
      reportCount("gwLevels", "0");
      return;
    }

    let count = 0;
    for (const [siteId, site] of entries) {
      const coords = site && site.coords;
      if (!Array.isArray(coords) || coords.length < 2) continue;
      count++;
      const latlng = [coords[1], coords[0]];
      const marker = L.circleMarker(latlng, {
        pane: "gwPane",
        renderer: renderers.gw,
        radius: site.n > 5 ? 4.8 : 3.8,
        color: "#ffffff",
        weight: 1.1,
        fillColor: "#4a6b53",
        fillOpacity: 0.9,
      });

      const tip = `${site.name || siteId} · ${fmtNum(site.latest_ft, 1)} ft bls (n=${site.n ?? 0})`;
      marker.bindTooltip(esc(tip), { direction: "top", offset: [0, -4] });
      marker.on("click", (e) => {
        if (interceptPlumePick(e)) return;
        markHandled(e);
        highlightPoint(latlng);
        inspector.showGwLevel(siteId, site);
      });
      group.addLayer(marker);
    }
    reportCount("gwLevels", count.toLocaleString("en-US"));
  }

  // ---- Springs ----
  function setSpringsData(geojson) {
    state.rawData.springs = geojson;
    const group = state.layers.springs;
    group.clearLayers();
    const features = (geojson && geojson.features) || [];
    if (!features.length) {
      reportCount("springs", "0");
      return;
    }

    for (const f of features) {
      const coords = f.geometry && f.geometry.coordinates;
      if (!Array.isArray(coords) || coords.length < 2) continue;
      const props = f.properties || {};
      const latlng = [coords[1], coords[0]];
      const marker = L.circleMarker(latlng, {
        pane: "springsPane",
        renderer: renderers.springs,
        radius: 3.6,
        color: "#4a6b53",
        weight: 1.5,
        fillColor: "#ffffff",
        fillOpacity: 0.92,
      });
      marker.bindTooltip(esc(props.name || props.wr_number || "Spring"), {
        direction: "top",
        offset: [0, -4],
      });
      marker.on("click", (e) => {
        if (interceptPlumePick(e)) return;
        markHandled(e);
        highlightPoint(latlng);
        inspector.showSpring(props);
      });
      group.addLayer(marker);
    }
    reportCount("springs", features.length.toLocaleString("en-US"));
  }

  // ---- Unified Map Click for Geology Stack ----
  async function collectGeologyAt(latlng) {
    const hits = [];

    // 1. Query seamless multi-tier vector tiles FIRST when unifiedGeol is enabled
    let unifiedHit = null;
    if (state.enabled.unifiedGeol) {
      unifiedHit = await unifiedGeolLayer.queryAtLatLng(latlng, map.getZoom());
      if (unifiedHit) {
        hits.push(unifiedHit);
      }
    }

    // 2. Also include enabled hazard/aquifer overlays
    for (const [stateKey, layerType] of [
      ["landslides", "landslide"],
      ["aquifers", "aquifer"],
    ]) {
      if (!state.enabled[stateKey]) continue;
      const list = state.polyIndex[stateKey] || [];
      for (const item of list) {
        if (featureContainsPoint(item, latlng.lng, latlng.lat)) {
          hits.push({
            layerType,
            props: item.feature.properties || {},
            color: item.color,
          });
          break;
        }
      }
    }

    // 3. Query any explicitly enabled legacy vector geology layers, or fall back to MVT / preloaded indices
    const geolVectorOrder = [
      ["detailed", "detailed"],
      ["surficial", "surficial"],
      ["bedrock", "bedrock"],
    ];
    const explicitGeol = geolVectorOrder.filter(([k]) => Boolean(state.enabled[k]));
    const hasLegacyPoly = geolVectorOrder.some(([k]) => (state.polyIndex[k] || []).length > 0);
    const rasterOnly =
      !state.enabled.unifiedGeol && (state.enabled.ngmdb24k || state.enabled.ngmdb63k);

    if (!unifiedHit && !explicitGeol.length && rasterOnly && !hasLegacyPoly) {
      unifiedHit = await unifiedGeolLayer.queryAtLatLng(latlng, map.getZoom());
      if (unifiedHit) {
        hits.push(unifiedHit);
      }
    }

    const fallbackGeol =
      !unifiedHit &&
      !explicitGeol.length &&
      (state.enabled.unifiedGeol || state.enabled.ngmdb24k || state.enabled.ngmdb63k)
        ? geolVectorOrder
        : explicitGeol;

    for (const [stateKey, layerType] of fallbackGeol) {
      const list = state.polyIndex[stateKey] || [];
      let bestMatch = null;
      for (const item of list) {
        if (featureContainsPoint(item, latlng.lng, latlng.lat)) {
          bestMatch = item;
          if (stateKey !== "detailed") break;
          const sc = String((item.feature.properties && item.feature.properties.scale) || "");
          if (sc.includes("24")) break; // prefer 1:24k over 1:62.5k when overlapping
        }
      }
      if (bestMatch) {
        hits.push({
          layerType,
          props: bestMatch.feature.properties || {},
          color: bestMatch.color,
        });
      }
    }
    return hits;
  }

  map.on("click", async (e) => {
    if (e.originalEvent && e.originalEvent._waterMapHandled) return;
    if (state.plumePickMode) {
      if (typeof plumeDropHandler === "function" && e.latlng) {
        plumeDropHandler(e.latlng);
      }
      return;
    }
    const token = ++geolClickToken;
    const hits = await collectGeologyAt(e.latlng);
    if (token !== geolClickToken) return;
    if (hits.length) {
      highlightPoint(e.latlng);
      inspector.showGeologyStack(hits, e.latlng);
    }
  });

  // ---- Visibility toggles ----
  function setLayerVisible(key, visible) {
    state.enabled[key] = Boolean(visible);
    const grp = state.layers[key];
    if (!grp) return;
    if (visible) {
      if (!map.hasLayer(grp)) grp.addTo(map);
    } else {
      if (map.hasLayer(grp)) map.removeLayer(grp);
    }
  }

  function flyToArea(areaKeyOrCoords) {
    if (typeof areaKeyOrCoords === "string") {
      const target = FOCUS_AREAS[areaKeyOrCoords] || FOCUS_AREAS.all;
      map.flyTo(target.center, target.zoom, { duration: 0.7 });
      return;
    }
    if (areaKeyOrCoords && Array.isArray(areaKeyOrCoords.bbox) && areaKeyOrCoords.bbox.length === 4) {
      const [w, s, e, n] = areaKeyOrCoords.bbox;
      map.flyToBounds(
        [
          [s, w],
          [n, e],
        ],
        { padding: [24, 24], duration: 0.7, maxZoom: 14 }
      );
      return;
    }
    if (areaKeyOrCoords && Array.isArray(areaKeyOrCoords.center) && areaKeyOrCoords.center.length >= 2) {
      let [a, b] = areaKeyOrCoords.center;
      // Normalize GeoJSON [lon, lat] (e.g., [-110.875, 43.475]) to Leaflet [lat, lon]
      const latlng = a < 0 && b > 0 ? [b, a] : [a, b];
      map.flyTo(latlng, areaKeyOrCoords.zoom || 13, { duration: 0.7 });
      return;
    }
    if (
      areaKeyOrCoords &&
      Number.isFinite(Number(areaKeyOrCoords.lat)) &&
      Number.isFinite(Number(areaKeyOrCoords.lon))
    ) {
      map.flyTo([Number(areaKeyOrCoords.lat), Number(areaKeyOrCoords.lon)], areaKeyOrCoords.zoom || 13, {
        duration: 0.7,
      });
    }
  }

  function flyToLatLng(lat, lon, zoom = 14) {
    if (!Number.isFinite(Number(lat)) || !Number.isFinite(Number(lon))) return;
    map.flyTo([Number(lat), Number(lon)], zoom, { duration: 0.7 });
  }

  function findWellPropsById(wellId) {
    if (!wellId) return null;
    const target = String(wellId);
    const features = (state.rawData.wells && state.rawData.wells.features) || [];
    for (let i = 0; i < features.length; i++) {
      const p = features[i] && features[i].properties;
      if (!p) continue;
      if (String(p.wr_number || "") === target || String(p.id || "") === target) {
        return p;
      }
    }
    return null;
  }

  function invalidateSize() {
    map.invalidateSize();
  }

  return {
    map,
    setBasemap,
    setLegendColorMap,
    setGeologyUnitCatalog,
    setWellsElevationIndex,
    setDetailedData,
    setBedrockData,
    setSurficialData,
    setAquifersData,
    setLandslidesData,
    setFaultsData,
    setImpairedStreamsData,
    setWqpData,
    setWqpParamFilter,
    setUsgsLiveData,
    setWellsData,
    setWellFilters,
    setWellPriorityYearFilter,
    setGwLevelsData,
    setSpringsData,
    setLayerVisible,
    setGeologyOpacity,
    setPlumePickMode,
    setPlumeDropHandler,
    flyToArea,
    flyToLatLng,
    highlightPoint,
    findWellPropsById,
    invalidateSize,
    clearSelectionHighlight,
    WQP_PARAM_SCALE_NOTES,
  };
}
