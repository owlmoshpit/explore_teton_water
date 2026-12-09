// 100% Client-Side Static Port of server.py HydroCrossSectionEngine.compute
// Lazily fetches data/hydro_grid.bin, data/hydro_grid_meta.json, data/wells_3d.json,
// and data/faults.geojson with Promise memoization & AbortController support.

import { appUrl } from "./shared.js";

const M_TO_MI = 1.0 / 1609.344;
const EARTH_RADIUS_M = 6371008.8;
const DEG_TO_RAD = Math.PI / 180;
const RAD_TO_DEG = 180 / Math.PI;
const WGS_A = 6378137.0;
const WGS_E2 = 0.00669437999014;

function round1(v) {
  return Math.round(v * 10) / 10;
}

function round3(v) {
  return Math.round(v * 1000) / 1000;
}

function round5(v) {
  return Math.round(v * 100000) / 100000;
}

function haversineM(lon1, lat1, lon2, lat2) {
  const phi1 = lat1 * DEG_TO_RAD;
  const phi2 = lat2 * DEG_TO_RAD;
  const dphi = phi2 - phi1;
  const dlam = (lon2 - lon1) * DEG_TO_RAD;
  const sinDphi = Math.sin(dphi * 0.5);
  const sinDlam = Math.sin(dlam * 0.5);
  const a = sinDphi * sinDphi + Math.cos(phi1) * Math.cos(phi2) * sinDlam * sinDlam;
  return 2.0 * EARTH_RADIUS_M * Math.asin(Math.min(1.0, Math.sqrt(Math.max(0.0, a))));
}

function transectDirection(dxM, dyM) {
  const angle = (Math.atan2(dxM, dyM) * RAD_TO_DEG + 360.0) % 360.0;
  const dirs = ["S → N", "SW → NE", "W → E", "NW → SE", "N → S", "NE → SW", "E → W", "SE → NW"];
  const idx = Math.floor((angle + 22.5) / 45.0) % 8;
  return dirs[idx];
}

function resolveAssetUrl(relPath, basePath = "") {
  const clean = String(relPath || "").replace(/^\/+/, "");
  if (basePath) {
    const bp = String(basePath).replace(/\/+$/, "");
    return `${bp}/${clean}`;
  }
  return appUrl(clean);
}

async function fetchJsonWithSignal(url, signal) {
  const resp = await fetch(url, {
    headers: { Accept: "application/json" },
    signal,
  });
  if (!resp.ok) throw new Error(`HTTP ${resp.status} for ${url}`);
  return resp.json();
}

async function fetchBufferWithSignal(url, signal) {
  const resp = await fetch(url, { signal });
  if (!resp.ok) throw new Error(`HTTP ${resp.status} for ${url}`);
  return resp.arrayBuffer();
}

function parseWellsAndLandmarks(wdoc) {
  const wells = [];
  const landmarks = [];
  if (!wdoc || typeof wdoc !== "object") return { wells, landmarks };

  const cols = Array.isArray(wdoc.columns) ? wdoc.columns : [];
  const colIdx = new Map();
  for (let i = 0; i < cols.length; i++) colIdx.set(cols[i], i);

  const palette = Array.isArray(wdoc.geol_palette) ? wdoc.geol_palette : [];
  const rows = Array.isArray(wdoc.rows) ? wdoc.rows : [];
  const iLon = colIdx.get("lon");
  const iLat = colIdx.get("lat");
  const iId = colIdx.get("id");
  const iSrc = colIdx.get("src");
  const iGround = colIdx.get("ground_elev_ft");
  const iBot = colIdx.get("bottom_elev_ft");
  const iWat = colIdx.get("water_elev_ft");
  const iPump = colIdx.get("pump_elev_ft");
  const iZTop = colIdx.get("zone_top_elev_ft");
  const iZBot = colIdx.get("zone_bot_elev_ft");
  const iDepth = colIdx.get("total_depth_ft");
  const iSwl = colIdx.get("static_water_level_ft");
  const iYield = colIdx.get("yield_gpm");
  const iUses = colIdx.get("uses");
  const iGeolSym = colIdx.get("geol_symbol");
  const iGeolIdx = colIdx.get("geol_idx");
  const iAqClass = colIdx.get("aquifer_class");
  const iWtElig = colIdx.get("wt_eligible");
  const iAddr = colIdx.get("address");

  if (iLon !== undefined && iLat !== undefined) {
    for (let r = 0; r < rows.length; r++) {
      const row = rows[r];
      const lonV = row[iLon];
      const latV = row[iLat];
      if (lonV === null || lonV === undefined || latV === null || latV === undefined) continue;
      let geolSym = iGeolSym !== undefined ? row[iGeolSym] : null;
      if (!geolSym && iGeolIdx !== undefined) {
        const gi = row[iGeolIdx];
        if (gi != null && gi >= 0 && gi < palette.length) {
          geolSym = palette[gi]?.symbol || null;
        }
      }
      wells.push({
        id: iId !== undefined ? row[iId] : null,
        src: iSrc !== undefined ? row[iSrc] : null,
        lon: Number(lonV),
        lat: Number(latV),
        ground_elev_ft: iGround !== undefined ? row[iGround] : null,
        bottom_elev_ft: iBot !== undefined ? row[iBot] : null,
        water_elev_ft: iWat !== undefined ? row[iWat] : null,
        pump_elev_ft: iPump !== undefined ? row[iPump] : null,
        zone_top_elev_ft: iZTop !== undefined ? row[iZTop] : null,
        zone_bot_elev_ft: iZBot !== undefined ? row[iZBot] : null,
        total_depth_ft: iDepth !== undefined ? row[iDepth] : null,
        static_water_level_ft: iSwl !== undefined ? row[iSwl] : null,
        yield_gpm: iYield !== undefined ? row[iYield] : null,
        uses: iUses !== undefined ? row[iUses] : null,
        geol_symbol: geolSym,
        aquifer_class: iAqClass !== undefined ? row[iAqClass] : null,
        wt_eligible: iWtElig !== undefined ? row[iWtElig] : null,
        address: iAddr !== undefined && iAddr < row.length ? row[iAddr] : null,
      });
    }
  }

  const lmDict = wdoc.landmarks;
  if (lmDict && typeof lmDict === "object") {
    for (const lm of Object.values(lmDict)) {
      if (lm && typeof lm === "object" && lm.lon != null && lm.lat != null) {
        landmarks.push(lm);
      }
    }
  }

  return { wells, landmarks };
}

function parseFaults(fdoc) {
  const parsed = [];
  const features = Array.isArray(fdoc?.features) ? fdoc.features : [];
  for (let i = 0; i < features.length; i++) {
    const feat = features[i];
    const geom = feat?.geometry;
    if (!geom || !geom.coordinates) continue;
    let lines = null;
    if (geom.type === "LineString") {
      lines = [geom.coordinates];
    } else if (geom.type === "MultiLineString") {
      lines = geom.coordinates;
    } else {
      continue;
    }

    const segs = [];
    let minX = Infinity;
    let minY = Infinity;
    let maxX = -Infinity;
    let maxY = -Infinity;

    for (let li = 0; li < lines.length; li++) {
      const line = lines[li];
      if (!Array.isArray(line) || line.length < 2) continue;
      for (let j = 0; j < line.length - 1; j++) {
        const ax = Number(line[j][0]);
        const ay = Number(line[j][1]);
        const bx = Number(line[j + 1][0]);
        const by = Number(line[j + 1][1]);
        if (!Number.isFinite(ax) || !Number.isFinite(ay) || !Number.isFinite(bx) || !Number.isFinite(by)) {
          continue;
        }
        segs.push([ax, ay, bx, by]);
        if (ax < minX) minX = ax;
        if (bx < minX) minX = bx;
        if (ax > maxX) maxX = ax;
        if (bx > maxX) maxX = bx;
        if (ay < minY) minY = ay;
        if (by < minY) minY = by;
        if (ay > maxY) maxY = ay;
        if (by > maxY) maxY = by;
      }
    }

    if (segs.length) {
      const props = feat.properties || {};
      parsed.push({
        minX,
        minY,
        maxX,
        maxY,
        segs,
        name: String(props.name || props.fault_name || "Mapped fault"),
        faultClass: String(props.fault_class || "fault"),
        slipSense: props.slip_sense ?? null,
      });
    }
  }
  return parsed;
}

export function createTransectSlicer({
  loadWells3d = null,
  loadFaults = null,
  basePath = "",
} = {}) {
  let loaded = false;
  let loadPromise = null;
  let activeController = null;

  let meta = null;
  let gridBuffer = null;
  let gridView = null;
  let groundOff = 0;
  let groundScale = 2.0;
  let groundNodata = 0;
  let wtOff = 0;
  let wtScale = 2.0;
  let wtNodata = 0;
  let geolOff = 0;
  let geolNodata = 65535;
  let palette = [];
  let wells = [];
  let landmarks = [];
  let faults = [];

  function readU16(layerOffset, cellIdx) {
    return gridView.getUint16(layerOffset + (cellIdx << 1), true);
  }

  function sampleContinuous(layerOffset, scale, nodata, rF, cF, rowNn, colNn, nx, ny) {
    const r0 = Math.floor(rF);
    const c0 = Math.floor(cF);
    const r1 = r0 + 1;
    const c1 = c0 + 1;
    if (r0 >= 0 && r1 < ny && c0 >= 0 && c1 < nx) {
      const v00 = readU16(layerOffset, r0 * nx + c0);
      const v01 = readU16(layerOffset, r0 * nx + c1);
      const v10 = readU16(layerOffset, r1 * nx + c0);
      const v11 = readU16(layerOffset, r1 * nx + c1);
      if (v00 !== nodata && v01 !== nodata && v10 !== nodata && v11 !== nodata) {
        const dr = rF - r0;
        const dc = cF - c0;
        const top = v00 * (1.0 - dc) + v01 * dc;
        const bot = v10 * (1.0 - dc) + v11 * dc;
        return round1((top * (1.0 - dr) + bot * dr) / scale);
      }
    }

    const val = readU16(layerOffset, rowNn * nx + colNn);
    if (val === nodata) return null;
    return round1(val / scale);
  }

  function abort() {
    if (activeController) {
      activeController.abort();
      activeController = null;
    }
    if (!loaded) {
      loadPromise = null;
    }
  }

  async function ensureLoaded(externalSignal = null) {
    if (loaded && meta && gridView) return true;
    if (externalSignal && externalSignal.aborted) {
      throw new DOMException("Transect load aborted", "AbortError");
    }

    if (!loadPromise) {
      const controller = typeof AbortController !== "undefined" ? new AbortController() : null;
      activeController = controller;
      const sig = controller ? controller.signal : undefined;

      const metaUrl = resolveAssetUrl("data/hydro_grid_meta.json", basePath);
      const binUrl = resolveAssetUrl("data/hydro_grid.bin", basePath);
      const wellsUrl = resolveAssetUrl("data/wells_3d.json", basePath);
      const faultsUrl = resolveAssetUrl("data/faults.geojson", basePath);

      const wellsP =
        typeof loadWells3d === "function"
          ? Promise.resolve(loadWells3d()).catch(() => null)
          : fetchJsonWithSignal(wellsUrl, sig).catch(() => null);
      const faultsP =
        typeof loadFaults === "function"
          ? Promise.resolve(loadFaults()).catch(() => null)
          : fetchJsonWithSignal(faultsUrl, sig).catch(() => null);

      loadPromise = Promise.all([
        fetchJsonWithSignal(metaUrl, sig),
        fetchBufferWithSignal(binUrl, sig),
        wellsP,
        faultsP,
      ])
        .then(([metaDoc, binBuf, wDoc, fDoc]) => {
          meta = metaDoc;
          gridBuffer = binBuf;
          gridView = new DataView(binBuf);

          const nx = Number(meta.nx);
          const ny = Number(meta.ny);
          const layersByName = new Map();
          for (const lyr of Array.isArray(meta.layers) ? meta.layers : []) {
            if (lyr && lyr.name) layersByName.set(lyr.name, lyr);
          }

          const gLyr = layersByName.get("ground_ft_x2") || { byte_offset: 0, scale: 2.0, nodata: 0 };
          const wLyr = layersByName.get("wt_ft_x2") || {
            byte_offset: nx * ny * 2,
            scale: 2.0,
            nodata: 0,
          };
          const uLyr = layersByName.get("geol_idx") || {
            byte_offset: nx * ny * 4,
            scale: 1.0,
            nodata: 65535,
          };

          groundOff = Number(gLyr.byte_offset ?? 0);
          groundScale = Number(gLyr.scale ?? 2.0);
          groundNodata = Number(gLyr.nodata ?? 0);
          wtOff = Number(wLyr.byte_offset ?? nx * ny * 2);
          wtScale = Number(wLyr.scale ?? 2.0);
          wtNodata = Number(wLyr.nodata ?? 0);
          geolOff = Number(uLyr.byte_offset ?? nx * ny * 4);
          geolNodata = Number(uLyr.nodata ?? 65535);
          palette = Array.isArray(meta.geol_palette) ? meta.geol_palette : [];

          const parsedW = parseWellsAndLandmarks(wDoc);
          wells = parsedW.wells;
          landmarks = parsedW.landmarks;
          faults = parseFaults(fDoc);

          loaded = true;
          activeController = null;
          return true;
        })
        .catch((err) => {
          loadPromise = null;
          activeController = null;
          throw err;
        });
    }

    if (!externalSignal) {
      return loadPromise;
    }

    return new Promise((resolve, reject) => {
      if (externalSignal.aborted) {
        reject(new DOMException("Transect load aborted", "AbortError"));
        return;
      }
      const onAbort = () => reject(new DOMException("Transect load aborted", "AbortError"));
      externalSignal.addEventListener("abort", onAbort, { once: true });
      loadPromise.then(
        (res) => {
          externalSignal.removeEventListener("abort", onAbort);
          resolve(res);
        },
        (err) => {
          externalSignal.removeEventListener("abort", onAbort);
          reject(err);
        }
      );
    });
  }

  async function computeTransect({
    lon1,
    lat1,
    lon2,
    lat2,
    corridorM = 500,
    samples = 180,
    title = null,
    id = "custom",
    shortLabel = "Custom Transect",
    signal = null,
  }) {
    const x1 = Number(lon1);
    const y1 = Number(lat1);
    const x2 = Number(lon2);
    const y2 = Number(lat2);
    if (!Number.isFinite(x1) || !Number.isFinite(y1) || !Number.isFinite(x2) || !Number.isFinite(y2)) {
      throw new Error("Transect coordinates must be finite numbers.");
    }

    await ensureLoaded(signal);
    if (signal && signal.aborted) {
      throw new DOMException("Transect computation aborted", "AbortError");
    }

    const [west, , , north] = meta.bbox;
    const nx = Number(meta.nx);
    const ny = Number(meta.ny);
    const dxDeg = Number(meta.dx_deg);
    const dyDeg = Number(meta.dy_deg);
    const nSamples = Math.max(2, Math.round(Number(samples) || 180));
    const corrM = Math.max(50, Number(corridorM) || 500);

    const lengthM = haversineM(x1, y1, x2, y2);
    if (lengthM < 1.0) {
      throw new Error("Transect start and end points must be distinct.");
    }
    const lengthMi = lengthM * M_TO_MI;

    // Local tangent-plane metric conversion at transect mid-latitude (identical to server.py)
    const latMidR = 0.5 * (y1 + y2) * DEG_TO_RAD;
    const sinLat = Math.sin(latMidR);
    const cosLat = Math.cos(latMidR);
    const denom = Math.sqrt(1.0 - WGS_E2 * sinLat * sinLat);
    const mPerDegLat = (DEG_TO_RAD * WGS_A * (1.0 - WGS_E2)) / (denom * denom * denom);
    const mPerDegLon = (DEG_TO_RAD * WGS_A * cosLat) / denom;

    const dxM = (x2 - x1) * mPerDegLon;
    const dyM = (y2 - y1) * mPerDegLat;
    const planeLenM = Math.hypot(dxM, dyM);
    const ux = dxM / planeLenM;
    const uy = dyM / planeLenM;

    const distMiArr = new Array(nSamples);
    const lonArr = new Array(nSamples);
    const latArr = new Array(nSamples);
    const groundArr = new Array(nSamples);
    const wtArr = new Array(nSamples);
    const geolArr = new Array(nSamples);

    const stepDenom = Math.max(1, nSamples - 1);
    for (let i = 0; i < nSamples; i++) {
      const t = i / stepDenom;
      const lon = x1 + t * (x2 - x1);
      const lat = y1 + t * (y2 - y1);
      const dMi = t * lengthMi;

      distMiArr[i] = round3(dMi);
      lonArr[i] = round5(lon);
      latArr[i] = round5(lat);

      const colNn = Math.floor((lon - west) / dxDeg);
      const rowNn = Math.floor((north - lat) / dyDeg);
      if (rowNn >= 0 && rowNn < ny && colNn >= 0 && colNn < nx) {
        const rF = (north - lat) / dyDeg - 0.5;
        const cF = (lon - west) / dxDeg - 0.5;
        const gVal = sampleContinuous(groundOff, groundScale, groundNodata, rF, cF, rowNn, colNn, nx, ny);
        const wVal = sampleContinuous(wtOff, wtScale, wtNodata, rF, cF, rowNn, colNn, nx, ny);
        const rawGidx = readU16(geolOff, rowNn * nx + colNn);
        const gidx = rawGidx === geolNodata || rawGidx >= palette.length ? -1 : rawGidx;
        groundArr[i] = gVal;
        wtArr[i] = wVal;
        geolArr[i] = gidx;
      } else {
        groundArr[i] = null;
        wtArr[i] = null;
        geolArr[i] = -1;
      }
    }

    // Build contiguous geology segments
    const geolSegments = [];
    let segStart = 0;
    for (let i = 1; i <= nSamples; i++) {
      if (i === nSamples || geolArr[i] !== geolArr[segStart]) {
        const gidx = geolArr[segStart];
        const seg = {
          start_mi: distMiArr[segStart],
          end_mi: distMiArr[Math.min(i, nSamples - 1)],
          geol_idx: gidx,
        };
        if (gidx >= 0 && gidx < palette.length) {
          const pe = palette[gidx];
          seg.symbol = pe.symbol;
          seg.name = pe.name;
          seg.color_hex = pe.color_hex;
          seg.tier = pe.tier;
        } else {
          seg.symbol = null;
          seg.name = null;
          seg.color_hex = "#d9d6ce";
          seg.tier = null;
        }
        geolSegments.push(seg);
        segStart = i;
      }
    }

    // Fault crossings via exact 2D segment-segment intersection
    const tMinX = Math.min(x1, x2);
    const tMaxX = Math.max(x1, x2);
    const tMinY = Math.min(y1, y2);
    const tMaxY = Math.max(y1, y2);
    const d1x = x2 - x1;
    const d1y = y2 - y1;

    const rawCrossings = [];
    for (let fi = 0; fi < faults.length; fi++) {
      const f = faults[fi];
      if (f.maxX < tMinX || f.minX > tMaxX || f.maxY < tMinY || f.minY > tMaxY) continue;
      const segs = f.segs;
      for (let si = 0; si < segs.length; si++) {
        const [ax, ay, bx, by] = segs[si];
        if (Math.max(ax, bx) < tMinX || Math.min(ax, bx) > tMaxX || Math.max(ay, by) < tMinY || Math.min(ay, by) > tMaxY) {
          continue;
        }
        const d2x = bx - ax;
        const d2y = by - ay;
        const cross = d1x * d2y - d1y * d2x;
        if (Math.abs(cross) <= 1e-15) continue;
        const qx = ax - x1;
        const qy = ay - y1;
        const tHit = (qx * d2y - qy * d2x) / cross;
        if (tHit < 0.0 || tHit > 1.0) continue;
        const uHit = (qx * d1y - qy * d1x) / cross;
        if (uHit < 0.0 || uHit > 1.0) continue;
        rawCrossings.push({
          dist_mi: round3(tHit * lengthMi),
          name: f.name,
          fault_class: f.faultClass,
          slip_sense: f.slipSense,
        });
      }
    }

    rawCrossings.sort((a, b) => {
      if (a.dist_mi !== b.dist_mi) return a.dist_mi - b.dist_mi;
      if (a.fault_class !== b.fault_class) return a.fault_class < b.fault_class ? -1 : 1;
      return a.name < b.name ? -1 : a.name > b.name ? 1 : 0;
    });

    const faultCrossings = [];
    for (let i = 0; i < rawCrossings.length; i++) {
      const fc = rawCrossings[i];
      let dup = false;
      for (let j = 0; j < faultCrossings.length; j++) {
        const prev = faultCrossings[j];
        if (
          Math.abs(fc.dist_mi - prev.dist_mi) < 0.03 &&
          fc.name === prev.name &&
          fc.fault_class === prev.fault_class
        ) {
          dup = true;
          break;
        }
      }
      if (!dup) faultCrossings.push(fc);
    }

    // Project wells within corridorM orthogonal distance
    const padLon = corrM / mPerDegLon + 1e-4;
    const padLat = corrM / mPerDegLat + 1e-4;
    const wMinX = tMinX - padLon;
    const wMaxX = tMaxX + padLon;
    const wMinY = tMinY - padLat;
    const wMaxY = tMaxY + padLat;

    const projectedWells = [];
    for (let i = 0; i < wells.length; i++) {
      const w = wells[i];
      if (w.lon < wMinX || w.lon > wMaxX || w.lat < wMinY || w.lat > wMaxY) continue;
      const rx = (w.lon - x1) * mPerDegLon;
      const ry = (w.lat - y1) * mPerDegLat;
      const alongM = rx * ux + ry * uy;
      if (alongM < 0.0 || alongM > planeLenM) continue;
      const signedPerpM = -rx * uy + ry * ux;
      if (Math.abs(signedPerpM) > corrM) continue;
      projectedWells.push({
        id: w.id,
        src: w.src,
        dist_mi: round3((alongM / planeLenM) * lengthMi),
        offset_m: round1(signedPerpM),
        ground_elev_ft: w.ground_elev_ft,
        bottom_elev_ft: w.bottom_elev_ft,
        water_elev_ft: w.water_elev_ft,
        pump_elev_ft: w.pump_elev_ft,
        zone_top_elev_ft: w.zone_top_elev_ft,
        zone_bot_elev_ft: w.zone_bot_elev_ft,
        total_depth_ft: w.total_depth_ft,
        static_water_level_ft: w.static_water_level_ft,
        yield_gpm: w.yield_gpm,
        uses: w.uses,
        geol_symbol: w.geol_symbol,
        aquifer_class: w.aquifer_class,
        wt_eligible: w.wt_eligible,
        address: w.address,
      });
    }
    projectedWells.sort((a, b) => {
      if (a.dist_mi !== b.dist_mi) return a.dist_mi - b.dist_mi;
      return Math.abs(a.offset_m) - Math.abs(b.offset_m);
    });

    // Nearby landmarks (within 1,500 m)
    const transectLandmarks = [];
    for (let i = 0; i < landmarks.length; i++) {
      const lm = landmarks[i];
      const rx = (Number(lm.lon) - x1) * mPerDegLon;
      const ry = (Number(lm.lat) - y1) * mPerDegLat;
      const al = rx * ux + ry * uy;
      const pp = Math.abs(-rx * uy + ry * ux);
      if (al >= -250.0 && al <= planeLenM + 250.0 && pp <= 1500.0) {
        const clampedAl = Math.max(0.0, Math.min(planeLenM, al));
        transectLandmarks.push({
          id: lm.id,
          label: lm.label,
          dist_mi: round3((clampedAl / planeLenM) * lengthMi),
          offset_m: round1(pp),
          elev_ft: lm.elev_ft ?? null,
        });
      }
    }
    transectLandmarks.sort((a, b) => {
      if (a.dist_mi !== b.dist_mi) return a.dist_mi - b.dist_mi;
      return a.offset_m - b.offset_m;
    });

    const dedupLandmarks = [];
    for (let i = 0; i < transectLandmarks.length; i++) {
      const mk = transectLandmarks[i];
      if (dedupLandmarks.length && Math.abs(mk.dist_mi - dedupLandmarks[dedupLandmarks.length - 1].dist_mi) < 0.18) {
        if (mk.offset_m < dedupLandmarks[dedupLandmarks.length - 1].offset_m) {
          dedupLandmarks[dedupLandmarks.length - 1] = mk;
        }
      } else {
        dedupLandmarks.push(mk);
      }
    }

    const direction = transectDirection(dxM, dyM);
    const resolvedTitle =
      title ||
      `Custom Transect (${y1.toFixed(3)}°N, ${Math.abs(x1).toFixed(3)}°W → ${y2.toFixed(3)}°N, ${Math.abs(x2).toFixed(3)}°W)`;

    return {
      id,
      title: resolvedTitle,
      short_label: shortLabel,
      direction,
      area: "custom",
      start: [round5(x1), round5(y1)],
      end: [round5(x2), round5(y2)],
      length_mi: round3(lengthMi),
      length_m: round1(lengthM),
      default_corridor_m: Math.round(corrM),
      max_corridor_m: Math.round(corrM),
      n_samples: nSamples,
      profile: {
        dist_mi: distMiArr,
        lon: lonArr,
        lat: latArr,
        ground_ft: groundArr,
        wt_ft: wtArr,
        geol_idx: geolArr,
      },
      geol_segments: geolSegments,
      fault_crossings: faultCrossings,
      landmarks: dedupLandmarks,
      wells: projectedWells,
    };
  }

  return {
    computeTransect,
    preload: ensureLoaded,
    abort,
    isLoaded: () => loaded,
    getMeta: () => meta,
    getMemoryUsageBytes: () => (gridBuffer ? gridBuffer.byteLength : 0),
  };
}
