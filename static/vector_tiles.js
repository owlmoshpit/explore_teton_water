// HiDPI Canvas Vector Tile Layer for Jackson Hole Seamless Geology (MVT v2.1)

import Pbf from "./vendor/pbf.js";
import { VectorTile, classifyRings } from "./vendor/vector-tile.js";

const DEFAULT_EXTENT = 4096;
const DEFAULT_LRU_CAPACITY = 96;
const DEFAULT_TILE_URL = new URL("./tiles/geology/{z}/{x}/{y}.pbf", import.meta.url)
  .href.replaceAll("%7B", "{")
  .replaceAll("%7D", "}");
const LABEL_FONT =
  '600 10.5px -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif';

/**
 * Convert WGS84 lat/lng to Web Mercator XYZ tile coordinates and local 0..extent coords.
 */
export function latLngToTileCoords(lat, lng, z, extent = DEFAULT_EXTENT) {
  const clampedLat = Math.max(-85.05112878, Math.min(85.05112878, lat));
  const latRad = (clampedLat * Math.PI) / 180;
  const n = Math.pow(2, z);
  const fx = ((lng + 180) / 360) * n;
  const fy =
    ((1 - Math.log(Math.tan(latRad) + 1 / Math.cos(latRad)) / Math.PI) / 2) * n;
  const x = Math.max(0, Math.min(n - 1, Math.floor(fx)));
  const y = Math.max(0, Math.min(n - 1, Math.floor(fy)));
  return {
    z,
    x,
    y,
    tileX: (fx - x) * extent,
    tileY: (fy - y) * extent,
  };
}

function ringContainsPoint(ring, px, py) {
  let inside = false;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const xi = ring[i].x;
    const yi = ring[i].y;
    const xj = ring[j].x;
    const yj = ring[j].y;
    const intersect =
      yi > py !== yj > py &&
      px < ((xj - xi) * (py - yi)) / (yj - yi + 1e-12) + xi;
    if (intersect) inside = !inside;
  }
  return inside;
}

function classifiedPolygonContainsPoint(polys, px, py) {
  for (let p = 0; p < polys.length; p++) {
    const rings = polys[p];
    if (!rings || !rings.length) continue;
    if (!ringContainsPoint(rings[0], px, py)) continue;
    let inHole = false;
    for (let h = 1; h < rings.length; h++) {
      if (ringContainsPoint(rings[h], px, py)) {
        inHole = true;
        break;
      }
    }
    if (!inHole) return true;
  }
  return false;
}

/**
 * Decode an MVT v2.1 ArrayBuffer / Uint8Array into pre-parsed tile layers
 * optimized for HiDPI canvas rendering and <0.2ms click hit-testing.
 */
export function decodeGeologyTile(arrayBuffer) {
  const bytes =
    arrayBuffer instanceof Uint8Array
      ? arrayBuffer
      : new Uint8Array(arrayBuffer);
  if (!bytes || bytes.byteLength === 0) return null;

  const vt = new VectorTile(new Pbf(bytes));
  const units = [];
  const contacts = [];
  const labels = [];

  const unitLayer = vt.layers.geology_units;
  if (unitLayer) {
    const extent = unitLayer.extent || DEFAULT_EXTENT;
    for (let i = 0; i < unitLayer.length; i++) {
      const feat = unitLayer.feature(i);
      if (feat.type !== 3) continue; // Polygon only
      const rings = feat.loadGeometry();
      if (!rings || !rings.length) continue;

      let minX = Infinity;
      let minY = Infinity;
      let maxX = -Infinity;
      let maxY = -Infinity;
      for (let r = 0; r < rings.length; r++) {
        const ring = rings[r];
        for (let k = 0; k < ring.length; k++) {
          const pt = ring[k];
          if (pt.x < minX) minX = pt.x;
          if (pt.x > maxX) maxX = pt.x;
          if (pt.y < minY) minY = pt.y;
          if (pt.y > maxY) maxY = pt.y;
        }
      }

      const polys = classifyRings(rings);
      units.push({
        props: { ...feat.properties },
        extent,
        rings,
        polys,
        bbox: [minX, minY, maxX, maxY],
      });
    }
  }

  const contactLayer = vt.layers.geology_contacts;
  if (contactLayer) {
    const extent = contactLayer.extent || DEFAULT_EXTENT;
    for (let i = 0; i < contactLayer.length; i++) {
      const feat = contactLayer.feature(i);
      if (feat.type !== 2) continue; // LineString only
      const lines = feat.loadGeometry();
      if (!lines || !lines.length) continue;
      contacts.push({
        contactType: feat.properties.contact_type || "unit_boundary",
        extent,
        lines,
      });
    }
  }

  const labelLayer = vt.layers.geology_labels;
  if (labelLayer) {
    const extent = labelLayer.extent || DEFAULT_EXTENT;
    for (let i = 0; i < labelLayer.length; i++) {
      const feat = labelLayer.feature(i);
      if (feat.type !== 1) continue; // Point only
      const geom = feat.loadGeometry();
      if (!geom || !geom.length) continue;
      const pts = [];
      for (let g = 0; g < geom.length; g++) {
        for (let k = 0; k < geom[g].length; k++) {
          pts.push(geom[g][k]);
        }
      }
      if (!pts.length) continue;
      const p = feat.properties || {};
      const symbol = String(p.symbol || "").trim();
      if (!symbol) continue;
      labels.push({
        symbol,
        unitName: p.unit_name || "",
        sourceTier: p.source_tier || "",
        minZoom: Number(p.min_zoom) || 12,
        extent,
        points: pts,
      });
    }
    // Draw larger/lower-minZoom units first so major formation labels win collisions
    labels.sort((a, b) => a.minZoom - b.minZoom);
  }

  return { units, contacts, labels };
}

function enrichPropsWithCatalog(props, catalog) {
  const out = { ...props };
  if (!catalog || typeof catalog !== "object") return out;
  const sym = out.symbol || out.unit_symbol || "";
  const tier = out.source_tier || "";
  const entry = (sym && tier && catalog[`${sym}|${tier}`]) || (sym && catalog[sym]) || null;
  if (!entry) return out;

  if (!out.unit_description && entry.unit_description) {
    out.unit_description = entry.unit_description;
  }
  if (!out.source && entry.source) {
    out.source = entry.source;
  }
  if (!out.unit_name && entry.unit_name) {
    out.unit_name = entry.unit_name;
  }
  if (!out.unit_age && entry.unit_age) {
    out.unit_age = entry.unit_age;
  }
  if (!out.scale && entry.scale) {
    out.scale = entry.scale;
  }
  if (!out.color_hex && entry.color_hex) {
    out.color_hex = entry.color_hex;
  }
  return out;
}

/**
 * Hit-test a decoded tile at local 0..4096 tile coordinates.
 */
export function hitTestDecodedTile(decoded, tileX, tileY, catalog = null) {
  if (!decoded || !decoded.units || !decoded.units.length) return null;
  for (let i = 0; i < decoded.units.length; i++) {
    const u = decoded.units[i];
    const scale = u.extent !== DEFAULT_EXTENT ? u.extent / DEFAULT_EXTENT : 1;
    const px = tileX * scale;
    const py = tileY * scale;
    const [minX, minY, maxX, maxY] = u.bbox;
    if (px < minX || px > maxX || py < minY || py > maxY) continue;
    if (classifiedPolygonContainsPoint(u.polys, px, py)) {
      const props = enrichPropsWithCatalog(u.props, catalog);
      return {
        layerType: "unified",
        props,
        color: props.color_hex || "#c8bfa8",
      };
    }
  }
  return null;
}

/**
 * Create a Leaflet HiDPI Canvas GridLayer for MVT v2.1 geology vector tiles.
 */
export function createGeologyTileLayer({
  tileUrl = DEFAULT_TILE_URL,
  opacity = 0.55,
  maxNativeZoom = 15,
  maxZoom = 18,
  minZoom = 9,
  catalog = null,
  pane = "geolRasterPane",
  zIndex = 3,
  maxCacheTiles = DEFAULT_LRU_CAPACITY,
} = {}) {
  let unitCatalog = catalog || null;
  const tileCache = new Map(); // LRU Map: key -> decodedTile | null
  const inFlight = new Map(); // key -> Promise<decodedTile | null>

  function cacheGet(key) {
    if (!tileCache.has(key)) return undefined;
    const val = tileCache.get(key);
    // Refresh recency
    tileCache.delete(key);
    tileCache.set(key, val);
    return val;
  }

  function cacheSet(key, val) {
    if (tileCache.has(key)) {
      tileCache.delete(key);
    } else if (tileCache.size >= maxCacheTiles) {
      const oldestKey = tileCache.keys().next().value;
      if (oldestKey !== undefined) tileCache.delete(oldestKey);
    }
    tileCache.set(key, val);
  }

  function formatTileUrl(z, x, y) {
    return tileUrl
      .replace(/\{z\}|%7Bz%7D/gi, String(z))
      .replace(/\{x\}|%7Bx%7D/gi, String(x))
      .replace(/\{y\}|%7By%7D/gi, String(y));
  }

  function loadNativeTile(z, x, y) {
    if (z < minZoom || z > maxNativeZoom) {
      return Promise.resolve(null);
    }
    const maxCoord = 1 << z;
    if (x < 0 || x >= maxCoord || y < 0 || y >= maxCoord) {
      return Promise.resolve(null);
    }
    const key = `${z}/${x}/${y}`;
    const cached = cacheGet(key);
    if (cached !== undefined) {
      return Promise.resolve(cached);
    }
    if (inFlight.has(key)) {
      return inFlight.get(key);
    }

    const url = formatTileUrl(z, x, y);
    const req = fetch(url, {
      headers: { Accept: "application/vnd.mapbox-vector-tile" },
    })
      .then((resp) => {
        if (resp.status === 204 || resp.status === 404) {
          cacheSet(key, null);
          return null;
        }
        if (!resp.ok) {
          throw new Error(`Tile HTTP ${resp.status} for ${url}`);
        }
        return resp.arrayBuffer().then(async (buf) => {
          let raw = buf;
          const head = new Uint8Array(buf, 0, Math.min(2, buf.byteLength));
          if (
            head.length >= 2 &&
            head[0] === 0x1f &&
            head[1] === 0x8b &&
            typeof DecompressionStream !== "undefined"
          ) {
            raw = await new Response(
              new Blob([buf]).stream().pipeThrough(new DecompressionStream("gzip"))
            ).arrayBuffer();
          }
          const decoded = decodeGeologyTile(raw);
          cacheSet(key, decoded);
          return decoded;
        });
      })
      .catch(() => null)
      .finally(() => {
        inFlight.delete(key);
      });

    inFlight.set(key, req);
    return req;
  }

  function drawTileCanvas(canvas, decoded, renderZoom, tileSize, subFactor, subX, subY) {
    const dpr = Math.min(
      typeof window !== "undefined" ? window.devicePixelRatio || 1 : 1,
      2
    );
    const w = tileSize.x;
    const h = tileSize.y;
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    canvas.style.width = `${w}px`;
    canvas.style.height = `${h}px`;

    const ctx = canvas.getContext("2d");
    if (!ctx || !decoded) return;

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    const ox = -subX * w;
    const oy = -subY * h;

    // 1. Filled geologic unit polygons (full alpha; CSS GridLayer opacity handles slider at 60 FPS)
    const units = decoded.units;
    for (let i = 0; i < units.length; i++) {
      const u = units[i];
      const sx = (w * subFactor) / u.extent;
      const sy = (h * subFactor) / u.extent;
      ctx.beginPath();
      const rings = u.rings;
      for (let r = 0; r < rings.length; r++) {
        const ring = rings[r];
        if (ring.length < 3) continue;
        ctx.moveTo(ox + ring[0].x * sx, oy + ring[0].y * sy);
        for (let k = 1; k < ring.length; k++) {
          ctx.lineTo(ox + ring[k].x * sx, oy + ring[k].y * sy);
        }
        ctx.closePath();
      }
      ctx.fillStyle = u.props.color_hex || "#c8bfa8";
      ctx.fill("nonzero");
    }

    // 2. Crisp geologic contact lines (unit boundaries + subtle dashed quad seams)
    const contacts = decoded.contacts;
    if (contacts.length) {
      ctx.lineJoin = "round";
      ctx.lineCap = "round";

      // Solid unit boundaries
      ctx.beginPath();
      let hasBoundary = false;
      for (let i = 0; i < contacts.length; i++) {
        const c = contacts[i];
        if (c.contactType === "quad_seam") continue;
        const sx = (w * subFactor) / c.extent;
        const sy = (h * subFactor) / c.extent;
        const lines = c.lines;
        for (let l = 0; l < lines.length; l++) {
          const line = lines[l];
          if (line.length < 2) continue;
          hasBoundary = true;
          ctx.moveTo(ox + line[0].x * sx, oy + line[0].y * sy);
          for (let k = 1; k < line.length; k++) {
            ctx.lineTo(ox + line[k].x * sx, oy + line[k].y * sy);
          }
        }
      }
      if (hasBoundary) {
        ctx.setLineDash([]);
        ctx.strokeStyle = "rgba(45, 42, 38, 0.52)";
        ctx.lineWidth = 0.8;
        ctx.stroke();
      }

      // Subtle dashed quad seams
      ctx.beginPath();
      let hasSeam = false;
      for (let i = 0; i < contacts.length; i++) {
        const c = contacts[i];
        if (c.contactType !== "quad_seam") continue;
        const sx = (w * subFactor) / c.extent;
        const sy = (h * subFactor) / c.extent;
        const lines = c.lines;
        for (let l = 0; l < lines.length; l++) {
          const line = lines[l];
          if (line.length < 2) continue;
          hasSeam = true;
          ctx.moveTo(ox + line[0].x * sx, oy + line[0].y * sy);
          for (let k = 1; k < line.length; k++) {
            ctx.lineTo(ox + line[k].x * sx, oy + line[k].y * sy);
          }
        }
      }
      if (hasSeam) {
        ctx.setLineDash([3, 3]);
        ctx.strokeStyle = "rgba(45, 42, 38, 0.42)";
        ctx.lineWidth = 0.6;
        ctx.stroke();
        ctx.setLineDash([]);
      }
    }

    // 3. Collision-free unit symbol labels (z >= min_zoom)
    const labels = decoded.labels;
    if (labels.length) {
      ctx.font = LABEL_FONT;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.lineJoin = "round";
      ctx.miterLimit = 2;

      const placedBoxes = [];
      const padX = 3;
      const halfH = 6.5;
      const edgeMargin = 8;

      for (let i = 0; i < labels.length; i++) {
        const lbl = labels[i];
        if (renderZoom < lbl.minZoom) continue;
        const sx = (w * subFactor) / lbl.extent;
        const sy = (h * subFactor) / lbl.extent;
        const text = lbl.symbol;
        const halfW = ctx.measureText(text).width * 0.5 + padX;

        for (let p = 0; p < lbl.points.length; p++) {
          const pt = lbl.points[p];
          const px = ox + pt.x * sx;
          const py = oy + pt.y * sy;
          if (
            px - halfW < edgeMargin ||
            px + halfW > w - edgeMargin ||
            py - halfH < edgeMargin ||
            py + halfH > h - edgeMargin
          ) {
            continue;
          }

          const x0 = px - halfW;
          const y0 = py - halfH;
          const x1 = px + halfW;
          const y1 = py + halfH;

          let collides = false;
          for (let b = 0; b < placedBoxes.length; b++) {
            const box = placedBoxes[b];
            if (x0 < box[2] && x1 > box[0] && y0 < box[3] && y1 > box[1]) {
              collides = true;
              break;
            }
          }
          if (collides) continue;

          placedBoxes.push([x0, y0, x1, y1]);
          ctx.lineWidth = 2.5;
          ctx.strokeStyle = "rgba(247, 246, 242, 0.88)";
          ctx.strokeText(text, px, py);
          ctx.fillStyle = "#1d2320";
          ctx.fillText(text, px, py);
        }
      }
    }
  }

  const GeologyVectorGridLayer = L.GridLayer.extend({
    createTile(coords, done) {
      const canvas = L.DomUtil.create("canvas", "leaflet-tile");
      const tileSize = this.getTileSize();
      canvas.width = tileSize.x;
      canvas.height = tileSize.y;
      canvas.style.width = `${tileSize.x}px`;
      canvas.style.height = `${tileSize.y}px`;

      const renderZ = coords.z;
      let srcZ = renderZ;
      let srcX = coords.x;
      let srcY = coords.y;
      let subFactor = 1;
      let subX = 0;
      let subY = 0;

      if (renderZ > maxNativeZoom) {
        const dz = renderZ - maxNativeZoom;
        subFactor = 1 << dz;
        srcZ = maxNativeZoom;
        srcX = Math.floor(coords.x / subFactor);
        srcY = Math.floor(coords.y / subFactor);
        subX = coords.x - srcX * subFactor;
        subY = coords.y - srcY * subFactor;
      }

      loadNativeTile(srcZ, srcX, srcY).then((decoded) => {
        if (decoded) {
          drawTileCanvas(canvas, decoded, renderZ, tileSize, subFactor, subX, subY);
        }
        done(null, canvas);
      });

      return canvas;
    },
  });

  const layer = new GeologyVectorGridLayer({
    pane,
    zIndex,
    opacity,
    minZoom,
    maxZoom,
    tileSize: 256,
    updateWhenIdle: false,
    keepBuffer: 2,
    attribution:
      "Seamless Geology: WSGS 1:24k LMS, NPS GRI I-2031, USGS NGMDB 1:24k Scans, WSGS 1:100k/1:500k",
  });

  layer.setCatalog = function setCatalog(catalogObj) {
    unitCatalog = catalogObj || null;
  };

  layer.queryAtLatLngSync = function queryAtLatLngSync(latlng, zoom) {
    if (!latlng) return null;
    const zClamped = Math.max(minZoom, Math.min(maxNativeZoom, Math.round(zoom ?? maxNativeZoom)));
    const tc = latLngToTileCoords(latlng.lat, latlng.lng, zClamped);
    const key = `${tc.z}/${tc.x}/${tc.y}`;
    const decoded = cacheGet(key);
    if (!decoded) return null;
    return hitTestDecodedTile(decoded, tc.tileX, tc.tileY, unitCatalog);
  };

  layer.queryAtLatLng = async function queryAtLatLng(latlng, zoom) {
    if (!latlng) return null;
    const zClamped = Math.max(minZoom, Math.min(maxNativeZoom, Math.round(zoom ?? maxNativeZoom)));
    const tc = latLngToTileCoords(latlng.lat, latlng.lng, zClamped);
    const decoded = await loadNativeTile(tc.z, tc.x, tc.y);
    if (!decoded) return null;
    return hitTestDecodedTile(decoded, tc.tileX, tc.tileY, unitCatalog);
  };

  return layer;
}
