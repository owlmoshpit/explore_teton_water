// Earth.nullschool-style animated groundwater streamlines & contaminant plume overlay for Leaflet.
// Renders two stacked HiDPI canvases inside Leaflet's flowPane (zIndex 395, pointer-events: none)
// so well hover tooltips and clicks (wellsPane 410) remain 100% unobstructed.

import {
  createPlumeSimulation,
  evaluateImpactedWells,
  M_TO_FT,
  mulberry32,
} from "./flow_model.js";
import { hexToRgb, metersPerDegLat, metersPerDegLon } from "./shared.js";

const DEG_TO_RAD = Math.PI / 180;
const NUM_STREAM_PARTICLES = 1500;
const MAX_DPR = 2;

const CONTAMINANT_HEX = {
  nitrate: "#a84a28",
  ecoli: "#8c2d52",
  phosphorus: "#4a6b53",
  benzene: "#9e6b24",
  pfas: "#6b4c9a",
};

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function emptyImpacted() {
  return {
    count: 0,
    earliestDay: null,
    maxRelConcPct: 0,
    dischargedPct: 0,
    wells: [],
  };
}

/**
 * Create a cached 48x48 offscreen radial density halo sprite for soft plume clouds.
 */
function createHaloSprite(hexColor) {
  const [r, g, b] = hexToRgb(hexColor);
  const size = 48;
  const c = document.createElement("canvas");
  c.width = size;
  c.height = size;
  const ctx = c.getContext("2d");
  const half = size / 2;
  const grad = ctx.createRadialGradient(half, half, 0, half, half, half);
  grad.addColorStop(0.0, `rgba(${r}, ${g}, ${b}, 0.22)`);
  grad.addColorStop(0.45, `rgba(${r}, ${g}, ${b}, 0.10)`);
  grad.addColorStop(1.0, `rgba(${r}, ${g}, ${b}, 0.0)`);
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, size, size);
  return c;
}

export function createMapFlowOverlay({
  map,
  flowStore,
  getFlowField,
  getWellIndex,
  onWellClick,
  onPlumeUpdate,
}) {
  if (!map || !flowStore) {
    throw new Error("createMapFlowOverlay requires { map, flowStore }");
  }

  // Ensure flowPane exists at zIndex 395 (above streamsPane 380, below wellsPane 410)
  let flowPane = map.getPane("flowPane");
  if (!flowPane) {
    flowPane = map.createPane("flowPane");
    flowPane.style.zIndex = "395";
    flowPane.style.pointerEvents = "none";
  }

  let container = null;
  let streamCanvas = null;
  let plumeCanvas = null;
  let streamCtx = null;
  let plumeCtx = null;

  let cssW = 0;
  let cssH = 0;
  let dpr = 1;
  let isActive = true;
  let isInteracting = false;
  let rafId = null;
  let lastFrameMs = 0;
  let destroyed = false;

  // Cached simulation state
  let currentSim = null;
  let currentSimKey = "";
  let currentSimField = null;
  let lastFrame = null;
  let lastImpacted = emptyImpacted();

  // Cached radial halo sprites keyed by hex color
  const haloSpriteCache = new Map();
  function getHaloSprite(hex) {
    let spr = haloSpriteCache.get(hex);
    if (!spr) {
      spr = createHaloSprite(hex);
      haloSpriteCache.set(hex, spr);
    }
    return spr;
  }

  // Streamline particle pool (typed arrays for zero-GC 60fps animation)
  const N = NUM_STREAM_PARTICLES;
  const pLon = new Float64Array(N);
  const pLat = new Float64Array(N);
  const pPrevX = new Float32Array(N);
  const pPrevY = new Float32Array(N);
  const pAge = new Float32Array(N);
  const pMaxAge = new Float32Array(N);
  const pAlive = new Uint8Array(N);
  const pHasPrev = new Uint8Array(N);
  const sampleBuf = new Float64Array(6);
  const midBuf = new Float64Array(6);
  const streamRng = mulberry32(20261208);

  // Per-frame segment buckets (3 speed tiers -> 3 batched Canvas strokes)
  // Each segment stores [x0, y0, x1, y1]
  const segSlow = new Float32Array(N * 4);
  const segMod = new Float32Array(N * 4);
  const segFast = new Float32Array(N * 4);

  function readField() {
    return typeof getFlowField === "function" ? getFlowField() : null;
  }

  function readWellIndex() {
    return typeof getWellIndex === "function" ? getWellIndex() : null;
  }

  function getContaminantColor(sim, state) {
    const id = String(sim?.contaminant?.id || state?.contaminantId || "nitrate").toLowerCase();
    return CONTAMINANT_HEX[id] || sim?.contaminant?.color || "#a84a28";
  }

  function getViewportBbox() {
    const b = map.getBounds();
    const padLon = (b.getEast() - b.getWest()) * 0.04;
    const padLat = (b.getNorth() - b.getSouth()) * 0.04;
    return [
      b.getWest() - padLon,
      b.getSouth() - padLat,
      b.getEast() + padLon,
      b.getNorth() + padLat,
    ];
  }

  function clearStreamCanvas() {
    if (!streamCtx || !streamCanvas) return;
    streamCtx.save();
    streamCtx.setTransform(1, 0, 0, 1, 0, 0);
    streamCtx.clearRect(0, 0, streamCanvas.width, streamCanvas.height);
    streamCtx.restore();
  }

  function clearPlumeCanvas() {
    if (!plumeCtx || !plumeCanvas) return;
    plumeCtx.save();
    plumeCtx.setTransform(1, 0, 0, 1, 0, 0);
    plumeCtx.clearRect(0, 0, plumeCanvas.width, plumeCanvas.height);
    plumeCtx.restore();
  }

  function seedParticle(i, ff, viewBbox, staggerAge) {
    const s = ff.sampleActiveRandom(streamRng, viewBbox);
    if (!s || !s.active) {
      pAlive[i] = 0;
      pHasPrev[i] = 0;
      return false;
    }
    pLon[i] = s.lon;
    pLat[i] = s.lat;
    const maxLife = 68 + streamRng() * 92; // 68..160 frames (~1.1s..2.7s)
    pMaxAge[i] = maxLife;
    pAge[i] = staggerAge ? streamRng() * maxLife : 0;
    pAlive[i] = 1;
    const pt = map.latLngToContainerPoint([s.lat, s.lon]);
    pPrevX[i] = pt.x;
    pPrevY[i] = pt.y;
    pHasPrev[i] = 1;
    return true;
  }

  function reseedAllStreamParticles() {
    const ff = readField();
    clearStreamCanvas();
    if (!ff || cssW <= 0 || cssH <= 0) {
      pAlive.fill(0);
      pHasPrev.fill(0);
      return;
    }
    const viewBbox = getViewportBbox();
    // Quick probe: if viewport has zero active cells, don't waste 1500 reservoir scans
    const probe = ff.sampleActiveRandom(streamRng, viewBbox);
    if (!probe || !probe.active) {
      pAlive.fill(0);
      pHasPrev.fill(0);
      return;
    }
    pLon[0] = probe.lon;
    pLat[0] = probe.lat;
    pMaxAge[0] = 68 + streamRng() * 92;
    pAge[0] = streamRng() * pMaxAge[0];
    pAlive[0] = 1;
    const pt0 = map.latLngToContainerPoint([probe.lat, probe.lon]);
    pPrevX[0] = pt0.x;
    pPrevY[0] = pt0.y;
    pHasPrev[0] = 1;

    for (let i = 1; i < N; i++) {
      seedParticle(i, ff, viewBbox, true);
    }
  }

  function syncCanvasLayout() {
    if (!container || !streamCanvas || !plumeCanvas) return;
    const size = map.getSize();
    cssW = Math.max(0, Math.round(size.x));
    cssH = Math.max(0, Math.round(size.y));
    dpr = Math.min(window.devicePixelRatio || 1, MAX_DPR);

    const topLeft = map.containerPointToLayerPoint([0, 0]);
    L.DomUtil.setPosition(container, topLeft);
    container.style.width = `${cssW}px`;
    container.style.height = `${cssH}px`;

    const pixW = Math.max(1, Math.round(cssW * dpr));
    const pixH = Math.max(1, Math.round(cssH * dpr));

    for (const c of [streamCanvas, plumeCanvas]) {
      if (c.width !== pixW || c.height !== pixH) {
        c.width = pixW;
        c.height = pixH;
      }
      c.style.width = `${cssW}px`;
      c.style.height = `${cssH}px`;
    }

    streamCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
    plumeCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  function makeSimKey(st) {
    return [
      Number(st.lon).toFixed(6),
      Number(st.lat).toFixed(6),
      st.releaseLevel,
      Number(st.customDepthFt).toFixed(1),
      st.contaminantId,
    ].join("|");
  }

  function ensureSimulation(forceRebuild = false) {
    const st = flowStore.getState();
    const ff = readField();
    if (!ff || !st.plumeEnabled) {
      if (!st.plumeEnabled) {
        lastImpacted = emptyImpacted();
        lastFrame = null;
      }
      return null;
    }

    const key = makeSimKey(st);
    if (forceRebuild || !currentSim || currentSimKey !== key || currentSimField !== ff) {
      currentSim = createPlumeSimulation(ff, {
        lon: st.lon,
        lat: st.lat,
        releaseLevel: st.releaseLevel,
        customDepthFt: st.customDepthFt,
        contaminantId: st.contaminantId,
        numParticles: 360,
        maxDays: 1825,
        dtDays: 2,
        snapshotStepDays: 15,
        seed: 20260401,
      });
      currentSimKey = key;
      currentSimField = ff;
    }
    return currentSim;
  }

  function drawPlume() {
    if (!plumeCtx || cssW <= 0 || cssH <= 0) return;
    clearPlumeCanvas();

    const st = flowStore.getState();
    if (!st.plumeEnabled || isInteracting) {
      if (!st.plumeEnabled) {
        lastFrame = null;
        lastImpacted = emptyImpacted();
      }
      return;
    }

    const ff = readField();
    if (!ff) return;

    const sim = ensureSimulation(false);
    if (!sim) return;

    const ctx = plumeCtx;
    ctx.save();
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const srcPt = map.latLngToContainerPoint([st.lat, st.lon]);

    if (!sim.valid) {
      lastFrame = sim.getFrameAtDay(st.timeDays);
      lastImpacted = emptyImpacted();
      // Draw subtle muted crosshair pin so user sees where they clicked outside aquifer
      drawSourcePin(ctx, srcPt.x, srcPt.y, "#6e736f", "Outside aquifer");
      ctx.restore();
      notifyPlumeUpdate(sim, lastFrame, lastImpacted);
      return;
    }

    const frame = sim.getFrameAtDay(st.timeDays);
    const wellIndex = readWellIndex();
    const impacted = evaluateImpactedWells(wellIndex, sim, st.timeDays);
    lastFrame = frame;
    lastImpacted = impacted;

    const hex = getContaminantColor(sim, st);
    const [cr, cg, cb] = hexToRgb(hex);
    const haloSprite = getHaloSprite(hex);
    const zoom = map.getZoom();

    const pts = frame.particles;
    const count = frame.count;
    const stride = frame.stride || 5;
    const streamCodes = frame.streamCodes || null;

    // 1. Soft density halo around active saturated particles
    const haloRadius = clamp(10 + (zoom - 11) * 2.2, 8, 22);
    const haloSize = haloRadius * 2;
    for (let i = 0; i < count; i++) {
      const off = i * stride;
      const phase = pts[off + 4];
      if (phase !== 1) continue;
      const mass = pts[off + 3];
      if (mass < 0.02) continue;
      const p = map.latLngToContainerPoint([pts[off + 1], pts[off]]);
      if (p.x < -haloSize || p.x > cssW + haloSize || p.y < -haloSize || p.y > cssH + haloSize) {
        continue;
      }
      ctx.globalAlpha = clamp(0.14 + 0.42 * mass, 0.1, 0.56);
      ctx.drawImage(haloSprite, p.x - haloRadius, p.y - haloRadius, haloSize, haloSize);
    }
    ctx.globalAlpha = 1;

    // 2. Crisp individual particles (vadose = phase 0, saturated = phase 1, discharged = phase 2)
    const dotBaseR = clamp(2.3 + (zoom - 12) * 0.18, 2.2, 3.2);
    for (let i = 0; i < count; i++) {
      const off = i * stride;
      const lon = pts[off];
      const lat = pts[off + 1];
      const mass = pts[off + 3];
      const phase = pts[off + 4];
      if (mass < 0.015 && phase !== 2) continue;

      const p = map.latLngToContainerPoint([lat, lon]);
      if (p.x < -12 || p.x > cssW + 12 || p.y < -12 || p.y > cssH + 12) continue;

      if (phase === 0) {
        // Vadose percolation: warm amber rings/dots descending to water table
        ctx.beginPath();
        ctx.arc(p.x, p.y, 2.7, 0, Math.PI * 2);
        ctx.fillStyle = "rgba(158, 107, 36, 0.34)";
        ctx.fill();
        ctx.lineWidth = 1.1;
        ctx.strokeStyle = "rgba(158, 107, 36, 0.88)";
        ctx.stroke();
      } else if (phase === 1) {
        // Saturated plume particle: crisp colored dot scaled by remaining mass
        const alpha = clamp(0.18 + 0.70 * mass, 0.18, 0.88);
        const r = dotBaseR * (0.88 + 0.24 * clamp(mass, 0, 1));
        ctx.beginPath();
        ctx.arc(p.x, p.y, r, 0, Math.PI * 2);
        ctx.fillStyle = `rgba(${cr}, ${cg}, ${cb}, ${alpha.toFixed(3)})`;
        ctx.fill();
        if (mass > 0.25) {
          ctx.lineWidth = 0.55;
          ctx.strokeStyle = `rgba(255, 255, 255, ${(alpha * 0.55).toFixed(3)})`;
          ctx.stroke();
        }
      } else {
        const sc = streamCodes ? streamCodes[i] : 0;
        if (sc > 0) {
          // Stream baseflow discharge (phase === 2 && sc > 0): crisp river-blue hollow ring
          ctx.beginPath();
          ctx.arc(p.x, p.y, 3.1, 0, Math.PI * 2);
          ctx.fillStyle = "rgba(255, 255, 255, 0.78)";
          ctx.fill();
          ctx.lineWidth = 1.45;
          ctx.strokeStyle = "rgba(44, 93, 124, 0.90)";
          ctx.stroke();
        } else {
          // Generic domain boundary exit (phase === 2 && sc === 0): subtle hollow diamond
          const d = 3.2;
          ctx.beginPath();
          ctx.moveTo(p.x, p.y - d);
          ctx.lineTo(p.x + d, p.y);
          ctx.lineTo(p.x, p.y + d);
          ctx.lineTo(p.x - d, p.y);
          ctx.closePath();
          ctx.fillStyle = "rgba(255, 255, 255, 0.55)";
          ctx.fill();
          ctx.lineWidth = 1.15;
          ctx.strokeStyle = `rgba(${cr}, ${cg}, ${cb}, 0.68)`;
          ctx.stroke();
        }
      }
    }

    // 3. Highlight rings around impacted drinking-water wells (r = 7 px)
    if (impacted && impacted.wells && impacted.wells.length > 0) {
      for (let i = 0; i < impacted.wells.length; i++) {
        const w = impacted.wells[i];
        const wp = map.latLngToContainerPoint([w.lat, w.lon]);
        if (wp.x < -14 || wp.x > cssW + 14 || wp.y < -14 || wp.y > cssH + 14) continue;

        // Subtle outer paper halo so ring reads crisply against geology fills
        ctx.beginPath();
        ctx.arc(wp.x, wp.y, 7.6, 0, Math.PI * 2);
        ctx.lineWidth = 2.6;
        ctx.strokeStyle = "rgba(255, 255, 255, 0.85)";
        ctx.stroke();

        // Crisp terracotta ring
        ctx.beginPath();
        ctx.arc(wp.x, wp.y, 7.0, 0, Math.PI * 2);
        ctx.fillStyle = "rgba(168, 74, 40, 0.14)";
        ctx.fill();
        ctx.lineWidth = 1.65;
        ctx.strokeStyle = "#a84a28";
        ctx.stroke();
      }
    }

    // 4. Clean crisp source pin at release point
    if (srcPt.x >= -60 && srcPt.x <= cssW + 60 && srcPt.y >= -60 && srcPt.y <= cssH + 60) {
      drawSourcePin(ctx, srcPt.x, srcPt.y, hex, "Source");
    }

    ctx.restore();
    notifyPlumeUpdate(sim, frame, impacted);
  }

  function drawSourcePin(ctx, x, y, colorHex, label) {
    // Subtle crosshair ticks
    ctx.strokeStyle = "rgba(29, 35, 32, 0.65)";
    ctx.lineWidth = 1.1;
    ctx.beginPath();
    ctx.moveTo(x - 11, y);
    ctx.lineTo(x - 5.5, y);
    ctx.moveTo(x + 5.5, y);
    ctx.lineTo(x + 11, y);
    ctx.moveTo(x, y - 11);
    ctx.lineTo(x, y - 5.5);
    ctx.moveTo(x, y + 5.5);
    ctx.lineTo(x, y + 11);
    ctx.stroke();

    // Outer white halo
    ctx.beginPath();
    ctx.arc(x, y, 6.2, 0, Math.PI * 2);
    ctx.fillStyle = "rgba(255, 255, 255, 0.92)";
    ctx.fill();
    ctx.lineWidth = 2.0;
    ctx.strokeStyle = colorHex;
    ctx.stroke();

    // Crisp center dot
    ctx.beginPath();
    ctx.arc(x, y, 2.3, 0, Math.PI * 2);
    ctx.fillStyle = "#1d2320";
    ctx.fill();

    // Compact Tufte label tag
    if (label) {
      ctx.font = '600 10.5px ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
      const tw = ctx.measureText(label).width;
      const lx = x + 11;
      const ly = y - 12;
      const padX = 5;
      const boxW = tw + padX * 2;
      const boxH = 16;

      ctx.fillStyle = "rgba(255, 255, 255, 0.92)";
      ctx.strokeStyle = "rgba(29, 35, 32, 0.28)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      if (typeof ctx.roundRect === "function") {
        ctx.roundRect(lx, ly, boxW, boxH, 2.5);
      } else {
        ctx.rect(lx, ly, boxW, boxH);
      }
      ctx.fill();
      ctx.stroke();

      ctx.fillStyle = "#1d2320";
      ctx.textBaseline = "middle";
      ctx.fillText(label, lx + padX, ly + boxH / 2 + 0.5);
    }
  }

  function notifyPlumeUpdate(sim, frame, impacted) {
    if (typeof onPlumeUpdate === "function") {
      onPlumeUpdate({ sim, frame, impacted });
    }
  }

  function stepStreamlines(dtMs) {
    const ff = readField();
    if (!ff || !streamCtx || cssW <= 0 || cssH <= 0) return;

    const sCtx = streamCtx;
    sCtx.save();
    sCtx.setTransform(dpr, 0, 0, dpr, 0, 0);

    // Earth.nullschool-style soft fade of previous trails
    sCtx.globalCompositeOperation = "destination-out";
    sCtx.fillStyle = "rgba(0, 0, 0, 0.095)";
    sCtx.fillRect(0, 0, cssW, cssH);
    sCtx.globalCompositeOperation = "source-over";

    // Compute exact zero-allocation Mercator screen projection relative to map center
    const center = map.getCenter();
    const lat0 = center.lat;
    const lon0 = center.lng;
    const zoom = map.getZoom();
    const worldScale = 256 * Math.pow(2, zoom);
    const pxPerDegLon = worldScale / 360;
    const mercFactor = worldScale / (2 * Math.PI);
    const mercY0 = Math.log(Math.tan(Math.PI * 0.25 + lat0 * DEG_TO_RAD * 0.5));
    const pC = map.latLngToContainerPoint(center);
    const mLon = metersPerDegLon(lat0);
    const mLat = metersPerDegLat(lat0);
    const invMLon = 1.0 / mLon;
    const invMLat = 1.0 / mLat;
    const metersPerPx = mLon / pxPerDegLon;

    // Frame-rate normalized multiplier (target ~1.35 px/frame at median 12 ft/d)
    const dtNorm = clamp(dtMs / 16.667, 0.5, 2.2);
    const dtSimDays = 0.34 * metersPerPx * dtNorm;
    const maxStepM = 5.2 * metersPerPx; // prevent jagged jumps in ultra-fast cells

    const viewBbox = getViewportBbox();
    const sampleFast = typeof ff._sampleFast === "function" ? ff._sampleFast : null;
    const padPx = 18;

    let nSlow = 0;
    let nMod = 0;
    let nFast = 0;

    for (let i = 0; i < N; i++) {
      if (!pAlive[i] || pAge[i] >= pMaxAge[i]) {
        seedParticle(i, ff, viewBbox, false);
        continue;
      }

      const lon = pLon[i];
      const lat = pLat[i];

      let vx;
      let vy;
      if (sampleFast) {
        if (!sampleFast(lon, lat, sampleBuf)) {
          seedParticle(i, ff, viewBbox, false);
          continue;
        }
        vx = sampleBuf[0];
        vy = sampleBuf[1];
      } else {
        const s = ff.sampleAt(lon, lat);
        if (!s || !s.active) {
          seedParticle(i, ff, viewBbox, false);
          continue;
        }
        vx = s.vxMDay;
        vy = s.vyMDay;
      }

      const speedMDay = Math.hypot(vx, vy);
      if (speedMDay < 0.02) {
        seedParticle(i, ff, viewBbox, false);
        continue;
      }

      // RK2 midpoint advection for smooth curved streamlines along Fish Creek / Flat Creek / Hoback
      let stepM = speedMDay * dtSimDays;
      let effDt = dtSimDays;
      if (stepM > maxStepM) {
        effDt = maxStepM / speedMDay;
        stepM = maxStepM;
      }

      const halfDt = effDt * 0.5;
      const midLon = lon + vx * halfDt * invMLon;
      const midLat = lat + vy * halfDt * invMLat;

      let vx2 = vx;
      let vy2 = vy;
      if (sampleFast) {
        if (sampleFast(midLon, midLat, midBuf)) {
          vx2 = midBuf[0];
          vy2 = midBuf[1];
        }
      } else {
        const sm = ff.sampleAt(midLon, midLat);
        if (sm && sm.active) {
          vx2 = sm.vxMDay;
          vy2 = sm.vyMDay;
        }
      }

      const nextLon = lon + vx2 * effDt * invMLon;
      const nextLat = lat + vy2 * effDt * invMLat;

      // Exact zero-allocation Mercator screen projection matching Leaflet latLngToContainerPoint
      const x1 = pC.x + (nextLon - lon0) * pxPerDegLon;
      const mercY1 = Math.log(Math.tan(Math.PI * 0.25 + nextLat * DEG_TO_RAD * 0.5));
      const y1 = pC.y - (mercY1 - mercY0) * mercFactor;

      if (x1 < -padPx || x1 > cssW + padPx || y1 < -padPx || y1 > cssH + padPx) {
        seedParticle(i, ff, viewBbox, false);
        continue;
      }

      if (pHasPrev[i]) {
        const x0 = pPrevX[i];
        const y0 = pPrevY[i];
        const segDist = Math.hypot(x1 - x0, y1 - y0);
        if (segDist > 0.12 && segDist < 42) {
          const speedFtDay = speedMDay * M_TO_FT;
          if (speedFtDay > 25.0) {
            const off = nFast * 4;
            segFast[off] = x0;
            segFast[off + 1] = y0;
            segFast[off + 2] = x1;
            segFast[off + 3] = y1;
            nFast++;
          } else if (speedFtDay > 10.0) {
            const off = nMod * 4;
            segMod[off] = x0;
            segMod[off + 1] = y0;
            segMod[off + 2] = x1;
            segMod[off + 3] = y1;
            nMod++;
          } else {
            const off = nSlow * 4;
            segSlow[off] = x0;
            segSlow[off + 1] = y0;
            segSlow[off + 2] = x1;
            segSlow[off + 3] = y1;
            nSlow++;
          }
        }
      }

      pLon[i] = nextLon;
      pLat[i] = nextLat;
      pPrevX[i] = x1;
      pPrevY[i] = y1;
      pHasPrev[i] = 1;
      pAge[i] += dtNorm;
    }

    sCtx.lineCap = "round";

    // Tier 1: slow glacial till / foothill drift
    if (nSlow > 0) {
      sCtx.beginPath();
      for (let k = 0; k < nSlow; k++) {
        const off = k * 4;
        sCtx.moveTo(segSlow[off], segSlow[off + 1]);
        sCtx.lineTo(segSlow[off + 2], segSlow[off + 3]);
      }
      sCtx.lineWidth = 1.1;
      sCtx.strokeStyle = "rgba(44, 102, 138, 0.44)";
      sCtx.stroke();
    }

    // Tier 2: moderate alluvial flow (10–25 ft/d)
    if (nMod > 0) {
      sCtx.beginPath();
      for (let k = 0; k < nMod; k++) {
        const off = k * 4;
        sCtx.moveTo(segMod[off], segMod[off + 1]);
        sCtx.lineTo(segMod[off + 2], segMod[off + 3]);
      }
      sCtx.lineWidth = 1.38;
      sCtx.strokeStyle = "rgba(36, 93, 128, 0.66)";
      sCtx.stroke();
    }

    // Tier 3: fast coarse-gravel jets (> 25 ft/d)
    if (nFast > 0) {
      sCtx.beginPath();
      for (let k = 0; k < nFast; k++) {
        const off = k * 4;
        sCtx.moveTo(segFast[off], segFast[off + 1]);
        sCtx.lineTo(segFast[off + 2], segFast[off + 3]);
      }
      sCtx.lineWidth = 1.75;
      sCtx.strokeStyle = "rgba(21, 71, 102, 0.84)";
      sCtx.stroke();
    }

    sCtx.restore();
  }

  function shouldAnimate() {
    if (destroyed || !isActive || isInteracting || document.hidden) return false;
    const st = flowStore.getState();
    return Boolean(st.streamlinesEnabled && readField());
  }

  function stopLoop() {
    if (rafId !== null) {
      cancelAnimationFrame(rafId);
      rafId = null;
    }
    lastFrameMs = 0;
  }

  function tick(nowMs) {
    rafId = null;
    if (!shouldAnimate()) return;
    const dtMs = lastFrameMs ? nowMs - lastFrameMs : 16.667;
    lastFrameMs = nowMs;
    stepStreamlines(dtMs);
    rafId = requestAnimationFrame(tick);
  }

  function syncLoop() {
    const st = flowStore.getState();
    if (!st.streamlinesEnabled) {
      clearStreamCanvas();
    }
    if (shouldAnimate()) {
      if (rafId === null) {
        lastFrameMs = 0;
        rafId = requestAnimationFrame(tick);
      }
    } else {
      stopLoop();
    }
  }

  // ---- Custom Leaflet Layer inside flowPane ----
  const FlowCanvasLayer = L.Layer.extend({
    onAdd(targetMap) {
      container = L.DomUtil.create("div", "flow-overlay-host");
      container.style.position = "absolute";
      container.style.top = "0";
      container.style.left = "0";
      container.style.pointerEvents = "none";

      streamCanvas = document.createElement("canvas");
      streamCanvas.className = "flow-stream-canvas";
      streamCanvas.style.position = "absolute";
      streamCanvas.style.top = "0";
      streamCanvas.style.left = "0";
      streamCanvas.style.pointerEvents = "none";

      plumeCanvas = document.createElement("canvas");
      plumeCanvas.className = "flow-plume-canvas";
      plumeCanvas.style.position = "absolute";
      plumeCanvas.style.top = "0";
      plumeCanvas.style.left = "0";
      plumeCanvas.style.pointerEvents = "none";

      container.appendChild(streamCanvas);
      container.appendChild(plumeCanvas);
      flowPane.appendChild(container);

      streamCtx = streamCanvas.getContext("2d");
      plumeCtx = plumeCanvas.getContext("2d");

      syncCanvasLayout();

      targetMap.on("movestart zoomstart", handleMoveStart);
      targetMap.on("moveend zoomend viewreset resize", handleMoveEnd);
    },

    onRemove(targetMap) {
      targetMap.off("movestart zoomstart", handleMoveStart);
      targetMap.off("moveend zoomend viewreset resize", handleMoveEnd);
      stopLoop();
      if (container && container.parentNode) {
        container.parentNode.removeChild(container);
      }
      container = null;
      streamCanvas = null;
      plumeCanvas = null;
      streamCtx = null;
      plumeCtx = null;
    },
  });

  function handleMoveStart() {
    isInteracting = true;
    stopLoop();
    clearStreamCanvas();
    clearPlumeCanvas();
  }

  function handleMoveEnd() {
    isInteracting = false;
    syncCanvasLayout();
    const st = flowStore.getState();
    if (st.streamlinesEnabled && readField()) {
      reseedAllStreamParticles();
    } else {
      clearStreamCanvas();
    }
    drawPlume();
    syncLoop();
  }

  function handleVisibilityChange() {
    if (document.hidden) {
      stopLoop();
    } else {
      syncLoop();
    }
  }

  const layer = new FlowCanvasLayer();
  layer.addTo(map);
  document.addEventListener("visibilitychange", handleVisibilityChange);

  const unsubscribe = flowStore.subscribe((next, prev, changedKeys) => {
    if (destroyed) return;

    const streamToggled = changedKeys.includes("streamlinesEnabled");
    const plumeToggled = changedKeys.includes("plumeEnabled");
    const simParamsChanged =
      changedKeys.includes("lon") ||
      changedKeys.includes("lat") ||
      changedKeys.includes("releaseLevel") ||
      changedKeys.includes("customDepthFt") ||
      changedKeys.includes("contaminantId");
    const timeChanged = changedKeys.includes("timeDays");

    if (streamToggled) {
      if (next.streamlinesEnabled) {
        syncCanvasLayout();
        reseedAllStreamParticles();
      } else {
        clearStreamCanvas();
      }
      syncLoop();
    }

    if (plumeToggled || simParamsChanged || timeChanged) {
      if (next.plumeEnabled) {
        if (simParamsChanged || plumeToggled) {
          ensureSimulation(false);
        }
        drawPlume();
      } else {
        clearPlumeCanvas();
        lastFrame = null;
        lastImpacted = emptyImpacted();
        notifyPlumeUpdate(null, null, lastImpacted);
      }
    }
  });

  function setActive(active) {
    isActive = Boolean(active);
    if (!isActive) {
      stopLoop();
      return;
    }
    syncCanvasLayout();
    const st = flowStore.getState();
    if (st.streamlinesEnabled && readField()) {
      reseedAllStreamParticles();
    }
    if (st.plumeEnabled && readField()) {
      drawPlume();
    }
    syncLoop();
  }

  function refreshPlume(forceRebuild = false) {
    syncCanvasLayout();
    const st = flowStore.getState();
    if (st.streamlinesEnabled && readField()) {
      reseedAllStreamParticles();
    }
    if (st.plumeEnabled && readField()) {
      ensureSimulation(forceRebuild);
      drawPlume();
    } else {
      clearPlumeCanvas();
    }
    syncLoop();
  }

  function getCurrentSimulation() {
    return currentSim;
  }

  function getImpactedSummary() {
    return lastImpacted;
  }

  function destroy() {
    if (destroyed) return;
    destroyed = true;
    stopLoop();
    unsubscribe();
    document.removeEventListener("visibilitychange", handleVisibilityChange);
    if (map.hasLayer(layer)) {
      map.removeLayer(layer);
    }
  }

  return {
    setActive,
    refreshPlume,
    getCurrentSimulation,
    getImpactedSummary,
    destroy,
    _onWellClick: onWellClick || null,
  };
}
