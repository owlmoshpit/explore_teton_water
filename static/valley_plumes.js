// Binary Decoder + Tablet-Safe Multi-Contaminant 3D Plume Canvas Engine for Leaflet
// Decodes Carbon's VPL1 (Tier 1 2026 full-res 360x480 8-bit init) & VPH2/VPH1 (Tier 2 lazy-loaded
// 1915-2036 per contaminant: VPH2-L1WS 180x240 4-bit anchored nibble-RLE + backward-compatible VPH1),
// composites with max-normalized exceedance dominance + Tufte diagonal weave + verified/holistic
// confidence stippling, and renders zero-freeze viewport-sized HiDPI canvas + viewport-clipped
// Marching Squares MCL contours in flowPane.

import { appUrl, hexToRgb } from "./shared.js";

const MERC_R = 6378137.0;
const DEG2RAD = Math.PI / 180;
const RAD2DEG = 180 / Math.PI;
const MAX_DPR = 2;
const MAX_ALPHA_U8 = 174; // <= 0.68 max opacity so basemap roads & parcels stay legible
const WEAVE_NORM_THRESHOLD = 0.35;
const CONTOUR_DEBOUNCE_MS = 100;
const TIER2_RAM_CAP_BYTES = 24 * 1024 * 1024; // 24 MiB Tier 2 cap keeps total JS TypedArray RAM < 35 MB on tablets
const DEFAULT_MIN_HIST_YEAR = 1915;
const MAX_SIM_YEAR = 2036;

const IS_LITTLE_ENDIAN = (() => {
  const u32 = new Uint32Array([0x0a0b0c0d]);
  return new Uint8Array(u32.buffer)[0] === 0x0d;
})();

function packRgba(r, g, b, a) {
  return IS_LITTLE_ENDIAN
    ? (((a & 255) << 24) | ((b & 255) << 16) | ((g & 255) << 8) | (r & 255)) >>> 0
    : (((r & 255) << 24) | ((g & 255) << 16) | ((b & 255) << 8) | (a & 255)) >>> 0;
}

export const CONTAMINANT_NAMES = Object.freeze([
  "nitrate",
  "pfas",
  "ammonia",
  "benzene",
  "pesticides",
  "ecoli",
]);

export const CONTAMINANT_DEFS = Object.freeze([
  Object.freeze({
    cid: 0,
    id: "nitrate",
    name: "Nitrate (NO₃-N)",
    shortLabel: "Nitrate",
    unit: "mg/L",
    color: "#a84a28",
    contourColor: "#6e2a12",
    weaveOffset: 0,
    defaultMin: 0.2,
    defaultMax: 40.0,
    defaultAdv: 2.0,
    defaultMcl: 10.0,
    mclLabel: "10 mg/L EPA MCL",
  }),
  Object.freeze({
    cid: 1,
    id: "pfas",
    name: "PFAS (PFOA+PFOS)",
    shortLabel: "PFAS",
    unit: "ppt",
    color: "#2b5c8f",
    contourColor: "#16395e",
    weaveOffset: 1,
    defaultMin: 0.2,
    defaultMax: 500.0,
    defaultAdv: 1.0,
    defaultMcl: 4.0,
    mclLabel: "4 ppt EPA MCL",
  }),
  Object.freeze({
    cid: 2,
    id: "ammonia",
    name: "Ammonia (NH₃-N)",
    shortLabel: "Ammonia",
    unit: "mg/L",
    color: "#b8821c",
    contourColor: "#754f09",
    weaveOffset: 2,
    defaultMin: 0.02,
    defaultMax: 50.0,
    defaultAdv: 0.1,
    defaultMcl: 0.5,
    mclLabel: "0.5 mg/L WY Class I",
  }),
  Object.freeze({
    cid: 3,
    id: "benzene",
    name: "Benzene (BTEX)",
    shortLabel: "Benzene",
    unit: "µg/L",
    color: "#8c2d52",
    contourColor: "#571430",
    weaveOffset: 3,
    defaultMin: 0.1,
    defaultMax: 500.0,
    defaultAdv: 1.0,
    defaultMcl: 5.0,
    mclLabel: "5 µg/L EPA MCL",
  }),
  Object.freeze({
    cid: 4,
    id: "pesticides",
    name: "Pesticides (Turf/Ag)",
    shortLabel: "Pesticides",
    unit: "µg/L",
    color: "#4a7342",
    contourColor: "#294723",
    weaveOffset: 1,
    defaultMin: 0.01,
    defaultMax: 200.0,
    defaultAdv: 0.2,
    defaultMcl: 1.0,
    mclLabel: "1.0 µg/L TCD screening",
  }),
  Object.freeze({
    cid: 5,
    id: "ecoli",
    name: "E. coli / Pathogens",
    shortLabel: "E. coli",
    unit: "CFU/100mL",
    color: "#1d7a74",
    contourColor: "#0c4c48",
    weaveOffset: 2,
    defaultMin: 2.0,
    defaultMax: 5000.0,
    defaultAdv: 63.0,
    defaultMcl: 126.0,
    mclLabel: "126 CFU/100mL WY",
  }),
]);

export const HORIZON_DEFS = Object.freeze([
  Object.freeze({ idx: 0, id: "L1", label: "L1 Shallow (Water Table)", depthNote: "0–49 ft below WT" }),
  Object.freeze({ idx: 1, id: "L2", label: "L2 Mid Alluvium", depthNote: "L1 botm to −49.2 ft" }),
  Object.freeze({ idx: 2, id: "L3", label: "L3 Deep Alluvium", depthNote: "−49.2 to −114.8 ft" }),
  Object.freeze({ idx: 3, id: "WS", label: "Well-Screen Max (L1–L3)", depthNote: "Composite peak" }),
]);

const CID_BY_NAME = new Map(CONTAMINANT_DEFS.map((d) => [d.id, d.cid]));

export function lonLatToMerc3857(lon, lat) {
  const clampedLat = Math.max(-85.05112878, Math.min(85.05112878, Number(lat)));
  const x = MERC_R * Number(lon) * DEG2RAD;
  const y = MERC_R * Math.log(Math.tan(Math.PI * 0.25 + (clampedLat * DEG2RAD) * 0.5));
  return [x, y];
}

export function merc3857ToLonLat(x, y) {
  const lon = (Number(x) / MERC_R) * RAD2DEG;
  const lat = (2 * Math.atan(Math.exp(Number(y) / MERC_R)) - Math.PI * 0.5) * RAD2DEG;
  return [lon, lat];
}

function resolveAssetUrl(relPath, basePath = "") {
  const clean = String(relPath || "").replace(/^\/+/, "");
  if (basePath) {
    const bp = String(basePath).replace(/\/+$/, "");
    return `${bp}/${clean}`;
  }
  return appUrl(clean);
}

function readAscii(view, offset, len) {
  let out = "";
  for (let i = 0; i < len; i++) {
    const code = view.getUint8(offset + i);
    if (code === 0) break;
    out += String.fromCharCode(code);
  }
  return out.trim();
}

function normalizeHorizon(h) {
  if (typeof h === "number" && Number.isInteger(h) && h >= 0 && h <= 3) return h;
  const s = String(h ?? "L1").trim().toUpperCase();
  if (s === "L1" || s === "0" || s === "SHALLOW") return 0;
  if (s === "L2" || s === "1" || s === "MID") return 1;
  if (s === "L3" || s === "2" || s === "DEEP") return 2;
  if (s === "WS" || s === "3" || s === "WELL" || s === "MAX" || s === "COMPOSITE") return 3;
  return 0;
}

function normalizeConfidence(c) {
  if (c === 0 || c === "0" || c === "verified" || c === "verified_only") return "verified";
  if (c === 1 || c === "1" || c === "holistic" || c === "total" || c === "holistic_total") return "holistic";
  return "verified";
}

function normalizeScenario(sc) {
  const s = String(sc ?? "historical").trim().toLowerCase();
  if (s === "mitigated" || s === "b" || s === "mitigated_b" || s === "scenario_b") return "mitigated";
  if (s === "baseline" || s === "a" || s === "baseline_a" || s === "scenario_a") return "baseline";
  if (s === "dewatering_150" || s === "150" || s === "150gpm") return "dewatering_150";
  if (s === "dewatering_400" || s === "400" || s === "400gpm") return "dewatering_400";
  return "historical";
}

function normalizeContaminantList(input) {
  const out = [];
  const seen = new Set();
  const pushName = (raw) => {
    const k = String(raw || "").trim().toLowerCase();
    if (CID_BY_NAME.has(k) && !seen.has(k)) {
      seen.add(k);
      out.push(k);
    }
  };
  if (Array.isArray(input) || input instanceof Set) {
    for (const item of input) pushName(item);
  } else if (input && typeof input === "object") {
    for (const [k, v] of Object.entries(input)) {
      if (v) pushName(k);
    }
  }
  out.sort((a, b) => CID_BY_NAME.get(a) - CID_BY_NAME.get(b));
  return out;
}

function detectTocBase(tocOffsets, tocLens, payloadOff, totalBytes) {
  let minNonZeroOff = Infinity;
  let maxAbsEnd = 0;
  let countNonEmpty = 0;
  for (let i = 0; i < tocLens.length; i++) {
    const len = tocLens[i];
    if (len > 0) {
      countNonEmpty++;
      const off = tocOffsets[i];
      if (off < minNonZeroOff) minNonZeroOff = off;
      if (off + len > maxAbsEnd) maxAbsEnd = off + len;
    }
  }
  if (!countNonEmpty) return payloadOff;
  if (minNonZeroOff < payloadOff) return payloadOff;
  if (minNonZeroOff >= payloadOff && payloadOff + maxAbsEnd > totalBytes && maxAbsEnd <= totalBytes) {
    return 0;
  }
  if (minNonZeroOff === payloadOff) return 0;
  return payloadOff;
}

/**
 * Sparse Run-Length Decoder matching Carbon's VPL1/VPH1 spec.
 * Each run: [pix_u24_le (3B), len_u8 (1B), payload (len B)]
 */
export function decodeRunsIntoScratch(bytes, byteOffset, byteLen, nRuns, scratch) {
  scratch.fill(0);
  if (!bytes || !byteLen || !nRuns) return;
  let p = byteOffset;
  const end = Math.min(bytes.length, byteOffset + byteLen);
  const maxPix = scratch.length;
  for (let i = 0; i < nRuns; i++) {
    if (p + 4 > end) break;
    const pix = bytes[p] | (bytes[p + 1] << 8) | (bytes[p + 2] << 16);
    const len = bytes[p + 3];
    p += 4;
    if (p + len > end) break;
    if (pix + len <= maxPix) {
      scratch.set(bytes.subarray(p, p + len), pix);
    } else if (pix < maxPix) {
      scratch.set(bytes.subarray(p, p + (maxPix - pix)), pix);
    }
    p += len;
  }
}

function popcount4(mask) {
  const m = mask & 0x0f;
  return ((m >> 0) & 1) + ((m >> 1) & 1) + ((m >> 2) & 1) + ((m >> 3) & 1);
}

function resolveVph2Horizon(reqH, hMask) {
  if ((hMask & (1 << reqH)) !== 0) return reqH;
  // For pre-1996 frames (h_mask = 0b1001: L1 + Well Screen), map L2/L3 cleanly to WS (3), else L1 (0)
  if (reqH !== 0 && (hMask & (1 << 3)) !== 0) return 3;
  if ((hMask & 1) !== 0) return 0;
  for (let h = 0; h < 4; h++) {
    if ((hMask & (1 << h)) !== 0) return h;
  }
  return 0;
}

function horizonRankInMask(h, hMask) {
  if ((hMask & (1 << h)) === 0) return -1;
  return popcount4(hMask & ((1 << h) - 1));
}

/**
 * Deterministic fallback builder for VPH2 anchored 4-bit -> 8-bit lookup table,
 * matching scripts/build_compact_valley_plumes.py exactly.
 */
export function buildAnchoredU4ToU8(cMin, cMax, cAdv, cMcl) {
  const lmin = Math.log10(cMin > 0 ? cMin : 0.01);
  const lspan = Math.log10(cMax > cMin ? cMax : (cMin || 0.01) * 1000) - lmin;
  const qAdv = Math.max(2, Math.min(253, Math.round(1 + (254 * (Math.log10(cAdv) - lmin)) / lspan)));
  const qMcl = Math.max(qAdv + 5, Math.min(254, Math.round(1 + (254 * (Math.log10(cMcl) - lmin)) / lspan)));

  const u8ToU4 = new Uint8Array(256);
  for (let q = 1; q < 256; q++) {
    let b;
    if (q < qAdv) {
      b = 1 + Math.min(4, Math.floor((5 * (q - 1)) / Math.max(1, qAdv - 1)));
    } else if (q < qMcl) {
      b = 6 + Math.min(4, Math.floor((5 * (q - qAdv)) / Math.max(1, qMcl - qAdv)));
    } else {
      b = 11 + Math.min(4, Math.floor((5 * (q - qMcl)) / Math.max(1, 256 - qMcl)));
    }
    u8ToU4[q] = b;
  }

  const u4ToU8 = new Uint8Array(16);
  for (let b = 1; b < 16; b++) {
    let first = -1;
    let last = -1;
    for (let q = 1; q < 256; q++) {
      if (u8ToU4[q] === b) {
        if (first < 0) first = q;
        last = q;
      }
    }
    if (first >= 0) {
      u4ToU8[b] = Math.max(1, Math.min(255, (first + last + 1) >> 1));
    }
  }
  return u4ToU8;
}

/**
 * Sparse Nibble-Packed Run-Length Decoder for VPH2 (180x240 4-bit anchored).
 * Each run: [pix_u16_le (2B), len_u8 (1B), packed_nibbles ((len+1)>>1 B)]
 */
export function decodeVph2RunsIntoCoarse(bytes, byteOffset, byteLen, nRuns, u4ToU8, outCoarse) {
  outCoarse.fill(0);
  if (!bytes || !byteLen || !nRuns) return;
  let p = byteOffset;
  const end = Math.min(bytes.length, byteOffset + byteLen);
  const maxPix = outCoarse.length;
  for (let i = 0; i < nRuns; i++) {
    if (p + 3 > end) break;
    const pix = bytes[p] | (bytes[p + 1] << 8);
    const rlen = bytes[p + 2];
    p += 3;
    const nBytes = (rlen + 1) >> 1;
    if (p + nBytes > end) break;
    const lim = pix + rlen <= maxPix ? rlen : Math.max(0, maxPix - pix);
    let j = 0;
    let bp = p;
    while (j + 1 < lim) {
      const b = bytes[bp++];
      outCoarse[pix + j] = u4ToU8[b & 0x0f];
      outCoarse[pix + j + 1] = u4ToU8[(b >> 4) & 0x0f];
      j += 2;
    }
    if (j < lim) {
      const b = bytes[bp];
      outCoarse[pix + j] = u4ToU8[b & 0x0f];
    }
    p += nBytes;
  }
}

/**
 * Bilinear upsample from coarse (nxC x nyC, e.g. 180x240) into full (nxF x nyF, e.g. 360x480),
 * clamped to 0..255 and strictly masked by activeMap (>= 0).
 */
export function upsampleCoarseToFull(coarse, nxC, nyC, outFull, nxF, nyF, activeMap) {
  if (nxC === nxF && nyC === nyF) {
    for (let p = 0; p < outFull.length; p++) {
      outFull[p] = activeMap && activeMap[p] < 0 ? 0 : coarse[p];
    }
    return;
  }

  // Fast exact cell-center 2x bilinear path (180x240 -> 360x480)
  if (nxF === nxC * 2 && nyF === nyC * 2) {
    let p = 0;
    for (let rf = 0; rf < nyF; rf++) {
      const rc = rf >> 1;
      const oddR = rf & 1;
      const rNear = rc;
      const rFar = oddR ? (rc + 1 < nyC ? rc + 1 : rc) : (rc > 0 ? rc - 1 : 0);
      const rowNear = rNear * nxC;
      const rowFar = rFar * nxC;
      for (let cf = 0; cf < nxF; cf++, p++) {
        if (activeMap && activeMap[p] < 0) {
          outFull[p] = 0;
          continue;
        }
        const cc = cf >> 1;
        const oddC = cf & 1;
        const cNear = cc;
        const cFar = oddC ? (cc + 1 < nxC ? cc + 1 : cc) : (cc > 0 ? cc - 1 : 0);
        const v00 = coarse[rowNear + cNear];
        const v10 = coarse[rowNear + cFar];
        const v01 = coarse[rowFar + cNear];
        const v11 = coarse[rowFar + cFar];
        if ((v00 | v10 | v01 | v11) === 0) {
          outFull[p] = 0;
        } else {
          const val = (9 * v00 + 3 * v10 + 3 * v01 + v11 + 8) >> 4;
          outFull[p] = val > 255 ? 255 : val;
        }
      }
    }
    return;
  }

  // General bilinear fallback
  const scaleY = nyC / nyF;
  const scaleX = nxC / nxF;
  let p = 0;
  for (let rf = 0; rf < nyF; rf++) {
    const sy = Math.max(0, Math.min(nyC - 1, (rf + 0.5) * scaleY - 0.5));
    const r0 = Math.floor(sy);
    const r1 = Math.min(nyC - 1, r0 + 1);
    const wy = sy - r0;
    const wy0 = 1 - wy;
    const row0 = r0 * nxC;
    const row1 = r1 * nxC;
    for (let cf = 0; cf < nxF; cf++, p++) {
      if (activeMap && activeMap[p] < 0) {
        outFull[p] = 0;
        continue;
      }
      const sx = Math.max(0, Math.min(nxC - 1, (cf + 0.5) * scaleX - 0.5));
      const c0 = Math.floor(sx);
      const c1 = Math.min(nxC - 1, c0 + 1);
      const wx = sx - c0;
      const wx0 = 1 - wx;
      const v =
        wy0 * (wx0 * coarse[row0 + c0] + wx * coarse[row0 + c1]) +
        wy * (wx0 * coarse[row1 + c0] + wx * coarse[row1 + c1]);
      outFull[p] = Math.max(0, Math.min(255, Math.round(v)));
    }
  }
}

function buildContaminantTables(meta) {
  const cMin = Number(meta.cMin) > 0 ? Number(meta.cMin) : 0.01;
  const cMax = Number(meta.cMax) > cMin ? Number(meta.cMax) : cMin * 1000;
  const cAdv = Number(meta.cAdv) > 0 ? Number(meta.cAdv) : cMin * 5;
  const cMcl = Number(meta.cMcl) > 0 ? Number(meta.cMcl) : cAdv * 4;
  const logMin = Math.log10(cMin);
  const logSpan = Math.log10(cMax) - logMin;

  const qToConc = new Float32Array(256);
  const qToNormAdv = new Float32Array(256);
  qToConc[0] = 0;
  qToNormAdv[0] = 0;
  for (let q = 1; q < 256; q++) {
    const conc = Math.pow(10, logMin + ((q - 1) / 254) * logSpan);
    qToConc[q] = conc;
    qToNormAdv[q] = conc / cAdv;
  }

  const concToQ = (c) => {
    if (!(c > 0)) return 0;
    if (c <= cMin) return 1;
    if (c >= cMax) return 255;
    return Math.max(1, Math.min(255, Math.round(1 + (254 * (Math.log10(c) - logMin)) / logSpan)));
  };

  const qAdv = concToQ(cAdv);
  const qMcl = concToQ(cMcl);
  const qDisp = 1; // Every nonzero quantized cell is >= c_min display floor

  const [r, g, b] = hexToRgb(meta.color);
  // Subtle tint lift for low-level plumes, deepening toward MCL/max
  const lutSolid = new Uint32Array(256);
  const lutEstHi = new Uint32Array(256);
  const lutEstLo = new Uint32Array(256);

  lutSolid[0] = 0;
  lutEstHi[0] = 0;
  lutEstLo[0] = 0;

  for (let q = 1; q < 256; q++) {
    const t = (q - 1) / 254;
    // Perceptual ramp: gentle visibility near floor, clear knee near advisory & MCL, cap at 174/255 (0.68)
    const normMcl = Math.min(1, q / Math.max(1, qMcl));
    const curve = 0.16 + 0.56 * Math.pow(normMcl, 0.78) + 0.28 * Math.pow(t, 0.9);
    const alphaSolid = Math.max(24, Math.min(MAX_ALPHA_U8, Math.round(curve * MAX_ALPHA_U8)));

    // Gently deepen chroma at high exceedance (> MCL)
    const exceedBoost = q >= qMcl ? Math.min(1, (q - qMcl) / Math.max(1, 255 - qMcl)) : 0;
    const rr = Math.max(0, Math.round(r * (1 - 0.16 * exceedBoost)));
    const gg = Math.max(0, Math.round(g * (1 - 0.16 * exceedBoost)));
    const bb = Math.max(0, Math.round(b * (1 - 0.16 * exceedBoost)));

    lutSolid[q] = packRgba(rr, gg, bb, alphaSolid);
    // Estimated/screening-only checkerboard stipple (visibly lighter & textured)
    const alphaEstHi = Math.max(18, Math.min(120, Math.round(alphaSolid * 0.64)));
    const alphaEstLo = Math.max(6, Math.min(54, Math.round(alphaSolid * 0.24)));
    lutEstHi[q] = packRgba(rr, gg, bb, alphaEstHi);
    lutEstLo[q] = packRgba(rr, gg, bb, alphaEstLo);
  }

  return {
    qToConc,
    qToNormAdv,
    qAdv,
    qMcl,
    qDisp,
    lutSolid,
    lutEstHi,
    lutEstLo,
  };
}

export function parseTier1Buffer(arrayBuffer) {
  if (!arrayBuffer || arrayBuffer.byteLength < 80) {
    throw new Error("Tier 1 VPL1 binary is truncated or empty.");
  }
  const view = new DataView(arrayBuffer);
  const bytes = new Uint8Array(arrayBuffer);
  const magic = readAscii(view, 0, 4);
  if (magic !== "VPL1") {
    throw new Error(`Invalid Tier 1 magic "${magic}" (expected "VPL1").`);
  }

  const version = view.getUint16(4, true);
  const flags = view.getUint16(6, true);
  const nx = view.getUint16(8, true);
  const ny = view.getUint16(10, true);
  const nContam = view.getUint8(12);
  const nHorizons = view.getUint8(13);
  const nTracks = view.getUint8(14);

  const xMin = view.getFloat64(16, true);
  const yMin = view.getFloat64(24, true);
  const dx = view.getFloat64(32, true);
  const dy = view.getFloat64(40, true);

  const nActive = view.getUint32(48, true);
  const bitsetOff = view.getUint32(52, true);
  const l1BotmOff = view.getUint32(56, true);
  const contamMetaOff = view.getUint32(60, true);
  const tocOff = view.getUint32(64, true);
  const payloadOff = view.getUint32(68, true);

  const nPix = nx * ny;
  const bitsetLen = Math.ceil(nPix / 8);
  const bitset = bytes.subarray(bitsetOff, bitsetOff + bitsetLen);

  // Build O(1) pixel -> k_act lookup table
  const activeMap = new Int32Array(nPix);
  activeMap.fill(-1);
  let kAct = 0;
  for (let p = 0; p < nPix; p++) {
    if ((bitset[p >> 3] & (1 << (p & 7))) !== 0) {
      activeMap[p] = kAct++;
    }
  }

  // L1 bottom elevation (ft NAVD88 * 2)
  const l1BotmFtX2 = new Uint16Array(nActive);
  for (let k = 0; k < nActive; k++) {
    const pos = l1BotmOff + (k << 1);
    l1BotmFtX2[k] = pos + 2 <= bytes.length ? view.getUint16(pos, true) : 0;
  }

  // Contaminant metadata (nContam x 32B)
  const contamMeta = [];
  for (let cid = 0; cid < nContam; cid++) {
    const off = contamMetaOff + cid * 32;
    const rawId = readAscii(view, off, 12).toLowerCase();
    const def = CONTAMINANT_DEFS[cid] || CONTAMINANT_DEFS[0];
    const id = rawId || def.id;
    const cMin = view.getFloat32(off + 12, true);
    const cMax = view.getFloat32(off + 16, true);
    const cAdv = view.getFloat32(off + 20, true);
    const cMcl = view.getFloat32(off + 24, true);
    const unitScale = view.getFloat32(off + 28, true) || 1.0;
    const merged = {
      ...def,
      cid,
      id,
      cMin: Number.isFinite(cMin) && cMin > 0 ? cMin : def.defaultMin,
      cMax: Number.isFinite(cMax) && cMax > 0 ? cMax : def.defaultMax,
      cAdv: Number.isFinite(cAdv) && cAdv > 0 ? cAdv : def.defaultAdv,
      cMcl: Number.isFinite(cMcl) && cMcl > 0 ? cMcl : def.defaultMcl,
      unitScale,
    };
    contamMeta.push({
      ...merged,
      tables: buildContaminantTables(merged),
    });
  }

  // TOC: (nContam * nHorizons * nTracks) x 12B
  const tocCount = nContam * nHorizons * nTracks;
  const tocOffsets = new Uint32Array(tocCount);
  const tocLens = new Uint32Array(tocCount);
  const tocRuns = new Uint32Array(tocCount);
  for (let i = 0; i < tocCount; i++) {
    const pos = tocOff + i * 12;
    tocOffsets[i] = view.getUint32(pos, true);
    tocLens[i] = view.getUint32(pos + 4, true);
    tocRuns[i] = view.getUint32(pos + 8, true);
  }
  const tocBase = detectTocBase(tocOffsets, tocLens, payloadOff, bytes.length);

  const xMax = xMin + nx * dx;
  const yMax = yMin + ny * dy;
  const [lonNW, latNW] = merc3857ToLonLat(xMin, yMax);
  const [lonSE, latSE] = merc3857ToLonLat(xMax, yMin);

  return {
    version,
    flags,
    nx,
    ny,
    nPix,
    nContam,
    nHorizons,
    nTracks,
    xMin,
    yMin,
    xMax,
    yMax,
    dx,
    dy,
    latNW,
    lonNW,
    latSE,
    lonSE,
    nActive,
    activeCountFound: kAct,
    activeMap,
    l1BotmFtX2,
    contamMeta,
    tocOffsets,
    tocLens,
    tocRuns,
    tocBase,
    bytes,
    byteLength: arrayBuffer.byteLength,
  };
}

export function parseTier2Buffer(arrayBuffer, expectedName) {
  if (!arrayBuffer || arrayBuffer.byteLength < 80) {
    throw new Error(`Tier 2 binary (${expectedName}) is truncated or empty.`);
  }
  const view = new DataView(arrayBuffer);
  const bytes = new Uint8Array(arrayBuffer);
  const magic = readAscii(view, 0, 4);

  if (magic === "VPH2") {
    const version = view.getUint16(4, true);
    const cid = view.getUint16(6, true);
    const nHorizons = view.getUint16(8, true);
    const nTracks = view.getUint16(10, true);
    const quantBits = view.getUint16(12, true);
    const nSteps = view.getUint16(14, true);
    const tForkIdx = view.getUint16(16, true);
    const nx = view.getUint16(18, true);
    const ny = view.getUint16(20, true);
    const qAdvBin = view.getUint8(22);
    const qMclBin = view.getUint8(23);

    const cMin = view.getFloat32(26, true);
    const cMax = view.getFloat32(30, true);
    const cAdv = view.getFloat32(34, true);
    const cMcl = view.getFloat32(38, true);

    const stepsMetaOff = view.getUint32(42, true);
    const tocOff = view.getUint32(46, true);
    const payloadOff = view.getUint32(50, true);

    let u4ToU8 = new Uint8Array(16);
    let anyLutNonZero = false;
    for (let i = 0; i < 16; i++) {
      const v = bytes[54 + i];
      u4ToU8[i] = v;
      if (v > 0) anyLutNonZero = true;
    }
    if (!anyLutNonZero) {
      u4ToU8 = buildAnchoredU4ToU8(cMin, cMax, cAdv, cMcl);
    }

    const steps = new Array(nSteps);
    let totalPlanes = 0;
    for (let s = 0; s < nSteps; s++) {
      const pos = stepsMetaOff + s * 12;
      const hMask = view.getUint8(pos + 6);
      const tocBaseIdx = view.getUint32(pos + 8, true);
      const planesThisStep = popcount4(hMask) * nTracks;
      if (tocBaseIdx + planesThisStep > totalPlanes) {
        totalPlanes = tocBaseIdx + planesThisStep;
      }
      steps[s] = {
        index: s,
        year: view.getFloat32(pos, true),
        quarter: view.getUint8(pos + 4),
        scenarioTag: view.getUint8(pos + 5),
        hMask,
        tocBaseIdx,
      };
    }

    const tocOffsets = new Uint32Array(totalPlanes);
    const tocLens = new Uint32Array(totalPlanes);
    const tocRuns = new Uint32Array(totalPlanes);
    for (let i = 0; i < totalPlanes; i++) {
      const pos = tocOff + i * 12;
      tocOffsets[i] = view.getUint32(pos, true);
      tocLens[i] = view.getUint32(pos + 4, true);
      tocRuns[i] = view.getUint32(pos + 8, true);
    }
    const tocBase = detectTocBase(tocOffsets, tocLens, payloadOff, bytes.length);

    return {
      format: "VPH2",
      name: expectedName,
      version,
      cid,
      nHorizons,
      nTracks,
      quantBits,
      nSteps,
      tForkIdx,
      nx,
      ny,
      qAdvBin,
      qMclBin,
      cMin,
      cMax,
      cAdv,
      cMcl,
      u4ToU8,
      steps,
      tocOffsets,
      tocLens,
      tocRuns,
      tocBase,
      bytes,
      byteLength: arrayBuffer.byteLength,
    };
  }

  if (magic !== "VPH1") {
    throw new Error(`Invalid Tier 2 magic "${magic}" for ${expectedName} (expected "VPH2" or "VPH1").`);
  }

  const version = view.getUint16(4, true);
  const cid = view.getUint8(6);
  const nHorizons = view.getUint8(7);
  const nTracks = view.getUint8(8);
  const nSteps = view.getUint16(10, true);
  const tForkIdx = view.getUint16(12, true);
  const nx = view.getUint16(14, true);
  const ny = view.getUint16(16, true);

  const cMin = view.getFloat32(20, true);
  const cMax = view.getFloat32(24, true);
  const cAdv = view.getFloat32(28, true);
  const cMcl = view.getFloat32(32, true);

  const stepsMetaOff = view.getUint32(36, true);
  const tocOff = view.getUint32(40, true);
  const payloadOff = view.getUint32(44, true);

  const steps = new Array(nSteps);
  for (let s = 0; s < nSteps; s++) {
    const pos = stepsMetaOff + s * 8;
    steps[s] = {
      index: s,
      year: view.getFloat32(pos, true),
      quarter: view.getUint8(pos + 4),
      scenarioTag: view.getUint8(pos + 5),
      hMask: 0x0f,
      tocBaseIdx: s * nHorizons * nTracks,
    };
  }

  const tocCount = nSteps * nHorizons * nTracks;
  const tocOffsets = new Uint32Array(tocCount);
  const tocLens = new Uint32Array(tocCount);
  const tocRuns = new Uint32Array(tocCount);
  for (let i = 0; i < tocCount; i++) {
    const pos = tocOff + i * 12;
    tocOffsets[i] = view.getUint32(pos, true);
    tocLens[i] = view.getUint32(pos + 4, true);
    tocRuns[i] = view.getUint32(pos + 8, true);
  }
  const tocBase = detectTocBase(tocOffsets, tocLens, payloadOff, bytes.length);

  return {
    format: "VPH1",
    name: expectedName,
    version,
    cid,
    nHorizons,
    nTracks,
    quantBits: 8,
    nSteps,
    tForkIdx,
    nx,
    ny,
    cMin,
    cMax,
    cAdv,
    cMcl,
    u4ToU8: null,
    steps,
    tocOffsets,
    tocLens,
    tocRuns,
    tocBase,
    bytes,
    byteLength: arrayBuffer.byteLength,
  };
}

export function selectTier2StepSpan(t2, year, scenario, dewateringGpm) {
  if (!t2 || !t2.steps || !t2.steps.length) {
    return { loIdx: -1, hiIdx: -1, alpha: 0 };
  }
  const steps = t2.steps;

  // Benzene dewatering stress cases (scenario_tag 3 = 150 GPM, 4 = 400 GPM)
  if (t2.cid === 3) {
    const wantTag =
      scenario === "dewatering_400" || Number(dewateringGpm) === 400
        ? 4
        : scenario === "dewatering_150" || Number(dewateringGpm) === 150
          ? 3
          : 0;
    if (wantTag === 3 || wantTag === 4) {
      for (let i = 0; i < steps.length; i++) {
        if (steps[i].scenarioTag === wantTag) {
          return { loIdx: i, hiIdx: i, alpha: 0 };
        }
      }
    }
  }

  const yr = Number(year);
  const targetTag = yr > 2026.001 ? (scenario === "mitigated" ? 2 : 1) : 0;

  // Search strictly within the same scenarioTag (never interpolate across scenarioTag boundaries!)
  let loIdx = -1;
  let loYr = -Infinity;
  let hiIdx = -1;
  let hiYr = Infinity;
  for (let i = 0; i < steps.length; i++) {
    const st = steps[i];
    if (st.scenarioTag !== targetTag) continue;
    const sy = st.year;
    if (Math.abs(sy - yr) < 1e-4) {
      return { loIdx: i, hiIdx: i, alpha: 0 };
    }
    if (sy < yr && sy > loYr) {
      loYr = sy;
      loIdx = i;
    } else if (sy > yr && sy < hiYr) {
      hiYr = sy;
      hiIdx = i;
    }
  }

  if (loIdx >= 0 && hiIdx >= 0) {
    const span = hiYr - loYr;
    const alpha = span > 1e-6 ? Math.max(0, Math.min(1, (yr - loYr) / span)) : 0;
    return { loIdx, hiIdx, alpha };
  }
  if (loIdx >= 0) return { loIdx, hiIdx: loIdx, alpha: 0 };
  if (hiIdx >= 0) return { loIdx: hiIdx, hiIdx, alpha: 0 };

  // Fallback across all non-dewatering steps (nearest single step, no cross-tag blending)
  let bestIdx = -1;
  let bestDiff = Infinity;
  for (let i = 0; i < steps.length; i++) {
    if (steps[i].scenarioTag > 2) continue;
    const diff = Math.abs(steps[i].year - yr);
    if (diff < bestDiff) {
      bestDiff = diff;
      bestIdx = i;
    }
  }
  const idx = bestIdx >= 0 ? bestIdx : 0;
  return { loIdx: idx, hiIdx: idx, alpha: 0 };
}

// Standard 16-case Marching Squares edge table (edges: 0=top, 1=right, 2=bottom, 3=left)
const MS_EDGES = [
  [],
  [3, 2],
  [2, 1],
  [3, 1],
  [0, 1],
  [3, 0, 2, 1],
  [0, 2],
  [3, 0],
  [3, 0],
  [0, 2],
  [3, 2, 0, 1],
  [0, 1],
  [3, 1],
  [2, 1],
  [3, 2],
  [],
];

function interpEdge(edge, c, r, q00, q10, q11, q01, thr) {
  const frac = (a, b) => {
    const d = b - a;
    if (Math.abs(d) < 1e-6) return 0.5;
    const t = (thr - a) / d;
    return t < 0 ? 0 : t > 1 ? 1 : t;
  };
  switch (edge) {
    case 0: // top (00 -> 10)
      return [c + frac(q00, q10), r];
    case 1: // right (10 -> 11)
      return [c + 1, r + frac(q10, q11)];
    case 2: // bottom (01 -> 11)
      return [c + frac(q01, q11), r + 1];
    default: // left (00 -> 01)
      return [c, r + frac(q00, q01)];
  }
}

export function createValleyPlumesController({ basePath = "" } = {}) {
  let tier1 = null;
  let summary = null;
  let initPromise = null;
  let initialized = false;
  let initError = null;

  // Tier 2 sparse binary cache (kept strictly raw Uint8Array in memory)
  const tier2Map = new Map(); // name -> parsedTier2
  const inflightMap = new Map(); // name -> { promise, controller }

  // Reusable scratch buffers for compositing (allocated on init)
  // 2 tracks x 6 contaminants max, lazily allocated only as needed
  let scratchVer = null; // Array<Uint8Array>(6)
  let scratchTot = null; // Array<Uint8Array>(6)
  let activeDecodedTrack = null; // Uint8Array(6) tracks which buffers were decoded for current frame
  let vph2CoarseLo = null; // Reusable Uint8Array(nx*ny) for VPH2 coarse plane decode
  let vph2CoarseHi = null; // Reusable Uint8Array(nx*ny) for VPH2 keyframe linear blend

  // Reusable 3-horizon vertical column cache for fast transect slicing
  let colCacheKey = "";
  let colCache = null; // Map<cid, { ver: [Uint8Array, Uint8Array, Uint8Array], tot: [Uint8Array, Uint8Array, Uint8Array] }>

  // Offscreen fixed-size 360x480 composition canvas
  let offCanvas = null;
  let offCtx = null;
  let offImageData = null;
  let offImg32 = null;

  // Leaflet map + layer state
  let map = null;
  let leafletLayer = null;
  let visCanvas = null;
  let visCtx = null;
  let cssW = 0;
  let cssH = 0;
  let dpr = 1;
  let isZooming = false;
  let isPanning = false;
  let rafId = null;
  let contourTimer = null;
  let compositeDirty = true;

  // Controller state
  const state = {
    contaminants: ["nitrate"],
    year: 2026,
    scenario: "historical",
    horizon: 0, // 0=L1, 1=L2, 2=L3, 3=WS
    confidence: "verified", // "verified" | "holistic"
    dewateringGpm: 0, // 0 | 150 | 400
    scrubbing: false,
    visible: true,
  };

  const listeners = new Set();

  function notify() {
    const snap = getState();
    for (const fn of listeners) {
      try {
        fn(snap);
      } catch (err) {
        console.error("[valley_plumes] subscriber error:", err);
      }
    }
  }

  function ensureOffscreen(nx, ny) {
    if (typeof document === "undefined") return;
    if (!offCanvas) {
      offCanvas = document.createElement("canvas");
      offCanvas.width = nx;
      offCanvas.height = ny;
      offCtx = offCanvas.getContext("2d");
      offImageData = offCtx.createImageData(nx, ny);
      offImg32 = new Uint32Array(offImageData.data.buffer);
    } else if (offCanvas.width !== nx || offCanvas.height !== ny) {
      offCanvas.width = nx;
      offCanvas.height = ny;
      offImageData = offCtx.createImageData(nx, ny);
      offImg32 = new Uint32Array(offImageData.data.buffer);
    }
  }

  function ensureScratchFor(cid) {
    if (!tier1) return null;
    if (!scratchVer) {
      scratchVer = new Array(tier1.nContam).fill(null);
      scratchTot = new Array(tier1.nContam).fill(null);
      activeDecodedTrack = new Uint8Array(tier1.nContam);
    }
    if (!scratchVer[cid]) {
      scratchVer[cid] = new Uint8Array(tier1.nPix);
    }
    if (!scratchTot[cid]) {
      scratchTot[cid] = new Uint8Array(tier1.nPix);
    }
    return { ver: scratchVer[cid], tot: scratchTot[cid] };
  }

  function needsTier2For(name) {
    if (state.year !== 2026) return true;
    if (state.scenario === "mitigated" || state.scenario === "dewatering_150" || state.scenario === "dewatering_400") {
      return true;
    }
    if (name === "benzene" && Number(state.dewateringGpm) > 0) return true;
    return false;
  }

  function getMinHistYear() {
    let minYr = DEFAULT_MIN_HIST_YEAR;
    for (const t2 of tier2Map.values()) {
      const firstYr = Number(t2?.steps?.[0]?.year);
      if (Number.isFinite(firstYr) && firstYr > 0 && firstYr < minYr) {
        minYr = Math.floor(firstYr);
      }
    }
    const hist = summary?.annual_history_1915_2026 || summary?.annual_history_1996_2026;
    if (Array.isArray(hist) && hist.length) {
      const sumFirst = Number(hist[0]?.year);
      if (Number.isFinite(sumFirst) && sumFirst > 0 && sumFirst < minYr) {
        minYr = Math.floor(sumFirst);
      }
    }
    return minYr;
  }

  function touchTier2(name) {
    if (!tier2Map.has(name)) return;
    const entry = tier2Map.get(name);
    tier2Map.delete(name);
    tier2Map.set(name, entry);
  }

  function getTier2CachedBytes() {
    let bytes = 0;
    for (const t2 of tier2Map.values()) {
      bytes += t2.byteLength || 0;
    }
    return bytes;
  }

  function evictTier2Entry(name) {
    if (!tier2Map.has(name)) return false;
    tier2Map.delete(name);
    const cid = CID_BY_NAME.get(name);
    if (cid !== undefined && colCache && colCache.has(cid)) {
      colCache.delete(cid);
      colCacheKey = "";
    }
    return true;
  }

  function enforceTier2MemoryCap(protectedName = null) {
    let totalBytes = getTier2CachedBytes();
    if (totalBytes <= TIER2_RAM_CAP_BYTES) return;

    const checkedSet = new Set(state.contaminants);
    if (protectedName) checkedSet.add(protectedName);

    // Evict least-recently-used unchecked Tier 2 buffers first (oldest keys in Map order)
    for (const candidate of Array.from(tier2Map.keys())) {
      if (totalBytes <= TIER2_RAM_CAP_BYTES) break;
      if (checkedSet.has(candidate)) continue;
      const t2 = tier2Map.get(candidate);
      const sz = t2 ? t2.byteLength || 0 : 0;
      if (evictTier2Entry(candidate)) {
        totalBytes -= sz;
      }
    }
  }

  function loadTier2(name) {
    if (!CID_BY_NAME.has(name)) return Promise.resolve(null);
    if (tier2Map.has(name)) {
      touchTier2(name);
      return Promise.resolve(tier2Map.get(name));
    }
    const existing = inflightMap.get(name);
    if (existing) return existing.promise;

    const controller = typeof AbortController !== "undefined" ? new AbortController() : null;
    const url = resolveAssetUrl(`data/plumes/hist_${name}.bin`, basePath);
    const promise = fetch(url, {
      signal: controller ? controller.signal : undefined,
    })
      .then((resp) => {
        if (!resp.ok) throw new Error(`HTTP ${resp.status} for ${url}`);
        return resp.arrayBuffer();
      })
      .then((buf) => {
        const parsed = parseTier2Buffer(buf, name);
        tier2Map.delete(name);
        tier2Map.set(name, parsed);
        enforceTier2MemoryCap(name);
        inflightMap.delete(name);
        colCacheKey = "";
        compositeDirty = true;
        if (activeDecodedTrack) activeDecodedTrack.fill(0);
        scheduleDraw();
        notify();
        return parsed;
      })
      .catch((err) => {
        inflightMap.delete(name);
        if (err && err.name === "AbortError") return null;
        console.warn(`[valley_plumes] Tier 2 load failed for ${name}:`, err);
        notify();
        return null;
      });

    inflightMap.set(name, { promise, controller });
    notify();
    return promise;
  }

  function triggerNeededTier2Fetches() {
    for (const name of state.contaminants) {
      if (needsTier2For(name) && !tier2Map.has(name)) {
        loadTier2(name);
      }
    }
  }

  function ensureVph2CoarseScratch(nPixCoarse) {
    if (!vph2CoarseLo || vph2CoarseLo.length !== nPixCoarse) {
      vph2CoarseLo = new Uint8Array(nPixCoarse);
      vph2CoarseHi = new Uint8Array(nPixCoarse);
    }
  }

  function decodeVph2SingleStep(t2, stepIdx, horizon, track, outCoarse) {
    const st = t2.steps[stepIdx];
    const hEff = resolveVph2Horizon(Math.max(0, Math.min(t2.nHorizons - 1, horizon)), st.hMask);
    const rank = horizonRankInMask(hEff, st.hMask);
    if (rank < 0) {
      outCoarse.fill(0);
      return;
    }
    const tr = Math.max(0, Math.min(t2.nTracks - 1, track));
    const idx = st.tocBaseIdx + rank * t2.nTracks + tr;
    const off = t2.tocBase + t2.tocOffsets[idx];
    const len = t2.tocLens[idx];
    const runs = t2.tocRuns[idx];
    decodeVph2RunsIntoCoarse(t2.bytes, off, len, runs, t2.u4ToU8, outCoarse);
  }

  function decodeContaminantPlane(cid, horizon, track, outScratch) {
    if (!tier1) {
      outScratch.fill(0);
      return false;
    }
    const name = tier1.contamMeta[cid]?.id || CONTAMINANT_NAMES[cid];
    const useTier2 = needsTier2For(name) && tier2Map.has(name);

    if (useTier2) {
      touchTier2(name);
      const t2 = tier2Map.get(name);
      const span = selectTier2StepSpan(t2, state.year, state.scenario, state.dewateringGpm);
      if (span.loIdx < 0) {
        outScratch.fill(0);
        return false;
      }

      if (t2.format === "VPH2") {
        const nPixCoarse = t2.nx * t2.ny;
        ensureVph2CoarseScratch(nPixCoarse);
        decodeVph2SingleStep(t2, span.loIdx, horizon, track, vph2CoarseLo);
        if (span.hiIdx !== span.loIdx && span.alpha > 0) {
          decodeVph2SingleStep(t2, span.hiIdx, horizon, track, vph2CoarseHi);
          const a = span.alpha;
          const b = 1 - a;
          for (let i = 0; i < nPixCoarse; i++) {
            const vLo = vph2CoarseLo[i];
            const vHi = vph2CoarseHi[i];
            if ((vLo | vHi) === 0) {
              vph2CoarseLo[i] = 0;
            } else {
              vph2CoarseLo[i] = Math.max(0, Math.min(255, Math.round(vLo * b + vHi * a)));
            }
          }
        }
        upsampleCoarseToFull(vph2CoarseLo, t2.nx, t2.ny, outScratch, tier1.nx, tier1.ny, tier1.activeMap);
        return true;
      }

      // Backward-compatible VPH1 full-res 8-bit decode
      const h = Math.max(0, Math.min(t2.nHorizons - 1, horizon));
      const tr = Math.max(0, Math.min(t2.nTracks - 1, track));
      const idx = (span.loIdx * t2.nHorizons + h) * t2.nTracks + tr;
      const off = t2.tocBase + t2.tocOffsets[idx];
      const len = t2.tocLens[idx];
      const runs = t2.tocRuns[idx];
      decodeRunsIntoScratch(t2.bytes, off, len, runs, outScratch);
      return true;
    }

    // Tier 1 (2026 baseline snapshot — immediate zero-wait full-res 360x480 8-bit rendering)
    const h = Math.max(0, Math.min(tier1.nHorizons - 1, horizon));
    const tr = Math.max(0, Math.min(tier1.nTracks - 1, track));
    const idx = (cid * tier1.nHorizons + h) * tier1.nTracks + tr;
    const off = tier1.tocBase + tier1.tocOffsets[idx];
    const len = tier1.tocLens[idx];
    const runs = tier1.tocRuns[idx];
    decodeRunsIntoScratch(tier1.bytes, off, len, runs, outScratch);
    return true;
  }

  function recompositeOffscreen() {
    if (!tier1 || !offImg32) return;
    compositeDirty = false;

    const checkedCids = state.contaminants
      .map((name) => CID_BY_NAME.get(name))
      .filter((cid) => cid !== undefined && cid < tier1.nContam);

    const nPix = tier1.nPix;
    const nx = tier1.nx;
    const isHolistic = state.confidence === "holistic";
    const horizon = state.horizon;

    if (checkedCids.length === 0) {
      offImg32.fill(0);
      offCtx.putImageData(offImageData, 0, 0);
      return;
    }

    // Decode checked contaminants into reusable scratch arrays
    for (let i = 0; i < checkedCids.length; i++) {
      const cid = checkedCids[i];
      const sc = ensureScratchFor(cid);
      decodeContaminantPlane(cid, horizon, 0, sc.ver);
      if (isHolistic && tier1.nTracks > 1) {
        decodeContaminantPlane(cid, horizon, 1, sc.tot);
      }
      activeDecodedTrack[cid] = isHolistic ? 2 : 1;
    }

    // Fast path: single contaminant selected
    if (checkedCids.length === 1) {
      const cid = checkedCids[0];
      const tables = tier1.contamMeta[cid].tables;
      const lutSolid = tables.lutSolid;
      const ver = scratchVer[cid];

      if (!isHolistic || tier1.nTracks < 2) {
        for (let p = 0; p < nPix; p++) {
          const q = ver[p];
          offImg32[p] = q ? lutSolid[q] : 0;
        }
      } else {
        const tot = scratchTot[cid];
        const lutEstHi = tables.lutEstHi;
        const lutEstLo = tables.lutEstLo;
        const qDisp = tables.qDisp;
        let p = 0;
        const ny = tier1.ny;
        for (let r = 0; r < ny; r++) {
          for (let c = 0; c < nx; c++, p++) {
            const qt = tot[p];
            if (!qt) {
              offImg32[p] = 0;
              continue;
            }
            const qv = ver[p];
            if (qv >= qDisp) {
              offImg32[p] = lutSolid[qt];
            } else {
              offImg32[p] = ((r + c) & 1) === 0 ? lutEstHi[qt] : lutEstLo[qt];
            }
          }
        }
      }

      offCtx.putImageData(offImageData, 0, 0);
      return;
    }

    // Multi-contaminant path: max-normalized exceedance dominance + Tufte diagonal weave
    const k = checkedCids.length;
    const verBufs = new Array(k);
    const totBufs = new Array(k);
    const normArrs = new Array(k);
    const solidLuts = new Array(k);
    const estHiLuts = new Array(k);
    const estLoLuts = new Array(k);
    const qDisps = new Uint8Array(k);
    const cidOffsets = new Uint8Array(k);

    for (let i = 0; i < k; i++) {
      const cid = checkedCids[i];
      const meta = tier1.contamMeta[cid];
      verBufs[i] = scratchVer[cid];
      totBufs[i] = isHolistic && tier1.nTracks > 1 ? scratchTot[cid] : scratchVer[cid];
      normArrs[i] = meta.tables.qToNormAdv;
      solidLuts[i] = meta.tables.lutSolid;
      estHiLuts[i] = meta.tables.lutEstHi;
      estLoLuts[i] = meta.tables.lutEstLo;
      qDisps[i] = meta.tables.qDisp;
      cidOffsets[i] = meta.weaveOffset ?? cid;
    }

    const ny = tier1.ny;
    let p = 0;
    for (let r = 0; r < ny; r++) {
      for (let c = 0; c < nx; c++, p++) {
        let i1 = -1;
        let n1 = 0;
        let q1 = 0;
        let i2 = -1;
        let n2 = 0;
        let q2 = 0;

        for (let i = 0; i < k; i++) {
          const q = totBufs[i][p];
          if (q === 0) continue;
          const norm = normArrs[i][q];
          if (norm > n1) {
            i2 = i1;
            n2 = n1;
            q2 = q1;
            i1 = i;
            n1 = norm;
            q1 = q;
          } else if (norm > n2) {
            i2 = i;
            n2 = norm;
            q2 = q;
          }
        }

        if (i1 < 0) {
          offImg32[p] = 0;
          continue;
        }

        // Tufte diagonal weave when >= 2 contaminants overlap above 0.35 normalized advisory
        let pickIdx = i1;
        let pickQ = q1;
        if (i2 >= 0 && n2 >= WEAVE_NORM_THRESHOLD && (((r + c + cidOffsets[i2]) & 3) === 0)) {
          pickIdx = i2;
          pickQ = q2;
        }

        if (isHolistic && verBufs[pickIdx][p] < qDisps[pickIdx]) {
          offImg32[p] = ((r + c) & 1) === 0 ? estHiLuts[pickIdx][pickQ] : estLoLuts[pickIdx][pickQ];
        } else {
          offImg32[p] = solidLuts[pickIdx][pickQ];
        }
      }
    }

    offCtx.putImageData(offImageData, 0, 0);
  }

  function drawContoursViewport(ptNW, ptSE) {
    if (!tier1 || !visCtx || !map) return;
    if (state.scrubbing || isZooming || isPanning) return;

    const checkedCids = state.contaminants
      .map((name) => CID_BY_NAME.get(name))
      .filter((cid) => cid !== undefined && cid < tier1.nContam);
    if (!checkedCids.length) return;

    const nx = tier1.nx;
    const ny = tier1.ny;
    const bounds = map.getBounds();
    const [vxMin, vyMin] = lonLatToMerc3857(bounds.getWest(), bounds.getSouth());
    const [vxMax, vyMax] = lonLatToMerc3857(bounds.getEast(), bounds.getNorth());

    const cStart = Math.max(0, Math.floor((vxMin - tier1.xMin) / tier1.dx) - 1);
    const cEnd = Math.min(nx - 2, Math.ceil((vxMax - tier1.xMin) / tier1.dx) + 1);
    const rStart = Math.max(0, Math.floor((tier1.yMax - vyMax) / tier1.dy) - 1);
    const rEnd = Math.min(ny - 2, Math.ceil((tier1.yMax - vyMin) / tier1.dy) + 1);
    if (cEnd < cStart || rEnd < rStart) return;

    const scaleX = (ptSE.x - ptNW.x) / nx;
    const scaleY = (ptSE.y - ptNW.y) / ny;
    const ox = ptNW.x + 0.5 * scaleX;
    const oy = ptNW.y + 0.5 * scaleY;
    const isHolistic = state.confidence === "holistic" && tier1.nTracks > 1;

    visCtx.save();
    visCtx.lineCap = "round";
    visCtx.lineJoin = "round";

    for (let i = 0; i < checkedCids.length; i++) {
      const cid = checkedCids[i];
      const meta = tier1.contamMeta[cid];
      const qMcl = meta.tables.qMcl;
      const buf = isHolistic ? scratchTot[cid] : scratchVer[cid];
      if (!buf) continue;

      const segs = [];
      for (let r = rStart; r <= rEnd; r++) {
        const rowOff = r * nx;
        const nextRowOff = rowOff + nx;
        for (let c = cStart; c <= cEnd; c++) {
          const q00 = buf[rowOff + c];
          const q10 = buf[rowOff + c + 1];
          const q11 = buf[nextRowOff + c + 1];
          const q01 = buf[nextRowOff + c];

          const mask =
            (q00 >= qMcl ? 8 : 0) |
            (q10 >= qMcl ? 4 : 0) |
            (q11 >= qMcl ? 2 : 0) |
            (q01 >= qMcl ? 1 : 0);
          if (mask === 0 || mask === 15) continue;

          const edges = MS_EDGES[mask];
          for (let e = 0; e < edges.length; e += 2) {
            const pA = interpEdge(edges[e], c, r, q00, q10, q11, q01, qMcl);
            const pB = interpEdge(edges[e + 1], c, r, q00, q10, q11, q01, qMcl);
            segs.push(
              ox + pA[0] * scaleX,
              oy + pA[1] * scaleY,
              ox + pB[0] * scaleX,
              oy + pB[1] * scaleY
            );
          }
        }
      }

      if (!segs.length) continue;

      // Subtle white contrast halo
      visCtx.beginPath();
      for (let s = 0; s < segs.length; s += 4) {
        visCtx.moveTo(segs[s], segs[s + 1]);
        visCtx.lineTo(segs[s + 2], segs[s + 3]);
      }
      visCtx.strokeStyle = "rgba(255, 255, 255, 0.58)";
      visCtx.lineWidth = 2.6;
      visCtx.stroke();

      // Crisp MCL contour line
      visCtx.strokeStyle = meta.contourColor || meta.color;
      visCtx.lineWidth = 1.35;
      visCtx.stroke();
    }

    visCtx.restore();
  }

  function syncCanvasSize() {
    if (!map || !visCanvas || !visCtx) return;
    const size = map.getSize();
    cssW = Math.max(1, Math.round(size.x));
    cssH = Math.max(1, Math.round(size.y));
    dpr = Math.min((typeof window !== "undefined" ? window.devicePixelRatio : 1) || 1, MAX_DPR);

    const pixW = Math.max(1, Math.round(cssW * dpr));
    const pixH = Math.max(1, Math.round(cssH * dpr));
    if (visCanvas.width !== pixW || visCanvas.height !== pixH) {
      visCanvas.width = pixW;
      visCanvas.height = pixH;
    }
    visCanvas.style.width = `${cssW}px`;
    visCanvas.style.height = `${cssH}px`;

    const topLeft = map.containerPointToLayerPoint([0, 0]);
    if (typeof L !== "undefined" && L.DomUtil) {
      L.DomUtil.setTransform(visCanvas, topLeft, 1);
    }
    visCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  function renderViewportNow() {
    rafId = null;
    if (!map || !visCanvas || !visCtx) return;

    syncCanvasSize();
    visCtx.clearRect(0, 0, cssW, cssH);

    if (!state.visible || !tier1 || !offCanvas || state.contaminants.length === 0) {
      return;
    }

    if (compositeDirty) {
      recompositeOffscreen();
    }

    const ptNW = map.latLngToContainerPoint([tier1.latNW, tier1.lonNW]);
    const ptSE = map.latLngToContainerPoint([tier1.latSE, tier1.lonSE]);
    const drawW = ptSE.x - ptNW.x;
    const drawH = ptSE.y - ptNW.y;
    if (drawW <= 0 || drawH <= 0) return;

    visCtx.save();
    visCtx.imageSmoothingEnabled = true;
    visCtx.drawImage(offCanvas, ptNW.x, ptNW.y, drawW, drawH);
    visCtx.restore();

    drawContoursViewport(ptNW, ptSE);
  }

  function scheduleDraw() {
    if (!map || !visCanvas) return;
    if (rafId !== null) return;
    if (typeof requestAnimationFrame === "function") {
      rafId = requestAnimationFrame(renderViewportNow);
    } else {
      renderViewportNow();
    }
  }

  function scheduleContourRepaint() {
    clearTimeout(contourTimer);
    contourTimer = setTimeout(() => {
      contourTimer = null;
      scheduleDraw();
    }, CONTOUR_DEBOUNCE_MS);
  }

  function onZoomAnim(e) {
    if (!map || !visCanvas || typeof L === "undefined") return;
    isZooming = true;
    const scale = map.getZoomScale(e.zoom);
    const topLeftLatLng = map.containerPointToLatLng([0, 0]);
    const offset = map._latLngToNewLayerPoint(topLeftLatLng, e.zoom, e.center);
    L.DomUtil.setTransform(visCanvas, offset, scale);
  }

  function onZoomStart() {
    isZooming = true;
  }

  function onZoomEnd() {
    isZooming = false;
    scheduleDraw();
  }

  function onMoveStart() {
    isPanning = true;
  }

  function onMoveEnd() {
    isPanning = false;
    scheduleDraw();
  }

  function onResize() {
    scheduleDraw();
  }

  function createLeafletLayer() {
    if (typeof L === "undefined") {
      throw new Error("Leaflet (L) is not available.");
    }
    const PlumeLayer = L.Layer.extend({
      onAdd(targetMap) {
        map = targetMap;
        let flowPane = targetMap.getPane("flowPane");
        if (!flowPane) {
          flowPane = targetMap.createPane("flowPane");
          flowPane.style.zIndex = "395";
          flowPane.style.pointerEvents = "none";
        }
        visCanvas = L.DomUtil.create("canvas", "valley-plumes-canvas leaflet-zoom-animated");
        visCanvas.style.position = "absolute";
        visCanvas.style.top = "0";
        visCanvas.style.left = "0";
        visCanvas.style.pointerEvents = "none";
        flowPane.appendChild(visCanvas);
        visCtx = visCanvas.getContext("2d");

        targetMap.on("zoomanim", onZoomAnim);
        targetMap.on("zoomstart", onZoomStart);
        targetMap.on("zoomend", onZoomEnd);
        targetMap.on("movestart", onMoveStart);
        targetMap.on("moveend", onMoveEnd);
        targetMap.on("resize", onResize);

        scheduleDraw();
      },
      onRemove(targetMap) {
        if (rafId !== null && typeof cancelAnimationFrame === "function") {
          cancelAnimationFrame(rafId);
          rafId = null;
        }
        clearTimeout(contourTimer);
        contourTimer = null;

        targetMap.off("zoomanim", onZoomAnim);
        targetMap.off("zoomstart", onZoomStart);
        targetMap.off("zoomend", onZoomEnd);
        targetMap.off("movestart", onMoveStart);
        targetMap.off("moveend", onMoveEnd);
        targetMap.off("resize", onResize);

        if (visCanvas && visCanvas.parentNode) {
          visCanvas.parentNode.removeChild(visCanvas);
        }
        visCanvas = null;
        visCtx = null;
        map = null;
      },
    });
    return new PlumeLayer();
  }

  function latLngToGridPixel(lat, lon) {
    if (!tier1 || !Number.isFinite(Number(lat)) || !Number.isFinite(Number(lon))) {
      return null;
    }
    const [mx, my] = lonLatToMerc3857(lon, lat);
    const col = Math.floor((mx - tier1.xMin) / tier1.dx);
    const row = Math.floor((tier1.yMax - my) / tier1.dy);
    if (col < 0 || col >= tier1.nx || row < 0 || row >= tier1.ny) {
      return null;
    }
    const pix = row * tier1.nx + col;
    const kAct = tier1.activeMap[pix];
    return { row, col, pix, kAct, active: kAct >= 0 };
  }

  function ensureColumnCache() {
    if (!tier1) return null;
    const key = [
      state.contaminants.join(","),
      state.year,
      state.scenario,
      state.confidence,
      state.dewateringGpm,
      Array.from(tier2Map.keys()).sort().join(","),
    ].join("|");
    if (colCache && colCacheKey === key) return colCache;

    if (!colCache) colCache = new Map();
    const isHolistic = state.confidence === "holistic" && tier1.nTracks > 1;
    const checkedCids = state.contaminants
      .map((name) => CID_BY_NAME.get(name))
      .filter((cid) => cid !== undefined && cid < tier1.nContam);

    for (const cid of checkedCids) {
      let entry = colCache.get(cid);
      if (!entry) {
        entry = {
          ver: [new Uint8Array(tier1.nPix), new Uint8Array(tier1.nPix), new Uint8Array(tier1.nPix)],
          tot: [new Uint8Array(tier1.nPix), new Uint8Array(tier1.nPix), new Uint8Array(tier1.nPix)],
        };
        colCache.set(cid, entry);
      }
      for (let h = 0; h < 3; h++) {
        decodeContaminantPlane(cid, h, 0, entry.ver[h]);
        if (isHolistic) {
          decodeContaminantPlane(cid, h, 1, entry.tot[h]);
        }
      }
    }
    colCacheKey = key;
    return colCache;
  }

  // ---- Public API ----

  async function init() {
    if (initialized && tier1) {
      return { meta: getMeta(), summary };
    }
    if (initPromise) return initPromise;

    initError = null;
    const binUrl = resolveAssetUrl("data/valley_plumes_2026_init.bin", basePath);
    const sumUrl = resolveAssetUrl("data/valley_30yr_summary.json", basePath);

    initPromise = Promise.all([
      fetch(binUrl).then((resp) => {
        if (!resp.ok) throw new Error(`HTTP ${resp.status} for ${binUrl}`);
        return resp.arrayBuffer();
      }),
      fetch(sumUrl, { headers: { Accept: "application/json" } })
        .then((resp) => (resp.ok ? resp.json() : null))
        .catch(() => null),
    ])
      .then(([binBuf, sumJson]) => {
        tier1 = parseTier1Buffer(binBuf);
        summary = sumJson || null;
        ensureOffscreen(tier1.nx, tier1.ny);
        initialized = true;
        compositeDirty = true;
        colCacheKey = "";
        triggerNeededTier2Fetches();
        scheduleDraw();
        notify();
        return { meta: getMeta(), summary };
      })
      .catch((err) => {
        initError = err;
        initPromise = null;
        throw err;
      });

    return initPromise;
  }

  function attachToMap(leafletMap) {
    if (!leafletMap) return;
    if (map === leafletMap && leafletLayer) return;
    detachFromMap();
    leafletLayer = createLeafletLayer();
    leafletLayer.addTo(leafletMap);
  }

  function detachFromMap() {
    if (map && leafletLayer) {
      map.removeLayer(leafletLayer);
    }
    leafletLayer = null;
  }

  function setState(patch = {}) {
    if (!patch || typeof patch !== "object") return getState();

    let needsRecomposite = false;
    let needsDrawOnly = false;
    const wasScrubbing = state.scrubbing;

    if (patch.contaminants !== undefined) {
      const next = normalizeContaminantList(patch.contaminants);
      if (next.join(",") !== state.contaminants.join(",")) {
        state.contaminants = next;
        for (const name of next) touchTier2(name);
        enforceTier2MemoryCap();
        needsRecomposite = true;
      }
    }
    if (patch.year !== undefined) {
      const minHistYear = getMinHistYear();
      const rawYr = Number(patch.year);
      const yr = Math.max(minHistYear, Math.min(MAX_SIM_YEAR, Number.isFinite(rawYr) ? rawYr : 2026));
      if (yr !== state.year) {
        state.year = yr;
        needsRecomposite = true;
      }
    }
    if (patch.scenario !== undefined) {
      const sc = normalizeScenario(patch.scenario);
      if (sc !== state.scenario) {
        state.scenario = sc;
        needsRecomposite = true;
      }
    }
    if (patch.horizon !== undefined) {
      const h = normalizeHorizon(patch.horizon);
      if (h !== state.horizon) {
        state.horizon = h;
        needsRecomposite = true;
      }
    }
    if (patch.confidence !== undefined) {
      const cf = normalizeConfidence(patch.confidence);
      if (cf !== state.confidence) {
        state.confidence = cf;
        needsRecomposite = true;
      }
    }
    if (patch.dewateringGpm !== undefined) {
      const gpm = Number(patch.dewateringGpm) || 0;
      if (gpm !== state.dewateringGpm) {
        state.dewateringGpm = gpm;
        needsRecomposite = true;
      }
    }
    if (patch.visible !== undefined) {
      const vis = Boolean(patch.visible);
      if (vis !== state.visible) {
        state.visible = vis;
        needsDrawOnly = true;
      }
    }
    if (patch.scrubbing !== undefined) {
      state.scrubbing = Boolean(patch.scrubbing);
    }

    triggerNeededTier2Fetches();

    if (needsRecomposite) {
      compositeDirty = true;
      colCacheKey = "";
      if (activeDecodedTrack) activeDecodedTrack.fill(0);
      scheduleDraw();
    } else if (needsDrawOnly) {
      scheduleDraw();
    }

    if (wasScrubbing && !state.scrubbing) {
      scheduleContourRepaint();
    }

    notify();
    return getState();
  }

  function getState() {
    return {
      contaminants: state.contaminants.slice(),
      year: state.year,
      scenario: state.scenario,
      horizon: state.horizon,
      horizonId: HORIZON_DEFS[state.horizon]?.id || "L1",
      confidence: state.confidence,
      dewateringGpm: state.dewateringGpm,
      scrubbing: state.scrubbing,
      visible: state.visible,
      initialized,
      error: initError ? String(initError.message || initError) : null,
      loadingContaminants: Array.from(inflightMap.keys()),
      loadedTier2: Array.from(tier2Map.keys()),
    };
  }

  function subscribe(fn) {
    if (typeof fn !== "function") return () => {};
    listeners.add(fn);
    return () => listeners.delete(fn);
  }

  function sampleAtLatLng(lat, lon) {
    const loc = latLngToGridPixel(lat, lon);
    if (!loc || !loc.active) {
      return {
        active: false,
        row: loc ? loc.row : -1,
        col: loc ? loc.col : -1,
        l1BotmFt: null,
        horizon: HORIZON_DEFS[state.horizon]?.id || "L1",
        year: state.year,
        scenario: state.scenario,
        confidence: state.confidence,
        values: {},
        activeContaminants: [],
      };
    }

    if (compositeDirty) {
      recompositeOffscreen();
    }

    const l1BotmFt = tier1.l1BotmFtX2[loc.kAct] / 2.0;
    const isHolistic = state.confidence === "holistic" && tier1.nTracks > 1;
    const values = {};
    const activeContaminants = [];

    const needTrackLevel = isHolistic ? 2 : 1;
    for (const name of state.contaminants) {
      const cid = CID_BY_NAME.get(name);
      if (cid === undefined || cid >= tier1.nContam) continue;
      const meta = tier1.contamMeta[cid];
      const sc = ensureScratchFor(cid);
      if (activeDecodedTrack[cid] < needTrackLevel) {
        decodeContaminantPlane(cid, state.horizon, 0, sc.ver);
        if (isHolistic) decodeContaminantPlane(cid, state.horizon, 1, sc.tot);
        activeDecodedTrack[cid] = needTrackLevel;
      }

      const qVer = sc.ver[loc.pix];
      const qTot = isHolistic ? sc.tot[loc.pix] : qVer;
      const verified = meta.tables.qToConc[qVer];
      const total = meta.tables.qToConc[qTot];
      const displayValue = isHolistic ? total : verified;
      const mclMultiple = meta.cMcl > 0 ? displayValue / meta.cMcl : 0;
      const normAdv = meta.cAdv > 0 ? displayValue / meta.cAdv : 0;
      const isEstimatedOnly = isHolistic && qTot >= meta.tables.qDisp && qVer < meta.tables.qDisp;

      const rec = {
        cid,
        id: meta.id,
        label: meta.shortLabel,
        name: meta.name,
        unit: meta.unit,
        color: meta.color,
        qVerified: qVer,
        qTotal: qTot,
        verified,
        total,
        displayValue,
        mcl: meta.cMcl,
        adv: meta.cAdv,
        mclMultiple,
        normAdv,
        exceedsMcl: displayValue >= meta.cMcl,
        exceedsAdv: displayValue >= meta.cAdv,
        isEstimatedOnly,
      };
      values[meta.id] = rec;
      if (displayValue > 0) activeContaminants.push(rec);
    }

    activeContaminants.sort((a, b) => b.normAdv - a.normAdv);

    return {
      active: true,
      row: loc.row,
      col: loc.col,
      l1BotmFt,
      horizon: HORIZON_DEFS[state.horizon]?.id || "L1",
      year: state.year,
      scenario: state.scenario,
      confidence: state.confidence,
      values,
      activeContaminants,
    };
  }

  function sampleVerticalColumn(lat, lon) {
    const loc = latLngToGridPixel(lat, lon);
    if (!loc || !loc.active) {
      return {
        active: false,
        l1BotmFt: null,
        horizons: { L1: {}, L2: {}, L3: {} },
      };
    }

    const cache = ensureColumnCache();
    const l1BotmFt = tier1.l1BotmFtX2[loc.kAct] / 2.0;
    const isHolistic = state.confidence === "holistic" && tier1.nTracks > 1;
    const hNames = ["L1", "L2", "L3"];
    const horizons = { L1: {}, L2: {}, L3: {} };

    for (const name of state.contaminants) {
      const cid = CID_BY_NAME.get(name);
      if (cid === undefined || cid >= tier1.nContam) continue;
      const meta = tier1.contamMeta[cid];
      const entry = cache?.get(cid);
      if (!entry) continue;

      for (let h = 0; h < 3; h++) {
        const qVer = entry.ver[h][loc.pix];
        const qTot = isHolistic ? entry.tot[h][loc.pix] : qVer;
        const verified = meta.tables.qToConc[qVer];
        const total = meta.tables.qToConc[qTot];
        const conc = isHolistic ? total : verified;
        const isEstimatedOnly = isHolistic && qTot >= meta.tables.qDisp && qVer < meta.tables.qDisp;

        horizons[hNames[h]][meta.id] = {
          cid,
          id: meta.id,
          label: meta.shortLabel,
          unit: meta.unit,
          color: meta.color,
          q: isHolistic ? qTot : qVer,
          qVerified: qVer,
          qTotal: qTot,
          conc,
          verified,
          total,
          mcl: meta.cMcl,
          adv: meta.cAdv,
          mclMultiple: meta.cMcl > 0 ? conc / meta.cMcl : 0,
          normAdv: meta.cAdv > 0 ? conc / meta.cAdv : 0,
          exceedsMcl: conc >= meta.cMcl,
          exceedsAdv: conc >= meta.cAdv,
          isEstimatedOnly,
        };
      }
    }

    return {
      active: true,
      l1BotmFt,
      horizons,
    };
  }

  function getMemoryUsageBytes() {
    let total = 0;
    if (tier1) {
      total += tier1.byteLength;
      total += tier1.activeMap.byteLength;
      total += tier1.l1BotmFtX2.byteLength;
    }
    for (const t2 of tier2Map.values()) {
      total += t2.byteLength;
    }
    if (scratchVer) {
      for (const b of scratchVer) if (b) total += b.byteLength;
    }
    if (scratchTot) {
      for (const b of scratchTot) if (b) total += b.byteLength;
    }
    if (vph2CoarseLo) total += vph2CoarseLo.byteLength;
    if (vph2CoarseHi) total += vph2CoarseHi.byteLength;
    if (colCache) {
      for (const entry of colCache.values()) {
        for (const b of entry.ver) total += b.byteLength;
        for (const b of entry.tot) total += b.byteLength;
      }
    }
    if (offImageData) {
      total += offImageData.data.byteLength;
    }
    return total;
  }

  function getMeta() {
    if (!tier1) return { initialized: false, summary };
    return {
      initialized: true,
      version: tier1.version,
      flags: tier1.flags,
      nx: tier1.nx,
      ny: tier1.ny,
      nActive: tier1.nActive,
      nContam: tier1.nContam,
      nHorizons: tier1.nHorizons,
      nTracks: tier1.nTracks,
      xMin: tier1.xMin,
      yMin: tier1.yMin,
      xMax: tier1.xMax,
      yMax: tier1.yMax,
      dx: tier1.dx,
      dy: tier1.dy,
      bounds: [
        [tier1.latSE, tier1.lonNW],
        [tier1.latNW, tier1.lonSE],
      ],
      summary,
    };
  }

  function getContaminantDefs() {
    if (tier1 && tier1.contamMeta.length) {
      return tier1.contamMeta.map((m) => ({
        cid: m.cid,
        id: m.id,
        name: m.name,
        shortLabel: m.shortLabel,
        unit: m.unit,
        color: m.color,
        contourColor: m.contourColor,
        cMin: m.cMin,
        cMax: m.cMax,
        cAdv: m.cAdv,
        cMcl: m.cMcl,
        unitScale: m.unitScale,
        mclLabel: m.mclLabel,
      }));
    }
    return CONTAMINANT_DEFS.map((d) => ({
      cid: d.cid,
      id: d.id,
      name: d.name,
      shortLabel: d.shortLabel,
      unit: d.unit,
      color: d.color,
      contourColor: d.contourColor,
      cMin: d.defaultMin,
      cMax: d.defaultMax,
      cAdv: d.defaultAdv,
      cMcl: d.defaultMcl,
      unitScale: 1.0,
      mclLabel: d.mclLabel,
    }));
  }

  function abortPendingDownloads() {
    for (const { controller } of inflightMap.values()) {
      if (controller) controller.abort();
    }
    inflightMap.clear();
  }

  function destroy() {
    abortPendingDownloads();
    detachFromMap();
    listeners.clear();
    colCache = null;
    colCacheKey = "";
  }

  return {
    init,
    attachToMap,
    detachFromMap,
    setState,
    getState,
    subscribe,
    sampleAtLatLng,
    sampleVerticalColumn,
    getMemoryUsageBytes,
    getMeta,
    getContaminantDefs,
    loadTier2,
    abortPendingDownloads,
    destroy,
  };
}
