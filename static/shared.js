// Shared utilities, URL resolution, formatting, area metadata, and well helpers
// Single source of truth for Jackson Hole Water & Geology (powjh-water-map).

export const WILSON_DATUM_FT = 6151.0;
export const METERS_PER_DEG_LAT = 111132.0;

const DEG_TO_RAD = Math.PI / 180;
const M_TO_FT = 3.280839895013123;

const COMPASS_16 = [
  "N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
  "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW",
];

const WELL_USE_DECODE = {
  DOM_GW: "Domestic",
  DOM: "Domestic",
  MON: "Monitoring",
  STK: "Stock",
  IRR_GW: "Irrigation",
  IRR: "Irrigation",
  MUN_GW: "Municipal",
  MUN: "Municipal",
  MIS: "Miscellaneous",
  IND_GW: "Industrial",
  COM_GW: "Commercial",
  TST: "Test well",
  DEW: "Dewatering",
  RES: "Reservoir",
  REC: "Recreation",
};

export const FOCUS_AREAS = {
  all: { label: "All Valley", center: [43.475, -110.82], zoom: 11 },
  wilson_fall_creek: { label: "Wilson & Fall Creek", center: [43.485, -110.875], zoom: 13 },
  fish_creek: { label: "Fish Creek", center: [43.525, -110.855], zoom: 13 },
  flat_creek: { label: "Flat Creek", center: [43.478, -110.765], zoom: 13 },
  hoback: { label: "Hoback", center: [43.325, -110.74], zoom: 12 },
  jackson: { label: "Jackson", center: [43.479, -110.762], zoom: 13 },
  grand_targhee: { label: "Grand Targhee / Alta", center: [43.788, -110.958], zoom: 12 },
  snake_river: { label: "Snake River Valley", center: [43.48, -110.81], zoom: 11 },
  snake_valley: { label: "Snake River Valley", center: [43.55, -110.78], zoom: 11 },
};

export const AREA_LABELS = {
  all: "All Watersheds",
  all_valley: "All Valley",
  wilson_fall_creek: "Wilson & Fall Creek",
  fish_creek: "Fish Creek",
  flat_creek: "Flat Creek",
  hoback: "Hoback",
  jackson: "Jackson",
  teton_county: "South Hwy 89 / County",
  grand_targhee: "Grand Targhee / Alta",
  snake_river: "Snake River Valley",
  snake_valley: "Snake River Valley",
  other_valley: "Other Jackson Hole",
};

// ---- Sub-path-safe URL & Fetch Helpers ----

export function appUrl(relPath) {
  const clean = String(relPath || "").replace(/^\/+/, "");
  return new URL(clean, import.meta.url).href
    .replaceAll("%7B", "{")
    .replaceAll("%7D", "}");
}

function resolveFetchUrl(urlOrRel) {
  const s = String(urlOrRel || "");
  if (/^(?:https?:\/\/|\/)/.test(s)) return s;
  return appUrl(s);
}

export async function fetchJson(urlOrRel) {
  const url = resolveFetchUrl(urlOrRel);
  const resp = await fetch(url, { headers: { Accept: "application/json" } });
  if (!resp.ok) {
    throw new Error(`HTTP ${resp.status} for ${url}`);
  }
  return resp.json();
}

export function createMemoLoader(urlOrRel) {
  let promise = null;
  return () => {
    if (!promise) {
      promise = fetchJson(urlOrRel).catch((err) => {
        promise = null;
        throw err;
      });
    }
    return promise;
  };
}

export function showToast(msg, durationMs = 3600) {
  const el = typeof document !== "undefined" ? document.getElementById("map-toast") : null;
  if (!el) return;
  el.textContent = msg;
  el.classList.remove("is-hidden");
  clearTimeout(el._timer);
  if (durationMs > 0) {
    el._timer = setTimeout(() => {
      el.classList.add("is-hidden");
    }, durationMs);
  }
}

// ---- Formatting & HTML Safety ----

export function esc(val) {
  if (val === null || val === undefined) return "";
  return String(val)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

export function safeUrl(url) {
  if (!url || typeof url !== "string") return "";
  try {
    const base = typeof window !== "undefined" ? window.location.origin : "http://localhost";
    const u = new URL(url, base);
    if (u.protocol === "http:" || u.protocol === "https:") return u.href;
  } catch {
    return "";
  }
  return "";
}

export function fmtNum(val, decimals = 1) {
  if (val === null || val === undefined || val === "" || Number.isNaN(Number(val))) {
    return "—";
  }
  const n = Number(val);
  if (Math.abs(n) >= 1000) {
    return n.toLocaleString("en-US", { maximumFractionDigits: decimals });
  }
  if (Number.isInteger(n) && decimals === 0) return String(n);
  if (Math.abs(n) > 0 && Math.abs(n) < 0.05) {
    return n.toFixed(3).replace(/0+$/, "").replace(/\.$/, "");
  }
  const fixed = n.toFixed(decimals);
  return fixed.replace(/\.0+$/, "").replace(/(\.\d*[1-9])0+$/, "$1");
}

export function fmtElev(val, digits = 0) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return "—";
  return `${Number(val).toLocaleString("en-US", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  })} ft`;
}

export function fmtSignedFt(delta) {
  if (delta === null || delta === undefined || Number.isNaN(Number(delta))) return "—";
  const n = Number(delta);
  const sign = n > 0 ? "+" : n < 0 ? "−" : "";
  return `${sign}${fmtNum(Math.abs(n), 1)} ft`;
}

export function fmtSignedM(val) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return "—";
  const n = Number(val);
  if (Math.abs(n) < 0.5) return "0 m";
  const sign = n > 0 ? "+" : "−";
  return `${sign}${fmtNum(Math.abs(n), 0)} m`;
}

export function fmtDateShort(iso) {
  if (!iso) return "—";
  const s = String(iso);
  if (s.length >= 10 && /^\d{4}-\d{2}-\d{2}/.test(s)) {
    return s.slice(0, 10);
  }
  return s;
}

export function fmtTimestamp(iso) {
  if (!iso) return "—";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return String(iso);
  return d.toLocaleString("en-US", {
    month: "short",
    day: "numeric",
    hour: "numeric",
    minute: "2-digit",
  });
}

export function decodeUses(raw) {
  if (!raw) return "—";
  const parts = String(raw)
    .split(/[;,/]+/)
    .map((s) => s.trim())
    .filter(Boolean);
  if (!parts.length) return "—";
  return parts
    .map((code) => WELL_USE_DECODE[code.toUpperCase()] || code)
    .join(", ");
}

export function azimuthToCompass(deg) {
  if (!Number.isFinite(Number(deg))) return "—";
  const norm = ((Number(deg) % 360) + 360) % 360;
  const idx = Math.round(norm / 22.5) % 16;
  return `${COMPASS_16[idx]} ${Math.round(norm)}°`;
}

export function formatDistFtMi(meters) {
  const m = Number(meters);
  if (!Number.isFinite(m) || m < 0) return "—";
  const ft = m * M_TO_FT;
  if (ft < 1000) return `${fmtNum(ft, 0)} ft`;
  return `${fmtNum(ft, 0)} ft (${fmtNum(ft / 5280, 2)} mi)`;
}

export function formatAquiferClass(cls) {
  if (!cls) return "Unknown";
  if (cls === "alluvial_unconfined") return "Alluvial unconfined";
  if (cls === "deep_or_confined") return "Deep / confined";
  if (cls === "upland_bedrock") return "Upland / bedrock";
  return String(cls).replace(/_/g, " ");
}

// ---- Geo & Color Helpers ----

export function metersPerDegLon(latDeg) {
  const rad = latDeg * DEG_TO_RAD;
  return 111412.84 * Math.cos(rad) - 93.5 * Math.cos(3 * rad);
}

export function metersPerDegLat(latDeg = 43.48) {
  const rad = latDeg * DEG_TO_RAD;
  return 111132.92 - 559.82 * Math.cos(2 * rad) + 1.175 * Math.cos(4 * rad);
}

export function hexToRgb(hex, fallback = [168, 74, 40]) {
  const clean = String(hex || "").replace(/^#/, "");
  const full =
    clean.length === 3
      ? clean[0] + clean[0] + clean[1] + clean[1] + clean[2] + clean[2]
      : clean;
  if (full.length !== 6) return fallback;
  const n = parseInt(full, 16);
  if (!Number.isFinite(n)) return fallback;
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

// ---- Canonical Area & Collection Helpers ----

export function fmtArea(key) {
  if (!key) return "—";
  return AREA_LABELS[key] || String(key).replaceAll("_", " ");
}

export function areaLabel(key, fallback = "Teton County") {
  if (!key) return fallback;
  if (AREA_LABELS[key]) return AREA_LABELS[key];
  return String(key)
    .replaceAll("_", " ")
    .replace(/\b\w/g, (c) => c.toUpperCase());
}

export function isFocusArea(key) {
  return Boolean(key && key !== "all" && Object.prototype.hasOwnProperty.call(FOCUS_AREAS, key));
}

export function labelFor(map, key) {
  if (!key) return "—";
  if (map && map[key]) return map[key];
  return String(key)
    .replaceAll("_", " ")
    .replace(/\b\w/g, (c) => c.toUpperCase());
}

export function countBy(items, fn) {
  const counts = new Map();
  const getter = typeof fn === "function" ? fn : (item) => item && item[fn];
  for (const item of items || []) {
    const val = getter(item);
    if (val === null || val === undefined || val === "") continue;
    counts.set(val, (counts.get(val) || 0) + 1);
  }
  return counts;
}

// ---- Shared Well Utilities ----

export function unpackWells3dRows(wells3d) {
  if (!wells3d || !Array.isArray(wells3d.columns) || !Array.isArray(wells3d.rows)) {
    return [];
  }
  const cols = wells3d.columns;
  const nCols = cols.length;
  const palette = Array.isArray(wells3d.geol_palette) ? wells3d.geol_palette : [];
  const rows = wells3d.rows;
  const out = new Array(rows.length);

  for (let r = 0; r < rows.length; r++) {
    const row = rows[r];
    const obj = {};
    for (let c = 0; c < nCols; c++) {
      obj[cols[c]] = c < row.length ? row[c] : null;
    }
    const gi = obj.geol_idx;
    const palEntry = gi != null && gi >= 0 && gi < palette.length ? palette[gi] : null;
    if (palEntry) {
      if (!obj.geol_symbol && palEntry.symbol) obj.geol_symbol = palEntry.symbol;
      if (!obj.geol_tier && palEntry.tier) obj.geol_tier = palEntry.tier;
      obj.geol_name = palEntry.name || null;
    } else {
      obj.geol_name = null;
    }
    if (!("address" in obj)) obj.address = null;
    out[r] = obj;
  }
  return out;
}

export function renderWellTooltipCard(well, opts = {}) {
  const w = well || {};
  const elev = opts.elev || null;
  const wrKey = w.wr_number || w.id || "";
  const address = opts.address || w.address || elev?.address || "";
  const primaryLabel =
    address ||
    w.plss ||
    (w.area && !opts.deltaWilson && !opts.includeOffset ? fmtArea(w.area) : "") ||
    wrKey ||
    opts.fallbackLabel ||
    "WSEO Permitted Well";
  const showId = Boolean(wrKey && wrKey !== primaryLabel);

  const useLabel = w.uses ? decodeUses(w.uses) : "";
  const prioYear =
    w.priority_date && String(w.priority_date).length >= 4
      ? String(w.priority_date).slice(0, 4)
      : "";
  const geolSym = w.geol_symbol || elev?.geol_symbol || null;
  const rockInMeta = Boolean(opts.deltaWilson || opts.includeOffset);

  const metaParts = [
    useLabel && useLabel !== "—" ? useLabel : null,
    !rockInMeta && w.status ? w.status : null,
    !rockInMeta && prioYear ? prioYear : null,
    rockInMeta && geolSym ? `Rock: ${geolSym}` : null,
    opts.includeOffset && w.offset_m != null ? `Offset: ${fmtSignedM(w.offset_m)}` : null,
  ].filter(Boolean);

  const groundElev = w.ground_elev_ft ?? elev?.ground_elev_ft ?? null;
  const waterElev = w.water_elev_ft ?? elev?.water_elev_ft ?? null;
  const bottomElev = w.bottom_elev_ft ?? elev?.bottom_elev_ft ?? null;

  const metricParts = [];
  if (w.total_depth_ft != null) {
    const botSuffix =
      opts.showBottomElev && bottomElev != null ? ` (${fmtNum(bottomElev, 0)} ft bot)` : "";
    metricParts.push(`<span class="wt-k">Depth:</span> ${fmtNum(w.total_depth_ft, 0)} ft${botSuffix}`);
  } else if (opts.showBottomElev && bottomElev != null) {
    metricParts.push(`<span class="wt-k">Bottom:</span> ${fmtNum(bottomElev, 0)} ft`);
  }
  if (w.static_water_level_ft != null) {
    metricParts.push(`<span class="wt-k">SWL:</span> ${fmtNum(w.static_water_level_ft, 1)} ft`);
  }
  if (w.yield_gpm != null) {
    metricParts.push(`<span class="wt-k">Yield:</span> ${fmtNum(w.yield_gpm, 1)} gpm`);
  }

  const pumpDepth =
    w.pump_depth_ft ??
    elev?.pump_depth_ft ??
    (w.pump_elev_ft != null && groundElev != null ? groundElev - w.pump_elev_ft : null);
  const zTop =
    w.water_zone_top_ft ??
    w.wbz_top_ft ??
    w.water_bearing_top_ft ??
    elev?.water_zone_top_ft ??
    (w.zone_top_elev_ft != null && groundElev != null ? groundElev - w.zone_top_elev_ft : null);
  const zBot =
    w.water_zone_bot_ft ??
    w.wbz_bottom_ft ??
    w.water_bearing_bottom_ft ??
    elev?.water_zone_bot_ft ??
    (w.zone_bot_elev_ft != null && groundElev != null ? groundElev - w.zone_bot_elev_ft : null);

  const extraParts = [];
  if (pumpDepth != null) {
    extraParts.push(`<span class="wt-k">Pump:</span> ${fmtNum(pumpDepth, 0)} ft`);
  }
  if (zTop != null || zBot != null) {
    extraParts.push(
      `<span class="wt-k">Zone:</span> ${zTop != null ? fmtNum(zTop, 0) : "?"}–${
        zBot != null ? fmtNum(zBot, 0) : "?"
      } ft`
    );
  }

  const elevParts = [];
  if (groundElev != null) {
    elevParts.push(`<span class="wt-k">Ground:</span> ${fmtNum(groundElev, 0)} ft`);
  }
  if (waterElev != null) {
    const wilsonSuffix = opts.deltaWilson
      ? ` (${fmtSignedFt(waterElev - WILSON_DATUM_FT)} vs Wilson)`
      : "";
    elevParts.push(`<span class="wt-k">Water:</span> ${fmtNum(waterElev, 0)} ft ASL${wilsonSuffix}`);
  }
  if (!rockInMeta && geolSym) {
    elevParts.push(`<span class="wt-k">Rock:</span> ${esc(geolSym)}`);
  }

  const impactHtml =
    opts.inPlumeDay != null && Number.isFinite(Number(opts.inPlumeDay))
      ? `<div class="wt-row wt-plume-alert" style="color:#a84a28;font-weight:600;">⚠ In simulated plume path (~${Math.max(
          1,
          Math.round(Number(opts.inPlumeDay))
        )}d)</div>`
      : "";

  return `<div class="wt-card">
    <div class="wt-head">
      <span class="wt-addr">${esc(primaryLabel)}</span>${
        showId ? `<span class="wt-id">${esc(wrKey)}</span>` : ""
      }
    </div>
    ${impactHtml}
    ${metaParts.length ? `<div class="wt-meta">${esc(metaParts.join(" · "))}</div>` : ""}
    ${metricParts.length ? `<div class="wt-row num">${metricParts.join(" · ")}</div>` : ""}
    ${extraParts.length ? `<div class="wt-row num">${extraParts.join(" · ")}</div>` : ""}
    ${elevParts.length ? `<div class="wt-elev num">${elevParts.join(" · ")}</div>` : ""}
  </div>`;
}

export function positionFloatingTip(tipEl, hostEl, clientX, clientY) {
  if (!tipEl || !hostEl) return;
  const rect = hostEl.getBoundingClientRect();
  const pad = 12;
  const margin = 8;
  const scrollL = hostEl.scrollLeft || 0;
  const scrollT = hostEl.scrollTop || 0;
  const hostW = hostEl.clientWidth || rect.width;
  const hostH = hostEl.clientHeight || rect.height;
  const relX = clientX - rect.left;
  const relY = clientY - rect.top;
  const tipW = tipEl.offsetWidth || 260;
  const tipH = tipEl.offsetHeight || 96;

  let left = relX + scrollL + pad;
  if (relX + pad + tipW > hostW - margin) {
    left = Math.max(scrollL + margin, relX + scrollL - tipW - pad);
  }
  let top = relY + scrollT - tipH - 10;
  if (relY - tipH - 10 < margin) {
    top = Math.min(scrollT + hostH - tipH - margin, relY + scrollT + pad);
  }
  tipEl.style.transform = `translate(${Math.round(left)}px, ${Math.round(Math.max(4, top))}px)`;
}
