// Feature inspector panel & inline Tufte-style SVG sparklines

import {
  decodeUses,
  esc,
  fmtArea,
  fmtDateShort,
  fmtNum,
  fmtTimestamp,
  safeUrl,
  unpackWells3dRows,
} from "./shared.js";

export { esc, safeUrl, fmtNum, fmtArea, fmtDateShort, fmtTimestamp, decodeUses };

export const PARAM_LABELS = {
  ecoli: { label: "E. coli", unit: "CFU/100mL", ref: 126, refLabel: "WY rec criterion 126" },
  nitrate_n: { label: "Nitrate (as N)", unit: "mg/L as N", ref: 10, refLabel: "EPA MCL 10 mg/L" },
  orthophosphate: { label: "Orthophosphate (as P)", unit: "mg/L as P", ref: null, refLabel: "" },
  total_p: { label: "Total Phosphorus", unit: "mg/L", ref: null, refLabel: "" },
  ammonia: { label: "Ammonia (as N)", unit: "mg/L as N", ref: null, refLabel: "" },
  arsenic: { label: "Arsenic", unit: "µg/L", ref: 10, refLabel: "EPA MCL 10 µg/L" },
  fluoride: { label: "Fluoride", unit: "mg/L", ref: 4.0, refLabel: "EPA MCL 4.0 mg/L" },
  spec_cond: { label: "Specific Conductance", unit: "µS/cm", ref: null, refLabel: "" },
  do: { label: "Dissolved Oxygen", unit: "mg/L", ref: 8.0, refLabel: "Coldwater ≥ 8.0 mg/L" },
  ph: { label: "pH", unit: "s.u.", ref: null, refLabel: "" },
  temp_c: { label: "Water Temperature", unit: "°C", ref: 20, refLabel: "Coldwater max 20 °C" },
  chloride: { label: "Chloride", unit: "mg/L", ref: 250, refLabel: "EPA 2ndary 250 mg/L" },
  sulfate: { label: "Sulfate", unit: "mg/L", ref: 250, refLabel: "EPA 2ndary 250 mg/L" },
  turbidity: { label: "Turbidity", unit: "NTU/FNU", ref: null, refLabel: "" },
};

export const ALERT_LABELS = {
  ecoli_rec: "E. coli exceedance above 126 CFU/100mL recreation criterion",
  arsenic_mcl: "Arsenic above 10 µg/L EPA drinking water MCL",
  elevated_nitrate: "Elevated nitrate (> 2 mg/L as N)",
  nitrate_mcl: "Nitrate above 10 mg/L EPA drinking water MCL",
  fluoride_mcl: "Fluoride above 4.0 mg/L EPA MCL",
};

function kvRow(label, value, { full = false, num = false, mono = false, rawHtml = false, extraClass = "" } = {}) {
  const cls = [
    "kv-val",
    num ? "num" : "",
    mono ? "mono" : "",
  ]
    .filter(Boolean)
    .join(" ");
  const itemCls = [
    "kv-item",
    full ? "kv-full" : "",
    extraClass || "",
  ]
    .filter(Boolean)
    .join(" ");
  const content = rawHtml ? value : esc(value ?? "—");
  return `<div class="${itemCls}">
    <div class="kv-key">${esc(label)}</div>
    <div class="${cls}">${content || "—"}</div>
  </div>`;
}

/**
 * Render an inline Tufte-style SVG sparkline.
 * points: Array of [dateStr, numericValue]
 */
export function renderSparklineSvg(
  points,
  { unit = "", color = "#2c5d7c", invertY = false, refValue = null, refLabel = "" } = {}
) {
  const clean = (points || [])
    .map((pt) => {
      if (!Array.isArray(pt) || pt.length < 2) return null;
      const t = Date.parse(pt[0]);
      const v = Number(pt[1]);
      if (Number.isNaN(t) || Number.isNaN(v)) return null;
      return { date: String(pt[0]).slice(0, 10), t, v };
    })
    .filter(Boolean)
    .sort((a, b) => a.t - b.t);

  if (!clean.length) {
    return `<p class="micro-note">No time-series points recorded for this parameter.</p>`;
  }

  const W = 304;
  const H = 88;
  const padL = 4;
  const padR = 4;
  const padT = 10;
  const padB = 10;
  const innerW = W - padL - padR;
  const innerH = H - padT - padB;

  let minV = Math.min(...clean.map((p) => p.v));
  let maxV = Math.max(...clean.map((p) => p.v));
  if (refValue !== null && refValue !== undefined && Number.isFinite(refValue)) {
    // Include reference line only if within reasonable scale so small values aren't crushed
    if (refValue <= maxV * 2.5 && refValue >= minV * 0.25) {
      minV = Math.min(minV, refValue);
      maxV = Math.max(maxV, refValue);
    }
  }
  if (minV === maxV) {
    const pad = Math.abs(minV) > 0 ? Math.abs(minV) * 0.1 : 1;
    minV -= pad;
    maxV += pad;
  }

  const minT = clean[0].t;
  const maxT = clean[clean.length - 1].t;
  const spanT = Math.max(1, maxT - minT);

  const xOf = (t) =>
    clean.length === 1 ? padL + innerW / 2 : padL + ((t - minT) / spanT) * innerW;
  const yOf = (v) => {
    const frac = (v - minV) / (maxV - minV);
    return invertY ? padT + frac * innerH : padT + (1 - frac) * innerH;
  };

  const coords = clean.map((p) => [xOf(p.t), yOf(p.v)]);
  const pathD = coords
    .map(([x, y], i) => `${i === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`)
    .join(" ");

  let refSvg = "";
  if (
    refValue !== null &&
    refValue !== undefined &&
    refValue >= minV &&
    refValue <= maxV
  ) {
    const ry = yOf(refValue);
    refSvg = `
      <line x1="${padL}" y1="${ry.toFixed(1)}" x2="${W - padR}" y2="${ry.toFixed(1)}"
            stroke="#a84a28" stroke-width="1" stroke-dasharray="3 3" opacity="0.75" />
      <text x="${W - padR}" y="${Math.max(9, ry - 3).toFixed(1)}" text-anchor="end"
            fill="#a84a28" font-size="9.5" font-family="ui-sans-serif, system-ui, sans-serif">
        ${esc(refLabel || String(refValue))}
      </text>`;
  }

  const dotsSvg =
    clean.length <= 40
      ? coords
          .map(
            ([x, y], i) =>
              `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${
                i === coords.length - 1 ? 2.8 : 1.7
              }" fill="${color}" opacity="${i === coords.length - 1 ? 1 : 0.72}" />`
          )
          .join("")
      : `<circle cx="${coords[coords.length - 1][0].toFixed(1)}" cy="${coords[
          coords.length - 1
        ][1].toFixed(1)}" r="3" fill="${color}" />`;

  const latest = clean[clean.length - 1];
  const minActual = Math.min(...clean.map((p) => p.v));
  const maxActual = Math.max(...clean.map((p) => p.v));

  return `
    <svg class="sparkline-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="Time series sparkline">
      <line x1="${padL}" y1="${padT}" x2="${W - padR}" y2="${padT}" stroke="#d8d5cd" stroke-width="0.6" />
      <line x1="${padL}" y1="${H - padB}" x2="${W - padR}" y2="${H - padB}" stroke="#d8d5cd" stroke-width="0.6" />
      ${refSvg}
      ${
        clean.length > 1
          ? `<path d="${pathD}" fill="none" stroke="${color}" stroke-width="1.5" stroke-linejoin="round" stroke-linecap="round" />`
          : ""
      }
      ${dotsSvg}
    </svg>
    <div class="sparkline-meta num">
      <span>${esc(clean[0].date)} → ${esc(latest.date)} (n=${clean.length})</span>
      <span>Range ${fmtNum(minActual, 2)}–${fmtNum(maxActual, 2)} ${esc(unit)}</span>
    </div>
  `;
}

export function buildWellsElevationMap(wells3d) {
  const map = new Map();
  if (!wells3d) return map;
  if (wells3d instanceof Map) return wells3d;

  if (Array.isArray(wells3d.columns) && Array.isArray(wells3d.rows)) {
    for (const row of unpackWells3dRows(wells3d)) {
      if (!row.id) continue;
      map.set(String(row.id), row);
    }
    return map;
  }

  if (typeof wells3d === "object") {
    for (const [k, v] of Object.entries(wells3d)) {
      if (v && typeof v === "object") map.set(String(k), v);
    }
  }
  return map;
}

function unifiedProvenanceLabel(p) {
  const tier = String(p.source_tier || "");
  if (tier === "authoritative_1_24k_lms") {
    return "Authoritative 1:24,000 WSGS Digital Quad";
  }
  if (tier === "authoritative_1_62k_gri") {
    return "Authoritative 1:62,500 NPS GRI / USGS I-2031";
  }
  if (tier === "vectorized_1_24k_scan") {
    const quad = p.quad_id ? String(p.quad_id).trim() : "USGS 24k";
    const conf = p.unit_confidence ? String(p.unit_confidence).trim() : "";
    return `Vectorized from 1:24,000 USGS Scan (${quad}${conf ? ` · ${conf}` : ""})`;
  }
  if (tier === "authoritative_100k_500k_fallback") {
    return "WSGS 1:100k / 1:500k Fallback (Monochrome Quad)";
  }
  return p.scale ? `Seamless Geology (${String(p.scale).trim()})` : "Seamless Geology";
}

export function createInspector({
  rootEl,
  kindEl,
  titleEl,
  bodyEl,
  closeBtn,
  loadWqTimeseries,
  onClose,
  onOpenRecords = null,
  wellsElevationIndex = null,
  geologyUnitCatalog = null,
}) {
  let currentToken = 0;
  let wellsElevMap = buildWellsElevationMap(wellsElevationIndex);
  let unitCatalog = geologyUnitCatalog || null;

  function setWellsElevationIndex(wells3d) {
    wellsElevMap = buildWellsElevationMap(wells3d);
  }

  function setGeologyUnitCatalog(catalog) {
    unitCatalog = catalog || null;
  }

  function lookupCatalog(symbol, sourceTier) {
    if (!unitCatalog || !symbol) return null;
    if (sourceTier && unitCatalog[`${symbol}|${sourceTier}`]) {
      return unitCatalog[`${symbol}|${sourceTier}`];
    }
    return unitCatalog[symbol] || null;
  }

  function hide() {
    rootEl.classList.add("is-hidden");
    if (typeof onClose === "function") onClose();
  }

  function open(kindText, titleText, html) {
    kindEl.textContent = kindText;
    titleEl.textContent = titleText || "Selected feature";
    bodyEl.innerHTML = html;
    bodyEl.scrollTop = 0;
    rootEl.classList.remove("is-hidden");
  }

  closeBtn.addEventListener("click", hide);

  function showWqpStation(props, preferredParam = null) {
    const token = ++currentToken;
    const metrics = props.metrics || {};
    const metricKeys = Object.keys(metrics);
    const alertCode = props.primary_alert;
    const alertBanner = alertCode
      ? `<div class="insp-alert"><strong>Alert:</strong> ${esc(
          ALERT_LABELS[alertCode] || alertCode
        )}</div>`
      : "";

    const rowsHtml = metricKeys
      .sort((a, b) => {
        const order = ["ecoli", "nitrate_n", "orthophosphate", "total_p", "arsenic", "fluoride", "spec_cond", "do", "ph", "temp_c"];
        const ia = order.indexOf(a);
        const ib = order.indexOf(b);
        return (ia === -1 ? 99 : ia) - (ib === -1 ? 99 : ib);
      })
      .map((k) => {
        const m = metrics[k] || {};
        const meta = PARAM_LABELS[k] || { label: k, unit: m.unit || "" };
        const ndNote =
          m.non_detect_count > 0 ? ` <span class="micro-note">(${m.non_detect_count} ND)</span>` : "";
        return `<tr>
          <td>${esc(meta.label)}${ndNote}</td>
          <td class="num">${fmtNum(m.latest, 2)}</td>
          <td class="num">${fmtNum(m.median, 2)}</td>
          <td class="num">${fmtNum(m.max, 2)}</td>
          <td class="num">${m.n ?? "—"}</td>
          <td>${esc(m.unit || meta.unit || "")}</td>
        </tr>`;
      })
      .join("");

    const defaultSeriesParam =
      (preferredParam && metrics[preferredParam] ? preferredParam : null) ||
      (metricKeys.includes("ecoli")
        ? "ecoli"
        : metricKeys.includes("nitrate_n")
        ? "nitrate_n"
        : metricKeys[0] || "");

    const wqpLink =
      safeUrl(props.site_url || props.source_url) ||
      `https://www.waterqualitydata.us/#siteid=${encodeURIComponent(props.id || "")}`;

    const html = `
      ${alertBanner}
      <div class="insp-section">
        <div class="kv-grid">
          ${kvRow("Station ID", props.id, { mono: true, full: true })}
          ${kvRow("Organization", props.org, { full: true })}
          ${kvRow("Site type", props.site_type)}
          ${kvRow("Sub-area", fmtArea(props.area))}
          ${kvRow("Samples", props.sample_count != null ? Number(props.sample_count).toLocaleString("en-US") : "—", { num: true })}
          ${kvRow("Date range", props.date_min && props.date_max ? `${fmtDateShort(props.date_min)} – ${fmtDateShort(props.date_max)}` : "—", { num: true })}
        </div>
      </div>

      <div class="insp-section">
        <h3 class="insp-section-title">Measured Parameters</h3>
        ${
          rowsHtml
            ? `<table class="compact-table">
                <thead>
                  <tr>
                    <th>Parameter</th>
                    <th class="num">Latest</th>
                    <th class="num">Med</th>
                    <th class="num">Max</th>
                    <th class="num">n</th>
                    <th>Unit</th>
                  </tr>
                </thead>
                <tbody>${rowsHtml}</tbody>
              </table>`
            : `<p class="micro-note">No summarized parameter measurements on this station.</p>`
        }
      </div>

      <div class="insp-section" id="wqp-sparkline-section">
        <div class="sparkline-header">
          <h3 class="insp-section-title" style="margin:0;">Time Series</h3>
          ${
            metricKeys.length
              ? `<select id="wqp-series-select" class="select-compact" aria-label="Select parameter time series">
                  ${metricKeys
                    .map((k) => {
                      const lbl = (PARAM_LABELS[k] && PARAM_LABELS[k].label) || k;
                      return `<option value="${esc(k)}"${k === defaultSeriesParam ? " selected" : ""}>${esc(lbl)}</option>`;
                    })
                    .join("")}
                </select>`
              : ""
          }
        </div>
        <div id="wqp-sparkline-box" class="sparkline-box">
          <p class="micro-note">Loading time series…</p>
        </div>
        <p id="wqp-ref-note" class="insp-note"></p>
      </div>

      <div class="insp-section source-foot">
        Primary source: <a href="${esc(wqpLink)}" target="_blank" rel="noopener noreferrer">Water Quality Portal (${esc(props.id || "WQP")})</a>.
        Measured values reflect reported detections; ND denotes non-detect records.
      </div>
    `;

    open("Water Quality Station (WQP)", props.name || props.id, html);

    if (!metricKeys.length || typeof loadWqTimeseries !== "function") return;

    loadWqTimeseries()
      .then((tsData) => {
        if (token !== currentToken) return;
        const box = bodyEl.querySelector("#wqp-sparkline-box");
        const refEl = bodyEl.querySelector("#wqp-ref-note");
        const selectEl = bodyEl.querySelector("#wqp-series-select");
        if (!box) return;

        const stationSeries =
          (tsData && tsData.series && tsData.series[props.id]) ||
          (tsData && tsData[props.id]) ||
          {};
        const paramMetaMap = (tsData && tsData.parameters) || {};

        const renderParam = (paramKey) => {
          const pts = stationSeries[paramKey] || [];
          const localMeta = PARAM_LABELS[paramKey] || {};
          const fileMeta = paramMetaMap[paramKey] || {};
          const unit =
            (metrics[paramKey] && metrics[paramKey].unit) ||
            fileMeta.unit ||
            localMeta.unit ||
            "";
          box.innerHTML = renderSparklineSvg(pts, {
            unit,
            color: "#2c5d7c",
            refValue: localMeta.ref ?? null,
            refLabel: localMeta.refLabel || "",
          });
          refEl.textContent = fileMeta.reference_note || localMeta.refLabel || "";
        };

        renderParam(defaultSeriesParam);
        if (selectEl) {
          selectEl.addEventListener("change", () => renderParam(selectEl.value));
        }
      })
      .catch(() => {
        if (token !== currentToken) return;
        const box = bodyEl.querySelector("#wqp-sparkline-box");
        if (box) {
          box.innerHTML = `<p class="micro-note">Time-series archive unavailable for this station.</p>`;
        }
      });
  }

  function showUsgsGauge(site, sourceMeta = {}) {
    ++currentToken;
    const readings = site.readings ? Object.values(site.readings) : [];
    const order = ["00060", "00065", "00010", "00300", "00400", "00095", "63680"];
    readings.sort((a, b) => {
      const ia = order.indexOf(a.parameter_code);
      const ib = order.indexOf(b.parameter_code);
      return (ia === -1 ? 99 : ia) - (ib === -1 ? 99 : ib);
    });

    const rowsHtml = readings
      .map(
        (r) => `<tr>
          <td>${esc(r.label || r.parameter_code)}</td>
          <td class="num"><strong>${fmtNum(r.value, 2)}</strong></td>
          <td>${esc(r.unit || "")}</td>
          <td class="num">${esc(fmtTimestamp(r.time))}</td>
        </tr>`
      )
      .join("");

    const link = safeUrl(site.url) || `https://waterdata.usgs.gov/monitoring-location/${encodeURIComponent(site.site_id || "")}/`;
    const feedNote =
      sourceMeta.source === "live"
        ? `Live USGS OGC feed (fetched ${fmtTimestamp(sourceMeta.fetched_at)})`
        : `Cached snapshot (${fmtTimestamp(sourceMeta.fetched_at)})`;

    const html = `
      <div class="insp-section">
        <div class="kv-grid">
          ${kvRow("Monitoring ID", site.monitoring_location_id || site.site_id, { mono: true })}
          ${kvRow("Site type", site.site_type || "Stream")}
          ${kvRow("Feed status", feedNote, { full: true })}
        </div>
      </div>

      <div class="insp-section">
        <h3 class="insp-section-title">Latest Continuous Readings</h3>
        ${
          rowsHtml
            ? `<table class="compact-table">
                <thead>
                  <tr>
                    <th>Parameter</th>
                    <th class="num">Value</th>
                    <th>Unit</th>
                    <th class="num">Observed</th>
                  </tr>
                </thead>
                <tbody>${rowsHtml}</tbody>
              </table>`
            : `<p class="micro-note">No continuous telemetry values currently reported.</p>`
        }
      </div>

      <div class="insp-section source-foot">
        Primary source: <a href="${esc(link)}" target="_blank" rel="noopener noreferrer">USGS Water Data (${esc(site.site_id)})</a>.
        Continuous data are provisional until approved by USGS.
      </div>
    `;

    open("USGS Stream Gauge", site.name || site.monitoring_location_id, html);
  }

  function showImpairedStream(props) {
    ++currentToken;
    const causes = Array.isArray(props.causes)
      ? props.causes.join(", ")
      : props.causes || "See EPA ATTAINS report";
    const statusText = props.overall_status || (props.is_impaired ? "Impaired" : "Assessed");
    const sizeText =
      props.water_size != null
        ? `${fmtNum(props.water_size, 1)} ${props.water_size_unit || "miles"}`
        : "—";
    const link = safeUrl(props.source_url);

    const html = `
      ${
        props.on_303d || props.is_impaired
          ? `<div class="insp-alert"><strong>EPA 303(d) Listed:</strong> ${esc(statusText)} (${esc(
              props.reporting_cycle || "2024"
            )} cycle).</div>`
          : ""
      }
      <div class="insp-section">
        <div class="kv-grid">
          ${kvRow("Assessment Unit ID", props.au_id, { mono: true, full: true })}
          ${kvRow("Overall status", statusText)}
          ${kvRow("On 303(d) list", props.on_303d ? "Yes" : "No")}
          ${kvRow("Reporting cycle", props.reporting_cycle || "2024", { num: true })}
          ${kvRow("Reach length", sizeText, { num: true })}
          ${kvRow("Impairment causes", causes, { full: true })}
        </div>
      </div>
      <div class="insp-section source-foot">
        ${
          link
            ? `Primary source: <a href="${esc(link)}" target="_blank" rel="noopener noreferrer">EPA ATTAINS / How's My Waterway (${esc(props.au_id)})</a>.`
            : "Source: EPA ATTAINS / WYDEQ Integrated Report."
        }
      </div>
    `;

    open("EPA 303(d) Impaired Stream", props.name || props.au_id, html);
  }

  function showWell(props) {
    ++currentToken;
    const wellKey = props.wr_number || props.id || "";
    const elev = wellKey ? wellsElevMap.get(String(wellKey)) || null : null;
    const address = props.address || (elev ? elev.address : null) || "";

    const wbzTop =
      props.water_zone_top_ft ??
      props.wbz_top_ft ??
      props.water_bearing_top_ft ??
      (elev ? elev.water_zone_top_ft : null);
    const wbzBot =
      props.water_zone_bot_ft ??
      props.wbz_bottom_ft ??
      props.water_bearing_bottom_ft ??
      (elev ? elev.water_zone_bot_ft : null);
    const wbzText =
      wbzTop != null || wbzBot != null
        ? `${wbzTop != null ? fmtNum(wbzTop, 0) : "?"}–${wbzBot != null ? fmtNum(wbzBot, 0) : "?"} ft`
        : "Not reported";
    const pumpDepth = props.pump_depth_ft ?? (elev ? elev.pump_depth_ft : null);

    let mappedUnitText = "—";
    if (elev && elev.geol_symbol) {
      const cat = lookupCatalog(elev.geol_symbol, null);
      const unitName = elev.geol_name || (cat && cat.unit_name) || "";
      mappedUnitText = unitName ? `${elev.geol_symbol} · ${unitName}` : elev.geol_symbol;
    }

    const elevationSectionHtml = elev
      ? `
      <div class="insp-section">
        <h3 class="insp-section-title">Subsurface Elevation &amp; Geology</h3>
        <div class="kv-grid">
          ${kvRow("Ground Elevation (NAVD88 ft)", elev.ground_elev_ft != null ? `${fmtNum(elev.ground_elev_ft, 1)} ft` : "—", { num: true })}
          ${kvRow("Water Table Elevation (ft ASL)", elev.water_elev_ft != null ? `${fmtNum(elev.water_elev_ft, 1)} ft` : "—", { num: true })}
          ${kvRow("Bottom Elevation (ft ASL)", elev.bottom_elev_ft != null ? `${fmtNum(elev.bottom_elev_ft, 1)} ft` : "—", { num: true })}
          ${kvRow("Mapped Geology Unit", mappedUnitText, { full: true })}
        </div>
      </div>`
      : "";

    const html = `
      <div class="insp-section">
        <div class="kv-grid">
          ${address ? kvRow("Address", address, { full: true, extraClass: "kv-address" }) : ""}
          ${kvRow("WR Number", props.wr_number || props.id, { mono: true })}
          ${kvRow("Permit No.", props.permit_no, { mono: true, num: true })}
          ${kvRow("Status", props.status)}
          ${kvRow("Sub-area", fmtArea(props.area))}
          ${kvRow("Permitted Uses", `${decodeUses(props.uses)}${props.uses ? ` (${props.uses})` : ""}`, { full: true })}
        </div>
      </div>

      <div class="insp-section">
        <h3 class="insp-section-title">Well Completion &amp; Yield</h3>
        <div class="kv-grid">
          ${kvRow("Total depth", props.total_depth_ft != null ? `${fmtNum(props.total_depth_ft, 1)} ft` : "—", { num: true })}
          ${kvRow("Static water level", props.static_water_level_ft != null ? `${fmtNum(props.static_water_level_ft, 1)} ft` : "—", { num: true })}
          ${kvRow("Yield", props.yield_gpm != null ? `${fmtNum(props.yield_gpm, 1)} gpm` : "—", { num: true })}
          ${kvRow("Pump depth", pumpDepth != null ? `${fmtNum(pumpDepth, 1)} ft` : "—", { num: true })}
          ${kvRow("Water-bearing zone", wbzText, { num: true })}
          ${kvRow("Priority date", fmtDateShort(props.priority_date), { num: true })}
          ${kvRow("Records on file", [props.has_well_log ? "Well log" : null, props.has_chem_analysis ? "Chem analysis" : null].filter(Boolean).join(", ") || "Permit only")}
          ${kvRow("PLSS", props.plss, { mono: true, full: true })}
        </div>
      </div>

      ${elevationSectionHtml}

      <div class="insp-section source-foot">
        Source: ${esc(props.source || "WSGS / Wyoming State Engineer's Office (WSEO)")}.
        Applicant names are intentionally excluded from this dataset.
      </div>
    `;

    open("WSEO Permitted Well", `Permit ${props.wr_number || props.permit_no || props.id || ""}`.trim(), html);
  }

  function showGwLevel(siteId, site) {
    ++currentToken;
    const history = Array.isArray(site.history) ? site.history : [];
    const bareId = String(siteId || "").replace(/^USGS-/i, "");
    const usgsUrl = `https://waterdata.usgs.gov/monitoring-location/${encodeURIComponent(bareId)}/`;

    const html = `
      <div class="insp-section">
        <div class="kv-grid">
          ${kvRow("Site ID", siteId, { mono: true, full: true })}
          ${kvRow("Sub-area", fmtArea(site.area))}
          ${kvRow("Well depth", site.well_depth_ft != null ? `${fmtNum(site.well_depth_ft, 1)} ft` : "Not reported", { num: true })}
          ${kvRow("Latest depth to water", site.latest_ft != null ? `${fmtNum(site.latest_ft, 2)} ft bls` : "—", { num: true })}
          ${kvRow("Latest date", fmtDateShort(site.latest_date), { num: true })}
          ${kvRow("Range (min–max)", site.min_ft != null && site.max_ft != null ? `${fmtNum(site.min_ft, 2)} – ${fmtNum(site.max_ft, 2)} ft bls` : "—", { num: true })}
          ${kvRow("Measurements", site.n != null ? String(site.n) : String(history.length), { num: true })}
        </div>
      </div>

      <div class="insp-section">
        <h3 class="insp-section-title">Depth to Water History (ft below land surface)</h3>
        <div class="sparkline-box">
          ${renderSparklineSvg(history, {
            unit: "ft bls",
            color: "#4a6b53",
            invertY: true,
          })}
        </div>
        <p class="insp-note">Vertical axis is inverted so shallower water tables appear higher on the chart.</p>
      </div>

      <div class="insp-section source-foot">
        Primary source: <a href="${esc(usgsUrl)}" target="_blank" rel="noopener noreferrer">USGS Groundwater Levels (parameter 72019)</a>.
      </div>
    `;

    open("USGS Groundwater Level Well", site.name || siteId, html);
  }

  function showSpring(props) {
    ++currentToken;
    const html = `
      <div class="insp-section">
        <div class="kv-grid">
          ${kvRow("Kind", String(props.kind || "Spring").replaceAll("_", " "))}
          ${kvRow("WR Number", props.wr_number, { mono: true })}
          ${kvRow("Flow", props.flow_cfs_or_gpm != null ? fmtNum(props.flow_cfs_or_gpm, 3) : "—", { num: true })}
          ${kvRow("Priority date", fmtDateShort(props.priority_date), { num: true })}
          ${kvRow("Stream / source", props.stream_source, { full: true })}
          ${kvRow("Sub-area", fmtArea(props.area))}
        </div>
      </div>
      <div class="insp-section source-foot">
        Source: ${esc(props.source || "WSGS / WSEO Springs & GNIS")}.
      </div>
    `;

    open("Spring", props.name || props.wr_number || "Unnamed Spring", html);
  }

  function renderGeologyItem(item) {
    const p = item.props || {};
    const kind = item.layerType;

    if (kind === "fault") {
      const name = p.name || p.fault_name || p.fault_zone || "Mapped Fault";
      return `
        <div class="geol-unit-card">
          <div class="geol-layer-tag">Fault / Scarp</div>
          <div class="geol-unit-head">
            <span class="geol-chip" style="background:${esc(item.color || "#9e6b24")}"></span>
            <strong>${esc(name)}</strong>
          </div>
          <div class="kv-grid">
            ${p.fault_type || p.type ? kvRow("Type", p.fault_type || p.type) : ""}
            ${p.slip_sense ? kvRow("Slip sense", p.slip_sense) : ""}
            ${p.age || p.fault_age ? kvRow("Activity / Age", p.age || p.fault_age) : ""}
            ${p.slip_rate ? kvRow("Slip rate", p.slip_rate) : ""}
            ${p.fault_class || p.class ? kvRow("Class", String(p.fault_class || p.class).replaceAll("_", " ")) : ""}
            ${p.dip_dir || p.dip_direction ? kvRow("Dip direction", p.dip_dir || p.dip_direction) : ""}
            ${p.certainty || p.existence ? kvRow("Certainty", p.certainty || p.existence) : ""}
          </div>
          ${p.description ? `<p class="insp-note">${esc(p.description)}</p>` : ""}
          ${p.source ? `<p class="micro-note">Source: ${esc(p.source)}</p>` : ""}
        </div>`;
    }

    if (kind === "landslide") {
      const name = p.name || p.type || p.slide_type || p.movement || "Mapped Landslide";
      return `
        <div class="geol-unit-card">
          <div class="geol-layer-tag">Landslide Deposit</div>
          <div class="geol-unit-head">
            <span class="geol-chip" style="background:${esc(item.color || "#a84a28")}"></span>
            <strong>${esc(name)}</strong>
          </div>
          <div class="kv-grid">
            ${p.material ? kvRow("Material", p.material) : ""}
            ${p.movement || p.slide_type ? kvRow("Movement", p.movement || p.slide_type) : ""}
            ${p.confidence || p.certainty ? kvRow("Confidence", p.confidence || p.certainty) : ""}
            ${p.age ? kvRow("Age", p.age) : ""}
          </div>
          ${p.description ? `<p class="insp-note">${esc(p.description)}</p>` : ""}
          ${p.source ? `<p class="micro-note">Source: ${esc(p.source)}</p>` : ""}
        </div>`;
    }

    if (kind === "aquifer") {
      const name = p.hs_unit || p.name || p.unit_name || p.aquifer_name || p.hydro_unit || "Aquifer Hydrogeologic Unit";
      const sym = p.symbol || p.unit_code || p.code || "";
      const fmtRange = (lo, hi, unit = "") => {
        if (lo == null && hi == null) return "";
        const suffix = unit ? ` ${unit}` : "";
        if (lo != null && hi != null) return `${fmtNum(lo, 2)}–${fmtNum(hi, 2)}${suffix}`;
        return `${fmtNum(lo ?? hi, 2)}${suffix}`;
      };
      const flowText = p.well_flow || p.yield_gpm || p.flow_gpm || fmtRange(p.flow_low_gpm, p.flow_high_gpm, "gpm");
      const specCapText = p.specific_capacity || p.spec_cap || fmtRange(p.spec_cap_low, p.spec_cap_high, "gpm/ft");
      const transText = p.transmissivity || fmtRange(p.transmissivity_low, p.transmissivity_high, "ft²/day");
      const lithology = p.lithology || p.rock_type || [p.rocktype1, p.rocktype2].filter(Boolean).join("; ");
      return `
        <div class="geol-unit-card">
          <div class="geol-layer-tag">Aquifer Hydrogeologic Unit</div>
          <div class="geol-unit-head">
            <span class="geol-chip" style="background:${esc(item.color || p.color_hex || "#2c5d7c")}"></span>
            <strong>${sym ? `<span class="mono">${esc(sym)}</span> · ` : ""}${esc(name)}</strong>
          </div>
          <div class="kv-grid">
            ${p.unit_age ? kvRow("Geologic age", p.unit_age) : ""}
            ${p.well_count != null ? kvRow("Atlas wells", String(p.well_count), { num: true }) : ""}
            ${p.hydro_role || p.aquifer_type || p.class ? kvRow("Hydrogeologic role", p.hydro_role || p.aquifer_type || p.class, { full: true }) : ""}
            ${flowText ? kvRow("Typical well flow", flowText, { num: true }) : ""}
            ${specCapText ? kvRow("Specific capacity", specCapText, { num: true }) : ""}
            ${transText ? kvRow("Transmissivity", transText, { num: true }) : ""}
            ${lithology ? kvRow("Lithology", lithology, { full: true }) : ""}
          </div>
          ${p.description || p.notes ? `<p class="insp-note">${esc(p.description || p.notes)}</p>` : ""}
          ${p.source ? `<p class="micro-note">Source: ${esc(p.source)}</p>` : ""}
        </div>`;
    }

    if (kind === "unified") {
      const sym = p.symbol || p.unit_symbol || p.map_unit || "";
      const cat = lookupCatalog(sym, p.source_tier);
      const layerLabel = unifiedProvenanceLabel(p);
      const name = p.unit_name || (cat && cat.unit_name) || sym || "Geologic Unit";
      const age = p.unit_age || (cat && cat.unit_age) || "";
      const scale = p.scale || (cat && cat.scale) || "";
      const desc = p.unit_description || (cat && cat.unit_description) || p.description || "";
      const source = p.source || (cat && cat.source) || "";
      const isScan = p.source_tier === "vectorized_1_24k_scan";

      return `
        <div class="geol-unit-card">
          <div class="geol-layer-tag">${esc(layerLabel)}</div>
          <div class="geol-unit-head">
            <span class="geol-chip" style="background:${esc(item.color || p.color_hex || (cat && cat.color_hex) || "#9a8666")}"></span>
            <strong>${sym ? `<span class="mono">${esc(sym)}</span> · ` : ""}${esc(name)}</strong>
          </div>
          <div class="kv-grid">
            ${age ? kvRow("Geologic age", age) : ""}
            ${scale ? kvRow("Map scale", scale) : ""}
            ${p.quad_id ? kvRow("Quad / Sheet", p.quad_id, { mono: true }) : ""}
            ${isScan && p.unit_confidence ? kvRow("Match confidence", p.unit_confidence) : ""}
            ${isScan && p.cross_ref_100k ? kvRow("1:100k Surficial cross-ref", p.cross_ref_100k, { full: !p.cross_ref_500k }) : ""}
            ${isScan && p.cross_ref_500k ? kvRow("1:500k Bedrock cross-ref", p.cross_ref_500k, { full: !p.cross_ref_100k }) : ""}
          </div>
          ${desc ? `<p class="insp-note">${esc(desc)}</p>` : ""}
          ${source ? `<p class="micro-note">Source: ${esc(source)}</p>` : ""}
        </div>`;
    }

    // Detailed 1:24k/1:62.5k, Surficial 1:100k, or Bedrock 1:500k
    let layerLabel;
    if (kind === "detailed") {
      const scaleText = p.scale ? String(p.scale).trim() : "1:24,000";
      layerLabel = `${scaleText} Detailed Geology`;
    } else if (kind === "surficial") {
      layerLabel = "Surficial Geology (1:100k)";
    } else {
      layerLabel = "Bedrock Geology (1:500k)";
    }
    const sym = p.unit_symbol || p.symbol || p.map_unit || p.unit || p.label || "";
    const name = p.unit_name || p.name || p.formation || sym || "Geologic Unit";
    const age = p.unit_age || p.age || p.era || p.period || p.geologic_age || "";
    const rock = p.rock_type || p.lithology || p.geomaterial || p.material || "";
    const desc = p.unit_description || p.description || p.unit_desc || p.notes || "";

    return `
      <div class="geol-unit-card">
        <div class="geol-layer-tag">${esc(layerLabel)}</div>
        <div class="geol-unit-head">
          <span class="geol-chip" style="background:${esc(item.color || p.color_hex || "#9a8666")}"></span>
          <strong>${sym ? `<span class="mono">${esc(sym)}</span> · ` : ""}${esc(name)}</strong>
        </div>
        <div class="kv-grid">
          ${age ? kvRow("Geologic age", age) : ""}
          ${rock ? kvRow("Rock / material", rock) : ""}
          ${p.hydro_note ? kvRow("Hydrogeology", p.hydro_note, { full: true }) : ""}
        </div>
        ${desc ? `<p class="insp-note">${esc(desc)}</p>` : ""}
        ${p.source ? `<p class="micro-note">Source: ${esc(p.source)}</p>` : ""}
      </div>`;
  }

  function showGeologyStack(items, latlng = null) {
    ++currentToken;
    if (!items || !items.length) return;
    const primary = items[0];
    const p = primary.props || {};
    const title =
      p.unit_name ||
      p.hs_unit ||
      p.name ||
      p.fault_name ||
      p.unit_symbol ||
      p.symbol ||
      p.map_unit ||
      "Geologic Features";
    const detailedKind = p.scale
      ? `${String(p.scale).trim()} Detailed Geology`
      : "Detailed Geology (1:24k / 1:62.5k)";
    const kind =
      items.length > 1
        ? `Geology Stack (${items.length} layers)`
        : primary.layerType === "unified"
        ? unifiedProvenanceLabel(p)
        : primary.layerType === "detailed"
        ? detailedKind
        : primary.layerType === "surficial"
        ? "Surficial Geology (1:100k)"
        : primary.layerType === "bedrock"
        ? "Bedrock Geology (1:500k)"
        : primary.layerType === "aquifer"
        ? "Aquifer Hydrogeologic Unit"
        : primary.layerType === "fault"
        ? "Fault / Scarp"
        : "Landslide";

    const coordLine = latlng
      ? `<div class="micro-note num" style="margin-bottom:8px;">Location: ${latlng.lat.toFixed(5)}°N, ${Math.abs(latlng.lng).toFixed(5)}°W</div>`
      : "";

    const html = `
      ${coordLine}
      ${items.map(renderGeologyItem).join("")}
      <div class="insp-section source-foot" style="margin-top:10px;padding-top:10px;border-top:1px solid var(--border);">
        Sources: Seamless Multi-Tier Geology (WSGS 1:24k LMS, NPS GRI I-2031, USGS NGMDB 1:24k Scans, WSGS 1:100k Surficial &amp; 1:500k Bedrock), Aquifer &amp; Hazards services.
      </div>
    `;
    open(kind, title, html);
  }

  const VSRC_STYLE_ID = "neon-editorial-vsrc-inspector-styles";
  function ensureVerifiedSourceStyles() {
    if (typeof document === "undefined" || document.getElementById(VSRC_STYLE_ID)) return;
    const style = document.createElement("style");
    style.id = VSRC_STYLE_ID;
    style.textContent = `
      :where(.vsrc-badges) {
        display: flex;
        flex-wrap: wrap;
        gap: 6px;
        margin-bottom: 10px;
      }
      :where(.vsrc-badge) {
        display: inline-block;
        padding: 2px 7px;
        border-radius: 2px;
        font-size: 10.6px;
        font-weight: 600;
        letter-spacing: 0.02em;
        border: 1px solid var(--border);
        background: var(--paper);
        color: var(--ink-secondary);
      }
      :where(.vsrc-badge-cat) {
        background: var(--surface-subtle);
        color: var(--ink);
        border-color: var(--border-strong);
      }
      :where(.vsrc-badge-verified) {
        background: var(--river-soft);
        color: var(--river);
        border-color: rgba(44, 93, 124, 0.34);
      }
      :where(.vsrc-badge-estimated) {
        background: var(--amber-soft);
        color: var(--amber);
        border-color: rgba(158, 107, 36, 0.36);
      }
      :where(.vsrc-pill-open) {
        background: var(--terracotta-soft);
        color: var(--terracotta);
        border-color: rgba(168, 74, 40, 0.36);
      }
      :where(.vsrc-pill-resolved) {
        background: var(--moss-soft);
        color: var(--moss);
        border-color: rgba(74, 107, 83, 0.34);
      }
      :where(.vsrc-pill-active) {
        background: var(--river-soft);
        color: var(--river);
        border-color: rgba(44, 93, 124, 0.34);
      }
      :where(.vsrc-pill-muted) {
        background: var(--paper);
        color: var(--ink-muted);
        border-color: var(--border);
      }
      :where(.vsrc-req-box) {
        display: flex;
        flex-direction: column;
        gap: 6px;
        align-items: flex-start;
      }
      :where(.vsrc-req-link) {
        display: inline-block;
        text-decoration: none;
      }
    `;
    document.head.appendChild(style);
  }

  function formatSourceCategory(p) {
    const raw = String(p.source_type || p.category || p.source_category || p.program || "").trim();
    const key = raw.toLowerCase();
    const map = {
      lust_open: "WDEQ LUST (Open)",
      lust_resolved: "WDEQ LUST (Resolved)",
      lust: "WDEQ LUST Site",
      ust_facility: "WDEQ UST Facility",
      ust: "WDEQ UST Facility",
      vrp_site: "WDEQ VRP Site",
      vrp: "WDEQ VRP Site",
      wypdes_outfall: "WYPDES Discharge",
      wypdes: "WYPDES Discharge",
      pfas_afff_source: "PFAS / AFFF Source",
      pfas: "PFAS Source",
      golf_course: "Golf & Irrigated Turf",
      ecoli_advisory_wellfield: "Municipal Wellfield (RTCR)",
      wwtp: "Municipal WWTP",
      septic: "Unsewered Septic",
    };
    if (map[key]) return map[key];
    if (key.startsWith("uic")) {
      const sub = p.subtype ? String(p.subtype).toUpperCase() : raw.replace(/^uic_?/i, "").toUpperCase();
      return sub ? `WDEQ Class V UIC (${sub})` : "WDEQ Class V UIC";
    }
    return raw ? raw.replaceAll("_", " ").replace(/\b\w/g, (c) => c.toUpperCase()) : "Regulatory Source";
  }

  function formatContaminantsList(p) {
    const labelMap = {
      pfas: "PFAS (PFOA/PFOS)",
      nitrate: "Nitrate (NO₃-N)",
      ammonia: "Ammonia (NH₃)",
      benzene: "Benzene / Petroleum",
      ecoli: "E. coli",
      pesticides: "Pesticides / Turf",
      petroleum: "Petroleum Hydrocarbons",
    };
    const parts = [];
    if (Array.isArray(p.contaminants) && p.contaminants.length) {
      parts.push(
        p.contaminants
          .map((c) => labelMap[String(c).toLowerCase()] || String(c))
          .join(", ")
      );
    } else if (p.contaminant || p.substance || p.pollutant) {
      const raw = String(p.contaminant || p.substance || p.pollutant);
      parts.push(labelMap[raw.toLowerCase()] || raw);
    }
    if (p.contaminant_text && !parts.includes(p.contaminant_text)) {
      parts.push(String(p.contaminant_text));
    }
    return parts.join(" · ") || "—";
  }

  function formatModelSourceLabel(code) {
    const s = String(code || "").trim().toLowerCase();
    if (!s) return "";
    if (s === "gpu_pfas_3d") return "Calibrated 3D GPU PFAS Sub-Model (50 m)";
    if (s === "gpu_fish_creek_n") return "Calibrated 3D GPU Fish Creek N Sub-Model (50 m)";
    if (s === "gpu_south_park_n") return "Calibrated 3D GPU South Park N & NH₃ Sub-Model (50 m)";
    if (s === "gpu_jackson_benzene") return "Calibrated 3D GPU Downtown Benzene Sub-Model (25 m)";
    if (s === "valley_rwpt") return "112-Year Valley 3D RWPT Grid (1915–2026, 100 m)";
    return String(code);
  }

  function showVerifiedSource(props) {
    ++currentToken;
    ensureVerifiedSourceStyles();
    const p = props && typeof props === "object" ? props : {};

    const catLabel = formatSourceCategory(p);
    const trackRaw = String(p.track || p.confidence || p.tier || "").toLowerCase();
    const isEstimated =
      trackRaw === "estimated" ||
      trackRaw === "screening" ||
      trackRaw === "estimated_screening" ||
      trackRaw === "proxy" ||
      p.verified === false;
    const confidenceLabel = isEstimated ? "Estimated Screening" : "Verified Regulatory";
    const confidenceCls = isEstimated ? "vsrc-badge-estimated" : "vsrc-badge-verified";

    const rawStatus = String(p.status || p.site_status || p.closure_status || "").trim();
    const resolvedDate = p.date_resolved ? fmtDateShort(p.date_resolved) : "";
    const resolvedYr = p.resolved_year || p.closed_year || "";
    let statusDisplay = rawStatus || (resolvedYr ? `Resolved ${resolvedYr}` : "Recorded");
    if (/^resolved$/i.test(rawStatus) && resolvedYr) {
      statusDisplay = `Resolved ${resolvedYr}`;
    } else if (/^closed$/i.test(rawStatus) && resolvedYr) {
      statusDisplay = `Closed ${resolvedYr}`;
    } else if (/^open$/i.test(rawStatus)) {
      statusDisplay = "Active / Open";
    }

    let statusPillCls = "vsrc-pill-muted";
    if (/open|active.*lust|event|unremediated/i.test(rawStatus) || p.source_type === "lust_open") {
      statusPillCls = "vsrc-pill-open";
    } else if (/resolved|closed|remediated|nfa/i.test(rawStatus)) {
      statusPillCls = "vsrc-pill-resolved";
    } else if (/authorized|in effect|active|permitted/i.test(rawStatus)) {
      statusPillCls = "vsrc-pill-active";
    }

    const permitId = p.permit_no || p.vrp_number || p.alt_id || p.facility_id || p.permit_id || p.id || "—";
    const locationText = [
      p.address || p.location || "",
      p.city || "",
      p.area || p.subarea ? fmtArea(p.area || p.subarea) : "",
    ]
      .filter(Boolean)
      .join(" · ") || "Teton County, WY";

    const startYr = p.start_year ?? p.opened_year ?? p.year_start ?? null;
    const endYr = p.end_year ?? p.resolved_year ?? p.closed_year ?? p.year_end ?? null;
    let activeYearsText = "—";
    if (p.active_years) {
      activeYearsText = String(p.active_years);
    } else if (startYr != null && endYr != null) {
      activeYearsText = `${startYr} – ${endYr}`;
    } else if (startYr != null) {
      activeYearsText = /terminated|closed|resolved|expired/i.test(rawStatus)
        ? `${startYr} – Closed`
        : `${startYr} – Present`;
    } else if (endYr != null) {
      activeYearsText = `Through ${endYr}`;
    }

    const substanceText = formatContaminantsList(p);
    const agencyText = p.source_agency || p.agency || p.regulator || (isEstimated ? "WDEQ / Teton County Screening" : "WDEQ / EPA");
    const modeledText = formatModelSourceLabel(p.modeled_in || p.nitrate_modeled_in);

    const extraKv = [];
    if (p.receiving_water) extraKv.push(kvRow("Receiving water", p.receiving_water, { full: true }));
    if (p.permit_type) extraKv.push(kvRow("Permit type", p.permit_type));
    if (p.subtype) extraKv.push(kvRow("UIC subclass", p.subtype, { mono: true }));
    if (p.load_tier) extraKv.push(kvRow("Loading tier", String(p.load_tier).replace(/\b\w/g, (c) => c.toUpperCase())));
    if (p.n_wells_merged != null) extraKv.push(kvRow("Merged wells", String(p.n_wells_merged), { num: true }));
    if (p.n_outfalls != null) extraKv.push(kvRow("Outfalls", String(p.n_outfalls), { num: true }));
    if (p.open_usts != null || p.closed_usts != null) {
      extraKv.push(kvRow("Registered tanks", `${p.open_usts ?? 0} open · ${p.closed_usts ?? 0} closed`, { num: true }));
    }
    if (p.acres_irrigated != null) {
      extraKv.push(kvRow("Irrigated turf", `${fmtNum(p.acres_irrigated, 1)} acres`, { num: true }));
    }
    if (resolvedDate) extraKv.push(kvRow("Date resolved", resolvedDate, { num: true }));
    if (p.peak_conc || p.max_conc) extraKv.push(kvRow("Reported peak", String(p.peak_conc || p.max_conc), { num: true }));
    if (modeledText) extraKv.push(kvRow("Model integration", modeledText, { full: true }));

    const noteParts = [];
    if (p.notes) noteParts.push(String(p.notes));
    if (p.remediation || p.remediation_notes) noteParts.push(String(p.remediation || p.remediation_notes));
    if (p.description && !noteParts.length) noteParts.push(String(p.description));
    if (isEstimated && p.source_type === "ust_facility" && p.has_lust_record === false) {
      noteParts.push(
        "Registered tank facility with no confirmed WDEQ LUST release on file; included only when Estimated Screening layers are enabled."
      );
    }
    if (p.source_type === "lust_resolved" && !noteParts.length) {
      noteParts.push(
        `WDEQ Storage Tank Program lists this release as resolved${resolvedDate ? ` (${resolvedDate})` : resolvedYr ? ` (${resolvedYr})` : ""}. Historical transport is retained through closure.`
      );
    }

    const isWdeqApplicable =
      !isEstimated ||
      /wdeq|epa|ust|lust|uic|vrp|wypdes|pfas/i.test(`${agencyText} ${p.source_type || ""} ${permitId}`);
    const externalUrl = safeUrl(p.source_url || p.url || p.wdeq_url);

    const requestHtml = isWdeqApplicable
      ? `
      <div class="insp-section">
        <div class="vsrc-req-box">
          ${
            typeof onOpenRecords === "function"
              ? `<button type="button" class="btn-action btn-action-sm" id="btn-vsrc-request-file">Request Full WDEQ File →</button>`
              : `<a href="#wiki/records" class="btn-action btn-action-sm vsrc-req-link">Request Full WDEQ File →</a>`
          }
          <p class="micro-note" style="margin:0;">
            Cite <span class="mono">${esc(permitId)}</span> under the Wyoming Public Records Act (W.S. § 16-4-201) for full monitoring &amp; remediation logs.
          </p>
        </div>
      </div>`
      : "";

    const html = `
      <div class="vsrc-badges">
        <span class="vsrc-badge vsrc-badge-cat">${esc(catLabel)}</span>
        <span class="vsrc-badge ${esc(confidenceCls)}">${esc(confidenceLabel)}</span>
        <span class="vsrc-badge ${esc(statusPillCls)}">${esc(statusDisplay)}</span>
      </div>

      <div class="insp-section">
        <div class="kv-grid">
          ${kvRow("Permit / Facility ID", permitId, { mono: true, full: true })}
          ${kvRow("Address / Area", locationText, { full: true })}
          ${kvRow("Substance / Contaminant", substanceText, { full: true })}
          ${kvRow("Active Years", activeYearsText, { num: true })}
          ${kvRow("Agency / Registry", agencyText)}
          ${extraKv.join("")}
        </div>
      </div>

      ${
        noteParts.length
          ? `<div class="insp-section">
              <h3 class="insp-section-title">Notes &amp; Remediation Details</h3>
              ${noteParts.map((txt) => `<p class="insp-note">${esc(txt)}</p>`).join("")}
            </div>`
          : ""
      }

      ${requestHtml}

      <div class="insp-section source-foot">
        Source: ${esc(agencyText)}${p.coord_source ? ` (coordinates: ${esc(String(p.coord_source).replaceAll("_", " "))})` : ""}.${
          externalUrl
            ? ` <a href="${esc(externalUrl)}" target="_blank" rel="noopener noreferrer">Agency record ↗</a>`
            : ""
        }
      </div>
    `;

    const title = p.name || p.facility_name || p.site_name || p.label || String(permitId);
    open(catLabel, title, html);

    const reqBtn = bodyEl.querySelector("#btn-vsrc-request-file");
    if (reqBtn && typeof onOpenRecords === "function") {
      reqBtn.addEventListener("click", () => onOpenRecords(p));
    }
  }

  return {
    hide,
    setWellsElevationIndex,
    setGeologyUnitCatalog,
    showWqpStation,
    showUsgsGauge,
    showImpairedStream,
    showWell,
    showGwLevel,
    showSpring,
    showGeologyStack,
    showVerifiedSource,
  };
}
