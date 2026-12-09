// Shared Darcy + contaminant plume readout widget, wells summary table, and geology legend
// Reused by Map View (app.js) and Risk Simulations Lab (simulations.js).

import {
  azimuthToCompass,
  decodeUses,
  esc,
  fmtNum,
  formatDistFtMi,
} from "./shared.js";
import { formatStreamDischargeSummary } from "./flow_model.js";

const DEFAULT_IDLE_HTML =
  'Enable the plume simulator, pick a scenario, or click <strong>Drop on Map</strong> to model downgradient transport.';

/**
 * Create a throttled Tufte 6-metric Darcy + Plume readout with clickable intercepted wells.
 */
export function createFlowReadout(
  containerEl,
  { onWellClick = null, maxWells = 8, compact = false } = {}
) {
  let lastWells = [];
  let lastPaintMs = 0;

  if (containerEl) {
    containerEl.addEventListener("click", (e) => {
      const btn = e.target.closest(".flow-well-item");
      if (!btn) return;
      const idx = Number(btn.getAttribute("data-well-idx"));
      const well = lastWells[idx];
      if (well && typeof onWellClick === "function") {
        onWellClick(well);
      }
    });
  }

  function clear(message = null, { headerHtml = "", rawHtml = false } = {}) {
    lastWells = [];
    lastPaintMs = 0;
    if (!containerEl) return;
    const body =
      message == null
        ? DEFAULT_IDLE_HTML
        : rawHtml
        ? String(message)
        : esc(message);
    containerEl.innerHTML = `${headerHtml}<p class="micro-note">${body}</p>`;
  }

  function render({
    sim,
    frame,
    impacted,
    state,
    force = false,
    headerHtml = "",
    extraHtml = "",
    outOfDomainMessage = null,
  } = {}) {
    if (!containerEl) return;
    const st = state || {};

    if (!sim) {
      return;
    }

    if (!sim.valid) {
      lastWells = [];
      const outMsg =
        outOfDomainMessage ||
        "Selected point is outside the modeled valley aquifer domain. Click inside the alluvial valley floor or pick a scenario above.";
      containerEl.innerHTML = `${headerHtml}<div class="flow-out-banner">${esc(outMsg)}</div>`;
      return;
    }

    const nowMs = typeof performance !== "undefined" ? performance.now() : Date.now();
    if (!force && st.playing && nowMs - lastPaintMs < 100) {
      return;
    }
    lastPaintMs = nowMs;

    const src = sim.source || {};
    const stats = (frame && frame.stats) || {};
    const imp = impacted || { count: 0, earliestDay: null, wells: [] };
    const topWells = (imp.wells || []).slice(0, maxWells);
    lastWells = topWells;

    let breakthroughText = "Direct (0 d)";
    if (st.releaseLevel === "surface_4ft" && (src.vadoseFt || 0) > 4.0) {
      if (stats.medianBreakthroughDay != null) {
        breakthroughText = compact
          ? `${fmtNum(stats.medianBreakthroughDay, 1)} d`
          : `Day ${fmtNum(stats.medianBreakthroughDay, 1)}`;
      } else {
        const estDays = Math.max(0, (src.vadoseFt - 4.0) / Math.max(0.1, src.vVadFtDay || 1.5));
        breakthroughText = `In vadose (~${fmtNum(estDays, 0)} d)`;
      }
    }

    const streamSummary = formatStreamDischargeSummary(stats, src);
    const listClass = compact ? "flow-well-list" : "flow-well-list sim-well-list";
    const streamClass = compact ? "flow-metric-stream" : "sim-metric-stream";

    const wellsHtml = topWells.length
      ? `<div class="${listClass}" role="list">
          ${topWells
            .map((w, idx) => {
              const title = w.address || w.id || "Permitted well";
              const subId = w.address && w.id ? ` · ${w.id}` : "";
              const depthStr = w.total_depth_ft != null ? `${fmtNum(w.total_depth_ft, 0)} ft` : "depth —";
              const useStr = !compact && w.uses ? ` · ${decodeUses(w.uses)}` : "";
              const dayStr = compact
                ? `d ${fmtNum(w.firstArrivalDay, 0)}`
                : `Day ${fmtNum(w.firstArrivalDay, 0)}`;
              return `<button type="button" class="flow-well-item" data-well-idx="${idx}" role="listitem" title="Center map on well">
                <span class="flow-well-main">
                  <span class="flow-well-addr">${esc(title)}</span>
                  <span class="flow-well-meta num">${esc(depthStr)}${esc(subId)}${esc(useStr)}</span>
                </span>
                <span class="flow-well-day num">${esc(dayStr)}</span>
              </button>`;
            })
            .join("")}
        </div>`
      : `<p class="micro-note" style="margin-top:4px;">No domestic or municipal wells intercepted within ${fmtNum(st.timeDays, 0)} days.</p>`;

    const earliestText =
      imp.earliestDay != null
        ? compact
          ? `earliest d ${fmtNum(imp.earliestDay, 0)}`
          : `1st arrival Day ${fmtNum(imp.earliestDay, 0)}`
        : "none yet";

    containerEl.innerHTML = `
      ${headerHtml}
      <div class="flow-metrics-grid num">
        <div class="flow-metric">
          <span class="flow-metric-k">Local Darcy flow</span>
          <span class="flow-metric-v">${fmtNum(src.speedFtDay, 1)} ft/d · ${esc(azimuthToCompass(src.azimuthDeg))}</span>
        </div>
        <div class="flow-metric">
          <span class="flow-metric-k">Aquifer unit</span>
          <span class="flow-metric-v${compact ? " flow-metric-wrap" : ""}">${esc(src.classLabel || "Valley Alluvium")}</span>
        </div>
        <div class="flow-metric">
          <span class="flow-metric-k">Vadose / breakthrough</span>
          <span class="flow-metric-v">${fmtNum(src.vadoseFt, 1)} ft · ${esc(breakthroughText)}</span>
        </div>
        <div class="flow-metric">
          <span class="flow-metric-k">Center / leading edge</span>
          <span class="flow-metric-v">${esc(formatDistFtMi(stats.meanTravelM))} / ${esc(formatDistFtMi(stats.leadingEdgeM))}</span>
        </div>
        <div class="flow-metric">
          <span class="flow-metric-k">Remaining mass</span>
          <span class="flow-metric-v">${fmtNum((stats.meanMass ?? 0) * 100, 0)}%</span>
        </div>
        <div class="flow-metric ${streamClass}">
          <span class="flow-metric-k">Stream baseflow</span>
          <span class="flow-metric-v">${esc(streamSummary)}</span>
        </div>
      </div>
      ${extraHtml}
      <div class="flow-impact-block">
        <div class="flow-impact-head num">
          <span>Drinking-water wells hit: <strong>${imp.count}</strong></span>
          <span class="flow-impact-earliest">${esc(earliestText)}</span>
        </div>
        ${wellsHtml}
      </div>
    `;
  }

  return { render, clear };
}

export function renderWellsSummary(containerEl, summary) {
  if (!containerEl) return;
  if (!summary || !summary.by_area) {
    containerEl.innerHTML = `<p class="micro-note">Well summary unavailable.</p>`;
    return;
  }

  const order = ["wilson_fall_creek", "fish_creek", "flat_creek", "hoback", "other_valley"];
  const rows = order
    .filter((k) => summary.by_area[k])
    .map((k) => {
      const a = summary.by_area[k];
      return `<tr>
        <td>${esc(a.label || k)}</td>
        <td class="num">${a.count != null ? Number(a.count).toLocaleString("en-US") : "—"}</td>
        <td class="num">${a.median_depth_ft != null ? `${fmtNum(a.median_depth_ft, 0)} ft` : "—"}</td>
        <td class="num">${a.median_swl_ft != null ? `${fmtNum(a.median_swl_ft, 0)} ft` : "—"}</td>
      </tr>`;
    })
    .join("");

  containerEl.innerHTML = `
    <table class="compact-table">
      <thead>
        <tr>
          <th>Sub-area</th>
          <th class="num">Wells</th>
          <th class="num">Med Depth</th>
          <th class="num">Med SWL</th>
        </tr>
      </thead>
      <tbody>${rows}</tbody>
    </table>
    <p class="micro-note num" style="margin-top:6px;">
      Total permitted wells: ${Number(summary.total_wells || 0).toLocaleString("en-US")};
      springs: ${Number(summary.total_springs || 0).toLocaleString("en-US")};
      USGS GW wells: ${Number(summary.total_usgs_gw_sites || 0).toLocaleString("en-US")}.
      SWL = static water level below surface.
    </p>
  `;
}

export function renderGeologyLegend(containerEl, legend) {
  if (!containerEl) return;
  if (!legend || typeof legend !== "object") {
    containerEl.innerHTML = `<p class="micro-note">Geology legend unavailable.</p>`;
    return;
  }

  const detailedTop = (Array.isArray(legend.detailed) ? legend.detailed : []).slice(0, 14);
  const surficialTop = (Array.isArray(legend.surficial) ? legend.surficial : []).slice(0, 14);
  const bedrockTop = (Array.isArray(legend.bedrock) ? legend.bedrock : []).slice(0, 14);

  const renderItems = (items, codeKey, nameKey) =>
    items
      .map((u) => {
        const code = u[codeKey] || u.symbol || u.map_unit || u.hs_unit || "";
        const name = u[nameKey] || u.name || u.unit_name || "";
        const color = u.color_hex || u.color || "#b8aa88";
        return `<li class="legend-item">
          <span class="legend-swatch" style="background:${esc(color)}"></span>
          <span class="legend-code">${esc(code)}</span>
          <span class="legend-name">${esc(name)}</span>
        </li>`;
      })
      .join("");

  containerEl.innerHTML = `
    ${
      detailedTop.length
        ? `<div class="kv-key" style="margin-bottom:4px;font-weight:600;">Top 1:24k / 1:62.5k Detailed Units</div>
           <ul class="legend-list">${renderItems(detailedTop, "symbol", "unit_name")}</ul>`
        : ""
    }
    ${
      surficialTop.length
        ? `<div class="kv-key" style="margin:${detailedTop.length ? "8px 0 4px 0" : "0 0 4px 0"};font-weight:600;">Top 1:100k Surficial Units</div>
           <ul class="legend-list">${renderItems(surficialTop, "map_unit", "name")}</ul>`
        : ""
    }
    ${
      bedrockTop.length
        ? `<div class="kv-key" style="margin:8px 0 4px 0;font-weight:600;">Top 1:500k Bedrock Units</div>
           <ul class="legend-list">${renderItems(bedrockTop, "symbol", "unit_name")}</ul>`
        : ""
    }
    ${
      legend.wilson_fall_creek_summary
        ? `<div class="coverage-note"><strong>Wilson / Fall Creek:</strong> ${esc(legend.wilson_fall_creek_summary)}</div>`
        : ""
    }
    ${
      legend.coverage_note
        ? `<div class="coverage-note">${esc(legend.coverage_note)}</div>`
        : ""
    }
  `;
}
