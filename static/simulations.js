// Dedicated #simulations Risk Simulation Lab view (Tufte editorial style)
// Audits all 68 POWJH corpus risks across 11 premade contaminant transport simulations
// + 31 documented outside-model risks, reusing shared flowStore, map_layers, flow_overlay, and flow_controls.

import { appUrl, areaLabel, esc, fmtNum } from "./shared.js";
import { createFlowReadout } from "./flow_readout.js";
import { buildDrinkingWellIndex } from "./flow_model.js";
import { mountFlowTimeline } from "./flow_controls.js";
import { createMapFlowOverlay } from "./flow_overlay.js";
import {
  addImpairedStreamsLayer,
  addWqpMarkersLayer,
  createBasemapTileLayers,
  createHighlightMarker,
  createStandardPanes,
  wellDepthColor,
} from "./map_layers.js";
import { createGeologyTileLayer } from "./vector_tiles.js";
import { createModels3DView, normalizeModelStudyId } from "./models_3d.js";

const CONTAMINANT_OPTIONS = [
  { id: "nitrate", label: "Nitrate (NO₃-N)", short: "Nitrate" },
  { id: "ecoli", label: "E. coli / Pathogens", short: "E. coli" },
  { id: "phosphorus", label: "Phosphorus (PO₄)", short: "Phosphorus" },
  { id: "benzene", label: "Benzene / Fuel", short: "Benzene" },
  { id: "pfas", label: "PFAS (PFOA/PFOS)", short: "PFAS" },
];

const CONTAMINANT_SHORT = {
  nitrate: "Nitrate",
  ecoli: "E. coli",
  phosphorus: "Phosphorus",
  benzene: "Benzene",
  pfas: "PFAS",
};

function agreementMeta(val) {
  const k = String(val || "partial").toLowerCase();
  if (k === "matches") return { key: "matches", label: "Matches" };
  if (k === "differs") return { key: "differs", label: "Differs" };
  return { key: "partial", label: "Partial" };
}

function releaseDepthLabel(level, depthFt) {
  if (level === "water_table") return "Water Table";
  if (level === "deep_custom") return `${Math.round(Number(depthFt) || 20)} ft bgs`;
  return "Surface (4 ft)";
}

function haversineKm(lat1, lon1, lat2, lon2) {
  const R = 6371;
  const dLat = ((lat2 - lat1) * Math.PI) / 180;
  const dLon = ((lon2 - lon1) * Math.PI) / 180;
  const a =
    Math.sin(dLat / 2) ** 2 +
    Math.cos((lat1 * Math.PI) / 180) *
      Math.cos((lat2 * Math.PI) / 180) *
      Math.sin(dLon / 2) ** 2;
  return 2 * R * Math.asin(Math.sqrt(a));
}

function extractPermitOrDocket(scenario) {
  if (scenario.permit_or_docket) return String(scenario.permit_or_docket);
  const text = `${scenario.narrative || ""} ${scenario.published_validation?.published_benchmark || ""}`;
  const matches = text.match(/(?:Permit\s*#?[\w-]+|WY\d{5,8}|PRR\s*#?[\w-]+|AMD\d{4}-\d+)/gi);
  if (!matches || !matches.length) return "";
  return Array.from(new Set(matches)).slice(0, 2).join(" · ");
}

function computeScenarioSeverity(scenario, riskById) {
  if (scenario.severity) return String(scenario.severity).toLowerCase();
  const ids = Array.isArray(scenario.risk_ids) ? scenario.risk_ids : [];
  let hasHigh = false;
  let hasMed = false;
  for (const id of ids) {
    const r = riskById.get(id);
    if (!r) continue;
    if (r.severity === "high") hasHigh = true;
    else if (r.severity === "medium") hasMed = true;
  }
  if (hasHigh) return "high";
  if (hasMed) return "medium";
  return "high";
}

function summarizeCardExceedance(scenario, riskById) {
  if (Array.isArray(scenario.measured_evidence) && scenario.measured_evidence.length) {
    return scenario.measured_evidence[0];
  }
  const ids = Array.isArray(scenario.risk_ids) ? scenario.risk_ids : [];
  for (const id of ids) {
    const r = riskById.get(id);
    if (r && Array.isArray(r.evidence) && r.evidence.length) {
      return r.evidence[0];
    }
  }
  return scenario.narrative || "";
}

export function createSimulationsView(
  rootEl,
  {
    loadRiskSimulations,
    loadDocsSynthesis = null,
    loadWells3d,
    loadWqp,
    loadImpaired,
    loadCatalog,
    loadGpuFishCreek = null,
    loadGpuSouthPark = null,
    loadGpuJacksonBenzene = null,
    flowStore,
    ensureFlowField,
    onOpenOnMap,
    onOpenOnCrossSection,
    onModeHashChange = null,
  } = {}
) {
  const state = {
    outerRendered: false,
    activeMode: "lab", // "models" | "lab"
    activeModelId: "fish-creek",
    initialized: false,
    loading: false,
    initPromise: null,
    isActive: false,
    data: null,
    docsData: null,
    riskById: new Map(),
    wqpData: null,
    impairedData: null,
    wells3dData: null,
    wellIndex: null,
    flowField: null,
    filterArea: "all",
    filterContaminant: "all",
    activeScenarioId: null,
    activeVariantId: null, // null = primary scenario; string = secondary_variant.id
    simMap: null,
    basemapKey: "light",
    basemapLayers: [],
    geolLayer: null,
    geolVisible: true,
    impairedLayer: null,
    wqpLayer: null,
    wellsLayer: null,
    wellHighlight: null,
    flowOverlay: null,
    timelineCtrl: null,
    liveReadout: null,
    streamlinesPref: true,
    unsubscribeFlow: null,
    pendingSelect: null,
  };

  let outerEls = {};
  let models3DView = null;
  let els = {};

  function getScenarioById(id) {
    const list = state.data?.scenarios || [];
    return list.find((s) => s.id === id) || list[0] || null;
  }

  function getActiveConfig() {
    const sc = getScenarioById(state.activeScenarioId);
    if (!sc) return null;
    if (
      state.activeVariantId &&
      sc.secondary_variant &&
      sc.secondary_variant.id === state.activeVariantId
    ) {
      return {
        scenario: sc,
        variant: sc.secondary_variant,
        isVariant: true,
        id: sc.secondary_variant.id,
        label: sc.secondary_variant.label || sc.label,
        short_label: sc.secondary_variant.short_label || sc.short_label,
        lon: sc.secondary_variant.lon,
        lat: sc.secondary_variant.lat,
        default_contaminant: sc.secondary_variant.default_contaminant || sc.default_contaminant,
        default_release_level: sc.secondary_variant.default_release_level || sc.default_release_level,
        default_depth_ft: sc.secondary_variant.default_depth_ft ?? sc.default_depth_ft,
        default_days: sc.secondary_variant.default_days ?? sc.default_days ?? 365,
        narrative: sc.secondary_variant.narrative || sc.narrative,
        risk_ids: sc.secondary_variant.risk_ids || sc.risk_ids || [],
        risk_titles: sc.secondary_variant.risk_titles || sc.risk_titles || [],
        benchmark_metrics: sc.secondary_variant.benchmark_metrics || sc.benchmark_metrics || {},
      };
    }
    return {
      scenario: sc,
      variant: null,
      isVariant: false,
      id: sc.id,
      label: sc.label,
      short_label: sc.short_label || sc.label,
      lon: sc.lon,
      lat: sc.lat,
      default_contaminant: sc.default_contaminant || "nitrate",
      default_release_level: sc.default_release_level || "surface_4ft",
      default_depth_ft: sc.default_depth_ft ?? 4,
      default_days: sc.default_days ?? 365,
      narrative: sc.narrative || "",
      risk_ids: sc.risk_ids || [],
      risk_titles: sc.risk_titles || [],
      benchmark_metrics: sc.benchmark_metrics || {},
    };
  }

  function renderScorecardBanner() {
    const vs = state.data?.validation_summary || state.data?.audit_summary || {};
    const cal = vs.flow_field_calibration || {};
    const agr = vs.agreement_counts || {};
    const vel = cal.velocity_ft_day || {};
    const recs = Array.isArray(vs.recommended_calibrations) ? vs.recommended_calibrations : [];

    const totalRisks = vs.total_document_risks ?? 68;
    const simRisks = vs.simulated_risk_count ?? 37;
    const outRisks = vs.outside_model_risk_count ?? 31;
    const scenCount = vs.scenario_count ?? (state.data?.scenarios?.length || 11);

    const recsHtml = recs.length
      ? `<div class="sim-cal-block">
          <div class="sim-subhead">Recommended Calibration Improvements</div>
          <ul class="sim-evidence-list">
            ${recs.map((item) => `<li>${esc(typeof item === "string" ? item : item.note || item.title || JSON.stringify(item))}</li>`).join("")}
          </ul>
        </div>`
      : "";

    const velLine =
      vel.p50 != null
        ? `Modeled pore velocity percentiles: P25 ${fmtNum(vel.p25, 1)} · Median ${fmtNum(vel.p50, 1)} · P75 ${fmtNum(vel.p75, 1)} · P95 ${fmtNum(vel.p95, 1)} · Max ${fmtNum(vel.max, 0)} ft/day across ${Number(cal.active_cells || 0).toLocaleString("en-US")} active valley cells (${fmtNum(cal.active_pct, 1)}% of grid).`
        : "";

    return `
      <header class="sim-header">
        <p class="briefing-kicker">POWJH Contaminant Transport Lab</p>
        <h1 class="briefing-h1">POWJH Risk Simulations — Contaminant Transport</h1>
        <p class="briefing-lead">
          Screening-level 3D Darcy random-walk transport simulations calibrated to WSEO/USGS water levels, audited against all ${esc(totalRisks)} documented POWJH watershed risks and published Teton County hydrogeologic studies.
        </p>

        <div class="sim-scorecard num" role="list" aria-label="Validation scorecard">
          <div class="sim-score-cell" role="listitem">
            <div class="kpi-label">POWJH Corpus Audit</div>
            <div class="sim-score-val">${esc(totalRisks)} Risks Audited</div>
            <div class="sim-score-sub">${esc(scenCount)} premade simulations (${esc(simRisks)} risks) · ${esc(outRisks)} outside model</div>
          </div>
          <div class="sim-score-cell" role="listitem">
            <div class="kpi-label">USGS Head Calibration</div>
            <div class="sim-score-val">MAE ${fmtNum(cal.usgs_mae_ft, 2)} ft · MedAE ${fmtNum(cal.usgs_median_ae_ft, 2)} ft</div>
            <div class="sim-score-sub">${esc(cal.usgs_validation_sites ?? 163)} USGS sites · ${Number(cal.eligible_wells || 3623).toLocaleString("en-US")} valley wells</div>
          </div>
          <div class="sim-score-cell" role="listitem">
            <div class="kpi-label">Published Report Agreement</div>
            <div class="sim-score-val">
              <span class="sim-val-text is-matches">${esc(agr.matches ?? 0)} Matches</span>
              <span class="meta-sep">·</span>
              <span class="sim-val-text is-partial">${esc(agr.partial ?? 0)} Partial</span>
              <span class="meta-sep">·</span>
              <span class="sim-val-text is-differs">${esc(agr.differs ?? 0)} Differs</span>
            </div>
            <div class="sim-score-sub">Benchmarked against USGS, WDEQ, TCD &amp; Trihydro studies</div>
          </div>
          <div class="sim-score-cell" role="listitem">
            <div class="kpi-label">Valley Flow Velocity</div>
            <div class="sim-score-val">${fmtNum(vel.p50, 1)} ft/d median</div>
            <div class="sim-score-sub">P25–P75: ${fmtNum(vel.p25, 1)}–${fmtNum(vel.p75, 1)} ft/d · P95: ${fmtNum(vel.p95, 1)} ft/d</div>
          </div>
        </div>

        <details class="sim-cal-details">
          <summary>Calibration diagnostics, model scope &amp; caveats</summary>
          <div class="sim-cal-body">
            ${vs.model_caveats ? `<p class="sim-cal-text">${esc(vs.model_caveats)}</p>` : ""}
            ${velLine ? `<p class="sim-cal-text num">${esc(velLine)}</p>` : ""}
            ${recsHtml}
          </div>
        </details>
      </header>
    `;
  }

  function renderFilterBar() {
    const scenarios = state.data?.scenarios || [];
    const areaCounts = new Map();
    const contamCounts = new Map();
    for (const s of scenarios) {
      areaCounts.set(s.area, (areaCounts.get(s.area) || 0) + 1);
      const c = s.default_contaminant || "nitrate";
      contamCounts.set(c, (contamCounts.get(c) || 0) + 1);
    }

    const areaOptions = [
      `<option value="all">All Watersheds (${scenarios.length})</option>`,
      ...[...areaCounts.entries()].map(
        ([k, n]) => `<option value="${esc(k)}">${esc(areaLabel(k))} (${n})</option>`
      ),
    ].join("");

    const contamOptions = [
      `<option value="all">All Contaminants (${scenarios.length})</option>`,
      ...CONTAMINANT_OPTIONS.filter((c) => contamCounts.has(c.id)).map(
        (c) => `<option value="${esc(c.id)}">${esc(c.short)} (${contamCounts.get(c.id)})</option>`
      ),
    ].join("");

    return `
      <section class="sim-scenarios-section" aria-label="Premade POWJH transport scenarios">
        <div class="sim-filter-row">
          <div class="sim-filter-left">
            <h2 class="sim-section-h2">Premade Risk Scenarios</h2>
            <span id="sim-scenario-count" class="sim-filter-count num">Showing ${scenarios.length} of ${scenarios.length}</span>
          </div>
          <div class="sim-filter-controls">
            <label class="sr-only" for="sim-filter-area">Filter by watershed</label>
            <select id="sim-filter-area" class="select-compact">${areaOptions}</select>
            <label class="sr-only" for="sim-filter-contaminant">Filter by contaminant</label>
            <select id="sim-filter-contaminant" class="select-compact">${contamOptions}</select>
          </div>
        </div>
        <div id="sim-scenario-grid" class="sim-scenario-grid" role="list"></div>
      </section>
    `;
  }

  function renderScenarioCards() {
    if (!els.scenarioGrid || !state.data) return;
    const all = state.data.scenarios || [];
    const filtered = all.filter((s) => {
      if (state.filterArea !== "all" && s.area !== state.filterArea) return false;
      if (state.filterContaminant !== "all") {
        const alts = Array.isArray(s.alternate_contaminants) ? s.alternate_contaminants : [];
        if (s.default_contaminant !== state.filterContaminant && !alts.includes(state.filterContaminant)) {
          return false;
        }
      }
      return true;
    });

    if (els.scenarioCount) {
      els.scenarioCount.textContent = `Showing ${filtered.length} of ${all.length}`;
    }

    if (!filtered.length) {
      els.scenarioGrid.innerHTML = `<div class="empty-state"><p>No premade simulations match this filter.</p></div>`;
      return;
    }

    els.scenarioGrid.innerHTML = filtered
      .map((s) => {
        const active = s.id === state.activeScenarioId;
        const sev = computeScenarioSeverity(s, state.riskById);
        const agr = agreementMeta(s.published_validation?.agreement);
        const bm = s.benchmark_metrics || {};
        const contLabel = CONTAMINANT_SHORT[s.default_contaminant] || s.default_contaminant || "Nitrate";
        const depthLabel = releaseDepthLabel(s.default_release_level, s.default_depth_ft);
        const snippet = summarizeCardExceedance(s, state.riskById);
        const y5Stream = bm.y5_stream_capture_pct != null ? `${Math.round(bm.y5_stream_capture_pct)}% stream` : "0% stream";
        const y1Wells = bm.y1_wells ?? 0;
        const y5Wells = bm.y5_wells ?? 0;
        const wellsTxt = y1Wells === y5Wells ? `${y5Wells} wells` : `${y1Wells}→${y5Wells} wells`;

        return `
          <button
            type="button"
            class="sim-scenario-card sev-${esc(sev)}${active ? " is-active" : ""}"
            data-scenario-id="${esc(s.id)}"
            role="listitem"
            aria-pressed="${active ? "true" : "false"}"
          >
            <div class="sim-sc-top">
              <span class="sim-sc-area">${esc(areaLabel(s.area))}</span>
              <span class="sim-val-badge is-${esc(agr.key)}">${esc(agr.label)}</span>
            </div>
            <div class="sim-sc-title">${esc(s.short_label || s.label)}</div>
            <div class="sim-sc-spec num">${esc(contLabel)} · ${esc(depthLabel)} · v₀ ${fmtNum(bm.initial_speed_ft_day, 1)} ft/d</div>
            <p class="sim-sc-snippet">${esc(snippet)}</p>
            <div class="sim-sc-foot num">
              <span>${esc(y5Stream)}</span>
              <span class="meta-sep">·</span>
              <span>${esc(wellsTxt)}</span>
              <span class="meta-sep">·</span>
              <span>${
                (s.risk_ids || []).length
                  ? `${s.risk_ids.length} risk${s.risk_ids.length === 1 ? "" : "s"}`
                  : "WQMP / USGS"
              }</span>
            </div>
          </button>
        `;
      })
      .join("");
  }

  function renderLabSection() {
    return `
      <section class="sim-lab-section" aria-label="Interactive risk simulation workspace">
        <div class="sim-lab-grid">
          <!-- LEFT COLUMN: Embedded Shared Map & Controls -->
          <div class="sim-lab-left">
            <div class="sim-map-card">
              <div class="sim-lab-head">
                <div class="sim-lab-title-block">
                  <div id="sim-active-kicker" class="sim-lab-kicker"></div>
                  <h2 id="sim-active-title" class="sim-lab-title">Loading scenario…</h2>
                </div>
                <div class="sim-lab-actions">
                  <div id="sim-variant-wrap" class="segmented sim-variant-seg is-hidden" role="group" aria-label="Site variant"></div>
                  <button type="button" id="sim-btn-open-map" class="btn-action btn-action-sm">Open on Full Map</button>
                  <button type="button" id="sim-btn-open-cs" class="btn-action btn-action-sm">Slice on Cross-Section</button>
                </div>
              </div>

              <div class="sim-map-toolbar">
                <div class="segmented sim-basemap-seg" id="sim-basemap-group" role="group" aria-label="Simulation basemap">
                  <button type="button" class="segmented-btn is-active" data-bm="light">Light</button>
                  <button type="button" class="segmented-btn" data-bm="roads">Roads</button>
                  <button type="button" class="segmented-btn" data-bm="topo">Topo</button>
                  <button type="button" class="segmented-btn" data-bm="sat">Sat</button>
                </div>
                <div class="sim-map-toggles">
                  <label class="cs-check"><input type="checkbox" id="sim-toggle-streamlines" checked><span>Streamlines</span></label>
                  <label class="cs-check"><input type="checkbox" id="sim-toggle-geol" checked><span>Geology</span></label>
                </div>
              </div>

              <div class="sim-map-stage">
                <div id="sim-map" class="sim-map" aria-label="Risk simulation interactive map"></div>
              </div>

              <div class="sim-map-legend">
                <span class="sim-leg-item"><span class="sim-leg-dot is-plume"></span>Saturated plume</span>
                <span class="sim-leg-item"><span class="sim-leg-dot is-vadose"></span>Vadose percolation</span>
                <span class="sim-leg-item"><span class="sim-leg-ring is-stream"></span>Stream baseflow capture</span>
                <span class="sim-leg-item"><span class="sim-leg-ring is-well"></span>Hit drinking-water well</span>
                <span class="sim-leg-item"><span class="sim-leg-line is-impaired"></span>303(d) impaired stream</span>
              </div>
            </div>

            <div class="sim-controls-card">
              <div class="sim-ctrl-row">
                <div class="sim-ctrl-group">
                  <span class="sim-ctrl-label">Contaminant <span id="sim-alt-hint" class="sim-alt-hint"></span></span>
                  <div id="sim-contam-group" class="sim-contam-group" role="group" aria-label="Select contaminant"></div>
                </div>

                <div class="sim-ctrl-group">
                  <label class="sim-ctrl-label" for="sim-level-select">Release Level</label>
                  <div class="sim-release-inline">
                    <select id="sim-level-select" class="select-compact sim-level-select">
                      <option value="surface_4ft">Surface / Leachfield (4 ft)</option>
                      <option value="water_table">Water Table</option>
                      <option value="deep_custom">Deep Injection / Screen</option>
                    </select>
                    <div id="sim-depth-wrap" class="sim-depth-wrap is-hidden">
                      <input type="number" id="sim-depth-input" class="flow-depth-input num" min="4" max="500" step="1" value="20" aria-label="Release depth in feet below ground surface">
                      <span class="flow-depth-unit">ft</span>
                    </div>
                    <button type="button" id="sim-btn-depth-compare" class="btn-action btn-action-sm is-hidden"></button>
                  </div>
                </div>
              </div>

              <div class="sim-timeline-block">
                <div id="sim-timeline-slot" class="sim-timeline-slot"></div>
              </div>
            </div>
          </div>

          <!-- RIGHT COLUMN: Evidence, Live Transport & Validation Dossier -->
          <div class="sim-dossier">
            <div id="sim-evidence-card" class="sim-dossier-card"></div>
            <div id="sim-live-card" class="sim-dossier-card"></div>
            <div id="sim-validation-card" class="sim-dossier-card sim-validation-box"></div>
          </div>
        </div>
      </section>
    `;
  }

  function renderOutsideModelSection() {
    const groups = Array.isArray(state.data?.outside_model_risks)
      ? state.data.outside_model_risks
      : [];
    const totalOut = groups.reduce((acc, g) => acc + (g.risk_count ?? g.risks?.length ?? 0), 0);
    const totalAll = state.data?.validation_summary?.total_document_risks ?? 68;

    const groupsHtml = groups
      .map((g, idx) => {
        const risks = Array.isArray(g.risks) ? g.risks : [];
        const rowsHtml = risks
          .map((r) => {
            const sev = String(r.severity || "watch").toLowerCase();
            return `<tr>
              <td class="col-nowrap"><span class="sev-label sev-text-${esc(sev)}">${esc(sev.toUpperCase())}</span></td>
              <td class="mono col-nowrap">${esc(r.id || "")}</td>
              <td>${esc(r.title || "")}</td>
              <td class="col-nowrap">${esc(areaLabel(r.area))}</td>
              <td class="mono sim-out-doc">${esc(r.source_doc || "—")}</td>
            </tr>`;
          })
          .join("");

        return `
          <details class="sim-outside-group"${idx === 0 ? " open" : ""}>
            <summary class="sim-outside-summary">
              <span class="sim-outside-title">${esc(g.label || g.id)}</span>
              <span class="sim-outside-count num">${esc(g.risk_count ?? risks.length)} risk${(g.risk_count ?? risks.length) === 1 ? "" : "s"}</span>
            </summary>
            <div class="sim-outside-body">
              <p class="sim-outside-reason">${esc(g.reason || "")}</p>
              <div class="table-wrap">
                <table class="compact-table doc-table">
                  <thead>
                    <tr>
                      <th>Sev</th>
                      <th>ID</th>
                      <th>Documented POWJH Risk</th>
                      <th>Area</th>
                      <th>Source Document</th>
                    </tr>
                  </thead>
                  <tbody>${rowsHtml}</tbody>
                </table>
              </div>
            </div>
          </details>
        `;
      })
      .join("");

    return `
      <section class="sim-outside-section" aria-label="Documented risks outside the groundwater particle model">
        <div class="sim-outside-head">
          <h2 class="briefing-h2">Documented Risks Outside the Groundwater Particle Model</h2>
          <p class="briefing-p num">
            ${esc(totalOut)} of ${esc(totalAll)} POWJH corpus risks (${esc(groups.length)} categories) fall outside a localized steady-state valley groundwater plume model — including west-slope karst/headwaters, direct surface-water outfalls, climate/wildfire regimes, statutory rules, and monitoring deficits. For transient municipal wellbore stagnation, pumping-cone recovery, and EPA Ground Water Rule raw-tap mechanics, see the <a href="#ecoli">Town of Jackson Sep 2026 E. coli explainer</a>.
          </p>
        </div>
        <div class="sim-outside-stack">${groupsHtml}</div>
      </section>
    `;
  }

  function renderEvidenceCard() {
    if (!els.evidenceCard) return;
    const cfg = getActiveConfig();
    if (!cfg) return;
    const sc = cfg.scenario;
    const riskIds = Array.isArray(cfg.risk_ids) ? cfg.risk_ids : [];
    const riskTitles = Array.isArray(cfg.risk_titles) ? cfg.risk_titles : [];

    // Gather measured evidence from scenario directly AND enriched docs_synthesis risks
    const evidenceItems = [];
    const seenEv = new Set();
    const pushEv = (txt) => {
      const clean = String(txt || "").trim();
      if (!clean || seenEv.has(clean)) return;
      seenEv.add(clean);
      evidenceItems.push(clean);
    };

    if (Array.isArray(sc.measured_evidence)) {
      for (const ev of sc.measured_evidence) pushEv(ev);
    }

    const sourceDocs = [];
    const seenDocs = new Set();
    const pushDoc = (doc, ref) => {
      if (!doc) return;
      const label = ref ? `${doc} (${ref})` : doc;
      if (seenDocs.has(label)) return;
      seenDocs.add(label);
      sourceDocs.push(label);
    };
    if (sc.source_doc) pushDoc(sc.source_doc, sc.source_ref);

    for (const rid of riskIds) {
      const r = state.riskById.get(rid);
      if (!r) continue;
      if (Array.isArray(r.evidence)) {
        for (const ev of r.evidence) pushEv(ev);
      }
      if (r.source_doc) pushDoc(r.source_doc, r.source_ref);
    }

    const permitTxt = extractPermitOrDocket(sc);

    // Nearby WQP monitoring stations within 2.5 km
    const nearbyWqp = [];
    const wqpFeats = state.wqpData?.features || [];
    for (let i = 0; i < wqpFeats.length; i++) {
      const f = wqpFeats[i];
      const coords = f.geometry?.coordinates;
      if (!Array.isArray(coords) || coords.length < 2) continue;
      const distKm = haversineKm(cfg.lat, cfg.lon, coords[1], coords[0]);
      if (distKm <= 2.5) {
        nearbyWqp.push({ props: f.properties || {}, distKm, lat: coords[1], lon: coords[0] });
      }
    }
    nearbyWqp.sort((a, b) => {
      const aAlert = a.props.primary_alert ? 1 : 0;
      const bAlert = b.props.primary_alert ? 1 : 0;
      if (aAlert !== bAlert) return bAlert - aAlert;
      return a.distKm - b.distKm;
    });
    const topWqp = nearbyWqp.slice(0, 4);

    const linkedHtml = riskIds
      .map((rid, idx) => {
        const r = state.riskById.get(rid);
        const title = r?.title || riskTitles[idx] || rid;
        const sev = r?.severity ? String(r.severity).toLowerCase() : null;
        return `<li>
          <span class="mono sim-risk-id">${esc(rid)}</span>${
            sev ? ` <span class="sev-label sev-text-${esc(sev)}">${esc(sev.toUpperCase())}</span>` : ""
          } ${esc(title)}
        </li>`;
      })
      .join("");

    const wqpHtml = topWqp.length
      ? `<div class="sim-subblock">
          <div class="sim-subhead">Nearby WQP Monitoring Stations (&le;2.5 km)</div>
          <ul class="sim-wqp-list num">
            ${topWqp
              .map((w) => {
                const p = w.props;
                const distMi = w.distKm * 0.621371;
                const alert = p.primary_alert ? ` · <span class="status-flag">${esc(p.primary_alert)}</span>` : "";
                return `<li><strong>${esc(p.name || p.id || "WQP Station")}</strong> (${fmtNum(distMi, 2)} mi)${alert}</li>`;
              })
              .join("")}
          </ul>
        </div>`
      : "";

    els.evidenceCard.innerHTML = `
      <div class="sim-card-kicker">1. POWJH Documented Evidence</div>
      <p class="sim-narrative">${esc(cfg.narrative)}</p>
      ${sc.expected_behavior && !cfg.isVariant ? `<p class="sim-expected">${esc(sc.expected_behavior)}</p>` : ""}
      ${
        permitTxt
          ? `<div class="sim-meta-line"><span class="sim-meta-k">Permit / Docket:</span> <span class="mono">${esc(permitTxt)}</span></div>`
          : ""
      }
      ${
        evidenceItems.length
          ? `<div class="sim-subblock">
              <div class="sim-subhead">Measured Exceedances &amp; Field Observations</div>
              <ul class="sim-evidence-list num">
                ${evidenceItems.slice(0, 6).map((ev) => `<li>${esc(ev)}</li>`).join("")}
              </ul>
            </div>`
          : ""
      }
      ${
        linkedHtml
          ? `<div class="sim-subblock">
              <div class="sim-subhead">Linked POWJH Corpus Risks (${riskIds.length})</div>
              <ul class="sim-linked-risks">${linkedHtml}</ul>
            </div>`
          : ""
      }
      ${wqpHtml}
      ${
        sourceDocs.length
          ? `<div class="sim-meta-line sim-source-docs"><span class="sim-meta-k">Primary Sources:</span> <span class="mono">${esc(sourceDocs.slice(0, 4).join(" · "))}</span></div>`
          : ""
      }
    `;
  }

  const LIVE_CARD_HEADER = '<div class="sim-card-kicker">2. Live Modeled Transport &amp; Stream / Well Fate</div>';

  function renderLiveTransportCard(sim, frame, impacted, { force = false } = {}) {
    if (!state.liveReadout) return;
    if (!state.flowField) {
      state.liveReadout.clear("Loading Jackson Hole Darcy flow field & 3D well index…", {
        headerHtml: LIVE_CARD_HEADER,
      });
      return;
    }
    if (!sim) {
      state.liveReadout.clear("Select a scenario to run the 3D random-walk plume transport simulation.", {
        headerHtml: LIVE_CARD_HEADER,
      });
      return;
    }

    const cfg = getActiveConfig();
    const dc = cfg?.scenario?.deep_comparison;
    const bm = cfg?.scenario?.benchmark_metrics;
    const extraHtml =
      dc && bm && !cfg.isVariant
        ? `<div class="sim-deep-note num">
            <strong>Depth sensitivity:</strong>
            Default ${Math.round(cfg.scenario.default_depth_ft)} ft → ${Math.round(bm.y1_stream_capture_pct ?? 0)}% Y1 stream capture (${Math.round(bm.underflow_pct_y1 ?? 0)}% underflow)
            vs. Deep ${Math.round(dc.depth_ft)} ft → ${Math.round(dc.benchmark_metrics?.y1_stream_capture_pct ?? 0)}% capture (${Math.round(dc.benchmark_metrics?.underflow_pct_y1 ?? 0)}% underflow).
          </div>`
        : "";

    state.liveReadout.render({
      sim,
      frame,
      impacted,
      state: flowStore.getState(),
      force,
      headerHtml: LIVE_CARD_HEADER,
      extraHtml,
      outOfDomainMessage: "Release location falls outside the modeled valley alluvial aquifer domain.",
    });
  }

  function renderValidationCard() {
    if (!els.validationCard) return;
    const cfg = getActiveConfig();
    if (!cfg) return;
    const sc = cfg.scenario;
    const pv = sc.published_validation || {};
    const agr = agreementMeta(pv.agreement);
    const caveat = sc.caveat || state.data?.validation_summary?.model_caveats || "";

    els.validationCard.innerHTML = `
      <div class="sim-val-head">
        <span class="sim-card-kicker" style="margin:0;">3. Published-Report Validation</span>
        <span class="sim-val-badge is-${esc(agr.key)}">${esc(agr.label)}</span>
      </div>
      <div class="sim-val-compare">
        <div class="sim-val-col">
          <div class="sim-subhead">Published Benchmark</div>
          <p class="sim-val-text-body">${esc(pv.published_benchmark || "—")}</p>
        </div>
        <div class="sim-val-col">
          <div class="sim-subhead">Model Output</div>
          <p class="sim-val-text-body num">${esc(pv.model_output || "—")}</p>
        </div>
      </div>
      ${
        pv.discrepancy_note
          ? `<div class="sim-subblock">
              <div class="sim-subhead">Discrepancy &amp; Physics Note</div>
              <p class="sim-val-note">${esc(pv.discrepancy_note)}</p>
            </div>`
          : ""
      }
      ${
        pv.citation
          ? `<div class="sim-meta-line"><span class="sim-meta-k">Citation:</span> ${esc(pv.citation)}</div>`
          : ""
      }
      ${
        caveat
          ? `<p class="sim-val-caveat">${esc(caveat)}</p>`
          : ""
      }
    `;
  }

  function renderLabHeaderAndControls() {
    const cfg = getActiveConfig();
    if (!cfg) return;
    const sc = cfg.scenario;
    const st = flowStore.getState();

    if (els.activeKicker) {
      const permit = extractPermitOrDocket(sc);
      els.activeKicker.textContent = [areaLabel(sc.area), permit].filter(Boolean).join(" · ");
    }
    if (els.activeTitle) {
      els.activeTitle.textContent = cfg.label;
    }

    // Secondary variant toggle (e.g., Mogul / N. Cache vs 50 S. Millward)
    if (els.variantWrap) {
      if (sc.secondary_variant) {
        const sv = sc.secondary_variant;
        els.variantWrap.classList.remove("is-hidden");
        els.variantWrap.innerHTML = `
          <button type="button" class="segmented-btn${!cfg.isVariant ? " is-active" : ""}" data-variant="">${esc(sc.short_label || "Primary")}</button>
          <button type="button" class="segmented-btn${cfg.isVariant ? " is-active" : ""}" data-variant="${esc(sv.id)}">${esc(sv.short_label || sv.label)}</button>
        `;
      } else {
        els.variantWrap.classList.add("is-hidden");
        els.variantWrap.innerHTML = "";
      }
    }

    // Contaminant buttons highlighting alternate_contaminants
    const alts = new Set(Array.isArray(sc.alternate_contaminants) ? sc.alternate_contaminants : []);
    const defC = cfg.default_contaminant;
    if (els.altHint) {
      const altNames = [...alts].map((k) => CONTAMINANT_SHORT[k] || k);
      els.altHint.textContent = altNames.length ? `(also relevant: ${altNames.join(", ")})` : "";
    }
    if (els.contamGroup) {
      els.contamGroup.innerHTML = CONTAMINANT_OPTIONS.map((c) => {
        const active = st.contaminantId === c.id;
        const isRecommended = c.id === defC || alts.has(c.id);
        return `<button
          type="button"
          class="sim-contam-btn${active ? " is-active" : ""}${isRecommended ? " is-recommended" : ""}"
          data-contaminant="${esc(c.id)}"
          aria-pressed="${active ? "true" : "false"}"
        >${esc(c.short)}</button>`;
      }).join("");
    }

    if (els.levelSelect) {
      els.levelSelect.value = st.releaseLevel || "surface_4ft";
    }
    if (els.depthWrap) {
      els.depthWrap.classList.toggle("is-hidden", st.releaseLevel !== "deep_custom");
    }
    if (els.depthInput && document.activeElement !== els.depthInput) {
      els.depthInput.value = String(Math.round(Number(st.customDepthFt) || 20));
    }

    // 1-click depth comparison button (e.g., Wilson 4 ft vs 60 ft deep)
    if (els.btnDepthCompare) {
      const dc = sc.deep_comparison;
      if (dc && !cfg.isVariant) {
        const isAtDeep =
          st.releaseLevel === "deep_custom" &&
          Math.abs(Number(st.customDepthFt) - Number(dc.depth_ft)) <= 2;
        els.btnDepthCompare.classList.remove("is-hidden");
        els.btnDepthCompare.textContent = isAtDeep
          ? `Restore ${Math.round(sc.default_depth_ft)} ft`
          : `Test ${Math.round(dc.depth_ft)} ft Deep`;
        els.btnDepthCompare.classList.toggle("is-active", isAtDeep);
      } else {
        els.btnDepthCompare.classList.add("is-hidden");
      }
    }

    if (els.toggleStreamlines) {
      els.toggleStreamlines.checked = Boolean(st.streamlinesEnabled);
    }
    if (els.toggleGeol) {
      els.toggleGeol.checked = Boolean(state.geolVisible);
    }
  }

  function setSimBasemap(key) {
    state.basemapKey = key;
    if (els.basemapGroup) {
      els.basemapGroup.querySelectorAll("button[data-bm]").forEach((b) => {
        b.classList.toggle("is-active", b.getAttribute("data-bm") === key);
      });
    }
    const map = state.simMap;
    if (!map || typeof window.L === "undefined") return;
    for (const lyr of state.basemapLayers) {
      map.removeLayer(lyr);
    }
    state.basemapLayers = createBasemapTileLayers(window.L, key).map((l) => l.addTo(map));
  }

  function clearWellHighlight() {
    if (state.wellHighlight && state.simMap) {
      state.simMap.removeLayer(state.wellHighlight);
      state.wellHighlight = null;
    }
  }

  function focusWellOnSimMap(well) {
    if (!well || !state.simMap || typeof window.L === "undefined") return;
    clearWellHighlight();
    state.simMap.flyTo([well.lat, well.lon], 15, { duration: 0.55 });
    state.wellHighlight = createHighlightMarker(window.L, state.simMap, [well.lat, well.lon], 9);
  }

  function initSimMap() {
    if (!els.simMapEl || typeof window.L === "undefined" || state.simMap) return;
    const L = window.L;
    const map = L.map(els.simMapEl, {
      center: [43.4998, -110.8755],
      zoom: 13,
      minZoom: 10,
      maxZoom: 18,
      preferCanvas: true,
      zoomControl: true,
    });

    state.simMap = map;
    createStandardPanes(map);
    setSimBasemap(state.basemapKey);

    // Seamless MVT geology layer
    state.geolLayer = createGeologyTileLayer({
      tileUrl: appUrl("tiles/geology/{z}/{x}/{y}.pbf"),
      opacity: 0.42,
      maxNativeZoom: 15,
      maxZoom: 18,
      minZoom: 9,
      pane: "geolRasterPane",
      zIndex: 3,
    });
    if (state.geolVisible) {
      state.geolLayer.addTo(map);
    }

    const streamsRenderer = L.canvas({ pane: "streamsPane", padding: 0.4 });
    const wellsRenderer = L.canvas({ pane: "wellsPane", padding: 0.5 });
    const wqpRenderer = L.canvas({ pane: "wqpPane", padding: 0.5 });

    state.impairedLayer = L.layerGroup().addTo(map);
    state.wellsLayer = L.layerGroup().addTo(map);
    state.wqpLayer = L.layerGroup().addTo(map);

    // Populate catalog, impaired streams, WQP, and drinking wells asynchronously
    if (typeof loadCatalog === "function") {
      loadCatalog()
        .then((cat) => {
          if (cat && state.geolLayer) state.geolLayer.setCatalog(cat);
        })
        .catch(() => null);
    }

    if (typeof loadImpaired === "function") {
      loadImpaired()
        .then((geojson) => {
          state.impairedData = geojson;
          if (!state.simMap || !geojson?.features?.length) return;
          addImpairedStreamsLayer(L, state.impairedLayer, geojson, {
            pane: "streamsPane",
            renderer: streamsRenderer,
            impairedWeight: 3.0,
            normalWeight: 1.8,
            impairedOpacity: 0.88,
            normalOpacity: 0.62,
          });
        })
        .catch(() => null);
    }

    if (typeof loadWqp === "function") {
      loadWqp()
        .then((geojson) => {
          state.wqpData = geojson;
          if (!state.simMap || !geojson?.features?.length) return;
          addWqpMarkersLayer(L, state.wqpLayer, geojson, {
            paramFilter: "all",
            pane: "wqpPane",
            renderer: wqpRenderer,
            radiusScale: 0.85,
            weight: 1,
            fillOpacity: 0.88,
            showAlertInTooltip: true,
          });
          renderEvidenceCard();
        })
        .catch(() => null);
    }

    if (typeof loadWells3d === "function") {
      loadWells3d()
        .then((wells3d) => {
          state.wells3dData = wells3d;
          if (!wells3d) return;
          const idx = buildDrinkingWellIndex(wells3d);
          state.wellIndex = idx;
          if (!state.simMap) return;
          for (const w of idx.wells) {
            const m = L.circleMarker([w.lat, w.lon], {
              pane: "wellsPane",
              renderer: wellsRenderer,
              radius: 2.6,
              color: "#ffffff",
              weight: 0.35,
              fillColor: wellDepthColor(w.total_depth_ft),
              fillOpacity: 0.68,
            });
            const label = w.address || w.id || "Drinking-water well";
            const dStr = w.total_depth_ft != null ? ` · ${fmtNum(w.total_depth_ft, 0)} ft` : "";
            m.bindTooltip(esc(`${label}${dStr}`), { direction: "top", offset: [0, -4] });
            state.wellsLayer.addLayer(m);
          }
          if (state.flowOverlay && state.isActive) {
            state.flowOverlay.refreshPlume(false);
          }
        })
        .catch(() => null);
    }

    state.flowOverlay = createMapFlowOverlay({
      map,
      flowStore,
      getFlowField: () => state.flowField,
      getWellIndex: () => state.wellIndex,
      onWellClick: focusWellOnSimMap,
      onPlumeUpdate: ({ sim, frame, impacted }) => {
        renderLiveTransportCard(sim, frame, impacted);
      },
    });
    state.flowOverlay.setActive(state.isActive);
  }

  function ensureFlowLoaded() {
    if (state.flowField) {
      return Promise.resolve(state.flowField);
    }
    if (typeof ensureFlowField !== "function") return Promise.resolve(null);
    return ensureFlowField()
      .then((res) => {
        state.flowField = res?.flowField || res || null;
        if (res?.wellIndex && !state.wellIndex) {
          state.wellIndex = res.wellIndex;
        }
        if (state.flowOverlay && state.isActive) {
          state.flowOverlay.refreshPlume(true);
        }
        return state.flowField;
      })
      .catch(() => null);
  }

  function applyCurrentConfigToStore({ panMap = true } = {}) {
    const cfg = getActiveConfig();
    if (!cfg) return;
    clearWellHighlight();

    flowStore.applyScenarioConfig({
      id: cfg.id,
      label: cfg.label,
      short_label: cfg.short_label,
      area: cfg.scenario.area,
      lon: cfg.lon,
      lat: cfg.lat,
      default_contaminant: cfg.default_contaminant,
      default_release_level: cfg.default_release_level,
      default_depth_ft: cfg.default_depth_ft,
      default_days: cfg.default_days,
    });
    // Ensure wind-flow streamlines are active by default in #simulations (unless explicitly turned off)
    if (state.streamlinesPref && !flowStore.getState().streamlinesEnabled) {
      flowStore.setState({ streamlinesEnabled: true });
    }

    if (panMap && state.simMap) {
      state.simMap.setView([cfg.lat, cfg.lon], 13, { animate: false });
    }

    renderScenarioCards();
    renderLabHeaderAndControls();
    renderEvidenceCard();
    renderValidationCard();

    ensureFlowLoaded().then(() => {
      if (state.flowOverlay && state.isActive) {
        state.flowOverlay.refreshPlume(false);
      }
    });
  }

  function selectScenario(scenarioId, { variantId = null, panMap = true } = {}) {
    if (!state.initialized) {
      state.pendingSelect = { scenarioId, variantId, panMap };
      return;
    }
    const target = getScenarioById(scenarioId);
    if (!target) return;
    state.activeScenarioId = target.id;
    state.activeVariantId =
      variantId && target.secondary_variant?.id === variantId ? variantId : null;
    applyCurrentConfigToStore({ panMap });
  }

  function bindEvents() {
    els.filterArea?.addEventListener("change", () => {
      state.filterArea = els.filterArea.value;
      renderScenarioCards();
    });

    els.filterContaminant?.addEventListener("change", () => {
      state.filterContaminant = els.filterContaminant.value;
      renderScenarioCards();
    });

    els.scenarioGrid?.addEventListener("click", (e) => {
      const card = e.target.closest("button[data-scenario-id]");
      if (!card) return;
      const id = card.getAttribute("data-scenario-id");
      if (!id) return;
      selectScenario(id, { variantId: null, panMap: true });
    });

    els.variantWrap?.addEventListener("click", (e) => {
      const btn = e.target.closest("button[data-variant]");
      if (!btn) return;
      const vid = btn.getAttribute("data-variant") || null;
      if (vid === state.activeVariantId) return;
      state.activeVariantId = vid;
      applyCurrentConfigToStore({ panMap: true });
    });

    els.basemapGroup?.addEventListener("click", (e) => {
      const btn = e.target.closest("button[data-bm]");
      if (!btn) return;
      const key = btn.getAttribute("data-bm") || "light";
      setSimBasemap(key);
    });

    els.toggleStreamlines?.addEventListener("change", () => {
      const on = els.toggleStreamlines.checked;
      state.streamlinesPref = on;
      flowStore.setState({ streamlinesEnabled: on });
      if (on) ensureFlowLoaded();
    });

    els.toggleGeol?.addEventListener("change", () => {
      state.geolVisible = els.toggleGeol.checked;
      if (state.simMap && state.geolLayer) {
        if (state.geolVisible) {
          if (!state.simMap.hasLayer(state.geolLayer)) state.geolLayer.addTo(state.simMap);
        } else {
          if (state.simMap.hasLayer(state.geolLayer)) state.simMap.removeLayer(state.geolLayer);
        }
      }
    });

    els.contamGroup?.addEventListener("click", (e) => {
      const btn = e.target.closest("button[data-contaminant]");
      if (!btn) return;
      const cid = btn.getAttribute("data-contaminant");
      if (!cid) return;
      flowStore.setState({ contaminantId: cid, plumeEnabled: true });
      ensureFlowLoaded();
    });

    els.levelSelect?.addEventListener("change", () => {
      flowStore.setState({ releaseLevel: els.levelSelect.value, plumeEnabled: true });
      ensureFlowLoaded();
    });

    if (els.depthInput) {
      const commitDepth = () => {
        const val = Number(els.depthInput.value);
        if (!Number.isFinite(val)) return;
        flowStore.setState({
          customDepthFt: Math.max(4, Math.min(500, val)),
          plumeEnabled: true,
        });
        ensureFlowLoaded();
      };
      els.depthInput.addEventListener("change", commitDepth);
      els.depthInput.addEventListener("input", commitDepth);
    }

    els.btnDepthCompare?.addEventListener("click", () => {
      const cfg = getActiveConfig();
      const dc = cfg?.scenario?.deep_comparison;
      if (!dc) return;
      const st = flowStore.getState();
      const isAtDeep =
        st.releaseLevel === "deep_custom" &&
        Math.abs(Number(st.customDepthFt) - Number(dc.depth_ft)) <= 2;
      if (isAtDeep) {
        flowStore.setState({
          releaseLevel: cfg.scenario.default_release_level || "surface_4ft",
          customDepthFt: cfg.scenario.default_depth_ft ?? 4,
          plumeEnabled: true,
        });
      } else {
        flowStore.setState({
          releaseLevel: "deep_custom",
          customDepthFt: dc.depth_ft,
          plumeEnabled: true,
        });
      }
      ensureFlowLoaded();
    });

    els.btnOpenMap?.addEventListener("click", () => {
      const cfg = getActiveConfig();
      if (!cfg || typeof onOpenOnMap !== "function") return;
      flowStore.setState({ plumeEnabled: true });
      onOpenOnMap({
        id: cfg.scenario.area || "all",
        center: [cfg.lon, cfg.lat],
        zoom: 13,
      });
    });

    els.btnOpenCs?.addEventListener("click", () => {
      const cfg = getActiveConfig();
      if (!cfg || typeof onOpenOnCrossSection !== "function") return;
      onOpenOnCrossSection(cfg.scenario, { variant: cfg.variant });
    });
  }

  function ensureOuterShell() {
    if (state.outerRendered || !rootEl) return;
    rootEl.innerHTML = `
      <header class="subsurface-header sim-mode-header">
        <div class="subsurface-header-left sim-mode-left">
          <div class="segmented sim-mode-tabs" role="tablist" aria-label="Simulations mode">
            <button type="button" id="sim-mode-models" class="segmented-btn" role="tab" aria-selected="false" data-sim-mode="models">3D Calibrated GPU Studies (3)</button>
            <button type="button" id="sim-mode-lab" class="segmented-btn is-active" role="tab" aria-selected="true" data-sim-mode="lab">Interactive Screening Lab (11 Scenarios)</button>
          </div>
          <a href="#pfas" class="sim-pfas-pill">JAC Airport PFAS 3D &rarr;</a>
        </div>
      </header>
      <div id="sim-models-panel" class="sim-mode-panel is-hidden"></div>
      <div id="sim-lab-panel" class="sim-mode-panel"></div>
    `;

    outerEls = {
      btnModels: rootEl.querySelector("#sim-mode-models"),
      btnLab: rootEl.querySelector("#sim-mode-lab"),
      modelsPanel: rootEl.querySelector("#sim-models-panel"),
      labPanel: rootEl.querySelector("#sim-lab-panel"),
    };

    models3DView = createModels3DView(outerEls.modelsPanel, {
      loadGpuFishCreek,
      loadGpuSouthPark,
      loadGpuJacksonBenzene,
      onExploreSimulation: (scenarioId) => {
        setMode("lab", { scenarioId, updateHash: true });
      },
      onStudyChange: (studyId) => {
        state.activeModelId = studyId;
        if (state.isActive && state.activeMode === "models" && typeof onModeHashChange === "function") {
          onModeHashChange("models", { modelId: studyId });
        }
      },
    });

    outerEls.btnModels?.addEventListener("click", () => {
      setMode("models", { modelId: state.activeModelId, updateHash: true });
    });
    outerEls.btnLab?.addEventListener("click", () => {
      setMode("lab", { updateHash: true });
    });

    state.outerRendered = true;
    syncModeDom();
  }

  function syncModeDom() {
    if (!state.outerRendered) return;
    const isModels = state.activeMode === "models";
    outerEls.btnModels?.classList.toggle("is-active", isModels);
    outerEls.btnModels?.setAttribute("aria-selected", String(isModels));
    outerEls.btnLab?.classList.toggle("is-active", !isModels);
    outerEls.btnLab?.setAttribute("aria-selected", String(!isModels));
    outerEls.modelsPanel?.classList.toggle("is-hidden", !isModels);
    outerEls.labPanel?.classList.toggle("is-hidden", isModels);
  }

  function activateCurrentMode() {
    if (!state.isActive) return;
    ensureOuterShell();
    syncModeDom();

    if (state.activeMode === "models") {
      if (state.flowOverlay) state.flowOverlay.setActive(false);
      models3DView?.selectStudy(state.activeModelId, { notifyParent: false });
      models3DView?.setActive(true);
      return;
    }

    models3DView?.setActive(false);
    init().then(() => {
      if (!state.isActive || state.activeMode !== "lab") return;
      requestAnimationFrame(() => {
        if (state.simMap) {
          state.simMap.invalidateSize();
        }
        if (state.flowOverlay) {
          state.flowOverlay.setActive(true);
        }
        ensureFlowLoaded().then(() => {
          if (state.isActive && state.activeMode === "lab" && state.flowOverlay) {
            state.flowOverlay.refreshPlume(false);
          }
        });
      });
    });
  }

  function setMode(
    mode,
    { modelId = null, scenarioId = null, variantId = null, updateHash = false } = {}
  ) {
    const nextMode = mode === "models" ? "models" : "lab";
    state.activeMode = nextMode;
    if (modelId) {
      state.activeModelId = normalizeModelStudyId(modelId);
    }
    ensureOuterShell();
    syncModeDom();

    if (nextMode === "lab" && scenarioId) {
      selectScenario(scenarioId, { variantId, panMap: true });
    } else if (nextMode === "models") {
      models3DView?.selectStudy(state.activeModelId, { notifyParent: false });
    }

    if (updateHash && typeof onModeHashChange === "function") {
      onModeHashChange(nextMode, {
        modelId: state.activeModelId,
        scenarioId: scenarioId || state.activeScenarioId || null,
      });
    }

    if (state.isActive) {
      activateCurrentMode();
    }
  }

  function renderShell() {
    ensureOuterShell();
    const labHost = outerEls.labPanel || rootEl;
    labHost.innerHTML = `
      <div class="sim-page">
        ${renderScorecardBanner()}
        ${renderFilterBar()}
        ${renderLabSection()}
        ${renderOutsideModelSection()}
      </div>
    `;

    els = {
      scenarioCount: labHost.querySelector("#sim-scenario-count"),
      filterArea: labHost.querySelector("#sim-filter-area"),
      filterContaminant: labHost.querySelector("#sim-filter-contaminant"),
      scenarioGrid: labHost.querySelector("#sim-scenario-grid"),
      activeKicker: labHost.querySelector("#sim-active-kicker"),
      activeTitle: labHost.querySelector("#sim-active-title"),
      variantWrap: labHost.querySelector("#sim-variant-wrap"),
      btnOpenMap: labHost.querySelector("#sim-btn-open-map"),
      btnOpenCs: labHost.querySelector("#sim-btn-open-cs"),
      basemapGroup: labHost.querySelector("#sim-basemap-group"),
      toggleStreamlines: labHost.querySelector("#sim-toggle-streamlines"),
      toggleGeol: labHost.querySelector("#sim-toggle-geol"),
      simMapEl: labHost.querySelector("#sim-map"),
      altHint: labHost.querySelector("#sim-alt-hint"),
      contamGroup: labHost.querySelector("#sim-contam-group"),
      levelSelect: labHost.querySelector("#sim-level-select"),
      depthWrap: labHost.querySelector("#sim-depth-wrap"),
      depthInput: labHost.querySelector("#sim-depth-input"),
      btnDepthCompare: labHost.querySelector("#sim-btn-depth-compare"),
      timelineSlot: labHost.querySelector("#sim-timeline-slot"),
      evidenceCard: labHost.querySelector("#sim-evidence-card"),
      liveCard: labHost.querySelector("#sim-live-card"),
      validationCard: labHost.querySelector("#sim-validation-card"),
    };

    bindEvents();
    state.liveReadout = createFlowReadout(els.liveCard, {
      onWellClick: focusWellOnSimMap,
      maxWells: 8,
    });
    state.timelineCtrl = mountFlowTimeline(els.timelineSlot, flowStore, {
      compact: false,
      onInteract: () => {
        ensureFlowLoaded();
      },
    });
    initSimMap();
  }

  async function init() {
    ensureOuterShell();
    if (state.initialized) return;
    if (state.initPromise) return state.initPromise;
    state.loading = true;
    const labHost = outerEls.labPanel || rootEl;
    labHost.innerHTML = `<p class="micro-note">Loading POWJH risk simulation audit &amp; transport lab…</p>`;

    state.initPromise = Promise.all([
      loadRiskSimulations(),
      typeof loadDocsSynthesis === "function" ? loadDocsSynthesis().catch(() => null) : Promise.resolve(null),
    ])
      .then(([simData, docsData]) => {
        state.data = simData;
        state.docsData = docsData;
        state.riskById.clear();
        if (docsData && Array.isArray(docsData.risks)) {
          for (const r of docsData.risks) {
            if (r && r.id) state.riskById.set(r.id, r);
          }
        }
        if (Array.isArray(simData?.scenarios) && typeof flowStore.registerScenarios === "function") {
          flowStore.registerScenarios(simData.scenarios);
        }

        const pending = state.pendingSelect;
        state.pendingSelect = null;
        const firstId = pending?.scenarioId || simData?.scenarios?.[0]?.id || "wilson_septic";
        const initialScen = getScenarioById(firstId);
        state.activeScenarioId = initialScen ? initialScen.id : firstId;
        state.activeVariantId =
          pending?.variantId && initialScen?.secondary_variant?.id === pending.variantId
            ? pending.variantId
            : null;

        renderShell();
        state.initialized = true;

        state.unsubscribeFlow = flowStore.subscribe((next, prev, changedKeys) => {
          if (!state.initialized) return;
          renderLabHeaderAndControls();
          if (
            state.isActive &&
            state.activeMode === "lab" &&
            changedKeys.includes("playing") &&
            !next.playing &&
            next.plumeEnabled &&
            state.flowOverlay
          ) {
            const sim = state.flowOverlay.getCurrentSimulation();
            if (sim) {
              const frame = sim.getFrameAtDay(next.timeDays);
              renderLiveTransportCard(sim, frame, state.flowOverlay.getImpactedSummary(), {
                force: true,
              });
            }
          }
        });

        applyCurrentConfigToStore({ panMap: true });
      })
      .catch((err) => {
        state.initPromise = null;
        labHost.innerHTML = `<div class="empty-state"><p>Unable to load POWJH risk simulations (${esc(err.message)}).</p></div>`;
      })
      .finally(() => {
        state.loading = false;
      });

    return state.initPromise;
  }

  function setActive(visible) {
    state.isActive = Boolean(visible);
    if (!state.isActive) {
      if (state.flowOverlay) state.flowOverlay.setActive(false);
      models3DView?.setActive(false);
      return;
    }

    activateCurrentMode();
  }

  function destroy() {
    state.isActive = false;
    if (models3DView) {
      models3DView.destroy();
      models3DView = null;
    }
    if (state.timelineCtrl) {
      state.timelineCtrl.destroy();
      state.timelineCtrl = null;
    }
    if (state.unsubscribeFlow) {
      state.unsubscribeFlow();
      state.unsubscribeFlow = null;
    }
    if (state.flowOverlay) {
      state.flowOverlay.destroy();
      state.flowOverlay = null;
    }
    clearWellHighlight();
    if (state.simMap) {
      state.simMap.remove();
      state.simMap = null;
    }
    state.initialized = false;
    state.outerRendered = false;
    state.initPromise = null;
  }

  return {
    init,
    setActive,
    setMode,
    selectScenario,
    destroy,
  };
}
