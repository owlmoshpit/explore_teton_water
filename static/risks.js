// POWJH Risks Identified page renderer (Tufte high-signal / low-noise editorial style)

import { countBy, esc, isFocusArea, labelFor } from "./shared.js";

const SEVERITY_ORDER = ["high", "medium", "watch"];

const SEVERITY_LABELS = {
  high: "High",
  medium: "Medium",
  watch: "Watch",
};

function renderWatershedMatrix(matrix) {
  if (!Array.isArray(matrix) || !matrix.length) return "";

  const totals = matrix.reduce(
    (acc, row) => {
      acc.high += Number(row.high) || 0;
      acc.medium += Number(row.medium) || 0;
      acc.watch += Number(row.watch) || 0;
      acc.total_risks += Number(row.total_risks) || 0;
      acc.total_actions += Number(row.total_actions) || 0;
      return acc;
    },
    { high: 0, medium: 0, watch: 0, total_risks: 0, total_actions: 0 }
  );

  const rowsHtml = matrix
    .map(
      (row) => `<tr class="matrix-row" data-matrix-area="${esc(row.area)}" tabindex="0" role="button" aria-pressed="false">
        <td><strong>${esc(row.label || row.area)}</strong></td>
        <td class="num${row.high ? " sev-text-high" : " muted-zero"}">${esc(row.high ?? 0)}</td>
        <td class="num${row.medium ? " sev-text-medium" : " muted-zero"}">${esc(row.medium ?? 0)}</td>
        <td class="num${row.watch ? " sev-text-watch" : " muted-zero"}">${esc(row.watch ?? 0)}</td>
        <td class="num"><strong>${esc(row.total_risks ?? 0)}</strong></td>
        <td class="num">${esc(row.total_actions ?? 0)}</td>
      </tr>`
    )
    .join("");

  return `
    <section class="briefing-section">
      <h2 class="briefing-h2">Risks &amp; Actions by Watershed</h2>
      <div class="table-wrap">
        <table class="compact-table doc-table matrix-table" id="risks-matrix-table">
          <thead>
            <tr>
              <th>Watershed / Area</th>
              <th class="num">High</th>
              <th class="num">Medium</th>
              <th class="num">Watch</th>
              <th class="num">Total Risks</th>
              <th class="num">Actions</th>
            </tr>
          </thead>
          <tbody>${rowsHtml}</tbody>
          <tfoot>
            <tr class="matrix-total-row">
              <td>Total</td>
              <td class="num">${esc(totals.high)}</td>
              <td class="num">${esc(totals.medium)}</td>
              <td class="num">${esc(totals.watch)}</td>
              <td class="num">${esc(totals.total_risks)}</td>
              <td class="num">${esc(totals.total_actions)}</td>
            </tr>
          </tfoot>
        </table>
      </div>
      <p class="table-footnote">Click a watershed row to filter the risk register below; click again to clear.</p>
    </section>
  `;
}

function resolveScenarioForRisk(riskId, riskToScenarioMap) {
  if (!riskId || !riskToScenarioMap) return null;
  const entry =
    riskToScenarioMap instanceof Map
      ? riskToScenarioMap.get(riskId)
      : riskToScenarioMap[riskId];
  if (!entry) return null;
  if (typeof entry === "string") {
    return { scenarioId: entry, variantId: null, label: "" };
  }
  if (typeof entry === "object") {
    if (entry.status && entry.status !== "simulated") return null;
    const scenarioId = entry.scenario_id || entry.scenarioId || null;
    if (!scenarioId) return null;
    return {
      scenarioId,
      variantId: entry.variant_id || entry.variantId || null,
      label: entry.scenario_label || entry.scenarioLabel || "",
    };
  }
  return null;
}

function renderRiskCard(risk, labels, riskToScenarioMap) {
  const areaLabels = (labels && labels.areas) || {};
  const catLabels = (labels && labels.risk_categories) || {};
  const sevKey = SEVERITY_ORDER.includes(risk.severity) ? risk.severity : "watch";
  const sevUpper = (SEVERITY_LABELS[sevKey] || sevKey).toUpperCase();
  const catLabel = labelFor(catLabels, risk.category);
  const areaLabel = labelFor(areaLabels, risk.area);
  const evidence = Array.isArray(risk.evidence) ? risk.evidence.filter(Boolean) : [];
  const canMap = isFocusArea(risk.area);
  const simMatch = resolveScenarioForRisk(risk.id, riskToScenarioMap);
  const sourceRef = risk.source_ref ? ` (${risk.source_ref})` : "";

  return `
    <article class="record-card risk-card sev-${esc(sevKey)}">
      <div class="record-meta">
        <div class="record-meta-left">
          <span class="sev-label sev-text-${esc(sevKey)}">${esc(sevUpper)}</span>
          <span class="meta-sep" aria-hidden="true">·</span>
          <span>${esc(catLabel)}</span>
          <span class="meta-sep" aria-hidden="true">·</span>
          <span>${esc(areaLabel)}</span>
        </div>
      </div>

      <h3 class="record-title">${esc(risk.title || "")}</h3>
      ${risk.summary ? `<p class="record-summary">${esc(risk.summary)}</p>` : ""}

      ${
        evidence.length
          ? `<div class="risk-evidence">
              <div class="risk-subhead">Measured Evidence</div>
              <ul class="risk-evidence-list num">
                ${evidence.map((ev) => `<li>${esc(ev)}</li>`).join("")}
              </ul>
            </div>`
          : ""
      }

      ${
        risk.affected_receptors || risk.mitigation_status
          ? `<div class="risk-detail-grid">
              <div class="risk-detail-col">
                <div class="risk-subhead">Affected Receptors</div>
                <p class="risk-detail-text">${esc(risk.affected_receptors || "—")}</p>
              </div>
              <div class="risk-detail-col">
                <div class="risk-subhead">Mitigation / Gap Status</div>
                <p class="risk-detail-text">${esc(risk.mitigation_status || "—")}</p>
              </div>
            </div>`
          : ""
      }

      <div class="record-footer">
        <span class="record-source">Source: <span class="mono">${esc(risk.source_doc || "—")}</span>${esc(sourceRef)}</span>
        <div class="record-footer-actions">
          ${
            simMatch
              ? `<button type="button" class="btn-action btn-action-sm btn-simulate-risk" data-sim-scenario="${esc(simMatch.scenarioId)}"${
                  simMatch.variantId ? ` data-sim-variant="${esc(simMatch.variantId)}"` : ""
                } data-risk-id="${esc(risk.id || "")}" title="${
                  simMatch.label ? `Open ${esc(simMatch.label)} transport simulation` : "Open contaminant transport simulation"
                }">Simulate Flow</button>`
              : ""
          }
          ${
            canMap
              ? `<button type="button" class="btn-action btn-action-sm" data-map-area="${esc(risk.area)}" aria-label="View ${esc(areaLabel)} on map">View on Map</button>`
              : ""
          }
        </div>
      </div>
    </article>
  `;
}

export function renderRisksPage(
  rootEl,
  data,
  { onViewOnMap, riskToScenarioMap = null, onSimulateRisk = null } = {}
) {
  if (!rootEl) return;
  if (!data || typeof data !== "object") {
    rootEl.innerHTML = `<p class="briefing-p">Document synthesis dataset is unavailable.</p>`;
    return;
  }

  const summary = data.summary || {};
  const labels = data.labels || {};
  const areaLabels = labels.areas || {};
  const catLabels = labels.risk_categories || {};
  const risks = Array.isArray(data.risks) ? data.risks : [];
  const takeaways = Array.isArray(summary.risks_takeaways) ? summary.risks_takeaways : [];
  const matrix = Array.isArray(summary.area_risk_matrix) ? summary.area_risk_matrix : [];

  const docCount = summary.document_count ?? (Array.isArray(data.documents) ? data.documents.length : 0);
  const totalPages = summary.total_pages ?? 0;
  const totalRisks = summary.risk_count ?? risks.length;
  const highCount = summary.high_risk_count ?? risks.filter((r) => r.severity === "high").length;
  const medCount = summary.medium_risk_count ?? risks.filter((r) => r.severity === "medium").length;
  const watchCount = summary.watch_risk_count ?? risks.filter((r) => r.severity === "watch").length;

  const sevCounts = countBy(risks, "severity");
  const areaCounts = countBy(risks, "area");
  const catCounts = countBy(risks, "category");

  const sevOptions = SEVERITY_ORDER.filter((k) => sevCounts.has(k))
    .map((k) => `<option value="${esc(k)}">${esc(SEVERITY_LABELS[k])} (${sevCounts.get(k)})</option>`)
    .join("");

  const areaOptions = [...areaCounts.entries()]
    .sort((a, b) => b[1] - a[1])
    .map(([k, n]) => `<option value="${esc(k)}">${esc(labelFor(areaLabels, k))} (${n})</option>`)
    .join("");

  const catOptions = [...catCounts.entries()]
    .sort((a, b) => b[1] - a[1])
    .map(([k, n]) => `<option value="${esc(k)}">${esc(labelFor(catLabels, k))} (${n})</option>`)
    .join("");

  // Precompute lowercase search text per risk
  const indexedRisks = risks.map((r) => ({
    risk: r,
    searchText: [
      r.title,
      r.summary,
      r.severity,
      r.affected_receptors,
      r.mitigation_status,
      r.source_doc,
      r.source_ref,
      labelFor(areaLabels, r.area),
      labelFor(catLabels, r.category),
      ...(Array.isArray(r.evidence) ? r.evidence : []),
    ]
      .filter(Boolean)
      .join(" ")
      .toLowerCase(),
  }));

  rootEl.innerHTML = `
    <header class="briefing-header">
      <p class="briefing-kicker">POWJH Document Corpus</p>
      <h1 class="briefing-h1">Risks Identified — POWJH Document Corpus</h1>
      <p class="briefing-lead num">
        Drinking-water, groundwater, surface-water, wastewater, and regulatory risks extracted from
        ${esc(docCount)} documents (${esc(Number(totalPages).toLocaleString("en-US"))} pages).
      </p>
      <div class="kpi-strip num" role="list" aria-label="Risk register summary counts">
        <div class="kpi-cell" role="listitem">
          <div class="kpi-label">Total Risks</div>
          <div class="kpi-value">${esc(totalRisks)}</div>
        </div>
        <div class="kpi-cell" role="listitem">
          <div class="kpi-label">High Severity</div>
          <div class="kpi-value sev-text-high">${esc(highCount)}</div>
        </div>
        <div class="kpi-cell" role="listitem">
          <div class="kpi-label">Medium</div>
          <div class="kpi-value sev-text-medium">${esc(medCount)}</div>
        </div>
        <div class="kpi-cell" role="listitem">
          <div class="kpi-label">Watch</div>
          <div class="kpi-value sev-text-watch">${esc(watchCount)}</div>
        </div>
      </div>
    </header>

    ${
      takeaways.length
        ? `<section class="briefing-section">
            <h2 class="briefing-h2">Key Takeaways</h2>
            <ul class="briefing-list">
              ${takeaways.map((t) => `<li>${esc(t)}</li>`).join("")}
            </ul>
          </section>`
        : ""
    }

    ${renderWatershedMatrix(matrix)}

    <section class="briefing-section">
      <h2 class="briefing-h2">Risk Register</h2>

      <div class="filter-bar" role="region" aria-label="Filter risks">
        <div class="filter-grid filter-grid-3">
          <div class="filter-field">
            <label class="subcontrol-label" for="risks-filter-severity">Severity</label>
            <select id="risks-filter-severity" class="select-full">
              <option value="all">All Severities (${risks.length})</option>
              ${sevOptions}
            </select>
          </div>
          <div class="filter-field">
            <label class="subcontrol-label" for="risks-filter-area">Area</label>
            <select id="risks-filter-area" class="select-full">
              <option value="all">All Areas</option>
              ${areaOptions}
            </select>
          </div>
          <div class="filter-field">
            <label class="subcontrol-label" for="risks-filter-category">Category</label>
            <select id="risks-filter-category" class="select-full">
              <option value="all">All Categories</option>
              ${catOptions}
            </select>
          </div>
        </div>

        <div class="filter-search-row">
          <label class="sr-only" for="risks-filter-search">Search risks</label>
          <input
            type="search"
            id="risks-filter-search"
            class="input-search"
            placeholder="Search risks, pollutants, aquifers, permits…"
            autocomplete="off"
          >
        </div>

        <div class="filter-status-row">
          <span id="risks-match-count" class="filter-count num">Showing ${risks.length} of ${risks.length} risks</span>
          <button type="button" id="risks-reset-btn" class="btn-link is-hidden">Reset filters</button>
        </div>
      </div>

      <div id="risks-list" class="record-stack"></div>
    </section>
  `;

  // Wire controls
  const selSev = rootEl.querySelector("#risks-filter-severity");
  const selArea = rootEl.querySelector("#risks-filter-area");
  const selCat = rootEl.querySelector("#risks-filter-category");
  const inpSearch = rootEl.querySelector("#risks-filter-search");
  const countEl = rootEl.querySelector("#risks-match-count");
  const resetBtn = rootEl.querySelector("#risks-reset-btn");
  const listEl = rootEl.querySelector("#risks-list");
  const matrixRows = Array.from(rootEl.querySelectorAll("tr[data-matrix-area]"));

  function syncMatrixHighlight() {
    const activeArea = selArea.value;
    matrixRows.forEach((tr) => {
      const isSelected = tr.getAttribute("data-matrix-area") === activeArea;
      tr.classList.toggle("is-selected", isSelected);
      tr.setAttribute("aria-pressed", String(isSelected));
    });
  }

  function applyFilters() {
    const sevVal = selSev.value;
    const areaVal = selArea.value;
    const catVal = selCat.value;
    const q = inpSearch.value.trim().toLowerCase();

    syncMatrixHighlight();

    const matched = [];
    for (const entry of indexedRisks) {
      const r = entry.risk;
      if (sevVal !== "all" && r.severity !== sevVal) continue;
      if (areaVal !== "all" && r.area !== areaVal) continue;
      if (catVal !== "all" && r.category !== catVal) continue;
      if (q && !entry.searchText.includes(q)) continue;
      matched.push(r);
    }

    const isFiltered =
      sevVal !== "all" || areaVal !== "all" || catVal !== "all" || q.length > 0;

    countEl.textContent = `Showing ${matched.length} of ${risks.length} risks`;
    resetBtn.classList.toggle("is-hidden", !isFiltered);

    if (!matched.length) {
      listEl.innerHTML = `
        <div class="empty-state">
          <p>No risks match the current filters.</p>
          <button type="button" class="btn-action btn-action-sm" data-reset-inline="1">Reset filters</button>
        </div>
      `;
      return;
    }

    listEl.innerHTML = matched
      .map((r) => renderRiskCard(r, labels, riskToScenarioMap))
      .join("");
  }

  function resetFilters() {
    selSev.value = "all";
    selArea.value = "all";
    selCat.value = "all";
    inpSearch.value = "";
    applyFilters();
  }

  function toggleMatrixArea(areaKey) {
    if (!areaKey) return;
    selArea.value = selArea.value === areaKey ? "all" : areaKey;
    applyFilters();
  }

  matrixRows.forEach((tr) => {
    const areaKey = tr.getAttribute("data-matrix-area");
    tr.addEventListener("click", () => toggleMatrixArea(areaKey));
    tr.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        toggleMatrixArea(areaKey);
      }
    });
  });

  selSev.addEventListener("change", applyFilters);
  selArea.addEventListener("change", applyFilters);
  selCat.addEventListener("change", applyFilters);
  inpSearch.addEventListener("input", applyFilters);
  resetBtn.addEventListener("click", resetFilters);

  // Event delegation for "Simulate Flow", "View on Map", and inline reset
  listEl.addEventListener("click", (e) => {
    const resetInline = e.target.closest("button[data-reset-inline]");
    if (resetInline) {
      resetFilters();
      return;
    }
    const simBtn = e.target.closest("button[data-sim-scenario]");
    if (simBtn && typeof onSimulateRisk === "function") {
      const scenarioId = simBtn.getAttribute("data-sim-scenario");
      const variantId = simBtn.getAttribute("data-sim-variant") || null;
      const riskId = simBtn.getAttribute("data-risk-id") || null;
      if (scenarioId) onSimulateRisk(scenarioId, { variantId, riskId });
      return;
    }
    const mapBtn = e.target.closest("button[data-map-area]");
    if (mapBtn && typeof onViewOnMap === "function") {
      const areaId = mapBtn.getAttribute("data-map-area");
      if (areaId) onViewOnMap({ id: areaId });
    }
  });

  // Initial render
  applyFilters();
}
