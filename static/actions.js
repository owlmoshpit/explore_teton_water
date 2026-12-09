// POWJH Actions Performed page renderer (Tufte high-signal / low-noise editorial style)

import { countBy, esc, isFocusArea, labelFor } from "./shared.js";

const STATUS_ORDER = ["completed", "ongoing", "pending_decision", "proposed"];

const STATUS_LABELS = {
  completed: "Completed",
  ongoing: "Ongoing",
  pending_decision: "Pending Decision",
  proposed: "Proposed",
};

function fmtDollars(val) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return "—";
  return "$" + Math.round(Number(val)).toLocaleString("en-US");
}

function fmtCompactDollars(val) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return "—";
  const n = Number(val);
  if (Math.abs(n) >= 1e6) return `$${(n / 1e6).toFixed(2)}M`;
  if (Math.abs(n) >= 1e3) return `$${Math.round(n / 1e3)}K`;
  return fmtDollars(n);
}

function fmtPct(part, total) {
  if (!total || part === null || part === undefined) return "—";
  return `${((Number(part) / Number(total)) * 100).toFixed(1)}%`;
}

function renderFinancialsSection(financials) {
  if (!Array.isArray(financials) || !financials.length) return "";
  const sorted = [...financials].sort((a, b) => Number(a.year || 0) - Number(b.year || 0));
  const first = sorted[0];
  const last = sorted[sorted.length - 1];

  const rowsHtml = sorted
    .map((f) => {
      const progPct = fmtPct(f.program_expenses, f.expenses);
      const mgmtPct = fmtPct(f.management_expenses, f.expenses);
      const fundPct = fmtPct(f.fundraising_expenses, f.expenses);
      return `<tr>
        <td class="num"><strong>${esc(f.year)}</strong></td>
        <td class="num">${esc(fmtDollars(f.revenue))}</td>
        <td class="num">${esc(fmtDollars(f.expenses))}</td>
        <td class="num">${esc(fmtDollars(f.program_expenses))} <span class="muted-paren">(${esc(progPct)})</span></td>
        <td class="num">${esc(mgmtPct)}</td>
        <td class="num">${esc(fundPct)}</td>
        <td class="num">${esc(fmtDollars(f.net_assets_eoy))}</td>
        <td class="num">${f.employees != null ? esc(f.employees) : "—"}</td>
      </tr>`;
    })
    .join("");

  const revGrowthPct =
    first.revenue && last.revenue
      ? (((last.revenue - first.revenue) / first.revenue) * 100).toFixed(0)
      : null;

  const noteText =
    `From ${first.year} to ${last.year}, revenue rose ${revGrowthPct ? `${revGrowthPct}%` : ""} ` +
    `(${fmtCompactDollars(first.revenue)} to ${fmtCompactDollars(last.revenue)}), ` +
    `net assets grew to ${fmtCompactDollars(last.net_assets_eoy)}, and staff expanded from ` +
    `${first.employees ?? "—"} to ${last.employees ?? "—"}. Program share shifted from ` +
    `${fmtPct(first.program_expenses, first.expenses)} (${first.year}) to ` +
    `${fmtPct(last.program_expenses, last.expenses)} (${last.year}) as fundraising rose from ` +
    `${fmtPct(first.fundraising_expenses, first.expenses)} to ` +
    `${fmtPct(last.fundraising_expenses, last.expenses)} (${fmtDollars(last.fundraising_expenses)} in ${last.year}, ` +
    `including $25,000 fundraising consulting) while ${last.year} program outlays added $43,176 in legal fees ` +
    `and $38,315 in advocacy fees ($0 direct grants paid across ${first.year}–${last.year}).`;

  return `
    <section class="briefing-section">
      <h2 class="briefing-h2">POWJH Financial Trajectory (${esc(first.year)}–${esc(last.year)} Form 990s)</h2>
      <div class="table-wrap">
        <table class="compact-table doc-table">
          <thead>
            <tr>
              <th>Year</th>
              <th class="num">Revenue</th>
              <th class="num">Expenses</th>
              <th class="num">Program ($ / %)</th>
              <th class="num">Mgmt %</th>
              <th class="num">Fundraising %</th>
              <th class="num">Net Assets EOY</th>
              <th class="num">Staff</th>
            </tr>
          </thead>
          <tbody>${rowsHtml}</tbody>
        </table>
      </div>
      <p class="table-footnote num">${esc(noteText)}</p>
    </section>
  `;
}

function renderActionCard(action, labels) {
  const areaLabels = (labels && labels.areas) || {};
  const catLabels = (labels && labels.action_categories) || {};
  const areaLabel = labelFor(areaLabels, action.area);
  const catLabel = labelFor(catLabels, action.category);
  const statusKey = action.status || "";
  const statusLabel = STATUS_LABELS[statusKey] || labelFor(null, statusKey);
  const canMap = isFocusArea(action.area);
  const sourceRef = action.source_ref ? ` (${action.source_ref})` : "";

  return `
    <article class="record-card">
      <div class="record-meta">
        <div class="record-meta-left">
          <span class="record-date num">${esc(action.date || "Undated")}</span>
          ${action.actor ? `<span class="meta-sep" aria-hidden="true">·</span><span class="record-actor">${esc(action.actor)}</span>` : ""}
          <span class="meta-sep" aria-hidden="true">·</span>
          <span>${esc(catLabel)}</span>
          <span class="meta-sep" aria-hidden="true">·</span>
          <span>${esc(areaLabel)}</span>
        </div>
        ${statusLabel ? `<span class="record-status status-${esc(statusKey)}">${esc(statusLabel)}</span>` : ""}
      </div>

      <h3 class="record-title">${esc(action.title || "")}</h3>
      ${action.summary ? `<p class="record-summary">${esc(action.summary)}</p>` : ""}

      ${
        action.target_agency_or_project || action.metrics_or_dollars
          ? `<div class="record-details">
              ${
                action.target_agency_or_project
                  ? `<div class="record-detail-row"><span class="record-detail-label">Target:</span> <span>${esc(action.target_agency_or_project)}</span></div>`
                  : ""
              }
              ${
                action.metrics_or_dollars
                  ? `<div class="record-detail-row"><span class="record-detail-label">Metrics / Dollars:</span> <span class="num">${esc(action.metrics_or_dollars)}</span></div>`
                  : ""
              }
            </div>`
          : ""
      }

      <div class="record-footer">
        <span class="record-source">Source: <span class="mono">${esc(action.source_doc || "—")}</span>${esc(sourceRef)}</span>
        ${
          canMap
            ? `<button type="button" class="btn-action btn-action-sm" data-map-area="${esc(action.area)}" aria-label="View ${esc(areaLabel)} on map">View on Map</button>`
            : ""
        }
      </div>
    </article>
  `;
}

function renderCorpusRows(docs, areaLabels) {
  return docs
    .map((doc) => {
      const nums = Array.isArray(doc.key_numbers) ? doc.key_numbers : [];
      const figuresHtml = nums.length
        ? `<div class="corpus-figures num">${nums.map((n) => `<span>${esc(n)}</span>`).join(" · ")}</div>`
        : "";
      return `<tr>
        <td class="num col-nowrap">${esc(doc.date || "—")}</td>
        <td>
          <div class="corpus-doc-title">${esc(doc.title || doc.filename || "")}</div>
          <div class="corpus-doc-meta">
            <span class="mono">${esc(doc.filename || "")}</span>${
              doc.author_or_agency ? ` · ${esc(doc.author_or_agency)}` : ""
            }
          </div>
        </td>
        <td class="num col-nowrap">${doc.pages != null ? esc(doc.pages) : "—"}</td>
        <td class="col-nowrap">${esc(labelFor(areaLabels, doc.area))}</td>
        <td>
          <div class="corpus-summary">${esc(doc.summary || "")}</div>
          ${figuresHtml}
        </td>
      </tr>`;
    })
    .join("");
}

export function renderActionsPage(rootEl, data, { onViewOnMap } = {}) {
  if (!rootEl) return;
  if (!data || typeof data !== "object") {
    rootEl.innerHTML = `<p class="briefing-p">Document synthesis dataset is unavailable.</p>`;
    return;
  }

  const summary = data.summary || {};
  const labels = data.labels || {};
  const areaLabels = labels.areas || {};
  const catLabels = labels.action_categories || {};
  const financials = Array.isArray(data.financials) ? data.financials : [];
  const documents = Array.isArray(data.documents) ? data.documents : [];
  const actions = Array.isArray(data.actions) ? data.actions : [];
  const takeaways = Array.isArray(summary.actions_takeaways) ? summary.actions_takeaways : [];

  const latestFin = [...financials].sort((a, b) => Number(b.year || 0) - Number(a.year || 0))[0] || null;
  const docCount = summary.document_count ?? documents.length;
  const totalPages = summary.total_pages ?? documents.reduce((acc, d) => acc + (Number(d.pages) || 0), 0);
  const actionCount = summary.action_count ?? actions.length;
  const corpusDir = data.corpus_dir || "/srv/work/handoff/to-dev/protectourwater";

  // Filter options with counts
  const areaCounts = countBy(actions, "area");
  const catCounts = countBy(actions, "category");
  const actorCounts = countBy(actions, "actor_group");
  const statusCounts = countBy(actions, "status");

  const areaOptions = [...areaCounts.entries()]
    .sort((a, b) => b[1] - a[1])
    .map(([k, n]) => `<option value="${esc(k)}">${esc(labelFor(areaLabels, k))} (${n})</option>`)
    .join("");

  const catOptions = [...catCounts.entries()]
    .sort((a, b) => b[1] - a[1])
    .map(([k, n]) => `<option value="${esc(k)}">${esc(labelFor(catLabels, k))} (${n})</option>`)
    .join("");

  const actorOptions = [...actorCounts.entries()]
    .sort((a, b) => b[1] - a[1])
    .map(([k, n]) => `<option value="${esc(k)}">${esc(k)} (${n})</option>`)
    .join("");

  const statusOptions = STATUS_ORDER.filter((k) => statusCounts.has(k))
    .map((k) => `<option value="${esc(k)}">${esc(STATUS_LABELS[k])} (${statusCounts.get(k)})</option>`)
    .join("");

  // Precompute lowercase search text per action
  const indexedActions = actions.map((a) => ({
    action: a,
    searchText: [
      a.date,
      a.title,
      a.summary,
      a.actor,
      a.actor_group,
      a.target_agency_or_project,
      a.metrics_or_dollars,
      a.source_doc,
      a.source_ref,
      labelFor(areaLabels, a.area),
      labelFor(catLabels, a.category),
      STATUS_LABELS[a.status] || a.status,
    ]
      .filter(Boolean)
      .join(" ")
      .toLowerCase(),
  }));

  rootEl.innerHTML = `
    <header class="briefing-header">
      <p class="briefing-kicker">POWJH Document Corpus</p>
      <h1 class="briefing-h1">Actions Performed — POWJH Document Corpus</h1>
      <p class="briefing-lead num">
        ${esc(docCount)} documents / ${esc(Number(totalPages).toLocaleString("en-US"))} pages analyzed from
        <span class="mono">${esc(corpusDir)}</span>.
      </p>
      <div class="kpi-strip num" role="list" aria-label="Actions corpus summary metrics">
        <div class="kpi-cell" role="listitem">
          <div class="kpi-label">Documents</div>
          <div class="kpi-value">${esc(docCount)}</div>
        </div>
        <div class="kpi-cell" role="listitem">
          <div class="kpi-label">Actions Extracted</div>
          <div class="kpi-value">${esc(actionCount)}</div>
        </div>
        <div class="kpi-cell" role="listitem">
          <div class="kpi-label">${latestFin ? `${esc(latestFin.year)} Revenue` : "Latest Revenue"}</div>
          <div class="kpi-value">${latestFin ? esc(fmtCompactDollars(latestFin.revenue)) : "—"}</div>
        </div>
        <div class="kpi-cell" role="listitem">
          <div class="kpi-label">${latestFin ? `${esc(latestFin.year)} Net Assets` : "Net Assets"}</div>
          <div class="kpi-value">${latestFin ? esc(fmtCompactDollars(latestFin.net_assets_eoy)) : "—"}</div>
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

    ${renderFinancialsSection(financials)}

    <section class="briefing-section">
      <h2 class="briefing-h2">Chronological Actions Register</h2>

      <div class="filter-bar" role="region" aria-label="Filter actions">
        <div class="filter-grid filter-grid-4">
          <div class="filter-field">
            <label class="subcontrol-label" for="actions-filter-area">Area</label>
            <select id="actions-filter-area" class="select-full">
              <option value="all">All Areas (${actions.length})</option>
              ${areaOptions}
            </select>
          </div>
          <div class="filter-field">
            <label class="subcontrol-label" for="actions-filter-category">Category</label>
            <select id="actions-filter-category" class="select-full">
              <option value="all">All Categories</option>
              ${catOptions}
            </select>
          </div>
          <div class="filter-field">
            <label class="subcontrol-label" for="actions-filter-actor">Actor</label>
            <select id="actions-filter-actor" class="select-full">
              <option value="all">All Actors</option>
              ${actorOptions}
            </select>
          </div>
          <div class="filter-field">
            <label class="subcontrol-label" for="actions-filter-status">Status</label>
            <select id="actions-filter-status" class="select-full">
              <option value="all">All Statuses</option>
              ${statusOptions}
            </select>
          </div>
        </div>

        <div class="filter-search-row">
          <label class="sr-only" for="actions-filter-search">Search actions</label>
          <input
            type="search"
            id="actions-filter-search"
            class="input-search"
            placeholder="Search actions, permits, projects, or source PDFs…"
            autocomplete="off"
          >
        </div>

        <div class="filter-status-row">
          <span id="actions-match-count" class="filter-count num">Showing ${actions.length} of ${actions.length} actions</span>
          <button type="button" id="actions-reset-btn" class="btn-link is-hidden">Reset filters</button>
        </div>
      </div>

      <div id="actions-list" class="record-stack"></div>
    </section>

    ${
      documents.length
        ? `<section class="briefing-section">
            <details class="doc-index-details" id="actions-corpus-details">
              <summary class="doc-index-summary num">
                <span>Document Corpus Index (${documents.length} PDFs · ${Number(totalPages).toLocaleString("en-US")} pages)</span>
              </summary>
              <div class="doc-index-body">
                <div class="table-wrap">
                  <table class="compact-table doc-table corpus-table">
                    <thead>
                      <tr>
                        <th><button type="button" class="sort-btn" data-sort="date">Date <span class="sort-ind">↓</span></button></th>
                        <th><button type="button" class="sort-btn" data-sort="title">Document <span class="sort-ind"></span></button></th>
                        <th class="num"><button type="button" class="sort-btn" data-sort="pages">Pages <span class="sort-ind"></span></button></th>
                        <th><button type="button" class="sort-btn" data-sort="area">Area <span class="sort-ind"></span></button></th>
                        <th>Summary &amp; Key Figures</th>
                      </tr>
                    </thead>
                    <tbody id="actions-corpus-tbody">
                      ${renderCorpusRows(documents, areaLabels)}
                    </tbody>
                  </table>
                </div>
              </div>
            </details>
          </section>`
        : ""
    }
  `;

  // Wire filters
  const selArea = rootEl.querySelector("#actions-filter-area");
  const selCat = rootEl.querySelector("#actions-filter-category");
  const selActor = rootEl.querySelector("#actions-filter-actor");
  const selStatus = rootEl.querySelector("#actions-filter-status");
  const inpSearch = rootEl.querySelector("#actions-filter-search");
  const countEl = rootEl.querySelector("#actions-match-count");
  const resetBtn = rootEl.querySelector("#actions-reset-btn");
  const listEl = rootEl.querySelector("#actions-list");

  function applyFilters() {
    const areaVal = selArea.value;
    const catVal = selCat.value;
    const actorVal = selActor.value;
    const statusVal = selStatus.value;
    const q = inpSearch.value.trim().toLowerCase();

    const matched = [];
    for (const entry of indexedActions) {
      const a = entry.action;
      if (areaVal !== "all" && a.area !== areaVal) continue;
      if (catVal !== "all" && a.category !== catVal) continue;
      if (actorVal !== "all" && a.actor_group !== actorVal) continue;
      if (statusVal !== "all" && a.status !== statusVal) continue;
      if (q && !entry.searchText.includes(q)) continue;
      matched.push(a);
    }

    const isFiltered =
      areaVal !== "all" ||
      catVal !== "all" ||
      actorVal !== "all" ||
      statusVal !== "all" ||
      q.length > 0;

    countEl.textContent = `Showing ${matched.length} of ${actions.length} actions`;
    resetBtn.classList.toggle("is-hidden", !isFiltered);

    if (!matched.length) {
      listEl.innerHTML = `
        <div class="empty-state">
          <p>No actions match the current filters.</p>
          <button type="button" class="btn-action btn-action-sm" data-reset-inline="1">Reset filters</button>
        </div>
      `;
      return;
    }

    listEl.innerHTML = matched.map((a) => renderActionCard(a, labels)).join("");
  }

  function resetFilters() {
    selArea.value = "all";
    selCat.value = "all";
    selActor.value = "all";
    selStatus.value = "all";
    inpSearch.value = "";
    applyFilters();
  }

  selArea.addEventListener("change", applyFilters);
  selCat.addEventListener("change", applyFilters);
  selActor.addEventListener("change", applyFilters);
  selStatus.addEventListener("change", applyFilters);
  inpSearch.addEventListener("input", applyFilters);
  resetBtn.addEventListener("click", resetFilters);

  // Event delegation for "View on Map" and inline reset
  listEl.addEventListener("click", (e) => {
    const resetInline = e.target.closest("button[data-reset-inline]");
    if (resetInline) {
      resetFilters();
      return;
    }
    const mapBtn = e.target.closest("button[data-map-area]");
    if (mapBtn && typeof onViewOnMap === "function") {
      const areaId = mapBtn.getAttribute("data-map-area");
      if (areaId) onViewOnMap({ id: areaId });
    }
  });

  // Sortable corpus table
  const corpusTbody = rootEl.querySelector("#actions-corpus-tbody");
  const sortBtns = Array.from(rootEl.querySelectorAll(".corpus-table .sort-btn"));
  let sortState = { key: "date", dir: "desc" };

  function sortCorpus(key) {
    if (sortState.key === key) {
      sortState.dir = sortState.dir === "asc" ? "desc" : "asc";
    } else {
      sortState.key = key;
      sortState.dir = key === "date" || key === "pages" ? "desc" : "asc";
    }

    const dirMul = sortState.dir === "asc" ? 1 : -1;
    const sortedDocs = [...documents].sort((a, b) => {
      if (key === "pages") {
        return ((Number(a.pages) || 0) - (Number(b.pages) || 0)) * dirMul;
      }
      if (key === "area") {
        return labelFor(areaLabels, a.area).localeCompare(labelFor(areaLabels, b.area)) * dirMul;
      }
      const va = String(a[key] || "").toLowerCase();
      const vb = String(b[key] || "").toLowerCase();
      return va.localeCompare(vb) * dirMul;
    });

    if (corpusTbody) {
      corpusTbody.innerHTML = renderCorpusRows(sortedDocs, areaLabels);
    }
    sortBtns.forEach((btn) => {
      const ind = btn.querySelector(".sort-ind");
      if (!ind) return;
      if (btn.getAttribute("data-sort") === sortState.key) {
        ind.textContent = sortState.dir === "asc" ? "↑" : "↓";
      } else {
        ind.textContent = "";
      }
    });
  }

  sortBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      const key = btn.getAttribute("data-sort");
      if (key) sortCorpus(key);
    });
  });

  // Initial render
  applyFilters();
}
