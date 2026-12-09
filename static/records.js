// Public Records & Data Request Guide renderer (Tufte warm-paper editorial style)

import { esc, showToast } from "./shared.js";

const PRIORITY_META = {
  high: { label: "High Impact", cls: "rec-prio-high" },
  medium: { label: "Validation / Context", cls: "rec-prio-med" },
};

async function copyText(text) {
  if (navigator.clipboard && window.isSecureContext) {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch {
      // fall through to textarea fallback
    }
  }
  const ta = document.createElement("textarea");
  ta.value = text;
  ta.setAttribute("readonly", "");
  ta.style.position = "fixed";
  ta.style.left = "-9999px";
  document.body.appendChild(ta);
  ta.select();
  let ok = false;
  try {
    ok = document.execCommand("copy");
  } catch {
    ok = false;
  }
  document.body.removeChild(ta);
  return ok;
}

function renderPortals(portals) {
  if (!Array.isArray(portals) || !portals.length) return "";
  const cards = portals
    .map(
      (p) => `
      <article class="rec-portal-card">
        <div class="rec-portal-head">
          <div>
            <div class="rec-portal-agency">${esc(p.agency || "")}</div>
            <h3 class="rec-portal-name">${esc(p.name || "")}</h3>
          </div>
          <a class="btn-action btn-action-sm" href="${esc(p.url || "#")}" target="_blank" rel="noopener noreferrer">Open Portal ↗</a>
        </div>
        <p class="rec-portal-covers">${esc(p.covers || "")}</p>
      </article>`
    )
    .join("");
  return `
    <section class="briefing-section">
      <h2 class="briefing-h2">Where to File Requests</h2>
      <div class="rec-portal-grid">${cards}</div>
    </section>
  `;
}

function renderRequestCard(item, projectMap) {
  const proj = projectMap.get(item.project) || { label: item.project, route: "#map" };
  const prio = PRIORITY_META[item.priority] || PRIORITY_META.medium;
  const ids = Array.isArray(item.identifiers) ? item.identifiers : [];
  const idChips = ids
    .map((idStr) => `<span class="rec-id-chip mono">${esc(idStr)}</span>`)
    .join("");

  return `
    <article class="record-card rec-card" data-project="${esc(item.project)}" data-priority="${esc(item.priority)}">
      <div class="record-meta">
        <div class="record-meta-left">
          <span class="rec-prio-badge ${esc(prio.cls)}">${esc(prio.label)}</span>
          <span class="meta-sep" aria-hidden="true">·</span>
          <span class="rec-project-tag">${esc(proj.label)}</span>
          <span class="meta-sep" aria-hidden="true">·</span>
          <span class="rec-agency-tag">${esc(item.agency || "")}</span>
        </div>
        <button type="button" class="btn-action btn-action-sm" data-open-project="${esc(item.project)}" data-open-route="${esc(proj.route)}">
          Open ${esc(proj.label)}
        </button>
      </div>

      <h3 class="record-title">${esc(item.title || "")}</h3>

      ${
        idChips
          ? `<div class="rec-id-row" aria-label="Identifiers to cite">
              <span class="rec-id-label">Cite:</span>
              <div class="rec-id-chips">${idChips}</div>
            </div>`
          : ""
      }

      <div class="rec-body-grid">
        <div class="rec-col">
          <div class="rec-col-heading">What to Ask For</div>
          <p class="rec-col-text">${esc(item.what_to_ask || "")}</p>
        </div>
        <div class="rec-col rec-col-impact">
          <div class="rec-col-heading">How It Relates to Our Model</div>
          <p class="rec-col-text">${esc(item.model_impact || "")}</p>
        </div>
      </div>

      ${
        item.current_gap
          ? `<div class="rec-gap-note"><strong>Current data gap:</strong> ${esc(item.current_gap)}</div>`
          : ""
      }

      <details class="rec-draft-details">
        <summary class="rec-draft-summary">Copy-ready Wyoming Public Records Act request wording</summary>
        <div class="rec-draft-body">
          <pre class="rec-draft-pre">${esc(item.draft_request || "")}</pre>
        </div>
      </details>

      <div class="record-footer rec-card-footer">
        <a class="rec-portal-link" href="${esc(item.portal_url || "#")}" target="_blank" rel="noopener noreferrer">
          File via ${esc(item.portal_label || item.agency || "Agency Portal")} ↗
        </a>
        <button type="button" class="btn-action btn-action-sm rec-copy-btn" data-copy-id="${esc(item.id)}">
          Copy Request Text
        </button>
      </div>
    </article>
  `;
}

function renderSummaryMatrix(requests, projectMap) {
  const rows = requests
    .map((r) => {
      const proj = projectMap.get(r.project) || { label: r.project, route: "#map" };
      const firstId = Array.isArray(r.identifiers) && r.identifiers.length ? r.identifiers[0] : "—";
      const prio = PRIORITY_META[r.priority] || PRIORITY_META.medium;
      return `
        <tr>
          <td><strong>${esc(proj.label)}</strong></td>
          <td>${esc(r.title)}</td>
          <td class="mono rec-td-id">${esc(firstId)}</td>
          <td>${esc(r.agency)}</td>
          <td><span class="rec-prio-badge ${esc(prio.cls)}">${esc(prio.label)}</span></td>
        </tr>
      `;
    })
    .join("");

  return `
    <section class="briefing-section">
      <h2 class="briefing-h2">Quick Reference Matrix</h2>
      <div class="table-wrap">
        <table class="compact-table doc-table">
          <thead>
            <tr>
              <th>Project</th>
              <th>Data / Record to Request</th>
              <th>Primary ID / Reference</th>
              <th>Agency</th>
              <th>Priority</th>
            </tr>
          </thead>
          <tbody>${rows}</tbody>
        </table>
      </div>
    </section>
  `;
}

export function renderRecordsPage(rootEl, data, { onNavigateProject } = {}) {
  if (!rootEl) return;
  if (!data || !Array.isArray(data.requests)) {
    rootEl.innerHTML = `<p class="briefing-p">Public records request guide is unavailable.</p>`;
    return;
  }

  const projects = Array.isArray(data.projects) ? data.projects : [];
  const requests = data.requests;
  const portals = Array.isArray(data.portals) ? data.portals : [];
  const projectMap = new Map(projects.map((p) => [p.id, p]));
  const requestById = new Map(requests.map((r) => [r.id, r]));

  const highCount = requests.filter((r) => r.priority === "high").length;

  const projectCounts = new Map();
  for (const r of requests) {
    projectCounts.set(r.project, (projectCounts.get(r.project) || 0) + 1);
  }

  const projectPills = [
    `<button type="button" class="rec-pill is-active" data-proj="all" aria-pressed="true">All Projects <span class="num">(${requests.length})</span></button>`,
    ...projects.map(
      (p) =>
        `<button type="button" class="rec-pill" data-proj="${esc(p.id)}" aria-pressed="false">${esc(p.label)} <span class="num">(${projectCounts.get(p.id) || 0})</span></button>`
    ),
  ].join("");

  rootEl.innerHTML = `
    <header class="briefing-header">
      <div class="briefing-kicker">Wyoming Public Records Act · W.S. § 16-4-201</div>
      <h1 class="briefing-title">${esc(data.title || "Public Records & Data Request Guide")}</h1>
      <p class="briefing-lead">${esc(data.subtitle || "")}</p>
      <div class="m3d-caveat-banner rec-statute-banner">${esc(data.statute_note || "")}</div>

      <div class="rec-kpi-strip">
        <div class="rec-kpi">
          <div class="rec-kpi-val num">${requests.length}</div>
          <div class="rec-kpi-lbl">Actionable Data Requests</div>
        </div>
        <div class="rec-kpi">
          <div class="rec-kpi-val num">${highCount}</div>
          <div class="rec-kpi-lbl">High-Impact Model Validators</div>
        </div>
        <div class="rec-kpi">
          <div class="rec-kpi-val num">${projects.length}</div>
          <div class="rec-kpi-lbl">Projects &amp; Models Covered</div>
        </div>
        <div class="rec-kpi">
          <div class="rec-kpi-val num">${portals.length}</div>
          <div class="rec-kpi-lbl">Agency &amp; District Portals</div>
        </div>
      </div>
    </header>

    ${renderPortals(portals)}

    <section class="briefing-section">
      <div class="rec-filter-header">
        <h2 class="briefing-h2">Data You Can Request by Project</h2>
        <div class="rec-filter-controls">
          <label class="sr-only" for="rec-priority-filter">Priority filter</label>
          <select id="rec-priority-filter" class="select-compact" aria-label="Filter by priority">
            <option value="all">All Priorities</option>
            <option value="high">High Impact Only</option>
            <option value="medium">Validation / Context</option>
          </select>
          <label class="sr-only" for="rec-search-input">Search records</label>
          <input type="search" id="rec-search-input" class="rec-search-input" placeholder="Search permit ID, site, or agency…" aria-label="Search public records requests">
        </div>
      </div>

      <div class="rec-pill-bar" role="group" aria-label="Filter by project">${projectPills}</div>
      <div id="rec-results-meta" class="micro-note rec-results-meta num">Showing ${requests.length} of ${requests.length} requests</div>
      <div id="rec-cards-list" class="rec-cards-list"></div>
    </section>

    ${renderSummaryMatrix(requests, projectMap)}
  `;

  const state = { project: "all", priority: "all", query: "" };
  const listEl = rootEl.querySelector("#rec-cards-list");
  const metaEl = rootEl.querySelector("#rec-results-meta");
  const prioSel = rootEl.querySelector("#rec-priority-filter");
  const searchEl = rootEl.querySelector("#rec-search-input");
  const pillBtns = Array.from(rootEl.querySelectorAll(".rec-pill"));

  function renderFiltered() {
    const q = state.query.trim().toLowerCase();
    const filtered = requests.filter((r) => {
      if (state.project !== "all" && r.project !== state.project) return false;
      if (state.priority !== "all" && r.priority !== state.priority) return false;
      if (q) {
        const hay = [
          r.title,
          r.agency,
          r.what_to_ask,
          r.model_impact,
          r.current_gap,
          ...(r.identifiers || []),
        ]
          .join(" ")
          .toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });

    if (metaEl) {
      metaEl.textContent = `Showing ${filtered.length} of ${requests.length} requests`;
    }
    if (!filtered.length) {
      listEl.innerHTML = `<div class="record-card"><p class="micro-note">No requests match your current filter. Clear the search or select All Projects.</p></div>`;
      return;
    }
    listEl.innerHTML = filtered.map((r) => renderRequestCard(r, projectMap)).join("");
  }

  pillBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      state.project = btn.getAttribute("data-proj") || "all";
      pillBtns.forEach((b) => {
        const active = b === btn;
        b.classList.toggle("is-active", active);
        b.setAttribute("aria-pressed", String(active));
      });
      renderFiltered();
    });
  });

  prioSel?.addEventListener("change", () => {
    state.priority = prioSel.value || "all";
    renderFiltered();
  });

  searchEl?.addEventListener("input", () => {
    state.query = searchEl.value || "";
    renderFiltered();
  });

  rootEl.addEventListener("click", async (ev) => {
    const copyBtn = ev.target.closest?.(".rec-copy-btn");
    if (copyBtn) {
      const id = copyBtn.getAttribute("data-copy-id");
      const item = requestById.get(id);
      if (item && item.draft_request) {
        const ok = await copyText(item.draft_request);
        if (ok) {
          const orig = copyBtn.textContent;
          copyBtn.textContent = "Copied ✓";
          copyBtn.classList.add("is-copied");
          showToast(`Copied PRR text for "${item.title}".`);
          setTimeout(() => {
            copyBtn.textContent = orig;
            copyBtn.classList.remove("is-copied");
          }, 1800);
        } else {
          showToast("Select and copy the wording from the draft box.");
        }
      }
      return;
    }

    const navBtn = ev.target.closest?.("[data-open-project]");
    if (navBtn && typeof onNavigateProject === "function") {
      const projId = navBtn.getAttribute("data-open-project");
      const route = navBtn.getAttribute("data-open-route");
      onNavigateProject(projId, route);
    }
  });

  renderFiltered();
}
