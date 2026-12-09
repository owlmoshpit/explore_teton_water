// Clean Sidebar Wiki Shell for Teton County Water Explorer
// Lazy-loads and delegates to briefing, actions, risks, records, methodology, and deploy pages.

import { esc } from "./shared.js";
import { renderBriefing } from "./briefing.js";
import { renderActionsPage } from "./actions.js";
import { renderRisksPage } from "./risks.js";
import { renderRecordsPage } from "./records.js";
import { renderWikiMethodologyPage } from "./wiki_methodology.js";
import { renderHowItWorksPage } from "./how_it_works.js";
import { renderDeployPage } from "./deploy.js";

const WIKI_STYLE_ID = "neon-editorial-wiki-styles";

function ensureWikiStyles() {
  if (typeof document === "undefined") return;
  if (document.getElementById(WIKI_STYLE_ID)) return;
  const style = document.createElement("style");
  style.id = WIKI_STYLE_ID;
  style.textContent = `
    :where(.wiki-shell) {
      max-width: 1180px;
      margin: 0 auto;
      padding: 20px 18px 64px 18px;
      display: grid;
      grid-template-columns: 236px minmax(0, 1fr);
      gap: 24px;
      align-items: start;
      color: var(--ink);
    }
    :where(.wiki-sidebar) {
      position: sticky;
      top: 16px;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 12px 10px;
    }
    :where(.wiki-sidebar-kicker) {
      margin: 0 0 8px 8px;
      font-size: 10.5px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.07em;
      color: var(--ink-muted);
    }
    :where(.wiki-toc-list) {
      list-style: none;
      margin: 0;
      padding: 0;
      display: flex;
      flex-direction: column;
      gap: 3px;
    }
    .wiki-toc-btn {
      width: 100%;
      text-align: left;
      background: transparent;
      border: 1px solid transparent;
      border-radius: var(--radius);
      padding: 8px 10px;
      cursor: pointer;
      display: flex;
      flex-direction: column;
      gap: 2px;
      transition: background 120ms ease, border-color 120ms ease, color 120ms ease;
    }
    .wiki-toc-btn:hover {
      background: var(--paper);
      border-color: var(--border);
    }
    .wiki-toc-btn.is-active {
      background: var(--river-soft);
      border-color: rgba(44, 93, 124, 0.36);
    }
    :where(.wiki-toc-title) {
      font-size: 12.8px;
      font-weight: 600;
      color: var(--ink);
      line-height: 1.25;
    }
    .wiki-toc-btn.is-active .wiki-toc-title {
      color: var(--river);
    }
    :where(.wiki-toc-sub) {
      font-size: 11px;
      color: var(--ink-muted);
      line-height: 1.3;
    }
    :where(.wiki-mobile-nav) {
      display: none;
    }
    :where(.wiki-main) {
      min-width: 0;
      max-width: 880px;
      width: 100%;
    }
    :where(.wiki-breadcrumb) {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      flex-wrap: wrap;
      padding-bottom: 10px;
      margin-bottom: 14px;
      border-bottom: 1px solid var(--border);
      font-size: 12px;
      color: var(--ink-muted);
    }
    :where(.wiki-crumb-trail) {
      display: flex;
      align-items: center;
      gap: 6px;
    }
    :where(.wiki-crumb-current) {
      color: var(--ink);
      font-weight: 600;
    }
    :where(.wiki-section-panel) {
      min-width: 0;
    }
    :where(.wiki-footer-nav) {
      margin-top: 32px;
      padding-top: 14px;
      border-top: 1px solid var(--border);
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      flex-wrap: wrap;
    }
    @media (max-width: 759px) {
      :where(.wiki-shell) {
        grid-template-columns: 1fr;
        gap: 12px;
        padding: 12px 12px 48px 12px;
      }
      :where(.wiki-sidebar) {
        display: none;
      }
      :where(.wiki-mobile-nav) {
        display: flex;
        gap: 6px;
        overflow-x: auto;
        scrollbar-width: none;
        padding: 4px 0 8px 0;
        border-bottom: 1px solid var(--border);
        position: sticky;
        top: 0;
        z-index: 20;
        background: rgba(247, 246, 242, 0.96);
      }
      :where(.wiki-mobile-nav::-webkit-scrollbar) {
        display: none;
      }
      .wiki-mobile-pill {
        border: 1px solid var(--border-strong);
        background: var(--surface);
        color: var(--ink-secondary);
        border-radius: 999px;
        padding: 5px 11px;
        font-size: 12px;
        font-weight: 500;
        white-space: nowrap;
        flex-shrink: 0;
        cursor: pointer;
      }
      .wiki-mobile-pill.is-active {
        background: var(--river);
        border-color: var(--river);
        color: #ffffff;
      }
    }
  `;
  document.head.appendChild(style);
}

const WIKI_SECTIONS = [
  {
    id: "how-it-works",
    title: "How the Model Works",
    shortTitle: "How It Works",
    subtitle: "Plain-English guide & technical spec",
  },
  {
    id: "briefing",
    title: "Watershed Briefing",
    shortTitle: "Briefing",
    subtitle: "Sub-watersheds, TCD & USGS studies",
  },
  {
    id: "actions",
    title: "POWJH Actions Performed",
    shortTitle: "POWJH Actions",
    subtitle: "Programs, advocacy & 990 trajectory",
  },
  {
    id: "risks",
    title: "Risks Identified (68)",
    shortTitle: "Risks (68)",
    subtitle: "Documented risks & map links",
  },
  {
    id: "records",
    title: "Public Records & Data Requests",
    shortTitle: "Public Records",
    subtitle: "Copy-ready W.S. § 16-4-201 drafts",
  },
  {
    id: "methodology",
    title: "3D Model Methodology & Sources",
    shortTitle: "3D Methodology",
    subtitle: "Verified vs. estimated & calibration",
  },
  {
    id: "deploy",
    title: "Static Deployment Playbook",
    shortTitle: "Deploy",
    subtitle: "Architecture & CDN bundle inventory",
  },
];

const SECTION_BY_ID = Object.fromEntries(WIKI_SECTIONS.map((s) => [s.id, s]));

const SCENARIO_TO_EXPLORE = {
  jac_pfas: {
    contaminants: ["pfas"],
    focusArea: "all",
    center: [-110.755, 43.575],
    zoom: 12,
  },
  tvwsd_uic: {
    contaminants: ["nitrate"],
    focusArea: "fish_creek",
  },
  apwsd_uic: {
    contaminants: ["nitrate"],
    focusArea: "fish_creek",
  },
  wilson_septic: {
    contaminants: ["nitrate"],
    focusArea: "wilson_fall_creek",
  },
  pub_place: {
    contaminants: ["nitrate", "ammonia"],
    focusArea: "flat_creek",
  },
  wwtp_lagoon: {
    contaminants: ["ammonia", "nitrate"],
    focusArea: "flat_creek",
  },
  mogul_benzene: {
    contaminants: ["benzene"],
    focusArea: "jackson",
  },
  wilson_gas: {
    contaminants: ["benzene"],
    focusArea: "wilson_fall_creek",
    center: [-110.876, 43.4979],
    zoom: 15,
  },
  elk_refuge_ecoli: {
    contaminants: ["ecoli"],
    focusArea: "flat_creek",
    center: [-110.7449, 43.4815],
    zoom: 14,
  },
};

function normalizeSectionId(rawId) {
  const s = String(rawId || "").trim().toLowerCase();
  if (SECTION_BY_ID[s]) return s;
  if (s === "data-requests" || s === "prr" || s === "public-records") return "records";
  if (s === "sources" || s === "model" || s === "methods" || s === "calibration") return "methodology";
  if (s === "deployment" || s === "hosting") return "deploy";
  return "briefing";
}

function mapTargetToExploreOpts(target) {
  if (!target || typeof target !== "object") return {};
  const opts = {};
  if (target.id) opts.focusArea = target.id;
  if (target.center) opts.center = target.center;
  if (target.zoom != null) opts.zoom = target.zoom;
  if (target.bbox) opts.bbox = target.bbox;
  if (target.lat != null && target.lon != null) {
    opts.center = [target.lon, target.lat];
  }
  return opts;
}

function scenarioToExploreOpts(scenarioId, meta = {}) {
  const base = SCENARIO_TO_EXPLORE[scenarioId] || {};
  return {
    ...base,
    scenarioId,
    variantId: meta?.variantId || null,
    riskId: meta?.riskId || null,
  };
}

export function createWikiView(
  rootEl,
  {
    loadBriefing = null,
    loadDocsSynthesis = null,
    loadRiskSimulations = null,
    loadPublicRecordsGuide = null,
    loadValleySummary = null,
    loadDeployManifest = null,
    onOpenExplore = null,
    onOpenPost = null,
    onSectionChange = null,
  } = {}
) {
  const state = {
    initialized: false,
    isActive: false,
    activeSection: "briefing",
    loadedSections: new Set(),
    loadingSections: new Set(),
  };

  function handleExplore(opts = {}) {
    if (typeof onOpenExplore === "function") {
      onOpenExplore(opts);
    }
  }

  function handleNavigateRecordProject(projectId, route) {
    const pid = String(projectId || "").toLowerCase();
    if (pid === "pfas") {
      if (typeof onOpenPost === "function") onOpenPost("pfas");
      return;
    }
    if (pid === "fish_creek" || pid === "fish-creek") {
      if (typeof onOpenPost === "function") onOpenPost("fish-creek");
      return;
    }
    if (pid === "south_park" || pid === "south-park") {
      if (typeof onOpenPost === "function") onOpenPost("south-park");
      return;
    }
    if (pid === "jackson_benzene" || pid === "jackson-benzene") {
      if (typeof onOpenPost === "function") onOpenPost("jackson-benzene");
      return;
    }
    if (pid === "ecoli") {
      if (typeof onOpenPost === "function") onOpenPost("ecoli");
      return;
    }
    if (pid === "wilson_gas") {
      handleExplore({
        contaminants: ["benzene"],
        focusArea: "wilson_fall_creek",
        center: [-110.876, 43.4979],
        zoom: 15,
        showSources: true,
      });
      return;
    }
    if (pid === "subsurface") {
      handleExplore({ focusArea: "all", openCrossSection: true });
      return;
    }

    const r = String(route || "");
    if (r.startsWith("#models/")) {
      const slug = r.slice("#models/".length);
      if (typeof onOpenPost === "function") onOpenPost(slug);
      return;
    }
    if (r === "#pfas" || r === "#ecoli") {
      if (typeof onOpenPost === "function") onOpenPost(r.slice(1));
      return;
    }
    handleExplore({});
  }

  async function ensureSectionLoaded(sectionId) {
    if (!rootEl || state.loadedSections.has(sectionId) || state.loadingSections.has(sectionId)) {
      return;
    }
    const panel = rootEl.querySelector(`[data-wiki-panel="${sectionId}"]`);
    if (!panel) return;

    state.loadingSections.add(sectionId);
    panel.innerHTML = `<p class="micro-note">Loading ${esc(SECTION_BY_ID[sectionId]?.title || sectionId)}…</p>`;

    try {
      if (sectionId === "briefing") {
        const data = typeof loadBriefing === "function" ? await loadBriefing() : null;
        renderBriefing(panel, data, {
          onViewOnMap: (target) => handleExplore(mapTargetToExploreOpts(target)),
        });
      } else if (sectionId === "actions") {
        const data = typeof loadDocsSynthesis === "function" ? await loadDocsSynthesis() : null;
        renderActionsPage(panel, data, {
          onViewOnMap: (target) => handleExplore(mapTargetToExploreOpts(target)),
        });
      } else if (sectionId === "risks") {
        const [data, simData] = await Promise.all([
          typeof loadDocsSynthesis === "function" ? loadDocsSynthesis() : null,
          typeof loadRiskSimulations === "function" ? loadRiskSimulations().catch(() => null) : null,
        ]);
        renderRisksPage(panel, data, {
          onViewOnMap: (target) => handleExplore(mapTargetToExploreOpts(target)),
          riskToScenarioMap: simData?.risk_index || null,
          onSimulateRisk: (scenarioId, meta) => handleExplore(scenarioToExploreOpts(scenarioId, meta)),
        });
      } else if (sectionId === "records") {
        const guide =
          typeof loadPublicRecordsGuide === "function" ? await loadPublicRecordsGuide() : null;
        renderRecordsPage(panel, guide, {
          onNavigateProject: handleNavigateRecordProject,
        });
      } else if (sectionId === "how-it-works") {
        const summaryData =
          typeof loadValleySummary === "function" ? await loadValleySummary().catch(() => null) : null;
        renderHowItWorksPage(panel, summaryData, {
          onOpenExplore: handleExplore,
          onOpenWikiSection: (sec) => selectSection(sec, { notifyParent: true }),
        });
      } else if (sectionId === "methodology") {
        const summaryData =
          typeof loadValleySummary === "function" ? await loadValleySummary().catch(() => null) : null;
        renderWikiMethodologyPage(panel, summaryData, {
          onOpenExplore: handleExplore,
          onOpenRecords: () => selectSection("records", { notifyParent: true }),
        });
      } else if (sectionId === "deploy") {
        const manifest =
          typeof loadDeployManifest === "function" ? await loadDeployManifest() : null;
        renderDeployPage(panel, manifest);
      }

      state.loadedSections.add(sectionId);
    } catch (err) {
      const secTitle = SECTION_BY_ID[sectionId]?.title || sectionId;
      panel.innerHTML = `
        <div class="card-flat" style="padding:16px 18px;border-left:4px solid var(--amber);">
          <p class="doc-kicker" style="margin:0 0 4px 0;color:var(--amber);">Static Code Preview · Data Not Hosted Here</p>
          <h3 style="margin:0 0 6px 0;font-size:16px;color:var(--ink);">${esc(secTitle)} requires the generated <code>data/</code> bundle</h3>
          <p class="briefing-p" style="margin:0 0 12px 0;">
            Large normalized agency datasets (<code>data/</code>) and story videos (<code>static/media/</code>) are excluded from the GitHub repository to keep it lightweight.
            To view this section with full records, run locally (<code>python3 server.py</code>) or deploy the exported static Spaces bundle.
          </p>
          <div style="display:flex;flex-wrap:wrap;gap:8px;align-items:center;">
            <button type="button" class="btn-action btn-action-sm" data-wiki-nav="how-it-works">Read How the Model Works →</button>
            <button type="button" class="btn-link" data-wiki-nav="methodology">3D Model Methodology</button>
            <button type="button" class="btn-link" data-wiki-retry="${esc(sectionId)}">Retry</button>
          </div>
          <p class="micro-note" style="margin:10px 0 0 0;">Detail: ${esc(err?.message || "dataset unavailable")}</p>
        </div>
      `;
    } finally {
      state.loadingSections.delete(sectionId);
    }
  }

  function syncDom() {
    if (!rootEl || !state.initialized) return;
    const active = state.activeSection;
    const secMeta = SECTION_BY_ID[active] || WIKI_SECTIONS[0];
    const idx = WIKI_SECTIONS.findIndex((s) => s.id === active);
    const prevSec = idx > 0 ? WIKI_SECTIONS[idx - 1] : null;
    const nextSec = idx >= 0 && idx < WIKI_SECTIONS.length - 1 ? WIKI_SECTIONS[idx + 1] : null;

    rootEl.querySelectorAll("[data-wiki-nav]").forEach((btn) => {
      const id = btn.getAttribute("data-wiki-nav");
      const isAct = id === active;
      btn.classList.toggle("is-active", isAct);
      btn.setAttribute("aria-current", isAct ? "page" : "false");
    });

    rootEl.querySelectorAll("[data-wiki-panel]").forEach((panel) => {
      const id = panel.getAttribute("data-wiki-panel");
      panel.classList.toggle("is-hidden", id !== active);
    });

    const crumbEl = rootEl.querySelector("#wiki-crumb-current");
    if (crumbEl) crumbEl.textContent = secMeta.title;

    const footEl = rootEl.querySelector("#wiki-footer-nav");
    if (footEl) {
      footEl.innerHTML = `
        <div>
          ${
            prevSec
              ? `<button type="button" class="btn-link" data-wiki-nav="${esc(prevSec.id)}">← ${esc(prevSec.title)}</button>`
              : ""
          }
        </div>
        <div>
          ${
            nextSec
              ? `<button type="button" class="btn-link" data-wiki-nav="${esc(nextSec.id)}">${esc(nextSec.title)} →</button>`
              : ""
          }
        </div>
      `;
    }
  }

  function renderShell() {
    if (state.initialized || !rootEl) return;
    ensureWikiStyles();

    const sidebarItems = WIKI_SECTIONS.map(
      (s) => `
        <li>
          <button type="button" class="wiki-toc-btn" data-wiki-nav="${esc(s.id)}">
            <span class="wiki-toc-title">${esc(s.title)}</span>
            <span class="wiki-toc-sub">${esc(s.subtitle)}</span>
          </button>
        </li>`
    ).join("");

    const mobilePills = WIKI_SECTIONS.map(
      (s) =>
        `<button type="button" class="wiki-mobile-pill" data-wiki-nav="${esc(s.id)}">${esc(s.shortTitle)}</button>`
    ).join("");

    const panelsHtml = WIKI_SECTIONS.map(
      (s) => `<div class="wiki-section-panel is-hidden" data-wiki-panel="${esc(s.id)}"></div>`
    ).join("");

    rootEl.innerHTML = `
      <div class="wiki-shell">
        <nav class="wiki-mobile-nav" aria-label="Wiki sections">
          ${mobilePills}
        </nav>

        <aside class="wiki-sidebar" aria-label="Research Wiki table of contents">
          <div class="wiki-sidebar-kicker">Research Wiki</div>
          <ul class="wiki-toc-list">
            ${sidebarItems}
          </ul>
        </aside>

        <div class="wiki-main">
          <div class="wiki-breadcrumb" aria-label="Breadcrumb">
            <div class="wiki-crumb-trail">
              <span>Wiki</span>
              <span aria-hidden="true">/</span>
              <span id="wiki-crumb-current" class="wiki-crumb-current">Watershed Briefing</span>
            </div>
            <button type="button" class="btn-link" data-wiki-open-explore="1">Open 112-Year Explorer →</button>
          </div>

          ${panelsHtml}

          <nav id="wiki-footer-nav" class="wiki-footer-nav" aria-label="Adjacent wiki sections"></nav>
        </div>
      </div>
    `;

    rootEl.addEventListener("click", (ev) => {
      const navBtn = ev.target.closest?.("[data-wiki-nav]");
      if (navBtn) {
        const nextId = navBtn.getAttribute("data-wiki-nav");
        if (nextId) {
          selectSection(nextId, { notifyParent: true });
          const scroller = rootEl.closest(".view-doc, .view-briefing, .view-wiki") || rootEl;
          if (typeof scroller.scrollTop === "number") scroller.scrollTop = 0;
        }
        return;
      }

      const retryBtn = ev.target.closest?.("[data-wiki-retry]");
      if (retryBtn) {
        const secId = retryBtn.getAttribute("data-wiki-retry");
        if (secId) ensureSectionLoaded(secId);
        return;
      }

      const exploreBtn = ev.target.closest?.("[data-wiki-open-explore]");
      if (exploreBtn) {
        handleExplore({});
        return;
      }

      const ecoliLink = ev.target.closest?.('a[href="#ecoli"]');
      if (ecoliLink && typeof onOpenPost === "function") {
        ev.preventDefault();
        onOpenPost("ecoli");
      }
    });

    state.initialized = true;
    syncDom();
  }

  function selectSection(sectionId, { notifyParent = false } = {}) {
    const next = normalizeSectionId(sectionId);
    state.activeSection = next;
    if (notifyParent && typeof onSectionChange === "function") {
      onSectionChange(next);
    }
    if (state.isActive) {
      if (!state.initialized) renderShell();
      syncDom();
      ensureSectionLoaded(next);
    } else if (state.initialized) {
      syncDom();
    }
  }

  function setActive(active) {
    state.isActive = Boolean(active);
    if (!state.isActive) return;
    if (!state.initialized) renderShell();
    syncDom();
    ensureSectionLoaded(state.activeSection);
  }

  function getActiveSection() {
    return state.activeSection;
  }

  return {
    setActive,
    selectSection,
    getActiveSection,
  };
}
