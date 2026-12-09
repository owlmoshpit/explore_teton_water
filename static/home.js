// Home Page for Teton County Water Explorer (Tufte warm-paper editorial style)

import { esc, fmtNum } from "./shared.js";

const HOME_STYLE_ID = "neon-editorial-home-styles";

function ensureHomeStyles() {
  if (typeof document === "undefined") return;
  if (document.getElementById(HOME_STYLE_ID)) return;
  const style = document.createElement("style");
  style.id = HOME_STYLE_ID;
  style.textContent = `
    :where(.home-page) {
      max-width: 1080px;
      margin: 0 auto;
      padding: 28px 20px 64px 20px;
      color: var(--ink);
    }
    :where(.home-hero) {
      padding-bottom: 22px;
      border-bottom: 1px solid var(--border);
      margin-bottom: 22px;
    }
    :where(.home-kicker) {
      margin: 0 0 8px 0;
      font-size: 11px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      color: var(--river);
    }
    :where(.home-title) {
      margin: 0 0 10px 0;
      font-size: clamp(26px, 3.6vw, 36px);
      font-weight: 650;
      letter-spacing: -0.02em;
      line-height: 1.14;
      color: var(--ink);
      text-wrap: balance;
    }
    :where(.home-lead) {
      margin: 0 0 18px 0;
      max-width: 72ch;
      font-size: 15px;
      line-height: 1.58;
      color: var(--ink-secondary);
    }
    :where(.home-cta-row) {
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      align-items: center;
    }
    .home-btn-primary {
      background: var(--river);
      border: 1px solid var(--river);
      border-radius: var(--radius);
      color: #ffffff;
      padding: 8px 15px;
      font-size: 13px;
      font-weight: 600;
      cursor: pointer;
      transition: background 120ms ease, border-color 120ms ease;
    }
    .home-btn-primary:hover {
      background: #234c66;
      border-color: #234c66;
      color: #ffffff;
    }
    .home-btn-secondary {
      background: var(--surface);
      border: 1px solid var(--border-strong);
      border-radius: var(--radius);
      color: var(--ink);
      padding: 8px 14px;
      font-size: 13px;
      font-weight: 500;
      cursor: pointer;
      transition: background 120ms ease, border-color 120ms ease;
    }
    .home-btn-secondary:hover {
      background: var(--surface-subtle);
      border-color: var(--river);
      color: var(--river);
    }
    :where(.home-kpi-strip) {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 10px;
      margin-bottom: 28px;
    }
    :where(.home-kpi-card) {
      background: var(--surface);
      border: 1px solid var(--border);
      border-top: 2px solid var(--river);
      border-radius: var(--radius);
      padding: 12px 14px;
    }
    :where(.home-kpi-val) {
      font-size: 17px;
      font-weight: 700;
      line-height: 1.2;
      color: var(--ink);
      letter-spacing: -0.01em;
    }
    :where(.home-kpi-lbl) {
      margin-top: 4px;
      font-size: 11.8px;
      line-height: 1.38;
      color: var(--ink-muted);
    }
    :where(.home-section) {
      margin-bottom: 30px;
    }
    :where(.home-section-head) {
      display: flex;
      align-items: baseline;
      justify-content: space-between;
      gap: 12px;
      flex-wrap: wrap;
      padding-bottom: 6px;
      border-bottom: 1px solid var(--border);
      margin-bottom: 14px;
    }
    :where(.home-section-title) {
      margin: 0;
      font-size: 15.5px;
      font-weight: 600;
      color: var(--ink);
    }
    :where(.home-section-sub) {
      margin: 0;
      font-size: 12.2px;
      color: var(--ink-muted);
    }
    :where(.home-highlights-grid) {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 14px;
    }
    :where(.home-story-card) {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      overflow: hidden;
      display: flex;
      flex-direction: column;
    }
    :where(.home-story-media) {
      position: relative;
      background: var(--surface-subtle);
      border-bottom: 1px solid var(--border);
      aspect-ratio: 16 / 10;
      overflow: hidden;
    }
    :where(.home-story-media.is-missing) {
      display: flex;
      align-items: center;
      justify-content: center;
      padding: 16px;
      text-align: center;
      background: #efede7;
    }
    :where(.home-story-missing-note) {
      font-size: 11.8px;
      color: var(--ink-muted);
      line-height: 1.45;
      max-width: 28ch;
    }
    :where(.home-preview-banner) {
      margin: 0 0 18px 0;
      padding: 11px 14px;
      background: #f5f2ea;
      border: 1px solid rgba(158, 107, 36, 0.32);
      border-left: 4px solid var(--amber);
      border-radius: var(--radius);
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 10px 14px;
      font-size: 12.6px;
      color: var(--ink-secondary);
      line-height: 1.45;
    }
    :where(.home-story-img) {
      display: block;
      width: 100%;
      height: 100%;
      object-fit: cover;
    }
    :where(.home-story-kicker-row) {
      display: flex;
      align-items: center;
      gap: 6px;
    }
    :where(.home-story-tag) {
      display: inline-block;
      background: var(--paper);
      border: 1px solid var(--border);
      border-radius: 2px;
      padding: 2px 7px;
      font-size: 10.5px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--river);
      line-height: 1.3;
    }
    :where(.home-story-body) {
      padding: 12px 15px 14px 15px;
      display: flex;
      flex-direction: column;
      flex: 1;
      gap: 7px;
    }
    :where(.home-story-title) {
      margin: 0;
      font-size: 15.5px;
      font-weight: 650;
      line-height: 1.25;
      color: var(--ink);
    }
    :where(.home-story-desc) {
      margin: 0;
      font-size: 13px;
      line-height: 1.5;
      color: var(--ink-secondary);
      flex: 1;
    }
    :where(.home-story-actions) {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      padding-top: 6px;
      border-top: 1px solid var(--border);
      margin-top: 4px;
    }
    :where(.home-do-grid) {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 12px;
    }
    :where(.home-do-card) {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 14px 15px;
      display: flex;
      flex-direction: column;
      gap: 7px;
    }
    :where(.home-do-step) {
      font-size: 10.5px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--river);
    }
    :where(.home-do-title) {
      margin: 0;
      font-size: 14px;
      font-weight: 600;
      color: var(--ink);
      line-height: 1.3;
    }
    :where(.home-do-text) {
      margin: 0;
      font-size: 12.8px;
      line-height: 1.5;
      color: var(--ink-secondary);
      flex: 1;
    }
    :where(.home-do-foot) {
      margin-top: 4px;
    }
    :where(.home-transparency) {
      background: var(--surface);
      border: 1px solid var(--border);
      border-left: 3px solid var(--amber);
      border-radius: var(--radius);
      padding: 14px 16px;
    }
    :where(.home-transparency-title) {
      margin: 0 0 6px 0;
      font-size: 13.5px;
      font-weight: 650;
      color: var(--ink);
    }
    :where(.home-transparency-text) {
      margin: 0 0 10px 0;
      font-size: 13px;
      line-height: 1.52;
      color: var(--ink-secondary);
    }
    :where(.home-transparency-links) {
      display: flex;
      flex-wrap: wrap;
      gap: 8px 16px;
      align-items: center;
    }
    @media (max-width: 900px) {
      :where(.home-kpi-strip) {
        grid-template-columns: repeat(2, minmax(0, 1fr));
      }
      :where(.home-do-grid) {
        grid-template-columns: 1fr;
      }
    }
    @media (max-width: 720px) {
      :where(.home-page) {
        padding: 18px 14px 48px 14px;
      }
      :where(.home-highlights-grid) {
        grid-template-columns: 1fr;
      }
    }
    @media (max-width: 480px) {
      :where(.home-kpi-strip) {
        grid-template-columns: 1fr;
      }
    }
  `;
  document.head.appendChild(style);
}

const HIGHLIGHT_CARDS = [
  {
    id: "pfas",
    tag: "PFAS · 1979–2036",
    title: "Airport PFAS Plume (1979–2036)",
    image: "./media/jac_pfas_3way_2026_today.png",
    alt: "Jackson Hole Airport PFAS 3-way model comparison for 2026",
    summary:
      "11/11 JAC wells verified against USGS SIR 2013-5184, outwash underflow modeling past West Gros Ventre Butte, and airport-funded residential filtration maintaining non-detect (ND) tap water.",
    exploreOpts: {
      contaminants: ["pfas"],
      focusArea: "all",
      center: [-110.755, 43.575],
      zoom: 12,
    },
    postSlug: "pfas",
  },
  {
    id: "fish-creek",
    tag: "Nitrate · West Bank",
    title: "West Bank & Fish Creek Nitrogen",
    image: "./media/fish_creek_n_2026.png",
    alt: "West Bank and Fish Creek 3D groundwater nitrogen concentration map for 2026",
    summary:
      "Source-tagged nitrogen across TVWSD and APWSD Class V UICs, 30 years of unsewered septic buildout, golf and residential lawn loading, and a 2036 mitigation scenario.",
    exploreOpts: {
      contaminants: ["nitrate"],
      focusArea: "fish_creek",
    },
    postSlug: "fish-creek",
  },
  {
    id: "south-park",
    tag: "Nitrate & NH₃ · South Park",
    title: "South Park Nitrate & WWTP Ammonia",
    image: "./media/south_park_n_2026.png",
    alt: "South Park nitrate and WWTP ammonia 3D groundwater model for 2026",
    summary:
      "Three-decade Pub Place nitrate climb (2.45 → 14.8 mg/L raw groundwater), unlined Town WWTP lagoon ammonia seepage and nitrification, contrasted with the sewered Rafter J control corridor.",
    exploreOpts: {
      contaminants: ["nitrate", "ammonia"],
      focusArea: "flat_creek",
    },
    postSlug: "south-park",
  },
  {
    id: "jackson-benzene",
    tag: "Benzene · Downtown Jackson",
    title: "Downtown Jackson Benzene & Dewatering",
    image: "./media/jackson_benzene_dewater_2026.png",
    alt: "Downtown Jackson benzene plume and active construction dewatering model for 2026",
    summary:
      "Former Teton Texaco smear zone (1,040 ppb shallow groundwater), Wilson Gas (Resolved 2024), and 150–400 GPM construction dewatering hydraulic capture response.",
    exploreOpts: {
      contaminants: ["benzene"],
      focusArea: "jackson",
    },
    postSlug: "jackson-benzene",
  },
];

function extractSummaryMetrics(summary) {
  const s = summary && typeof summary === "object" ? summary : {};
  const counts = s.counts || s.harvest || s.inventory || {};
  const hq = s.harvest_qa && typeof s.harvest_qa === "object" ? s.harvest_qa : {};
  const history = Array.isArray(s.annual_history_1915_2026)
    ? s.annual_history_1915_2026
    : Array.isArray(s.annual_history_1996_2026)
      ? s.annual_history_1996_2026
      : [];
  const firstHist = history.length ? history[0] : null;
  const lastHist = history.length ? history[history.length - 1] : null;

  const startYear = Number(firstHist?.year ?? s.start_year ?? s.year_min ?? s.years?.[0] ?? 1915);
  const endYear = Number(
    lastHist?.year ??
      s.end_year ??
      s.year_max ??
      (Array.isArray(s.years) ? s.years[s.years.length - 1] : 2026)
  );
  const spanYears =
    Number.isFinite(startYear) && Number.isFinite(endYear) && endYear >= startYear
      ? Math.max(1, endYear - startYear + 1)
      : 112;

  const datedWells = Number(
    lastHist?.wseo_wells_total ??
      counts.dated_wells ??
      counts.wseo_dated_wells ??
      s.dated_wells ??
      5847
  );
  const contaminantCount = Array.isArray(s.quantization)
    ? s.quantization.length
    : Array.isArray(s.contaminants)
      ? s.contaminants.length
      : Number(counts.contaminants ?? s.contaminant_count ?? 6);
  const lustOpen = Number(lastHist?.lust_open_count ?? counts.lust_open ?? 6);
  const lustResolved = Number(lastHist?.lust_resolved_count ?? counts.lust_resolved ?? 46);
  const lustCount =
    lastHist && (lastHist.lust_open_count != null || lastHist.lust_resolved_count != null)
      ? lustOpen + lustResolved
      : Number(counts.lust ?? counts.lust_sites ?? counts.wdeq_lust ?? 52);
  const uicCount = Number(
    hq.uic_dedup_raw_to_clean?.clean_facilities ??
      counts.uic ??
      counts.uic_sites ??
      counts.wdeq_uic ??
      36
  );

  return {
    yearsText: `${spanYears} Years (${startYear}–${endYear})`,
    wellsText: `${fmtNum(datedWells, 0)} Dated Wells`,
    layersText: `${fmtNum(contaminantCount, 0)} Contaminant Layers`,
    sitesText: `${fmtNum(lustCount, 0)} Valley LUSTs · ${fmtNum(uicCount, 0)} UICs`,
    sitesSub: `${fmtNum(lustOpen, 0)} open / ${fmtNum(lustResolved, 0)} resolved LUSTs, plus 7 VRPs & 6 WYPDES outfalls`,
  };
}

export function renderHomePage(
  rootEl,
  { summary = null, dataUnavailable = false, onOpenExplore = null, onOpenPost = null, onOpenWiki = null } = {}
) {
  if (!rootEl) return;
  ensureHomeStyles();

  const metrics = extractSummaryMetrics(summary);

  const cardsHtml = HIGHLIGHT_CARDS.map(
    (card, idx) => `
      <article class="home-story-card" data-home-card="${esc(card.id)}">
        <div class="home-story-media">
          <img
            class="home-story-img"
            src="${esc(card.image)}"
            alt="${esc(card.alt)}"
            loading="lazy"
          >
        </div>
        <div class="home-story-body">
          <div class="home-story-kicker-row">
            <span class="home-story-tag">${esc(card.tag)}</span>
          </div>
          <h3 class="home-story-title">${esc(card.title)}</h3>
          <p class="home-story-desc num">${esc(card.summary)}</p>
          <div class="home-story-actions">
            <button
              type="button"
              class="btn-action btn-action-sm"
              data-home-explore-idx="${idx}"
            >Inspect in Explorer</button>
            <button
              type="button"
              class="home-btn-secondary btn-action-sm"
              data-home-post="${esc(card.postSlug)}"
            >Watch Post</button>
          </div>
        </div>
      </article>
    `
  ).join("");

  rootEl.innerHTML = `
    <div class="home-page">
      <header class="home-hero">
        <p class="home-kicker">JACKSON HOLE &amp; TETON COUNTY · 1915–2026 GROUNDWATER ATLAS</p>
        <h1 class="home-title">Teton County Water Explorer</h1>
        <p class="home-lead">
          An open hydrogeologic atlas combining 112 years of verified WDEQ, EPA, USGS, and WSEO public records
          with historical USGS Snake River hydrology and a calibrated 6-layer 3D GPU groundwater flow and contaminant
          transport model across Jackson Hole. Inspect plumes year by year, slice subsurface cross-sections, watch
          short-form incident explainers, or copy ready-to-file public records requests.
        </p>
        <div class="home-cta-row">
          <button type="button" class="home-btn-primary" data-home-action="explore-all">
            Open 1915–2026 Explorer →
          </button>
          <button type="button" class="home-btn-secondary" data-home-action="watch-posts">
            Watch Story Posts
          </button>
          <button type="button" class="home-btn-secondary" data-home-wiki="how-it-works">
            How the Model Works
          </button>
          <button type="button" class="home-btn-secondary" data-home-action="browse-wiki">
            Browse Research Wiki
          </button>
        </div>
      </header>

      ${
        dataUnavailable
          ? `<div class="home-preview-banner" role="status">
              <div>
                <strong>Static code preview:</strong> Large 3D plume binaries (<code>data/</code>) and story videos (<code>static/media/</code>) are excluded from this GitHub repository. The <strong>How the Model Works</strong> explainer and 3D methodology work in full here.
              </div>
              <button type="button" class="btn-action btn-action-sm" data-home-wiki="how-it-works">
                Read How the Model Works →
              </button>
            </div>`
          : ""
      }

      <section class="home-kpi-strip num" aria-label="Atlas key figures">
        <div class="home-kpi-card">
          <div class="home-kpi-val">${esc(metrics.yearsText)}</div>
          <div class="home-kpi-lbl">Annual valley-wide groundwater timeline</div>
        </div>
        <div class="home-kpi-card">
          <div class="home-kpi-val">${esc(metrics.wellsText)}</div>
          <div class="home-kpi-lbl">WSEO permitted wells with priority dates &amp; depths</div>
        </div>
        <div class="home-kpi-card">
          <div class="home-kpi-val">${esc(metrics.layersText)}</div>
          <div class="home-kpi-lbl">PFAS, Nitrate, Ammonia, Benzene, Pesticides / Turf &amp; E. coli</div>
        </div>
        <div class="home-kpi-card">
          <div class="home-kpi-val">${esc(metrics.sitesText)}</div>
          <div class="home-kpi-lbl">${esc(metrics.sitesSub)}</div>
        </div>
      </section>

      <section class="home-section" aria-labelledby="home-highlights-heading">
        <div class="home-section-head">
          <h2 id="home-highlights-heading" class="home-section-title">Calibrated 3D Plume Studies</h2>
          <p class="home-section-sub">Inspect each plume live in the Explorer or watch the animated story post</p>
        </div>
        <div class="home-highlights-grid">
          ${cardsHtml}
        </div>
      </section>

      <section class="home-section" aria-labelledby="home-do-heading">
        <div class="home-section-head">
          <h2 id="home-do-heading" class="home-section-title">What You Can Do</h2>
          <p class="home-section-sub">Three ways to explore Teton County groundwater records and models</p>
        </div>
        <div class="home-do-grid">
          <article class="home-do-card">
            <span class="home-do-step">01 · Explorer</span>
            <h3 class="home-do-title">Interactive 112-Year Explorer + Cross-Sections</h3>
            <p class="home-do-text">
              Toggle contaminant layers, scrub annual groundwater transport from 1915 to 2026, inspect individual
              wells and regulatory sources, and draw a valley transect on tablet or desktop.
            </p>
            <div class="home-do-foot">
              <button type="button" class="btn-link" data-home-action="explore-all">Open Explorer →</button>
            </div>
          </article>

          <article class="home-do-card">
            <span class="home-do-step">02 · Story Posts</span>
            <h3 class="home-do-title">Short-Form Story Posts</h3>
            <p class="home-do-text">
              Phone-first animated explainers for Airport PFAS, Town of Jackson E. coli, West Bank Fish Creek
              nitrogen, South Park nitrate and ammonia, and Downtown Jackson benzene.
            </p>
            <div class="home-do-foot">
              <button type="button" class="btn-link" data-home-action="posts-all">View All Posts →</button>
            </div>
          </article>

          <article class="home-do-card">
            <span class="home-do-step">03 · Research Wiki</span>
            <h3 class="home-do-title">Research Wiki &amp; Public Records Guide</h3>
            <p class="home-do-text">
              Watershed Briefing, POWJH Actions Performed, 68 Identified Risks, copy-ready WDEQ Public Records
              Requests, and full 3D model calibration methodology.
            </p>
            <div class="home-do-foot">
              <button type="button" class="btn-link" data-home-action="browse-wiki">Open Wiki →</button>
            </div>
          </article>
        </div>
      </section>

      <aside class="home-transparency" aria-label="Verified versus estimated data note">
        <h2 class="home-transparency-title">Verified Records vs. Estimated Screening Layers</h2>
        <p class="home-transparency-text">
          Every map layer separates <strong>verified regulatory records</strong> (WDEQ LUST, VRP, Class V UIC,
          WYPDES, JAC PFAS monitoring, and calibrated 3D sub-models) from <strong>estimated screening proxies</strong>
          (WSEO well-date unsewered septic buildout, tank-age UST screening, golf/turf loading, and shallow water-table
          vulnerability). Use the Explorer&rsquo;s <em>Verified Only</em> toggle at any time to filter out screening
          estimates, or inspect exact coordinates and calibration tables in the Wiki.
        </p>
        <div class="home-transparency-links">
          <button type="button" class="btn-action btn-action-sm" data-home-wiki="methodology">
            3D Model Methodology &amp; Sources →
          </button>
          <button type="button" class="btn-link" data-home-wiki="records">
            Public Records &amp; WDEQ Data Requests →
          </button>
        </div>
      </aside>
    </div>
  `;

  // Graceful image fallback (replaces missing media/*.png cleanly on code-only GitHub Pages preview)
  rootEl.querySelectorAll(".home-story-img").forEach((img) => {
    img.addEventListener("error", () => {
      const wrap = img.closest(".home-story-media");
      if (!wrap || wrap.classList.contains("is-missing")) return;
      wrap.classList.add("is-missing");
      img.remove();
      const note = document.createElement("div");
      note.className = "home-story-missing-note";
      note.textContent = "Preview image hosted with the static media bundle (excluded from GitHub code preview).";
      wrap.appendChild(note);
    });
  });

  // Event delegation
  rootEl.onclick = (ev) => {
    const target = ev.target.closest?.("button");
    if (!target) return;

    const action = target.getAttribute("data-home-action");
    if (action === "explore-all") {
      if (typeof onOpenExplore === "function") onOpenExplore({});
      return;
    }
    if (action === "watch-posts") {
      if (typeof onOpenPost === "function") onOpenPost("pfas");
      return;
    }
    if (action === "posts-all") {
      if (typeof onOpenPost === "function") onOpenPost("all");
      return;
    }
    if (action === "browse-wiki") {
      if (typeof onOpenWiki === "function") onOpenWiki("briefing");
      return;
    }

    const exploreIdx = target.getAttribute("data-home-explore-idx");
    if (exploreIdx !== null) {
      const card = HIGHLIGHT_CARDS[Number(exploreIdx)];
      if (card && typeof onOpenExplore === "function") {
        onOpenExplore({ ...card.exploreOpts });
      }
      return;
    }

    const postSlug = target.getAttribute("data-home-post");
    if (postSlug) {
      if (typeof onOpenPost === "function") onOpenPost(postSlug);
      return;
    }

    const wikiSec = target.getAttribute("data-home-wiki");
    if (wikiSec) {
      if (typeof onOpenWiki === "function") onOpenWiki(wikiSec);
    }
  };
}
