// Unified Short-Form Animated Posts Feed (PFAS, E. coli, & 3D GPU Studies)
// Tufte warm-paper editorial design with lazy deep-dive technical breakdowns.

import { esc } from "./shared.js";
import { renderPfasPage } from "./pfas.js";
import { createEcoliView } from "./ecoli.js";
import { createModels3DView } from "./models_3d.js";

const POSTS_STYLE_ID = "neon-editorial-posts-styles";

function ensurePostsStyles() {
  if (typeof document === "undefined") return;
  if (document.getElementById(POSTS_STYLE_ID)) return;
  const style = document.createElement("style");
  style.id = POSTS_STYLE_ID;
  style.textContent = `
    :where(.posts-page) {
      max-width: 1080px;
      margin: 0 auto;
      padding: 20px 18px 64px 18px;
      color: var(--ink);
    }
    :where(.posts-header) {
      padding-bottom: 14px;
      border-bottom: 1px solid var(--border);
      margin-bottom: 16px;
    }
    :where(.posts-kicker) {
      margin: 0 0 4px 0;
      font-size: 10.8px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.07em;
      color: var(--river);
    }
    :where(.posts-h1) {
      margin: 0 0 6px 0;
      font-size: clamp(21px, 2.8vw, 27px);
      font-weight: 650;
      letter-spacing: -0.015em;
      line-height: 1.2;
      color: var(--ink);
    }
    :where(.posts-lead) {
      margin: 0;
      font-size: 13.8px;
      line-height: 1.5;
      color: var(--ink-secondary);
      max-width: 72ch;
    }
    :where(.posts-nav-wrap) {
      position: sticky;
      top: 0;
      z-index: 20;
      background: rgba(247, 246, 242, 0.96);
      backdrop-filter: blur(4px);
      border-bottom: 1px solid var(--border);
      padding: 10px 0;
      margin: 0 0 18px 0;
    }
    :where(.posts-pill-bar) {
      display: flex;
      gap: 6px;
      overflow-x: auto;
      scrollbar-width: none;
      align-items: center;
    }
    :where(.posts-pill-bar::-webkit-scrollbar) {
      display: none;
    }
    .posts-pill {
      border: 1px solid var(--border-strong);
      background: var(--surface);
      color: var(--ink-secondary);
      border-radius: 999px;
      padding: 5px 12px;
      font-size: 12.2px;
      font-weight: 500;
      white-space: nowrap;
      flex-shrink: 0;
      cursor: pointer;
      transition: background 120ms ease, color 120ms ease, border-color 120ms ease;
    }
    .posts-pill:hover {
      border-color: var(--river);
      color: var(--ink);
    }
    .posts-pill.is-active {
      background: var(--river);
      border-color: var(--river);
      color: #ffffff;
    }
    .posts-pill.is-active:hover {
      background: #234c66;
      border-color: #234c66;
      color: #ffffff;
    }
    :where(.posts-back-bar) {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      margin-bottom: 12px;
    }
    :where(.posts-feed) {
      display: flex;
      flex-direction: column;
      gap: 20px;
    }
    :where(.post-card) {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 16px 18px;
    }
    :where(.post-card-head) {
      display: flex;
      align-items: flex-start;
      justify-content: space-between;
      gap: 10px;
      flex-wrap: wrap;
      margin-bottom: 12px;
      padding-bottom: 10px;
      border-bottom: 1px solid var(--border);
    }
    :where(.post-kicker-row) {
      display: flex;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
      margin-bottom: 4px;
    }
    :where(.post-kicker) {
      font-size: 10.8px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--ink-muted);
    }
    :where(.post-badge) {
      display: inline-block;
      padding: 2px 7px;
      border-radius: 2px;
      font-size: 10.5px;
      font-weight: 600;
      letter-spacing: 0.02em;
      border: 1px solid var(--border);
      background: var(--paper);
      color: var(--ink-secondary);
    }
    :where(.post-badge.is-incident) {
      background: var(--terracotta-soft);
      border-color: rgba(168, 74, 40, 0.32);
      color: var(--terracotta);
    }
    :where(.post-badge.is-study) {
      background: var(--river-soft);
      border-color: rgba(44, 93, 124, 0.32);
      color: var(--river);
    }
    :where(.post-badge.is-resolved) {
      background: var(--moss-soft);
      border-color: rgba(74, 107, 83, 0.32);
      color: var(--moss);
    }
    :where(.post-title) {
      margin: 0;
      font-size: 18.5px;
      font-weight: 650;
      line-height: 1.24;
      letter-spacing: -0.01em;
      color: var(--ink);
    }
    :where(.post-grid) {
      display: grid;
      grid-template-columns: minmax(260px, 380px) minmax(0, 1fr);
      gap: 18px;
      align-items: start;
    }
    :where(.post-media-col) {
      background: var(--paper);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      overflow: hidden;
    }
    :where(.post-video) {
      display: block;
      width: 100%;
      max-height: 460px;
      background: #1a1f1d;
      object-fit: contain;
    }
    :where(.post-media-caption) {
      padding: 6px 10px;
      font-size: 11.2px;
      color: var(--ink-muted);
      border-top: 1px solid var(--border);
      display: flex;
      justify-content: space-between;
      gap: 8px;
      flex-wrap: wrap;
    }
    :where(.post-ecoli-banner) {
      padding: 14px;
      background: var(--paper);
      display: flex;
      flex-direction: column;
      gap: 10px;
    }
    :where(.post-ecoli-svg) {
      display: block;
      width: 100%;
      height: auto;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 2px;
    }
    :where(.post-ecoli-banner-foot) {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      flex-wrap: wrap;
      font-size: 11.5px;
      color: var(--ink-secondary);
    }
    :where(.post-body-col) {
      display: flex;
      flex-direction: column;
      gap: 12px;
      min-width: 0;
    }
    :where(.post-summary) {
      margin: 0;
      font-size: 13.8px;
      line-height: 1.56;
      color: var(--ink-secondary);
    }
    :where(.post-kpi-grid) {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 8px;
    }
    :where(.post-kpi-tile) {
      background: var(--paper);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 9px 11px;
    }
    :where(.post-kpi-val) {
      font-size: 15px;
      font-weight: 700;
      line-height: 1.22;
      color: var(--ink);
    }
    :where(.post-kpi-lbl) {
      margin-top: 2px;
      font-size: 11.2px;
      line-height: 1.35;
      color: var(--ink-muted);
    }
    :where(.post-actions) {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px 10px;
      padding-top: 4px;
    }
    .post-btn-explore {
      background: var(--river);
      border: 1px solid var(--river);
      border-radius: var(--radius);
      color: #ffffff;
      padding: 6px 12px;
      font-size: 12.5px;
      font-weight: 600;
      cursor: pointer;
    }
    .post-btn-explore:hover {
      background: #234c66;
      border-color: #234c66;
      color: #ffffff;
    }
    :where(.post-dl-links) {
      display: inline-flex;
      flex-wrap: wrap;
      gap: 6px 12px;
      align-items: center;
      font-size: 12px;
    }
    :where(.post-details) {
      margin-top: 14px;
      border: 1px solid var(--border);
      border-radius: var(--radius);
      background: var(--paper);
    }
    :where(.post-details > summary) {
      padding: 10px 13px;
      font-size: 12.8px;
      font-weight: 600;
      color: var(--river);
      cursor: pointer;
      list-style: none;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
    }
    :where(.post-details > summary::-webkit-details-marker) {
      display: none;
    }
    :where(.post-details > summary::after) {
      content: "+ Expand";
      font-size: 11.2px;
      font-weight: 600;
      color: var(--ink-muted);
    }
    :where(.post-details[open] > summary::after) {
      content: "− Collapse";
    }
    :where(.post-details-mount) {
      padding: 14px 16px 18px 16px;
      border-top: 1px solid var(--border);
      background: var(--paper);
      overflow-x: auto;
    }
    :where(.posts-m3d-embed .m3d-study-bar) {
      display: none;
    }
    @media (max-width: 820px) {
      :where(.post-grid) {
        grid-template-columns: 1fr;
      }
      :where(.post-video) {
        max-height: 520px;
      }
    }
    @media (max-width: 560px) {
      :where(.posts-page) {
        padding: 14px 12px 48px 12px;
      }
      :where(.post-card) {
        padding: 13px 12px;
      }
      :where(.post-kpi-grid) {
        grid-template-columns: 1fr;
      }
    }
  `;
  document.head.appendChild(style);
}

const POST_ITEMS = [
  {
    slug: "pfas",
    pillLabel: "Airport PFAS",
    kicker: "Jackson Hole Airport · 1979–2036",
    badges: [
      { text: "Verified Incident", cls: "is-incident" },
      { text: "3D GPU Study", cls: "is-study" },
    ],
    title: "Airport PFAS Plume (1979–2036)",
    summary:
      "Historic FAA-mandated AFFF firefighting foam testing on the Pinedale outwash terrace left a PFOS plume traveling ~37.9 ft/day WSW→SSW before deflecting west around West Gros Ventre Butte toward South Park — clear of Downtown Jackson. Open testing ended in 2022 and AFFF was purged in Oct 2023 (replaced with F3 foam), while airport-funded residential point-of-entry GAC/RO filtration keeps treated tap water at non-detect (ND).",
    kpis: [
      { val: "11 / 11", lbl: "USGS-geolocated JAC wells verified" },
      { val: "37.9 ft/day", lbl: "Calibrated L2 outwash pore velocity" },
      { val: "10 / 15 > 4 ppt", lbl: "Sep 2025 raw PFOS (0/15 PFOA)" },
      { val: "ND (Post-Filter)", lbl: "Airport-funded residential tap water" },
    ],
    media: {
      kind: "video",
      mp4: "./media/jac_pfas_plume.mp4",
      gif: "./media/jac_pfas_plume.gif",
      poster: "./media/jac_pfas_poster.png",
      caption: "58-year 50 m GPU 3D Spatial-K + 2M-particle RWPT+IST animation (1979–2036)",
      mp4DownloadName: "jac_pfas_plume_1979_2036.mp4",
      gifDownloadName: "jac_pfas_plume_1979_2036.gif",
    },
    exploreOpts: {
      contaminants: ["pfas"],
      focusArea: "all",
      center: [-110.755, 43.575],
      zoom: 12,
    },
    detailsLabel: "Full Verification & Technical Breakdown (3-Way Comparison, Well Table & Timeline)",
  },
  {
    slug: "ecoli",
    pillLabel: "Town E. coli",
    kicker: "Town of Jackson · PWSID WY5600213 · Sep 2026",
    badges: [
      { text: "Verified Incident", cls: "is-incident" },
      { text: "Interactive Diagnostic", cls: "is-study" },
    ],
    title: "Town of Jackson Sept 2026 E. coli Boil Water Advisory",
    summary:
      "An untreated municipal production well on the National Elk Refuge that had been sitting idle for ~14 days returned an E. coli-positive raw-water sample, triggering a mandatory 44-hour EPA Ground Water Rule boil advisory for 24,760 residents. Continuous chlorine disinfection in the town distribution system remained intact throughout the event, and repeat cleared samples confirmed zero illnesses and no aquifer-wide contamination.",
    kpis: [
      { val: "44 Hours", lbl: "Boil water advisory duration" },
      { val: "24,760", lbl: "Population served (WY5600213)" },
      { val: "0", lbl: "Confirmed illnesses reported" },
      { val: "~14 Days", lbl: "Idle borehole column before sampling" },
    ],
    media: {
      kind: "ecoli-banner",
    },
    exploreOpts: {
      contaminants: ["ecoli"],
      focusArea: "flat_creek",
      center: [-110.7449, 43.4815],
      zoom: 14,
    },
    detailsLabel: "Full Interactive 4-Pathway Simulator, WSEO Wellfield Table & 44-Hour Timeline",
  },
  {
    slug: "fish-creek",
    pillLabel: "Fish Creek N",
    kicker: "West Bank & Wilson · 1995–2036",
    badges: [
      { text: "3D GPU Study", cls: "is-study" },
      { text: "Source-Tagged", cls: "is-resolved" },
    ],
    title: "West Bank & Fish Creek Nitrogen (1995–2036)",
    summary:
      "A 3D source-tagged nitrogen transport model separates 30 years of West Bank groundwater loading across unsewered septic systems, TVWSD and APWSD Class V UIC injection wells, golf courses, and residential lawns. Comparing 2036 Baseline (A) against 2036 Mitigated (B) shows septic conversion and UIC upgrades cut added groundwater nitrogen inflow to Fish Creek by 40.9% and reduce wells exceeding 0.5 mg/L by 61.4%.",
    kpis: [
      { val: "31,122 lb/yr", lbl: "2036A added GW N to Fish Creek" },
      { val: "−40.9%", lbl: "2036B added N load reduction" },
      { val: "−61.4%", lbl: "Wells > 0.5 mg/L cut (236 → 91)" },
      { val: "302 Wells", lbl: "Wilson alluvial wells tracked" },
    ],
    media: {
      kind: "video",
      mp4: "./media/fish_creek_n.mp4",
      gif: "./media/fish_creek_n.gif",
      poster: "./media/fish_creek_n_2026.png",
      caption: "42-year 3D GPU source-tagged NO₃-N simulation (1995 Q1 → 2036 Q4 A/B fork)",
      mp4DownloadName: "fish_creek_nitrogen_3d_gpu.mp4",
      gifDownloadName: "fish_creek_nitrogen_3d_gpu.gif",
    },
    exploreOpts: {
      contaminants: ["nitrate"],
      focusArea: "fish_creek",
    },
    detailsLabel: "Full Verification & Technical Breakdown (Source Attribution, 2036 A/B & Wilson Wells)",
  },
  {
    slug: "south-park",
    pillLabel: "South Park N & NH₃",
    kicker: "South Park & Flat Creek · 1990–2036",
    badges: [
      { text: "3D GPU Study", cls: "is-study" },
      { text: "Coupled Reactive", cls: "is-incident" },
    ],
    title: "South Park Nitrate & WWTP Ammonia (1990–2036)",
    summary:
      "Coupled 3D reactive transport tracks both septic nitrate buildup and Town of Jackson WWTP unlined lagoon ammonia seepage (NH₄⁺ → NO₃⁻ nitrification). The model reproduces the three-decade raw groundwater climb at Pub Place (2.45 → 14.8 mg/L NO₃-N by Mar 2024) and O Bar B (6.1 mg/L), contrasted directly against the sewered Rafter J control subdivision.",
    kpis: [
      { val: "14.8 mg/L", lbl: "Pub Place raw GW obs (Mar 2024)" },
      { val: "6.1 mg/L", lbl: "O Bar B raw GW obs (Sep 2024)" },
      { val: "50 m · 2.0M", lbl: "Grid & reactive RWPT particles" },
      { val: "1990–2036", lbl: "188-quarter coupled simulation" },
    ],
    media: {
      kind: "video",
      mp4: "./media/south_park_n.mp4",
      gif: "./media/south_park_n.gif",
      poster: "./media/south_park_n_2026.png",
      caption: "Coupled Markov NH₄⁺→NO₃⁻ nitrification & septic buildup in South Park (50 m)",
      mp4DownloadName: "south_park_nitrate_ammonia_3d_gpu.mp4",
      gifDownloadName: "south_park_nitrate_ammonia_3d_gpu.gif",
    },
    exploreOpts: {
      contaminants: ["nitrate", "ammonia"],
      focusArea: "flat_creek",
    },
    detailsLabel: "Full Verification & Technical Breakdown (Pub Place Calibration, WWTP & Controls)",
  },
  {
    slug: "jackson-benzene",
    pillLabel: "Jackson Benzene",
    kicker: "Downtown Jackson · 25 m 3D GPU Model",
    badges: [
      { text: "Verified Incident", cls: "is-incident" },
      { text: "3D GPU Study", cls: "is-study" },
    ],
    title: "Downtown Jackson Benzene & Construction Dewatering",
    summary:
      "A 25 m 3D GPU dewatering hydraulics and 2M-particle benzene transport model evaluates the historic Former Teton Texaco / Mogul smear zone (~1,040 ppb shallow groundwater) along North Cache and Flat Creek under 0, 150, and 400 GPM construction dewatering. Nearby Wilson Gas (Station 22, Facility 0-001098) reached WDEQ regulatory resolution in 2024 and is tracked alongside open downtown LUST sites.",
    kpis: [
      { val: "~1,040 ppb", lbl: "Smear-zone shallow L1 peak" },
      { val: "0 / 150 / 400", lbl: "GPM dewatering scenarios tested" },
      { val: "25 m · 100%", lbl: "Transport grid & mass closure" },
      { val: "Resolved 2024", lbl: "Wilson Gas (Station 22) closure" },
    ],
    media: {
      kind: "video",
      mp4: "./media/jackson_benzene.mp4",
      gif: "./media/jackson_benzene.gif",
      poster: "./media/jackson_benzene_dewater_2026.png",
      caption: "25 m downtown benzene plume under 0, 150, and 400 GPM dewatering",
      mp4DownloadName: "jackson_benzene_dewatering_3d_gpu.mp4",
      gifDownloadName: "jackson_benzene_dewatering_3d_gpu.gif",
    },
    exploreOpts: {
      contaminants: ["benzene"],
      focusArea: "jackson",
    },
    detailsLabel: "Full Verification & Technical Breakdown (0/150/400 GPM Budget & Receptor Table)",
  },
];

const POST_BY_SLUG = Object.fromEntries(POST_ITEMS.map((p) => [p.slug, p]));

function normalizePostSlug(rawSlug) {
  const s = String(rawSlug || "").trim().toLowerCase();
  if (!s || s === "all") return "all";
  if (s === "pfas" || s === "jac-pfas" || s === "airport-pfas") return "pfas";
  if (s === "ecoli" || s === "e-coli" || s === "town-water" || s === "town-ecoli") return "ecoli";
  if (s === "fish-creek" || s === "fish_creek" || s === "west-bank") return "fish-creek";
  if (s === "south-park" || s === "south_park" || s === "wwtp") return "south-park";
  if (s === "jackson-benzene" || s === "jackson_benzene" || s === "benzene") return "jackson-benzene";
  return POST_BY_SLUG[s] ? s : "all";
}

function renderEcoliBannerHtml() {
  return `
    <div class="post-ecoli-banner">
      <svg class="post-ecoli-svg" viewBox="0 0 420 236" role="img" aria-label="Town of Jackson Sept 2026 E. coli advisory diagnostic summary">
        <rect x="0" y="0" width="420" height="236" fill="#ffffff" />
        <text x="16" y="24" font-size="10" font-weight="700" fill="#2c5d7c" letter-spacing="0.8">EPA GROUND WATER RULE DIAGNOSTIC · SEP 2026</text>
        <text x="16" y="42" font-size="13" font-weight="600" fill="#1d2320">Why a 44-Hr Boil Advisory Occurred While Tap Water Stayed Safe</text>
        <line x1="16" y1="52" x2="404" y2="52" stroke="#d8d5cd" stroke-width="1" />

        <!-- Step 1 -->
        <rect x="16" y="66" width="118" height="72" rx="3" fill="#f7f6f2" stroke="#9e6b24" stroke-width="1.2" />
        <text x="24" y="83" font-size="9.5" font-weight="700" fill="#9e6b24">1. IDLE BOREHOLE</text>
        <text x="24" y="99" font-size="10.5" font-weight="600" fill="#1d2320">Elk Refuge Well</text>
        <text x="24" y="114" font-size="9.5" fill="#434a46">Idle ~14 days prior</text>
        <text x="24" y="128" font-size="9.5" fill="#434a46">to raw sampling</text>

        <!-- Arrow 1->2 -->
        <line x1="134" y1="102" x2="150" y2="102" stroke="#5a625e" stroke-width="1.4" />
        <polygon points="150,98 156,102 150,106" fill="#5a625e" />

        <!-- Step 2 -->
        <rect x="156" y="66" width="118" height="72" rx="3" fill="#fbf0eb" stroke="#a84a28" stroke-width="1.2" />
        <text x="164" y="83" font-size="9.5" font-weight="700" fill="#a84a28">2. RAW GWR TAP</text>
        <text x="164" y="99" font-size="10.5" font-weight="600" fill="#1d2320">Pre-Chlorine Hit</text>
        <text x="164" y="114" font-size="9.5" fill="#434a46">EPA rule triggers</text>
        <text x="164" y="128" font-size="9.5" fill="#434a46">44-hr boil notice</text>

        <!-- Arrow 2->3 -->
        <line x1="274" y1="102" x2="290" y2="102" stroke="#5a625e" stroke-width="1.4" />
        <polygon points="290,98 296,102 290,106" fill="#5a625e" />

        <!-- Step 3 -->
        <rect x="296" y="66" width="108" height="72" rx="3" fill="#eef4f0" stroke="#4a6b53" stroke-width="1.2" />
        <text x="304" y="83" font-size="9.5" font-weight="700" fill="#4a6b53">3. CL₂ BARRIER</text>
        <text x="304" y="99" font-size="10.5" font-weight="600" fill="#1d2320">Treated Taps</text>
        <text x="304" y="114" font-size="9.5" fill="#434a46">Active Cl₂ residual</text>
        <text x="304" y="128" font-size="9.5" fill="#434a46">0 illnesses</text>

        <!-- Bottom summary bar -->
        <rect x="16" y="154" width="388" height="66" rx="3" fill="#f7f6f2" stroke="#d8d5cd" stroke-width="1" />
        <text x="26" y="173" font-size="10" font-weight="700" fill="#1d2320">4 Interactive Pathways Available Below:</text>
        <text x="26" y="190" font-size="9.6" fill="#434a46">A. Ambient Aquifer · B. Pumping Cone (GWUDI) · C. Idle Borehole &amp; Purge · D. Raw Tap + Cl₂</text>
        <text x="26" y="207" font-size="9.4" fill="#5a625e">Adjust idle days, pump rate, purge volumes, chlorine residual, and creek distance live.</text>
      </svg>
      <div class="post-ecoli-banner-foot">
        <span>Interactive SVG + real-time hydraulic/chlorine model</span>
        <button type="button" class="btn-action btn-action-sm" data-open-ecoli-details="1">
          Open Interactive Simulator ↓
        </button>
      </div>
    </div>
  `;
}

function renderPostCardHtml(post) {
  const badgesHtml = post.badges
    .map((b) => `<span class="post-badge ${esc(b.cls)}">${esc(b.text)}</span>`)
    .join("");

  const kpisHtml = post.kpis
    .map(
      (k) => `
      <div class="post-kpi-tile">
        <div class="post-kpi-val num">${esc(k.val)}</div>
        <div class="post-kpi-lbl">${esc(k.lbl)}</div>
      </div>`
    )
    .join("");

  const mediaHtml =
    post.media.kind === "video"
      ? `
        <video
          class="post-video"
          controls
          playsinline
          preload="metadata"
          poster="${esc(post.media.poster)}"
          data-post-video="${esc(post.slug)}"
        >
          <source src="${esc(post.media.mp4)}" type="video/mp4">
        </video>
        <div class="post-media-caption">
          <span>${esc(post.media.caption)}</span>
        </div>
      `
      : renderEcoliBannerHtml();

  const downloadLinksHtml =
    post.media.kind === "video"
      ? `
        <span class="post-dl-links">
          <a href="${esc(post.media.mp4)}" download="${esc(post.media.mp4DownloadName)}">Download MP4</a>
          <span aria-hidden="true">·</span>
          <a href="${esc(post.media.gif)}" download="${esc(post.media.gifDownloadName)}">Download GIF</a>
        </span>
      `
      : "";

  return `
    <article class="post-card" data-post-card="${esc(post.slug)}">
      <header class="post-card-head">
        <div>
          <div class="post-kicker-row">
            <span class="post-kicker">${esc(post.kicker)}</span>
            ${badgesHtml}
          </div>
          <h2 class="post-title">${esc(post.title)}</h2>
        </div>
      </header>

      <div class="post-grid">
        <div class="post-media-col">
          ${mediaHtml}
        </div>
        <div class="post-body-col">
          <p class="post-summary num">${esc(post.summary)}</p>
          <div class="post-kpi-grid">
            ${kpisHtml}
          </div>
          <div class="post-actions">
            <button
              type="button"
              class="post-btn-explore"
              data-post-explore="${esc(post.slug)}"
            >Open in Explorer →</button>
            ${downloadLinksHtml}
          </div>
        </div>
      </div>

      <details class="post-details" data-post-details="${esc(post.slug)}">
        <summary>${esc(post.detailsLabel)}</summary>
        <div class="post-details-mount" data-post-mount="${esc(post.slug)}">
          <p class="micro-note">Expand to load full verification tables and methodology…</p>
        </div>
      </details>
    </article>
  `;
}

export function createPostsView(
  rootEl,
  {
    loadPfasStory = null,
    loadMf6Pfas3d = null,
    loadGpuPfas3d = null,
    loadEcoliStory = null,
    loadGpuFishCreek = null,
    loadGpuSouthPark = null,
    loadGpuJacksonBenzene = null,
    onOpenExplore = null,
    onOpenWiki = null,
    onPostChange = null,
  } = {}
) {
  const state = {
    initialized: false,
    isActive: false,
    activeSlug: "all",
    loadedDetails: new Set(),
    loadingDetails: new Set(),
    ecoliInstance: null,
    modelsInstances: {},
  };

  function pauseAllVideos(exceptSlug = null) {
    if (!rootEl) return;
    rootEl.querySelectorAll("video").forEach((vid) => {
      if (exceptSlug) {
        const card = vid.closest("[data-post-card]");
        if (card && card.getAttribute("data-post-card") === exceptSlug) return;
      }
      try {
        vid.pause();
      } catch {
        // ignore
      }
    });
  }

  function syncEcoliActive() {
    if (!state.ecoliInstance) return;
    const ecoliDetails = rootEl?.querySelector('details[data-post-details="ecoli"]');
    const ecoliCard = rootEl?.querySelector('[data-post-card="ecoli"]');
    const visible =
      state.isActive &&
      Boolean(ecoliDetails?.open) &&
      Boolean(ecoliCard && !ecoliCard.classList.contains("is-hidden"));
    state.ecoliInstance.setActive(visible);
  }

  async function mountBreakdown(slug) {
    if (!rootEl || state.loadedDetails.has(slug) || state.loadingDetails.has(slug)) return;
    const mountEl = rootEl.querySelector(`[data-post-mount="${slug}"]`);
    if (!mountEl) return;

    state.loadingDetails.add(slug);
    mountEl.innerHTML = `<p class="micro-note">Loading full verification &amp; technical breakdown…</p>`;

    try {
      if (slug === "pfas") {
        const [story, mf6Data, gpuData] = await Promise.all([
          typeof loadPfasStory === "function" ? loadPfasStory().catch(() => null) : null,
          typeof loadMf6Pfas3d === "function" ? loadMf6Pfas3d().catch(() => null) : null,
          typeof loadGpuPfas3d === "function" ? loadGpuPfas3d().catch(() => null) : null,
        ]);
        const post = POST_BY_SLUG.pfas;
        renderPfasPage(mountEl, story, {
          mf6Data,
          gpuData,
          onExploreSimulation: () => {
            if (typeof onOpenExplore === "function") onOpenExplore({ ...post.exploreOpts });
          },
        });
        state.loadedDetails.add(slug);
      } else if (slug === "ecoli") {
        const post = POST_BY_SLUG.ecoli;
        state.ecoliInstance = createEcoliView(mountEl, {
          loadEcoliStory,
          onInspectWellfield: () => {
            if (typeof onOpenExplore === "function") {
              onOpenExplore({
                ...post.exploreOpts,
                showWells: true,
                zoom: 15,
              });
            }
          },
          onOpenFlatCreekSection: () => {
            if (typeof onOpenExplore === "function") {
              onOpenExplore({
                contaminants: ["ecoli"],
                focusArea: "flat_creek",
                openCrossSection: true,
                transectPreset: "jackson_flat_creek",
              });
            }
          },
          onTestEcoliPlume: () => {
            if (typeof onOpenExplore === "function") {
              onOpenExplore({
                ...post.exploreOpts,
                dropPlume: true,
              });
            }
          },
        });
        await state.ecoliInstance.init();
        state.loadedDetails.add(slug);
        syncEcoliActive();
      } else if (slug === "fish-creek" || slug === "south-park" || slug === "jackson-benzene") {
        const post = POST_BY_SLUG[slug];
        mountEl.classList.add("posts-m3d-embed");
        const view = createModels3DView(mountEl, {
          loadGpuFishCreek,
          loadGpuSouthPark,
          loadGpuJacksonBenzene,
          onExploreSimulation: () => {
            if (typeof onOpenExplore === "function") onOpenExplore({ ...post.exploreOpts });
          },
        });
        state.modelsInstances[slug] = view;
        view.selectStudy(slug, { notifyParent: false });
        view.setActive(true);
        state.loadedDetails.add(slug);
      }
    } catch (err) {
      mountEl.innerHTML = `
        <div class="card-flat" style="padding:12px 14px;border-left:3px solid var(--amber);">
          <p class="briefing-p" style="margin:0 0 8px 0;">
            <strong>Technical breakdown data not hosted on this preview.</strong>
            Generated calibration JSONs (<code>data/</code>) are excluded from the GitHub code repository.
          </p>
          <button type="button" class="btn-action btn-action-sm" data-post-wiki="how-it-works">
            Read How the Model Works →
          </button>
        </div>
      `;
    } finally {
      state.loadingDetails.delete(slug);
    }
  }

  function applyFilterDom() {
    if (!rootEl || !state.initialized) return;
    const slug = state.activeSlug;

    rootEl.querySelectorAll("[data-posts-pill]").forEach((btn) => {
      const val = btn.getAttribute("data-posts-pill");
      const active = val === slug;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-pressed", String(active));
    });

    const backBar = rootEl.querySelector("#posts-back-bar");
    if (backBar) {
      backBar.classList.toggle("is-hidden", slug === "all");
    }

    rootEl.querySelectorAll("[data-post-card]").forEach((card) => {
      const cardSlug = card.getAttribute("data-post-card");
      const show = slug === "all" || cardSlug === slug;
      card.classList.toggle("is-hidden", !show);
      if (!show) {
        card.querySelectorAll("video").forEach((v) => {
          try {
            v.pause();
          } catch {
            // ignore
          }
        });
      }
    });

    syncEcoliActive();
  }

  function init() {
    if (state.initialized || !rootEl) return;
    ensurePostsStyles();

    const pillsHtml = [
      `<button type="button" class="posts-pill is-active" data-posts-pill="all" aria-pressed="true">All Posts</button>`,
      ...POST_ITEMS.map(
        (p) =>
          `<button type="button" class="posts-pill" data-posts-pill="${esc(p.slug)}" aria-pressed="false">${esc(p.pillLabel)}</button>`
      ),
    ].join("");

    rootEl.innerHTML = `
      <div class="posts-page">
        <header class="posts-header">
          <p class="posts-kicker">Short-Form Animated Explainers · Teton County Groundwater</p>
          <h1 class="posts-h1">Story Posts &amp; Verified Studies</h1>
          <p class="posts-lead">
            Phone-first animated explainers for five key Teton County water studies and incidents. Watch the
            short-form summary, jump straight to that layer in the 112-Year Explorer, or expand the technical
            breakdown for full calibration and verification tables.
          </p>
        </header>

        <nav class="posts-nav-wrap" aria-label="Filter story posts">
          <div class="posts-pill-bar" role="group" aria-label="Story post selector">
            ${pillsHtml}
          </div>
        </nav>

        <div id="posts-back-bar" class="posts-back-bar is-hidden">
          <button type="button" class="btn-link" data-posts-pill="all">← Back to All Posts</button>
          <span class="micro-note">Focused story view</span>
        </div>

        <div class="posts-feed">
          ${POST_ITEMS.map(renderPostCardHtml).join("")}
        </div>
      </div>
    `;

    rootEl.addEventListener("click", (ev) => {
      const pillBtn = ev.target.closest?.("[data-posts-pill]");
      if (pillBtn) {
        const nextSlug = pillBtn.getAttribute("data-posts-pill") || "all";
        selectPost(nextSlug, { notifyParent: true });
        return;
      }

      const exploreBtn = ev.target.closest?.("[data-post-explore]");
      if (exploreBtn) {
        const slug = exploreBtn.getAttribute("data-post-explore");
        const post = POST_BY_SLUG[slug];
        if (post && typeof onOpenExplore === "function") {
          onOpenExplore({ ...post.exploreOpts });
        }
        return;
      }

      const wikiBtn = ev.target.closest?.("[data-post-wiki]");
      if (wikiBtn && typeof onOpenWiki === "function") {
        onOpenWiki(wikiBtn.getAttribute("data-post-wiki") || "how-it-works");
        return;
      }

      const openEcoliBtn = ev.target.closest?.("[data-open-ecoli-details]");
      if (openEcoliBtn) {
        const det = rootEl.querySelector('details[data-post-details="ecoli"]');
        if (det) {
          det.open = true;
          mountBreakdown("ecoli");
          det.scrollIntoView?.({ behavior: "smooth", block: "nearest" });
        }
      }
    });

    // Graceful fallback when static/media/*.mp4 is excluded (e.g. GitHub Pages code-only preview)
    rootEl.querySelectorAll(".post-media-col video").forEach((vid) => {
      const showMediaMissing = () => {
        const col = vid.closest(".post-media-col");
        if (!col || col.dataset.mediaFallback === "1") return;
        col.dataset.mediaFallback = "1";
        col.innerHTML = `
          <div class="card-flat" style="padding:18px 16px;border-left:4px solid var(--amber);background:#f5f2ea;">
            <p class="doc-kicker" style="margin:0 0 4px 0;color:var(--amber);">Static Code Preview</p>
            <p class="briefing-p" style="margin:0 0 10px 0;font-size:12.6px;">
              Rendered story animations (<code>static/media/</code>) are excluded from the GitHub repository to keep it lightweight.
              Read the full model physics, diagrams, and pollutant calibration data in the explainer.
            </p>
            <button type="button" class="btn-action btn-action-sm" data-post-wiki="how-it-works">
              Read How the Model Works →
            </button>
          </div>
        `;
      };
      vid.addEventListener("error", showMediaMissing);
      vid.querySelectorAll("source").forEach((src) => src.addEventListener("error", showMediaMissing));
    });

    rootEl.querySelectorAll("details[data-post-details]").forEach((det) => {
      det.addEventListener("toggle", () => {
        const slug = det.getAttribute("data-post-details");
        if (!slug) return;
        if (det.open) {
          mountBreakdown(slug);
          if (slug === "ecoli") syncEcoliActive();
        } else {
          det.querySelectorAll("video").forEach((v) => {
            try {
              v.pause();
            } catch {
              // ignore
            }
          });
          if (slug === "ecoli") syncEcoliActive();
        }
      });
    });

    state.initialized = true;
    applyFilterDom();
  }

  function selectPost(slug, { notifyParent = false } = {}) {
    const normalized = normalizePostSlug(slug);
    state.activeSlug = normalized;
    if (notifyParent && typeof onPostChange === "function") {
      onPostChange(normalized);
    }
    if (!state.initialized && state.isActive) {
      init();
    } else if (state.initialized) {
      applyFilterDom();
    }
  }

  function setActive(active) {
    state.isActive = Boolean(active);
    if (!state.isActive) {
      pauseAllVideos();
      syncEcoliActive();
      Object.values(state.modelsInstances).forEach((inst) => inst?.setActive?.(false));
      return;
    }
    if (!state.initialized) {
      init();
    } else {
      applyFilterDom();
    }
    Object.entries(state.modelsInstances).forEach(([slug, inst]) => {
      const det = rootEl?.querySelector(`details[data-post-details="${slug}"]`);
      const visible =
        Boolean(det?.open) && (state.activeSlug === "all" || state.activeSlug === slug);
      inst?.setActive?.(visible);
    });
  }

  function getActivePost() {
    return state.activeSlug;
  }

  function destroy() {
    setActive(false);
    state.ecoliInstance?.destroy?.();
    Object.values(state.modelsInstances).forEach((inst) => inst?.destroy?.());
    state.ecoliInstance = null;
    state.modelsInstances = {};
    state.loadedDetails.clear();
    state.loadingDetails.clear();
    state.initialized = false;
  }

  return {
    setActive,
    selectPost,
    init,
    getActivePost,
    destroy,
  };
}
