// How the Groundwater Model Works — Two-Part Guide
// Part I: Plain-English Layperson Explainer with Custom SVG Visuals
// Part II: Technical Reference for Hydrogeologists & Environmental Consultants (MODFLOW 6 / PEST++ / RWPT)

import { esc, fmtNum } from "./shared.js";

const HIW_STYLE_ID = "powjh-how-it-works-styles";

function ensureHowItWorksStyles() {
  if (typeof document === "undefined") return;
  if (document.getElementById(HIW_STYLE_ID)) return;
  const style = document.createElement("style");
  style.id = HIW_STYLE_ID;
  style.textContent = `
    :where(.hiw-page) {
      color: var(--ink);
    }
    :where(.hiw-jump-bar) {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 10px 12px;
      margin: 14px 0 20px 0;
      padding: 10px 12px;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
    }
    :where(.hiw-jump-tabs) {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
    }
    .hiw-jump-btn {
      padding: 6px 12px;
      border-radius: var(--radius);
      border: 1px solid var(--border-strong);
      background: var(--paper);
      color: var(--ink);
      font-size: 12.2px;
      font-weight: 600;
      cursor: pointer;
      transition: background 120ms ease, border-color 120ms ease, color 120ms ease;
    }
    .hiw-jump-btn:hover {
      background: var(--river-soft);
      border-color: var(--river);
      color: var(--river);
    }
    .hiw-jump-btn.is-primary {
      background: var(--river);
      border-color: var(--river);
      color: #ffffff;
    }
    .hiw-jump-btn.is-primary:hover {
      background: #224b66;
      border-color: #224b66;
      color: #ffffff;
    }
    :where(.hiw-part-banner) {
      margin: 26px 0 14px 0;
      padding: 14px 16px;
      background: var(--surface);
      border: 1px solid var(--border);
      border-left: 4px solid var(--river);
      border-radius: var(--radius);
    }
    :where(.hiw-part-banner.is-tech) {
      margin-top: 38px;
      border-left-color: #3f4b56;
      background: #f2f1ec;
    }
    :where(.hiw-part-kicker) {
      margin: 0 0 4px 0;
      font-size: 10.5px;
      font-weight: 700;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      color: var(--river);
    }
    :where(.hiw-part-banner.is-tech .hiw-part-kicker) {
      color: #3f4b56;
    }
    :where(.hiw-part-title) {
      margin: 0 0 4px 0;
      font-size: 19px;
      font-weight: 700;
      color: var(--ink);
      line-height: 1.25;
    }
    :where(.hiw-part-sub) {
      margin: 0;
      font-size: 13px;
      color: var(--ink-secondary);
      line-height: 1.48;
    }
    :where(.hiw-two-col) {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 12px;
      margin: 12px 0 16px 0;
    }
    :where(.hiw-card) {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 13px 14px;
    }
    :where(.hiw-card.is-accent-river) {
      border-top: 2px solid var(--river);
    }
    :where(.hiw-card.is-accent-amber) {
      border-top: 2px solid var(--amber);
    }
    :where(.hiw-card.is-accent-moss) {
      border-top: 2px solid var(--moss);
    }
    :where(.hiw-card.is-accent-terra) {
      border-top: 2px solid var(--terracotta);
    }
    :where(.hiw-card-kicker) {
      font-size: 10.5px;
      font-weight: 700;
      letter-spacing: 0.06em;
      text-transform: uppercase;
      color: var(--ink-muted);
      margin: 0 0 4px 0;
    }
    :where(.hiw-card h4) {
      margin: 0 0 6px 0;
      font-size: 14px;
      font-weight: 650;
      color: var(--ink);
    }
    :where(.hiw-card p, .hiw-card li) {
      font-size: 12.6px;
      line-height: 1.52;
      color: var(--ink-secondary);
    }
    :where(.hiw-card p) {
      margin: 0;
    }
    :where(.hiw-card ul) {
      margin: 6px 0 0 0;
      padding-left: 18px;
    }
    :where(.hiw-card li) {
      margin-bottom: 4px;
    }
    :where(.hiw-figure) {
      margin: 14px 0 18px 0;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 12px 14px 10px 14px;
    }
    :where(.hiw-figure-title) {
      margin: 0 0 8px 0;
      font-size: 12.8px;
      font-weight: 650;
      color: var(--ink);
    }
    :where(.hiw-svg-wrap) {
      width: 100%;
      overflow-x: auto;
      -webkit-overflow-scrolling: touch;
    }
    :where(.hiw-svg-wrap svg) {
      display: block;
      width: 100%;
      height: auto;
      min-width: 540px;
    }
    :where(.hiw-figcaption) {
      margin-top: 8px;
      padding-top: 7px;
      border-top: 1px solid var(--border);
      font-size: 11.6px;
      color: var(--ink-muted);
      line-height: 1.45;
    }
    :where(.hiw-species-grid) {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 10px;
      margin: 12px 0 16px 0;
    }
    :where(.hiw-species-card) {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 10px 12px;
    }
    :where(.hiw-species-head) {
      display: flex;
      align-items: center;
      gap: 7px;
      margin-bottom: 5px;
    }
    :where(.hiw-swatch) {
      width: 10px;
      height: 10px;
      border-radius: 2px;
      flex-shrink: 0;
    }
    :where(.hiw-species-name) {
      font-size: 12.8px;
      font-weight: 650;
      color: var(--ink);
    }
    :where(.hiw-species-meta) {
      font-size: 11px;
      color: var(--ink-muted);
      margin-bottom: 4px;
    }
    :where(.hiw-species-body) {
      margin: 0;
      font-size: 12px;
      color: var(--ink-secondary);
      line-height: 1.45;
    }
    :where(.hiw-swatch-demo) {
      display: inline-block;
      width: 28px;
      height: 12px;
      border-radius: 2px;
      vertical-align: middle;
      margin-right: 6px;
      border: 1px solid rgba(26, 33, 39, 0.24);
    }
    :where(.hiw-swatch-solid) {
      background: rgba(154, 62, 42, 0.68);
    }
    :where(.hiw-swatch-stipple) {
      background: repeating-linear-gradient(
        -45deg,
        rgba(154, 62, 42, 0.42) 0,
        rgba(154, 62, 42, 0.42) 2px,
        rgba(247, 246, 242, 0.85) 2px,
        rgba(247, 246, 242, 0.85) 5px
      );
    }
    :where(.hiw-eq-block) {
      margin: 10px 0 14px 0;
      padding: 11px 14px;
      background: var(--surface);
      border: 1px solid var(--border);
      border-left: 3px solid var(--river);
      border-radius: var(--radius);
      font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      font-size: 12px;
      line-height: 1.55;
      color: var(--ink);
      overflow-x: auto;
    }
    :where(.hiw-eq-label) {
      display: block;
      font-family: var(--font-sans);
      font-size: 10.5px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--ink-muted);
      margin-bottom: 4px;
    }
    :where(.hiw-kpi-strip) {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 10px;
      margin: 12px 0 16px 0;
    }
    :where(.hiw-kpi) {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 10px 11px;
    }
    :where(.hiw-kpi-val) {
      font-size: 16px;
      font-weight: 700;
      color: var(--ink);
      line-height: 1.2;
    }
    :where(.hiw-kpi-lbl) {
      margin-top: 3px;
      font-size: 11px;
      font-weight: 600;
      color: var(--ink-secondary);
    }
    :where(.hiw-kpi-sub) {
      margin-top: 2px;
      font-size: 10.5px;
      color: var(--ink-muted);
      line-height: 1.3;
    }
    :where(.hiw-pill) {
      display: inline-block;
      padding: 1.5px 6px;
      border-radius: 2px;
      font-size: 10.5px;
      font-weight: 600;
      white-space: nowrap;
    }
    :where(.hiw-pill-pass) {
      background: var(--moss-soft);
      color: var(--moss);
      border: 1px solid rgba(74, 107, 83, 0.32);
    }
    :where(.hiw-pill-tech) {
      background: var(--river-soft);
      color: var(--river);
      border: 1px solid rgba(44, 93, 124, 0.3);
    }
    :where(.hiw-table-wrap) {
      width: 100%;
      overflow-x: auto;
      -webkit-overflow-scrolling: touch;
      margin: 10px 0 16px 0;
    }
    :where(.hiw-note-box) {
      margin: 12px 0 16px 0;
      padding: 11px 14px;
      background: var(--paper-alt, #efede7);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      font-size: 12.4px;
      color: var(--ink-secondary);
      line-height: 1.52;
    }
    :where(.hiw-cal-list) {
      display: grid;
      grid-template-columns: 1fr;
      gap: 12px;
      margin: 12px 0 18px 0;
    }
    :where(.hiw-cal-card) {
      background: var(--surface);
      border: 1px solid var(--border);
      border-left: 4px solid var(--river);
      border-radius: var(--radius);
      padding: 13px 15px;
    }
    :where(.hiw-cal-head) {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      margin-bottom: 8px;
      padding-bottom: 7px;
      border-bottom: 1px solid var(--border);
    }
    :where(.hiw-cal-title-wrap) {
      display: flex;
      align-items: center;
      gap: 8px;
    }
    :where(.hiw-cal-title) {
      margin: 0;
      font-size: 14px;
      font-weight: 700;
      color: var(--ink);
    }
    :where(.hiw-cal-head-right) {
      display: flex;
      align-items: center;
      gap: 10px;
      flex-wrap: wrap;
    }
    :where(.hiw-cal-cols) {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 12px;
    }
    :where(.hiw-cal-col h5) {
      margin: 0 0 4px 0;
      font-size: 10.5px;
      font-weight: 700;
      letter-spacing: 0.06em;
      text-transform: uppercase;
      color: var(--ink-muted);
    }
    :where(.hiw-cal-col p) {
      margin: 0;
      font-size: 12.1px;
      line-height: 1.48;
      color: var(--ink-secondary);
    }
    :where(.hiw-pill-warn) {
      background: var(--amber-soft);
      color: var(--amber);
      border: 1px solid rgba(158, 107, 36, 0.34);
    }
    @media (max-width: 820px) {
      :where(.hiw-cal-cols) {
        grid-template-columns: 1fr;
        gap: 9px;
      }
      :where(.hiw-two-col) {
        grid-template-columns: 1fr;
      }
      :where(.hiw-species-grid) {
        grid-template-columns: repeat(2, minmax(0, 1fr));
      }
      :where(.hiw-kpi-strip) {
        grid-template-columns: repeat(2, minmax(0, 1fr));
      }
    }
    @media (max-width: 540px) {
      :where(.hiw-species-grid) {
        grid-template-columns: 1fr;
      }
    }
  `;
  document.head.appendChild(style);
}

// ---------------------------------------------------------------------------
// Visual 1: Layered Sand-and-Gravel Basin Cross-Section SVG (Plain English)
// ---------------------------------------------------------------------------
function svgValleyBasinDiagram() {
  return `
    <svg viewBox="0 0 760 286" role="img" aria-label="Cross-section diagram of Jackson Hole's 6-layer alluvial gravel aquifer and West Gros Ventre Butte">
      <defs>
        <pattern id="hiw-gravel-pat" width="12" height="10" patternUnits="userSpaceOnUse">
          <circle cx="3" cy="3" r="1.1" fill="#8b7d66" opacity="0.32" />
          <circle cx="9" cy="7" r="1.4" fill="#8b7d66" opacity="0.26" />
          <circle cx="7" cy="2" r="0.8" fill="#8b7d66" opacity="0.24" />
        </pattern>
        <pattern id="hiw-rock-pat" width="14" height="14" patternUnits="userSpaceOnUse">
          <path d="M0 14 L14 0 M-4 4 L4 -4 M10 18 L18 10" stroke="#7d776b" stroke-width="0.9" opacity="0.35" />
        </pattern>
        <marker id="hiw-arr-blue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M0,1 L9,5 L0,9 z" fill="#2c5d7c" />
        </marker>
      </defs>

      <!-- Sky / paper backdrop -->
      <rect x="0" y="0" width="760" height="286" fill="#f7f6f2" rx="4" />

      <!-- Bedrock floor & mountain flanks -->
      <path d="M0,48 L95,126 L155,148 L368,152 L420,96 L486,96 L520,150 L628,146 L700,118 L760,56 L760,268 L0,268 Z" fill="#dcd7cc" />
      <path d="M0,48 L95,126 L155,148 L368,152 L420,96 L486,96 L520,150 L628,146 L700,118 L760,56 L760,268 L0,268 Z" fill="url(#hiw-rock-pat)" />

      <!-- Alluvial aquifer basin fill (west + east of West Gros Ventre Butte) -->
      <!-- West valley (Wilson / Fish Creek / Snake River) -->
      <path d="M126,138 L374,148 L368,246 L170,246 Z" fill="#e9e2d2" />
      <!-- Layer 1 shallow gravel (saturated tint below water table) -->
      <path d="M138,142 L374,148 L372,175 L150,175 Z" fill="#cfe0ea" opacity="0.72" />
      <!-- Layers 2-3 main drinking-water gravel -->
      <path d="M150,175 L372,175 L370,214 L162,214 Z" fill="#b4cfe0" opacity="0.78" />
      <!-- Layers 4-6 deeper cobble/sand -->
      <path d="M162,214 L370,214 L368,246 L170,246 Z" fill="#9fb9cb" opacity="0.62" />
      <path d="M126,138 L374,148 L368,246 L170,246 Z" fill="url(#hiw-gravel-pat)" />

      <!-- East valley (Flat Creek / Town of Jackson) -->
      <path d="M512,146 L654,138 L628,236 L520,236 Z" fill="#e9e2d2" />
      <path d="M514,150 L646,144 L640,175 L516,175 Z" fill="#cfe0ea" opacity="0.72" />
      <path d="M516,175 L640,175 L633,210 L518,210 Z" fill="#b4cfe0" opacity="0.78" />
      <path d="M518,210 L633,210 L628,236 L520,236 Z" fill="#9fb9cb" opacity="0.62" />
      <path d="M512,146 L654,138 L628,236 L520,236 Z" fill="url(#hiw-gravel-pat)" />

      <!-- West Gros Ventre Butte highlight -->
      <path d="M372,150 L422,94 L486,94 L516,150 L520,246 L368,246 Z" fill="#cfc9bc" stroke="#7c7568" stroke-width="1.2" />
      <path d="M372,150 L422,94 L486,94 L516,150 L520,246 L368,246 Z" fill="url(#hiw-rock-pat)" />

      <!-- Ground surface line -->
      <path d="M0,48 L95,126 L138,142 L374,148 L422,94 L486,94 L516,150 L654,138 L700,118 L760,56" fill="none" stroke="#3b372f" stroke-width="2" />

      <!-- Water table dashed line -->
      <path d="M138,150 Q245,154 373,156" fill="none" stroke="#1f5578" stroke-width="1.8" stroke-dasharray="5,3" />
      <path d="M516,157 Q580,155 645,150" fill="none" stroke="#1f5578" stroke-width="1.8" stroke-dasharray="5,3" />

      <!-- Snake River & Fish Creek & Flat Creek channel dips -->
      <ellipse cx="212" cy="144" rx="11" ry="4" fill="#3b7ca5" />
      <ellipse cx="305" cy="147" rx="22" ry="5.5" fill="#2c5d7c" />
      <ellipse cx="578" cy="145" rx="13" ry="4" fill="#3b7ca5" />

      <!-- Sample domestic wells drawing from L2-L3 -->
      <line x1="184" y1="143" x2="184" y2="196" stroke="#222a30" stroke-width="1.6" />
      <rect x="181.5" y="184" width="5" height="12" fill="#2c5d7c" stroke="#ffffff" stroke-width="0.7" />
      <circle cx="184" cy="141" r="2.6" fill="#222a30" />

      <line x1="552" y1="146" x2="552" y2="202" stroke="#222a30" stroke-width="1.6" />
      <rect x="549.5" y="188" width="5" height="14" fill="#2c5d7c" stroke="#ffffff" stroke-width="0.7" />
      <circle cx="552" cy="144" r="2.6" fill="#222a30" />

      <!-- Underground flow arrows (placed cleanly clear of layer labels) -->
      <path d="M148,162 L176,164" fill="none" stroke="#2c5d7c" stroke-width="1.5" marker-end="url(#hiw-arr-blue)" />
      <path d="M332,198 L360,196" fill="none" stroke="#2c5d7c" stroke-width="1.5" marker-end="url(#hiw-arr-blue)" />
      <path d="M624,188 C598,191 574,191 542,188" fill="none" stroke="#2c5d7c" stroke-width="1.5" marker-end="url(#hiw-arr-blue)" />

      <!-- Snowmelt runoff arrows on flanks -->
      <path d="M46,66 L86,102" fill="none" stroke="#4a7c9b" stroke-width="1.4" stroke-dasharray="3,2" marker-end="url(#hiw-arr-blue)" />
      <path d="M718,74 L676,108" fill="none" stroke="#4a7c9b" stroke-width="1.4" stroke-dasharray="3,2" marker-end="url(#hiw-arr-blue)" />

      <!-- Labels -->
      <text x="14" y="34" font-size="11.5" font-weight="700" fill="#2c3338">Teton Range (West)</text>
      <text x="14" y="48" font-size="10" fill="#5e656b">Snowmelt recharge</text>
      <text x="615" y="34" font-size="11.5" font-weight="700" fill="#2c3338">Gros Ventre / Snow King</text>
      <text x="642" y="48" font-size="10" fill="#5e656b">Mountain runoff</text>

      <text x="212" y="131" text-anchor="middle" font-size="10.5" font-weight="600" fill="#2c5d7c">Fish Creek</text>
      <text x="305" y="132" text-anchor="middle" font-size="11" font-weight="700" fill="#1e4964">Snake River</text>
      <text x="578" y="131" text-anchor="middle" font-size="10.5" font-weight="600" fill="#2c5d7c">Flat Creek / Jackson</text>

      <!-- Butte callout -->
      <text x="444" y="128" text-anchor="middle" font-size="11" font-weight="700" fill="#2c2a26">W. Gros Ventre</text>
      <text x="444" y="142" text-anchor="middle" font-size="11" font-weight="700" fill="#2c2a26">Butte</text>
      <text x="444" y="159" text-anchor="middle" font-size="9.5" fill="#58544c">Low-K bedrock</text>
      <text x="444" y="171" text-anchor="middle" font-size="9.5" fill="#58544c">splits flow</text>

      <!-- Layer labels on right/inside -->
      <text x="270" y="169" text-anchor="middle" font-size="10" font-weight="600" fill="#1b3a4f">Layer 1 · Shallow gravel (~92 ft)</text>
      <text x="270" y="200" text-anchor="middle" font-size="10" font-weight="600" fill="#153245">Layers 2–3 · Main well zone (~115 ft)</text>
      <text x="270" y="234" text-anchor="middle" font-size="9.8" fill="#1c3547">Layers 4–6 · Deep glacial fill (~525 ft)</text>

      <text x="148" y="120" text-anchor="middle" font-size="9.5" font-weight="600" fill="#222a30">Domestic well</text>
      <line x1="158" y1="124" x2="181" y2="140" stroke="#5f666c" stroke-width="0.9" />

      <!-- Bottom legend strip -->
      <line x1="16" y1="268" x2="36" y2="268" stroke="#1f5578" stroke-width="1.8" stroke-dasharray="5,3" />
      <text x="42" y="272" font-size="10" fill="#444c52">Water table</text>

      <rect x="122" y="263" width="12" height="9" fill="#b4cfe0" stroke="#7f9cb0" stroke-width="0.8" />
      <text x="139" y="272" font-size="10" fill="#444c52">Porous sand &amp; gravel (fast flow)</text>

      <rect x="322" y="263" width="12" height="9" fill="#cfc9bc" stroke="#7c7568" stroke-width="0.8" />
      <text x="339" y="272" font-size="10" fill="#444c52">Tight bedrock (barrier)</text>

      <rect x="476" y="263" width="6" height="10" fill="#2c5d7c" />
      <text x="488" y="272" font-size="10" fill="#444c52">Well screen (water intake)</text>
    </svg>
  `;
}

// ---------------------------------------------------------------------------
// Visual 2: River Underflow & Depth Layers SVG (Plain English)
// ---------------------------------------------------------------------------
function svgRiverUnderflowDiagram() {
  return `
    <svg viewBox="0 0 760 258" role="img" aria-label="Longitudinal diagram showing how a plume sinks under a losing river reach and rises back up toward a domestic well in a gaining reach">
      <defs>
        <linearGradient id="hiw-plume-grad" x1="0" y1="0" x2="1" y2="0">
          <stop offset="0%" stop-color="#9a3e2a" stop-opacity="0.72" />
          <stop offset="55%" stop-color="#2c5d7c" stop-opacity="0.58" />
          <stop offset="100%" stop-color="#2c5d7c" stop-opacity="0.28" />
        </linearGradient>
        <marker id="hiw-arr-dark" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M0,1 L9,5 L0,9 z" fill="#1d445d" />
        </marker>
        <marker id="hiw-arr-red" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M0,1 L9,5 L0,9 z" fill="#8f3222" />
        </marker>
      </defs>

      <rect x="0" y="0" width="760" height="258" fill="#f7f6f2" rx="4" />

      <!-- Land surface sloping left (north) to right (south) -->
      <path d="M0,78 L250,92 L322,102 L408,102 L462,96 L760,114 L760,236 L0,236 Z" fill="#e9e2d2" />
      <!-- Saturated aquifer -->
      <path d="M0,96 L250,104 L462,108 L760,124 L760,214 L0,214 Z" fill="#c6dce9" opacity="0.72" />
      <!-- Bedrock floor thinning toward south -->
      <path d="M0,214 L490,214 L630,192 L760,186 L760,236 L0,236 Z" fill="#d0cabd" stroke="#857e70" stroke-width="1" />

      <!-- Ground surface & water table -->
      <path d="M0,78 L250,92 L322,102 L408,102 L462,96 L760,114" fill="none" stroke="#3b372f" stroke-width="1.8" />
      <path d="M0,96 L250,104 L462,108 L760,124" fill="none" stroke="#1f5578" stroke-width="1.6" stroke-dasharray="5,3" />

      <!-- Losing River Channel (left-center) -->
      <path d="M292,98 Q365,116 432,98 Z" fill="#2c6b92" />

      <!-- Plume body sinking beneath losing river and rising at gaining/well zone -->
      <path d="M98,96 C158,108 245,134 362,158 C465,176 555,168 625,146 C645,140 662,135 678,136 L678,158 C610,180 480,196 358,184 C236,166 156,130 92,108 Z" fill="url(#hiw-plume-grad)" />

      <!-- Source icon on left (Airport / Septic / Tank) -->
      <rect x="64" y="64" width="60" height="16" rx="2" fill="#9a3e2a" />
      <text x="94" y="75.5" text-anchor="middle" font-size="9.5" font-weight="700" fill="#ffffff">Source</text>
      <path d="M94,82 L94,95" stroke="#8f3222" stroke-width="1.8" marker-end="url(#hiw-arr-red)" />

      <!-- Downward clean river seepage arrows (losing reach) -->
      <path d="M338,109 L338,134" stroke="#1d445d" stroke-width="1.6" marker-end="url(#hiw-arr-dark)" />
      <path d="M366,112 L366,138" stroke="#1d445d" stroke-width="1.6" marker-end="url(#hiw-arr-dark)" />
      <path d="M394,109 L394,134" stroke="#1d445d" stroke-width="1.6" marker-end="url(#hiw-arr-dark)" />

      <!-- Plume travel trajectory arrow -->
      <path d="M126,110 C215,138 292,164 365,170 C455,176 540,164 612,148" fill="none" stroke="#8f3222" stroke-width="1.7" stroke-dasharray="4,2" marker-end="url(#hiw-arr-red)" />

      <!-- Upward groundwater flow + domestic well on right -->
      <path d="M555,194 L575,168" stroke="#1d445d" stroke-width="1.5" marker-end="url(#hiw-arr-dark)" />
      <path d="M618,186 L628,156" stroke="#1d445d" stroke-width="1.5" marker-end="url(#hiw-arr-dark)" />

      <!-- Domestic well drawing from L2 -->
      <line x1="636" y1="106" x2="636" y2="162" stroke="#1d242a" stroke-width="2" />
      <rect x="633" y="142" width="6" height="18" fill="#9a3e2a" stroke="#ffffff" stroke-width="0.8" />
      <rect x="626" y="94" width="20" height="12" rx="1.5" fill="#49535c" />

      <!-- Step callout badges -->
      <g>
        <rect x="18" y="14" width="212" height="40" rx="3" fill="#ffffff" stroke="#d5d1c6" />
        <text x="28" y="29" font-size="10.5" font-weight="700" fill="#8f3222">1. Enters shallow water table</text>
        <text x="28" y="44" font-size="9.8" fill="#525a61">Moves downhill with groundwater.</text>
      </g>

      <g>
        <rect x="256" y="14" width="228" height="40" rx="3" fill="#ffffff" stroke="#d5d1c6" />
        <text x="266" y="29" font-size="10.5" font-weight="700" fill="#1e4964">2. Losing river pushes it deeper</text>
        <text x="266" y="44" font-size="9.8" fill="#525a61">River water sinks into gravel, riding on top.</text>
      </g>

      <g>
        <rect x="510" y="14" width="232" height="40" rx="3" fill="#ffffff" stroke="#d5d1c6" />
        <text x="520" y="29" font-size="10.5" font-weight="700" fill="#2c3338">3. Rises into wells &amp; springs</text>
        <text x="520" y="44" font-size="9.8" fill="#525a61">Bedrock rises &amp; wells pull deep flow up.</text>
      </g>

      <!-- Labels inside diagram -->
      <text x="364" y="88" text-anchor="middle" font-size="10.5" font-weight="700" fill="#1e4964">Snake River (Losing Reach)</text>
      <text x="364" y="169" text-anchor="middle" font-size="9.6" font-weight="600" fill="#ffffff" style="text-shadow: 0 1px 2px rgba(15,35,50,0.65);">Plume passes 40–100 ft below riverbed</text>
      <text x="636" y="88" text-anchor="middle" font-size="10.5" font-weight="700" fill="#1d242a">Well (60–150 ft)</text>
      <text x="692" y="218" text-anchor="middle" font-size="9.8" fill="#524d45">Shallower bedrock</text>

      <text x="16" y="250" font-size="10" fill="#525a61">Direction of valley groundwater flow: North (up-valley) → South (down-valley toward Wilson &amp; Hoback)</text>
    </svg>
  `;
}

// ---------------------------------------------------------------------------
// Visual 3: 112-Year Historical Timeline & Confidence Eras SVG (Plain English)
// ---------------------------------------------------------------------------
function svgTimelineErasDiagram() {
  return `
    <svg viewBox="0 0 760 198" role="img" aria-label="Timeline from 1915 to 2036 showing the 4 data confidence eras and key Jackson Hole milestones">
      <rect x="0" y="0" width="760" height="198" fill="#f7f6f2" rx="4" />

      <!-- 4 Era Bands (x=24..736, span=121 yrs 1915..2036 => 5.884 px/yr) -->
      <!-- Era 1: 1915-1958 (43 yrs -> 24..277) -->
      <rect x="24" y="92" width="253" height="22" fill="#e5d9c3" stroke="#c7b595" />
      <!-- Era 2: 1959-1995 (37 yrs -> 277..495) -->
      <rect x="277" y="92" width="218" height="22" fill="#d9e3ea" stroke="#adc2d1" />
      <!-- Era 3: 1996-2026 (31 yrs -> 495..677) -->
      <rect x="495" y="92" width="182" height="22" fill="#b8d0df" stroke="#5d8ba8" />
      <!-- Era 4: 2027-2036 (10 yrs -> 677..736) -->
      <rect x="677" y="92" width="59" height="22" fill="#cfe0d3" stroke="#6f9478" />

      <!-- Era band labels inside bars -->
      <text x="150" y="106.5" text-anchor="middle" font-size="10" font-weight="700" fill="#5e4926">Historical (1915–1958)</text>
      <text x="386" y="106.5" text-anchor="middle" font-size="10" font-weight="700" fill="#2c516b">Buildout (1959–1995)</text>
      <text x="586" y="106.5" text-anchor="middle" font-size="10" font-weight="700" fill="#173a52">Calibrated (1996–2026)</text>
      <text x="706" y="106.5" text-anchor="middle" font-size="9.5" font-weight="700" fill="#2f5238">A / B</text>

      <!-- Today vertical marker at 2026 (x=677) -->
      <line x1="677" y1="68" x2="677" y2="124" stroke="#9a3e2a" stroke-width="2" />
      <text x="677" y="62" text-anchor="middle" font-size="10" font-weight="700" fill="#9a3e2a">2026 Today</text>

      <!-- Milestone ticks & non-overlapping staggered labels (top row + bottom row) -->
      <!-- 1919 (x=48) top -->
      <line x1="48" y1="74" x2="48" y2="92" stroke="#5a6066" stroke-width="1" />
      <circle cx="48" cy="92" r="2.6" fill="#2c3338" />
      <text x="48" y="54" text-anchor="middle" font-size="9.5" font-weight="700" fill="#2c3338">1919</text>
      <text x="48" y="66" text-anchor="middle" font-size="9" fill="#545b61">Flat Ck sewer</text>

      <!-- 1927 (x=95) bottom -->
      <line x1="95" y1="114" x2="95" y2="132" stroke="#5a6066" stroke-width="1" />
      <circle cx="95" cy="114" r="2.6" fill="#2c5d7c" />
      <text x="95" y="145" text-anchor="middle" font-size="9.5" font-weight="700" fill="#1f4c69">1927</text>
      <text x="95" y="157" text-anchor="middle" font-size="9" fill="#545b61">Kelly Flood</text>

      <!-- 1946 (x=206) top -->
      <line x1="206" y1="74" x2="206" y2="92" stroke="#5a6066" stroke-width="1" />
      <circle cx="206" cy="92" r="2.6" fill="#4a6b53" />
      <text x="206" y="54" text-anchor="middle" font-size="9.5" font-weight="700" fill="#35523d">1946</text>
      <text x="206" y="66" text-anchor="middle" font-size="9" fill="#545b61">2,4-D / DDT era</text>

      <!-- 1959 (x=283) bottom -->
      <line x1="283" y1="114" x2="283" y2="132" stroke="#5a6066" stroke-width="1" />
      <circle cx="283" cy="114" r="2.6" fill="#2c3338" />
      <text x="283" y="145" text-anchor="middle" font-size="9.5" font-weight="700" fill="#2c3338">1959–64</text>
      <text x="283" y="157" text-anchor="middle" font-size="9" fill="#545b61">USACE Levees</text>

      <!-- 1969 (x=342) top -->
      <line x1="342" y1="74" x2="342" y2="92" stroke="#5a6066" stroke-width="1" />
      <circle cx="342" cy="92" r="2.6" fill="#2c3338" />
      <text x="342" y="54" text-anchor="middle" font-size="9.5" font-weight="700" fill="#2c3338">1969</text>
      <text x="342" y="66" text-anchor="middle" font-size="9" fill="#545b61">TVWSD UIC</text>

      <!-- 1978 (x=395) bottom -->
      <line x1="395" y1="114" x2="395" y2="132" stroke="#5a6066" stroke-width="1" />
      <circle cx="395" cy="114" r="2.6" fill="#9e6b24" />
      <text x="395" y="145" text-anchor="middle" font-size="9.5" font-weight="700" fill="#7d5317">1978</text>
      <text x="395" y="157" text-anchor="middle" font-size="9" fill="#545b61">South Park WWTP</text>

      <!-- 1979 (x=422 offset right slightly for legibility, line to 401) top -->
      <line x1="401" y1="92" x2="424" y2="74" stroke="#5a6066" stroke-width="1" />
      <circle cx="401" cy="92" r="2.6" fill="#2c5d7c" />
      <text x="430" y="54" text-anchor="middle" font-size="9.5" font-weight="700" fill="#1e4964">1979</text>
      <text x="430" y="66" text-anchor="middle" font-size="9" fill="#545b61">JAC PFAS begins</text>

      <!-- 1996 (x=495) bottom -->
      <line x1="495" y1="114" x2="495" y2="132" stroke="#5a6066" stroke-width="1" />
      <circle cx="495" cy="114" r="2.6" fill="#173a52" />
      <text x="495" y="145" text-anchor="middle" font-size="9.5" font-weight="700" fill="#173a52">1996</text>
      <text x="495" y="157" text-anchor="middle" font-size="9" fill="#545b61">Modern monitoring</text>

      <!-- 2023 (x=640) bottom -->
      <line x1="659" y1="114" x2="632" y2="132" stroke="#5a6066" stroke-width="1" />
      <circle cx="659" cy="114" r="2.6" fill="#2c5d7c" />
      <text x="626" y="145" text-anchor="middle" font-size="9.5" font-weight="700" fill="#1e4964">Oct 2023</text>
      <text x="626" y="157" text-anchor="middle" font-size="9" fill="#545b61">AFFF halted</text>

      <!-- 2036 (x=736) bottom -->
      <text x="722" y="145" text-anchor="middle" font-size="9.5" font-weight="700" fill="#2f5238">2036</text>
      <text x="722" y="157" text-anchor="middle" font-size="9" fill="#545b61">Outlook</text>

      <!-- Axis endpoints & note -->
      <text x="24" y="185" font-size="9.5" fill="#5a6066">Confidence increases from left to right as USGS gauges, WSEO well permits (1957+), and WDEQ/EPA sampling expand.</text>
    </svg>
  `;
}

// ---------------------------------------------------------------------------
// Visual 4: Industry-Software Equivalence & GPU Pipeline SVG (Consultant Ref)
// ---------------------------------------------------------------------------
function svgArchitectureEquivalenceDiagram() {
  return `
    <svg viewBox="0 0 760 226" role="img" aria-label="Technical pipeline mapping MODFLOW 6, PEST++, and MT3D-USGS / MODPATH concepts to our GPU flow, adjoint inversion, RWPT transport, and browser binary layers">
      <defs>
        <marker id="hiw-arr-pipe" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M0,1 L9,5 L0,9 z" fill="#465563" />
        </marker>
      </defs>

      <rect x="0" y="0" width="760" height="226" fill="#f7f6f2" rx="4" />

      <!-- Row Headers -->
      <text x="16" y="22" font-size="10" font-weight="700" letter-spacing="0.06em" fill="#5a636b">STAGE 1 · 3D FLOW SOLVER</text>
      <text x="206" y="22" font-size="10" font-weight="700" letter-spacing="0.06em" fill="#5a636b">STAGE 2 · CALIBRATION</text>
      <text x="396" y="22" font-size="10" font-weight="700" letter-spacing="0.06em" fill="#5a636b">STAGE 3 · 3D TRANSPORT</text>
      <text x="586" y="22" font-size="10" font-weight="700" letter-spacing="0.06em" fill="#5a636b">STAGE 4 · DELIVERY</text>

      <!-- Stage 1 Box -->
      <rect x="14" y="32" width="166" height="106" rx="4" fill="#ffffff" stroke="#2c5d7c" stroke-width="1.5" />
      <text x="24" y="51" font-size="11.5" font-weight="700" fill="#1e4964">GPU Newton-Raphson FV</text>
      <text x="24" y="67" font-size="9.8" fill="#3a4248">6 × 490 × 355 (100 m)</text>
      <text x="24" y="81" font-size="9.8" fill="#3a4248">488 quarterly SPs (1915–2036)</text>
      <text x="24" y="95" font-size="9.8" fill="#3a4248">float64 BiCGSTAB · 0.000% MB</text>
      <text x="24" y="111" font-size="9.5" font-weight="600" fill="#2f5238">0.0014 ft MedAE vs CPU MF6</text>
      <text x="24" y="126" font-size="9.2" fill="#636b73">RIV · RCH · WEL · GHB · STO</text>

      <!-- Arrow 1->2 -->
      <line x1="180" y1="85" x2="201" y2="85" stroke="#465563" stroke-width="1.6" marker-end="url(#hiw-arr-pipe)" />

      <!-- Stage 2 Box -->
      <rect x="204" y="32" width="166" height="106" rx="4" fill="#ffffff" stroke="#4a6b53" stroke-width="1.5" />
      <text x="214" y="51" font-size="11.5" font-weight="700" fill="#2f5238">IFT Adjoint Spatial-K</text>
      <text x="214" y="67" font-size="9.8" fill="#3a4248">Exact adjoint dL / d(log K)</text>
      <text x="214" y="81" font-size="9.8" fill="#3a4248">65 Adam steps · 3D Tikhonov</text>
      <text x="214" y="95" font-size="9.8" fill="#3a4248">163 USGS + 3,460 WSEO wells</text>
      <text x="214" y="111" font-size="9.5" font-weight="600" fill="#2f5238">USGS MedAE 6.66 → 3.84 ft</text>
      <text x="214" y="126" font-size="9.2" fill="#636b73">0.0% FD error · Butte fixed</text>

      <!-- Arrow 2->3 -->
      <line x1="370" y1="85" x2="391" y2="85" stroke="#465563" stroke-width="1.6" marker-end="url(#hiw-arr-pipe)" />

      <!-- Stage 3 Box -->
      <rect x="394" y="32" width="166" height="106" rx="4" fill="#ffffff" stroke="#9a3e2a" stroke-width="1.5" />
      <text x="404" y="51" font-size="10.8" font-weight="700" fill="#80301e">GPU 3D RWPT + Fine Grids</text>
      <text x="404" y="67" font-size="9.8" fill="#3a4248">6 species · 2-half VRAM stream</text>
      <text x="404" y="81" font-size="9.8" fill="#3a4248">Dispersion + R + Decay + IST</text>
      <text x="404" y="95" font-size="9.8" fill="#3a4248">FIFO ring-pools · 0 dry stalls</text>
      <text x="404" y="111" font-size="9.5" font-weight="600" fill="#2f5238">Fused 25–50 m calibrated grids</text>
      <text x="404" y="126" font-size="9.2" fill="#636b73">0.00% drift on 7 anchors</text>

      <!-- Arrow 3->4 -->
      <line x1="560" y1="85" x2="581" y2="85" stroke="#465563" stroke-width="1.6" marker-end="url(#hiw-arr-pipe)" />

      <!-- Stage 4 Box -->
      <rect x="584" y="32" width="162" height="106" rx="4" fill="#ffffff" stroke="#6c757d" stroke-width="1.5" />
      <text x="594" y="51" font-size="11.5" font-weight="700" fill="#2c3338">Static Binary &amp; Canvas</text>
      <text x="594" y="67" font-size="9.8" fill="#3a4248">VPL1 (2026) + 6× VPH2 RLE</text>
      <text x="594" y="81" font-size="9.8" fill="#3a4248">79/81 steps · 4-bit anchored</text>
      <text x="594" y="95" font-size="9.8" fill="#3a4248">3.7 MB raw · 1.7 MB gzip</text>
      <text x="594" y="111" font-size="9.5" font-weight="600" fill="#2f5238">&lt; 10 MB tablet JS RAM</text>
      <text x="594" y="126" font-size="9.2" fill="#636b73">Zero backend compute needed</text>

      <!-- Industry Software Equivalents Row -->
      <rect x="14" y="152" width="166" height="58" rx="3" fill="#edf2f5" stroke="#c3d3de" />
      <text x="24" y="168" font-size="9.5" font-weight="700" fill="#2c5d7c">STANDARD EQUIVALENT</text>
      <text x="24" y="183" font-size="10" font-weight="600" fill="#232b32">USGS MODFLOW 6 (GWF)</text>
      <text x="24" y="197" font-size="9.2" fill="#525b63">NPF · Newton · Upstream · STO</text>

      <rect x="204" y="152" width="166" height="58" rx="3" fill="#eef3ef" stroke="#c5d6c9" />
      <text x="214" y="168" font-size="9.5" font-weight="700" fill="#3e6147">STANDARD EQUIVALENT</text>
      <text x="214" y="183" font-size="10" font-weight="600" fill="#232b32">PEST++ / SVD-Assist</text>
      <text x="214" y="197" font-size="9.2" fill="#525b63">Regularized pilot-point K field</text>

      <rect x="394" y="152" width="166" height="58" rx="3" fill="#f6eeec" stroke="#dfc4be" />
      <text x="404" y="168" font-size="9.5" font-weight="700" fill="#8f3222">STANDARD EQUIVALENT</text>
      <text x="404" y="183" font-size="9.3" font-weight="600" fill="#232b32">MT3D-USGS / RW3D / MODPATH</text>
      <text x="404" y="197" font-size="9.2" fill="#525b63">Advection · Dispersion · IST · LGR</text>

      <rect x="584" y="152" width="162" height="58" rx="3" fill="#f0efe9" stroke="#d4d0c5" />
      <text x="594" y="168" font-size="9.5" font-weight="700" fill="#4f5860">STANDARD EQUIVALENT</text>
      <text x="594" y="183" font-size="10" font-weight="600" fill="#232b32">GMS / Visual MODFLOW View</text>
      <text x="594" y="197" font-size="9.2" fill="#525b63">Pre-rendered S3 / browser GIS</text>
    </svg>
  `;
}

export function renderHowItWorksPage(
  container,
  summary = null,
  { onOpenExplore = null, onOpenWikiSection = null } = {}
) {
  if (!container) return;
  ensureHowItWorksStyles();

  const inv = summary?.historical_invariants || {};
  const exp = summary?.export_stats || {};
  const hydro = summary?.hydrology_1915_1978 || {};
  const totalVphMb = exp.tier2_total_raw_bytes
    ? fmtNum(exp.tier2_total_raw_bytes / 1_000_000, 1)
    : "3.7";
  const totalVphGzMb = exp.tier2_total_gzip_bytes
    ? fmtNum(exp.tier2_total_gzip_bytes / 1_000_000, 1)
    : "1.7";
  const tier1Kb = exp.tier1_raw_bytes
    ? fmtNum(exp.tier1_raw_bytes / 1000, 0)
    : "452";
  const seamMedM =
    hydro?.seam_1978q4_to_1979q1?.wet_l1_median_abs_diff_m != null
      ? fmtNum(hydro.seam_1978q4_to_1979q1.wet_l1_median_abs_diff_m, 2)
      : "0.14";
  const seamMeanM =
    hydro?.seam_1978q4_to_1979q1?.wet_l1_mean_abs_diff_m != null
      ? fmtNum(hydro.seam_1978q4_to_1979q1.wet_l1_mean_abs_diff_m, 2)
      : "0.30";
  const peakVram = inv.peak_vram_gib != null ? fmtNum(inv.peak_vram_gib, 2) : "3.70";

  container.innerHTML = `
    <div class="doc-page hiw-page">
      <header class="doc-header">
        <p class="doc-kicker">MODEL EXPLAINER · LAYPERSON GUIDE &amp; HYDROGEOLOGY TECHNICAL REFERENCE</p>
        <h1 class="doc-title">How the Groundwater Model Works</h1>
        <p class="doc-subtitle">
          A two-part guide to the Teton County Water Explorer. <strong>Part I</strong> explains how underground water
          and contaminant plumes move through Jackson Hole in plain English with diagrams. <strong>Part II</strong>
          provides the governing equations, grid discretization, MODFLOW 6 parity benchmarks, adjoint inversion diagnostics,
          and engineering limitations for hydrogeologists and environmental consultants.
        </p>

        <div class="hiw-jump-bar" role="navigation" aria-label="Page sections">
          <div class="hiw-jump-tabs">
            <button type="button" class="hiw-jump-btn is-primary" data-hiw-scroll="hiw-layperson">
              Part I · Plain-English Guide
            </button>
            <button type="button" class="hiw-jump-btn" data-hiw-scroll="hiw-technical">
              Part II · Technical Reference
            </button>
            <button type="button" class="hiw-jump-btn" data-hiw-scroll="hiw-calibration-data">
              Calibration Data by Pollutant
            </button>
          </div>
          <div class="hiw-jump-tabs">
            <button type="button" class="btn-action btn-action-sm" data-hiw-explore="all">
              Open 112-Year Explorer →
            </button>
            <button type="button" class="btn-link" data-hiw-wiki="methodology">
              Calibration &amp; Sources
            </button>
            <button type="button" class="btn-link" data-hiw-wiki="records">
              Public Records
            </button>
          </div>
        </div>
      </header>

      <!-- =================================================================
           PART I — PLAIN-ENGLISH GUIDE
           ================================================================= -->
      <div id="hiw-layperson" class="hiw-part-banner">
        <p class="hiw-part-kicker">Part I · For Residents, Decision-Makers &amp; Journalists</p>
        <h2 class="hiw-part-title">How Underground Water Moves in Jackson Hole (Plain English)</h2>
        <p class="hiw-part-sub">
          You don&rsquo;t need a geology degree to read these maps. At its core, the model does the same two things
          you would do if you dropped food coloring into a slow-moving stream: first map the current, then watch where the dye goes.
        </p>
      </div>

      <section class="doc-section">
        <h3 class="doc-section-title">1. Two Steps: Map the Current First, Then Drop Virtual Dye</h3>
        <div class="hiw-two-col">
          <div class="hiw-card is-accent-river">
            <p class="hiw-card-kicker">Step 1 · Groundwater Flow</p>
            <h4>Which way and how fast does the water move?</h4>
            <p>
              Beneath the pastures, rivers, and roads of Jackson Hole sits a deep trough of glacial cobbles, gravel, and sand
              soaked with water like a giant sponge. Water enters from snowmelt, mountain streams, irrigation ditches, and
              riverbanks, then flows steadily downhill from north to south toward Wilson, South Park, and Hoback. We calculate
              that 3D underground current for every season from <strong>1915 to 2036</strong> using real USGS Snake River gauge records.
            </p>
          </div>
          <div class="hiw-card is-accent-terra">
            <p class="hiw-card-kicker">Step 2 · Contaminant Tracking</p>
            <h4>Where do pollutants ride inside that current?</h4>
            <p>
              Once we know the underground speed and direction at every depth, we release millions of tiny virtual
              &ldquo;droplets&rdquo; wherever pollution enters the ground&mdash;airport firefighting foam, septic drainfields,
              wastewater lagoons, leaking fuel tanks, fertilized turf, or sewage spills. Each chemical obeys its own real-world
              behavior: some break down in weeks (<em>E. coli</em>), some slowly biodegrade (benzene), and some persist for
              decades (nitrate and PFAS).
            </p>
          </div>
        </div>

        <figure class="hiw-figure">
          <p class="hiw-figure-title">Figure 1 — Jackson Hole as a 6-Layer Sand-and-Gravel Basin</p>
          <div class="hiw-svg-wrap">${svgValleyBasinDiagram()}</div>
          <figcaption class="hiw-figcaption">
            The valley aquifer is divided into <strong>6 stacked underground layers</strong>. Most streams interact with
            Layer 1 (shallow gravel), while most private drinking-water wells pull from Layers 2–3 (about 55 to 160 ft deep).
            Solid rock barriers like <strong>West Gros Ventre Butte</strong> force underground water to split and detour around them.
          </figcaption>
        </figure>
      </section>

      <section class="doc-section">
        <h3 class="doc-section-title">2. Why Doesn&rsquo;t the Snake River Just Wash Plumes Downstream?</h3>
        <p class="doc-prose">
          One of the most surprising facts about Jackson Hole groundwater is that a plume starting on one side of a river
          (like PFAS from the Jackson Hole Airport) can travel <em>underneath</em> the Snake River and still appear in wells
          miles downstream. That happens because the Snake River behaves differently in different stretches of the valley:
        </p>
        <figure class="hiw-figure">
          <p class="hiw-figure-title">Figure 2 — How a Plume Sinks Under a Losing River and Rises Toward Wells</p>
          <div class="hiw-svg-wrap">${svgRiverUnderflowDiagram()}</div>
          <figcaption class="hiw-figcaption">
            In <strong>losing reaches</strong> (upper Snake and Gros Ventre), river water leaks downward into coarse gravel,
            forming a cleaner cushion on top that pushes deeper groundwater plumes 40–100 ft below the riverbed. Farther south
            in <strong>gaining reaches</strong> (near Wilson, Fish Creek, and South Park), shallower bedrock and pumping wells
            pull that deeper water back upward toward domestic well screens and spring creeks.
          </figcaption>
        </figure>
      </section>

      <section class="doc-section">
        <h3 class="doc-section-title">3. Six Contaminants, One Unified Map</h3>
        <p class="doc-prose">
          In the <button type="button" class="btn-link" data-hiw-explore="all">Explorer</button>, you can turn any combination
          of these six substances on or off and scrub across 112 years of history. Each substance travels at a different speed
          and persists for a different length of time:
        </p>
        <div class="hiw-species-grid">
          <div class="hiw-species-card">
            <div class="hiw-species-head">
              <span class="hiw-swatch" style="background:#9a3e2a"></span>
              <span class="hiw-species-name">Nitrate (NO₃-N)</span>
            </div>
            <div class="hiw-species-meta">Lasts decades · EPA limit 10 mg/L</div>
            <p class="hiw-species-body">
              Comes from septic tanks, wastewater injection/lagoons, livestock, and lawn/golf fertilizer. Moves freely with water
              and accumulates across multiple decades of valley growth.
            </p>
          </div>
          <div class="hiw-species-card">
            <div class="hiw-species-head">
              <span class="hiw-swatch" style="background:#2c5d7c"></span>
              <span class="hiw-species-name">PFAS (PFOA/PFOS)</span>
            </div>
            <div class="hiw-species-meta">&ldquo;Forever chemicals&rdquo; · EPA limit 4 ppt</div>
            <p class="hiw-species-body">
              Entered the ground from airport firefighting foam (1979–Oct 2023) plus smaller commercial/septic traces. Does not
              break down naturally; slightly slowed by gravel grains and slowly bleeds out of fine silt pockets.
            </p>
          </div>
          <div class="hiw-species-card">
            <div class="hiw-species-head">
              <span class="hiw-swatch" style="background:#9e6b24"></span>
              <span class="hiw-species-name">Ammonia (NH₃-N)</span>
            </div>
            <div class="hiw-species-meta">Short-lived · WY Class I 0.5 mg/L</div>
            <p class="hiw-species-body">
              Discharged from unlined sewage lagoons (and Jackson&rsquo;s pre-1978 Flat Creek outfall). Rapidly converts to nitrate
              when oxygen is present, so it stays tightly concentrated near the source.
            </p>
          </div>
          <div class="hiw-species-card">
            <div class="hiw-species-head">
              <span class="hiw-swatch" style="background:#8c2d52"></span>
              <span class="hiw-species-name">Benzene / Fuel (LUST)</span>
            </div>
            <div class="hiw-species-meta">Months–years · EPA limit 5 ppb</div>
            <p class="hiw-species-body">
              Leaks from underground fuel tanks (gas stations, maintenance yards). Naturally consumed by soil microbes in
              oxygen-rich gravel, unless high concentrations deplete oxygen or construction dewatering pulls the plume.
            </p>
          </div>
          <div class="hiw-species-card">
            <div class="hiw-species-head">
              <span class="hiw-swatch" style="background:#4a6b53"></span>
              <span class="hiw-species-name">Pesticides / Turf</span>
            </div>
            <div class="hiw-species-meta">Seasonal–multi-year · Screening 1 ppb</div>
            <p class="hiw-species-body">
              Strictly zero before 1946; reflects post-WWII 2,4-D/DDT applications (dropping after the 1972 DDT ban), golf
              courses from their exact opening years (1964–2009), and documented remediation sites.
            </p>
          </div>
          <div class="hiw-species-card">
            <div class="hiw-species-head">
              <span class="hiw-swatch" style="background:#1f7a6e"></span>
              <span class="hiw-species-name">E. coli Bacteria</span>
            </div>
            <div class="hiw-species-meta">Days–weeks · 0 CFU drinking water</div>
            <p class="hiw-species-body">
              Dies off rapidly in soil and cold water (half-life ~2 weeks), so it only threatens wells where the water table
              is very shallow (&lt;15 ft) or near acute summer spills and wellhead pathways.
            </p>
          </div>
        </div>

        <div class="hiw-note-box">
          <strong>Reading Solid vs. Stippled Shading on the Map:</strong>
          <span style="margin-left:6px;"><span class="hiw-swatch-demo hiw-swatch-solid"></span><strong>Solid fill (Verified)</strong></span>
          means the plume comes from a documented agency record (WYDEQ, EPA, USGS, WSEO) or calibrated monitoring study.
          <span style="margin-left:8px;"><span class="hiw-swatch-demo hiw-swatch-stipple"></span><strong>Hatched stipple (Estimated Proxy)</strong></span>
          means a screening estimate built from Census population, septic density, or land use where no agency has tested yet.
          Use the <strong>Verified Only</strong> toggle in the Explorer anytime to hide all screening proxies.
        </div>
      </section>

      <section class="doc-section">
        <h3 class="doc-section-title">4. 112 Years of History &amp; Honest Guardrails</h3>
        <figure class="hiw-figure">
          <p class="hiw-figure-title">Figure 3 — Four Historical Confidence Eras (1915–2036)</p>
          <div class="hiw-svg-wrap">${svgTimelineErasDiagram()}</div>
          <figcaption class="hiw-figcaption">
            Historical years use real USGS Snake River gauge records back to 1915, historical Teton County Census counts,
            and documented infrastructure dates (such as the 1959–1964 USACE levees and 1978 South Park WWTP switchover).
            Confidence is highest in <strong>1996–2026</strong>, where agency sampling directly anchors the model.
          </figcaption>
        </figure>

        <div class="hiw-two-col">
          <div class="hiw-card is-accent-moss">
            <p class="hiw-card-kicker">What This Model Is Built For</p>
            <h4>Regional patterns &amp; testing priorities</h4>
            <ul>
              <li>Understanding which direction groundwater flows beneath your neighborhood and at what depth.</li>
              <li>Seeing which communities sit downgradient of septic clusters, UIC injection wells, LUSTs, or airport foam.</li>
              <li>Comparing 10-year outcomes (2036 Baseline vs. Mitigated sewer/treatment upgrades).</li>
              <li>Identifying public records to request from WYDEQ, EPA, or Teton County.</li>
            </ul>
          </div>
          <div class="hiw-card is-accent-amber">
            <p class="hiw-card-kicker">What This Model Cannot Replace</p>
            <h4>Your own well test &amp; site-scale engineering</h4>
            <ul>
              <li><strong>Individual tap safety:</strong> Two wells 200 ft apart can tap different gravel lenses or depths. Always test your own well through a certified lab.</li>
              <li><strong>Site remediation design:</strong> The valley grid uses 100 m (~328 ft) blocks (25–50 m in focus studies)&mdash;too coarse for designing an excavation trench or septic setback.</li>
              <li><strong>Legal attribution:</strong> Screening proxies highlight where monitoring is needed; they are not proof of regulatory violation.</li>
            </ul>
          </div>
        </div>
      </section>

      <!-- =================================================================
           PART II — TECHNICAL REFERENCE FOR HYDROGEOLOGISTS & CONSULTANTS
           ================================================================= -->
      <div id="hiw-technical" class="hiw-part-banner is-tech">
        <p class="hiw-part-kicker">Part II · Technical Specification for Hydrogeologists &amp; Environmental Consultants</p>
        <h2 class="hiw-part-title">Numerical Formulation, MODFLOW 6 Parity, Adjoint Inversion &amp; RWPT Architecture</h2>
        <p class="hiw-part-sub">
          Designed for practitioners familiar with <strong>MODFLOW 6</strong>, <strong>MT3D-USGS / MODPATH / RW3D</strong>,
          <strong>PEST++</strong>, <strong>GMS</strong>, <strong>Visual MODFLOW Flex</strong>, or <strong>FEFLOW</strong>.
          Every solver residual, parameter value, and validation metric below comes directly from our reproducible GPU scripts and verification JSON outputs.
        </p>
      </div>

      <section class="doc-section">
        <h3 class="doc-section-title">5. Software Equivalence &amp; Solver Architecture</h3>
        <div class="hiw-kpi-strip num">
          <div class="hiw-kpi">
            <div class="hiw-kpi-val">0.0014 ft</div>
            <div class="hiw-kpi-lbl">L1 Wet MedAE vs. CPU MF6</div>
            <div class="hiw-kpi-sub">0.43 mm median diff; 0.00000% MB</div>
          </div>
          <div class="hiw-kpi">
            <div class="hiw-kpi-val">3.84 ft</div>
            <div class="hiw-kpi-lbl">USGS Head MedAE (n=163)</div>
            <div class="hiw-kpi-sub">Down from 6.66 ft via IFT adjoint K</div>
          </div>
          <div class="hiw-kpi">
            <div class="hiw-kpi-val">488 SPs</div>
            <div class="hiw-kpi-lbl">1915 Q1 – 2036 Q4 Transient</div>
            <div class="hiw-kpi-sub">256 historical + 232 modern/A-B</div>
          </div>
          <div class="hiw-kpi">
            <div class="hiw-kpi-val">0.00%</div>
            <div class="hiw-kpi-lbl">Sub-Model Fusion Drift</div>
            <div class="hiw-kpi-sub">All 7 calibrated anchors preserved</div>
          </div>
        </div>

        <figure class="hiw-figure">
          <p class="hiw-figure-title">Figure 4 — End-to-End GPU Modeling Pipeline &amp; Industry Software Equivalence</p>
          <div class="hiw-svg-wrap">${svgArchitectureEquivalenceDiagram()}</div>
          <figcaption class="hiw-figcaption">
            Rather than treating GPU execution as an approximation, Stage 1 solves the exact same 3D unconfined finite-volume
            Newton-Raphson equations as <strong>USGS MODFLOW 6 (GWF)</strong> in IEEE <code>float64</code>, enabling exact
            implicit-differentiation adjoint inversion (Stage 2) and multi-million-particle 3D RWPT transport (Stage 3) on a
            single NVIDIA RTX PRO 5000 Blackwell workstation (peak transport VRAM <code>${esc(peakVram)} GiB</code>).
          </figcaption>
        </figure>
      </section>

      <section class="doc-section">
        <h3 class="doc-section-title">6. Governing Equations &amp; 3D Spatial Discretization</h3>
        <p class="doc-prose">
          The regional flow model is a structured 6-layer, 3D unconfined/convertible finite-volume grid covering the entire
          Jackson Hole alluvial valley from Moose to Hoback Junction in <strong>NAD83 / UTM Zone 12N (EPSG:26912)</strong>.
        </p>

        <div class="hiw-eq-block">
          <span class="hiw-eq-label">3D Unconfined Finite-Volume Flow (MODFLOW 6 NPF + STO + Newton-Raphson Equivalent)</span>
          &nabla; &middot; [ K(x) &middot; s<sub>upw</sub>(h) &middot; &nabla;h ] + q<sub>RIV</sub>(h) + q<sub>GHB</sub>(h) + q<sub>RCH</sub> + q<sub>WEL</sub> = [ S<sub>y</sub> &middot; &part;s/&part;h + S<sub>s</sub> &middot; b &middot; s(h) ] &middot; (&part;h/&part;t)<br>
          &bull; Smooth convertible saturation s(h) &isin; [s<sub>min</sub>=10<sup>&minus;4</sup>, 1], upstream-weighted horizontal conductance, harmonic vertical conductance.<br>
          &bull; Solved per stress period in <code>float64</code> via damped Newton-Raphson (dh<sub>tol</sub> = 10<sup>&minus;4</sup> m, MB<sub>tol</sub> &lt; 0.05%) + preconditioned BiCGSTAB (rtol = 10<sup>&minus;8</sup>, h<sub>ref</sub> = 1900.0 m).
        </div>

        <div class="hiw-eq-block">
          <span class="hiw-eq-label">3D Lagrangian RWPT + Dual-Domain Markov IST + Zero-Variance Decay</span>
          X(t + &Delta;t) = X(t) + [ v(X)/R + &nabla;&middot;D(v)/R ]&Delta;t + &radic;(2 D(v) &Delta;t / R) &middot; &xi;, &nbsp;&nbsp; &xi; ~ N(0, I<sub>3</sub>)<br>
          &bull; Pore velocity v = q / n<sub>e</sub> interpolated trilinearly from face fluxes (q<sub>x</sub>, q<sub>y</sub>, q<sub>z</sub>); dry L1 terrace injections automatically route to deepest wet cell k<sub>wet</sub> (0 stalled particles).<br>
          &bull; Continuous-Time Markov Immobile-Storage Tailing (IST): exact 2-state transition matrix between mobile and immobile gravel-matrix pockets (capacity ratio &beta;, exchange rate k<sub>im</sub>).<br>
          &bull; Decaying species (NH<sub>3</sub>, Benzene, Pesticides, E. coli) use continuous zero-variance particle mass attenuation w<sub>i</sub> &larr; w<sub>i</sub> e<sup>&minus;&lambda;&Delta;t</sup> with fixed-lifetime FIFO ring-pools (&ge; 15 half-lives before slot reuse, &lt; 0.025% truncation error).
        </div>

        <div class="hiw-table-wrap">
          <table class="data-table num">
            <thead>
              <tr>
                <th>Layer</th>
                <th>Hydrogeologic Role</th>
                <th>Median Thickness</th>
                <th>Range (Min–Max)</th>
                <th>Active Cells</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td><strong>L1</strong></td>
                <td>Shallow water-table alluvium, hyporheic river exchange (RIV), shallow wells &amp; vadose interface</td>
                <td>28.0 m (91.9 ft)</td>
                <td>18.0 – 59.2 m</td>
                <td>77,770</td>
              </tr>
              <tr>
                <td><strong>L2</strong></td>
                <td>Upper-middle drinking-water gravel (primary WSEO domestic &amp; JAC monitoring screen zone)</td>
                <td>15.0 m (49.2 ft)</td>
                <td>15.0 m uniform</td>
                <td>77,770</td>
              </tr>
              <tr>
                <td><strong>L3</strong></td>
                <td>Lower drinking-water gravel &amp; municipal production screen horizon (Town / deep domestic)</td>
                <td>20.0 m (65.6 ft)</td>
                <td>20.0 m uniform</td>
                <td>77,770</td>
              </tr>
              <tr>
                <td><strong>L4</strong></td>
                <td>Intermediate glacial outwash / deep underflow beneath river channels</td>
                <td>35.0 m (114.8 ft)</td>
                <td>35.0 m uniform</td>
                <td>77,770</td>
              </tr>
              <tr>
                <td><strong>L5</strong></td>
                <td>Deep alluvial trough fill (thickens in central Snake River graben)</td>
                <td>45.0 m (147.6 ft)</td>
                <td>45.0 – 144.8 m</td>
                <td>77,770</td>
              </tr>
              <tr>
                <td><strong>L6</strong></td>
                <td>Basal cobble / fractured bedrock floor transition</td>
                <td>80.0 m (262.5 ft)</td>
                <td>80.0 m uniform</td>
                <td>77,770</td>
              </tr>
            </tbody>
          </table>
        </div>
        <p class="micro-note">
          <strong>Domain Footprint:</strong> <code>6 &times; 490 &times; 355</code> = 1,043,700 structured cells (<strong>466,620 active 3D cells</strong>;
          100 m &times; 100 m horizontal resolution; UTM 12N X: 504,550–539,950 m, Y: 4,788,050–4,836,950 m; 35.5 km &times; 49.0 km).
        </p>
      </section>

      <section class="doc-section">
        <h3 class="doc-section-title">7. Hydraulic Parameterization, Boundary Conditions &amp; 1915–2036 Forcing</h3>
        <div class="hiw-two-col">
          <div class="hiw-card">
            <p class="hiw-card-kicker">9-Zone Hydraulic Prior (Before Adjoint &Delta;log K)</p>
            <h4>Calibrated Base K<sub>h</sub> &amp; Anisotropy (K<sub>h</sub> / K<sub>v</sub> = 9.0)</h4>
            <ul>
              <li><strong>Zone 1 (Snake River Alluvium):</strong> 300 m/d</li>
              <li><strong>Zone 2 (Fish Creek / West Bank Alluvium):</strong> 240 m/d</li>
              <li><strong>Zone 3 (Gros Ventre Alluvial Fan):</strong> 105 m/d</li>
              <li><strong>Zone 4 (Older Glacial / Terrace Gravel):</strong> 65 m/d</li>
              <li><strong>Zone 5 (Colluvium / Glacial Till, n<sub>e</sub>=0.10):</strong> 14 m/d</li>
              <li><strong>Zone 6 (Fine-Grained / Low-K Terrace):</strong> 1.6 m/d</li>
              <li><strong>Zone 7 (JAC Glaciofluvial Apron):</strong> 780 m/d (L1 &times;0.08, deep &times;0.012)</li>
              <li><strong>Zone 8 (Snake Paleochannel):</strong> 415 m/d</li>
              <li><strong>Zone 9 (W. Gros Ventre Butte Bedrock):</strong> 0.30 m/d <em>(hard-pinned: &Delta;log K = 0.0)</em></li>
            </ul>
          </div>
          <div class="hiw-card">
            <p class="hiw-card-kicker">Boundary Packages &amp; Historical Hydrology</p>
            <h4>RIV, GHB, RCH, WEL &amp; Dam-Immune Regression</h4>
            <ul>
              <li><strong>RIV (2,401 cells):</strong> Snake Upper (c=0.9), Snake Lower (2.6), Fish Ck (3.2), Flat Ck (2.6), Gros Ventre (0.9), Hoback (1.4). Pre-levee 1915–1958 conductance smoothly ramps across the 1959–1964 USACE 24.5-mi levee construction.</li>
              <li><strong>GHB (980 cells):</strong> 490 northern inflow + 490 southern outflow head-dependent boundaries.</li>
              <li><strong>RCH:</strong> Base 0.00024 m/d + 0.60 orographic boost + 0.0030 m/d irrigation return flow, scaled quarterly.</li>
              <li><strong>WEL:</strong> Municipal pumping (incl. West Snow King &minus;538 gpm), Elk Refuge, TVWSD (1969+) &amp; APWSD (1972+) Class V UICs.</li>
              <li><strong>1915–1978 Forcing:</strong> Uses 1,467 monthly USGS Moran (13011000) + 891 Alpine (13022500) + 600 Flat Ck (13018750) records. Tributaries &amp; recharge use per-quarter log-power regression on unregulated intervening runoff <code>Q<sub>interv</sub> = max(Q<sub>13022500</sub> &minus; Q<sub>13011000</sub>, 10 cfs)</code> (R<sup>2</sup> = 0.82–0.996), preventing pre-1960 Jackson Lake Dam winter-shutoff bias. 1927 Q2 Kelly Flood adds +0.83 m Gros Ventre stage pulse.</li>
            </ul>
          </div>
        </div>
      </section>

      <section class="doc-section">
        <h3 class="doc-section-title">8. Solver Verification, Adjoint Inversion &amp; Calibration Benchmarks</h3>
        <p class="doc-prose">
          Instead of finite-difference PEST Jacobian matrices (which scale with the number of pilot points), we differentiate
          through the converged Newton-Raphson residual using the <strong>Implicit Function Theorem (IFT)</strong>:
          solving one linear adjoint system <code>J<sup>T</sup>&lambda; = &part;L/&part;h</code> gives the exact gradient with
          respect to all <strong>466,620</strong> active 3D cells simultaneously. Regularization uses 3D Tikhonov smoothing
          (<code>&lambda;<sub>h</sub> = 25.0</code>, <code>&lambda;<sub>v</sub> = 8.0</code>, <code>&lambda;<sub>0</sub> = 1.5</code>)
          across 65 Adam steps, keeping <code>&Delta;log K &isin; [&minus;1.153, +1.160]</code> (std = 0.469).
        </p>

        <div class="hiw-table-wrap">
          <table class="data-table num">
            <thead>
              <tr>
                <th>Verification / Calibration Benchmark</th>
                <th>Prior / Reference</th>
                <th>Post-Inversion / Achieved</th>
                <th>Status</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td><strong>GPU FV vs. CPU MODFLOW 6 (SP1 Parity)</strong></td>
                <td>CPU <code>mf6</code> gwf6 (2,690,465 m&sup3;/d)</td>
                <td>L1 wet MedAE <strong>0.0014 ft</strong> · USGS 0.0016 ft · WSEO 0.0009 ft</td>
                <td><span class="hiw-pill hiw-pill-pass">PASS</span></td>
              </tr>
              <tr>
                <td><strong>IFT Adjoint Gradient Gate (5 random 3D cells)</strong></td>
                <td>Central finite difference (&epsilon; = 10<sup>&minus;4</sup>)</td>
                <td>Transpose err <code>3.92e-16</code> · Max FD rel. error <strong>0.0%</strong></td>
                <td><span class="hiw-pill hiw-pill-pass">PASS</span></td>
              </tr>
              <tr>
                <td><strong>Volumetric Mass Balance (488 Transient SPs)</strong></td>
                <td>&lt; 0.05% inc. &amp; cum. gate</td>
                <td>Max |inc MB| = <strong>0.00000%</strong> · Max |cum MB| = <strong>0.00000%</strong></td>
                <td><span class="hiw-pill hiw-pill-pass">PASS</span></td>
              </tr>
              <tr>
                <td><strong>USGS Head Calibration (n = 163; 128 train / 35 held-out)</strong></td>
                <td>MedAE 6.66 ft (val 6.17 ft)</td>
                <td>MedAE <strong>3.84 ft</strong> (held-out val <strong>4.84 ft</strong>; bias &minus;1.54 ft)</td>
                <td><span class="hiw-pill hiw-pill-pass">IMPROVED</span></td>
              </tr>
              <tr>
                <td><strong>WSEO Well Head Calibration (n = 3,460; 745 held-out)</strong></td>
                <td>MedAE 8.29 ft (val 8.96 ft)</td>
                <td>MedAE <strong>6.41 ft</strong> (held-out val <strong>7.82 ft</strong>)</td>
                <td><span class="hiw-pill hiw-pill-pass">IMPROVED</span></td>
              </tr>
              <tr>
                <td><strong>1978 Q4 &rarr; 1979 Q1 Flow Seam (Half 1 &rarr; Half 2)</strong></td>
                <td>Seasonal Q4&rarr;Q1 baseline 0.78 m</td>
                <td>Wet L1 median |&Delta;h| = <strong>${esc(seamMedM)} m</strong> (mean ${esc(seamMeanM)} m)</td>
                <td><span class="hiw-pill hiw-pill-pass">SMOOTH</span></td>
              </tr>
              <tr>
                <td><strong>JAC Airport Gradient &amp; Velocity (JH-1 &rarr; JH-3)</strong></td>
                <td>USGS SIR 2013-5184 (32–40 ft/d, SSW)</td>
                <td>Grad <strong>0.00676</strong> · L2 vel <strong>37.9 ft/d</strong> · Azimuth <strong>222.8&deg;</strong></td>
                <td><span class="hiw-pill hiw-pill-pass">CALIBRATED</span></td>
              </tr>
            </tbody>
          </table>
        </div>

        <h4 style="margin:18px 0 8px 0;font-size:13.5px;color:var(--ink);">Multi-Scale Transport Parameters &amp; Zero-Dilution Sub-Model Fusion</h4>
        <p class="doc-prose">
          Four high-priority corridors are simulated at finer grid resolution (25–50 m) with specialized reaction kinetics,
          then fused into the 100 m valley grid via <strong>zero-dilution complement masking</strong> (pre-submodel bridge sources
          ramp smoothly prior to sub-model start and fade to zero inside sub-model footprints from 1996 onward, guaranteeing
          exact <code>0.00%</code> peak drift on all 7 calibrated anchors).
        </p>

        <div class="hiw-table-wrap">
          <table class="data-table num">
            <thead>
              <tr>
                <th>Species</th>
                <th>Transport Kinetics &amp; Pool</th>
                <th>Nested Fine Sub-Model</th>
                <th>2026 Calibrated Anchor</th>
                <th>Fused Drift</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td><strong>Nitrate (NO<sub>3</sub>-N)</strong></td>
                <td>Conservative (k=0), weak IST (&beta;=0.08), &Delta;t=10 d, 2.1M mass-weighted particles</td>
                <td>50 m Fish Creek (2.4M, source-tagged) + 50 m South Park (2.0M, coupled N)</td>
                <td>FC excess <strong>4.633 mg/L</strong><br>SP peak <strong>52.625 mg/L</strong></td>
                <td><strong>0.00%</strong></td>
              </tr>
              <tr>
                <td><strong>PFAS (PFOA/PFOS)</strong></td>
                <td>R = 1.4, exact Continuous-Time Markov IST, strictly 0.0 before 1979</td>
                <td>50 m JAC Airport 3D RWPT + IST (11/11 JAC wells verified vs. USGS/JAC)</td>
                <td>JAC L1 peak <strong>122.5 ppt</strong></td>
                <td><strong>0.00%</strong></td>
              </tr>
              <tr>
                <td><strong>Ammonia (NH<sub>3</sub>-N)</strong></td>
                <td>k = 0.025 d<sup>&minus;1</sup>, FIFO ring-pool (700k, 1,000 d = 36 t<sub>1/2</sub>)</td>
                <td>50 m South Park Markov NH<sub>4</sub><sup>+</sup>&rarr;NO<sub>3</sub><sup>&minus;</sup> + WGFD denitrification (0.0% stoich. err)</td>
                <td>WWTP L1 peak <strong>8.359 mg/L</strong></td>
                <td><strong>0.00%</strong></td>
              </tr>
              <tr>
                <td><strong>Benzene / LUST</strong></td>
                <td>R = 1.6–2.0, FIFO ring-pool (1.35M, 15.2 t<sub>1/2</sub>); resolved LUSTs shut off at exact NFA date</td>
                <td>25 m Downtown Jackson (2.0M, &Delta;t=1 d, O<sub>2</sub>-depleted core t<sub>1/2</sub>=60/120 d, 150/400 GPM dewatering)</td>
                <td>S0 <strong>1,040.0 ppb</strong><br>S1 923.1 · S2 871.4 ppb</td>
                <td><strong>0.00%</strong></td>
              </tr>
              <tr>
                <td><strong>Pesticides / Turf</strong></td>
                <td>t<sub>1/2</sub> = 180 d, FIFO ring-pool (1.05M, 20.3 t<sub>1/2</sub>), strictly 0.0 before 1946; &minus;50% at 1972 DDT ban</td>
                <td>100 m valley grid; 5 golf courses at exact opening years (1964–2009) + Walton Ranch VRP</td>
                <td>Walton VRP <strong>6.07 ppb</strong> (2036B: 1.42)</td>
                <td>—</td>
              </tr>
              <tr>
                <td><strong>E. coli Risk</strong></td>
                <td>t<sub>1/2</sub> = 14 d, &Delta;t = 2 d Q3 72-d bursts (240k/burst), vadose attenuation exp(&minus;d<sub>vad</sub>/4 ft)</td>
                <td>100 m valley bursts (explicit 1919, 1977/78, 2009/10, 2025/26 causality) + Theis drawdown module</td>
                <td>2025 WF <strong>0.0 CFU</strong><br>2026 WF <strong>950 CFU</strong></td>
                <td>—</td>
              </tr>
            </tbody>
          </table>
        </div>
      </section>

      <section id="hiw-calibration-data" class="doc-section">
        <h3 class="doc-section-title">9. Calibration Data &amp; Primary Sources by Pollutant</h3>
        <p class="doc-prose">
          Not every pollutant has the same density of public lab tests in Teton County. Four corridors have direct
          monitoring-well time series (<strong>Nitrate</strong>, <strong>PFAS</strong>, <strong>Ammonia</strong>, and
          <strong>Downtown Jackson Benzene</strong>), while valley-wide <strong>Pesticides</strong> and historical pre-1957
          septic loads rely more heavily on agency site registries and literature screening rates. Below is the exact
          field data, agency provenance, and known data gap behind each of the six modeled pollutants.
        </p>

        <div class="hiw-cal-list num">
          <!-- 1. Nitrate -->
          <article class="hiw-cal-card" style="border-left-color:#9a3e2a;">
            <div class="hiw-cal-head">
              <div class="hiw-cal-title-wrap">
                <span class="hiw-swatch" style="background:#9a3e2a;"></span>
                <h4 class="hiw-cal-title">Nitrate (NO<sub>3</sub>-N)</h4>
              </div>
              <div class="hiw-cal-head-right">
                <span class="hiw-pill hiw-pill-pass">Multi-Corridor Calibrated</span>
                <button type="button" class="btn-link" data-hiw-explore-pollutant="nitrate">Inspect Nitrate →</button>
              </div>
            </div>
            <div class="hiw-cal-cols">
              <div class="hiw-cal-col">
                <h5>Primary Data Sources</h5>
                <p>
                  <strong>USGS SIR 2013-5172</strong> (Fish Creek nitrogen load &amp; well network); <strong>EPA SDWIS</strong>
                  &amp; <strong>WYDEQ</strong> public water system compliance tests (Pub Place, O Bar B, Valley View);
                  National Water Quality Portal (<strong>WQP</strong>, 645 county stations); <strong>WYDEQ Class V UIC</strong>
                  inventory (36 non-geothermal facilities, incl. TVWSD 1969+ &amp; APWSD 1972+); <strong>WSEO</strong>
                  well permits (5,847 total; 2,668 unsewered domestic); U.S. Census (1915–2026).
                </p>
              </div>
              <div class="hiw-cal-col">
                <h5>Observed Data Used to Calibrate</h5>
                <p>
                  <strong>Fish Creek (7 USGS wells):</strong> A-R1D-W1 (obs med 0.32 / max 4.3 mg/L vs. mod 0.20),
                  A-Wck-W1 (0.33 vs. 0.28), Wilson-NE (0.38 vs. 0.33), TetonPines-N (0.23 vs. 0.22), A-R3D-W1, Resor-GW,
                  ShootingStar-E, plus USGS watershed load budget (44,671 kg/yr total; 10,623 kg/yr added).<br>
                  <strong>South Park (6 targets):</strong> 30-yr <strong>Pub Place</strong> (WY5601258) rise
                  (1995: 2.45 &rarr; 2014: 6.9 &rarr; 2023: 10.6 &rarr; Mar 2024: 14.8 mg/L vs. mod 16.24),
                  <strong>O Bar B</strong> (6.1 vs. 5.97), <strong>Valley View</strong> (6.4 vs. 6.50),
                  <strong>Old West Cabins</strong> (4.24 vs. 4.18), <strong>USGS-432730110474601</strong> (3.5 vs. 2.54),
                  and sewered <strong>Rafter J control</strong> (0.2 vs. 0.43 mg/L).
                </p>
              </div>
              <div class="hiw-cal-col">
                <h5>Estimated / Unsampled Gaps</h5>
                <p>
                  Pre-1957 residential septic loading before Wyoming&rsquo;s Groundwater Act (reconstructed from Census population
                  strictly on the <em>Estimated</em> track), private household wells outside PWS/USGS monitoring networks, and
                  parcel-level lawn/golf fertilizer leach fractions (modeled at <code>f_leach = 0.20</code>).
                </p>
              </div>
            </div>
          </article>

          <!-- 2. PFAS -->
          <article class="hiw-cal-card" style="border-left-color:#2c5d7c;">
            <div class="hiw-cal-head">
              <div class="hiw-cal-title-wrap">
                <span class="hiw-swatch" style="background:#2c5d7c;"></span>
                <h4 class="hiw-cal-title">PFAS (PFOA / PFOS)</h4>
              </div>
              <div class="hiw-cal-head-right">
                <span class="hiw-pill hiw-pill-pass">Site-Calibrated (11 JAC Wells)</span>
                <button type="button" class="btn-link" data-hiw-explore-pollutant="pfas">Inspect PFAS →</button>
              </div>
            </div>
            <div class="hiw-cal-cols">
              <div class="hiw-cal-col">
                <h5>Primary Data Sources</h5>
                <p>
                  <strong>Jackson Hole Airport Board (JAC)</strong> &amp; <strong>WYDEQ</strong> PFAS Site Investigation
                  monitoring reports (2019–2025); <strong>USGS SIR 2013-5184</strong> (airport aquifer gradient &amp; seepage
                  velocity 32–40 ft/d); FAA Part 139 AFFF operational timeline (1979 start through Oct 2023 fluorine-free
                  transition); WYDEQ UIC/septic records for secondary non-airport screening proxies.
                </p>
              </div>
              <div class="hiw-cal-col">
                <h5>Observed Data Used to Calibrate</h5>
                <p>
                  <strong>11 JAC monitoring wells:</strong> upgradient non-detects (<strong>CT Control Tower</strong>,
                  <strong>JH-1</strong>, <strong>JH-DI1</strong>) and downgradient detections (<strong>JH-3</strong> peak
                  382 ppt PFOS Feb 2020; <strong>JH-1.5R</strong> 21–190 ppt; <strong>JH-1.5D</strong> ~43 ppt;
                  <strong>JH-2</strong> 117 ppt PFOS / 11.5 ppt PFOA Feb 2020; plus <strong>JH-3DR</strong>,
                  <strong>JH-2.5</strong>, <strong>JH-3.5</strong>, <strong>JH-4R</strong> &gt; 4 ppt EPA MCL).
                  Modeled L2 seepage velocity matches USGS SIR 2013-5184 (37.9 ft/d, SSW azimuth 222.8&deg;).
                </p>
              </div>
              <div class="hiw-cal-col">
                <h5>Estimated / Unsampled Gaps</h5>
                <p>
                  Exact annual AFFF release volumes from 1979–2018 (inversely calibrated against 2020–2024 monitoring wells),
                  private residential well tests south of the Gros Ventre River / Wenzel Lane corridor, and diffuse non-airport
                  commercial/septic PFAS (quarantined to the <em>Estimated</em> track).
                </p>
              </div>
            </div>
          </article>

          <!-- 3. Ammonia -->
          <article class="hiw-cal-card" style="border-left-color:#9e6b24;">
            <div class="hiw-cal-head">
              <div class="hiw-cal-title-wrap">
                <span class="hiw-swatch" style="background:#9e6b24;"></span>
                <h4 class="hiw-cal-title">Ammonia (NH<sub>3</sub>-N)</h4>
              </div>
              <div class="hiw-cal-head-right">
                <span class="hiw-pill hiw-pill-pass">Well-Calibrated (6 Wells)</span>
                <button type="button" class="btn-link" data-hiw-explore-pollutant="ammonia">Inspect Ammonia →</button>
              </div>
            </div>
            <div class="hiw-cal-cols">
              <div class="hiw-cal-col">
                <h5>Primary Data Sources</h5>
                <p>
                  <strong>Town of Jackson Wastewater Treatment Plant (WWTP)</strong> &amp; <strong>WYDEQ</strong> groundwater
                  compliance monitoring (unlined aeration lagoons Cells 1–5, online 1978); <strong>Wyoming Game &amp; Fish
                  Department (WGFD)</strong> downgradient South Park habitat wells; <strong>WYPDES</strong> discharge permits
                  (6 valley facilities); historical Town of Jackson 1919–1978 Flat Creek outfall records.
                </p>
              </div>
              <div class="hiw-cal-col">
                <h5>Observed Data Used to Calibrate</h5>
                <p>
                  <strong>6 downgradient WWTP &amp; WGFD monitoring wells:</strong> <strong>WWTP Well #4</strong>
                  (0.40–4.75 mg/L, mean 1.4), <strong>WWTP #5</strong> (1.80–7.50, mean 4.8), <strong>WWTP #7</strong>
                  (0.55–7.75, mean 4.9), <strong>WWTP #8</strong> (0.80–3.50, mean 2.0), <strong>WGF #2</strong>
                  (3.50–5.30, mean 4.4), and <strong>WGF #3</strong> (1.30–2.10, mean 1.7 mg/L)&mdash;all above Wyoming&rsquo;s
                  0.50 mg/L Class I limit. Coupled Markov NH<sub>4</sub><sup>+</sup>&rarr;NO<sub>3</sub><sup>&minus;</sup>
                  conversion preserves 0.0% N mass error.
                </p>
              </div>
              <div class="hiw-cal-col">
                <h5>Estimated / Unsampled Gaps</h5>
                <p>
                  Recent post-2015 WWTP lagoon liner seepage rates and seasonal dissolved-oxygen swings along the South Park
                  wetland fringe (see <button type="button" class="btn-link" data-hiw-wiki="records">Public Records</button>
                  for copy-ready WYDEQ WWTP monitoring requests); pre-1978 Flat Creek outfall loads are historical estimates.
                </p>
              </div>
            </div>
          </article>

          <!-- 4. Benzene / Fuel -->
          <article class="hiw-cal-card" style="border-left-color:#8c2d52;">
            <div class="hiw-cal-head">
              <div class="hiw-cal-title-wrap">
                <span class="hiw-swatch" style="background:#8c2d52;"></span>
                <h4 class="hiw-cal-title">Benzene / Fuel (LUST)</h4>
              </div>
              <div class="hiw-cal-head-right">
                <span class="hiw-pill hiw-pill-pass">Site-Calibrated + 52 LUSTs</span>
                <button type="button" class="btn-link" data-hiw-explore-pollutant="benzene">Inspect Benzene →</button>
              </div>
            </div>
            <div class="hiw-cal-cols">
              <div class="hiw-cal-col">
                <h5>Primary Data Sources</h5>
                <p>
                  <strong>WYDEQ Solid &amp; Hazardous Waste Division (SHWD)</strong> Leaking Underground Storage Tank
                  (<strong>LUST</strong>) database (52 valley releases: 6 Open + 46 Resolved with NFA dates, incl. Teton Texaco
                  1986+, Fireside Resort Wilson 2012+, Wilson Gas <code>0-001098</code> resolved Jul 23, 2024);
                  <strong>WYDEQ VRP</strong> (7 sites, 6 petroleum/benzene); <strong>WYDEQ UST</strong> tank registry (124 tanks);
                  Downtown Jackson Mogul / N. Cache St. remediation &amp; dewatering filings.
                </p>
              </div>
              <div class="hiw-cal-col">
                <h5>Observed Data Used to Calibrate</h5>
                <p>
                  <strong>Downtown Jackson corridor (25 m sub-model):</strong> LNAPL smear zone from 417 N. Glenwood
                  (Teton Texaco) to 235 N. Cache (Mogul sump, 273 ppb), 50 S. Millward, and 175 N. Jackson toward the
                  West Snow King municipal well (&minus;538 gpm), calibrated to observed <strong>1,040 ppb</strong> L1 peak
                  (208&times; the 5 ppb EPA MCL; dissolution 3,878.5 g/d) with O<sub>2</sub>-depleted core half-life switching
                  (60 d aerobic / 120 d core &gt; 200 ppb).
                </p>
              </div>
              <div class="hiw-cal-col">
                <h5>Estimated / Unsampled Gaps</h5>
                <p>
                  Individual monitoring-well logs for the remaining 51 LUSTs and 124 registered USTs are not publicly digitized in
                  machine-readable form, so non-downtown LUSTs use agency open/NFA dates with standardized BTEX source tiers;
                  pre-1982 historic filling stations appear only on the <em>Estimated</em> track.
                </p>
              </div>
            </div>
          </article>

          <!-- 5. Pesticides / Turf -->
          <article class="hiw-cal-card" style="border-left-color:#4a6b53;">
            <div class="hiw-cal-head">
              <div class="hiw-cal-title-wrap">
                <span class="hiw-swatch" style="background:#4a6b53;"></span>
                <h4 class="hiw-cal-title">Pesticides / Turf</h4>
              </div>
              <div class="hiw-cal-head-right">
                <span class="hiw-pill hiw-pill-warn">Screening + 5 Golf / 1 VRP</span>
                <button type="button" class="btn-link" data-hiw-explore-pollutant="pesticides">Inspect Pesticides →</button>
              </div>
            </div>
            <div class="hiw-cal-cols">
              <div class="hiw-cal-col">
                <h5>Primary Data Sources</h5>
                <p>
                  <strong>WYDEQ Voluntary Remediation Program (VRP)</strong> registry (<strong>Walton Ranch VRP 58.156</strong>,
                  2007+, documented pesticide &amp; petroleum site); Teton County parcel &amp; opening records for all
                  <strong>5 irrigated golf courses</strong> (JH Golf &amp; Tennis 1964, Teton Pines 1987, 3 Creek 2004,
                  Snake River Sporting Club 2007, Shooting Star 2009&mdash;661 total irrigated acres); <strong>USGS NAWQA / WQP</strong>
                  screening records; U.S. EPA 1972 federal DDT ban &amp; post-1946 2,4-D history.
                </p>
              </div>
              <div class="hiw-cal-col">
                <h5>Observed Data Used to Calibrate</h5>
                <p>
                  Public pesticide groundwater lab detections in Teton County are sparse compared with nitrate or PFAS.
                  Verified sources anchor exact site footprints and opening/remediation dates (Walton Ranch VRP scaled to a
                  localized 6.1 ppb screening plume; golf courses turn on strictly at their documented opening year;
                  1915–1945 strictly 0.0 ppb).
                </p>
              </div>
              <div class="hiw-cal-col">
                <h5>Estimated / Unsampled Gaps</h5>
                <p>
                  <strong>Lowest public lab coverage among the 6 pollutants.</strong> Golf-turf leaching, residential lawn
                  herbicide rates, and 1946–1984 agricultural 2,4-D/DDT applications are literature-based screening proxies
                  (<em>Estimated</em> track, t<sub>1/2</sub> = 180 d). Targeted multi-residue pesticide well sampling would
                  directly refine this layer.
                </p>
              </div>
            </div>
          </article>

          <!-- 6. E. coli -->
          <article class="hiw-cal-card" style="border-left-color:#1f7a6e;">
            <div class="hiw-cal-head">
              <div class="hiw-cal-title-wrap">
                <span class="hiw-swatch" style="background:#1f7a6e;"></span>
                <h4 class="hiw-cal-title">E. coli Bacteria</h4>
              </div>
              <div class="hiw-cal-head-right">
                <span class="hiw-pill hiw-pill-tech">Event-Anchored + 20 303(d) Streams</span>
                <button type="button" class="btn-link" data-hiw-explore-pollutant="ecoli">Inspect E. coli →</button>
              </div>
            </div>
            <div class="hiw-cal-cols">
              <div class="hiw-cal-col">
                <h5>Primary Data Sources</h5>
                <p>
                  <strong>Town of Jackson</strong> &amp; <strong>EPA Region 8</strong> Revised Total Coliform Rule (RTCR) &amp;
                  Ground Water Rule (40 CFR 141.402–403) notices (<strong>PWSID WY5600213</strong>, Sep 2026 boil advisory);
                  <strong>WYDEQ / EPA CWA &sect; 303(d)</strong> impaired-streams GIS layer (20 Teton County reaches, incl.
                  Flat Creek &amp; Fish Creek); <strong>WQP</strong> &amp; <strong>Teton Conservation District (TCD)</strong>
                  bacteria monitoring; <strong>USGS WRI 95-4204</strong> wellfield hydrogeology.
                </p>
              </div>
              <div class="hiw-cal-col">
                <h5>Observed Data Used to Calibrate</h5>
                <p>
                  Anchored to the <strong>Sep 2026 Town of Jackson boil-water advisory</strong> (Elk Refuge wellfield GWR
                  triggered source detection, modeled strictly in 2026 with 0.0 CFU/100 mL in 2025, paired with our Theis
                  drawdown / GWUDI screening model), Wyoming&rsquo;s 126 CFU/100 mL recreation threshold on impaired streams,
                  the 1978 Flat Creek sewer-to-WWTP switchover, and Wilson&rsquo;s 2010 municipal sewer cutoff.
                </p>
              </div>
              <div class="hiw-cal-col">
                <h5>Estimated / Unsampled Gaps</h5>
                <p>
                  Because <em>E. coli</em> decays quickly (t<sub>1/2</sub> &asymp; 14 d) and attenuates strongly through
                  unsaturated soil (<code>exp(&minus;d<sub>vad</sub> / 4 ft)</code>), valley maps depict peak late-summer (Q3)
                  vulnerability bursts rather than continuous plumes; historical livestock and grazing runoff sit on the
                  <em>Estimated</em> track.
                </p>
              </div>
            </div>
          </article>
        </div>
      </section>

      <section class="doc-section">
        <h3 class="doc-section-title">10. Engineering Limitations, Uncertainty &amp; Guidance for Site-Scale Studies</h3>
        <div class="hiw-card">
          <ul>
            <li>
              <strong>Spatial Resolution &amp; Nesting Guidance:</strong> The regional <code>100 m</code> cell size (and
              <code>25–50 m</code> focus sub-models) resolves multi-kilometer alluvial plumes and capture zones but averages
              sub-100 m heterogeneities (cobble channels, thin clay lenses, individual septic trenches). For Phase II remedial
              design, dewatering permits, or site-specific setback variances, consultants should build a local <code>3–15 m</code>
              MODFLOW 6 LGR/USG child grid and use our quarterly regional heads (<code>h_l1..h_l6</code>) as outer
              <code>CHD</code>/<code>GHB</code> boundary conditions.
            </li>
            <li>
              <strong>Quarterly Stress Periods vs. Peak Snowmelt Transients:</strong> 91.25-day stress periods capture seasonal
              water-budget shifts and multi-decade advection accurately, but damp short-duration May–June stage spikes. At the
              airport monitoring transect (JH-1–JH-4), modeled quarterly-mean annual head swing is <code>~1.2 ft</code> compared
              with <code>~7.6–8.8 ft</code> observed instantaneous peak-to-trough swings (documented transparently in
              <code>gpu_calibration.json</code>). Short-timescale pathogen/dewatering episodes are therefore handled by dedicated
              <code>1–2 d</code> sub-models.
            </li>
            <li>
              <strong>Lumped First-Order Kinetics vs. Full Reactive Geochemistry:</strong> Beyond the coupled Markov
              NH<sub>4</sub><sup>+</sup>&rarr;NO<sub>3</sub><sup>&minus;</sup> nitrification and wetland denitrification in South
              Park and oxygen-depleted core half-life switching in Downtown Jackson Benzene, the valley-wide engine does not solve
              PHREEQC/PHT3D multi-component redox equilibrium (Fe/Mn/SO<sub>4</sub><sup>2&minus;</sup> terminal electron acceptors
              or polyfluoroalkyl PFAS precursor transformation).
            </li>
            <li>
              <strong>Historical Data Gaps (Pre-1957 &amp; Pre-1954):</strong> Wyoming did not mandate domestic well permitting
              until 1947/1957 (only 32 WSEO permits pre-1950 vs. 2,593 Census residents), and Alpine gauge 13022500 starts
              continuously in 1954. Pre-1957 residential septic loading is strictly quarantined on the <em>Estimated</em> track so
              the <em>Verified</em> track remains 100% regulatory-anchored.
            </li>
            <li>
              <strong>Two-Tier Static Browser Binaries vs. Full Scientific Arrays:</strong> To run smoothly on tablets without a backend
              server, browser delivery uses a two-tier architecture: <strong>Tier 1 (<code>VPL1</code>, <code>${esc(tier1Kb)} KB</code> raw)</strong>
              preserves the full-resolution <code>360&times;480</code>, 8-bit, 4-horizon 2026 Today snapshot (~3% relative log resolution),
              while <strong>Tier 2 (<code>VPH2</code>, <code>${esc(totalVphMb)} MB</code> raw / <code>${esc(totalVphGzMb)} MB</code> gzip across all 6 species)</strong>
              stores the 1915–2036 timeline on a <code>180&times;240</code> peak-preserving grid with anchored 4-bit nibble-packed RLE
              (exact advisory &amp; MCL contour anchors, keeping all-species tablet JS RAM <code>&lt; 10 MB</code> and initial map load
              <code>&lt; 1 MiB</code> gzip). All unquantized <code>float32</code> 3D concentration fields and <code>float64</code> flow
              budgets are reproducibly generated by the open Python/PyTorch scripts.
            </li>
          </ul>
        </div>

        <div style="display:flex;flex-wrap:wrap;gap:10px;margin-top:16px;">
          <button type="button" class="btn-action" data-hiw-explore="all">Explore the 112-Year Plume Map →</button>
          <button type="button" class="hiw-jump-btn" data-hiw-wiki="methodology">View Detailed Calibration &amp; Source Tables</button>
          <button type="button" class="hiw-jump-btn" data-hiw-wiki="records">Copy Public Records Requests</button>
        </div>
      </section>
    </div>
  `;

  container.addEventListener("click", (e) => {
    const scrollBtn = e.target.closest("[data-hiw-scroll]");
    if (scrollBtn) {
      const targetId = scrollBtn.getAttribute("data-hiw-scroll");
      const el = targetId ? container.querySelector(`#${targetId}`) : null;
      if (el) {
        el.scrollIntoView({ behavior: "smooth", block: "start" });
      }
      return;
    }
    const expBtn = e.target.closest("[data-hiw-explore]");
    if (expBtn && typeof onOpenExplore === "function") {
      onOpenExplore({ focusArea: "all" });
      return;
    }
    const polBtn = e.target.closest("[data-hiw-explore-pollutant]");
    if (polBtn && typeof onOpenExplore === "function") {
      const pol = polBtn.getAttribute("data-hiw-explore-pollutant");
      onOpenExplore({ focusArea: "all", contaminants: pol ? [pol] : undefined });
      return;
    }
    const wikiBtn = e.target.closest("[data-hiw-wiki]");
    if (wikiBtn && typeof onOpenWikiSection === "function") {
      onOpenWikiSection(wikiBtn.getAttribute("data-hiw-wiki"));
    }
  });
}
