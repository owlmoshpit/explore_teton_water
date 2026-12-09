// Town of Jackson September 2026 E. coli Boil Water Advisory Explainer (#ecoli)
// Tufte-style interactive hydrogeologic & regulatory diagnostic view.

import { esc, fmtNum, safeUrl } from "./shared.js";
import {
  ECOLI_PRESETS,
  ELK_REFUGE_DEFAULTS,
  clampParams,
  evaluateEcoliScenarios,
  sampleDrawdownProfile,
  sampleRecoveryCurve,
  sampleWashoutCurve,
} from "./ecoli_model.js";

const SVG_NS = "http://www.w3.org/2000/svg";

const PATHWAY_TABS = [
  {
    id: "ambient_aquifer",
    code: "A",
    label: "A. Ambient Aquifer",
    short: "Surface → 40 ft vadose → gravel",
  },
  {
    id: "pumping_gwudi",
    code: "B",
    label: "B. Pumping Cone (GWUDI)",
    short: "Induced Flat Creek drawdown",
  },
  {
    id: "idle_borehole",
    code: "C",
    label: "C. Idle Borehole & Purge",
    short: "14 d standing column + washout",
  },
  {
    id: "raw_tap_chlorine",
    code: "D",
    label: "D. Raw Tap + Cl₂ Barrier",
    short: "EPA GWR raw sample vs treated tap",
  },
];

const SLIDER_SPECS = [
  {
    key: "daysIdle",
    label: "Days Well Idle",
    min: 0,
    max: 30,
    step: 0.5,
    fmt: (v) => `${Number(v).toFixed(v % 1 === 0 ? 0 : 1)} d`,
  },
  {
    key: "pumpingRateGpm",
    label: "Rated Pump Rate",
    min: 0,
    max: 2500,
    step: 50,
    fmt: (v) => `${Math.round(v).toLocaleString("en-US")} gpm`,
  },
  {
    key: "purgeVolumes",
    label: "Repeat Purge",
    min: 0,
    max: 8,
    step: 0.25,
    fmt: (v) => `${Number(v).toFixed(2)}× bore`,
  },
  {
    key: "chlorineMgL",
    label: "Chlorine Residual",
    min: 0,
    max: 1.5,
    step: 0.05,
    fmt: (v) => `${Number(v).toFixed(2)} mg/L`,
  },
  {
    key: "creekDistFt",
    label: "Flat Creek Distance",
    min: 50,
    max: 600,
    step: 25,
    fmt: (v) => `${Math.round(v)} ft`,
  },
];

function fmtMpn(val) {
  if (!Number.isFinite(val) || val < 0.001) return "<0.001";
  if (val < 0.1) return val.toFixed(3);
  if (val < 10) return val.toFixed(2);
  return val.toFixed(1);
}

function fmtSciMpn(val) {
  if (!Number.isFinite(val) || val <= 0) return "0";
  if (val >= 0.01) return fmtMpn(val);
  const exp = Math.floor(Math.log10(val));
  const mant = val / Math.pow(10, exp);
  return `${mant.toFixed(1)}×10^${exp}`;
}

function lerpHex(hexA, hexB, tRaw) {
  const t = Math.max(0, Math.min(1, tRaw));
  const a = parseInt(hexA.slice(1), 16);
  const b = parseInt(hexB.slice(1), 16);
  const ar = (a >> 16) & 255;
  const ag = (a >> 8) & 255;
  const ab = a & 255;
  const br = (b >> 16) & 255;
  const bg = (b >> 8) & 255;
  const bb = b & 255;
  const r = Math.round(ar + (br - ar) * t);
  const g = Math.round(ag + (bg - ag) * t);
  const bl = Math.round(ab + (bb - ab) * t);
  return `#${((1 << 24) | (r << 16) | (g << 8) | bl).toString(16).slice(1)}`;
}

function renderLink(url, label) {
  const href = safeUrl(url);
  if (!href) return esc(label || "");
  return `<a href="${esc(href)}" target="_blank" rel="noopener noreferrer">${esc(label || href)}</a>`;
}

function statusPillHtml(status) {
  if (status === "match") return `<span class="ecoli-pill is-match">Match</span>`;
  if (status === "partial") return `<span class="ecoli-pill is-partial">Conditional</span>`;
  return `<span class="ecoli-pill is-fail">Fails</span>`;
}

function buildWaterTablePath(profile, sWellPx, sCreekPx) {
  // Maps creek (x=166) -> well casing left wall (x=456) smoothly using the sampled Theis profile
  // Left of creek (x=64..166) stays near static water table (y=176 + sCreekPx * 0.4)
  const yStatic = 176;
  const pts = [];
  pts.push(`M 64 ${(yStatic + sCreekPx * 0.3).toFixed(1)}`);
  pts.push(`L 166 ${(yStatic + sCreekPx).toFixed(1)}`);

  const steps = 16;
  const xStart = 166;
  const xEnd = 456;
  for (let i = 1; i <= steps; i++) {
    const frac = i / steps; // 0 at creek, 1 at well
    const x = xStart + frac * (xEnd - xStart);
    // Logarithmic Theis-like bend toward well casing
    const bend = Math.pow(frac, 2.35);
    const y = yStatic + sCreekPx + (sWellPx - sCreekPx) * bend;
    pts.push(`L ${x.toFixed(1)} ${y.toFixed(1)}`);
  }
  // Right side of well (symmetric mirror from x=492 to x=626)
  const rightPts = [];
  for (let i = 0; i <= 10; i++) {
    const frac = i / 10; // 0 at well right wall, 1 at far right
    const x = 492 + frac * (626 - 492);
    const bend = Math.pow(1 - frac, 2.35);
    const y = yStatic + sCreekPx + (sWellPx - sCreekPx) * bend;
    rightPts.push(`${i === 0 ? "M" : "L"} ${x.toFixed(1)} ${y.toFixed(1)}`);
  }

  // Saturated fill polygon on left of well + right of well
  const satLeft =
    `${pts.join(" ")} L 456 402 L 64 402 Z`;
  const satRight =
    `${rightPts.join(" ")} L 626 402 L 492 402 Z`;

  return {
    lineLeft: pts.join(" "),
    lineRight: rightPts.join(" "),
    satLeft,
    satRight,
  };
}

function buildWashoutChartSvg(evalRes) {
  const { params, idleBoreholeSlug: bore } = evalRes;
  const W = 430;
  const H = 228;
  const padL = 44;
  const padR = 16;
  const padT = 20;
  const padB = 34;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const xMax = 8.0;
  const yMax = 20.0;
  const sx = (v) => padL + (Math.max(0, Math.min(xMax, v)) / xMax) * plotW;
  const sy = (m) => padT + plotH - (Math.max(0, Math.min(yMax, m)) / yMax) * plotH;

  const curvePts = sampleWashoutCurve(
    bore.cStagnantMpn,
    [0, 0.15, 0.25, 0.4, 0.6, 0.8, 1, 1.3, 1.6, 2, 2.4, 2.83, 3.2, 3.5, 4, 4.5, 5, 6, 7, 8]
  );
  const pathD = curvePts
    .map((pt, i) => `${i === 0 ? "M" : "L"} ${sx(pt.volumes).toFixed(1)} ${sy(pt.mpn).toFixed(1)}`)
    .join(" ");
  const areaD = `${pathD} L ${sx(8).toFixed(1)} ${sy(0).toFixed(1)} L ${sx(0).toFixed(1)} ${sy(0).toFixed(1)} Z`;

  const yEpa = sy(ELK_REFUGE_DEFAULTS.epaPositiveMpn);
  const xGrab = sx(0.25);
  const yGrab = sy(bore.initialGrabMpn);
  const xCur = sx(params.purgeVolumes);
  const yCur = sy(bore.repeatSampleMpn);
  const xClear = bore.purgeToClearVolumes > 0 ? sx(Math.min(xMax, bore.purgeToClearVolumes)) : null;

  const yTicks = [0, 5, 10, 15, 20];
  const xTicks = [0, 2, 4, 6, 8];

  // Prevent label overlap between initial grab (0.25x) and live purge pin when close
  const grabCurClose = Math.abs(params.purgeVolumes - 0.25) < 0.75;
  const curLabelAnchor = params.purgeVolumes > 5.8 ? "end" : "start";
  const curLabelDx = params.purgeVolumes > 5.8 ? -8 : 8;
  const curLabelDy = grabCurClose ? 16 : -9;

  return `
    <svg class="ecoli-chart-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="Wellbore purge washout curve showing exponential E. coli decline versus bore volumes purged">
      <rect x="${padL}" y="${padT}" width="${plotW}" height="${plotH}" fill="#fcfbf8" stroke="#e4e1d9" stroke-width="1" />

      ${yTicks
        .map((t) => {
          const y = sy(t);
          return `<line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="${t === 0 ? "#bbb6aa" : "#ece9e1"}" stroke-width="1" />
                  <text x="${padL - 6}" y="${(y + 3.5).toFixed(1)}" text-anchor="end" class="ecoli-axis-tick">${t}</text>`;
        })
        .join("")}

      ${xTicks
        .map((t) => {
          const x = sx(t);
          return `<line x1="${x.toFixed(1)}" y1="${padT + plotH}" x2="${x.toFixed(1)}" y2="${padT + plotH + 4}" stroke="#8d8a82" stroke-width="1" />
                  <text x="${x.toFixed(1)}" y="${padT + plotH + 15}" text-anchor="middle" class="ecoli-axis-tick">${t}×</text>`;
        })
        .join("")}

      <!-- EPA 1.0 MPN positive threshold -->
      <line x1="${padL}" y1="${yEpa.toFixed(1)}" x2="${W - padR}" y2="${yEpa.toFixed(1)}" stroke="#a84a28" stroke-width="1.2" stroke-dasharray="4 3" />
      <text x="${W - padR - 4}" y="${(yEpa - 5).toFixed(1)}" text-anchor="end" class="ecoli-chart-thresh">EPA positive ≥ 1.0 MPN/100 mL</text>

      <!-- Purge-to-clear vertical reference -->
      ${
        xClear !== null
          ? `<line x1="${xClear.toFixed(1)}" y1="${yEpa.toFixed(1)}" x2="${xClear.toFixed(1)}" y2="${padT + plotH}" stroke="#4a6b53" stroke-width="1" stroke-dasharray="2 2" />
             <text x="${(xClear + 4).toFixed(1)}" y="${(padT + 14).toFixed(1)}" class="ecoli-chart-note-moss">Clears at ${bore.purgeToClearVolumes.toFixed(2)}× (${Math.round(bore.purgeToClearGal).toLocaleString("en-US")} gal)</text>`
          : `<text x="${padL + 8}" y="${padT + 16}" class="ecoli-chart-note-moss">No stagnant slug at ${params.daysIdle.toFixed(1)} d idle</text>`
      }

      <!-- Exponential washout curve -->
      <path d="${areaD}" fill="rgba(168, 74, 40, 0.08)" />
      <path d="${pathD}" fill="none" stroke="#a84a28" stroke-width="2" />

      <!-- Initial 0.25x Raw Grab point -->
      <circle cx="${xGrab.toFixed(1)}" cy="${yGrab.toFixed(1)}" r="4.5" fill="${bore.initialGrabPositive ? "#a84a28" : "#4a6b53"}" stroke="#ffffff" stroke-width="1.5" />
      <text x="${(xGrab + 8).toFixed(1)}" y="${Math.max(padT + 26, yGrab - 5).toFixed(1)}" class="ecoli-chart-pin-label" fill="${bore.initialGrabPositive ? "#a84a28" : "#4a6b53"}">
        0.25× grab: ${fmtMpn(bore.initialGrabMpn)} MPN
      </text>

      <!-- Live slider purge point -->
      <line x1="${xCur.toFixed(1)}" y1="${padT}" x2="${xCur.toFixed(1)}" y2="${padT + plotH}" stroke="#2c5d7c" stroke-width="1.1" stroke-dasharray="3 2" opacity="0.6" />
      <circle cx="${xCur.toFixed(1)}" cy="${yCur.toFixed(1)}" r="5" fill="${bore.repeatPositive ? "#a84a28" : "#2c5d7c"}" stroke="#ffffff" stroke-width="1.6" />
      <text x="${(xCur + curLabelDx).toFixed(1)}" y="${Math.min(padT + plotH - 8, Math.max(padT + 38, yCur + curLabelDy)).toFixed(1)}" text-anchor="${curLabelAnchor}" class="ecoli-chart-pin-label" fill="${bore.repeatPositive ? "#a84a28" : "#2c5d7c"}">
        ${params.purgeVolumes.toFixed(2)}× purge: ${fmtMpn(bore.repeatSampleMpn)} MPN (${bore.repeatPositive ? "POS" : "ND"})
      </text>

      <!-- Axis labels -->
      <text x="${(padL + plotW / 2).toFixed(1)}" y="${H - 5}" text-anchor="middle" class="ecoli-axis-title">Bore Volumes Purged (1× = ${Math.round(bore.boreVolGal).toLocaleString("en-US")} gal)</text>
      <text transform="rotate(-90 13 ${(padT + plotH / 2).toFixed(1)})" x="13" y="${(padT + plotH / 2).toFixed(1)}" text-anchor="middle" class="ecoli-axis-title">Raw E. coli (MPN/100 mL)</text>
    </svg>
  `;
}

function buildRecoveryChartSvg(evalRes) {
  const { params, pumpingGwudi: gwudi } = evalRes;
  const W = 430;
  const H = 228;
  const padL = 44;
  const padR = 16;
  const padT = 20;
  const padB = 34;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const daysList = [0, 0.25, 0.5, 1, 2, 3, 5, 7, 10, 14, 18, 22, 26, 30];
  const pts = sampleRecoveryCurve(params, daysList);
  const sMaxActive = Math.max(5, Math.ceil((gwudi.sWellActiveFt * 1.15) / 2) * 2);
  const xMax = 30;

  const sx = (d) => padL + (Math.max(0, Math.min(xMax, d)) / xMax) * plotW;
  const sy = (s) => padT + plotH - (Math.max(0, Math.min(sMaxActive, s)) / sMaxActive) * plotH;

  const pathD = pts
    .map((pt, i) => `${i === 0 ? "M" : "L"} ${sx(pt.daysIdle).toFixed(1)} ${sy(pt.drawdownFt).toFixed(1)}`)
    .join(" ");
  const areaD = `${pathD} L ${sx(30).toFixed(1)} ${sy(0).toFixed(1)} L ${sx(0).toFixed(1)} ${sy(0).toFixed(1)} Z`;

  const xCur = sx(params.daysIdle);
  const yCur = sy(gwudi.sWellFt);
  const recPct = (gwudi.recoveryFraction * 100).toFixed(1);

  const yStep = sMaxActive <= 6 ? 2 : sMaxActive <= 12 ? 3 : 4;
  const yTicks = [];
  for (let v = 0; v <= sMaxActive; v += yStep) yTicks.push(v);
  const xTicks = [0, 5, 10, 14, 20, 25, 30];

  const pinAnchor = params.daysIdle > 19 ? "end" : "start";
  const pinDx = params.daysIdle > 19 ? -8 : 8;
  const pinY = Math.max(padT + 22, Math.min(padT + plotH - 22, yCur - 12));

  return `
    <svg class="ecoli-chart-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="Theis residual drawdown recovery curve over 0 to 30 days idle">
      <rect x="${padL}" y="${padT}" width="${plotW}" height="${plotH}" fill="#fcfbf8" stroke="#e4e1d9" stroke-width="1" />

      ${yTicks
        .map((t) => {
          const y = sy(t);
          return `<line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="${t === 0 ? "#bbb6aa" : "#ece9e1"}" stroke-width="1" />
                  <text x="${padL - 6}" y="${(y + 3.5).toFixed(1)}" text-anchor="end" class="ecoli-axis-tick">${t} ft</text>`;
        })
        .join("")}

      ${xTicks
        .map((t) => {
          const x = sx(t);
          return `<line x1="${x.toFixed(1)}" y1="${padT + plotH}" x2="${x.toFixed(1)}" y2="${padT + plotH + 4}" stroke="#8d8a82" stroke-width="1" />
                  <text x="${x.toFixed(1)}" y="${padT + plotH + 15}" text-anchor="middle" class="ecoli-axis-tick">${t}d</text>`;
        })
        .join("")}

      <!-- Active pumping drawdown top reference -->
      <text x="${W - padR - 4}" y="${padT + 13}" text-anchor="end" class="ecoli-chart-sub">
        Active Q=${Math.round(params.pumpingRateGpm).toLocaleString("en-US")} gpm → ${gwudi.sWellActiveFt.toFixed(2)} ft drawdown
      </text>

      <path d="${areaD}" fill="rgba(44, 93, 124, 0.10)" />
      <path d="${pathD}" fill="none" stroke="#2c5d7c" stroke-width="2" />

      <!-- Live daysIdle vertical pin -->
      <line x1="${xCur.toFixed(1)}" y1="${padT}" x2="${xCur.toFixed(1)}" y2="${padT + plotH}" stroke="#2c5d7c" stroke-width="1.2" stroke-dasharray="3 2" />
      <circle cx="${xCur.toFixed(1)}" cy="${yCur.toFixed(1)}" r="5" fill="${gwudi.positive ? "#a84a28" : "#2c5d7c"}" stroke="#ffffff" stroke-width="1.6" />

      <text x="${(xCur + pinDx).toFixed(1)}" y="${pinY.toFixed(1)}" text-anchor="${pinAnchor}" class="ecoli-chart-pin-label" fill="${gwudi.positive ? "#a84a28" : "#2c5d7c"}">
        ${params.daysIdle.toFixed(params.daysIdle % 1 === 0 ? 0 : 1)} d idle: ${gwudi.sWellFt.toFixed(2)} ft (${recPct}% recovered)
      </text>
      <text x="${(xCur + pinDx).toFixed(1)}" y="${(pinY + 13).toFixed(1)}" text-anchor="${pinAnchor}" class="ecoli-chart-sub">
        Induced v = ${gwudi.vInducedFtDay.toFixed(2)} ft/d
      </text>

      <!-- Axis labels -->
      <text x="${(padL + plotW / 2).toFixed(1)}" y="${H - 5}" text-anchor="middle" class="ecoli-axis-title">Days Idle After 30-Day Pumping Shutdown (T = 58,800 ft²/d)</text>
      <text transform="rotate(-90 13 ${(padT + plotH / 2).toFixed(1)})" x="13" y="${(padT + plotH / 2).toFixed(1)}" text-anchor="middle" class="ecoli-axis-title">Residual Drawdown (ft)</text>
    </svg>
  `;
}

function buildHeroCutawaySvg() {
  // Static skeleton + named dynamic SVG elements updated in-place on parameter change
  // Coordinate system: 880 x 430, carefully spaced for zero text overlap.
  const screenSlots = [];
  for (let y = 210; y <= 350; y += 7) {
    screenSlots.push(
      `<line x1="457" y1="${y}" x2="462" y2="${y}" stroke="#2b332f" stroke-width="1.2" />` +
        `<line x1="486" y1="${y}" x2="491" y2="${y}" stroke="#2b332f" stroke-width="1.2" />`
    );
  }

  // Subtle gravel stipple dots in vadose & saturated aquifer
  const gravelDots = [];
  for (let i = 0; i < 42; i++) {
    const gx = 78 + ((i * 89) % 368);
    const gy = 186 + ((i * 53) % 204);
    gravelDots.push(`<circle cx="${gx}" cy="${gy}" r="${(i % 2) + 0.8}" fill="#7f96a6" opacity="0.28" />`);
  }
  for (let i = 0; i < 24; i++) {
    const gx = 178 + ((i * 71) % 268);
    const gy = 124 + ((i * 29) % 44);
    gravelDots.push(`<circle cx="${gx}" cy="${gy}" r="0.9" fill="#9c8a68" opacity="0.30" />`);
  }

  return `
    <svg id="ecoli-hero-svg" class="ecoli-hero-svg" viewBox="0 0 880 430" role="img" aria-label="Interactive cross-section cutaway of Elk Refuge municipal well, Flat Creek, vadose gravel, Theis drawdown cone, raw GWR sample tap, and chlorination barrier">
      <defs>
        <marker id="ecoli-arrow-muted" viewBox="0 0 8 8" refX="6" refY="4" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 1 1 L 7 4 L 1 7 z" fill="#5a625e" />
        </marker>
        <marker id="ecoli-arrow-river" viewBox="0 0 8 8" refX="6" refY="4" markerWidth="6" markerHeight="6" orient="auto">
          <path d="M 1 1 L 7 4 L 1 7 z" fill="#2c5d7c" />
        </marker>
        <clipPath id="ecoli-bore-clip">
          <rect x="460" y="118" width="28" height="282" />
        </clipPath>
      </defs>

      <!-- Warm paper sky / above-ground background -->
      <rect x="0" y="0" width="880" height="430" fill="#f7f6f2" />

      <!-- Subsurface vadose background (Qf alluvial fan gravel, 0-40 ft bgs) -->
      <path d="M 64 118 L 106 118 Q 136 138 166 118 L 626 118 L 626 402 L 64 402 Z" fill="#ebe3cf" />

      <!-- Dynamic saturated alluvial aquifer polygons (left & right of well) -->
      <path id="svg-sat-left" d="M 64 176 L 456 176 L 456 402 L 64 402 Z" fill="#d9e6ee" />
      <path id="svg-sat-right" d="M 492 176 L 626 176 L 626 402 L 492 402 Z" fill="#d9e6ee" />

      <!-- Gravel texture stipples -->
      <g pointer-events="none">${gravelDots.join("")}</g>

      <!-- Flat Creek water surface & channel -->
      <path d="M 106 118 Q 136 139 166 118 Z" fill="#6b9db8" opacity="0.88" />
      <path d="M 106 118 Q 136 139 166 118" fill="none" stroke="#2c5d7c" stroke-width="1.6" />

      <!-- Ground surface line (Elk Refuge fan) -->
      <path d="M 64 118 L 106 118 M 166 118 L 456 118 M 492 118 L 626 118" fill="none" stroke="#3c423f" stroke-width="1.8" />

      <!-- Static Water Table dashed reference (40 ft bgs, ~6,225 ft) -->
      <line x1="64" y1="176" x2="456" y2="176" stroke="#2c5d7c" stroke-width="1.1" stroke-dasharray="5 4" opacity="0.65" />
      <line x1="492" y1="176" x2="626" y2="176" stroke="#2c5d7c" stroke-width="1.1" stroke-dasharray="5 4" opacity="0.65" />

      <!-- Dynamic Theis water table curve -->
      <path id="svg-wt-left" d="M 64 176 L 456 176" fill="none" stroke="#2c5d7c" stroke-width="2.2" />
      <path id="svg-wt-right" d="M 492 176 L 626 176" fill="none" stroke="#2c5d7c" stroke-width="2.2" />

      <!-- Subsurface labels (placed in open space with zero collisions) -->
      <text x="136" y="106" text-anchor="middle" class="ecoli-svg-strong" fill="#2c5d7c">Flat Creek</text>
      <text x="136" y="94" text-anchor="middle" class="ecoli-svg-micro">Surface runoff source</text>

      <!-- Creek-to-well distance dimension line -->
      <line x1="174" y1="98" x2="448" y2="98" stroke="#5a625e" stroke-width="1" marker-start="url(#ecoli-arrow-muted)" marker-end="url(#ecoli-arrow-muted)" />
      <rect x="266" y="86" width="90" height="16" fill="#f7f6f2" />
      <text id="svg-creek-dist-label" x="311" y="98" text-anchor="middle" class="ecoli-svg-micro-bold">350 ft lateral</text>

      <text x="311" y="148" text-anchor="middle" class="ecoli-svg-sub">Unsaturated Vadose Gravel (Qf · 40 ft)</text>
      <text x="268" y="170" text-anchor="middle" class="ecoli-svg-micro" fill="#2c5d7c">Static water table (~6,225 ft · 40 ft bgs)</text>
      <text id="svg-drawdown-label" x="448" y="194" text-anchor="end" class="ecoli-svg-micro-bold" fill="#2c5d7c">Residual s = 0.28 ft</text>
      <text x="260" y="388" text-anchor="middle" class="ecoli-svg-micro">Coarse Alluvial-Fan Gravel (K = 420 ft/d · T = 58,800 ft²/d · Sy = 0.18)</text>

      <!-- Left Elevation / Depth Ruler -->
      <line x1="56" y1="118" x2="56" y2="402" stroke="#bbb6aa" stroke-width="1" />
      <line x1="51" y1="118" x2="56" y2="118" stroke="#5a625e" stroke-width="1" />
      <text x="48" y="121" text-anchor="end" class="ecoli-svg-ruler">0 ft</text>
      <text x="48" y="131" text-anchor="end" class="ecoli-svg-ruler-sub">6,265'</text>

      <line x1="51" y1="176" x2="56" y2="176" stroke="#2c5d7c" stroke-width="1" />
      <text x="48" y="179" text-anchor="end" class="ecoli-svg-ruler" fill="#2c5d7c">40 ft</text>
      <text x="48" y="189" text-anchor="end" class="ecoli-svg-ruler-sub">SWL</text>

      <line x1="51" y1="206" x2="56" y2="206" stroke="#5a625e" stroke-width="1" />
      <text x="48" y="209" text-anchor="end" class="ecoli-svg-ruler">60 ft</text>

      <line x1="51" y1="354" x2="56" y2="354" stroke="#5a625e" stroke-width="1" />
      <text x="48" y="357" text-anchor="end" class="ecoli-svg-ruler">165 ft</text>

      <line x1="51" y1="400" x2="56" y2="400" stroke="#5a625e" stroke-width="1" />
      <text x="48" y="403" text-anchor="end" class="ecoli-svg-ruler">201 ft</text>

      <!-- Municipal Well (201 ft deep, 14-inch casing centered at x=474) -->
      <!-- Sanitary grout seal (0-25 ft: y=118..154) -->
      <rect x="451" y="118" width="7" height="36" fill="#8f8b81" stroke="#4d524e" stroke-width="0.8" />
      <rect x="490" y="118" width="7" height="36" fill="#8f8b81" stroke="#4d524e" stroke-width="0.8" />

      <!-- Borehole interior (air above water, dynamic shaded column below water) -->
      <rect x="460" y="118" width="28" height="282" fill="#f3f1ea" />
      <rect id="svg-bore-column" x="460" y="176" width="28" height="224" fill="#c4724e" opacity="0.72" clip-path="url(#ecoli-bore-clip)" />

      <!-- Casing walls & wellhead flange -->
      <rect x="455" y="106" width="38" height="12" rx="1.5" fill="#5e6561" stroke="#2b332f" stroke-width="1" />
      <line x1="459" y1="118" x2="459" y2="400" stroke="#2b332f" stroke-width="2.2" />
      <line x1="489" y1="118" x2="489" y2="400" stroke="#2b332f" stroke-width="2.2" />
      <line x1="458" y1="400" x2="490" y2="400" stroke="#2b332f" stroke-width="2.5" />

      <!-- Slotted screen zone (60-165 ft: y=206..354) -->
      <g>${screenSlots.join("")}</g>

      <!-- Submerged pump & riser pipe -->
      <rect x="472" y="106" width="4" height="224" fill="#3a454a" />
      <rect x="468" y="328" width="12" height="26" rx="2" fill="#2c3a40" stroke="#1d2320" stroke-width="0.8" />

      <!-- Well callouts (right of casing: x=504..626, strictly clear of right diagnostic card x>=642) -->
      <line x1="497" y1="136" x2="504" y2="136" stroke="#8d8a82" stroke-width="0.9" />
      <text x="507" y="139" class="ecoli-svg-micro">Sanitary seal (0–25 ft)</text>

      <line x1="491" y1="278" x2="504" y2="278" stroke="#8d8a82" stroke-width="0.9" />
      <text x="507" y="281" class="ecoli-svg-micro">Screen (60–165 ft)</text>

      <line x1="481" y1="341" x2="504" y2="341" stroke="#8d8a82" stroke-width="0.9" />
      <text x="507" y="344" class="ecoli-svg-micro">Pump · 1,287 gal bore</text>

      <line x1="491" y1="398" x2="504" y2="398" stroke="#8d8a82" stroke-width="0.9" />
      <text x="507" y="401" class="ecoli-svg-micro">Total depth: 201 ft</text>

      <!-- Above-Ground Discharge Header Pipe & Treatment Train -->
      <path d="M 474 106 L 474 68 L 818 68" fill="none" stroke="#3a454a" stroke-width="4.2" stroke-linejoin="round" />
      <path d="M 474 106 L 474 68 L 818 68" fill="none" stroke="#dce5ea" stroke-width="1.8" stroke-linejoin="round" />

      <!-- Flow direction chevrons on pipe -->
      <line x1="510" y1="68" x2="528" y2="68" stroke="#2c5d7c" stroke-width="1.5" marker-end="url(#ecoli-arrow-river)" />
      <line x1="620" y1="68" x2="646" y2="68" stroke="#2c5d7c" stroke-width="1.5" marker-end="url(#ecoli-arrow-river)" />
      <line x1="744" y1="68" x2="770" y2="68" stroke="#2c5d7c" stroke-width="1.5" marker-end="url(#ecoli-arrow-river)" />

      <!-- Node 1: Raw GWR Sample Tap (UPSTREAM of chlorination) -->
      <line x1="560" y1="68" x2="560" y2="87" stroke="#3a454a" stroke-width="2.4" />
      <circle cx="560" cy="68" r="4.5" fill="#ffffff" stroke="#a84a28" stroke-width="2" />
      <path d="M 556 87 L 564 87 L 562 93 L 558 93 Z" fill="#a84a28" />
      <text x="560" y="104" text-anchor="middle" class="ecoli-svg-micro" fill="#a84a28">Raw tap (pre-Cl₂)</text>

      <g id="svg-card-raw">
        <rect id="svg-raw-box" x="492" y="12" width="136" height="42" rx="3" fill="#ffffff" stroke="#a84a28" stroke-width="1.3" />
        <text x="560" y="27" text-anchor="middle" class="ecoli-svg-card-kicker">RAW GWR SAMPLE TAP</text>
        <text id="svg-raw-status" x="560" y="44" text-anchor="middle" class="ecoli-svg-card-val" fill="#a84a28">POSITIVE · 13.2 MPN</text>
      </g>

      <!-- Node 2: Chlorination Node (Cl2 injection & contact basin) -->
      <rect x="687" y="57" width="22" height="22" rx="3" fill="#2c5d7c" stroke="#1d2320" stroke-width="1" />
      <text x="698" y="72" text-anchor="middle" font-size="9.5" font-weight="700" fill="#ffffff">Cl₂</text>
      <text x="698" y="93" text-anchor="middle" class="ecoli-svg-micro" fill="#2c5d7c">30 min contact</text>

      <g id="svg-card-cl2">
        <rect id="svg-cl2-box" x="638" y="12" width="120" height="42" rx="3" fill="#ffffff" stroke="#2c5d7c" stroke-width="1.3" />
        <text x="698" y="27" text-anchor="middle" class="ecoli-svg-card-kicker">CHLORINATION (CT)</text>
        <text id="svg-cl2-status" x="698" y="44" text-anchor="middle" class="ecoli-svg-card-val" fill="#2c5d7c">CT 15.0 · 6.0-log</text>
      </g>

      <!-- Node 3: Town / Saddle Butte / 3 Creek Distribution -->
      <circle cx="818" cy="68" r="6" fill="#4a6b53" stroke="#ffffff" stroke-width="1.6" id="svg-dist-node" />
      <text x="818" y="88" text-anchor="middle" class="ecoli-svg-micro">Town · Saddle Butte</text>
      <text x="818" y="99" text-anchor="middle" class="ecoli-svg-micro">3 Creek · TCSD #1</text>

      <g id="svg-card-dist">
        <rect id="svg-dist-box" x="768" y="12" width="102" height="42" rx="3" fill="#ffffff" stroke="#4a6b53" stroke-width="1.3" />
        <text x="819" y="27" text-anchor="middle" class="ecoli-svg-card-kicker">DISTRIBUTION</text>
        <text id="svg-dist-status" x="819" y="44" text-anchor="middle" class="ecoli-svg-card-val" fill="#4a6b53">ND · 0 illnesses</text>
      </g>

      <!-- Right-side Active Pathway Callout Card (quiet region x=642..868, y=132..256) -->
      <g id="svg-pathway-panel">
        <rect x="642" y="132" width="226" height="126" rx="3" fill="#ffffff" stroke="#d8d5cd" stroke-width="1" />
        <rect id="svg-pathway-bar" x="642" y="132" width="226" height="4" rx="1" fill="#4a6b53" />
        <text id="svg-pw-kicker" x="654" y="152" class="ecoli-svg-card-kicker">ACTIVE PATHWAY · C</text>
        <text id="svg-pw-title" x="654" y="170" class="ecoli-svg-strong">Idle Borehole Stagnation</text>
        <text id="svg-pw-line1" x="654" y="191" class="ecoli-svg-micro">Stagnant column: 16.9 MPN/100 mL</text>
        <text id="svg-pw-line2" x="654" y="208" class="ecoli-svg-micro">0.25× raw grab: 13.2 MPN (POS)</text>
        <text id="svg-pw-line3" x="654" y="225" class="ecoli-svg-micro">3.5× repeat purge: 0.51 MPN (ND)</text>
        <text id="svg-pw-verdict" x="654" y="246" class="ecoli-svg-micro-bold" fill="#4a6b53">Matches all 5 observed Sep 2026 facts</text>
      </g>

      <!-- Particle Legend Box (quiet region x=642..868, y=274..372) -->
      <g>
        <rect x="642" y="274" width="226" height="96" rx="3" fill="#fcfbf8" stroke="#d8d5cd" stroke-width="1" />
        <text x="654" y="292" class="ecoli-svg-card-kicker">ANIMATION KEY</text>
        <circle cx="660" cy="310" r="4" fill="#a84a28" />
        <text x="671" y="314" class="ecoli-svg-micro">Viable E. coli / raw challenge</text>
        <circle cx="660" cy="330" r="4" fill="#9e6b24" opacity="0.55" />
        <text x="671" y="334" class="ecoli-svg-micro">Strained / dying in vadose or Cl₂</text>
        <circle cx="660" cy="350" r="4" fill="#2c5d7c" />
        <text x="671" y="354" class="ecoli-svg-micro">Clean / flushed / disinfected water</text>
      </g>

      <!-- Pooled Animated Particles Layer (managed by requestAnimationFrame) -->
      <g id="svg-particles-layer" pointer-events="none"></g>
    </svg>
  `;
}

export function createEcoliView(
  rootEl,
  {
    loadEcoliStory,
    onInspectWellfield = null,
    onOpenFlatCreekSection = null,
    onTestEcoliPlume = null,
  } = {}
) {
  const prefersReducedMotion =
    typeof window !== "undefined" &&
    typeof window.matchMedia === "function" &&
    window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  const state = {
    initialized: false,
    initPromise: null,
    isActive: false,
    story: null,
    activePresetId: "sep2026_observed",
    activePathwayId: "idle_borehole",
    params: { ...ECOLI_PRESETS.sep2026_observed.params },
    evalRes: evaluateEcoliScenarios(ECOLI_PRESETS.sep2026_observed.params),
    playing: !prefersReducedMotion,
    rafId: null,
    lastTs: 0,
    simClock: 0,
    particles: [],
  };

  let els = {};

  function getActiveCard() {
    return (
      state.evalRes.scorecards.find((c) => c.id === state.activePathwayId) ||
      state.evalRes.scorecards[2]
    );
  }

  function renderTimelineHtml(story) {
    const items = Array.isArray(story?.timeline) ? story.timeline : [];
    if (!items.length) return "";
    return `
      <section class="briefing-section">
        <h2 class="briefing-h2">44-Hour Timeline (September 21–26, 2026)</h2>
        <ol class="pfas-timeline ecoli-timeline">
          ${items
            .map(
              (ev) => `
                <li class="pfas-tl-item ecoli-tl-item">
                  <div class="pfas-tl-date num">${esc(ev.date || "")}</div>
                  <div>
                    <div class="ecoli-tl-phase">${esc(ev.phase || "")}</div>
                    <div class="pfas-tl-title">${esc(ev.title || "")}</div>
                    <p class="pfas-tl-detail">${esc(ev.detail || "")}</p>
                    ${ev.source ? `<div class="micro-note">Source: ${esc(ev.source)}</div>` : ""}
                  </div>
                </li>
              `
            )
            .join("")}
        </ol>
      </section>
    `;
  }

  function renderPermitsTableHtml(story) {
    const permits = Array.isArray(story?.wellfield_permits) ? story.wellfield_permits : [];
    if (!permits.length) return "";
    return `
      <section class="briefing-section">
        <h2 class="briefing-h2">Verified WSEO Elk Refuge Municipal Wellfield Permits</h2>
        ${
          story?.wellfield_note
            ? `<p class="briefing-p ecoli-permits-note">${esc(story.wellfield_note)}</p>`
            : ""
        }
        <div class="deploy-table-wrap">
          <table class="compact-table deploy-table ecoli-permits-table num">
            <thead>
              <tr>
                <th>Permit</th>
                <th>Location (PLSS)</th>
                <th>Status</th>
                <th class="deploy-td-right">Depth</th>
                <th class="deploy-td-right">SWL</th>
                <th class="deploy-td-right">Yield</th>
                <th>Water Zone</th>
                <th>Rock Unit</th>
              </tr>
            </thead>
            <tbody>
              ${permits
                .map(
                  (w) => `
                    <tr>
                      <td class="mono"><strong>${esc(w.wr_number || "")}</strong></td>
                      <td>${esc(w.location || "")}</td>
                      <td>${esc(w.status || "")}</td>
                      <td class="deploy-td-right">${fmtNum(w.depth_ft, 0)} ft</td>
                      <td class="deploy-td-right">${fmtNum(w.swl_ft, 1)} ft</td>
                      <td class="deploy-td-right">${fmtNum(w.yield_gpm, 0)} gpm</td>
                      <td class="col-nowrap">${esc(w.water_zone_ft || "—")} ft</td>
                      <td class="col-nowrap"><span class="mono">${esc(w.rock_unit || "")}</span> · ${esc(w.rock_unit_name || "")}</td>
                    </tr>
                  `
                )
                .join("")}
            </tbody>
          </table>
        </div>
      </section>
    `;
  }

  function renderCaveatsAndSourcesHtml(story) {
    const caveats = Array.isArray(story?.caveats) ? story.caveats : [];
    const sources = Array.isArray(story?.sources) ? story.sources : [];
    return `
      <section class="briefing-section">
        <div class="pfas-two-col">
          <div class="card-flat">
            <h3>Model Scope &amp; Caveats</h3>
            <ul class="briefing-list ecoli-compact-list">
              ${caveats.map((c) => `<li>${esc(c)}</li>`).join("")}
            </ul>
          </div>
          <div class="card-flat">
            <h3>Primary Regulatory &amp; Local Sources</h3>
            <ul class="sources-list ecoli-sources-list">
              ${sources
                .map(
                  (s) => `<li>
                    ${renderLink(s.url, s.title || s.url)}
                    ${s.publisher ? `<span class="micro-note">(${esc(s.publisher)})</span>` : ""}
                  </li>`
                )
                .join("")}
            </ul>
            ${
              Array.isArray(story?.affected_systems) && story.affected_systems.length
                ? `<div class="ecoli-systems-box">
                    <div class="kv-key" style="text-transform:uppercase;letter-spacing:0.04em;font-weight:600;margin-bottom:4px;">Affected Water Systems (Sep 24–26, 2026)</div>
                    <p class="micro-note" style="margin:0;">${esc(story.affected_systems.join(" · "))}</p>
                  </div>`
                : ""
            }
          </div>
        </div>
      </section>
    `;
  }

  function renderShell() {
    const story = state.story || {};
    const title = story.title || "Town of Jackson September 2026 E. coli Boil Water Advisory";
    const subtitle =
      story.subtitle ||
      "Interactive hydrogeologic & EPA Ground Water Rule diagnostic explaining how an idle Elk Refuge municipal well tested positive raw while chlorinated town water stayed clean.";

    rootEl.innerHTML = `
      <div class="ecoli-page">
        <header class="briefing-header ecoli-header">
          <p class="briefing-kicker">Town of Jackson Municipal Water · PWSID ${esc(story.pwsid || "WY5600213")} · Sep 21–26, 2026</p>
          <h1 class="briefing-h1">${esc(title)}</h1>
          <p class="briefing-lead">${esc(subtitle)}</p>

          <div class="briefing-meta-row num">
            <span><strong>Population served:</strong> ~${Number(story.population_served || 24760).toLocaleString("en-US")}</span>
            <span><strong>Advisory window:</strong> ~${esc(story.advisory_duration_hours || 44)} hours</span>
            <span><strong>Confirmed illnesses:</strong> ${esc(story.confirmed_illnesses ?? 0)}</span>
            <span><strong>Source wellfield:</strong> National Elk Refuge (Qf gravel, ~201 ft)</span>
          </div>

          <div class="pfas-action-bar ecoli-action-bar">
            <button type="button" id="ecoli-btn-map" class="btn-action pfas-btn-primary">Inspect Elk Refuge Wellfield on Map</button>
            <button type="button" id="ecoli-btn-section" class="btn-action">Flat Creek Cross-Section</button>
            <button type="button" id="ecoli-btn-plume" class="btn-action">Test E. coli Plume on Map</button>
          </div>
        </header>

        <!-- Live 4-KPI Strip -->
        <section class="ecoli-kpi-strip num" id="ecoli-kpi-strip" aria-label="Live E. coli diagnostic indicators"></section>

        <!-- Preset Bar & Compact Sliders -->
        <section class="ecoli-controls-card" aria-label="Interactive scenario presets and physical parameters">
          <div class="ecoli-presets-row">
            <div class="ecoli-presets-group" id="ecoli-presets-group" role="group" aria-label="Scenario presets">
              ${Object.values(ECOLI_PRESETS)
                .map(
                  (preset) => `
                    <button
                      type="button"
                      class="ecoli-preset-btn${preset.id === state.activePresetId ? " is-active" : ""}"
                      data-preset="${esc(preset.id)}"
                      aria-pressed="${preset.id === state.activePresetId ? "true" : "false"}"
                    >${esc(preset.label)}</button>
                  `
                )
                .join("")}
            </div>
            <button type="button" id="ecoli-btn-play" class="btn-action btn-action-sm" aria-pressed="${state.playing ? "true" : "false"}">
              ${state.playing ? "Pause Animation" : "Play Animation"}
            </button>
          </div>

          <div class="ecoli-sliders-grid">
            ${SLIDER_SPECS.map(
              (sp) => `
                <div class="ecoli-slider-cell">
                  <div class="ecoli-slider-head">
                    <label for="ecoli-sl-${esc(sp.key)}" class="ecoli-slider-label">${esc(sp.label)}</label>
                    <span id="ecoli-val-${esc(sp.key)}" class="ecoli-slider-val num">${esc(sp.fmt(state.params[sp.key]))}</span>
                  </div>
                  <input
                    type="range"
                    id="ecoli-sl-${esc(sp.key)}"
                    data-param="${esc(sp.key)}"
                    min="${sp.min}"
                    max="${sp.max}"
                    step="${sp.step}"
                    value="${state.params[sp.key]}"
                  />
                </div>
              `
            ).join("")}
          </div>
        </section>

        <!-- Hero Interactive SVG Cutaway -->
        <section class="briefing-section ecoli-hero-section">
          <div class="ecoli-pathway-tabs" id="ecoli-pathway-tabs" role="tablist" aria-label="Select contamination pathway to inspect">
            ${PATHWAY_TABS.map(
              (pw) => `
                <button
                  type="button"
                  role="tab"
                  class="ecoli-pathway-tab${pw.id === state.activePathwayId ? " is-active" : ""}"
                  data-pathway="${esc(pw.id)}"
                  aria-selected="${pw.id === state.activePathwayId ? "true" : "false"}"
                >
                  <span class="ecoli-pathway-tab-title">${esc(pw.label)}</span>
                  <span class="ecoli-pathway-tab-sub">${esc(pw.short)}</span>
                </button>
              `
            ).join("")}
          </div>

          <div class="ecoli-svg-card">
            <div class="ecoli-svg-wrap">
              ${buildHeroCutawaySvg()}
            </div>
            <p class="ecoli-svg-caption" id="ecoli-svg-caption"></p>
          </div>
        </section>

        <!-- 2 Live Companion Tufte SVG Charts -->
        <section class="briefing-section">
          <div class="ecoli-charts-grid">
            <div class="ecoli-chart-card">
              <div class="ecoli-chart-head">
                <h2 class="ecoli-chart-title">Wellbore Purge Washout (C(V) = C₀·e⁻ⱽ)</h2>
                <span class="ecoli-chart-kicker num" id="ecoli-washout-meta"></span>
              </div>
              <div id="ecoli-chart-washout" class="ecoli-chart-host"></div>
            </div>

            <div class="ecoli-chart-card">
              <div class="ecoli-chart-head">
                <h2 class="ecoli-chart-title">Theis Drawdown Recovery After Shutdown</h2>
                <span class="ecoli-chart-kicker num" id="ecoli-recovery-meta"></span>
              </div>
              <div id="ecoli-chart-recovery" class="ecoli-chart-host"></div>
            </div>
          </div>
        </section>

        <!-- Live 5-Fact Diagnostic Matrix Table -->
        <section class="briefing-section">
          <h2 class="briefing-h2">Live 5-Fact Diagnostic Matrix (September 2026 Observations)</h2>
          <p class="briefing-p ecoli-matrix-lead">
            Each row evaluates one physical or regulatory pathway dynamically against the five verified September 2026 observations. Adjust the sliders or presets above to test what would be required for each pathway to succeed or fail.
          </p>
          <div class="deploy-table-wrap" id="ecoli-matrix-wrap"></div>
        </section>

        ${renderTimelineHtml(story)}
        ${renderPermitsTableHtml(story)}
        ${renderCaveatsAndSourcesHtml(story)}
      </div>
    `;

    els = {
      kpiStrip: rootEl.querySelector("#ecoli-kpi-strip"),
      presetsGroup: rootEl.querySelector("#ecoli-presets-group"),
      btnPlay: rootEl.querySelector("#ecoli-btn-play"),
      pathwayTabs: rootEl.querySelector("#ecoli-pathway-tabs"),
      svgCaption: rootEl.querySelector("#ecoli-svg-caption"),
      chartWashout: rootEl.querySelector("#ecoli-chart-washout"),
      washoutMeta: rootEl.querySelector("#ecoli-washout-meta"),
      chartRecovery: rootEl.querySelector("#ecoli-chart-recovery"),
      recoveryMeta: rootEl.querySelector("#ecoli-recovery-meta"),
      matrixWrap: rootEl.querySelector("#ecoli-matrix-wrap"),
      btnMap: rootEl.querySelector("#ecoli-btn-map"),
      btnSection: rootEl.querySelector("#ecoli-btn-section"),
      btnPlume: rootEl.querySelector("#ecoli-btn-plume"),
      // SVG dynamic elements
      svgSatLeft: rootEl.querySelector("#svg-sat-left"),
      svgSatRight: rootEl.querySelector("#svg-sat-right"),
      svgWtLeft: rootEl.querySelector("#svg-wt-left"),
      svgWtRight: rootEl.querySelector("#svg-wt-right"),
      svgCreekDistLabel: rootEl.querySelector("#svg-creek-dist-label"),
      svgDrawdownLabel: rootEl.querySelector("#svg-drawdown-label"),
      svgBoreColumn: rootEl.querySelector("#svg-bore-column"),
      svgRawBox: rootEl.querySelector("#svg-raw-box"),
      svgRawStatus: rootEl.querySelector("#svg-raw-status"),
      svgCl2Box: rootEl.querySelector("#svg-cl2-box"),
      svgCl2Status: rootEl.querySelector("#svg-cl2-status"),
      svgDistBox: rootEl.querySelector("#svg-dist-box"),
      svgDistNode: rootEl.querySelector("#svg-dist-node"),
      svgDistStatus: rootEl.querySelector("#svg-dist-status"),
      svgPathwayBar: rootEl.querySelector("#svg-pathway-bar"),
      svgPwKicker: rootEl.querySelector("#svg-pw-kicker"),
      svgPwTitle: rootEl.querySelector("#svg-pw-title"),
      svgPwLine1: rootEl.querySelector("#svg-pw-line1"),
      svgPwLine2: rootEl.querySelector("#svg-pw-line2"),
      svgPwLine3: rootEl.querySelector("#svg-pw-line3"),
      svgPwVerdict: rootEl.querySelector("#svg-pw-verdict"),
      svgParticlesLayer: rootEl.querySelector("#svg-particles-layer"),
    };

    initParticlePool();
    bindEvents();
    updateDynamicViews();
  }

  function initParticlePool() {
    const layer = els.svgParticlesLayer;
    if (!layer) return;
    layer.innerHTML = "";
    state.particles = [];
    const COUNT = 28;
    for (let i = 0; i < COUNT; i++) {
      const c = document.createElementNS(SVG_NS, "circle");
      c.setAttribute("r", "3.2");
      c.setAttribute("cx", "-20");
      c.setAttribute("cy", "-20");
      c.setAttribute("opacity", "0");
      layer.appendChild(c);
      state.particles.push({
        el: c,
        phase: i / COUNT,
        lane: (i % 5) - 2,
        speedJitter: 0.85 + ((i * 37) % 10) * 0.03,
      });
    }
  }

  function bindEvents() {
    els.btnMap?.addEventListener("click", () => {
      if (typeof onInspectWellfield === "function") onInspectWellfield();
    });
    els.btnSection?.addEventListener("click", () => {
      if (typeof onOpenFlatCreekSection === "function") onOpenFlatCreekSection();
    });
    els.btnPlume?.addEventListener("click", () => {
      if (typeof onTestEcoliPlume === "function") onTestEcoliPlume();
    });

    els.presetsGroup?.addEventListener("click", (e) => {
      const btn = e.target.closest("button[data-preset]");
      if (!btn) return;
      const pid = btn.getAttribute("data-preset");
      const preset = ECOLI_PRESETS[pid];
      if (!preset) return;
      state.activePresetId = pid;
      state.params = clampParams(preset.params);

      // Select the most illustrative pathway tab for the chosen preset
      if (pid === "active_gwudi") state.activePathwayId = "pumping_gwudi";
      else if (pid === "unchlorinated") state.activePathwayId = "raw_tap_chlorine";
      else state.activePathwayId = "idle_borehole";

      syncInputsFromState();
      recomputeAndRender();
    });

    els.pathwayTabs?.addEventListener("click", (e) => {
      const btn = e.target.closest("button[data-pathway]");
      if (!btn) return;
      const pwId = btn.getAttribute("data-pathway");
      if (!pwId || pwId === state.activePathwayId) return;
      state.activePathwayId = pwId;
      syncPathwayTabs();
      updateHeroSvg();
      positionParticles(state.simClock);
    });

    els.btnPlay?.addEventListener("click", () => {
      state.playing = !state.playing;
      els.btnPlay.textContent = state.playing ? "Pause Animation" : "Play Animation";
      els.btnPlay.setAttribute("aria-pressed", String(state.playing));
      if (state.playing && state.isActive) startAnimLoop();
      else stopAnimLoop();
    });

    for (const sp of SLIDER_SPECS) {
      const input = rootEl.querySelector(`#ecoli-sl-${sp.key}`);
      if (!input) continue;
      input.addEventListener("input", () => {
        const val = Number(input.value);
        state.activePresetId = null;
        state.params = clampParams({ ...state.params, [sp.key]: val });
        const valEl = rootEl.querySelector(`#ecoli-val-${sp.key}`);
        if (valEl) valEl.textContent = sp.fmt(state.params[sp.key]);
        syncPresetButtons();
        recomputeAndRender();
      });
    }
  }

  function syncPresetButtons() {
    els.presetsGroup?.querySelectorAll("button[data-preset]").forEach((btn) => {
      const active = btn.getAttribute("data-preset") === state.activePresetId;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-pressed", String(active));
    });
  }

  function syncPathwayTabs() {
    els.pathwayTabs?.querySelectorAll("button[data-pathway]").forEach((btn) => {
      const active = btn.getAttribute("data-pathway") === state.activePathwayId;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-selected", String(active));
    });
  }

  function syncInputsFromState() {
    for (const sp of SLIDER_SPECS) {
      const input = rootEl.querySelector(`#ecoli-sl-${sp.key}`);
      const valEl = rootEl.querySelector(`#ecoli-val-${sp.key}`);
      if (input) input.value = String(state.params[sp.key]);
      if (valEl) valEl.textContent = sp.fmt(state.params[sp.key]);
    }
    syncPresetButtons();
    syncPathwayTabs();
  }

  function updateKpiStrip() {
    if (!els.kpiStrip) return;
    const { params, ambientAquifer: amb, pumpingGwudi: gw, idleBoreholeSlug: bore, rawTapAndChlorine: rc } =
      state.evalRes;
    const recPct = (gw.recoveryFraction * 100).toFixed(1);

    els.kpiStrip.innerHTML = `
      <div class="ecoli-kpi-card ${bore.initialGrabPositive ? "is-alert" : "is-ok"}">
        <div class="ecoli-kpi-kicker">Raw Borehole (0.25× vs Purge)</div>
        <div class="ecoli-kpi-val">${fmtMpn(bore.initialGrabMpn)} → ${fmtMpn(bore.repeatSampleMpn)} MPN</div>
        <div class="ecoli-kpi-sub">
          ${bore.initialGrabPositive ? "Initial grab POSITIVE" : "Initial grab ND"} ·
          ${params.purgeVolumes.toFixed(2)}× purge ${bore.repeatPositive ? "still POSITIVE" : "clears ND"}
        </div>
      </div>

      <div class="ecoli-kpi-card ${gw.positive ? "is-alert" : "is-river"}">
        <div class="ecoli-kpi-kicker">Theis Cone Recovery</div>
        <div class="ecoli-kpi-val">${recPct}% recovered</div>
        <div class="ecoli-kpi-sub">
          Residual s = ${gw.sWellFt.toFixed(2)} ft (active ${gw.sWellActiveFt.toFixed(1)} ft) · v<sub>ind</sub> = ${gw.vInducedFtDay.toFixed(2)} ft/d
        </div>
      </div>

      <div class="ecoli-kpi-card is-moss">
        <div class="ecoli-kpi-kicker">Aquifer Vadose Attenuation</div>
        <div class="ecoli-kpi-val">${amb.totalLogReduction.toFixed(1)}-log reduction</div>
        <div class="ecoli-kpi-sub">
          40 ft vadose (${amb.logVad.toFixed(1)}) + ${Math.round(params.creekDistFt)} ft gravel (${amb.logSatFilt.toFixed(1)}) + die-off (${amb.logDieOff.toFixed(1)})
        </div>
      </div>

      <div class="ecoli-kpi-card ${rc.distributionSafe ? "is-moss" : "is-alert"}">
        <div class="ecoli-kpi-kicker">Chlorine CT Disinfection</div>
        <div class="ecoli-kpi-val">${rc.ctMgMinL.toFixed(1)} mg·min/L (${rc.logInactivation.toFixed(1)}-log)</div>
        <div class="ecoli-kpi-sub">
          Treated tap: ${fmtMpn(rc.treatedTapMpn)} MPN/100 mL · ${rc.distributionSafe ? "Distribution SAFE" : "UNPROTECTED"}
        </div>
      </div>
    `;
  }

  function updateHeroSvg() {
    const { params, ambientAquifer: amb, pumpingGwudi: gw, idleBoreholeSlug: bore, rawTapAndChlorine: rc } =
      state.evalRes;
    const prof = sampleDrawdownProfile(params);

    // Bend water table according to Theis residual drawdown
    const sWellPx = Math.min(84, gw.sWellFt * 6.5);
    const sCreekPx = Math.min(44, gw.sCreekFt * 6.5);
    const wt = buildWaterTablePath(prof, sWellPx, sCreekPx);

    els.svgSatLeft?.setAttribute("d", wt.satLeft);
    els.svgSatRight?.setAttribute("d", wt.satRight);
    els.svgWtLeft?.setAttribute("d", wt.lineLeft);
    els.svgWtRight?.setAttribute("d", wt.lineRight);

    if (els.svgCreekDistLabel) {
      els.svgCreekDistLabel.textContent = `${Math.round(params.creekDistFt)} ft lateral`;
    }
    if (els.svgDrawdownLabel) {
      const recPct = (gw.recoveryFraction * 100).toFixed(1);
      els.svgDrawdownLabel.textContent =
        params.daysIdle === 0 && params.pumpingRateGpm > 0
          ? `Active cone: −${gw.sWellFt.toFixed(1)} ft`
          : `Residual s = ${gw.sWellFt.toFixed(2)} ft (${recPct}% rec.)`;
      els.svgDrawdownLabel.setAttribute("y", String(Math.min(268, 193 + sWellPx * 0.65).toFixed(1)));
      els.svgDrawdownLabel.setAttribute("fill", gw.positive ? "#a84a28" : "#2c5d7c");
    }

    // Dynamic standing bore column height & color (terracotta stagnant -> river-blue flushed)
    if (els.svgBoreColumn) {
      const yTop = 176 + sWellPx;
      els.svgBoreColumn.setAttribute("y", yTop.toFixed(1));
      els.svgBoreColumn.setAttribute("height", Math.max(20, 400 - yTop).toFixed(1));
      const slugFrac = Math.min(1, bore.repeatSampleMpn / Math.max(1, ELK_REFUGE_DEFAULTS.cStagCeilingMpn * 0.75));
      const colColor = lerpHex("#5a8fae", "#b95632", slugFrac);
      els.svgBoreColumn.setAttribute("fill", colColor);
    }

    // Node 1: Raw GWR Sample Tap (shows current raw challenge vs purged)
    const rawMpnDisplay =
      state.activePathwayId === "idle_borehole" && params.purgeVolumes >= 1.0
        ? bore.repeatSampleMpn
        : rc.rawChallengeMpn;
    const rawPos = rawMpnDisplay >= ELK_REFUGE_DEFAULTS.epaPositiveMpn;
    if (els.svgRawBox && els.svgRawStatus) {
      const col = rawPos ? "#a84a28" : "#4a6b53";
      els.svgRawBox.setAttribute("stroke", col);
      els.svgRawStatus.setAttribute("fill", col);
      els.svgRawStatus.textContent = rawPos
        ? `POSITIVE · ${fmtMpn(rawMpnDisplay)} MPN`
        : `ND · ${fmtMpn(rawMpnDisplay)} MPN`;
    }

    // Node 2: Chlorination CT
    if (els.svgCl2Box && els.svgCl2Status) {
      const clOk = rc.ctMgMinL >= 1.0;
      const col = clOk ? "#2c5d7c" : "#a84a28";
      els.svgCl2Box.setAttribute("stroke", col);
      els.svgCl2Status.setAttribute("fill", col);
      els.svgCl2Status.textContent = clOk
        ? `CT ${rc.ctMgMinL.toFixed(1)} · ${rc.logInactivation.toFixed(1)}-log`
        : `OFFLINE · 0.0-log`;
    }

    // Node 3: Distribution status
    if (els.svgDistBox && els.svgDistStatus && els.svgDistNode) {
      const col = rc.distributionSafe ? "#4a6b53" : "#a84a28";
      els.svgDistBox.setAttribute("stroke", col);
      els.svgDistNode.setAttribute("fill", col);
      els.svgDistStatus.setAttribute("fill", col);
      els.svgDistStatus.textContent = rc.distributionSafe ? "ND · 0 illnesses" : "UNPROTECTED";
    }

    // Active Pathway diagnostic panel inside SVG
    const card = getActiveCard();
    const barColor =
      card.statusClass === "match" ? "#4a6b53" : card.statusClass === "partial" ? "#9e6b24" : "#a84a28";
    els.svgPathwayBar?.setAttribute("fill", barColor);
    if (els.svgPwKicker) els.svgPwKicker.textContent = `ACTIVE PATHWAY · ${card.code}`;
    if (els.svgPwTitle) els.svgPwTitle.textContent = card.name;
    if (els.svgPwVerdict) {
      els.svgPwVerdict.setAttribute("fill", barColor);
      els.svgPwVerdict.textContent = `${card.matchCount}/${card.totalFacts} facts · ${card.statusClass === "match" ? "Consistent" : card.statusClass === "partial" ? "Conditional" : "Fails"}`;
    }

    let l1 = "";
    let l2 = "";
    let l3 = "";
    let caption = "";
    if (state.activePathwayId === "ambient_aquifer") {
      l1 = `Transit: ${amb.tVadDays.toFixed(1)} d vadose + ${Math.round(amb.tSatDays)} d sat.`;
      l2 = `Attenuation: ${amb.totalLogReduction.toFixed(1)}-log total`;
      l3 = `Predicted well: ${fmtSciMpn(amb.predictedWellMpn)} MPN (${amb.positive ? "POS" : "ND"})`;
      caption = `Pathway A (Ambient Aquifer): Surface E. coli percolating through 40 ft of unsaturated Qf fan gravel and ${Math.round(params.creekDistFt)} ft of saturated alluvium undergoes ${amb.totalLogReduction.toFixed(1)}-log filtration and die-off over ${Math.round(amb.tTotalDays)} days — yielding non-detect at the well.`;
    } else if (state.activePathwayId === "pumping_gwudi") {
      l1 = `Residual cone: ${gw.sWellFt.toFixed(2)} ft (${(gw.recoveryFraction * 100).toFixed(1)}% rec.)`;
      l2 = `Induced v: ${gw.vInducedFtDay.toFixed(2)} ft/d · transit ${gw.travelDays.toFixed(1)} d`;
      l3 = `Predicted well: ${fmtSciMpn(gw.predictedWellMpn)} MPN (${gw.positive ? "POS" : "ND"})`;
      caption = gw.positive
        ? `Pathway B (Active GWUDI): Heavy pumping (${Math.round(params.pumpingRateGpm).toLocaleString("en-US")} gpm) pulls a ${gw.sWellFt.toFixed(1)} ft cone of depression, driving ${gw.vInducedFtDay.toFixed(1)} ft/d creek seepage across ${Math.round(params.creekDistFt)} ft in ${gw.travelDays.toFixed(1)} days (${fmtMpn(gw.predictedWellMpn)} MPN/100 mL).`
        : `Pathway B (Pumping Cone / GWUDI): After ${params.daysIdle.toFixed(0)} days idle, the Theis drawdown cone is ${(gw.recoveryFraction * 100).toFixed(1)}% recovered (${gw.sWellFt.toFixed(2)} ft residual). Induced creek velocity collapses to ${gw.vInducedFtDay.toFixed(2)} ft/d — unable to pull creek bacteria into the well.`;
    } else if (state.activePathwayId === "idle_borehole") {
      l1 = `Stagnant bore (${Math.round(bore.boreVolGal).toLocaleString("en-US")} gal): ${fmtMpn(bore.cStagnantMpn)} MPN`;
      l2 = `0.25× raw grab: ${fmtMpn(bore.initialGrabMpn)} MPN (${bore.initialGrabPositive ? "POS" : "ND"})`;
      l3 = `${params.purgeVolumes.toFixed(2)}× repeat: ${fmtMpn(bore.repeatSampleMpn)} MPN (${bore.repeatPositive ? "POS" : "ND"})`;
      caption = `Pathway C (Idle Borehole & Purge): During ${params.daysIdle.toFixed(0)} days idle, standing water inside the 14" casing accumulates a localized slug (${fmtMpn(bore.cStagnantMpn)} MPN/100 mL). A 0.25× initial grab tests positive (${fmtMpn(bore.initialGrabMpn)} MPN), whereas purging past ${bore.purgeToClearVolumes.toFixed(2)}× bore volumes (${Math.round(bore.purgeToClearGal).toLocaleString("en-US")} gal) flushes the wellhead back to non-detect.`;
    } else {
      l1 = `Raw challenge (pre-Cl₂): ${fmtMpn(rc.rawChallengeMpn)} MPN`;
      l2 = `Cl₂ CT: ${rc.ctMgMinL.toFixed(1)} mg·min/L (${rc.logInactivation.toFixed(1)}-log)`;
      l3 = `Treated tap: ${fmtMpn(rc.treatedTapMpn)} MPN (${rc.distributionSafe ? "SAFE" : "BREACH"})`;
      caption = `Pathway D (EPA GWR Raw Tap + Chlorination): Under 40 CFR 141.402–141.403, triggered source sampling must be drawn upstream of chlorination. A raw-tap hit (${fmtMpn(rc.rawChallengeMpn)} MPN) mandates a Tier 1 Boil Water Advisory even while ${params.chlorineMgL.toFixed(2)} mg/L Cl₂ (CT ${rc.ctMgMinL.toFixed(1)} mg·min/L) keeps treated distribution water non-detect.`;
    }

    if (els.svgPwLine1) els.svgPwLine1.textContent = l1;
    if (els.svgPwLine2) els.svgPwLine2.textContent = l2;
    if (els.svgPwLine3) els.svgPwLine3.textContent = l3;
    if (els.svgCaption) els.svgCaption.textContent = caption;
  }

  function updateCompanionCharts() {
    const { params, idleBoreholeSlug: bore, pumpingGwudi: gw } = state.evalRes;
    if (els.washoutMeta) {
      const minStr = Number.isFinite(bore.purgeTimeMinAtRatedQ)
        ? `${bore.purgeTimeMinAtRatedQ.toFixed(1)} min @ ${Math.round(params.pumpingRateGpm)} gpm`
        : "pump off";
      els.washoutMeta.textContent = `Clear threshold: ${bore.purgeToClearVolumes.toFixed(2)}× (${minStr})`;
    }
    if (els.chartWashout) {
      els.chartWashout.innerHTML = buildWashoutChartSvg(state.evalRes);
    }

    if (els.recoveryMeta) {
      els.recoveryMeta.textContent = `${params.daysIdle.toFixed(params.daysIdle % 1 === 0 ? 0 : 1)} d idle → ${(gw.recoveryFraction * 100).toFixed(1)}% recovered`;
    }
    if (els.chartRecovery) {
      els.chartRecovery.innerHTML = buildRecoveryChartSvg(state.evalRes);
    }
  }

  function updateDiagnosticMatrix() {
    if (!els.matrixWrap) return;
    const cards = state.evalRes.scorecards;
    const factHeaders = cards[0]?.facts || [];

    els.matrixWrap.innerHTML = `
      <table class="compact-table deploy-table ecoli-matrix-table">
        <thead>
          <tr>
            <th style="width:20%;">Pathway</th>
            ${factHeaders.map((f) => `<th>${esc(f.label)}</th>`).join("")}
            <th style="width:18%;">Diagnostic Verdict</th>
          </tr>
        </thead>
        <tbody>
          ${cards
            .map(
              (c) => `
                <tr class="ecoli-matrix-row${c.id === state.activePathwayId ? " is-selected" : ""}" data-matrix-pathway="${esc(c.id)}">
                  <td>
                    <div class="ecoli-matrix-name"><strong>${esc(c.code)}. ${esc(c.shortName)}</strong></div>
                    <div class="micro-note num">${c.matchCount}/${c.totalFacts} facts matched</div>
                  </td>
                  ${c.facts
                    .map(
                      (f) => `
                        <td>
                          ${statusPillHtml(f.status)}
                          <div class="ecoli-fact-note">${esc(f.note)}</div>
                        </td>
                      `
                    )
                    .join("")}
                  <td>
                    <span class="ecoli-verdict-badge is-${esc(c.statusClass)}">${esc(c.verdict)}</span>
                  </td>
                </tr>
              `
            )
            .join("")}
        </tbody>
      </table>
    `;

    els.matrixWrap.querySelectorAll("tr[data-matrix-pathway]").forEach((row) => {
      row.addEventListener("click", () => {
        const pwId = row.getAttribute("data-matrix-pathway");
        if (!pwId || pwId === state.activePathwayId) return;
        state.activePathwayId = pwId;
        syncPathwayTabs();
        updateHeroSvg();
        updateDiagnosticMatrix();
        positionParticles(state.simClock);
      });
    });
  }

  function updateDynamicViews() {
    updateKpiStrip();
    updateHeroSvg();
    updateCompanionCharts();
    updateDiagnosticMatrix();
    positionParticles(state.simClock);
  }

  function recomputeAndRender() {
    state.evalRes = evaluateEcoliScenarios(state.params);
    updateDynamicViews();
  }

  function positionParticles(clockSec) {
    const { params, pumpingGwudi: gw, idleBoreholeSlug: bore, rawTapAndChlorine: rc } = state.evalRes;
    const pw = state.activePathwayId;
    const sWellPx = Math.min(84, gw.sWellFt * 6.5);
    const sCreekPx = Math.min(44, gw.sCreekFt * 6.5);

    for (let i = 0; i < state.particles.length; i++) {
      const pt = state.particles[i];
      const u = (pt.phase + clockSec * 0.16 * pt.speedJitter) % 1;
      let x = -20;
      let y = -20;
      let fill = "#2c5d7c";
      let opacity = 0.85;
      let r = 3.1;

      if (pw === "ambient_aquifer") {
        // Particles drop from Flat Creek / Elk Refuge surface through 40 ft vadose zone and attenuate sharply
        if (i < 16) {
          // Vadose percolation near creek/fan
          x = 128 + ((i * 23) % 190) + pt.lane * 2.5;
          y = 122 + u * 54;
          const surv = Math.exp(-u * 3.8);
          fill = u < 0.35 ? "#a84a28" : "#9e6b24";
          opacity = Math.max(0.06, surv * 0.9);
          r = 2.0 + surv * 1.4;
        } else {
          // Slow ambient clean saturated groundwater drift toward well
          x = 120 + u * 332;
          y = 212 + ((i - 16) * 14) % 160;
          fill = "#2c5d7c";
          opacity = 0.45;
          r = 2.5;
        }
      } else if (pw === "pumping_gwudi") {
        // Radial seepage from Flat Creek bed along Theis water table bend into well screen
        const activePull = gw.vInducedFtDay > 2.0;
        const speedMul = activePull ? 1.8 : 0.35;
        const ug = (pt.phase + clockSec * 0.16 * speedMul * pt.speedJitter) % 1;
        x = 138 + ug * 316;
        const bend = Math.pow(Math.max(0, (x - 166) / 290), 2.2);
        const yWt = 176 + sCreekPx + (sWellPx - sCreekPx) * bend;
        y = yWt + 14 + ((i * 19) % 105) * (1 - bend * 0.35);
        if (gw.positive) {
          fill = ug < 0.85 ? "#a84a28" : "#b85a35";
          opacity = 0.88;
          r = 3.2;
        } else {
          // Attenuates & stalls near creek when idle
          fill = ug < 0.28 ? "#a84a28" : "#2c5d7c";
          opacity = ug < 0.28 ? 0.65 * (1 - ug * 2) : 0.38;
          r = 2.6;
        }
      } else if (pw === "idle_borehole") {
        // Standing stagnant slug inside 14" wellbore vs flushed clean aquifer recharge entering screen
        const yTop = 176 + sWellPx;
        if (i < 16) {
          // Particles inside borehole column
          const isFlushing = params.purgeVolumes >= 1.5;
          const up = isFlushing ? (pt.phase + clockSec * 0.32 * pt.speedJitter) % 1 : u;
          x = 465 + ((i * 7) % 18);
          if (isFlushing) {
            // Rising up riser & clearing from terracotta -> clean blue
            y = 385 - up * (385 - yTop);
            fill = bore.repeatPositive ? "#a84a28" : up > 0.65 ? "#a84a28" : "#2c5d7c";
            opacity = bore.repeatPositive ? 0.85 : up > 0.65 ? 0.65 : 0.78;
          } else {
            // Stagnant swirling slug inside idle casing
            y = yTop + 12 + ((i * 13) % Math.max(40, 385 - yTop - 16)) + Math.sin(clockSec * 1.4 + i) * 4;
            fill = bore.initialGrabPositive ? "#a84a28" : "#2c5d7c";
            opacity = bore.initialGrabPositive ? 0.88 : 0.5;
          }
          r = 3.0;
        } else {
          // Clean aquifer water entering through screen slots
          const frac = (pt.phase + clockSec * 0.22) % 1;
          const fromLeft = i % 2 === 0;
          x = fromLeft ? 390 + frac * 68 : 558 - frac * 68;
          y = 216 + ((i - 16) * 11) % 130;
          fill = "#2c5d7c";
          opacity = 0.68;
          r = 2.5;
        }
      } else {
        // Pathway D: Rise up well -> horizontal header -> Raw GWR Tap -> Cl2 injection -> Distribution
        const ud = (pt.phase + clockSec * 0.24 * pt.speedJitter) % 1;
        if (ud < 0.25) {
          // Rising up riser pipe from pump (y=330 -> y=68)
          const f = ud / 0.25;
          x = 474;
          y = 330 - f * (330 - 68);
          fill = rc.gwrTriggersBoilAdvisory ? "#a84a28" : "#2c5d7c";
          opacity = 0.88;
        } else {
          // Traveling horizontally along header pipe (x=474 -> x=820)
          const f = (ud - 0.25) / 0.75;
          x = 474 + f * (820 - 474);
          y = 68 + (pt.lane * 0.6);
          if (x < 692) {
            // Upstream of Cl2 (passing Raw GWR Sample Tap at x=560)
            fill = rc.gwrTriggersBoilAdvisory ? "#a84a28" : "#2c5d7c";
            opacity = 0.9;
          } else {
            // Downstream of Cl2 injection
            if (rc.distributionSafe) {
              fill = x < 722 ? "#9e6b24" : "#2c5d7c";
              opacity = x < 722 ? 0.75 : 0.82;
            } else {
              fill = "#a84a28";
              opacity = 0.92;
            }
          }
        }
        r = 3.2;
      }

      pt.el.setAttribute("cx", x.toFixed(1));
      pt.el.setAttribute("cy", y.toFixed(1));
      pt.el.setAttribute("r", r.toFixed(1));
      pt.el.setAttribute("fill", fill);
      pt.el.setAttribute("opacity", opacity.toFixed(2));
    }
  }

  function stepAnimation(ts) {
    if (!state.isActive || !state.playing) {
      state.rafId = null;
      return;
    }
    if (!state.lastTs) state.lastTs = ts;
    const dt = Math.min(0.1, (ts - state.lastTs) / 1000);
    state.lastTs = ts;
    state.simClock += dt;
    positionParticles(state.simClock);
    state.rafId = requestAnimationFrame(stepAnimation);
  }

  function startAnimLoop() {
    if (state.rafId !== null || !state.isActive || !state.playing) return;
    state.lastTs = 0;
    state.rafId = requestAnimationFrame(stepAnimation);
  }

  function stopAnimLoop() {
    if (state.rafId !== null) {
      cancelAnimationFrame(state.rafId);
      state.rafId = null;
    }
  }

  async function init() {
    if (state.initialized) return;
    if (state.initPromise) return state.initPromise;
    if (!rootEl) return;

    rootEl.innerHTML = `<p class="micro-note">Loading Town of Jackson E. coli advisory explainer…</p>`;
    state.initPromise = Promise.resolve(
      typeof loadEcoliStory === "function" ? loadEcoliStory().catch(() => null) : null
    ).then((story) => {
      state.story = story;
      state.initialized = true;
      renderShell();
      if (state.isActive && state.playing) startAnimLoop();
    });

    return state.initPromise;
  }

  function setActive(visible) {
    state.isActive = Boolean(visible);
    if (!state.isActive) {
      stopAnimLoop();
      return;
    }
    init().then(() => {
      if (state.isActive && state.playing) startAnimLoop();
      else positionParticles(state.simClock);
    });
  }

  function destroy() {
    stopAnimLoop();
    state.isActive = false;
    state.initialized = false;
    state.initPromise = null;
    state.particles = [];
  }

  return {
    init,
    setActive,
    destroy,
  };
}
