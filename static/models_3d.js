// 3D Calibrated GPU Groundwater Studies (#models, #models/fish-creek, #models/south-park, #models/jackson-benzene)
// Tufte warm-paper editorial viewer backed lazily by:
//   - data/gpu_fish_creek_n.json
//   - data/gpu_south_park_n.json
//   - data/gpu_jackson_benzene.json

import { appUrl, esc, fmtDateShort, fmtNum } from "./shared.js";

const STUDIES = [
  {
    id: "fish-creek",
    tabLabel: "1 · Fish Creek Nitrogen",
    shortLabel: "Fish Creek NO₃-N",
    kicker: "West Bank / Fish Creek · 3D GPU Source-Tagged Nitrogen Model",
    scenarioId: "tvwsd_uic",
    scenarioLabel: "TVWSD UIC / West Bank",
    dataPath: "data/gpu_fish_creek_n.json",
    media: {
      mp4: { rel: "media/fish_creek_n.mp4", label: "MP4 Video (1080×1350)", res: "1080×1350", downloadName: "fish_creek_nitrogen_3d_gpu.mp4" },
      gif: { rel: "media/fish_creek_n.gif", label: "Animated GIF", res: "Animated GIF", downloadName: "fish_creek_nitrogen_3d_gpu.gif" },
      poster2026: { rel: "media/fish_creek_n_2026.png", label: "2026 Poster", res: "2026 Today Poster (PNG)", downloadName: "fish_creek_nitrogen_2026.png" },
      compare: { rel: "media/fish_creek_n_2036_ab.png", label: "2036 A/B Poster", res: "2036 Baseline vs. Mitigated (PNG)", downloadName: "fish_creek_nitrogen_2036_ab.png" },
    },
  },
  {
    id: "south-park",
    tabLabel: "2 · South Park Nitrate & NH₃",
    shortLabel: "South Park NO₃⁻ & NH₃",
    kicker: "South Park / Flat Creek · 3D GPU Coupled Reactive Nitrification Model",
    scenarioId: "pub_place",
    scenarioLabel: "Pub Place / S. Hwy 89",
    dataPath: "data/gpu_south_park_n.json",
    media: {
      mp4: { rel: "media/south_park_n.mp4", label: "MP4 Video (1080×1350)", res: "1080×1350", downloadName: "south_park_nitrate_ammonia_3d_gpu.mp4" },
      gif: { rel: "media/south_park_n.gif", label: "Animated GIF", res: "Animated GIF", downloadName: "south_park_nitrate_ammonia_3d_gpu.gif" },
      poster2026: { rel: "media/south_park_n_2026.png", label: "2026 Poster", res: "2026 Today Poster (PNG)", downloadName: "south_park_nitrate_ammonia_2026.png" },
      compare: { rel: "media/south_park_n_2036_ab.png", label: "2036 A/B Poster", res: "2036 Baseline vs. Mitigated (PNG)", downloadName: "south_park_nitrate_ammonia_2036_ab.png" },
    },
  },
  {
    id: "jackson-benzene",
    tabLabel: "3 · Jackson Benzene & Dewatering",
    shortLabel: "Jackson Benzene",
    kicker: "Downtown Jackson · 3D GPU Dewatering Hydraulics & 25 m Benzene Transport",
    scenarioId: "mogul_benzene",
    scenarioLabel: "Mogul / N. Cache Benzene",
    dataPath: "data/gpu_jackson_benzene.json",
    media: {
      mp4: { rel: "media/jackson_benzene.mp4", label: "MP4 Video (1080×1350)", res: "1080×1350", downloadName: "jackson_benzene_dewatering_3d_gpu.mp4" },
      gif: { rel: "media/jackson_benzene.gif", label: "Animated GIF", res: "Animated GIF", downloadName: "jackson_benzene_dewatering_3d_gpu.gif" },
      poster2026: { rel: "media/jackson_benzene_dewater_2026.png", label: "2026 Poster", res: "2026 Active Dewatering Poster (PNG)", downloadName: "jackson_benzene_dewater_2026.png" },
      compare: { rel: "media/jackson_benzene_3way_compare.png", label: "3-Way 0/150/400 GPM", res: "1920×1080 3-Way Comparison (PNG)", downloadName: "jackson_benzene_3way_compare.png" },
    },
  },
];

const STUDY_BY_ID = Object.fromEntries(STUDIES.map((s) => [s.id, s]));

const FC_SOURCE_STYLE = {
  septic: { label: "Septic Systems", color: "#a84a28" },
  tvwsd_uic: { label: "TVWSD UIC", color: "#2c5d7c" },
  livestock_bg: { label: "Livestock / Ambient", color: "#8a7554" },
  lawns: { label: "Residential Lawns", color: "#5c8057" },
  golf: { label: "Golf Courses", color: "#3d7a6e" },
  apwsd_uic: { label: "APWSD UIC", color: "#6c5b8c" },
};

const FC_SOURCE_ORDER = ["septic", "tvwsd_uic", "livestock_bg", "lawns", "golf", "apwsd_uic"];

const mediaSizeCache = new Map();

export function normalizeModelStudyId(rawId) {
  const s = String(rawId || "").trim().toLowerCase();
  if (s === "south-park" || s === "south_park" || s === "southpark") return "south-park";
  if (s === "jackson-benzene" || s === "jackson_benzene" || s === "benzene") return "jackson-benzene";
  return "fish-creek";
}

function fmtFileSize(bytes) {
  const n = Number(bytes);
  if (!Number.isFinite(n) || n <= 0) return "";
  if (n >= 1024 * 1024) return `${(n / (1024 * 1024)).toFixed(2)} MB`;
  return `${Math.round(n / 1024)} KB`;
}

async function fetchMediaSizeBytes(url) {
  if (mediaSizeCache.has(url)) return mediaSizeCache.get(url);
  const promise = fetch(url, { method: "HEAD" })
    .then((resp) => {
      if (!resp.ok) return null;
      const cl = Number(resp.headers.get("content-length"));
      return Number.isFinite(cl) && cl > 0 ? cl : null;
    })
    .catch(() => null);
  mediaSizeCache.set(url, promise);
  return promise;
}

function fmtFixed(val, digits = 2) {
  const n = Number(val);
  if (!Number.isFinite(n)) return "—";
  return n.toLocaleString("en-US", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
}

function fmtInt(val) {
  const n = Number(val);
  if (!Number.isFinite(n)) return "—";
  return Math.round(n).toLocaleString("en-US");
}

function fmtPct(val, digits = 1) {
  const n = Number(val);
  if (!Number.isFinite(n)) return "—";
  return `${n.toFixed(digits)}%`;
}

function fmtYearQuarter(decYear) {
  const n = Number(decYear);
  if (!Number.isFinite(n)) return "—";
  const yr = Math.floor(n);
  const frac = n - yr;
  const q = frac < 0.25 ? 1 : frac < 0.5 ? 2 : frac < 0.75 ? 3 : 4;
  return `${yr} Q${q}`;
}

function fmtMassBalancePct(val) {
  const n = Number(val);
  if (!Number.isFinite(n)) return "—";
  return `${Math.abs(n).toFixed(6)}%`;
}

function renderStackedBar(pctMap, order = FC_SOURCE_ORDER) {
  const segs = order
    .map((key) => {
      const pct = Number(pctMap?.[key] ?? 0);
      if (!Number.isFinite(pct) || pct <= 0) return "";
      const meta = FC_SOURCE_STYLE[key] || { label: key, color: "#777" };
      const title = `${meta.label}: ${pct.toFixed(1)}%`;
      const showLbl = pct >= 9.5;
      return `<div class="m3d-stack-seg" style="width:${pct.toFixed(2)}%;background:${meta.color};" title="${esc(title)}">${
        showLbl ? `<span class="m3d-stack-lbl num">${pct.toFixed(0)}%</span>` : ""
      }</div>`;
    })
    .join("");
  return `<div class="m3d-stack-bar" role="img" aria-label="Source attribution stacked bar">${segs}</div>`;
}

function renderSourceLegend(order = FC_SOURCE_ORDER) {
  return `<div class="m3d-stack-legend">
    ${order
      .map((key) => {
        const meta = FC_SOURCE_STYLE[key] || { label: key, color: "#777" };
        return `<span class="m3d-legend-item"><span class="m3d-legend-swatch" style="background:${meta.color};"></span>${esc(meta.label)}</span>`;
      })
      .join("")}
  </div>`;
}

function renderMediaCardShell(study, activeFormat) {
  const m = study.media;
  const tabs = [
    { key: "mp4", label: m.mp4.label },
    { key: "gif", label: m.gif.label },
    { key: "poster2026", label: m.poster2026.label },
    { key: "compare", label: m.compare.label },
  ];

  return `
    <div class="pfas-media-card m3d-media-card">
      <div class="pfas-media-head">
        <div class="segmented m3d-media-tabs" role="tablist" aria-label="Study media format">
          ${tabs
            .map((t) => {
              const on = t.key === activeFormat;
              return `<button type="button" class="segmented-btn${on ? " is-active" : ""}" role="tab" aria-selected="${on}" data-m3d-format="${esc(t.key)}">${esc(t.label)}</button>`;
            })
            .join("")}
        </div>
        <span id="m3d-media-meta" class="micro-note num"></span>
      </div>

      <div id="m3d-media-stage" class="pfas-media-stage m3d-media-stage"></div>

      <div class="m3d-download-bar">
        ${tabs
          .map((t) => {
            const spec = m[t.key];
            const url = appUrl(spec.rel);
            const shortBtn =
              t.key === "mp4"
                ? "Download MP4"
                : t.key === "gif"
                ? "Download GIF"
                : t.key === "poster2026"
                ? "2026 PNG"
                : spec.label;
            return `<a class="btn-action btn-action-sm m3d-dl-link" href="${esc(url)}" download="${esc(spec.downloadName)}" data-m3d-size-url="${esc(url)}">
              <span>${esc(shortBtn)}</span>
              <span class="m3d-dl-size num" data-m3d-size-slot="${esc(url)}"></span>
            </a>`;
          })
          .join("")}
      </div>
    </div>
  `;
}

function renderFishCreekBody(data, study) {
  const info = data.model_info || {};
  const ab = data.ab_summary_2036 || {};
  const loads26 = data.fish_creek_loads?.today_2026 || {};
  const loads10 = data.fish_creek_loads?.sir_2010_2011 || {};
  const loads36a = data.fish_creek_loads?.baseline_2036_a || {};
  const loads36b = data.fish_creek_loads?.mitigated_2036_b || {};
  const wilson26 = data.wilson_wells?.today_2026 || {};
  const wilson36a = data.wilson_wells?.baseline_2036_a || {};
  const wilson36b = data.wilson_wells?.mitigated_2036_b || {};
  const calWells = Array.isArray(data.calibration_wells) ? data.calibration_wells : [];
  const mit = info.scenario_b_mitigation || {};

  const gridStr = Array.isArray(info.grid_3d) ? info.grid_3d.join("×") : "6×490×355";
  const nPartM = Number.isFinite(Number(info.n_particles))
    ? `${(Number(info.n_particles) / 1e6).toFixed(1)}M`
    : "2.4M";

  const srcRowsHtml = FC_SOURCE_ORDER.map((key) => {
    const meta = FC_SOURCE_STYLE[key] || { label: key, color: "#777" };
    const fcAdd = loads26.source_pct_added?.[key];
    const fcTot = loads26.source_pct_total?.[key];
    const wShalAdd = wilson26.source_pct_shallow_added?.[key];
    const wScrTot = wilson26.source_pct_screen?.[key];
    const fcAddLb =
      Number.isFinite(Number(fcAdd)) && Number.isFinite(Number(loads26.added_load_lb_yr))
        ? (Number(fcAdd) / 100) * Number(loads26.added_load_lb_yr)
        : null;
    const isLivestock = key === "livestock_bg";
    const rowLabel = isLivestock ? "Livestock (added) / Ambient 0.14 mg/L" : meta.label;
    return `<tr>
      <td><span class="m3d-legend-swatch" style="background:${meta.color};"></span><strong>${esc(rowLabel)}</strong></td>
      <td class="num"><strong>${fmtPct(fcAdd, 1)}</strong></td>
      <td class="num">${fcAddLb != null ? `${fmtInt(fcAddLb)} lb/yr` : "—"}</td>
      <td class="num">${fmtPct(fcTot, 1)}</td>
      <td class="num"><strong>${fmtPct(wShalAdd, 1)}</strong></td>
      <td class="num">${fmtPct(wScrTot, 1)}</td>
    </tr>`;
  }).join("");

  const calRowsHtml = calWells
    .map((w) => {
      const obsRange =
        w.obs_max_mgl != null && Number(w.obs_max_mgl) > Number(w.obs_med_mgl)
          ? `${fmtFixed(w.obs_med_mgl, 2)} (max ${fmtFixed(w.obs_max_mgl, 2)})`
          : fmtFixed(w.obs_med_mgl, 2);
      const topSrc = Object.entries(w.src_pct_2026 || {})
        .filter(([k]) => k !== "livestock_bg")
        .sort((a, b) => Number(b[1]) - Number(a[1]))[0];
      const topSrcTxt = topSrc && Number(topSrc[1]) >= 1
        ? `${(FC_SOURCE_STYLE[topSrc[0]]?.label || topSrc[0]).replace("Residential ", "")} ${Number(topSrc[1]).toFixed(0)}%`
        : "Ambient";
      return `<tr>
        <td>
          <strong>${esc(w.label)}</strong>
          <div class="micro-note mono">${esc(w.site_id || "")}</div>
        </td>
        <td>
          <div>${esc(w.role || "")}</div>
          <div class="micro-note num">${esc(w.horizon || "")} · ${fmtNum(w.depth_ft, 1)} ft</div>
        </td>
        <td class="num">${esc(obsRange)}</td>
        <td class="num">${fmtFixed(w.mod_2010_11_med_mgl, 2)}</td>
        <td class="num">${fmtFixed(w.mod_2026_mgl, 2)}</td>
        <td class="num">${fmtFixed(w.mod_2036_a_mgl, 2)}</td>
        <td class="num m3d-col-mit">${fmtFixed(w.mod_2036_b_mgl, 2)}</td>
        <td class="micro-note num">${esc(topSrcTxt)}</td>
      </tr>`;
    })
    .join("");

  return `
    <header class="m3d-study-header">
      <div class="m3d-study-head-top">
        <div>
          <p class="briefing-kicker">${esc(study.kicker)}</p>
          <h2 class="briefing-h1 m3d-h1">${esc(info.title || "West Bank / Fish Creek Multi-Source Nitrogen (NO₃-N)")}</h2>
          <p class="briefing-lead">
            42-year source-tagged 3D GPU transport (${esc(info.timeline || "1995 Q1 → 2036 Q4")}) separating six nitrogen pathways across the West Bank alluvial aquifer, with an exact ${esc(info.fork_quarter || "2026 Q1")} baseline vs. mitigation fork.
          </p>
        </div>
        <div class="m3d-head-actions">
          <button type="button" class="btn-action" data-m3d-explore-sim="${esc(study.scenarioId)}">
            Explore in Screening Lab (${esc(study.scenarioLabel)})
          </button>
        </div>
      </div>

      <div class="briefing-meta-row num">
        <span>Grid: <strong>${esc(gridStr)}</strong> (${fmtNum(info.conc_grid_m, 0)} m conc.)</span>
        <span><strong>${esc(nPartM)} particles</strong> · ${fmtFixed(info.transport_ab_s, 1)} s on ${esc(data.gpu_device || "Blackwell GPU")}</span>
        <span>Mass error: <strong>${fmtMassBalancePct(info.mass_conservation_max_err_pct)}</strong></span>
        <span>Ambient bg: <strong>${fmtFixed(info.ambient_bg_no3_mgl, 2)} mg/L NO₃-N</strong></span>
        ${data.generated_at ? `<span>Run ${esc(fmtDateShort(data.generated_at))}</span>` : ""}
      </div>
    </header>

    <div class="m3d-kpi-strip num" role="list" aria-label="Fish Creek key findings">
      <div class="m3d-kpi-card is-accent" role="listitem">
        <span class="m3d-kpi-kicker">2026 Fish Creek Added GW N</span>
        <span class="m3d-kpi-val">${fmtInt(loads26.added_load_lb_yr)} lb/yr</span>
        <span class="m3d-kpi-sub">Total GW N: ${fmtInt(loads26.total_load_lb_yr)} lb/yr (avg ${fmtFixed(loads26.gw_inflow_no3_mgl, 3)} mg/L)</span>
      </div>
      <div class="m3d-kpi-card is-terracotta" role="listitem">
        <span class="m3d-kpi-kicker">Top 2 Added N Sources (2026)</span>
        <span class="m3d-kpi-val">Septic ${fmtPct(loads26.source_pct_added?.septic, 1)} · TVWSD ${fmtPct(loads26.source_pct_added?.tvwsd_uic, 1)}</span>
        <span class="m3d-kpi-sub">Wilson shallow added N: ${fmtPct(wilson26.source_pct_shallow_added?.septic, 1)} septic</span>
      </div>
      <div class="m3d-kpi-card is-moss" role="listitem">
        <span class="m3d-kpi-kicker">2036 Mitigation Added Load Drop</span>
        <span class="m3d-kpi-val">−${fmtPct(ab.fc_added_reduction_pct, 1)}</span>
        <span class="m3d-kpi-sub">${fmtInt(ab.fc_added_load_a_lb_yr)} → ${fmtInt(ab.fc_added_load_b_lb_yr)} lb/yr added N</span>
      </div>
      <div class="m3d-kpi-card is-moss" role="listitem">
        <span class="m3d-kpi-kicker">2036 Wells &gt;0.5 / &gt;2.0 mg/L</span>
        <span class="m3d-kpi-val">−${fmtPct(ab.wells_gt05_reduction_pct, 1)} / −${fmtPct(ab.wells_gt2_reduction_pct, 0)}</span>
        <span class="m3d-kpi-sub">${fmtInt(ab.wells_gt05_a)} → ${fmtInt(ab.wells_gt05_b)} (&gt;0.5) · ${fmtInt(ab.wells_gt2_a)} → ${fmtInt(ab.wells_gt2_b)} (&gt;2.0)</span>
      </div>
    </div>

    <div class="m3d-hero-grid">
      <div class="m3d-hero-media">
        ${renderMediaCardShell(study, "mp4")}
      </div>

      <div class="m3d-hero-cards">
        <section class="card-flat m3d-card">
          <h3 class="m3d-card-title">2026 Source Attribution — Fish Creek vs. Wilson Wells</h3>
          <p class="micro-note" style="margin:0 0 10px 0;">
            Every particle carries its origin tag from release to discharge. Shares below separate anthropogenic <strong>added N above the ${fmtFixed(info.ambient_bg_no3_mgl, 2)} mg/L ambient background</strong> for both Fish Creek groundwater inflow and ${fmtInt(wilson26.n_wilson_wells)} Wilson domestic wells.
          </p>

          <div class="m3d-bar-block">
            <div class="m3d-bar-head">
              <span>Fish Creek Added GW N Load (2026)</span>
              <span class="num">${fmtInt(loads26.added_load_lb_yr)} lb/yr</span>
            </div>
            ${renderStackedBar(loads26.source_pct_added)}
          </div>

          <div class="m3d-bar-block">
            <div class="m3d-bar-head">
              <span>Wilson Shallow Wells Added N (2026, n=${fmtInt(wilson26.n_wilson_wells)})</span>
              <span class="num">mean ${fmtFixed(wilson26.shallow_mean_mgl, 3)} mg/L</span>
            </div>
            ${renderStackedBar(wilson26.source_pct_shallow_added)}
          </div>

          <div class="m3d-bar-block">
            <div class="m3d-bar-head">
              <span>Wilson Well-Screen Total N (incl. ambient)</span>
              <span class="num">mean ${fmtFixed(wilson26.screen_mean_mgl, 3)} mg/L</span>
            </div>
            ${renderStackedBar(wilson26.source_pct_screen)}
          </div>

          ${renderSourceLegend()}

          <div class="deploy-table-wrap" style="margin-top:10px;">
            <table class="compact-table deploy-table m3d-table">
              <thead>
                <tr>
                  <th>Nitrogen Source</th>
                  <th>FC Added %</th>
                  <th>FC Added Load</th>
                  <th>FC Total %</th>
                  <th>Wilson Shallow Added %</th>
                  <th>Wilson Screen Total %</th>
                </tr>
              </thead>
              <tbody>${srcRowsHtml}</tbody>
            </table>
          </div>
        </section>

        <section class="card-flat m3d-card">
          <h3 class="m3d-card-title">2036 Baseline (A) vs. Mitigated (B) A/B Scorecard</h3>
          <p class="micro-note" style="margin:0 0 8px 0;">
            Scenario B forks cleanly at ${esc(info.fork_quarter || "2026 Q1")}:
            <strong>Septic</strong> ${esc(mit.septic || "−60%")};
            <strong>TVWSD UIC</strong> ${esc(mit.tvwsd_uic || "−35%")};
            <strong>Golf &amp; Lawns</strong> ${esc(mit.golf_lawns || "−50%")}.
          </p>
          <div class="deploy-table-wrap">
            <table class="compact-table deploy-table m3d-table">
              <thead>
                <tr>
                  <th>2036 Q4 Metric</th>
                  <th>Baseline (A)</th>
                  <th>Mitigated (B)</th>
                  <th>Reduction</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td><strong>Fish Creek Added GW N Load</strong></td>
                  <td class="num">${fmtInt(ab.fc_added_load_a_lb_yr)} lb/yr</td>
                  <td class="num m3d-col-mit"><strong>${fmtInt(ab.fc_added_load_b_lb_yr)} lb/yr</strong></td>
                  <td class="num m3d-delta-good">−${fmtPct(ab.fc_added_reduction_pct, 1)}</td>
                </tr>
                <tr>
                  <td><strong>Fish Creek Total GW N Load</strong> (incl. 0.14 mg/L bg)</td>
                  <td class="num">${fmtInt(ab.fc_total_load_a_lb_yr)} lb/yr</td>
                  <td class="num m3d-col-mit">${fmtInt(ab.fc_total_load_b_lb_yr)} lb/yr</td>
                  <td class="num m3d-delta-good">−${fmtPct(ab.fc_total_reduction_pct, 1)}</td>
                </tr>
                <tr>
                  <td><strong>Valley Wells &gt;0.5 mg/L NO₃-N</strong></td>
                  <td class="num">${fmtInt(ab.wells_gt05_a)}</td>
                  <td class="num m3d-col-mit"><strong>${fmtInt(ab.wells_gt05_b)}</strong></td>
                  <td class="num m3d-delta-good">−${fmtPct(ab.wells_gt05_reduction_pct, 1)}</td>
                </tr>
                <tr>
                  <td><strong>Valley Wells &gt;2.0 mg/L NO₃-N</strong></td>
                  <td class="num">${fmtInt(ab.wells_gt2_a)}</td>
                  <td class="num m3d-col-mit"><strong>${fmtInt(ab.wells_gt2_b)}</strong></td>
                  <td class="num m3d-delta-good">−${fmtPct(ab.wells_gt2_reduction_pct, 1)}</td>
                </tr>
                <tr>
                  <td><strong>Plume Footprint &gt;0.5 / &gt;2.0 mg/L</strong></td>
                  <td class="num">${fmtFixed(ab.area_gt05_a_km2, 2)} / ${fmtFixed(ab.area_gt2_a_km2, 3)} km²</td>
                  <td class="num m3d-col-mit">${fmtFixed(ab.area_gt05_b_km2, 2)} / ${fmtFixed(ab.area_gt2_b_km2, 3)} km²</td>
                  <td class="num m3d-delta-good">−${fmtPct(ab.area_gt05_reduction_pct, 1)} / −${fmtPct(ab.area_gt2_reduction_pct, 1)}</td>
                </tr>
                <tr>
                  <td><strong>Wilson Shallow Wells &gt;0.5 mg/L</strong> (mean)</td>
                  <td class="num">${fmtInt(ab.wilson_wells_gt05_a)} (${fmtFixed(ab.wilson_shallow_mean_a_mgl, 3)} mg/L)</td>
                  <td class="num m3d-col-mit">${fmtInt(ab.wilson_wells_gt05_b)} (${fmtFixed(ab.wilson_shallow_mean_b_mgl, 3)} mg/L)</td>
                  <td class="num m3d-delta-good">−${fmtPct(((ab.wilson_wells_gt05_a - ab.wilson_wells_gt05_b) / Math.max(1, ab.wilson_wells_gt05_a)) * 100, 1)}</td>
                </tr>
                <tr>
                  <td><strong>Wilson Screened Wells &gt;0.5 mg/L</strong></td>
                  <td class="num">${fmtInt(wilson36a.wells_screen_gt05)} (${fmtFixed(wilson36a.screen_mean_mgl, 3)} mg/L)</td>
                  <td class="num m3d-col-mit">${fmtInt(wilson36b.wells_screen_gt05)} (${fmtFixed(wilson36b.screen_mean_mgl, 3)} mg/L)</td>
                  <td class="num m3d-delta-good">−100.0%</td>
                </tr>
              </tbody>
            </table>
          </div>
          <p class="micro-note num" style="margin:8px 0 0 0;">
            2010–2011 USGS SIR period modeled Fish Creek load: ${fmtInt(loads10.total_load_lb_yr)} lb/yr total (${fmtInt(loads10.added_load_lb_yr)} lb/yr added) vs. 2036 baseline ${fmtInt(loads36a.total_load_lb_yr)} lb/yr (${fmtInt(loads36a.added_load_lb_yr)} added) and 2036 mitigated ${fmtInt(loads36b.total_load_lb_yr)} lb/yr (${fmtInt(loads36b.added_load_lb_yr)} added).
          </p>
        </section>
      </div>
    </div>

    <section class="m3d-section">
      <h3 class="briefing-h2">7-Station USGS SIR 2013–5117 Groundwater Calibration (NO₃-N, mg/L)</h3>
      <p class="briefing-p">
        Modeled 2010–2011 medians sampled at each monitoring well's physical depth horizon (L1a shallow water table 0–16 ft vs. L1b alluvial screen 16–60 ft) compared against USGS SIR 2013–5117 observed medians/peaks and projected through 2026 and 2036 A/B.
      </p>
      <div class="deploy-table-wrap">
        <table class="compact-table deploy-table m3d-table">
          <thead>
            <tr>
              <th>Station</th>
              <th>Role &amp; Horizon</th>
              <th>USGS Obs Med (Max)</th>
              <th>Model 2010–11</th>
              <th>Model 2026</th>
              <th>2036 A (Base)</th>
              <th>2036 B (Mitig.)</th>
              <th>Lead Added Source (2026)</th>
            </tr>
          </thead>
          <tbody>${calRowsHtml}</tbody>
        </table>
      </div>
    </section>

    <details class="m3d-details">
      <summary>Sources, Leaching Parameters &amp; Screening Caveats</summary>
      <div class="m3d-details-body">
        <ul class="briefing-list deploy-compact-list">
          <li><strong>Method:</strong> ${esc(info.method || "3D GPU Source-Tagged RWPT + Weak IST (NO3-N)")}; ${fmtInt(info.n_steps)} steps at Δt = ${fmtNum(info.dt_days, 0)} d; peak VRAM ${fmtFixed(info.peak_vram_gib, 2)} GiB.</li>
          <li><strong>Seeding &amp; leaching fractions:</strong> ${fmtInt(info.seeding_counts?.unsew_wells)} unsewered residential wells (${fmtInt(info.seeding_counts?.snapped_foothill_wells)} snapped foothill wells), ${fmtInt(info.seeding_counts?.ss_cells)} Shooting Star &amp; ${fmtInt(info.seeding_counts?.tp_cells)} Teton Pines golf cells (f_leach = ${fmtFixed(info.f_leach_golf, 2)}), ${fmtInt(info.seeding_counts?.lawn_cells)} residential lawn cells (f_leach = ${fmtFixed(info.f_leach_lawn, 2)}), ${fmtInt(info.seeding_counts?.srr_cells)} Snake River Ranch livestock cells (f_leach = ${fmtFixed(info.f_leach_livestock, 3)}).</li>
          <li><strong>Caveats:</strong> Screening-level 50 m model built on valley Spatial-K groundwater flow; concentrations represent cell-averaged upper-aquifer NO₃-N rather than individual wellhead nitrate samples. Seasonal snowmelt/irrigation spikes (e.g., A-R1D-W1 peak 4.30 mg/L) exceed quarterly cell averages.</li>
          <li><strong>Primary Sources:</strong> USGS SIR 2013–5117 (Eddy-Miller et al., 2013, Fish Creek Basin Water Quality &amp; Groundwater-Surface Water Interactions); Teton County WQMP 2024; TVWSD &amp; APWSD WDEQ Class V UIC permits; WSEO permitted wells.</li>
        </ul>
      </div>
    </details>
  `;
}

function renderSouthParkBody(data, study) {
  const info = data.model_info || {};
  const rec = info.scenario_b_recovery || {};
  const fate26 = info.wwtp_fate_2026 || {};
  const phys = info.physics_params || {};
  const pubCal = Array.isArray(data.pub_place_timeseries_cal) ? data.pub_place_timeseries_cal : [];
  const wells = Array.isArray(data.well_verification) ? data.well_verification : [];
  const pwsWells = wells.filter((w) => w.group !== "wwtp_nh3");
  const wwtpWells = wells.filter((w) => w.group === "wwtp_nh3");

  const qRows = Array.isArray(data.quarterly_summary) ? data.quarterly_summary : [];
  const q2036 = qRows.find((r) => Number(r.year) === 2036 && Number(r.quarter) === 4) || qRows[qRows.length - 1] || {};
  const no3AreaDropPct =
    Number(q2036.no3_gt2_km2_a) > 0
      ? ((Number(q2036.no3_gt2_km2_a) - Number(q2036.no3_gt2_km2_b)) / Number(q2036.no3_gt2_km2_a)) * 100
      : 96.4;
  const nh3AreaDropPct =
    Number(q2036.nh3_gt05_km2_a) > 0
      ? ((Number(q2036.nh3_gt05_km2_a) - Number(q2036.nh3_gt05_km2_b)) / Number(q2036.nh3_gt05_km2_a)) * 100
      : 100.0;

  const nPartM = Number.isFinite(Number(info.n_particles_total))
    ? `${(Number(info.n_particles_total) / 1e6).toFixed(1)}M`
    : "2.0M";

  const pubCalRowsHtml = pubCal
    .map((r) => {
      const yrLabel = Math.floor(Number(r.year)) === 2024 ? "Mar 2024" : String(Math.floor(Number(r.year)));
      return `<tr>
        <td class="num"><strong>${esc(yrLabel)}</strong></td>
        <td class="num"><strong>${fmtFixed(r.obs_mg_l, 2)}</strong></td>
        <td class="num">${fmtFixed(r.model_mg_l, 2)}</td>
        <td class="num">+${fmtPct(r.rel_err_pct, 1)}</td>
      </tr>`;
    })
    .join("");

  const pwsRowsHtml = pwsWells
    .map((w) => {
      return `<tr>
        <td>
          <strong>${esc(w.id)}</strong>
          <div class="micro-note">${esc(w.obs_note || "")}</div>
        </td>
        <td class="num">${esc(w.layer || "—")}</td>
        <td class="num"><strong>${fmtFixed(w.obs_mg_l, 2)}</strong></td>
        <td class="num">${fmtFixed(w.model_cal_mg_l, 2)}</td>
        <td class="num">${fmtFixed(w.model_2026_mg_l, 2)}</td>
        <td class="num">${fmtFixed(w.model_2036_a_mg_l, 2)}</td>
        <td class="num m3d-col-mit"><strong>${fmtFixed(w.model_2036_b_mg_l, 2)}</strong></td>
      </tr>`;
    })
    .join("");

  const wwtpRowsHtml = wwtpWells
    .map((w) => {
      const rng = Array.isArray(w.obs_range) && w.obs_range.length === 2
        ? `${fmtFixed(w.obs_range[0], 2)}–${fmtFixed(w.obs_range[1], 2)}`
        : fmtFixed(w.obs_mg_l, 2);
      const compliant2036B = Number(w.model_2036_b_mg_l) < 0.5;
      return `<tr>
        <td>
          <strong>${esc(w.id)}</strong>
          <div class="micro-note">${esc(w.obs_note || "")}</div>
        </td>
        <td class="num">${fmtFixed(w.obs_mg_l, 2)} <span class="micro-note">(${esc(rng)})</span></td>
        <td class="num">${fmtFixed(w.model_2008_mean_mg_l, 2)}</td>
        <td class="num">${fmtFixed(w.model_2008_q1_winter_mg_l, 2)} / ${fmtFixed(w.model_2008_q3_summer_mg_l, 2)}</td>
        <td class="num">${fmtFixed(w.model_2026_mg_l, 2)}</td>
        <td class="num">${fmtFixed(w.model_2036_a_mg_l, 2)}</td>
        <td class="num m3d-col-mit"><strong>${fmtFixed(w.model_2036_b_mg_l, 2)}</strong>${
          compliant2036B ? ` <span class="pfas-status-tag">&lt;0.50</span>` : ""
        }</td>
      </tr>`;
    })
    .join("");

  return `
    <header class="m3d-study-header">
      <div class="m3d-study-head-top">
        <div>
          <p class="briefing-kicker">${esc(study.kicker)}</p>
          <h2 class="briefing-h1 m3d-h1">${esc(info.name || "South Park / Flat Creek Nitrate & Ammonia (NH₃ → NO₃⁻)")}</h2>
          <p class="briefing-lead">
            47-year coupled reactive 3D GPU transport (${esc(info.timeline || "1990 Q1 → 2036 Q4")}) tracking unsewered South Hwy 89 septic nitrate (Pub Place PWS &gt;10 mg/L EPA MCL) and Jackson WWTP lagoon ammonia seepage with seasonal nitrification and WGFD wetland denitrification.
          </p>
        </div>
        <div class="m3d-head-actions">
          <button type="button" class="btn-action" data-m3d-explore-sim="${esc(study.scenarioId)}">
            Explore in Screening Lab (${esc(study.scenarioLabel)})
          </button>
        </div>
      </div>

      <div class="briefing-meta-row num">
        <span><strong>${esc(nPartM)} particles</strong> (${fmtNum(Number(info.n_particles_septic) / 1e6, 1)}M septic + ${fmtNum(Number(info.n_particles_wwtp) / 1e6, 1)}M WWTP)</span>
        <span>${fmtNum(info.conc_grid_m, 0)} m grid · ${fmtFixed(info.transport_seconds, 1)} s on ${esc(data.gpu_device || "Blackwell GPU")}</span>
        <span>Stoichiometry error: <strong>${fmtFixed(info.stoichiometry_max_err_pct, 2)}%</strong></span>
        <span>Dry-L1 stalled: <strong>${fmtInt(info.dry_l1_stalled_particles)}</strong></span>
        ${data.generated_at ? `<span>Run ${esc(fmtDateShort(data.generated_at))}</span>` : ""}
      </div>
    </header>

    <div class="m3d-kpi-strip num" role="list" aria-label="South Park key findings">
      <div class="m3d-kpi-card is-terracotta" role="listitem">
        <span class="m3d-kpi-kicker">Pub Place NO₃-N (2036 A vs. B)</span>
        <span class="m3d-kpi-val">${fmtFixed(rec.pub_place_2036_a_mgl, 2)} → ${fmtFixed(rec.pub_place_2036_b_mgl, 2)} mg/L</span>
        <span class="m3d-kpi-sub">Obs Mar 2024: 14.8 mg/L (EPA MCL 10.0)</span>
      </div>
      <div class="m3d-kpi-card is-moss" role="listitem">
        <span class="m3d-kpi-kicker">Pub Place Recovery (2027 Sewer)</span>
        <span class="m3d-kpi-val">&lt;10: ${esc(fmtYearQuarter(rec.pub_place_below_10mgl_mcl_year))} · &lt;3: ${esc(fmtYearQuarter(rec.pub_place_below_3mgl_year))}</span>
        <span class="m3d-kpi-sub">${fmtFixed(rec.pub_place_below_10mgl_mcl_year, 2)} / ${fmtFixed(rec.pub_place_below_3mgl_year, 2)} (within ~1.1 yr)</span>
      </div>
      <div class="m3d-kpi-card is-moss" role="listitem">
        <span class="m3d-kpi-kicker">WWTP / WGF &lt;0.50 mg/L NH₃-N</span>
        <span class="m3d-kpi-val">${esc(fmtYearQuarter(rec.wwtp_wgf_below_050mgl_nh3_year))} (${fmtFixed(rec.wwtp_wgf_below_050mgl_nh3_year, 2)})</span>
        <span class="m3d-kpi-sub">2036 max NH₃-N: ${fmtFixed(rec.wwtp_max_nh3_2036_a_mgl, 2)} (A) → ${fmtFixed(rec.wwtp_max_nh3_2036_b_mgl, 2)} (B)</span>
      </div>
      <div class="m3d-kpi-card is-accent" role="listitem">
        <span class="m3d-kpi-kicker">2036 Plume Area Reduction</span>
        <span class="m3d-kpi-val">−${fmtPct(no3AreaDropPct, 1)} NO₃⁻ · −${fmtPct(nh3AreaDropPct, 0)} NH₃</span>
        <span class="m3d-kpi-sub">&gt;2 mg/L NO₃: ${fmtFixed(q2036.no3_gt2_km2_a, 2)}→${fmtFixed(q2036.no3_gt2_km2_b, 2)} km² · &gt;0.5 NH₃: ${fmtFixed(q2036.nh3_gt05_km2_a, 2)}→${fmtFixed(q2036.nh3_gt05_km2_b, 2)} km²</span>
      </div>
    </div>

    <div class="m3d-hero-grid">
      <div class="m3d-hero-media">
        ${renderMediaCardShell(study, "mp4")}
      </div>

      <div class="m3d-hero-cards">
        <section class="card-flat m3d-card">
          <h3 class="m3d-card-title">Pub Place PWS (WY5601258) 1995–2024 Calibration</h3>
          <p class="micro-note" style="margin:0 0 8px 0;">
            30-year observed nitrate climb at Pub Place (2.45 → 14.8 mg/L NO₃-N) vs. modeled L2 alluvial concentration under expanding Hwy 89 corridor septic loading (${fmtFixed(info.septic_load_2024_kg_n_day, 1)} kg-N/d in 2024).
          </p>
          <div class="deploy-table-wrap">
            <table class="compact-table deploy-table m3d-table">
              <thead>
                <tr>
                  <th>Year</th>
                  <th>Observed NO₃-N (mg/L)</th>
                  <th>Model L2 (mg/L)</th>
                  <th>Rel. Diff.</th>
                </tr>
              </thead>
              <tbody>${pubCalRowsHtml}</tbody>
            </table>
          </div>
        </section>

        <section class="card-flat m3d-card">
          <h3 class="m3d-card-title">2027 Mitigation Recovery Scorecard (Scenario B)</h3>
          <p class="micro-note" style="margin:0 0 8px 0;">
            ${esc(rec.intervention_start || "2027 Q1 (100% Hwy 89 sewer hookup + 95% WWTP lagoon seepage cutoff)")}
          </p>
          <div class="deploy-table-wrap">
            <table class="compact-table deploy-table m3d-table">
              <thead>
                <tr>
                  <th>Metric</th>
                  <th>2036 Baseline (A)</th>
                  <th>2036 Mitigated (B)</th>
                  <th>Recovery / Drop</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td><strong>Pub Place NO₃-N</strong></td>
                  <td class="num">${fmtFixed(rec.pub_place_2036_a_mgl, 2)} mg/L</td>
                  <td class="num m3d-col-mit"><strong>${fmtFixed(rec.pub_place_2036_b_mgl, 2)} mg/L</strong></td>
                  <td class="num m3d-delta-good">&lt;10 in ${esc(fmtYearQuarter(rec.pub_place_below_10mgl_mcl_year))}; &lt;3 in ${esc(fmtYearQuarter(rec.pub_place_below_3mgl_year))}</td>
                </tr>
                <tr>
                  <td><strong>WWTP / WGF Peak NH₃-N</strong></td>
                  <td class="num">${fmtFixed(rec.wwtp_max_nh3_2036_a_mgl, 2)} mg/L</td>
                  <td class="num m3d-col-mit"><strong>${fmtFixed(rec.wwtp_max_nh3_2036_b_mgl, 2)} mg/L</strong></td>
                  <td class="num m3d-delta-good">&lt;0.50 in ${esc(fmtYearQuarter(rec.wwtp_wgf_below_050mgl_nh3_year))}</td>
                </tr>
                <tr>
                  <td><strong>Nitrate Plume &gt;2 mg/L Area</strong></td>
                  <td class="num">${fmtFixed(q2036.no3_gt2_km2_a, 3)} km²</td>
                  <td class="num m3d-col-mit"><strong>${fmtFixed(q2036.no3_gt2_km2_b, 3)} km²</strong></td>
                  <td class="num m3d-delta-good">−${fmtPct(no3AreaDropPct, 1)}</td>
                </tr>
                <tr>
                  <td><strong>Ammonia Plume &gt;0.50 mg/L Area</strong></td>
                  <td class="num">${fmtFixed(q2036.nh3_gt05_km2_a, 3)} km²</td>
                  <td class="num m3d-col-mit"><strong>${fmtFixed(q2036.nh3_gt05_km2_b, 3)} km²</strong></td>
                  <td class="num m3d-delta-good">−${fmtPct(nh3AreaDropPct, 1)}</td>
                </tr>
                <tr>
                  <td><strong>WSEO Wells &gt;2 / &gt;10 mg/L NO₃-N</strong></td>
                  <td class="num">${fmtInt(q2036.wells_no3_gt2_a)} / ${fmtInt(q2036.wells_no3_gt10_a)}</td>
                  <td class="num m3d-col-mit"><strong>${fmtInt(q2036.wells_no3_gt2_b)} / ${fmtInt(q2036.wells_no3_gt10_b)}</strong></td>
                  <td class="num m3d-delta-good">−100% / −100%</td>
                </tr>
              </tbody>
            </table>
          </div>
        </section>

        <div class="m3d-note-box">
          <strong>Dry-L1 Terrace &amp; Coupled Stoichiometry Notes:</strong>
          <ul class="briefing-list deploy-compact-list" style="margin-top:4px;">
            <li><strong>Dry-L1 terrace routing (${fmtInt(info.dry_l1_stalled_particles)} stalled particles):</strong> Where the upper Hwy 89 terrace sits above the water table (unsaturated L1), septic percolation is routed vertically through the vadose column directly into the active saturated L2 aquifer so no mass strands in dry L1 cells.</li>
            <li><strong>Exact molar N conservation (${fmtFixed(info.stoichiometry_max_err_pct, 2)}% max error):</strong> Coupled Markov <code>NH₄⁺ → NO₃⁻</code> nitrification (retardation R = ${fmtNum(phys.r_nh4_alluv, 1)} alluvium / ${fmtNum(phys.r_nh4_zone4, 1)} fine-grained; seasonal rate ×${fmtNum(phys.season_nit_mult?.["1"], 2)} winter to ×${fmtNum(phys.season_nit_mult?.["3"], 2)} summer) plus WGFD wetland denitrification (${fmtFixed(fate26.pct_denitrified, 2)}% of emitted WWTP N) and NO₃⁻ IST matrix exchange (β = ${fmtNum(phys.no3_ist_beta, 2)}).</li>
            <li><strong>WWTP lagoon N fate (2026):</strong> ${fmtFixed(fate26.pct_snake_river_of_emitted, 1)}% exits to the Snake River and ${fmtFixed(fate26.pct_flat_creek_of_emitted, 1)}% to Flat Creek (${fmtFixed(fate26.pct_total_river_of_emitted, 1)}% of emitted / ${fmtFixed(fate26.pct_river_of_terminal_exit, 1)}% of terminal exits; implied seepage ${fmtInt(info.wwtp_implied_seepage_gpd_at_20mgl)} gpd at 20 mg/L).</li>
          </ul>
        </div>
      </div>
    </div>

    <section class="m3d-section">
      <h3 class="briefing-h2">WWTP Compliance &amp; WGFD Downgradient Wells — Ammonia (NH₃-N, mg/L)</h3>
      <p class="briefing-p">
        WDEQ Class I groundwater standard is <strong>0.50 mg/L NH₃-N</strong>. All six compliance and WGFD downgradient wells show winter nitrification slowdown (higher Q1 NH₃-N) and recover below 0.50 mg/L under Scenario B lagoon seepage cutoff.
      </p>
      <div class="deploy-table-wrap">
        <table class="compact-table deploy-table m3d-table">
          <thead>
            <tr>
              <th>Compliance / WGFD Well</th>
              <th>Obs 2008 Mean (Range)</th>
              <th>Model 2008 Mean</th>
              <th>Model Q1 Win / Q3 Sum</th>
              <th>Model 2026</th>
              <th>2036 A (Base)</th>
              <th>2036 B (Mitig.)</th>
            </tr>
          </thead>
          <tbody>${wwtpRowsHtml}</tbody>
        </table>
      </div>
    </section>

    <section class="m3d-section">
      <h3 class="briefing-h2">South Park Septic PWS &amp; Control Well Verification (NO₃-N, mg/L)</h3>
      <div class="deploy-table-wrap">
        <table class="compact-table deploy-table m3d-table">
          <thead>
            <tr>
              <th>Well / Public Water System</th>
              <th>Layer</th>
              <th>Observed</th>
              <th>Model Cal.</th>
              <th>Model 2026</th>
              <th>2036 A (Base)</th>
              <th>2036 B (Mitig.)</th>
            </tr>
          </thead>
          <tbody>${pwsRowsHtml}</tbody>
        </table>
      </div>
    </section>

    <details class="m3d-details">
      <summary>Sources, Reaction Parameters &amp; Screening Caveats</summary>
      <div class="m3d-details-body">
        <ul class="briefing-list deploy-compact-list">
          <li><strong>Reaction kinetics:</strong> Anoxic/core nitrification k = ${fmtNum(phys.k_nit_anox_inv_day, 4)} d⁻¹, oxic fringe k = ${fmtNum(phys.k_nit_oxic_inv_day, 3)} d⁻¹, WGFD wetland denitrification k = ${fmtNum(phys.k_denit_wgfd_inv_day, 3)} d⁻¹, NO₃⁻ IST k_im = ${fmtNum(phys.no3_ist_k_im_inv_day, 5)} d⁻¹ (β = ${fmtNum(phys.no3_ist_beta, 2)}).</li>
          <li><strong>Caveats:</strong> Pub Place model concentrations track 13–23% above observed historical values (conservative upper bound) because individual septic drainfield timing and domestic pumpage are aggregated onto 50 m cells. Scenario B assumes rapid 2027 Q1 hookup and 95% lagoon seepage cutoff; phased construction shifts recovery proportionally.</li>
          <li><strong>Primary Sources:</strong> EPA SDWIS / WDEQ PWS monitoring (Pub Place WY5601258, O Bar B WY5601693, Valley View WY5601499); Trihydro &amp; Town of Jackson WWTP Compliance Monitoring (Wells #4, #5, #7, #8 &amp; WGFD #2–#3, 2008); USGS-432730110474601; Teton County WQMP 2024.</li>
        </ul>
      </div>
    </details>
  `;
}

function renderJacksonBenzeneBody(data, study) {
  const gp = data.grid_and_physics || {};
  const rt = data.runtime_seconds || {};
  const fs = data.flow_solves || {};
  const sc = data.scenarios || {};
  const sens = data.sensitivity || {};
  const smear = gp.smear_source || {};
  const bioNom = gp.biodegradation_nominal || {};

  const s0 = sc.S0_0gpm || {};
  const s1 = sc.S1_150gpm || {};
  const s2 = sc.S2_400gpm || {};
  const millDew = sens.secondary_50_s_millward_100ppb_smear?.dewater_millward_150gpm || {};
  const cum750 = sens.cumulative_3site_750gpm_on_mogul_plume || {};

  const f0 = fs.S0_0gpm || {};
  const f1 = fs.S1_150gpm || {};
  const f2 = fs.S2_400gpm || {};
  const fMill = fs.S1_millward_150gpm || {};
  const fCum = fs.S_cumulative_750gpm || {};

  const cumFcDeplGpm = Number(fCum.hydraulics?.flat_creek_depletion_gpm);
  const cumFcDeplPctOf750 = Number.isFinite(cumFcDeplGpm) ? (cumFcDeplGpm / 750.0) * 100.0 : null;

  const pumpRows = [
    {
      name: "S0 · 0 GPM Ambient",
      sub: "No dewatering (Mogul 1,040 ppb smear)",
      mb: f0.mass_balance_pct,
      pitFt: 0,
      sumpFt: 0,
      fcDepl: "0.0 GPM (0%)",
      sumpPpb: s0.steady_dewater_budget?.sump_raw_ppb ?? 0,
      sumpMcl: s0.steady_dewater_budget?.sump_x_epa_mcl ?? 0,
      sumpKg: s0.steady_dewater_budget?.sump_annual_kg ?? 0,
      receptors: s0.day365_snapshot?.receptors_ppb || {},
      wskWell: s0.day365_snapshot?.wsk_well_ppb,
      elkRefuge: s0.steady_dewater_budget?.elk_refuge_g_day ?? 0,
      highlightSump: false,
    },
    {
      name: "S1 · 150 GPM Mogul",
      sub: "Moderate L1 dewatering at Mogul / N. Cache",
      mb: f1.mass_balance_pct,
      pitFt: f1.hydraulics?.peaceman_pit_drawdown_l1_ft,
      sumpFt: f1.hydraulics?.peaceman_sump_1m_drawdown_l1_ft,
      fcDepl: `${fmtFixed(f1.hydraulics?.flat_creek_depletion_gpm, 1)} GPM (${fmtPct(f1.hydraulics?.flat_creek_depletion_pct_of_pump, 1)})`,
      sumpPpb: s1.steady_dewater_budget?.sump_raw_ppb,
      sumpMcl: s1.steady_dewater_budget?.sump_x_epa_mcl,
      sumpKg: s1.steady_dewater_budget?.sump_annual_kg,
      receptors: s1.day365_snapshot?.receptors_ppb || {},
      wskWell: s1.day365_snapshot?.wsk_well_ppb,
      elkRefuge: s1.steady_dewater_budget?.elk_refuge_g_day ?? 0,
      highlightSump: true,
    },
    {
      name: "S2 · 400 GPM Mogul",
      sub: "Heavy dewatering (65% L1 + 35% L2)",
      mb: f2.mass_balance_pct,
      pitFt: f2.hydraulics?.peaceman_pit_drawdown_l1_ft,
      sumpFt: f2.hydraulics?.peaceman_sump_1m_drawdown_l1_ft,
      fcDepl: `${fmtFixed(f2.hydraulics?.flat_creek_depletion_gpm, 1)} GPM (${fmtPct(f2.hydraulics?.flat_creek_depletion_pct_of_pump, 1)})`,
      sumpPpb: s2.steady_dewater_budget?.sump_raw_ppb,
      sumpMcl: s2.steady_dewater_budget?.sump_x_epa_mcl,
      sumpKg: s2.steady_dewater_budget?.sump_annual_kg,
      receptors: s2.day365_snapshot?.receptors_ppb || {},
      wskWell: s2.day365_snapshot?.wsk_well_ppb,
      elkRefuge: s2.steady_dewater_budget?.elk_refuge_g_day ?? 0,
      highlightSump: true,
    },
    {
      name: "50 S. Millward · 150 GPM",
      sub: "Secondary 100 ppb LNAPL smear dewatering",
      mb: fMill.mass_balance_pct,
      pitFt: fMill.hydraulics?.peaceman_pit_drawdown_l1_ft,
      sumpFt: fMill.hydraulics?.peaceman_sump_1m_drawdown_l1_ft,
      fcDepl: `${fmtFixed(fMill.hydraulics?.flat_creek_depletion_gpm, 1)} GPM (${fmtPct(fMill.hydraulics?.flat_creek_depletion_pct_of_pump, 1)})`,
      sumpPpb: millDew.budget?.sump_raw_ppb,
      sumpMcl: millDew.budget?.sump_x_epa_mcl,
      sumpKg: millDew.budget?.sump_annual_kg,
      receptors: millDew.day365?.receptors_ppb || {},
      wskWell: millDew.day365?.wsk_well_ppb,
      elkRefuge: millDew.budget?.elk_refuge_g_day ?? 0,
      highlightSump: false,
    },
    {
      name: "Cumulative 3-Site · 750 GPM",
      sub: cum750.sites || "Mogul 400 + 50 S. Millward 150 + 175 N. Jackson 200 GPM",
      mb: fCum.mass_balance_pct,
      pitFt: fCum.hydraulics?.peaceman_pit_drawdown_l1_ft,
      sumpFt: fCum.hydraulics?.peaceman_sump_1m_drawdown_l1_ft,
      fcDepl: `${fmtFixed(cumFcDeplGpm, 1)} GPM (${cumFcDeplPctOf750 != null ? `${cumFcDeplPctOf750.toFixed(1)}% of 750` : "—"})`,
      sumpPpb: cum750.budget?.sump_raw_ppb,
      sumpMcl: cum750.budget?.sump_x_epa_mcl,
      sumpKg: cum750.budget?.sump_annual_kg,
      receptors: cum750.day365?.receptors_ppb || {},
      wskWell: cum750.day365?.wsk_well_ppb,
      elkRefuge: cum750.budget?.elk_refuge_g_day ?? 0,
      highlightSump: true,
    },
  ];

  const pumpRowsHtml = pumpRows
    .map((r) => {
      const sumpTxt =
        Number(r.sumpPpb) > 0
          ? `<strong>${fmtFixed(r.sumpPpb, 1)} ppb</strong> <span class="m3d-mcl-badge">${fmtFixed(r.sumpMcl, 0)}× MCL</span><div class="micro-note num">${fmtFixed(r.sumpKg, 1)} kg/yr raw</div>`
          : "0 ppb (no pump)";
      const recSummary =
        r.name.startsWith("50 S. Millward")
          ? `50 S. Millward L1: ${fmtFixed(r.receptors.millward_50_l1, 1)} · WSK*: ${fmtFixed(r.wskWell, 2)} · Elk Ref: 0.0`
          : `175 N. Jackson: ${fmtFixed(r.receptors.jackson_175_l1, 0)} · Hidden H: ${fmtFixed(r.receptors.hidden_hollow_l1, 0)} · WSK*: ${fmtFixed(r.wskWell, 1)} · Town Sq / Elk: 0`;
      return `<tr>
        <td>
          <strong>${esc(r.name)}</strong>
          <div class="micro-note">${esc(r.sub)}</div>
        </td>
        <td class="num">${fmtMassBalancePct(r.mb)}</td>
        <td class="num">${fmtFixed(r.pitFt, 2)} / ${fmtFixed(r.sumpFt, 2)} ft</td>
        <td class="num">${esc(r.fcDepl)}</td>
        <td class="num${r.highlightSump ? " m3d-col-alert" : ""}">${sumpTxt}</td>
        <td class="num micro-note">${esc(recSummary)}</td>
      </tr>`;
    })
    .join("");

  const b30 = sens.biodegradation_half_life?.t_half_30d || {};
  const b90 = sens.biodegradation_half_life?.t_half_90d || {};
  const bioRows = [
    {
      label: `t½ = ${fmtNum(b30.half_life_days ?? 30, 0)} d (Fast aerobic; core ${fmtNum(b30.core_half_life_days ?? 60, 0)} d)`,
      s0b: b30.S0?.budget,
      s0d: b30.S0?.day365,
      s1b: b30.S1?.budget,
      s2b: b30.S2?.budget,
      nominal: false,
    },
    {
      label: `t½ = ${fmtNum(bioNom.half_life_days ?? 60, 0)} d (Nominal; core ${fmtNum(bioNom.o2_depleted_core_half_life_days ?? 120, 0)} d)`,
      s0b: s0.steady_dewater_budget,
      s0d: s0.day365_snapshot,
      s1b: s1.steady_dewater_budget,
      s2b: s2.steady_dewater_budget,
      nominal: true,
    },
    {
      label: `t½ = ${fmtNum(b90.half_life_days ?? 90, 0)} d (Slow O₂-limited; core ${fmtNum(b90.core_half_life_days ?? 180, 0)} d)`,
      s0b: b90.S0?.budget,
      s0d: b90.S0?.day365,
      s1b: b90.S1?.budget,
      s2b: b90.S2?.budget,
      nominal: false,
    },
  ];

  const bioRowsHtml = bioRows
    .map((r) => {
      return `<tr${r.nominal ? ' class="m3d-row-nominal"' : ""}>
        <td><strong>${esc(r.label)}</strong></td>
        <td class="num">${fmtPct(r.s0b?.biodegradation_pct, 1)}</td>
        <td class="num">${fmtFixed(r.s0d?.area_gt5_ha, 1)} ha (${fmtInt(r.s0d?.reach_5ppb_m)} m)</td>
        <td class="num"><strong>${fmtFixed(r.s1b?.sump_raw_ppb, 1)} ppb</strong> (${fmtFixed(r.s1b?.sump_x_epa_mcl, 0)}×)</td>
        <td class="num"><strong>${fmtFixed(r.s2b?.sump_raw_ppb, 1)} ppb</strong> (${fmtFixed(r.s2b?.sump_x_epa_mcl, 0)}×)</td>
        <td class="num">${fmtFixed(r.s0b?.wsk_well_ppb, 2)} / ${fmtFixed(r.s2b?.wsk_well_ppb, 2)} ppb*</td>
      </tr>`;
    })
    .join("");

  const gridStr = Array.isArray(gp.flow_grid_shape) ? gp.flow_grid_shape.join("×") : "6×490×355";
  const nPartM = Number.isFinite(Number(gp.n_particles))
    ? `${(Number(gp.n_particles) / 1e6).toFixed(1)}M`
    : "2.0M";

  return `
    <header class="m3d-study-header">
      <div class="m3d-study-head-top">
        <div>
          <p class="briefing-kicker">${esc(study.kicker)}</p>
          <h2 class="briefing-h1 m3d-h1">${esc(data.title || "Downtown Jackson Benzene Plume & Active Construction Dewatering")}</h2>
          <p class="briefing-lead">
            Exact 3D GPU finite-volume groundwater flow solves (${fmtMassBalancePct(f1.mass_balance_pct)} mass balance) coupled to ${esc(nPartM)}-particle 25 m benzene transport stress-testing construction dewatering (0 / 150 / 400 GPM, 50 S. Millward, and 750 GPM cumulative) across downtown Jackson.
          </p>
        </div>
        <div class="m3d-head-actions">
          <button type="button" class="btn-action" data-m3d-explore-sim="${esc(study.scenarioId)}">
            Explore in Screening Lab (${esc(study.scenarioLabel)})
          </button>
        </div>
      </div>

      <div class="briefing-meta-row num">
        <span>Flow grid: <strong>${esc(gridStr)}</strong> · Transport: <strong>${fmtNum(gp.conc_cell_m, 0)} m</strong> (${esc(nPartM)} particles)</span>
        <span>10 FV solves + transport: <strong>${fmtFixed(rt.total_wall_s, 1)} s</strong> on ${esc(data.gpu_device || "Blackwell GPU")}</span>
        <span>Calibrated smear peak: <strong>${fmtInt(smear.calibrated_l1_peak_ppb)} ppb</strong> (${fmtInt(smear.peak_multiple_mcl)}× EPA 5 ppb MCL)</span>
        ${data.generated_at ? `<span>Run ${esc(fmtDateShort(data.generated_at))}</span>` : ""}
      </div>
    </header>

    <div class="m3d-kpi-strip num" role="list" aria-label="Jackson benzene key findings">
      <div class="m3d-kpi-card is-terracotta" role="listitem">
        <span class="m3d-kpi-kicker">Raw Sump Benzene (150 / 400 GPM)</span>
        <span class="m3d-kpi-val">${fmtFixed(s1.steady_dewater_budget?.sump_raw_ppb, 0)} / ${fmtFixed(s2.steady_dewater_budget?.sump_raw_ppb, 0)} ppb</span>
        <span class="m3d-kpi-sub">${fmtFixed(s1.steady_dewater_budget?.sump_x_epa_mcl, 0)}× / ${fmtFixed(s2.steady_dewater_budget?.sump_x_epa_mcl, 0)}× EPA 5 ppb MCL without GAC!</span>
      </div>
      <div class="m3d-kpi-card is-accent" role="listitem">
        <span class="m3d-kpi-kicker">Flat Creek Stream Depletion</span>
        <span class="m3d-kpi-val">${fmtPct(f1.hydraulics?.flat_creek_depletion_pct_of_pump, 1)} of pumping</span>
        <span class="m3d-kpi-sub">60.3 GPM (S1) · 160.7 GPM (S2) · 273.3 GPM (750 cum.)</span>
      </div>
      <div class="m3d-kpi-card is-moss" role="listitem">
        <span class="m3d-kpi-kicker">3D FV Flow Mass Balance</span>
        <span class="m3d-kpi-val">${fmtMassBalancePct(f1.mass_balance_pct)}</span>
        <span class="m3d-kpi-sub">Pit / 1 m sump drawdown: ${fmtFixed(f2.hydraulics?.peaceman_pit_drawdown_l1_ft, 2)} / ${fmtFixed(f2.hydraulics?.peaceman_sump_1m_drawdown_l1_ft, 2)} ft (400 GPM)</span>
      </div>
      <div class="m3d-kpi-card is-moss" role="listitem">
        <span class="m3d-kpi-kicker">Elk Refuge &amp; Town Square</span>
        <span class="m3d-kpi-val">0.0 ppb across all scenarios</span>
        <span class="m3d-kpi-sub">Biodegradation removes ${fmtPct(s0.steady_dewater_budget?.biodegradation_pct, 1)} (ambient) to ${fmtPct(s2.steady_dewater_budget?.biodegradation_pct, 1)} (S2)</span>
      </div>
    </div>

    <div class="m3d-caveat-banner">
      <strong>Important Screening Caveat (Continuous Unmitigated Source vs. Real Municipal Tap Water):</strong>
      This model simulates a continuous, unmitigated <strong>${fmtInt(smear.calibrated_l1_peak_ppb)} ppb LNAPL smear zone</strong> (${fmtFixed(smear.calibrated_dissolution_g_day, 0)} g/day) to quantify worst-case dewatering capture, Flat Creek depletion, and why raw sump water (${fmtFixed(s1.steady_dewater_budget?.sump_raw_ppb, 0)}–${fmtFixed(s2.steady_dewater_budget?.sump_raw_ppb, 0)} ppb) requires granular activated carbon (GAC) treatment before storm-drain/creek discharge. Modeled West Snow King well values (<code>WSK*</code>) reflect this continuous unmitigated screening source; <strong>real Town of Jackson municipal tap water (PWSID WY5600213) tests non-detect (ND) for benzene</strong> under EPA/WDEQ compliance monitoring.
    </div>

    <div class="m3d-hero-grid">
      <div class="m3d-hero-media">
        ${renderMediaCardShell(study, "mp4")}
      </div>

      <div class="m3d-hero-cards">
        <section class="card-flat m3d-card">
          <h3 class="m3d-card-title">Pumping, Drawdown &amp; Raw Sump Benzene (5 Scenarios)</h3>
          <p class="micro-note" style="margin:0 0 8px 0;">
            Every scenario preserves municipal pumping (West Snow King −538 GPM, Elk Refuge −2,344 GPM). Peaceman sub-cell pit &amp; 1 m sump drawdowns reflect high-transmissivity gravel alluvium (T ≈ ${fmtInt(f1.hydraulics?.local_T_l1_m2d)} m²/d).
          </p>
          <div class="deploy-table-wrap">
            <table class="compact-table deploy-table m3d-table">
              <thead>
                <tr>
                  <th>Scenario</th>
                  <th>FV Mass Bal.</th>
                  <th>Pit / Sump Drawdown</th>
                  <th>Flat Creek Depletion</th>
                  <th>Raw Sump Benzene (no GAC)</th>
                  <th>Day-365 Receptors (ppb)</th>
                </tr>
              </thead>
              <tbody>${pumpRowsHtml}</tbody>
            </table>
          </div>
          <p class="micro-note" style="margin:8px 0 0 0;">
            *<code>WSK</code> = West Snow King well under unmitigated continuous smear screening source (real Town tap is ND). Dewatering stops at Day 365; by Day 730 recovery, ambient plume rebounds to baseline without permanent source removal.
          </p>
        </section>

        <section class="card-flat m3d-card">
          <h3 class="m3d-card-title">Biodegradation Half-Life Sensitivity (t½ = 30 / 60 / 90 d)</h3>
          <p class="micro-note" style="margin:0 0 8px 0;">
            O₂-depleted smear core (&gt;${fmtInt(bioNom.o2_depleted_core_threshold_ppb ?? 200)} ppb) decays at 2× the aerobic fringe half-life. Raw sump concentrations stay 51×–87× EPA MCL across the full 3× biodegradation range, confirming GAC treatment is required regardless of decay kinetics.
          </p>
          <div class="deploy-table-wrap">
            <table class="compact-table deploy-table m3d-table">
              <thead>
                <tr>
                  <th>Decay Regime</th>
                  <th>S0 Biodeg. %</th>
                  <th>S0 Plume &gt;5 ppb (Reach)</th>
                  <th>S1 150 GPM Sump</th>
                  <th>S2 400 GPM Sump</th>
                  <th>WSK* S0 / S2</th>
                </tr>
              </thead>
              <tbody>${bioRowsHtml}</tbody>
            </table>
          </div>
        </section>
      </div>
    </div>

    <details class="m3d-details">
      <summary>Sources, Hydraulic Parameters &amp; Screening Caveats</summary>
      <div class="m3d-details-body">
        <ul class="briefing-list deploy-compact-list">
          <li><strong>Source &amp; retardation:</strong> ${esc(smear.label || "Mogul / Teton Texaco LNAPL smear (417 N Glenwood to 235 N Cache)")}; retardation R = ${fmtNum(gp.retardation_R?.zones_1_2_3_7_8, 1)} in coarse gravel alluvium, ${fmtNum(gp.retardation_R?.zones_4_5_6_9, 1)} in finer zones; ${fmtInt(gp.spinup_days)} d spin-up + ${fmtInt(gp.dewatering_days)} d dewatering + ${fmtInt(gp.recovery_days)} d recovery at Δt = ${fmtNum(gp.dt_days, 0)} d.</li>
          <li><strong>Hydraulic capture physics:</strong> Because downtown Jackson alluvial gravels have high transmissivity (~2,300 m²/d), 150–400 GPM dewatering creates modest drawdowns (0.4–1.0 ft pit; 0.95–1.92 ft at 1 m sump) and draws 40.2% of pumped water from Flat Creek baseflow depletion while capturing 9.2%–15.4% of dissolved benzene mass.</li>
          <li><strong>Primary Sources:</strong> WDEQ Contaminated Sites &amp; LUST records (Mogul / Teton Texaco 417 N Glenwood &amp; 235 N Cache, 50 S. Millward St., 175 N. Jackson St.); WYPDES construction dewatering permit requirements; Town of Jackson PWS WY5600213 water quality reports; USGS SIR 2009–5160 &amp; WSEO well logs.</li>
        </ul>
      </div>
    </details>
  `;
}

export function createModels3DView(
  rootEl,
  {
    loadGpuFishCreek,
    loadGpuSouthPark,
    loadGpuJacksonBenzene,
    onExploreSimulation = null,
    onStudyChange = null,
  } = {}
) {
  const loaders = {
    "fish-creek": loadGpuFishCreek,
    "south-park": loadGpuSouthPark,
    "jackson-benzene": loadGpuJacksonBenzene,
  };

  const state = {
    isActive: false,
    activeStudyId: "fish-creek",
    activeFormatByStudy: {
      "fish-creek": "mp4",
      "south-park": "mp4",
      "jackson-benzene": "mp4",
    },
    dataCache: {},
    renderToken: 0,
    shellRendered: false,
  };

  let els = {};

  function pauseAllVideos() {
    if (!rootEl) return;
    rootEl.querySelectorAll("video").forEach((v) => {
      try {
        v.pause();
      } catch {
        // ignore
      }
    });
  }

  function renderShell() {
    if (state.shellRendered || !rootEl) return;
    rootEl.innerHTML = `
      <div class="m3d-page">
        <nav class="m3d-study-bar" aria-label="3D GPU calibrated groundwater studies">
          <div class="segmented m3d-study-tabs" role="tablist" aria-label="Select 3D GPU study">
            ${STUDIES.map(
              (s) =>
                `<button type="button" class="segmented-btn${s.id === state.activeStudyId ? " is-active" : ""}" role="tab" aria-selected="${s.id === state.activeStudyId}" data-m3d-study="${esc(s.id)}">${esc(s.tabLabel)}</button>`
            ).join("")}
          </div>
          <span class="micro-note m3d-study-note">Calibrated 3D PyTorch GPU models · lazy-loaded on demand</span>
        </nav>
        <div id="m3d-study-content" class="m3d-study-content"></div>
      </div>
    `;
    els = {
      studyTabs: Array.from(rootEl.querySelectorAll("[data-m3d-study]")),
      content: rootEl.querySelector("#m3d-study-content"),
    };

    els.studyTabs.forEach((btn) => {
      btn.addEventListener("click", () => {
        const sid = normalizeModelStudyId(btn.getAttribute("data-m3d-study"));
        selectStudy(sid, { notifyParent: true });
      });
    });

    state.shellRendered = true;
  }

  function syncStudyTabs() {
    if (!els.studyTabs) return;
    for (const btn of els.studyTabs) {
      const on = btn.getAttribute("data-m3d-study") === state.activeStudyId;
      btn.classList.toggle("is-active", on);
      btn.setAttribute("aria-selected", String(on));
    }
  }

  function hydrateDownloadSizes(container, token) {
    const slots = Array.from(container.querySelectorAll("[data-m3d-size-slot]"));
    for (const slot of slots) {
      const url = slot.getAttribute("data-m3d-size-slot");
      if (!url) continue;
      fetchMediaSizeBytes(url).then((bytes) => {
        if (token !== state.renderToken) return;
        const txt = fmtFileSize(bytes);
        if (txt) slot.textContent = `(${txt})`;
      });
    }
  }

  function mountMediaPlayer(container, study, token) {
    const stage = container.querySelector("#m3d-media-stage");
    const metaEl = container.querySelector("#m3d-media-meta");
    const formatBtns = Array.from(container.querySelectorAll("[data-m3d-format]"));
    if (!stage) return;

    function renderActiveMedia() {
      const fmtKey = state.activeFormatByStudy[study.id] || "mp4";
      const spec = study.media[fmtKey] || study.media.mp4;
      const mediaUrl = appUrl(spec.rel);
      const posterUrl = appUrl(study.media.poster2026.rel);

      for (const b of formatBtns) {
        const on = b.getAttribute("data-m3d-format") === fmtKey;
        b.classList.toggle("is-active", on);
        b.setAttribute("aria-selected", String(on));
      }

      if (metaEl) metaEl.textContent = spec.res;
      fetchMediaSizeBytes(mediaUrl).then((bytes) => {
        if (token !== state.renderToken) return;
        if ((state.activeFormatByStudy[study.id] || "mp4") !== fmtKey) return;
        const sz = fmtFileSize(bytes);
        if (metaEl) metaEl.textContent = sz ? `${spec.res} · ${sz}` : spec.res;
      });

      if (fmtKey === "mp4") {
        stage.innerHTML = `
          <video
            class="pfas-media-el"
            controls
            autoplay
            loop
            muted
            playsinline
            preload="metadata"
            poster="${esc(posterUrl)}"
          >
            <source src="${esc(mediaUrl)}" type="video/mp4">
          </video>
          <div class="pfas-media-fallback is-hidden">
            <p class="briefing-p" style="margin-bottom:6px;"><strong>MP4 preview is unavailable.</strong></p>
            <p class="micro-note">Expected asset at <span class="mono">${esc(mediaUrl)}</span>.</p>
          </div>
        `;
        const vid = stage.querySelector("video");
        const fb = stage.querySelector(".pfas-media-fallback");
        const srcEl = vid?.querySelector("source");
        const onErr = () => {
          vid?.classList.add("is-hidden");
          fb?.classList.remove("is-hidden");
        };
        vid?.addEventListener("error", onErr);
        srcEl?.addEventListener("error", onErr);
      } else {
        stage.innerHTML = `
          <img
            class="pfas-media-el"
            src="${esc(mediaUrl)}"
            alt="${esc(`${study.shortLabel} — ${spec.label}`)}"
            loading="lazy"
          >
          <div class="pfas-media-fallback is-hidden">
            <p class="briefing-p" style="margin-bottom:6px;"><strong>${esc(spec.label)} is unavailable.</strong></p>
            <p class="micro-note">Expected asset at <span class="mono">${esc(mediaUrl)}</span>.</p>
          </div>
        `;
        const img = stage.querySelector("img");
        const fb = stage.querySelector(".pfas-media-fallback");
        img?.addEventListener("error", () => {
          img.classList.add("is-hidden");
          fb?.classList.remove("is-hidden");
        });
      }
    }

    formatBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        const nextFmt = btn.getAttribute("data-m3d-format") || "mp4";
        state.activeFormatByStudy[study.id] = nextFmt;
        renderActiveMedia();
      });
    });

    renderActiveMedia();
  }

  async function renderStudy(studyId) {
    renderShell();
    syncStudyTabs();
    const study = STUDY_BY_ID[studyId] || STUDIES[0];
    const token = ++state.renderToken;
    pauseAllVideos();

    if (!els.content) return;

    let data = state.dataCache[study.id];
    if (!data) {
      els.content.innerHTML = `<p class="micro-note">Loading calibrated 3D GPU telemetry for ${esc(study.shortLabel)}…</p>`;
      const loader = loaders[study.id];
      if (typeof loader !== "function") {
        els.content.innerHTML = `<div class="empty-state"><p>No loader configured for ${esc(study.shortLabel)}.</p></div>`;
        return;
      }
      try {
        data = await loader();
        state.dataCache[study.id] = data;
      } catch (err) {
        if (token !== state.renderToken) return;
        els.content.innerHTML = `<div class="empty-state"><p>Unable to load ${esc(study.dataPath)} (${esc(err.message)}).</p></div>`;
        return;
      }
    }

    if (token !== state.renderToken) return;

    if (study.id === "fish-creek") {
      els.content.innerHTML = renderFishCreekBody(data, study);
    } else if (study.id === "south-park") {
      els.content.innerHTML = renderSouthParkBody(data, study);
    } else {
      els.content.innerHTML = renderJacksonBenzeneBody(data, study);
    }

    mountMediaPlayer(els.content, study, token);
    hydrateDownloadSizes(els.content, token);

    els.content.querySelectorAll("[data-m3d-explore-sim]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const sid = btn.getAttribute("data-m3d-explore-sim");
        if (!sid) return;
        if (typeof onExploreSimulation === "function") {
          onExploreSimulation(sid);
        } else {
          window.location.hash = `#simulations/${encodeURIComponent(sid)}`;
        }
      });
    });
  }

  function selectStudy(studyId, { notifyParent = false } = {}) {
    const nextId = normalizeModelStudyId(studyId);
    state.activeStudyId = nextId;
    if (notifyParent && typeof onStudyChange === "function") {
      onStudyChange(nextId);
    }
    if (state.isActive) {
      renderStudy(nextId);
    } else if (state.shellRendered) {
      syncStudyTabs();
    }
  }

  function setActive(visible) {
    state.isActive = Boolean(visible);
    if (!state.isActive) {
      pauseAllVideos();
      return;
    }
    renderStudy(state.activeStudyId);
  }

  function getActiveStudyId() {
    return state.activeStudyId;
  }

  function destroy() {
    state.isActive = false;
    pauseAllVideos();
    state.shellRendered = false;
  }

  return {
    setActive,
    selectStudy,
    getActiveStudyId,
    destroy,
  };
}
