// POWJH Watershed Briefing view renderer (Tufte muted editorial style)

import { esc, safeUrl, fmtDateShort } from "./shared.js";

function renderLink(url, label) {
  const href = safeUrl(url);
  if (!href) return esc(label || "");
  return `<a href="${esc(href)}" target="_blank" rel="noopener noreferrer">${esc(label || href)}</a>`;
}

function renderFocusAreaCard(area, idx) {
  const id = area.id || `area_${idx}`;
  const isFeatured = id === "wilson_fall_creek";
  const issues = Array.isArray(area.impairments_and_issues) ? area.impairments_and_issues : [];
  const metrics = Array.isArray(area.key_metrics) ? area.key_metrics : [];
  const actions = Array.isArray(area.active_plans_and_actions) ? area.active_plans_and_actions : [];
  const geolContext = area.geology_hydro_context || "";
  const hasImpairment = issues.some((txt) => /303\(d\)|impaired|mcl|exceed/i.test(String(txt)));

  const metricsHtml = metrics.length
    ? `<div class="watershed-metrics">
        ${metrics
          .map(
            (m) => `<div>
              <div class="wm-label">${esc(m.label || "")}</div>
              <div class="wm-value num">${esc(m.value || "—")}</div>
              ${m.source ? `<div class="micro-note">${esc(m.source)}</div>` : ""}
            </div>`
          )
          .join("")}
      </div>`
    : "";

  const issuesHtml = issues.length
    ? `<div style="margin-top:8px;">
        <div class="kv-key" style="margin-bottom:4px;text-transform:uppercase;letter-spacing:0.04em;font-weight:600;">Impairments &amp; Key Issues</div>
        <ul class="briefing-list">
          ${issues.map((item) => `<li>${esc(item)}</li>`).join("")}
        </ul>
      </div>`
    : "";

  const actionsHtml = actions.length
    ? `<div style="margin-top:10px;">
        <div class="kv-key" style="margin-bottom:4px;text-transform:uppercase;letter-spacing:0.04em;font-weight:600;">Active Plans &amp; Actions</div>
        <ul class="briefing-list">
          ${actions.map((item) => `<li>${esc(item)}</li>`).join("")}
        </ul>
      </div>`
    : "";

  const geolHtml = geolContext
    ? `<div style="margin-top:10px;">
        <div class="kv-key" style="margin-bottom:4px;text-transform:uppercase;letter-spacing:0.04em;font-weight:600;">Geology &amp; Hydrogeologic Context</div>
        <p class="briefing-p" style="margin-bottom:0;font-size:13.2px;">${esc(geolContext)}</p>
      </div>`
    : "";

  const ecoliNoteHtml =
    id === "flat_creek"
      ? `<p class="micro-note" style="margin:10px 0 0 0;">
          <strong>Related municipal event:</strong> See the interactive <a href="#ecoli">September 2026 Town of Jackson E. coli Boil Water Advisory explainer</a> (Elk Refuge wellfield &amp; EPA Ground Water Rule diagnostics).
        </p>`
      : "";

  return `
    <article class="watershed-card${isFeatured ? " is-featured" : ""}" data-focus-id="${esc(id)}">
      <div class="watershed-card-head">
        <div>
          <h3 class="watershed-card-title">${esc(area.name || id)}</h3>
          ${
            area.headline
              ? `<div class="watershed-card-status${hasImpairment ? " is-impaired" : ""}">${esc(area.headline)}</div>`
              : ""
          }
        </div>
        <button
          type="button"
          class="btn-action"
          data-fly-index="${idx}"
          aria-label="View ${esc(area.name || id)} on map"
        >View on Map</button>
      </div>
      ${metricsHtml}
      ${issuesHtml}
      ${actionsHtml}
      ${geolHtml}
      ${ecoliNoteHtml}
    </article>
  `;
}

function renderStudyCard(study) {
  const findings = Array.isArray(study.key_findings) ? study.key_findings : [];
  const titleHtml = study.url ? renderLink(study.url, study.title || "Primary study") : esc(study.title || "");
  return `
    <article class="study-card">
      <div class="study-head">
        <h3 class="study-title">${titleHtml}</h3>
        ${study.date ? `<span class="study-meta num">${esc(study.date)}</span>` : ""}
      </div>
      ${
        study.sample_size
          ? `<p class="micro-note num" style="margin:4px 0 8px 0;"><strong>Scope / Sample size:</strong> ${esc(study.sample_size)}</p>`
          : ""
      }
      ${
        findings.length
          ? `<ul class="briefing-list" style="font-size:13px;">
              ${findings.map((f) => `<li>${esc(f)}</li>`).join("")}
            </ul>`
          : ""
      }
      ${
        study.limits
          ? `<p class="study-limits"><strong>Methodological limits:</strong> ${esc(study.limits)}</p>`
          : ""
      }
    </article>
  `;
}

export function renderBriefing(containerEl, data, { onViewOnMap } = {}) {
  if (!containerEl) return;
  if (!data || typeof data !== "object") {
    containerEl.innerHTML = `<p class="briefing-p">Briefing dataset is unavailable.</p>`;
    return;
  }

  const org = data.organization || {};
  const pillars = Array.isArray(org.pillars) ? org.pillars : [];
  const leadership = Array.isArray(org.leadership) ? org.leadership : [];
  const priorities = Array.isArray(org.current_priorities) ? org.current_priorities : [];
  const events = Array.isArray(org.events_and_campaigns) ? org.events_and_campaigns : [];
  const partners = Array.isArray(org.partners) ? org.partners : [];
  const questions = Array.isArray(org.event_questions)
    ? org.event_questions
    : Array.isArray(data.event_questions)
    ? data.event_questions
    : [];
  const focusAreas = Array.isArray(data.focus_areas) ? data.focus_areas : [];
  const studies = Array.isArray(data.tcd_studies)
    ? data.tcd_studies
    : Array.isArray(data.studies)
    ? data.studies
    : [];
  const sources = Array.isArray(data.sources) ? data.sources : [];

  const orgWebsite = safeUrl(org.website);
  const generatedLabel = data.generated_at ? fmtDateShort(data.generated_at) : "";

  const html = `
    <header class="briefing-header">
      <p class="briefing-kicker">Watershed &amp; Groundwater Briefing</p>
      <h1 class="briefing-h1">${esc(org.name || "Protect Our Water Jackson Hole (POWJH)")}</h1>
      ${org.summary ? `<p class="briefing-lead">${esc(org.summary)}</p>` : ""}
      <div class="briefing-meta-row num">
        ${orgWebsite ? `<span>Website: ${renderLink(orgWebsite, orgWebsite.replace(/^https?:\/\//, ""))}</span>` : ""}
        ${focusAreas.length ? `<span>${focusAreas.length} sub-watershed focus areas</span>` : ""}
        ${studies.length ? `<span>${studies.length} primary TCD &amp; USGS studies</span>` : ""}
        ${generatedLabel ? `<span>Compiled ${esc(generatedLabel)}</span>` : ""}
      </div>
    </header>

    ${
      pillars.length
        ? `<section class="briefing-section">
            <h2 class="briefing-h2">Program Pillars</h2>
            <div class="pillars-grid">
              ${pillars
                .map(
                  (p) => `<div class="card-flat">
                    <h3>${esc(p.title || "")}</h3>
                    <p>${esc(p.summary || p.detail || "")}</p>
                  </div>`
                )
                .join("")}
            </div>
          </section>`
        : ""
    }

    ${
      priorities.length
        ? `<section class="briefing-section">
            <h2 class="briefing-h2">Current Priorities</h2>
            <ul class="briefing-list">
              ${priorities
                .map(
                  (item) => `<li><strong>${esc(item.title || item.name || "")}:</strong> ${esc(
                    item.detail || item.summary || ""
                  )}</li>`
                )
                .join("")}
            </ul>
          </section>`
        : ""
    }

    ${
      focusAreas.length
        ? `<section class="briefing-section">
            <h2 class="briefing-h2">Sub-Watershed Focus Areas</h2>
            <div class="watershed-stack">
              ${focusAreas.map((area, idx) => renderFocusAreaCard(area, idx)).join("")}
            </div>
          </section>`
        : ""
    }

    ${
      questions.length
        ? `<section class="briefing-section">
            <h2 class="briefing-h2">Questions to Ask at the Event</h2>
            <ol class="questions-list">
              ${questions
                .map(
                  (q, idx) => `<li class="question-item">
                    ${
                      q.topic
                        ? `<div class="kv-key" style="text-transform:uppercase;letter-spacing:0.04em;margin-bottom:2px;">${idx + 1}. ${esc(q.topic)}</div>`
                        : ""
                    }
                    <p class="question-text">${esc(typeof q === "string" ? q : q.question || "")}</p>
                    ${q.why_it_matters ? `<p class="question-why">${esc(q.why_it_matters)}</p>` : ""}
                  </li>`
                )
                .join("")}
            </ol>
          </section>`
        : ""
    }

    ${
      events.length
        ? `<section class="briefing-section">
            <h2 class="briefing-h2">Events &amp; Campaigns</h2>
            <ul class="briefing-list">
              ${events
                .map((ev) => {
                  const title = ev.url ? renderLink(ev.url, ev.name || ev.title || "") : esc(ev.name || ev.title || "");
                  return `<li><strong>${title}:</strong> ${esc(ev.detail || ev.summary || "")}</li>`;
                })
                .join("")}
            </ul>
          </section>`
        : ""
    }

    ${
      studies.length
        ? `<section class="briefing-section">
            <h2 class="briefing-h2">Primary Scientific Studies (TCD, USGS &amp; Teton County)</h2>
            ${studies.map(renderStudyCard).join("")}
          </section>`
        : ""
    }

    ${
      leadership.length
        ? `<section class="briefing-section">
            <h2 class="briefing-h2">Leadership &amp; Staff</h2>
            <table class="compact-table">
              <thead>
                <tr>
                  <th style="width:28%;">Name</th>
                  <th>Role</th>
                </tr>
              </thead>
              <tbody>
                ${leadership
                  .map(
                    (person) => `<tr>
                      <td><strong>${esc(person.name || "")}</strong></td>
                      <td>${esc(person.role || "")}</td>
                    </tr>`
                  )
                  .join("")}
              </tbody>
            </table>
          </section>`
        : ""
    }

    ${
      partners.length
        ? `<section class="briefing-section">
            <h2 class="briefing-h2">Key Agency &amp; Community Partners</h2>
            <table class="compact-table">
              <thead>
                <tr>
                  <th style="width:30%;">Partner</th>
                  <th>Role in Watershed</th>
                </tr>
              </thead>
              <tbody>
                ${partners
                  .map(
                    (p) => `<tr>
                      <td><strong>${esc(p.name || "")}</strong></td>
                      <td>${esc(p.role || "")}</td>
                    </tr>`
                  )
                  .join("")}
              </tbody>
            </table>
          </section>`
        : ""
    }

    ${
      sources.length
        ? `<section class="briefing-section">
            <h2 class="briefing-h2">Primary Sources</h2>
            <ul class="sources-list">
              ${sources
                .map((s) => {
                  const label = s.title || s.url || "Source";
                  const meta = [s.publisher, s.date].filter(Boolean).join(" · ");
                  return `<li>${renderLink(s.url, label)}${
                    meta ? ` <span class="micro-note num">(${esc(meta)})</span>` : ""
                  }</li>`;
                })
                .join("")}
            </ul>
          </section>`
        : ""
    }
  `;

  containerEl.innerHTML = html;

  // Bind "View on Map" buttons
  containerEl.querySelectorAll("button[data-fly-index]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const idx = Number(btn.getAttribute("data-fly-index"));
      const area = focusAreas[idx];
      if (!area || typeof onViewOnMap !== "function") return;
      onViewOnMap({
        id: area.id,
        center: area.center,
        zoom: area.zoom,
        bbox: area.bbox,
      });
    });
  });
}
