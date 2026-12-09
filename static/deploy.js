// Interactive Static Hosting Architecture & Deployment Playbook (#deploy)
// Tufte-style high-signal documentation backed by live data/deploy_manifest.json

import { esc, fmtDateShort, fmtNum } from "./shared.js";

function fmtBytes(bytes) {
  const n = Number(bytes);
  if (!Number.isFinite(n) || n < 0) return "—";
  if (n < 1024) return `${Math.round(n)} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / (1024 * 1024)).toFixed(2)} MB`;
}

function fmtMiB(bytes) {
  const n = Number(bytes);
  if (!Number.isFinite(n) || n < 0) return "—";
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(0)} KiB`;
  return `${(n / (1024 * 1024)).toFixed(2)} MiB`;
}

function copyText(text, btn) {
  const finish = (ok) => {
    if (!btn) return;
    const prev = btn.dataset.origLabel || btn.textContent;
    btn.dataset.origLabel = prev;
    btn.textContent = ok ? "Copied" : "Copy failed";
    btn.classList.toggle("is-copied", ok);
    clearTimeout(btn._copyTimer);
    btn._copyTimer = setTimeout(() => {
      btn.textContent = prev;
      btn.classList.remove("is-copied");
    }, 1800);
  };

  if (navigator.clipboard && navigator.clipboard.writeText) {
    navigator.clipboard.writeText(text).then(() => finish(true)).catch(() => fallbackCopy(text, finish));
  } else {
    fallbackCopy(text, finish);
  }
}

function fallbackCopy(text, cb) {
  try {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.setAttribute("readonly", "");
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    const ok = document.execCommand("copy");
    document.body.removeChild(ta);
    cb(Boolean(ok));
  } catch {
    cb(false);
  }
}

function renderArchSvg(optionId, bucketName, region) {
  const host = `${bucketName}.${region}.cdn.digitaloceanspaces.com`;

  if (optionId === "option_a") {
    return `
      <svg class="deploy-svg" viewBox="0 0 780 276" role="img" aria-label="Option A request flow: Browser to Caddy proxy to DigitalOcean Spaces CDN plus direct browser CORS to USGS">
        <defs>
          <marker id="dep-arr-river" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
            <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#2c5d7c"></path>
          </marker>
          <marker id="dep-arr-moss" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
            <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#4a6b53"></path>
          </marker>
          <marker id="dep-arr-muted" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
            <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#8b8e8b"></path>
          </marker>
        </defs>

        <!-- Browser -->
        <rect x="14" y="54" width="154" height="96" rx="3" fill="#ffffff" stroke="#1d2320" stroke-width="1.2"></rect>
        <text x="91" y="76" text-anchor="middle" font-size="11.5" font-weight="600" fill="#1d2320">Reader Browser</text>
        <text x="91" y="95" text-anchor="middle" font-size="10" fill="#5a625e">Leaflet + MVT canvas</text>
        <text x="91" y="110" text-anchor="middle" font-size="10" fill="#5a625e">Darcy plume engine</text>
        <text x="91" y="125" text-anchor="middle" font-size="10" fill="#5a625e">Three.js 3D (lazy)</text>
        <text x="91" y="140" text-anchor="middle" font-size="9.5" fill="#2c5d7c" font-weight="600">Zero build / native ESM</text>

        <!-- Caddy proxy -->
        <rect x="234" y="24" width="194" height="122" rx="3" fill="#ffffff" stroke="#2c5d7c" stroke-width="1.4"></rect>
        <text x="331" y="45" text-anchor="middle" font-size="11.5" font-weight="600" fill="#2c5d7c">Caddy Reverse Proxy</text>
        <text x="331" y="61" text-anchor="middle" font-size="9.5" fill="#5a625e">Caddyfile · 4-line route</text>
        <line x1="248" y1="71" x2="414" y2="71" stroke="#d8d5cd" stroke-width="1"></line>
        <text x="248" y="88" font-size="9.5" font-family="ui-monospace, monospace" fill="#1d2320">/water/* → Spaces</text>
        <text x="248" y="104" font-size="9.5" font-family="ui-monospace, monospace" fill="#5a625e">/api/* → existing backend</text>
        <text x="248" y="120" font-size="9.5" font-family="ui-monospace, monospace" fill="#5a625e">/* → existing site</text>
        <text x="331" y="138" text-anchor="middle" font-size="9.5" fill="#4a6b53" font-weight="600">0 new VPS services or deps</text>

        <!-- DigitalOcean Spaces -->
        <rect x="498" y="16" width="268" height="134" rx="3" fill="#ffffff" stroke="#2c5d7c" stroke-width="1.4"></rect>
        <text x="632" y="37" text-anchor="middle" font-size="11.5" font-weight="600" fill="#1d2320">DigitalOcean Spaces (${esc(region)})</text>
        <text x="632" y="53" text-anchor="middle" font-size="8" font-family="ui-monospace, monospace" fill="#2c5d7c">${esc(host)}</text>
        <line x1="512" y1="62" x2="752" y2="62" stroke="#d8d5cd" stroke-width="1"></line>
        <text x="514" y="79" font-size="9.8" fill="#1d2320">• /water/index.html, *.js, *.css</text>
        <text x="514" y="95" font-size="9.8" fill="#1d2320">• /water/data/*.json, VPL1 + 6× VPH2 plumes</text>
        <text x="514" y="111" font-size="9.8" fill="#1d2320">• /water/tiles/geology/{z}/{x}/{y}.pbf (gzip)</text>
        <text x="514" y="127" font-size="9.8" fill="#1d2320">• /water/media/*.mp4, *.gif (HTTP Range)</text>
        <text x="514" y="142" font-size="9.2" fill="#5a625e">Updated via single aws s3 / rclone sync</text>

        <!-- USGS Direct CORS -->
        <rect x="498" y="172" width="268" height="66" rx="3" fill="#ffffff" stroke="#4a6b53" stroke-width="1.3"></rect>
        <text x="632" y="193" text-anchor="middle" font-size="11" font-weight="600" fill="#4a6b53">USGS OGC Water Data API (Live)</text>
        <text x="632" y="209" text-anchor="middle" font-size="9" font-family="ui-monospace, monospace" fill="#5a625e">api.waterdata.usgs.gov/ogcapi/v0/...</text>
        <text x="632" y="226" text-anchor="middle" font-size="9.5" fill="#434a46">Access-Control-Allow-Origin: * · Snapshot fallback</text>

        <!-- Untouched main stack box -->
        <rect x="234" y="176" width="194" height="56" rx="3" fill="#f0eee7" stroke="#bbb6aa" stroke-width="1" stroke-dasharray="4 3"></rect>
        <text x="331" y="198" text-anchor="middle" font-size="10.5" font-weight="600" fill="#5a625e">Existing Site Stack</text>
        <text x="331" y="214" text-anchor="middle" font-size="9.5" fill="#5a625e">App server &amp; frontend</text>
        <text x="331" y="226" text-anchor="middle" font-size="9" fill="#5a625e">(completely untouched)</text>

        <!-- Arrows -->
        <line x1="168" y1="86" x2="230" y2="86" stroke="#2c5d7c" stroke-width="1.6" marker-end="url(#dep-arr-river)"></line>
        <text x="199" y="78" text-anchor="middle" font-size="9" fill="#2c5d7c">HTTPS</text>

        <line x1="428" y1="82" x2="494" y2="82" stroke="#2c5d7c" stroke-width="1.6" marker-end="url(#dep-arr-river)"></line>
        <text x="461" y="74" text-anchor="middle" font-size="9" fill="#2c5d7c">proxy</text>

        <line x1="331" y1="146" x2="331" y2="173" stroke="#8b8e8b" stroke-width="1.1" stroke-dasharray="3 3" marker-end="url(#dep-arr-muted)"></line>

        <!-- Browser direct CORS to USGS (routed cleanly below untouched stack) -->
        <path d="M 91 150 L 91 254 L 464 254 L 464 205 L 494 205" fill="none" stroke="#4a6b53" stroke-width="1.5" stroke-dasharray="5 3" marker-end="url(#dep-arr-moss)"></path>
        <rect x="218" y="244" width="128" height="17" rx="2" fill="#f7f6f2"></rect>
        <text x="282" y="256" text-anchor="middle" font-size="9.2" font-weight="600" fill="#4a6b53">Direct CORS fetch</text>
      </svg>
    `;
  }

  if (optionId === "option_b") {
    return `
      <svg class="deploy-svg" viewBox="0 0 780 236" role="img" aria-label="Option B request flow: Thin HTML shell inside host static directory fetching data and tiles from DigitalOcean Spaces">
        <defs>
          <marker id="dep-b-river" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
            <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#2c5d7c"></path>
          </marker>
          <marker id="dep-b-moss" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
            <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#4a6b53"></path>
          </marker>
        </defs>

        <rect x="14" y="68" width="154" height="86" rx="3" fill="#ffffff" stroke="#1d2320" stroke-width="1.2"></rect>
        <text x="91" y="92" text-anchor="middle" font-size="11.5" font-weight="600" fill="#1d2320">Reader Browser</text>
        <text x="91" y="110" text-anchor="middle" font-size="9.8" fill="#5a625e">Loads HTML/JS from origin</text>
        <text x="91" y="125" text-anchor="middle" font-size="9.8" fill="#5a625e">Fetches JSON &amp; MVT</text>
        <text x="91" y="140" text-anchor="middle" font-size="9.8" fill="#5a625e">cross-origin from Spaces</text>

        <rect x="234" y="22" width="210" height="84" rx="3" fill="#ffffff" stroke="#2c5d7c" stroke-width="1.3"></rect>
        <text x="339" y="43" text-anchor="middle" font-size="11" font-weight="600" fill="#2c5d7c">Host Site static/ Directory</text>
        <text x="339" y="60" text-anchor="middle" font-size="9.2" font-family="ui-monospace, monospace" fill="#5a625e">static/water/index.html</text>
        <text x="339" y="76" text-anchor="middle" font-size="9.6" fill="#434a46">0 npm deps · plain ES modules</text>
        <text x="339" y="92" text-anchor="middle" font-size="9.2" fill="#9e6b24">Requires host site deploy to update UI</text>

        <rect x="498" y="22" width="268" height="106" rx="3" fill="#ffffff" stroke="#2c5d7c" stroke-width="1.3"></rect>
        <text x="632" y="43" text-anchor="middle" font-size="11" font-weight="600" fill="#1d2320">DigitalOcean Spaces (${esc(region)})</text>
        <text x="632" y="59" text-anchor="middle" font-size="8" font-family="ui-monospace, monospace" fill="#2c5d7c">${esc(host)}</text>
        <text x="514" y="80" font-size="9.6" fill="#1d2320">• data/*.json, *.geojson, flow_field.bin</text>
        <text x="514" y="96" font-size="9.6" fill="#1d2320">• tiles/geology/{z}/{x}/{y}.pbf (gzip)</text>
        <text x="514" y="114" font-size="9.2" fill="#9e6b24">Needs Spaces CORS for host origin</text>

        <rect x="498" y="152" width="268" height="64" rx="3" fill="#ffffff" stroke="#4a6b53" stroke-width="1.3"></rect>
        <text x="632" y="173" text-anchor="middle" font-size="11" font-weight="600" fill="#4a6b53">USGS OGC Water Data API (Live)</text>
        <text x="632" y="190" text-anchor="middle" font-size="9" font-family="ui-monospace, monospace" fill="#5a625e">api.waterdata.usgs.gov/ogcapi/v0/...</text>
        <text x="632" y="205" text-anchor="middle" font-size="9.4" fill="#434a46">Direct browser CORS + snapshot fallback</text>

        <path d="M 168 92 L 200 92 L 200 64 L 230 64" fill="none" stroke="#2c5d7c" stroke-width="1.5" marker-end="url(#dep-b-river)"></path>
        <text x="198" y="55" text-anchor="middle" font-size="8.8" fill="#2c5d7c">HTML/JS</text>

        <path d="M 168 118 L 468 118 L 468 84 L 494 84" fill="none" stroke="#2c5d7c" stroke-width="1.5" stroke-dasharray="4 3" marker-end="url(#dep-b-river)"></path>
        <text x="342" y="132" text-anchor="middle" font-size="9" fill="#2c5d7c">CORS fetch (DATA_BASE_URL → Spaces)</text>

        <path d="M 91 154 L 91 184 L 494 184" fill="none" stroke="#4a6b53" stroke-width="1.5" stroke-dasharray="5 3" marker-end="url(#dep-b-moss)"></path>
        <rect x="112" y="174" width="114" height="17" rx="2" fill="#f7f6f2"></rect>
        <text x="169" y="186" text-anchor="middle" font-size="9.2" font-weight="600" fill="#4a6b53">Direct CORS fetch</text>
      </svg>
    `;
  }

  return `
    <svg class="deploy-svg" viewBox="0 0 780 232" role="img" aria-label="Option C request flow: Python stdlib sidecar on 127.0.0.1:9330 behind Caddy">
      <defs>
        <marker id="dep-c-river" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
          <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#2c5d7c"></path>
        </marker>
        <marker id="dep-c-amber" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
          <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#9e6b24"></path>
        </marker>
      </defs>

      <rect x="14" y="64" width="150" height="84" rx="3" fill="#ffffff" stroke="#1d2320" stroke-width="1.2"></rect>
      <text x="89" y="88" text-anchor="middle" font-size="11.5" font-weight="600" fill="#1d2320">Reader Browser</text>
      <text x="89" y="106" text-anchor="middle" font-size="9.8" fill="#5a625e">Same static frontend</text>
      <text x="89" y="121" text-anchor="middle" font-size="9.8" fill="#5a625e">+ /api/cross-section</text>
      <text x="89" y="136" text-anchor="middle" font-size="9.8" fill="#5a625e">+ /api/usgs-live</text>

      <rect x="224" y="52" width="174" height="106" rx="3" fill="#ffffff" stroke="#2c5d7c" stroke-width="1.3"></rect>
      <text x="311" y="74" text-anchor="middle" font-size="11" font-weight="600" fill="#2c5d7c">Caddy Proxy</text>
      <text x="311" y="92" text-anchor="middle" font-size="9.2" font-family="ui-monospace, monospace" fill="#1d2320">/water/*</text>
      <text x="311" y="107" text-anchor="middle" font-size="9.2" font-family="ui-monospace, monospace" fill="#1d2320">→ 127.0.0.1:9330</text>
      <text x="311" y="128" text-anchor="middle" font-size="9.2" fill="#5a625e">TLS + sub-path forward</text>
      <text x="311" y="143" text-anchor="middle" font-size="9.2" fill="#5a625e">Main site untouched</text>

      <rect x="462" y="20" width="304" height="130" rx="3" fill="#ffffff" stroke="#9e6b24" stroke-width="1.4"></rect>
      <text x="614" y="42" text-anchor="middle" font-size="11.2" font-weight="600" fill="#9e6b24">Python 3.12 stdlib Sidecar (:9330)</text>
      <text x="614" y="58" text-anchor="middle" font-size="9.2" font-family="ui-monospace, monospace" fill="#5a625e">systemd: powjh-water-map.service (~50 MB RAM)</text>
      <line x1="478" y1="68" x2="750" y2="68" stroke="#d8d5cd" stroke-width="1"></line>
      <text x="480" y="86" font-size="9.6" fill="#1d2320">• Serves static/ + data/ (~42 MiB on VPS disk)</text>
      <text x="480" y="102" font-size="9.6" fill="#1d2320">• Streams tiles from geology.mbtiles directly</text>
      <text x="480" y="118" font-size="9.6" fill="#1d2320">• Live /api/cross-section slicer (hydro_grid.bin)</text>
      <text x="480" y="134" font-size="9.6" fill="#1d2320">• Server-side 15-min TTL /api/usgs-live cache</text>

      <rect x="462" y="168" width="304" height="46" rx="3" fill="#f0eee7" stroke="#bbb6aa" stroke-width="1"></rect>
      <text x="614" y="188" text-anchor="middle" font-size="10" font-weight="600" fill="#434a46">When to pick Option C</text>
      <text x="614" y="204" text-anchor="middle" font-size="9.4" fill="#5a625e">Only if arbitrary freehand cross-sections must run server-side</text>

      <line x1="164" y1="106" x2="220" y2="106" stroke="#2c5d7c" stroke-width="1.6" marker-end="url(#dep-c-river)"></line>
      <line x1="398" y1="96" x2="458" y2="96" stroke="#9e6b24" stroke-width="1.6" marker-end="url(#dep-c-amber)"></line>
    </svg>
  `;
}

const ARCH_OPTIONS = [
  {
    id: "option_a",
    badge: "Recommended",
    title: "Option A — 100% From Spaces + 4-Line Caddy Proxy",
    subtitle: "Zero VPS processes, zero Python, zero Docker, zero SvelteKit rebuilds.",
    vpsDeps: "0 new processes (4 lines in Caddyfile)",
    updateFlow: "One aws s3 sync / rclone sync command",
    bullets: [
      "HTML, ES modules, vendored Leaflet/Three.js, JSON/GeoJSON, flow_field.bin, story MP4/GIF, and all 3,843 pre-gzipped .pbf geology tiles live in a single DigitalOcean Spaces / S3 prefix (/water/).",
      "A reverse proxy maps https://example.com/water/* straight to the Spaces CDN so everything stays same-origin (no CORS config needed on Spaces).",
      "Live USGS stream gauges fetch api.waterdata.usgs.gov directly from the browser via CORS and fall back cleanly to data/usgs_live_snapshot.json if offline.",
      "Updating data or UI never touches or rebuilds any existing site backend or frontend.",
    ],
  },
  {
    id: "option_b",
    badge: "Zero Services · Coupled Deploys",
    title: "Option B — Thin HTML Shell on Host + Data on Spaces",
    subtitle: "Serve index.html + JS/CSS from your host static directory; load heavy data & tiles from Spaces.",
    vpsDeps: "0 npm deps, 0 new processes",
    updateFlow: "Host site deploy for UI + Spaces sync for data/tiles",
    bullets: [
      "Keeps zero background services on the VPS, with the small app shell versioned directly inside your main site repository.",
      "Heavy datasets (data/*) and 3,843 .pbf tiles stay off the VPS and stream from Spaces CDN.",
      "Requires enabling a Spaces CORS rule for your site origin and configuring an external data base URL when splitting origins.",
      "UI edits require redeploying your host site, whereas Option A updates independently in seconds.",
    ],
  },
  {
    id: "option_c",
    badge: "Optional Dynamic Sidecar",
    title: "Option C — Python Stdlib Sidecar (127.0.0.1:9330) behind Caddy",
    subtitle: "Only needed if you want arbitrary freehand custom cross-sections (/api/cross-section) server-side.",
    vpsDeps: "1 systemd unit (Python 3.12 stdlib, ~50 MB RAM)",
    updateFlow: "rsync ~42 MiB to /srv/apps/water-map/ + reload",
    bullets: [
      "Runs server.py on loopback port 127.0.0.1:9330 with --base-path /water (zero pip packages or venv).",
      "Serves geology.mbtiles directly from SQLite and keeps the 5.5 MiB hydro_grid.bin server-side for <10 ms custom transect slicing.",
      "Caches /api/usgs-live in memory with a 15-minute TTL.",
      "If 5 valley cross-section presets are enough (or if the 60-line binary slicer is later ported to JS), Option A eliminates this process completely.",
    ],
  },
];

function buildCommands(bucket, region, syncTool) {
  const safeBucket = (bucket || "your-spaces-bucket").trim().replace(/[^a-z0-9.-]/gi, "") || "your-spaces-bucket";
  const safeRegion = (region || "sfo3").trim().replace(/[^a-z0-9-]/gi, "") || "sfo3";
  const endpoint = `https://${safeRegion}.digitaloceanspaces.com`;
  const cdnHost = `${safeBucket}.${safeRegion}.cdn.digitaloceanspaces.com`;

  const step1 = `python3 scripts/export_static_bundle.py \\
  --out ./dist/spaces_dist \\
  --write-manifest data/deploy_manifest.json`;

  const step2Aws = `# 1) Upload HTML, JS, CSS, JSON/GeoJSON, flow_field.bin, and story media
aws s3 sync ./dist/spaces_dist/ \\
  s3://${safeBucket}/water/ \\
  --endpoint-url ${endpoint} \\
  --acl public-read \\
  --exclude "tiles/geology/*" \\
  --cache-control "public, max-age=3600" \\
  --delete

# 2) Keep index.html short-cached so updates appear quickly
aws s3 cp ./dist/spaces_dist/index.html \\
  s3://${safeBucket}/water/index.html \\
  --endpoint-url ${endpoint} \\
  --acl public-read \\
  --content-type "text/html; charset=utf-8" \\
  --cache-control "public, max-age=300, must-revalidate"

# 3) Upload all 3,843 pre-gzipped MVT geology tiles with required headers
aws s3 sync ./dist/spaces_dist/tiles/geology/ \\
  s3://${safeBucket}/water/tiles/geology/ \\
  --endpoint-url ${endpoint} \\
  --acl public-read \\
  --content-type "application/vnd.mapbox-vector-tile" \\
  --content-encoding "gzip" \\
  --cache-control "public, max-age=604800" \\
  --delete`;

  const step2Rclone = `# Assumes rclone remote "do-spaces" configured for DigitalOcean Spaces (${safeRegion})
# 1) Sync app shell, data, and media (excluding pre-gzipped tiles)
rclone sync ./dist/spaces_dist/ \\
  do-spaces:${safeBucket}/water/ \\
  --exclude "/tiles/geology/**" \\
  --s3-acl public-read \\
  --header-upload "Cache-Control: public, max-age=3600"

# 2) Sync index.html with short TTL
rclone copyto ./dist/spaces_dist/index.html \\
  do-spaces:${safeBucket}/water/index.html \\
  --s3-acl public-read \\
  --header-upload "Content-Type: text/html; charset=utf-8" \\
  --header-upload "Cache-Control: public, max-age=300, must-revalidate"

# 3) Sync all 3,843 pre-gzipped MVT .pbf tiles with Content-Encoding: gzip
rclone sync ./dist/spaces_dist/tiles/geology/ \\
  do-spaces:${safeBucket}/water/tiles/geology/ \\
  --s3-acl public-read \\
  --header-upload "Content-Type: application/vnd.mapbox-vector-tile" \\
  --header-upload "Content-Encoding: gzip" \\
  --header-upload "Cache-Control: public, max-age=604800"`;

  const step3Caddy = `# Caddy reverse-proxy config for /water/*
example.com {
\tredir /water /water/ 308
\thandle /water/* {
\t\t@water_root path /water/
\t\trewrite @water_root /water/index.html
\t\treverse_proxy https://${cdnHost} {
\t\t\theader_up Host {upstream_hostport}
\t\t}
\t}
}

# Validate & reload Caddy (zero downtime):
# sudo caddy validate --config /etc/caddy/Caddyfile && sudo systemctl reload caddy`;

  const step3Verify = `curl -sI https://example.com/water | head -n 5
curl -sI https://example.com/water/ | head -n 6
curl -sI -H 'Accept-Encoding: gzip' \\
  https://example.com/water/tiles/geology/12/787/1498.pbf | grep -iE '^(HTTP|content-type|content-encoding|cache-control)'`;

  return {
    safeBucket,
    safeRegion,
    cdnHost,
    step1,
    step2: syncTool === "rclone" ? step2Rclone : step2Aws,
    step3Caddy,
    step3Verify,
  };
}

function statusPillHtml(status, label) {
  const cls =
    status === "full"
      ? "deploy-pill is-full"
      : status === "direct_cors"
      ? "deploy-pill is-cors"
      : "deploy-pill is-fallback";
  return `<span class="${cls}">${esc(label || status)}</span>`;
}

function stageLabel(stage) {
  switch (stage) {
    case "initial_map":
      return "Initial #map load";
    case "on_demand_tab":
      return "On-demand tab";
    case "on_demand_layer":
      return "On-demand layer";
    case "on_demand_media":
      return "On-demand #pfas media";
    default:
      return stage || "—";
  }
}

export function renderDeployPage(containerEl, manifest) {
  if (!containerEl) return;

  const data = manifest && typeof manifest === "object" ? manifest : null;
  const totals = data?.totals || {};
  const categories = Array.isArray(data?.categories) ? data.categories : [];
  const features = Array.isArray(data?.feature_matrix) ? data.feature_matrix : [];
  const files = Array.isArray(data?.files) ? data.files : [];
  const excluded = Array.isArray(data?.excluded_server_artifacts) ? data.excluded_server_artifacts : [];
  const region = data?.spaces_region || "sfo3";
  const generatedLabel = data?.generated_at ? fmtDateShort(data.generated_at) : "";

  let activeArch = "option_a";
  let activeSyncTool = "aws";
  let bucketName = "your-spaces-bucket";

  const initialGzStr = totals.initial_map_load_gzip_bytes != null ? fmtMiB(totals.initial_map_load_gzip_bytes) : "~0.96 MiB";
  const totalRawStr = totals.raw_bytes != null ? fmtMiB(totals.raw_bytes) : "—";
  const tileCountStr = totals.tile_count != null ? fmtNum(totals.tile_count, 0) : "3,843";
  const tileBytesStr = totals.tile_bytes != null ? fmtMiB(totals.tile_bytes) : "—";
  const nonTileCountStr = totals.non_tile_files != null ? fmtNum(totals.non_tile_files, 0) : "—";

  const featureRowsHtml = features
    .map(
      (f) => `<tr>
        <td><strong>${esc(f.feature)}</strong></td>
        <td>${statusPillHtml(f.status, f.status_label)}</td>
        <td class="mono deploy-td-code">${esc(f.runtime_dependency)}</td>
        <td>${esc(f.explanation)}</td>
      </tr>`
    )
    .join("");

  const categoryRowsHtml = categories
    .map(
      (c) => `<tr>
        <td>
          <strong>${esc(c.label)}</strong>
          <div class="micro-note">${esc(c.notes)}</div>
        </td>
        <td class="num deploy-td-right">${fmtNum(c.file_count, 0)}</td>
        <td class="num deploy-td-right">${fmtMiB(c.raw_bytes)}</td>
        <td class="num deploy-td-right">${fmtMiB(c.gzip_bytes)}</td>
        <td class="mono deploy-td-code">${esc(c.content_encoding)}</td>
        <td class="mono deploy-td-code">${esc(c.cache_control)}</td>
      </tr>`
    )
    .join("");

  const fileRowsHtml = files
    .map(
      (f) => `<tr>
        <td class="mono deploy-td-code">${esc(f.path)}</td>
        <td>${esc(stageLabel(f.load_stage))}</td>
        <td class="num deploy-td-right">${fmtBytes(f.raw_bytes)}</td>
        <td class="num deploy-td-right">${fmtBytes(f.gzip_bytes)}</td>
        <td class="mono deploy-td-code">${esc(f.content_type)}</td>
      </tr>`
    )
    .join("");

  const excludedHtml = excluded.length
    ? `<div class="deploy-note-box">
        <div class="deploy-note-title">Excluded from S3 bundle (server / build-only artifacts)</div>
        <ul class="briefing-list deploy-compact-list">
          ${excluded
            .map(
              (ex) => `<li><span class="mono">${esc(ex.path)}</span> <span class="num">(${fmtMiB(ex.raw_bytes)})</span> — ${esc(ex.reason)}</li>`
            )
            .join("")}
        </ul>
      </div>`
    : "";

  containerEl.innerHTML = `
    <header class="briefing-header">
      <p class="briefing-kicker">Zero-Dependency Static Deployment · S3 / DigitalOcean Spaces</p>
      <h1 class="briefing-h1">Static CDN &amp; Object Storage Deployment Playbook</h1>
      <p class="briefing-lead">
        <strong>Yes — the entire site can live 100% statically in S3-compatible object storage (${esc(region)}).</strong>
        HTML, native ES modules, Leaflet/Three.js, JSON/GeoJSON datasets, the binary Darcy flow grid, story media, and all ${esc(tileCountStr)} pre-gzipped geology MVT tiles stream straight from object storage behind a 4-line reverse proxy.
        No Python server, no Docker container, no systemd unit, and zero frontend build steps are required.
      </p>
      <div class="briefing-meta-row num">
        <span>Target path: <strong class="mono">${esc(data?.target_url || "/water/")}</strong></span>
        <span>Spaces region: <strong class="mono">${esc(region)}</strong></span>
        ${generatedLabel ? `<span>Manifest built ${esc(generatedLabel)}</span>` : ""}
      </div>
    </header>

    <div class="kpi-strip deploy-kpi-strip num">
      <div class="kpi-card">
        <div class="kpi-label">Initial #map Load (gzip)</div>
        <div class="kpi-val">${esc(initialGzStr)}</div>
        <div class="kpi-sub">App shell + initial map JSON (+ visible tiles)</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Total Spaces Bucket</div>
        <div class="kpi-val">${esc(totalRawStr)}</div>
        <div class="kpi-sub">${esc(nonTileCountStr)} runtime files + ${esc(tileCountStr)} .pbf tiles</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Unpacked MVT Tiles</div>
        <div class="kpi-val">${esc(tileCountStr)}</div>
        <div class="kpi-sub">${esc(tileBytesStr)} total (z9–z15, pre-gzipped)</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">New VPS Dependencies</div>
        <div class="kpi-val">0</div>
        <div class="kpi-sub">4-line Caddy proxy · no Python or rebuild</div>
      </div>
    </div>

    <section class="briefing-section">
      <h2 class="briefing-h2">1. Architecture Options &amp; Request Flow</h2>
      <p class="briefing-p">
        Compare the three hosting topologies. Option A keeps your web server completely stateless for this feature and lets you publish map/data updates with one S3 sync command.
      </p>

      <div class="deploy-arch-tabs" role="tablist" aria-label="Deployment architecture options">
        ${ARCH_OPTIONS.map(
          (opt, idx) => `<button
            type="button"
            class="deploy-arch-tab${idx === 0 ? " is-active" : ""}"
            role="tab"
            aria-selected="${idx === 0 ? "true" : "false"}"
            data-arch-id="${esc(opt.id)}"
          >
            <span class="deploy-arch-badge">${esc(opt.badge)}</span>
            <span class="deploy-arch-title">${esc(opt.title)}</span>
          </button>`
        ).join("")}
      </div>

      <div id="deploy-arch-panel" class="deploy-arch-panel"></div>
    </section>

    <section class="briefing-section">
      <h2 class="briefing-h2">2. What Works 100% Statically on DigitalOcean Spaces</h2>
      <p class="briefing-p">
        Every interactive map layer, Darcy flow simulation, 3D viewer, editorial tab, and live USGS gauge works with zero backend.
        Live stream gauges use direct browser CORS against <span class="mono">api.waterdata.usgs.gov</span> (with automatic fallback to <span class="mono">data/usgs_live_snapshot.json</span>).
      </p>
      <div class="deploy-table-wrap">
        <table class="compact-table deploy-table">
          <thead>
            <tr>
              <th style="width:22%;">Feature</th>
              <th style="width:18%;">Static Support</th>
              <th style="width:24%;">Static Asset / Endpoint</th>
              <th>Behavior on Spaces</th>
            </tr>
          </thead>
          <tbody>
            ${featureRowsHtml || `<tr><td colspan="4" class="micro-note">Manifest data unavailable.</td></tr>`}
          </tbody>
        </table>
      </div>
    </section>

    <section class="briefing-section">
      <h2 class="briefing-h2">3. Bundle Breakdown &amp; Required Object Headers</h2>
      <p class="briefing-p">
        Measured directly from the exported static bundle (<span class="mono">${esc(data?.bundle_dir || "./dist/spaces_dist")}</span>).
        Unpacking <span class="mono">geology.mbtiles</span> into <span class="mono">tiles/geology/{z}/{x}/{y}.pbf</span> with XYZ row numbering means <span class="mono">vector_tiles.js</span> works unchanged — simply upload the <span class="mono">.pbf</span> files with <span class="mono">Content-Type: application/vnd.mapbox-vector-tile</span> and <span class="mono">Content-Encoding: gzip</span>.
      </p>

      <div class="deploy-table-wrap">
        <table class="compact-table deploy-table">
          <thead>
            <tr>
              <th>Asset Group</th>
              <th class="deploy-td-right">Files</th>
              <th class="deploy-td-right">Raw Size</th>
              <th class="deploy-td-right">Gzip Transfer</th>
              <th>Content-Encoding</th>
              <th>Cache-Control</th>
            </tr>
          </thead>
          <tbody>
            ${categoryRowsHtml}
          </tbody>
          <tfoot>
            <tr class="deploy-table-total">
              <td><strong>Total Static Spaces Bundle</strong></td>
              <td class="num deploy-td-right"><strong>${fmtNum(totals.files, 0)}</strong></td>
              <td class="num deploy-td-right"><strong>${esc(totalRawStr)}</strong></td>
              <td class="num deploy-td-right"><strong>${totals.gzip_transfer_bytes != null ? fmtMiB(totals.gzip_transfer_bytes) : "—"}</strong></td>
              <td colspan="2" class="micro-note">Initial #map load transfers only ${esc(initialGzStr)} gzipped (+ ~4–8 visible tiles)</td>
            </tr>
          </tfoot>
        </table>
      </div>

      <p class="micro-note" style="margin-top:8px;">
        <strong>Two-tier plume binary optimization (VPL1 + VPH2):</strong> The 2026 Today snapshot (<span class="mono">data/valley_plumes_2026_init.bin</span>, 452 KB raw) stays full-resolution <span class="mono">360&times;480</span> 8-bit across all 4 depth horizons, while the 6 lazy-loaded 1915–2036 history files (<span class="mono">data/plumes/hist_*.bin</span>) use the compact <span class="mono">VPH2</span> format (~3.7 MB raw / ~1.7 MB gzip total across all 6 species, down ~6&times; raw / ~10&times; gzip from 23.3 MB VPH1) with anchored 4-bit nibble-RLE so tablet JS memory stays well under 10 MB.
      </p>

      <p class="micro-note" style="margin-top:8px;">
        <strong>Object-count note:</strong> ${esc(tileCountStr)} tiny <span class="mono">.pbf</span> tiles (${esc(tileBytesStr)} total) sit well within DigitalOcean Spaces limits (millions of objects per bucket) and cost ~$0.00/mo on an existing $5 Spaces plan. If you ever prefer a single archive object instead of ${esc(tileCountStr)} files, the same tiles can be converted to a single <span class="mono">geology.pmtiles</span> file (~11.5 MiB) read via HTTP Range requests using the 12 KB <span class="mono">pmtiles</span> library.
      </p>

      ${excludedHtml}

      ${
        files.length
          ? `<details class="rail-details deploy-files-details">
              <summary>Inspect all ${files.length} non-tile runtime files &amp; load stages</summary>
              <div class="deploy-table-wrap" style="margin-top:8px;">
                <table class="compact-table deploy-table">
                  <thead>
                    <tr>
                      <th>Relative Path</th>
                      <th>Load Stage</th>
                      <th class="deploy-td-right">Raw</th>
                      <th class="deploy-td-right">Gzip</th>
                      <th>Content-Type</th>
                    </tr>
                  </thead>
                  <tbody>${fileRowsHtml}</tbody>
                </table>
              </div>
            </details>`
          : ""
      }
    </section>

    <section class="briefing-section">
      <h2 class="briefing-h2">4. Three-Step Deploy Playbook</h2>
      <p class="briefing-p">
        Set your DigitalOcean Spaces bucket name below to customize every command, then copy and run in order.
      </p>

      <div class="deploy-playbook-bar">
        <label class="deploy-input-group">
          <span class="subcontrol-label">Spaces bucket name</span>
          <input type="text" id="deploy-bucket-input" class="deploy-text-input mono" value="${esc(bucketName)}" spellcheck="false" aria-label="DigitalOcean Spaces bucket name">
        </label>
        <div class="deploy-sync-toggle">
          <span class="subcontrol-label">Upload CLI</span>
          <div class="segmented" role="tablist" aria-label="Upload CLI tool">
            <button type="button" class="segmented-btn is-active" data-sync-tool="aws" aria-selected="true">aws s3 sync</button>
            <button type="button" class="segmented-btn" data-sync-tool="rclone" aria-selected="false">rclone sync</button>
          </div>
        </div>
      </div>

      <div id="deploy-steps-slot" class="deploy-steps-stack"></div>
    </section>
  `;

  const archPanel = containerEl.querySelector("#deploy-arch-panel");
  const archTabs = Array.from(containerEl.querySelectorAll(".deploy-arch-tab"));
  const stepsSlot = containerEl.querySelector("#deploy-steps-slot");
  const bucketInput = containerEl.querySelector("#deploy-bucket-input");
  const syncBtns = Array.from(containerEl.querySelectorAll("[data-sync-tool]"));

  function renderActiveArch() {
    const opt = ARCH_OPTIONS.find((o) => o.id === activeArch) || ARCH_OPTIONS[0];
    const cleanBucket = (bucketName || "your-spaces-bucket").trim().replace(/[^a-z0-9.-]/gi, "") || "your-spaces-bucket";
    archPanel.innerHTML = `
      <div class="deploy-arch-head">
        <div>
          <h3 class="deploy-arch-h3">${esc(opt.title)}</h3>
          <p class="deploy-arch-sub">${esc(opt.subtitle)}</p>
        </div>
        <div class="deploy-arch-meta">
          <div><span class="kv-key">VPS footprint:</span> <strong>${esc(opt.vpsDeps)}</strong></div>
          <div><span class="kv-key">Publish workflow:</span> <strong>${esc(opt.updateFlow)}</strong></div>
        </div>
      </div>
      <div class="deploy-svg-frame">
        ${renderArchSvg(opt.id, cleanBucket, region)}
      </div>
      <ul class="briefing-list deploy-arch-bullets">
        ${opt.bullets.map((b) => `<li>${esc(b)}</li>`).join("")}
      </ul>
    `;
  }

  function renderSteps() {
    const cmds = buildCommands(bucketName, region, activeSyncTool);
    const steps = [
      {
        num: "Step 1",
        title: "Export the self-contained static bundle",
        note: "Copies static/ + runtime data/, unpacks all 3,843 MVT tiles to XYZ .pbf paths, and refreshes data/deploy_manifest.json.",
        code: cmds.step1,
      },
      {
        num: "Step 2",
        title: `Upload to DigitalOcean Spaces (${cmds.safeRegion})`,
        note: "Uploads normal files first, keeps index.html on a 5-minute TTL, then syncs pre-gzipped .pbf tiles with Content-Encoding: gzip and Content-Type: application/vnd.mapbox-vector-tile.",
        code: cmds.step2,
      },
      {
        num: "Step 3",
        title: "Add the 4-line route to your Caddyfile & reload Caddy",
        note: "Maps /water (308 redirect) and /water/* straight to Spaces CDN via Caddy reverse proxy. Zero changes to existing backend or frontend services.",
        code: cmds.step3Caddy,
      },
      {
        num: "Verify",
        title: "Confirm redirect, HTML shell, and gzipped MVT tile headers",
        note: "Run from any terminal after reloading Caddy.",
        code: cmds.step3Verify,
      },
    ];

    stepsSlot.innerHTML = steps
      .map(
        (st, idx) => `<article class="deploy-step-card">
          <div class="deploy-step-head">
            <div>
              <span class="deploy-step-num">${esc(st.num)}</span>
              <h3 class="deploy-step-title">${esc(st.title)}</h3>
            </div>
            <button type="button" class="btn-action btn-action-sm deploy-copy-btn" data-copy-idx="${idx}">Copy</button>
          </div>
          <p class="micro-note deploy-step-note">${esc(st.note)}</p>
          <pre class="deploy-code"><code>${esc(st.code)}</code></pre>
        </article>`
      )
      .join("");

    stepsSlot.querySelectorAll(".deploy-copy-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const idx = Number(btn.getAttribute("data-copy-idx"));
        if (steps[idx]) copyText(steps[idx].code, btn);
      });
    });
  }

  archTabs.forEach((tab) => {
    tab.addEventListener("click", () => {
      activeArch = tab.getAttribute("data-arch-id") || "option_a";
      archTabs.forEach((t) => {
        const on = t === tab;
        t.classList.toggle("is-active", on);
        t.setAttribute("aria-selected", String(on));
      });
      renderActiveArch();
    });
  });

  syncBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      activeSyncTool = btn.getAttribute("data-sync-tool") || "aws";
      syncBtns.forEach((b) => {
        const on = b === btn;
        b.classList.toggle("is-active", on);
        b.setAttribute("aria-selected", String(on));
      });
      renderSteps();
    });
  });

  bucketInput?.addEventListener("input", () => {
    bucketName = bucketInput.value;
    renderActiveArch();
    renderSteps();
  });

  renderActiveArch();
  renderSteps();
}
