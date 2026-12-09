// Interactive 3D Subsurface & Wellbore Viewer for Jackson Hole Water & Geology
// Tufte daylight aesthetic (#f2f0ea), vendored Three.js r170 + OrbitControls,
// 3-draw-call InstancedMesh wellbores, masked 3D unconfined water table, and raycast inspection.

import * as THREE from "./vendor/three.module.min.js";
import { OrbitControls } from "./vendor/OrbitControls.js";
import {
  METERS_PER_DEG_LAT,
  WILSON_DATUM_FT,
  areaLabel,
  esc,
  fmtElev,
  fmtNum,
  fmtSignedFt,
  formatAquiferClass,
  hexToRgb,
  positionFloatingTip,
  renderWellTooltipCard,
  unpackWells3dRows,
} from "./shared.js";

const METERS_PER_FOOT = 0.3048;

function wellMatchesFilter(w, filterKey) {
  if (filterKey === "all") return true;
  if (filterKey === "depth_swl") {
    return w.total_depth_ft != null && w.water_elev_ft != null;
  }
  if (filterKey === "domestic") {
    return String(w.uses || "").toUpperCase().includes("DOM");
  }
  if (filterKey === "deep") {
    return w.total_depth_ft != null && Number(w.total_depth_ft) > 150;
  }
  return true;
}

function hypsometricRgb(elevFt) {
  // Subtle Tufte paper-stone elevation ramp
  const stops = [
    [5800, [226, 224, 212]],
    [6250, [235, 232, 222]],
    [6800, [222, 216, 202]],
    [7800, [210, 203, 190]],
    [9200, [202, 198, 192]],
    [11200, [234, 233, 229]],
  ];
  if (elevFt <= stops[0][0]) return stops[0][1];
  for (let i = 1; i < stops.length; i++) {
    if (elevFt <= stops[i][0]) {
      const [z0, c0] = stops[i - 1];
      const [z1, c1] = stops[i];
      const t = (elevFt - z0) / (z1 - z0);
      return [
        c0[0] + (c1[0] - c0[0]) * t,
        c0[1] + (c1[1] - c0[1]) * t,
        c0[2] + (c1[2] - c0[2]) * t,
      ];
    }
  }
  return stops[stops.length - 1][1];
}

function buildTerrainTextures(reg, palette, dxMeters, dyMeters) {
  const { nx, ny, ground_ft: gArr, geol_idx: geolArr } = reg;
  const geolCanvas = document.createElement("canvas");
  geolCanvas.width = nx;
  geolCanvas.height = ny;
  const gCtx = geolCanvas.getContext("2d");
  const gImg = gCtx.createImageData(nx, ny);

  const topoCanvas = document.createElement("canvas");
  topoCanvas.width = nx;
  topoCanvas.height = ny;
  const tCtx = topoCanvas.getContext("2d");
  const tImg = tCtx.createImageData(nx, ny);

  const palRgb = (palette || []).map((p) => hexToRgb(p?.color_hex, [200, 190, 170]));

  // Light direction from NW (azimuth 315°, altitude 44°)
  const lx = -0.51;
  const ly = 0.7;
  const lz = -0.5;

  for (let r = 0; r < ny; r++) {
    const rPrev = Math.max(0, r - 1);
    const rNext = Math.min(ny - 1, r + 1);
    for (let c = 0; c < nx; c++) {
      const cPrev = Math.max(0, c - 1);
      const cNext = Math.min(nx - 1, c + 1);
      const idx = r * nx + c;
      const z = gArr[idx] ?? WILSON_DATUM_FT;

      const zL = gArr[r * nx + cPrev] ?? z;
      const zR = gArr[r * nx + cNext] ?? z;
      const zN = gArr[rPrev * nx + c] ?? z;
      const zS = gArr[rNext * nx + c] ?? z;

      const dzdx = ((zR - zL) * METERS_PER_FOOT) / (Math.max(1, cNext - cPrev) * dxMeters);
      const dzdz = ((zS - zN) * METERS_PER_FOOT) / (Math.max(1, rNext - rPrev) * dyMeters);

      // Surface normal (-dzdx, 1, -dzdz)
      const nLen = Math.hypot(dzdx, 1.0, dzdz);
      const nxv = -dzdx / nLen;
      const nyv = 1.0 / nLen;
      const nzv = -dzdz / nLen;

      const dot = Math.max(0, nxv * lx + nyv * ly + nzv * lz);
      // Soft Tufte hillshade factor in [0.74, 1.12]
      let shade = 0.74 + dot * 0.42;

      // Subtle 250 ft topographic contour lines
      const cBand = Math.floor(z / 250);
      const cBandR = Math.floor(zR / 250);
      const cBandS = Math.floor(zS / 250);
      const isContour = cBand !== cBandR || cBand !== cBandS;
      if (isContour) {
        shade *= 0.91;
      }

      const gi = geolArr ? geolArr[idx] : -1;
      const gBase = gi >= 0 && gi < palRgb.length ? palRgb[gi] : [206, 198, 182];
      // Harmonize geology slightly toward warm daylight paper for readability
      const gr = Math.min(255, Math.max(0, Math.round((gBase[0] * 0.86 + 240 * 0.14) * shade)));
      const gg = Math.min(255, Math.max(0, Math.round((gBase[1] * 0.86 + 237 * 0.14) * shade)));
      const gb = Math.min(255, Math.max(0, Math.round((gBase[2] * 0.86 + 229 * 0.14) * shade)));

      const pIdx = idx * 4;
      gImg.data[pIdx] = gr;
      gImg.data[pIdx + 1] = gg;
      gImg.data[pIdx + 2] = gb;
      gImg.data[pIdx + 3] = 255;

      const tBase = hypsometricRgb(z);
      tImg.data[pIdx] = Math.min(255, Math.max(0, Math.round(tBase[0] * shade)));
      tImg.data[pIdx + 1] = Math.min(255, Math.max(0, Math.round(tBase[1] * shade)));
      tImg.data[pIdx + 2] = Math.min(255, Math.max(0, Math.round(tBase[2] * shade)));
      tImg.data[pIdx + 3] = 255;
    }
  }

  gCtx.putImageData(gImg, 0, 0);
  tCtx.putImageData(tImg, 0, 0);

  const geolTex = new THREE.CanvasTexture(geolCanvas);
  geolTex.colorSpace = THREE.SRGBColorSpace;
  geolTex.magFilter = THREE.LinearFilter;
  geolTex.minFilter = THREE.LinearMipmapLinearFilter;

  const topoTex = new THREE.CanvasTexture(topoCanvas);
  topoTex.colorSpace = THREE.SRGBColorSpace;
  topoTex.magFilter = THREE.LinearFilter;
  topoTex.minFilter = THREE.LinearMipmapLinearFilter;

  return { geolTex, topoTex };
}

export function createSubsurface3DView(rootEl, { loadTerrain3d, loadWells3d } = {}) {
  const state = {
    initialized: false,
    loading: false,
    active: false,
    terrainData: null,
    allWells: [],
    geolBySymbol: new Map(),
    regionId: "wilson_fall_creek",
    ve: 4,
    terrainOpacity: 0.58,
    showGeolDrape: true,
    showWaterTable: true,
    showWilsonPlane: true,
    wellFilter: "all",
    selectedWell: null,
    hoveredWell: null,
    regionWells: [],
    filteredWells: [],
    // Three.js objects
    renderer: null,
    scene: null,
    camera: null,
    controls: null,
    worldGroup: null,
    terrainMesh: null,
    terrainMat: null,
    geolTex: null,
    topoTex: null,
    wtMesh: null,
    wilsonGroup: null,
    wellsGroup: null,
    dryMesh: null,
    satMesh: null,
    zoneMesh: null,
    dryWellMap: [],
    satWellMap: [],
    zoneWellMap: [],
    highlightGroup: null,
    landmarkPins: null,
    landmarkOverlayItems: [],
    regionTransform: null,
    rafId: null,
    resizeObserver: null,
    pointerDownPos: null,
    isPointerDown: false,
    isOrbiting: false,
    lastHoverRayTs: 0,
    hoverTimer: null,
    lastWidth: null,
    lastHeight: null,
    lastCompassDeg: null,
  };

  let els = {};
  const raycaster = new THREE.Raycaster();
  const pointerNdc = new THREE.Vector2();
  const projVec = new THREE.Vector3();

  function renderShell() {
    rootEl.innerHTML = `
      <div class="s3d-layout">
        <!-- Controls Bar -->
        <div class="s3d-controls-card">
          <div class="s3d-controls-row">
            <div class="s3d-ctrl">
              <label class="cs-control-label" for="s3d-region">Region</label>
              <select id="s3d-region" class="select-full"></select>
            </div>

            <div class="s3d-ctrl">
              <span class="cs-control-label">Vertical Exaggeration</span>
              <div class="segmented cs-seg" id="s3d-ve-group" role="group" aria-label="3D vertical exaggeration">
                <button type="button" class="segmented-btn" data-ve="1">1×</button>
                <button type="button" class="segmented-btn" data-ve="2">2×</button>
                <button type="button" class="segmented-btn is-active" data-ve="4">4×</button>
                <button type="button" class="segmented-btn" data-ve="7">7×</button>
                <button type="button" class="segmented-btn" data-ve="10">10×</button>
              </div>
            </div>

            <div class="s3d-ctrl s3d-ctrl-slider">
              <div class="s3d-slider-head">
                <label class="cs-control-label" for="s3d-opacity">Terrain Opacity</label>
                <span id="s3d-opacity-val" class="num s3d-opacity-val">58%</span>
              </div>
              <input type="range" id="s3d-opacity" min="0" max="100" step="1" value="58">
            </div>

            <div class="s3d-ctrl">
              <label class="cs-control-label" for="s3d-well-filter">Well Filter</label>
              <select id="s3d-well-filter" class="select-full">
                <option value="all">All Wells</option>
                <option value="depth_swl">With Depth &amp; SWL</option>
                <option value="domestic">Domestic</option>
                <option value="deep">Deep (&gt;150 ft)</option>
              </select>
            </div>
          </div>

          <div class="s3d-controls-row s3d-controls-row-2">
            <div class="cs-toggles-row" style="margin:0;">
              <label class="cs-check">
                <input type="checkbox" id="s3d-toggle-geol" checked>
                <span>Geology Drape</span>
              </label>
              <label class="cs-check">
                <input type="checkbox" id="s3d-toggle-wt" checked>
                <span>3D Water Table</span>
              </label>
              <label class="cs-check">
                <input type="checkbox" id="s3d-toggle-wilson" checked>
                <span>Wilson 6,151 ft Plane</span>
              </label>
            </div>

            <div class="s3d-camera-btns" role="group" aria-label="Camera presets">
              <button type="button" class="btn-action btn-action-sm" data-cam="oblique">Oblique Valley</button>
              <button type="button" class="btn-action btn-action-sm" data-cam="cutaway">Subsurface Cutaway</button>
              <button type="button" class="btn-action btn-action-sm" data-cam="top">Top-Down</button>
              <button type="button" class="btn-action btn-action-sm" data-cam="reset">Reset</button>
            </div>
          </div>
        </div>

        <!-- Main 3D Stage + Inspector Split -->
        <div class="s3d-stage-grid">
          <div class="s3d-viewport-card">
            <div id="s3d-canvas-host" class="s3d-canvas-host" aria-label="Interactive 3D terrain, water table, and wellbores">
              <div id="s3d-labels-overlay" class="s3d-labels-overlay" aria-hidden="true"></div>
              <div id="s3d-hover-tip" class="well-float-tip is-hidden" aria-hidden="true"></div>
              <div class="s3d-compass" aria-hidden="true" title="North orientation">
                <span id="s3d-compass-arrow" class="s3d-compass-arrow">▲</span>
                <span class="s3d-compass-n">N</span>
              </div>
              <div id="s3d-hud" class="s3d-hud num"></div>
              <div class="s3d-legend-chip">
                <span><i class="s3d-dot s3d-dot-dry"></i>Dry casing</span>
                <span><i class="s3d-dot s3d-dot-sat"></i>Water column</span>
                <span><i class="s3d-dot s3d-dot-zone"></i>Water zone</span>
                <span><i class="s3d-dot s3d-dot-wt"></i>Water table</span>
                <span><i class="s3d-dot s3d-dot-wilson"></i>Wilson 6,151'</span>
              </div>
              <div class="s3d-nav-hint">Drag: orbit · Right-drag / 2-finger: pan · Scroll: zoom · Click wellbore: inspect</div>
            </div>
          </div>

          <aside id="s3d-inspector" class="s3d-inspector-card" aria-label="3D Wellbore Inspector">
            <div class="s3d-insp-head">
              <span class="cs-card-kicker">3D Wellbore Inspector</span>
              <button type="button" id="s3d-clear-sel" class="btn-text is-hidden">Clear</button>
            </div>
            <div id="s3d-insp-body" class="s3d-insp-body"></div>
          </aside>
        </div>
      </div>
    `;

    els = {
      regionSelect: rootEl.querySelector("#s3d-region"),
      veGroup: rootEl.querySelector("#s3d-ve-group"),
      opacitySlider: rootEl.querySelector("#s3d-opacity"),
      opacityVal: rootEl.querySelector("#s3d-opacity-val"),
      wellFilter: rootEl.querySelector("#s3d-well-filter"),
      toggleGeol: rootEl.querySelector("#s3d-toggle-geol"),
      toggleWt: rootEl.querySelector("#s3d-toggle-wt"),
      toggleWilson: rootEl.querySelector("#s3d-toggle-wilson"),
      camButtons: rootEl.querySelectorAll("button[data-cam]"),
      canvasHost: rootEl.querySelector("#s3d-canvas-host"),
      labelsOverlay: rootEl.querySelector("#s3d-labels-overlay"),
      hoverTip: rootEl.querySelector("#s3d-hover-tip"),
      compassArrow: rootEl.querySelector("#s3d-compass-arrow"),
      hud: rootEl.querySelector("#s3d-hud"),
      clearSelBtn: rootEl.querySelector("#s3d-clear-sel"),
      inspBody: rootEl.querySelector("#s3d-insp-body"),
    };

    populateRegions();
    bindUiEvents();
    renderInspector(null);
  }

  function populateRegions() {
    const order = state.terrainData?.region_order || Object.keys(state.terrainData?.regions || {});
    els.regionSelect.innerHTML = order
      .map((rk) => {
        const reg = state.terrainData.regions[rk];
        const label = reg?.label || areaLabel(rk);
        return `<option value="${esc(rk)}"${rk === state.regionId ? " selected" : ""}>${esc(label)}</option>`;
      })
      .join("");
  }

  function bindUiEvents() {
    els.regionSelect.addEventListener("change", () => {
      state.regionId = els.regionSelect.value;
      state.selectedWell = null;
      renderInspector(null);
      loadRegionScene(state.regionId);
    });

    els.veGroup.addEventListener("click", (e) => {
      const btn = e.target.closest("button[data-ve]");
      if (!btn) return;
      const val = Number(btn.getAttribute("data-ve"));
      if (!val || val === state.ve) return;
      state.ve = val;
      els.veGroup.querySelectorAll("button").forEach((b) => {
        b.classList.toggle("is-active", Number(b.getAttribute("data-ve")) === val);
      });
      applyVerticalExaggeration();
      updateHud();
    });

    els.opacitySlider.addEventListener("input", () => {
      const pct = Number(els.opacitySlider.value);
      els.opacityVal.textContent = `${pct}%`;
      state.terrainOpacity = pct / 100;
      if (state.terrainMat) {
        state.terrainMat.opacity = state.terrainOpacity;
        state.terrainMat.transparent = state.terrainOpacity < 0.99;
        state.terrainMat.depthWrite = state.terrainOpacity > 0.85;
        state.terrainMat.visible = state.terrainOpacity > 0.005;
        state.terrainMat.needsUpdate = true;
      }
      requestRender();
    });

    els.wellFilter.addEventListener("change", () => {
      state.wellFilter = els.wellFilter.value;
      rebuildWellbores();
      updateHud();
      requestRender();
    });

    els.toggleGeol.addEventListener("change", () => {
      state.showGeolDrape = els.toggleGeol.checked;
      if (state.terrainMat) {
        state.terrainMat.map = state.showGeolDrape ? state.geolTex : state.topoTex;
        state.terrainMat.needsUpdate = true;
      }
      requestRender();
    });

    els.toggleWt.addEventListener("change", () => {
      state.showWaterTable = els.toggleWt.checked;
      if (state.wtMesh) state.wtMesh.visible = state.showWaterTable;
      requestRender();
    });

    els.toggleWilson.addEventListener("change", () => {
      state.showWilsonPlane = els.toggleWilson.checked;
      if (state.wilsonGroup) state.wilsonGroup.visible = state.showWilsonPlane;
      requestRender();
    });

    els.camButtons.forEach((btn) => {
      btn.addEventListener("click", () => {
        applyCameraPreset(btn.getAttribute("data-cam") || "oblique");
      });
    });

    els.clearSelBtn.addEventListener("click", () => {
      state.selectedWell = null;
      updateSelectionHighlight();
      renderInspector(null);
      requestRender();
    });
  }

  function initThree() {
    const host = els.canvasHost;
    const width = Math.max(300, host.clientWidth || 720);
    const height = Math.max(340, host.clientHeight || 520);

    let renderer;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false, powerPreference: "high-performance" });
    } catch (err) {
      host.innerHTML = `<div class="empty-state" style="margin:24px;"><p>WebGL could not be initialized (${esc(err.message)}).</p></div>`;
      return false;
    }

    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
    renderer.setSize(width, height, false);
    renderer.setClearColor(0xf2f0ea, 1);
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.domElement.className = "s3d-canvas";
    host.prepend(renderer.domElement);

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0xf2f0ea);
    scene.fog = new THREE.Fog(0xf2f0ea, 42, 120);

    const camera = new THREE.PerspectiveCamera(42, width / height, 0.15, 260);

    const controls = new OrbitControls(camera, renderer.domElement);
    // Disable damping to avoid OrbitControls double-update micro-shake during drag/wheel
    // and pair with coalesced on-demand rendering (1 crisp frame per rAF, 0 idle jitter).
    controls.enableDamping = false;
    controls.rotateSpeed = 0.72;
    controls.zoomSpeed = 0.85;
    controls.panSpeed = 0.75;
    controls.screenSpacePanning = true;
    controls.maxPolarAngle = Math.PI * 0.88; // Allow looking up from underneath in Subsurface Cutaway!
    controls.minDistance = 0.8;
    controls.maxDistance = 80;

    // Clean daylight studio lighting
    const hemi = new THREE.HemisphereLight(0xfffdf8, 0xcac4b5, 0.85);
    scene.add(hemi);

    const dirLight = new THREE.DirectionalLight(0xfffaf0, 0.72);
    dirLight.position.set(-14, 22, -12);
    scene.add(dirLight);

    const fillLight = new THREE.DirectionalLight(0xdbe6ee, 0.28);
    fillLight.position.set(14, -8, 12);
    scene.add(fillLight);

    const worldGroup = new THREE.Group();
    scene.add(worldGroup);

    state.renderer = renderer;
    state.scene = scene;
    state.camera = camera;
    state.controls = controls;
    state.worldGroup = worldGroup;

    // Click, drag, and debounced mouse-only hover raycast handlers
    controls.addEventListener("change", () => {
      requestRender();
    });
    controls.addEventListener("start", () => {
      state.isOrbiting = true;
      cancelPendingHover();
      hideHoverTip();
    });
    controls.addEventListener("end", () => {
      state.isOrbiting = false;
      requestRender();
    });

    const dom = renderer.domElement;
    dom.addEventListener("pointerdown", (e) => {
      state.isPointerDown = true;
      state.pointerDownPos = { x: e.clientX, y: e.clientY };
      cancelPendingHover();
      hideHoverTip();
    });
    dom.addEventListener("pointerup", (e) => {
      state.isPointerDown = false;
      if (!state.pointerDownPos) return;
      const dist = Math.hypot(e.clientX - state.pointerDownPos.x, e.clientY - state.pointerDownPos.y);
      state.pointerDownPos = null;
      if (dist <= 5) {
        handleCanvasClick(e);
      }
    });
    dom.addEventListener("pointercancel", () => {
      state.isPointerDown = false;
      state.pointerDownPos = null;
      cancelPendingHover();
      hideHoverTip();
    });
    dom.addEventListener("pointerleave", () => {
      state.isPointerDown = false;
      cancelPendingHover();
      hideHoverTip();
    });
    dom.addEventListener("pointermove", (e) => {
      // Never hover-raycast on touch pointers or during drag/orbit (prevents main-thread stutter)
      if (e.pointerType !== "mouse" || state.isPointerDown || state.isOrbiting || e.buttons !== 0) {
        cancelPendingHover();
        hideHoverTip();
        return;
      }
      if (state.hoveredWell && els.hoverTip && !els.hoverTip.classList.contains("is-hidden")) {
        positionFloatingTip(els.hoverTip, els.canvasHost, e.clientX, e.clientY);
      }
      // Debounce heavy InstancedMesh raycast until pointer settles (90 ms) so moving cursor never janks frame rate
      cancelPendingHover();
      const clientX = e.clientX;
      const clientY = e.clientY;
      state.hoverTimer = window.setTimeout(() => {
        state.hoverTimer = null;
        if (!state.active || state.isPointerDown || state.isOrbiting) return;
        handleCanvasHover({ clientX, clientY });
      }, 90);
    });

    // ResizeObserver (guarded against subpixel/address-bar churn)
    if (typeof ResizeObserver !== "undefined") {
      state.resizeObserver = new ResizeObserver(() => resizeRenderer());
      state.resizeObserver.observe(host);
    }

    document.addEventListener("visibilitychange", onVisibilityChange);
    return true;
  }

  function cancelPendingHover() {
    if (state.hoverTimer !== null && state.hoverTimer !== undefined) {
      clearTimeout(state.hoverTimer);
      state.hoverTimer = null;
    }
  }

  function onVisibilityChange() {
    if (document.hidden) {
      stopLoop();
    } else if (state.active) {
      requestRender();
    }
  }

  function resizeRenderer(force = false) {
    if (!state.renderer || !state.camera || !els.canvasHost) return;
    const w = Math.round(els.canvasHost.clientWidth);
    const h = Math.round(els.canvasHost.clientHeight);
    if (w < 10 || h < 10) return;
    if (!force && state.lastWidth != null && Math.abs(w - state.lastWidth) <= 1 && Math.abs(h - state.lastHeight) <= 1) {
      return;
    }
    state.lastWidth = w;
    state.lastHeight = h;
    state.camera.aspect = w / h;
    state.camera.updateProjectionMatrix();
    state.renderer.setSize(w, h, false);
    // Render immediately in the same frame so setSize buffer clear never flashes blank
    renderFrameNow();
  }

  function disposeObjectTree(obj) {
    if (!obj) return;
    obj.traverse((child) => {
      if (child.geometry) child.geometry.dispose();
      if (child.material) {
        if (Array.isArray(child.material)) {
          child.material.forEach((m) => m.dispose());
        } else {
          child.material.dispose();
        }
      }
    });
  }

  function clearRegionScene() {
    if (!state.worldGroup) return;
    while (state.worldGroup.children.length) {
      const child = state.worldGroup.children[0];
      state.worldGroup.remove(child);
      disposeObjectTree(child);
    }
    if (state.geolTex) {
      state.geolTex.dispose();
      state.geolTex = null;
    }
    if (state.topoTex) {
      state.topoTex.dispose();
      state.topoTex = null;
    }
    state.terrainMesh = null;
    state.terrainMat = null;
    state.wtMesh = null;
    state.wilsonGroup = null;
    state.wellsGroup = null;
    state.dryMesh = null;
    state.satMesh = null;
    state.zoneMesh = null;
    state.highlightGroup = null;
    state.landmarkPins = null;
    state.landmarkOverlayItems = [];
    if (els.labelsOverlay) els.labelsOverlay.innerHTML = "";
    hideHoverTip();
  }

  function buildTransform(reg) {
    const [lonMin, latMin, lonMax, latMax] = reg.bbox;
    const lonCenter = (lonMin + lonMax) / 2;
    const latCenter = (latMin + latMax) / 2;
    const mLon = 111320.0 * Math.cos((latCenter * Math.PI) / 180);
    const widthKm = ((lonMax - lonMin) * mLon) / 1000;
    const depthKm = ((latMax - latMin) * METERS_PER_DEG_LAT) / 1000;
    return {
      lonMin,
      latMin,
      lonMax,
      latMax,
      lonCenter,
      latCenter,
      mLon,
      widthKm,
      depthKm,
      xOf(lon) {
        return ((lon - lonCenter) * mLon) / 1000;
      },
      zOf(lat) {
        return -((lat - latCenter) * METERS_PER_DEG_LAT) / 1000;
      },
      yOf(elevFt, ve = state.ve) {
        return (((elevFt - WILSON_DATUM_FT) * METERS_PER_FOOT) / 1000) * ve;
      },
    };
  }

  function loadRegionScene(regionId) {
    const reg = state.terrainData?.regions?.[regionId];
    if (!reg || !state.worldGroup) return;

    clearRegionScene();
    const tr = buildTransform(reg);
    state.regionTransform = tr;

    const { nx, ny, ground_ft: gArr, wt_ft: wtArr } = reg;
    const dxDeg = (tr.lonMax - tr.lonMin) / nx;
    const dyDeg = (tr.latMax - tr.latMin) / ny;
    const dxMeters = dxDeg * tr.mLon;
    const dyMeters = dyDeg * METERS_PER_DEG_LAT;

    // 1. Terrain Mesh
    const nVerts = nx * ny;
    const tPos = new Float32Array(nVerts * 3);
    const tUvs = new Float32Array(nVerts * 2);
    const tBaseFt = new Float32Array(nVerts);

    for (let r = 0; r < ny; r++) {
      const lat = tr.latMax - (r + 0.5) * dyDeg;
      const z = tr.zOf(lat);
      const v = 1 - (r + 0.5) / ny;
      for (let c = 0; c < nx; c++) {
        const lon = tr.lonMin + (c + 0.5) * dxDeg;
        const idx = r * nx + c;
        const elev = gArr[idx] ?? WILSON_DATUM_FT;
        tBaseFt[idx] = elev;
        tPos[idx * 3] = tr.xOf(lon);
        tPos[idx * 3 + 1] = tr.yOf(elev);
        tPos[idx * 3 + 2] = z;
        tUvs[idx * 2] = (c + 0.5) / nx;
        tUvs[idx * 2 + 1] = v;
      }
    }

    const tIndices = new Uint32Array((nx - 1) * (ny - 1) * 6);
    let ptr = 0;
    for (let r = 0; r < ny - 1; r++) {
      for (let c = 0; c < nx - 1; c++) {
        const i00 = r * nx + c;
        const i10 = i00 + 1;
        const i01 = i00 + nx;
        const i11 = i01 + 1;
        // CCW front face (+Y normal up)
        tIndices[ptr++] = i00;
        tIndices[ptr++] = i01;
        tIndices[ptr++] = i10;
        tIndices[ptr++] = i10;
        tIndices[ptr++] = i01;
        tIndices[ptr++] = i11;
      }
    }

    const terrainGeom = new THREE.BufferGeometry();
    terrainGeom.setAttribute("position", new THREE.BufferAttribute(tPos, 3));
    terrainGeom.setAttribute("uv", new THREE.BufferAttribute(tUvs, 2));
    terrainGeom.setIndex(new THREE.BufferAttribute(tIndices, 1));
    terrainGeom.computeVertexNormals();
    terrainGeom.userData.baseFt = tBaseFt;

    const { geolTex, topoTex } = buildTerrainTextures(
      reg,
      state.terrainData.geol_palette || [],
      dxMeters,
      dyMeters
    );
    state.geolTex = geolTex;
    state.topoTex = topoTex;

    const terrainMat = new THREE.MeshLambertMaterial({
      map: state.showGeolDrape ? geolTex : topoTex,
      transparent: state.terrainOpacity < 0.99,
      opacity: state.terrainOpacity,
      depthWrite: state.terrainOpacity > 0.85,
      side: THREE.DoubleSide,
    });
    terrainMat.visible = state.terrainOpacity > 0.005;

    const terrainMesh = new THREE.Mesh(terrainGeom, terrainMat);
    terrainMesh.renderOrder = 3;
    state.worldGroup.add(terrainMesh);
    state.terrainMesh = terrainMesh;
    state.terrainMat = terrainMat;

    // 2. 3D Unconfined Water Table Mesh (masked to valid quads only!)
    const wtVertIndex = new Int32Array(nVerts).fill(-1);
    const wtPosList = [];
    const wtBaseFtList = [];
    const wtIdxList = [];

    function getWtVert(gridIdx, r, c) {
      let vi = wtVertIndex[gridIdx];
      if (vi >= 0) return vi;
      vi = wtBaseFtList.length;
      wtVertIndex[gridIdx] = vi;
      const lon = tr.lonMin + (c + 0.5) * dxDeg;
      const lat = tr.latMax - (r + 0.5) * dyDeg;
      const elev = wtArr[gridIdx];
      wtBaseFtList.push(elev);
      wtPosList.push(tr.xOf(lon), tr.yOf(elev), tr.zOf(lat));
      return vi;
    }

    if (Array.isArray(wtArr) && wtArr.length === nVerts) {
      for (let r = 0; r < ny - 1; r++) {
        for (let c = 0; c < nx - 1; c++) {
          const i00 = r * nx + c;
          const i10 = i00 + 1;
          const i01 = i00 + nx;
          const i11 = i01 + 1;
          if (
            wtArr[i00] != null &&
            wtArr[i10] != null &&
            wtArr[i01] != null &&
            wtArr[i11] != null
          ) {
            const v00 = getWtVert(i00, r, c);
            const v10 = getWtVert(i10, r, c + 1);
            const v01 = getWtVert(i01, r + 1, c);
            const v11 = getWtVert(i11, r + 1, c + 1);
            wtIdxList.push(v00, v01, v10, v10, v01, v11);
          }
        }
      }
    }

    if (wtIdxList.length > 0) {
      const wtGeom = new THREE.BufferGeometry();
      wtGeom.setAttribute("position", new THREE.Float32BufferAttribute(wtPosList, 3));
      wtGeom.setIndex(wtIdxList);
      wtGeom.computeVertexNormals();
      wtGeom.userData.baseFt = Float32Array.from(wtBaseFtList);

      const wtMat = new THREE.MeshStandardMaterial({
        color: 0x2c5d7c,
        transparent: true,
        opacity: 0.42,
        roughness: 0.35,
        metalness: 0.05,
        side: THREE.DoubleSide,
        depthWrite: false,
        polygonOffset: true,
        polygonOffsetFactor: 2,
        polygonOffsetUnits: 2,
      });
      const wtMesh = new THREE.Mesh(wtGeom, wtMat);
      wtMesh.visible = state.showWaterTable;
      wtMesh.renderOrder = 2;
      state.worldGroup.add(wtMesh);
      state.wtMesh = wtMesh;
    }

    // 3. Wilson 6,151 ft Reference Plane (sits at y = 0!)
    const wilsonGroup = new THREE.Group();
    const planeGeom = new THREE.PlaneGeometry(tr.widthKm, tr.depthKm);
    planeGeom.rotateX(-Math.PI / 2);
    const planeMat = new THREE.MeshBasicMaterial({
      color: 0x9e6b24,
      transparent: true,
      opacity: 0.08,
      side: THREE.DoubleSide,
      depthWrite: false,
      polygonOffset: true,
      polygonOffsetFactor: 4,
      polygonOffsetUnits: 4,
    });
    const planeMesh = new THREE.Mesh(planeGeom, planeMat);
    planeMesh.renderOrder = 1;
    wilsonGroup.add(planeMesh);

    // Subtle amber border & sparse grid lines
    const halfW = tr.widthKm / 2;
    const halfD = tr.depthKm / 2;
    const gridPts = [];
    const nDiv = 6;
    for (let i = 0; i <= nDiv; i++) {
      const fx = -halfW + (tr.widthKm * i) / nDiv;
      gridPts.push(fx, 0, -halfD, fx, 0, halfD);
      const fz = -halfD + (tr.depthKm * i) / nDiv;
      gridPts.push(-halfW, 0, fz, halfW, 0, fz);
    }
    const gridGeom = new THREE.BufferGeometry();
    gridGeom.setAttribute("position", new THREE.Float32BufferAttribute(gridPts, 3));
    const gridMat = new THREE.LineBasicMaterial({
      color: 0x9e6b24,
      transparent: true,
      opacity: 0.38,
    });
    wilsonGroup.add(new THREE.LineSegments(gridGeom, gridMat));
    wilsonGroup.visible = state.showWilsonPlane;
    state.worldGroup.add(wilsonGroup);
    state.wilsonGroup = wilsonGroup;

    // 4. Region Wells & InstancedMesh Wellbores
    state.regionWells = state.allWells.filter(
      (w) =>
        w.lon != null &&
        w.lat != null &&
        w.ground_elev_ft != null &&
        w.lon >= tr.lonMin &&
        w.lon <= tr.lonMax &&
        w.lat >= tr.latMin &&
        w.lat <= tr.latMax
    );
    state.wellsGroup = new THREE.Group();
    state.worldGroup.add(state.wellsGroup);
    rebuildWellbores();

    // 5. Landmark Pins & HTML Overlay Labels
    buildLandmarks(reg, tr);

    // 6. Selection Highlight Group
    state.highlightGroup = new THREE.Group();
    state.worldGroup.add(state.highlightGroup);
    updateSelectionHighlight();

    // Update camera near/far clip & fog distances for sharp depth precision (prevents Z-fighting)
    const span = Math.max(tr.widthKm, tr.depthKm);
    state.camera.near = Math.max(0.15, span * 0.01);
    state.camera.far = Math.max(220, span * 10.0);
    state.camera.updateProjectionMatrix();
    state.scene.fog.near = span * 2.2;
    state.scene.fog.far = span * 7.5;
    state.controls.maxDistance = span * 3.8;

    applyCameraPreset("oblique");
    updateHud();
    requestRender();
  }

  function rebuildWellbores() {
    if (!state.wellsGroup || !state.regionTransform) return;
    while (state.wellsGroup.children.length) {
      const child = state.wellsGroup.children[0];
      state.wellsGroup.remove(child);
      disposeObjectTree(child);
    }

    const tr = state.regionTransform;
    const filtered = state.regionWells.filter((w) => wellMatchesFilter(w, state.wellFilter));
    state.filteredWells = filtered;

    const dryList = [];
    const satList = [];
    const zoneList = [];

    for (const w of filtered) {
      const g = Number(w.ground_elev_ft);
      const bot = w.bottom_elev_ft != null ? Number(w.bottom_elev_ft) : null;
      const wat = w.water_elev_ft != null ? Number(w.water_elev_ft) : null;
      const zTop = w.zone_top_elev_ft != null ? Number(w.zone_top_elev_ft) : null;
      const zBot = w.zone_bot_elev_ft != null ? Number(w.zone_bot_elev_ft) : null;

      if (wat != null && bot != null && wat > bot) {
        if (g > wat) {
          dryList.push({ well: w, topFt: g, botFt: wat });
        } else {
          // Artesian / at surface: short cap at ground
          dryList.push({ well: w, topFt: g + 4, botFt: g });
        }
        satList.push({ well: w, topFt: Math.min(g, wat), botFt: bot });
      } else if (bot != null && g > bot) {
        dryList.push({ well: w, topFt: g, botFt: bot });
      } else if (wat != null && g > wat) {
        dryList.push({ well: w, topFt: g, botFt: wat });
      } else {
        // Depth missing: short marker stub so well is still visible/clickable
        dryList.push({ well: w, topFt: g, botFt: g - 18 });
      }

      if (zTop != null && zBot != null && zTop > zBot) {
        zoneList.push({ well: w, topFt: zTop, botFt: zBot });
      }
    }

    const span = Math.max(tr.widthKm, tr.depthKm);
    const radius = Math.max(0.016, Math.min(0.062, span * 0.0023));
    const unitCyl = new THREE.CylinderGeometry(1, 1, 1, 7, 1, false);
    const dummy = new THREE.Object3D();

    function makeInstanced(list, colorHex, radScale, renderOrder) {
      if (!list.length) return { mesh: null, wells: [] };
      const geom = unitCyl.clone();
      const mat = new THREE.MeshLambertMaterial({ color: colorHex });
      const mesh = new THREE.InstancedMesh(geom, mat, list.length);
      mesh.renderOrder = renderOrder;
      const wells = new Array(list.length);
      const r = radius * radScale;

      for (let i = 0; i < list.length; i++) {
        const item = list[i];
        const w = item.well;
        const x = tr.xOf(w.lon);
        const z = tr.zOf(w.lat);
        const yTop = tr.yOf(item.topFt);
        const yBot = tr.yOf(item.botFt);
        const h = Math.max(0.015, yTop - yBot);
        dummy.position.set(x, (yTop + yBot) / 2, z);
        dummy.scale.set(r, h, r);
        dummy.updateMatrix();
        mesh.setMatrixAt(i, dummy.matrix);
        wells[i] = w;
      }
      mesh.instanceMatrix.needsUpdate = true;
      mesh.userData.items = list;
      mesh.userData.radius = r;
      state.wellsGroup.add(mesh);
      return { mesh, wells };
    }

    const dryRes = makeInstanced(dryList, 0x7c7971, 0.92, 0);
    const satRes = makeInstanced(satList, 0x2c5d7c, 1.08, 0);
    const zoneRes = makeInstanced(zoneList, 0xc47a2c, 1.55, 0);
    unitCyl.dispose();

    state.dryMesh = dryRes.mesh;
    state.dryWellMap = dryRes.wells;
    state.satMesh = satRes.mesh;
    state.satWellMap = satRes.wells;
    state.zoneMesh = zoneRes.mesh;
    state.zoneWellMap = zoneRes.wells;

    hideHoverTip();
    updateSelectionHighlight();
    requestRender();
  }

  function buildLandmarks(reg, tr) {
    if (els.labelsOverlay) els.labelsOverlay.innerHTML = "";
    state.landmarkOverlayItems = [];
    const lms = Array.isArray(reg.landmarks) ? reg.landmarks : [];
    if (!lms.length) return;

    const pinPts = [];
    const stemHeightKm = Math.max(0.35, Math.max(tr.widthKm, tr.depthKm) * 0.032);

    for (const lm of lms) {
      const x = tr.xOf(lm.lon);
      const z = tr.zOf(lm.lat);
      const yBase = tr.yOf(lm.elev_ft);
      const yTip = yBase + stemHeightKm;
      pinPts.push(x, yBase, z, x, yTip, z);

      const pill = document.createElement("div");
      pill.className = "s3d-lm-pill num";
      const shortName = String(lm.label || lm.id || "")
        .replace(" (Hwy 22)", "")
        .replace(" @ Wilson Bridge", " Bridge");
      pill.textContent = `${shortName} · ${Math.round(lm.elev_ft).toLocaleString("en-US")}'`;
      els.labelsOverlay.appendChild(pill);

      state.landmarkOverlayItems.push({
        lm,
        x,
        z,
        elevFt: lm.elev_ft,
        stemHeightKm,
        el: pill,
      });
    }

    const pinGeom = new THREE.BufferGeometry();
    pinGeom.setAttribute("position", new THREE.Float32BufferAttribute(pinPts, 3));
    const pinMat = new THREE.LineBasicMaterial({ color: 0x1d2320, transparent: true, opacity: 0.65 });
    const pins = new THREE.LineSegments(pinGeom, pinMat);
    pins.renderOrder = 4;
    state.worldGroup.add(pins);
    state.landmarkPins = pins;
  }

  function applyVerticalExaggeration() {
    const tr = state.regionTransform;
    if (!tr) return;

    // Update terrain vertices
    if (state.terrainMesh) {
      const geom = state.terrainMesh.geometry;
      const pos = geom.attributes.position;
      const baseFt = geom.userData.baseFt;
      for (let i = 0; i < baseFt.length; i++) {
        pos.setY(i, tr.yOf(baseFt[i]));
      }
      pos.needsUpdate = true;
      geom.computeVertexNormals();
    }

    // Update water table vertices
    if (state.wtMesh) {
      const geom = state.wtMesh.geometry;
      const pos = geom.attributes.position;
      const baseFt = geom.userData.baseFt;
      for (let i = 0; i < baseFt.length; i++) {
        pos.setY(i, tr.yOf(baseFt[i]));
      }
      pos.needsUpdate = true;
      geom.computeVertexNormals();
    }

    // Update wellbore instanced matrices
    const dummy = new THREE.Object3D();
    for (const mesh of [state.dryMesh, state.satMesh, state.zoneMesh]) {
      if (!mesh) continue;
      const items = mesh.userData.items || [];
      const r = mesh.userData.radius || 0.025;
      for (let i = 0; i < items.length; i++) {
        const item = items[i];
        const w = item.well;
        const yTop = tr.yOf(item.topFt);
        const yBot = tr.yOf(item.botFt);
        const h = Math.max(0.015, yTop - yBot);
        dummy.position.set(tr.xOf(w.lon), (yTop + yBot) / 2, tr.zOf(w.lat));
        dummy.scale.set(r, h, r);
        dummy.updateMatrix();
        mesh.setMatrixAt(i, dummy.matrix);
      }
      mesh.instanceMatrix.needsUpdate = true;
    }

    // Update landmark pins
    if (state.landmarkPins && state.landmarkOverlayItems.length) {
      const pos = state.landmarkPins.geometry.attributes.position;
      for (let i = 0; i < state.landmarkOverlayItems.length; i++) {
        const item = state.landmarkOverlayItems[i];
        const yBase = tr.yOf(item.elevFt);
        pos.setY(i * 2, yBase);
        pos.setY(i * 2 + 1, yBase + item.stemHeightKm);
      }
      pos.needsUpdate = true;
    }

    updateSelectionHighlight();
    requestRender();
  }

  function updateSelectionHighlight() {
    if (!state.highlightGroup || !state.regionTransform) return;
    while (state.highlightGroup.children.length) {
      const c = state.highlightGroup.children[0];
      state.highlightGroup.remove(c);
      disposeObjectTree(c);
    }

    const w = state.selectedWell;
    if (!w) {
      els.clearSelBtn?.classList.add("is-hidden");
      return;
    }
    els.clearSelBtn?.classList.remove("is-hidden");

    const tr = state.regionTransform;
    const x = tr.xOf(w.lon);
    const z = tr.zOf(w.lat);
    const yTop = tr.yOf(w.ground_elev_ft);
    const botFt = w.bottom_elev_ft ?? w.water_elev_ft ?? (w.ground_elev_ft - 30);
    const yBot = tr.yOf(botFt);
    const span = Math.max(tr.widthKm, tr.depthKm);
    const r = Math.max(0.036, Math.min(0.11, span * 0.0048));
    const h = Math.max(0.04, yTop - yBot);

    const cyl = new THREE.Mesh(
      new THREE.CylinderGeometry(r, r, h, 12),
      new THREE.MeshBasicMaterial({ color: 0xa84a28 })
    );
    cyl.position.set(x, (yTop + yBot) / 2, z);
    cyl.renderOrder = 5;
    state.highlightGroup.add(cyl);

    const ring = new THREE.Mesh(
      new THREE.RingGeometry(r * 1.4, r * 2.4, 24),
      new THREE.MeshBasicMaterial({ color: 0xa84a28, side: THREE.DoubleSide })
    );
    ring.rotation.x = -Math.PI / 2;
    ring.position.set(x, yTop + 0.02, z);
    ring.renderOrder = 5;
    state.highlightGroup.add(ring);
  }

  function applyCameraPreset(preset) {
    const tr = state.regionTransform;
    if (!tr || !state.camera || !state.controls) return;
    const span = Math.max(tr.widthKm, tr.depthKm);

    if (preset === "cutaway") {
      // Low horizon angle peering right under the translucent terrain into wellbores & water table
      state.controls.target.set(0, -0.08, 0);
      state.camera.position.set(span * 0.42, -span * 0.06, span * 0.72);
    } else if (preset === "top") {
      state.controls.target.set(0, 0, 0);
      state.camera.position.set(0, span * 1.35, span * 0.14);
    } else {
      // Oblique Valley (default / reset): looking from SSW toward NNE
      state.controls.target.set(0, 0.25, 0);
      state.camera.position.set(-span * 0.52, span * 0.62, span * 0.88);
    }
    state.controls.update();
    requestRender();
  }

  function pickWellAtEvent(event) {
    if (!state.renderer || !state.camera) return null;
    const rect = state.renderer.domElement.getBoundingClientRect();
    if (!rect.width || !rect.height) return null;
    pointerNdc.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
    pointerNdc.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;

    raycaster.setFromCamera(pointerNdc, state.camera);
    const targets = [state.zoneMesh, state.satMesh, state.dryMesh].filter(Boolean);
    if (!targets.length) return null;

    const hits = raycaster.intersectObjects(targets, false);
    if (!hits.length) return null;

    const hit = hits[0];
    if (hit.object === state.zoneMesh) return state.zoneWellMap[hit.instanceId] || null;
    if (hit.object === state.satMesh) return state.satWellMap[hit.instanceId] || null;
    if (hit.object === state.dryMesh) return state.dryWellMap[hit.instanceId] || null;
    return null;
  }

  function hideHoverTip() {
    state.hoveredWell = null;
    if (els.hoverTip) {
      els.hoverTip.classList.add("is-hidden");
    }
    if (state.renderer?.domElement) {
      state.renderer.domElement.style.cursor = "";
    }
  }

  function handleCanvasHover(event) {
    const well = pickWellAtEvent(event);
    if (!well) {
      hideHoverTip();
      return;
    }
    if (state.renderer?.domElement) {
      state.renderer.domElement.style.cursor = "pointer";
    }
    if (well !== state.hoveredWell) {
      state.hoveredWell = well;
      if (els.hoverTip) {
        els.hoverTip.innerHTML = renderWellTooltipCard(well, {
          deltaWilson: true,
          fallbackLabel: "Wellbore",
        });
        els.hoverTip.classList.remove("is-hidden");
      }
    }
    positionFloatingTip(els.hoverTip, els.canvasHost, event.clientX, event.clientY);
  }

  function handleCanvasClick(event) {
    const well = pickWellAtEvent(event);
    if (well) {
      state.selectedWell = well;
      updateSelectionHighlight();
      renderInspector(well);
      requestRender();
    }
  }

  function renderInspector(w) {
    if (!els.inspBody) return;
    if (!w) {
      const reg = state.terrainData?.regions?.[state.regionId];
      els.inspBody.innerHTML = `
        <p class="micro-note" style="margin-top:0;">
          Click any 3D wellbore stem to inspect its permit record, ground &amp; bottom elevation (NAVD88 ft), static water level vs. Wilson (6,151 ft), pump depth, water-bearing zone, and rock unit.
        </p>
        ${
          reg
            ? `<div class="s3d-region-meta num">
                 <div class="kv-row"><span class="kv-k">Region</span><span class="kv-v">${esc(reg.label || areaLabel(state.regionId))}</span></div>
                 <div class="kv-row"><span class="kv-k">DEM Range</span><span class="kv-v">${fmtElev(reg.z_min_ft)} – ${fmtElev(reg.z_max_ft)}</span></div>
                 <div class="kv-row"><span class="kv-k">Water Table Coverage</span><span class="kv-v">${fmtNum(reg.wt_coverage_pct, 1)}% of grid</span></div>
                 <div class="kv-row"><span class="kv-k">Wells Shown</span><span class="kv-v">${state.filteredWells.length.toLocaleString("en-US")}</span></div>
               </div>`
            : ""
        }
        <p class="micro-note" style="margin-top:10px;">
          Tip: Try <strong>Subsurface Cutaway</strong> or slide Terrain Opacity to ~40% to see wells hanging beneath the valley floor and water table sheet.
        </p>
      `;
      return;
    }

    const deltaWilson = w.water_elev_ft != null ? w.water_elev_ft - WILSON_DATUM_FT : null;
    const groundDelta = w.ground_elev_ft != null ? w.ground_elev_ft - WILSON_DATUM_FT : null;
    const unitInfo = w.geol_symbol ? state.geolBySymbol.get(w.geol_symbol) : null;
    const rockStr = w.geol_symbol
      ? `${w.geol_symbol}${unitInfo?.name ? ` — ${unitInfo.name}` : ""}`
      : "—";

    const pumpStr =
      w.pump_depth_ft != null
        ? `${fmtNum(w.pump_depth_ft, 0)} ft bls (${fmtElev(w.pump_elev_ft)})`
        : "Not reported";
    const zoneStr =
      w.water_zone_top_ft != null && w.water_zone_bot_ft != null
        ? `${fmtNum(w.water_zone_top_ft, 0)}–${fmtNum(w.water_zone_bot_ft, 0)} ft bls`
        : "Not reported";

    els.inspBody.innerHTML = `
      <div class="s3d-sel-header">
        <span class="cs-wd-badge">${w.src === "usgs" ? "USGS GW Site" : "WSEO Permit"}</span>
        ${w.address ? `<div class="s3d-sel-address">${esc(w.address)}</div>` : ""}
        <div class="mono s3d-sel-id${w.address ? " is-sub" : ""}">${esc(w.id)}</div>
        ${w.uses ? `<div class="s3d-sel-uses">${esc(w.uses)}</div>` : ""}
      </div>
      <div class="s3d-kv-list num">
        <div class="kv-row"><span class="kv-k">Ground Elev (ASL)</span><span class="kv-v">${fmtElev(w.ground_elev_ft, 1)}</span></div>
        <div class="kv-row"><span class="kv-k">Ground vs Wilson</span><span class="kv-v">${fmtSignedFt(groundDelta)}</span></div>
        <div class="kv-row"><span class="kv-k">Total Depth</span><span class="kv-v">${w.total_depth_ft != null ? `${fmtNum(w.total_depth_ft, 1)} ft` : "—"}</span></div>
        <div class="kv-row"><span class="kv-k">Bottom Elev (ASL)</span><span class="kv-v">${fmtElev(w.bottom_elev_ft, 1)}</span></div>
        <div class="kv-row"><span class="kv-k">Static Water Level</span><span class="kv-v">${w.static_water_level_ft != null ? `${fmtNum(w.static_water_level_ft, 1)} ft bls` : "—"}</span></div>
        <div class="kv-row"><span class="kv-k">Water Elev (ASL)</span><span class="kv-v"><strong>${fmtElev(w.water_elev_ft, 1)}</strong></span></div>
        <div class="kv-row"><span class="kv-k">Water vs Wilson</span><span class="kv-v"><strong>${fmtSignedFt(deltaWilson)}</strong></span></div>
        <div class="kv-row"><span class="kv-k">Pump Depth</span><span class="kv-v">${esc(pumpStr)}</span></div>
        <div class="kv-row"><span class="kv-k">Water Zone</span><span class="kv-v">${esc(zoneStr)}</span></div>
        <div class="kv-row"><span class="kv-k">Yield</span><span class="kv-v">${w.yield_gpm != null ? `${fmtNum(w.yield_gpm, 1)} gpm` : "—"}</span></div>
        <div class="kv-row"><span class="kv-k">Rock Unit</span><span class="kv-v">${esc(rockStr)}</span></div>
        <div class="kv-row"><span class="kv-k">Aquifer Class</span><span class="kv-v">${esc(formatAquiferClass(w.aquifer_class))}</span></div>
        <div class="kv-row"><span class="kv-k">Location</span><span class="kv-v">${fmtNum(w.lat, 5)}°N, ${fmtNum(Math.abs(w.lon), 5)}°W</span></div>
      </div>
    `;
  }

  function updateHud() {
    if (!els.hud) return;
    const reg = state.terrainData?.regions?.[state.regionId];
    if (!reg) return;
    els.hud.textContent = `${reg.label || areaLabel(state.regionId)} · V:H ${state.ve}× · ${state.filteredWells.length.toLocaleString("en-US")} wells`;
    if (!state.selectedWell) {
      renderInspector(null);
    }
  }

  function updateOverlayLabels() {
    if (!state.camera || !state.regionTransform || !els.canvasHost) return;
    const w = els.canvasHost.clientWidth;
    const h = els.canvasHost.clientHeight;
    if (w < 10 || h < 10) return;

    const tr = state.regionTransform;
    for (const item of state.landmarkOverlayItems) {
      projVec.set(item.x, tr.yOf(item.elevFt) + item.stemHeightKm, item.z);
      projVec.project(state.camera);
      if (projVec.z > 1 || projVec.z < -1) {
        item.el.style.display = "none";
        continue;
      }
      const sx = Math.round((projVec.x * 0.5 + 0.5) * w);
      const sy = Math.round((-projVec.y * 0.5 + 0.5) * h) - 4;
      if (sx < -40 || sx > w + 40 || sy < -20 || sy > h + 20) {
        if (item.el.style.display !== "none") item.el.style.display = "none";
        continue;
      }
      if (item.el.style.display !== "") item.el.style.display = "";
      const nextTx = `translate(-50%, -100%) translate(${sx}px, ${sy}px)`;
      if (item.lastTx !== nextTx) {
        item.lastTx = nextTx;
        item.el.style.transform = nextTx;
      }
    }

    // Update North compass rotation from camera azimuth
    if (els.compassArrow && state.controls) {
      const dx = state.camera.position.x - state.controls.target.x;
      const dz = state.camera.position.z - state.controls.target.z;
      const azimDeg = Math.round((Math.atan2(dx, dz) * 180) / Math.PI);
      if (state.lastCompassDeg !== azimDeg) {
        state.lastCompassDeg = azimDeg;
        els.compassArrow.style.transform = `rotate(${azimDeg}deg)`;
      }
    }
  }

  function renderFrameNow() {
    if (!state.active || document.hidden) return;
    if (state.renderer && state.scene && state.camera) {
      state.renderer.render(state.scene, state.camera);
      updateOverlayLabels();
    }
  }

  function requestRender() {
    if (!state.renderer || state.rafId !== null || !state.active || document.hidden) return;
    state.rafId = requestAnimationFrame(() => {
      state.rafId = null;
      renderFrameNow();
    });
  }

  function stopLoop() {
    cancelPendingHover();
    if (state.rafId !== null) {
      cancelAnimationFrame(state.rafId);
      state.rafId = null;
    }
  }

  async function init() {
    if (state.initialized || state.loading) return;
    state.loading = true;
    rootEl.innerHTML = `<p class="micro-note">Loading 3D terrain DEM grids, water table surface, and 5,847 wellbores…</p>`;
    try {
      const [terrainData, wells3dRaw] = await Promise.all([loadTerrain3d(), loadWells3d()]);
      state.terrainData = terrainData;
      state.allWells = unpackWells3dRows(wells3dRaw);
      state.geolBySymbol.clear();
      for (const item of terrainData?.geol_palette || wells3dRaw?.geol_palette || []) {
        if (item?.symbol && !state.geolBySymbol.has(item.symbol)) {
          state.geolBySymbol.set(item.symbol, item);
        }
      }

      renderShell();
      const ok = initThree();
      state.initialized = true;
      if (ok) {
        loadRegionScene(state.regionId);
        resizeRenderer(true);
        if (state.active) requestRender();
      }
    } catch (err) {
      rootEl.innerHTML = `<div class="empty-state"><p>Unable to load 3D subsurface scene (${esc(err.message)}).</p></div>`;
    } finally {
      state.loading = false;
    }
  }

  function setActive(isActive) {
    state.active = Boolean(isActive);
    if (state.active) {
      if (state.initialized) {
        requestAnimationFrame(() => {
          resizeRenderer(true);
          requestRender();
        });
      }
    } else {
      cancelPendingHover();
      hideHoverTip();
      stopLoop();
    }
  }

  function destroy() {
    stopLoop();
    document.removeEventListener("visibilitychange", onVisibilityChange);
    if (state.resizeObserver) {
      state.resizeObserver.disconnect();
      state.resizeObserver = null;
    }
    clearRegionScene();
    if (state.controls) {
      state.controls.dispose();
      state.controls = null;
    }
    if (state.renderer) {
      state.renderer.dispose();
      state.renderer = null;
    }
    state.initialized = false;
  }

  return {
    init,
    setActive,
    destroy,
  };
}
