#!/usr/bin/env node
// Node.js ESM verification harness for static/flow_model.js
// Usage:
//   node tests/flow_model_node_test.mjs          # runs unit + synthetic tests, plus real data tests if data/flow_field.bin exists
//   node tests/flow_model_node_test.mjs --real   # requires real data/flow_field.bin and runs full real-data assertions

import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import {
  M_TO_FT,
  DEFAULT_CONTAMINANTS,
  DEFAULT_STREAM_REGIMES,
  FLOW_CADENCE_STOPS,
  FLOW_TIMELINE_SEGMENTS,
  FLOW_TIMELINE_TICKS,
  sliderToDays,
  daysToSlider,
  advancePlaybackDays,
  getCadenceAdjacentDay,
  formatFlowTimeLabel,
  formatStreamDischargeSummary,
  createFlowField,
  createPlumeSimulation,
  buildDrinkingWellIndex,
  evaluateImpactedWells,
  createFlowStore,
  mulberry32,
} from "../static/flow_model.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT_DIR = path.resolve(__dirname, "..");
const DATA_DIR = path.join(ROOT_DIR, "data");
const REAL_BIN_PATH = path.join(DATA_DIR, "flow_field.bin");
const REAL_META_PATH = path.join(DATA_DIR, "flow_field_meta.json");
const WELLS_3D_PATH = path.join(DATA_DIR, "wells_3d.json");
const PRESETS_PATH = path.join(DATA_DIR, "cross_sections_presets.json");

const REQUIRE_REAL = process.argv.includes("--real");

let passed = 0;
let failed = 0;

function test(name, fn) {
  try {
    fn();
    passed++;
    console.log(`  PASS  ${name}`);
  } catch (err) {
    failed++;
    console.error(`  FAIL  ${name}`);
    console.error(`        ${err.stack || err.message}`);
  }
}

function buffersEqual(a, b) {
  if (a.length !== b.length) return false;
  const ua = new Uint8Array(a.buffer, a.byteOffset, a.byteLength);
  const ub = new Uint8Array(b.buffer, b.byteOffset, b.byteLength);
  for (let i = 0; i < ua.length; i++) {
    if (ua[i] !== ub[i]) return false;
  }
  return true;
}

/**
 * Build a realistic synthetic 560x430 (2,167,200 B) binary flow field matching
 * the exact Worker 1 binary contract, centered over Jackson Hole valley corridors
 * around Wilson, Teton Village, Hoback, Pub Place, and Mogul.
 */
function buildSyntheticFlowFixture() {
  const nx = 560;
  const ny = 430;
  const bbox = [-111.06, 43.25, -110.50, 43.68];
  const dx = 0.001;
  const dy = 0.001;
  const cells = nx * ny;
  const totalBytes = cells * 2 * 4 + cells; // 2,167,200

  assert.equal(totalBytes, 2167200);

  const meta = {
    version: 1,
    nx,
    ny,
    bbox,
    dx_deg: dx,
    dy_deg: dy,
    row_order: "north_to_south",
    col_order: "west_to_east",
    registration: "cell_center",
    endianness: "little",
    layers: [
      { name: "vx_cm_day", dtype: "int16", scale: 100.0, byte_offset: 0, byte_length: cells * 2 },
      { name: "vy_cm_day", dtype: "int16", scale: 100.0, byte_offset: cells * 2, byte_length: cells * 2 },
      { name: "wt_ft_x2", dtype: "uint16", scale: 2.0, byte_offset: cells * 4, byte_length: cells * 2 },
      { name: "vadose_ft_x4", dtype: "uint16", scale: 4.0, byte_offset: cells * 6, byte_length: cells * 2 },
      { name: "geol_class", dtype: "uint8", scale: 1.0, byte_offset: cells * 8, byte_length: cells },
    ],
  };

  // Add a 16-byte leading padding to also test non-zero byteOffset views!
  const backing = new ArrayBuffer(totalBytes + 16);
  const viewBytes = new Uint8Array(backing, 16, totalBytes);
  const vx = new Int16Array(backing, 16 + 0, cells);
  const vy = new Int16Array(backing, 16 + cells * 2, cells);
  const wt = new Uint16Array(backing, 16 + cells * 4, cells);
  const vad = new Uint16Array(backing, 16 + cells * 6, cells);
  const geol = new Uint8Array(backing, 16 + cells * 8, cells);

  const [west, , , north] = bbox;

  // Populate an active valley corridor spanning Teton Village -> Wilson -> Jackson -> South Park -> Hoback
  // Leaving western Teton Pass (< -110.94) and eastern Gros Ventre (> -110.68) masked (0).
  for (let r = 0; r < ny; r++) {
    const lat = north - (r + 0.5) * dy;
    for (let c = 0; c < nx; c++) {
      const lon = west + (c + 0.5) * dx;
      const inValley = lon >= -110.92 && lon <= -110.70 && lat >= 43.29 && lat <= 43.62;
      if (!inValley) continue;

      const idx = r * nx + c;

      // Synthetic valley flow: generally SE/S down-valley (~4.0 m/day east, ~-3.5 m/day south -> ~17.5 ft/day)
      // At Wilson (-110.8755, 43.4998): flow ESE toward Fish Creek / Snake River (~18 ft/day, vadose ~10 ft)
      let vxM = 3.6;
      let vyM = -3.0;
      let wtFt = 6140.0 + (lat - 43.50) * 800.0 - (lon + 110.88) * 180.0;
      let vadFt = 10.0;
      let cls = 1;

      if (lat < 43.36) {
        // Hoback area: flow WSW/S toward Hoback/Snake confluence, slightly deeper vadose
        vxM = -1.5;
        vyM = -3.8;
        wtFt = 5955.0 + (lat - 43.326) * 500.0;
        vadFt = 14.0;
        cls = 2;
      } else if (lon > -110.80 && lat > 43.46 && lat < 43.50) {
        // Jackson / Mogul: shallow water table (3.5 ft vadose) flowing SW toward Flat Creek
        vxM = -2.2;
        vyM = -2.8;
        wtFt = 6235.0;
        vadFt = 3.5;
        cls = 1;
      } else if (lon < -110.89) {
        // Fan deposits on western margin (class 3)
        vxM = 2.0;
        vyM = -1.2;
        vadFt = 22.0;
        cls = 3;
      }

      vx[idx] = Math.round(vxM * 100);
      vy[idx] = Math.round(vyM * 100);
      wt[idx] = Math.round(wtFt * 2);
      vad[idx] = Math.round(vadFt * 4);
      geol[idx] = cls;
    }
  }

  return { meta, bufferView: viewBytes };
}

// ============================================================================
console.log("\n=== Suite 1: Core Binary Contract, Sampler, Transect & Synthetic Physics ===");
// ============================================================================

const synth = buildSyntheticFlowFixture();
const synthField = createFlowField(synth.meta, synth.bufferView);

test("createFlowField parses non-zero byteOffset view & dimensions", () => {
  assert.equal(synthField.nx, 560);
  assert.equal(synthField.ny, 430);
  assert.ok(synthField.activeCount > 50000, "expected large active valley count");
});

test("sampleAt returns active:false outside bbox and in masked uplands", () => {
  assert.equal(synthField.sampleAt(-112.0, 43.5).active, false);
  assert.equal(synthField.sampleAt(-110.8, 44.0).active, false);
  assert.equal(synthField.sampleAt(-110.96, 43.50).active, false); // Teton Pass masked
  assert.equal(synthField.sampleAt(-110.60, 43.50).active, false); // Eastern uplands masked
  assert.equal(synthField.sampleAt(NaN, 43.5).active, false);
});

test("sampleAt bilinearly interpolates values and computes exact compass azimuth", () => {
  // Small 4x4 micro-grid to check exact bilinear math & 4 cardinal azimuths
  const nx = 4;
  const ny = 4;
  const cells = nx * ny;
  const buf = new ArrayBuffer(cells * 9);
  const vx = new Int16Array(buf, 0, cells);
  const vy = new Int16Array(buf, cells * 2, cells);
  const wt = new Uint16Array(buf, cells * 4, cells);
  const vad = new Uint16Array(buf, cells * 6, cells);
  const geol = new Uint8Array(buf, cells * 8, cells);
  const meta = { nx, ny, bbox: [0, 0, 4, 4], dx_deg: 1, dy_deg: 1 };

  // Cell (r=0,c=0) center=(0.5, 3.5): East (+2 m/day, 0) => azimuth 90
  // Cell (r=0,c=1) center=(1.5, 3.5): North (0, +2 m/day) => azimuth 0
  // Cell (r=1,c=0) center=(0.5, 2.5): South (0, -2 m/day) => azimuth 180
  // Cell (r=1,c=1) center=(1.5, 2.5): West (-2 m/day, 0) => azimuth 270
  const setCell = (r, c, vxM, vyM, wtFt, vadFt, g) => {
    const i = r * nx + c;
    vx[i] = Math.round(vxM * 100);
    vy[i] = Math.round(vyM * 100);
    wt[i] = Math.round(wtFt * 2);
    vad[i] = Math.round(vadFt * 4);
    geol[i] = g;
  };
  setCell(0, 0, 2, 0, 6000, 10, 1);
  setCell(0, 1, 0, 2, 6020, 14, 2);
  setCell(1, 0, 0, -2, 6040, 18, 1);
  setCell(1, 1, -2, 0, 6060, 22, 2);

  const mf = createFlowField(meta, buf);
  const sE = mf.sampleAt(0.5, 3.5);
  assert.equal(sE.active, true);
  assert.ok(Math.abs(sE.azimuthDeg - 90) < 1e-6);
  assert.ok(Math.abs(sE.speedMDay - 2.0) < 1e-6);
  assert.ok(Math.abs(sE.speedFtDay - 2.0 * M_TO_FT) < 1e-5);
  assert.ok(Math.abs(sE.wtFt - 6000) < 1e-6);
  assert.ok(Math.abs(sE.vadoseFt - 10) < 1e-6);
  assert.ok(Math.abs(sE.groundFt - 6010) < 1e-6);

  assert.ok(Math.abs(mf.sampleAt(1.5, 3.5).azimuthDeg - 0) < 1e-6);
  assert.ok(Math.abs(mf.sampleAt(0.5, 2.5).azimuthDeg - 180) < 1e-6);
  assert.ok(Math.abs(mf.sampleAt(1.5, 2.5).azimuthDeg - 270) < 1e-6);

  // Midpoint between (0,0) and (0,1) at (1.0, 3.5): vx=1, vy=1 => azimuth 45, wt=6010, vad=12
  const sMid = mf.sampleAt(1.0, 3.5);
  assert.equal(sMid.active, true);
  assert.ok(Math.abs(sMid.vxMDay - 1.0) < 1e-6);
  assert.ok(Math.abs(sMid.vyMDay - 1.0) < 1e-6);
  assert.ok(Math.abs(sMid.azimuthDeg - 45) < 1e-6);
  assert.ok(Math.abs(sMid.wtFt - 6010) < 1e-6);
  assert.ok(Math.abs(sMid.vadoseFt - 12) < 1e-6);

  // Midpoint of all 4 at (1.0, 3.0): wt=6030, vad=16, vx=0, vy=0
  const sCenter = mf.sampleAt(1.0, 3.0);
  assert.equal(sCenter.active, true);
  assert.ok(Math.abs(sCenter.wtFt - 6030) < 1e-6);
  assert.ok(Math.abs(sCenter.vadoseFt - 16) < 1e-6);
  assert.ok(Math.abs(sCenter.vxMDay) < 1e-6);
  assert.ok(Math.abs(sCenter.vyMDay) < 1e-6);
});

test("sampleActiveRandom returns active viewport samples and null in masked box", () => {
  const rng = mulberry32(12345);
  const subBox = [-110.89, 43.48, -110.85, 43.52];
  for (let i = 0; i < 20; i++) {
    const pt = synthField.sampleActiveRandom(rng, subBox);
    assert.ok(pt && pt.active, "expected active sample in Wilson sub-box");
    assert.ok(pt.lon >= subBox[0] && pt.lon <= subBox[2]);
    assert.ok(pt.lat >= subBox[1] && pt.lat <= subBox[3]);
  }
  const empty = synthField.sampleActiveRandom(rng, [-111.05, 43.45, -110.95, 43.55]);
  assert.equal(empty, null);
});

test("sampleTransectFlow projects parallel and cross velocity accurately on real preset profile", () => {
  const presets = JSON.parse(fs.readFileSync(PRESETS_PATH, "utf8"));
  const wilsonPreset = presets.presets[0];
  const samples = synthField.sampleTransectFlow(wilsonPreset.profile);
  assert.equal(samples.length, wilsonPreset.profile.lon.length);

  const activeSamples = samples.filter((s) => s.active);
  assert.ok(activeSamples.length > 50, "expected active samples along Wilson W->E transect");
  for (const s of activeSamples) {
    // Wilson transect runs nearly due W->E, synthetic flow has vx=+3.6, vy=-3.0
    assert.ok(s.vParallelMDay > 1.0, `expected positive eastward parallel flow, got ${s.vParallelMDay}`);
    assert.ok(Math.abs(s.vParallelFtDay - s.vParallelMDay * M_TO_FT) < 1e-6);
    assert.ok(Math.abs(Math.hypot(s.vParallelMDay, s.vCrossMDay) - s.speedMDay) < 1e-4);
  }
});

test("createPlumeSimulation rejects out-of-domain point cleanly", () => {
  const sim = createPlumeSimulation(synthField, { lon: -110.96, lat: 43.50 });
  assert.equal(sim.valid, false);
  assert.equal(sim.reason, "Selected point is outside the modeled valley aquifer domain");
  const f = sim.getFrameAtDay(365);
  assert.equal(f.valid, false);
  assert.equal(f.count, 0);
});

test("Synthetic plume scrubbing 0 -> 365 -> 0 -> 365 is bit-identical and fast", () => {
  const sim = createPlumeSimulation(synthField, {
    lon: -110.8755,
    lat: 43.4998,
    releaseLevel: "surface_4ft",
    contaminantId: "nitrate",
  });
  assert.equal(sim.valid, true);
  assert.equal(sim.numParticles, 360);
  assert.equal(sim.snapshotDays[0], 0);
  assert.equal(sim.snapshotDays[sim.snapshotDays.length - 1], 1825);
  assert.equal(sim.source.initialPhase, 0, "Wilson 10 ft vadose starts in vadose phase");

  const f0a = sim.getFrameAtDay(0);
  const f365a = sim.getFrameAtDay(365);
  const f0b = sim.getFrameAtDay(0);
  const f365b = sim.getFrameAtDay(365);

  assert.ok(buffersEqual(f0a.particles, f0b.particles), "day 0 must be bit-identical");
  assert.ok(buffersEqual(f365a.particles, f365b.particles), "day 365 must be bit-identical");
  assert.deepEqual(f365a.stats, f365b.stats);
  assert.ok(f365a.stats.meanTravelM > 500, `expected substantial travel by day 365, got ${f365a.stats.meanTravelM}`);
  assert.ok(f365a.stats.centerLon > -110.8755 && f365a.stats.centerLat < 43.4998, "plume moved ESE down-gradient");
  assert.ok(f365a.stats.medianBreakthroughDay !== null && f365a.stats.medianBreakthroughDay > 0);
  assert.ok(Math.abs(f365a.stats.meanMass - 0.68) < 0.03, `expected conservative nitrate ~0.68 after 6ft vadose atten, got ${f365a.stats.meanMass}`);

  // Scrubbing speed check
  const t0 = performance.now();
  for (let d = 0; d <= 1825; d += 17) sim.getFrameAtDay(d);
  const avgMs = (performance.now() - t0) / 108;
  assert.ok(avgMs < 2.0, `expected <2ms per frame scrub, got ${avgMs.toFixed(3)}ms`);
});

test("Synthetic contaminant physics: E. coli decays, Phosphorus retards, Benzene stays shallow", () => {
  const base = { lon: -110.8755, lat: 43.4998, releaseLevel: "surface_4ft" };
  const simN = createPlumeSimulation(synthField, { ...base, contaminantId: "nitrate" });
  const simE = createPlumeSimulation(synthField, { ...base, contaminantId: "ecoli" });
  const simP = createPlumeSimulation(synthField, { ...base, contaminantId: "phosphorus" });
  const simB = createPlumeSimulation(synthField, { ...base, contaminantId: "benzene", releaseLevel: "water_table" });

  const fN = simN.getFrameAtDay(365);
  const fE = simE.getFrameAtDay(365);
  const fP = simP.getFrameAtDay(365);
  const fB = simB.getFrameAtDay(365);

  assert.ok(fE.stats.meanMass < fN.stats.meanMass * 0.05, `E. coli (${fE.stats.meanMass}) should decay strongly vs Nitrate (${fN.stats.meanMass})`);
  assert.ok(fP.stats.meanTravelM < fN.stats.meanTravelM * 0.45, `Phosphorus (${fP.stats.meanTravelM}m) should be strongly retarded vs Nitrate (${fN.stats.meanTravelM}m)`);
  assert.ok(fB.stats.meanMass < 0.6 && fB.stats.meanMass > 0.05, `Benzene (${fB.stats.meanMass}) should show moderate biodegradation`);

  // Check benzene upper-aquifer bound (wt - 45 ft <= z <= wt - 0.2 ft)
  for (let i = 0; i < fB.count; i++) {
    const off = i * 5;
    if (fB.particles[off + 4] !== 1) continue;
    const s = synthField.sampleAt(fB.particles[off], fB.particles[off + 1]);
    if (!s.active) continue;
    const z = fB.particles[off + 2];
    assert.ok(z <= s.wtFt + 0.5, `benzene z=${z} exceeded wt=${s.wtFt}`);
    assert.ok(z >= s.wtFt - 46.5, `benzene z=${z} sank below wt-45 (${s.wtFt - 45})`);
  }
});

test("Release levels: shallow water table starts saturated; deep_custom travels slower than shallow", () => {
  // Mogul in synthetic grid has vadose = 3.5 ft <= 4.0 => surface_4ft starts directly in phase 1
  const simShallow = createPlumeSimulation(synthField, {
    lon: -110.7624,
    lat: 43.4820,
    releaseLevel: "surface_4ft",
    contaminantId: "nitrate",
  });
  assert.equal(simShallow.source.initialPhase, 1);
  assert.equal(simShallow.getFrameAtDay(0).stats.saturatedCount, 360);

  // Deep vs shallow comparison at Wilson
  const simWT = createPlumeSimulation(synthField, {
    lon: -110.8755,
    lat: 43.4998,
    releaseLevel: "water_table",
    contaminantId: "nitrate",
  });
  const simDeep = createPlumeSimulation(synthField, {
    lon: -110.8755,
    lat: 43.4998,
    releaseLevel: "deep_custom",
    customDepthFt: 140,
    contaminantId: "nitrate",
  });
  assert.ok(
    simDeep.getFrameAtDay(365).stats.meanTravelM < simWT.getFrameAtDay(365).stats.meanTravelM * 0.85,
    "deep plume should travel slower due to depth velocity attenuation"
  );
});

test("buildDrinkingWellIndex + evaluateImpactedWells works on real wells_3d.json and filters vertically", () => {
  const wells3d = JSON.parse(fs.readFileSync(WELLS_3D_PATH, "utf8"));
  const wellIndex = buildDrinkingWellIndex(wells3d);
  // Reflects 14 removed out-of-county WSEO PLSS typo wells (5,861 -> 5,847 total; 2,887 -> 2,879 DOM/MUN/PUB).
  assert.equal(wellIndex.count, 2879, `expected 2879 DOM/MUN/PUB wells, got ${wellIndex.count}`);

  // Synthetic well vertical filtering test: 1 shallow well + 1 deep-only well at exact same downgradient spot
  const sim = createPlumeSimulation(synthField, {
    lon: -110.8755,
    lat: 43.4998,
    releaseLevel: "water_table",
    contaminantId: "nitrate",
  });
  const f180 = sim.getFrameAtDay(180);
  const cLon = f180.stats.centerLon;
  const cLat = f180.stats.centerLat;
  const sC = synthField.sampleAt(cLon, cLat);

  const syntheticWellIdx = buildDrinkingWellIndex([
    {
      id: "SHALLOW_DOM",
      lon: cLon,
      lat: cLat,
      uses: "DOM_GW",
      address: "Shallow Test Well",
      ground_elev_ft: sC.groundFt,
      water_elev_ft: sC.wtFt,
      bottom_elev_ft: sC.wtFt - 45,
      zone_top_elev_ft: sC.wtFt,
      zone_bot_elev_ft: sC.wtFt - 40,
    },
    {
      id: "DEEP_CONFINED_DOM",
      lon: cLon,
      lat: cLat,
      uses: "DOM_GW",
      address: "Deep Confined Test Well",
      ground_elev_ft: sC.groundFt,
      water_elev_ft: sC.wtFt,
      bottom_elev_ft: sC.wtFt - 320,
      zone_top_elev_ft: sC.wtFt - 260,
      zone_bot_elev_ft: sC.wtFt - 320,
    },
    {
      id: "IRRIGATION_ONLY",
      lon: cLon,
      lat: cLat,
      uses: "IRR_GW",
      address: "Non-drinking Irrigation Well",
      ground_elev_ft: sC.groundFt,
      water_elev_ft: sC.wtFt,
      bottom_elev_ft: sC.wtFt - 40,
      zone_top_elev_ft: sC.wtFt,
      zone_bot_elev_ft: sC.wtFt - 40,
    },
  ]);

  assert.equal(syntheticWellIdx.count, 2, "IRR_GW must be excluded from drinking-water index");
  const impact = evaluateImpactedWells(syntheticWellIdx, sim, 365);
  assert.equal(impact.count, 1, "only the shallow overlapping well should be intercepted");
  assert.equal(impact.wells[0].id, "SHALLOW_DOM");
  assert.equal(impact.wells[0].depthOverlap, true);
  assert.ok(impact.wells[0].firstArrivalDay <= 195);
  assert.ok(impact.wells[0].peakRelConcPct > 5);

  // Also test on real 2,887 Jackson Hole wells at Wilson
  const realWilsonImpact = evaluateImpactedWells(wellIndex, sim, 730);
  assert.ok(realWilsonImpact.count > 0, `expected downgradient real Wilson drinking wells, got ${realWilsonImpact.count}`);
  for (let i = 1; i < realWilsonImpact.wells.length; i++) {
    assert.ok(
      realWilsonImpact.wells[i].firstArrivalDay >= realWilsonImpact.wells[i - 1].firstArrivalDay,
      "impacted wells must be sorted by firstArrivalDay ascending"
    );
  }
});

test("createFlowStore pub-sub, applyScenario, dropAt, and unsubscribe", () => {
  const store = createFlowStore(synth.meta);
  const init = store.getState();
  assert.equal(init.streamlinesEnabled, false);
  assert.equal(init.plumeEnabled, false);
  assert.equal(init.scenarioId, "wilson_septic");
  assert.equal(init.contaminantId, "nitrate");
  assert.equal(init.timeDays, 365);

  const events = [];
  const unsub = store.subscribe((next, prev, keys) => {
    events.push({ next, prev, keys });
  });

  store.setState({ streamlinesEnabled: true, timeDays: 9999 });
  assert.equal(events.length, 1);
  assert.equal(store.getState().timeDays, 1825, "timeDays clamped to max 1825");

  // No-op setState does not notify
  store.setState({ streamlinesEnabled: true });
  assert.equal(events.length, 1);

  assert.equal(store.applyScenario("hoback_septic"), true);
  assert.equal(store.getState().scenarioId, "hoback_septic");
  assert.equal(store.getState().plumeEnabled, true);

  store.dropAt(-110.87, 43.50, { contaminantId: "ecoli" });
  assert.equal(store.getState().scenarioId, "custom");
  assert.equal(store.getState().contaminantId, "ecoli");

  unsub();
  store.setState({ playing: true });
  assert.equal(events.length, 3, "unsubscribed listener must not fire");
});

test("Multi-scale timeline helpers, snapshot cadence, and store scenario registration", () => {
  assert.equal(DEFAULT_CONTAMINANTS.ecoli.halfLifeDays, 14.0);
  assert.equal(Object.keys(DEFAULT_STREAM_REGIMES).length, 9);
  assert.equal(FLOW_TIMELINE_SEGMENTS.length, 4);
  assert.equal(FLOW_TIMELINE_TICKS.length, 7);

  // Exact piecewise segment anchors
  assert.ok(Math.abs(sliderToDays(0) - 0) < 1e-6);
  assert.ok(Math.abs(sliderToDays(0.28) - 7) < 1e-6);
  assert.ok(Math.abs(sliderToDays(0.50) - 30) < 1e-6);
  assert.ok(Math.abs(sliderToDays(0.82) - 365) < 1e-6);
  assert.ok(Math.abs(sliderToDays(1.0) - 1825) < 1e-6);

  // Round-trip accuracy across all cadence stops
  for (const d of FLOW_CADENCE_STOPS) {
    const u = daysToSlider(d);
    const dBack = sliderToDays(u);
    assert.ok(Math.abs(dBack - d) < 1e-6, `round-trip mismatch at day ${d}: u=${u}, dBack=${dBack}`);
  }

  // Monotonic playback advancement across scale boundaries
  let t = 0;
  for (let step = 0; step < 36; step++) {
    const next = advancePlaybackDays(t, 1.0, 1, 36);
    assert.ok(next > t || t === 1825, `playback did not advance from ${t} to ${next}`);
    t = next;
  }
  assert.ok(Math.abs(t - 1825) < 1e-3, `36s at 1x should reach 1825d, got ${t}`);

  // Cadence step navigation
  assert.equal(getCadenceAdjacentDay(0, 1), 1);
  assert.equal(getCadenceAdjacentDay(7, 1), 14);
  assert.equal(getCadenceAdjacentDay(30, 1), 60);
  assert.equal(getCadenceAdjacentDay(365, 1), 730);
  assert.equal(getCadenceAdjacentDay(730, -1), 365);
  assert.equal(getCadenceAdjacentDay(0, -1), 0);

  // Human-readable time labels
  assert.equal(formatFlowTimeLabel(0), "Day 0");
  assert.equal(formatFlowTimeLabel(3), "Day 3");
  assert.ok(formatFlowTimeLabel(7).includes("7"));
  assert.ok(formatFlowTimeLabel(30).includes("30"));
  assert.ok(formatFlowTimeLabel(365).includes("Year 1"));
  assert.ok(formatFlowTimeLabel(1825).includes("Year 5"));

  // Multi-scale default snapshot schedule on synthetic simulation
  const sim = createPlumeSimulation(synthField, {
    lon: -110.8755,
    lat: 43.4998,
    releaseLevel: "surface_4ft",
    contaminantId: "nitrate",
  });
  const snapSet = new Set(sim.snapshotDays);
  for (const stop of FLOW_CADENCE_STOPS) {
    assert.ok(snapSet.has(stop), `missing cadence stop ${stop} in default snapshotDays`);
  }
  for (let i = 1; i < sim.snapshotDays.length; i++) {
    assert.ok(
      sim.snapshotDays[i] - sim.snapshotDays[i - 1] <= 15,
      `snapshot gap exceeded 15d between ${sim.snapshotDays[i - 1]} and ${sim.snapshotDays[i]}`
    );
  }
  const f7 = sim.getFrameAtDay(7);
  assert.equal(f7.stride, 5);
  assert.ok(f7.streamCodes instanceof Uint8Array);
  assert.equal(f7.streamCodes.length, sim.numParticles);

  // flowStore.registerScenarios & applyScenarioConfig
  const store = createFlowStore(synth.meta);
  assert.equal(store.getScenarios().length, 6);
  store.registerScenarios([
    {
      id: "custom_extra",
      label: "Custom Extra",
      lon: -110.795,
      lat: 43.455,
      default_contaminant: "phosphorus",
      default_release_level: "deep_custom",
      default_depth_ft: 30,
      default_days: 180,
    },
  ]);
  assert.equal(store.getScenarios().length, 7);
  assert.equal(store.applyScenario("custom_extra"), true);
  assert.equal(store.getState().contaminantId, "phosphorus");
  assert.equal(store.getState().timeDays, 180);
  assert.equal(
    store.applyScenarioConfig({
      id: "ad_hoc_cfg",
      lon: -110.83946,
      lat: 43.52522,
      default_contaminant: "nitrate",
      default_release_level: "deep_custom",
      default_depth_ft: 25,
      default_days: 730,
    }),
    true
  );
  assert.equal(store.getState().scenarioId, "ad_hoc_cfg");
  assert.equal(store.getState().timeDays, 730);
});

// ============================================================================
// Suite 2: Real flow_field.bin + flow_field_meta.json + wells_3d.json
// ============================================================================

const hasRealData = fs.existsSync(REAL_BIN_PATH) && fs.existsSync(REAL_META_PATH);

if (REQUIRE_REAL && !hasRealData) {
  console.error(`\nFAIL: --real specified, but ${REAL_BIN_PATH} or ${REAL_META_PATH} does not exist.`);
  process.exit(1);
}

if (hasRealData) {
  console.log("\n=== Suite 2: Real data/flow_field.bin + data/wells_3d.json Integration ===");

  const realMeta = JSON.parse(fs.readFileSync(REAL_META_PATH, "utf8"));
  const realBuf = fs.readFileSync(REAL_BIN_PATH);
  const realField = createFlowField(realMeta, realBuf);
  const wells3d = JSON.parse(fs.readFileSync(WELLS_3D_PATH, "utf8"));
  const wellIndex = buildDrinkingWellIndex(wells3d);

  test("Real flow_field.bin metadata, store scenarios & Wilson sampleAt checks", () => {
    assert.equal(realBuf.byteLength, 2408000);
    const store = createFlowStore(realMeta);
    assert.equal(store.getScenarios().length, 6);
    assert.equal(store.getContaminants().length, 5);
    assert.equal(store.applyScenario("hoback_septic"), true);
    assert.equal(store.getState().lon, -110.7295);

    const sW = realField.sampleAt(-110.8755, 43.4998);
    console.log(
      `        Wilson sample: active=${sW.active}, speed=${sW.speedFtDay?.toFixed(2)} ft/d, ` +
        `az=${sW.azimuthDeg?.toFixed(1)}°, wt=${sW.wtFt?.toFixed(1)} ft, vadose=${sW.vadoseFt?.toFixed(2)} ft, ` +
        `class=${sW.geolClass} (${sW.classLabel}), streamCode=${sW.streamCode}`
    );
    assert.equal(sW.active, true);
    assert.equal(typeof sW.streamCode, "number");
    assert.equal(typeof sW.streamGaining, "boolean");
    assert.ok(sW.vadoseFt >= 6 && sW.vadoseFt <= 16, `Wilson vadoseFt=${sW.vadoseFt} out of expected 6-16 ft range`);
    assert.ok(sW.speedFtDay >= 5 && sW.speedFtDay <= 50, `Wilson speedFtDay=${sW.speedFtDay} out of expected 5-50 ft/d range`);
  });

  test("Real 6 Jackson Hole scenarios move realistically, compute fast & scrub bit-identically", () => {
    const sites = realMeta.release_scenarios.map((s) => ({
      id: s.id,
      name: s.short_label || s.label,
      lon: s.lon,
      lat: s.lat,
      releaseLevel: s.default_release_level || "surface_4ft",
      customDepthFt: s.default_depth_ft || 25,
    }));
    assert.equal(sites.length, 6);

    for (const site of sites) {
      const sim = createPlumeSimulation(realField, {
        lon: site.lon,
        lat: site.lat,
        releaseLevel: site.releaseLevel,
        customDepthFt: site.customDepthFt,
        contaminantId: "nitrate",
      });
      assert.equal(sim.valid, true, `${site.name} should be inside modeled aquifer`);

      const f0a = sim.getFrameAtDay(0);
      const f365a = sim.getFrameAtDay(365);
      const f0b = sim.getFrameAtDay(0);
      const f365b = sim.getFrameAtDay(365);
      assert.ok(buffersEqual(f0a.particles, f0b.particles), `${site.name} day 0 scrub bit-identical`);
      assert.ok(buffersEqual(f365a.particles, f365b.particles), `${site.name} day 365 scrub bit-identical`);
      const minExpectedM = f365a.stats.streamDischargedPct >= 90 ? 100 : 200;
      assert.ok(
        f365a.stats.meanTravelM > minExpectedM,
        `${site.name} should travel >${minExpectedM}m in 365d (got ${f365a.stats.meanTravelM.toFixed(1)}m)`
      );

      console.log(
        `        ${site.name}: compute=${sim.computeMs.toFixed(1)}ms, 365d meanTravel=${f365a.stats.meanTravelM.toFixed(0)}m, ` +
          `p90=${f365a.stats.p90TravelM.toFixed(0)}m, streamCap=${f365a.stats.streamDischargedPct.toFixed(1)}%, ` +
          `underflow=${f365a.stats.underflowPct.toFixed(1)}%, meanMass=${f365a.stats.meanMass.toFixed(3)}`
      );
    }
  });

  test("Real Layer 5 stream-capture physics: Wilson shallow vs deep, Hoback, Mogul, Moose losing reach", () => {
    // 1. Wilson shallow (4 ft) vs deep (60 ft): shallow captured by Fish Creek, deep underflows
    const simWilson4 = createPlumeSimulation(realField, {
      lon: -110.8755,
      lat: 43.4998,
      releaseLevel: "surface_4ft",
      customDepthFt: 4,
      contaminantId: "nitrate",
    });
    const simWilson60 = createPlumeSimulation(realField, {
      lon: -110.8755,
      lat: 43.4998,
      releaseLevel: "deep_custom",
      customDepthFt: 60,
      contaminantId: "nitrate",
    });
    const w4Y1 = simWilson4.getFrameAtDay(365);
    const w60Y1 = simWilson60.getFrameAtDay(365);
    const w4Fish = w4Y1.stats.byStream.find((s) => s.id === "fish_creek")?.pct || 0;
    const w60Fish = w60Y1.stats.byStream.find((s) => s.id === "fish_creek")?.pct || 0;
    assert.ok(w4Fish > 45, `Wilson 4ft should have >45% Fish Creek capture, got ${w4Fish}%`);
    assert.ok(w60Fish < w4Fish * 0.6, `Wilson 60ft Fish Creek capture (${w60Fish}%) should be substantially lower than 4ft (${w4Fish}%)`);
    assert.ok(w60Y1.stats.underflowPct > 60, `Wilson 60ft should have >60% underflow, got ${w60Y1.stats.underflowPct}%`);
    assert.ok(formatStreamDischargeSummary(w4Y1.stats, simWilson4.source).includes("Fish Creek"));

    // 2. Hoback septic bench -> Snake River terminal sink capture
    const simHoback = createPlumeSimulation(realField, {
      lon: -110.7295,
      lat: 43.3245,
      releaseLevel: "surface_4ft",
      contaminantId: "nitrate",
    });
    const hobY1 = simHoback.getFrameAtDay(365);
    const hobSnake = hobY1.stats.byStream.find((s) => s.id === "snake_river")?.pct || 0;
    assert.ok(hobSnake > 80, `Hoback septic should discharge >80% to Snake River, got ${hobSnake}%`);

    // 3. Mogul benzene -> gaining Flat Creek capture
    const simMogul = createPlumeSimulation(realField, {
      lon: -110.76298,
      lat: 43.48271,
      releaseLevel: "water_table",
      contaminantId: "benzene",
    });
    const mogY1 = simMogul.getFrameAtDay(365);
    const mogFlat = mogY1.stats.byStream.find((s) => s.id === "flat_creek")?.pct || 0;
    assert.ok(mogFlat > 80, `Mogul benzene should discharge >80% to Flat Creek, got ${mogFlat}%`);

    // 4. Moose losing reach (streamCode === 6): 0% stream capture
    const sMoose = realField.sampleAt(-110.7115, 43.6595);
    assert.equal(sMoose.active, true);
    assert.equal(sMoose.streamCode, 6);
    assert.equal(sMoose.streamGaining, false);
    const simMoose = createPlumeSimulation(realField, {
      lon: -110.7115,
      lat: 43.6595,
      releaseLevel: "water_table",
      contaminantId: "nitrate",
    });
    const mooseY1 = simMoose.getFrameAtDay(365);
    assert.equal(mooseY1.stats.streamDischargedCount, 0, "Moose losing reach must have 0% stream capture");

    console.log(
      `        Stream capture checks: Wilson4=${w4Fish}% FishCrk vs Wilson60=${w60Fish}% (${w60Y1.stats.underflowPct.toFixed(1)}% underflow), ` +
        `Hoback=${hobSnake}% Snake, Mogul=${mogFlat}% FlatCrk, Moose(code=6)=0%`
    );
  });

  test("Real Wilson E. coli decay vs Nitrate conservative vs Phosphorus retardation", () => {
    const base = { lon: -110.8755, lat: 43.4998, releaseLevel: "surface_4ft" };
    const simN = createPlumeSimulation(realField, { ...base, contaminantId: "nitrate" });
    const simE = createPlumeSimulation(realField, { ...base, contaminantId: "ecoli" });
    const simP = createPlumeSimulation(realField, { ...base, contaminantId: "phosphorus" });
    const fN = simN.getFrameAtDay(365);
    const fE = simE.getFrameAtDay(365);
    const fP = simP.getFrameAtDay(365);
    const fN60 = simN.getFrameAtDay(60);
    const fP60 = simP.getFrameAtDay(60);

    console.log(
      `        Wilson 365d: Nitrate(travel=${fN.stats.meanTravelM.toFixed(0)}m, p90=${fN.stats.p90TravelM.toFixed(0)}m, mass=${fN.stats.meanMass.toFixed(3)}), ` +
        `E.coli(travel=${fE.stats.meanTravelM.toFixed(0)}m, mass=${fE.stats.meanMass.toFixed(5)}), ` +
        `Phosphorus(travel=${fP.stats.meanTravelM.toFixed(0)}m, p90=${fP.stats.p90TravelM.toFixed(0)}m, mass=${fP.stats.meanMass.toFixed(3)})`
    );

    assert.ok(fE.stats.meanMass < fN.stats.meanMass * 0.05, "E. coli must decay strongly vs Nitrate");
    assert.ok(
      fP60.stats.meanTravelM < fN60.stats.meanTravelM * 0.45,
      "Pre-capture (Day 60) Phosphorus must travel <45% of Nitrate distance"
    );
    assert.ok(
      fP.stats.p90TravelM < fN.stats.p90TravelM * 0.45,
      "Day 365 Phosphorus p90 travel must remain <45% of Nitrate p90 travel"
    );
    assert.ok(
      fP.stats.meanTravelM < fN.stats.meanTravelM * 0.65,
      "Day 365 Phosphorus mean travel must remain much slower than Nitrate even after Fish Creek truncates Nitrate"
    );
  });

  test("Real evaluateImpactedWells detects downgradient drinking-water wells at Wilson & Hoback", () => {
    const hobackSc = realMeta.release_scenarios.find((s) => s.id === "hoback_septic");
    const simW = createPlumeSimulation(realField, {
      lon: -110.8755,
      lat: 43.4998,
      releaseLevel: "surface_4ft",
      contaminantId: "nitrate",
    });
    const simH = createPlumeSimulation(realField, {
      lon: hobackSc.lon,
      lat: hobackSc.lat,
      releaseLevel: "surface_4ft",
      contaminantId: "nitrate",
    });

    const impW = evaluateImpactedWells(wellIndex, simW, 1825);
    const impH = evaluateImpactedWells(wellIndex, simH, 1825);

    console.log(
      `        Impacted wells (5yr): Wilson=${impW.count} (earliest=${impW.earliestDay}d, maxConc=${impW.maxRelConcPct}%), ` +
        `Hoback=${impH.count} (earliest=${impH.earliestDay}d, maxConc=${impH.maxRelConcPct}%)`
    );

    assert.ok(impW.count > 0, "expected downgradient drinking-water wells at Wilson");
    assert.ok(impH.count > 0, "expected downgradient drinking-water wells at Hoback");
  });

  test("Real PFAS preset & JAC Airport AFFF PFAS plume match Wright (2013) and intercept domestic wells", () => {
    assert.ok(DEFAULT_CONTAMINANTS.pfas, "DEFAULT_CONTAMINANTS must include pfas");
    assert.equal(DEFAULT_CONTAMINANTS.pfas.halfLifeDays, Infinity);
    assert.equal(DEFAULT_CONTAMINANTS.pfas.retardationByClass[3], 1.4);
    assert.equal(DEFAULT_CONTAMINANTS.pfas.color, "#6b4c9a");

    const jacSc = realMeta.release_scenarios.find((s) => s.id === "jac_pfas");
    assert.ok(jacSc, "flow_field_meta.json must include jac_pfas release scenario");
    assert.equal(jacSc.default_contaminant, "pfas");

    const sJac = realField.sampleAt(jacSc.lon, jacSc.lat);
    assert.equal(sJac.active, true);
    assert.equal(sJac.geolClass, 3, "JAC south ARFF/ramp sits on Class 3 Qtg Pinedale outwash terrace");
    assert.ok(
      sJac.speedFtDay >= 25 && sJac.speedFtDay <= 68,
      `JAC pore velocity ${sJac.speedFtDay.toFixed(2)} ft/d must fall within USGS SIR 2013-5184 (25–68 ft/d)`
    );

    const simJac = createPlumeSimulation(realField, {
      lon: jacSc.lon,
      lat: jacSc.lat,
      releaseLevel: jacSc.default_release_level || "surface_4ft",
      customDepthFt: jacSc.default_depth_ft || 4,
      contaminantId: "pfas",
    });
    assert.equal(simJac.valid, true);
    assert.equal(simJac.contaminant.id, "pfas");

    const f1 = simJac.getFrameAtDay(365);
    const f5 = simJac.getFrameAtDay(1825);
    const M_TO_MI = 1.0 / 1609.344;
    const y1Mi = f1.stats.meanTravelM * M_TO_MI;
    const y5Mi = f5.stats.meanTravelM * M_TO_MI;

    const dx5 = (f5.stats.centerLon - jacSc.lon) * 111320 * Math.cos(((jacSc.lat + f5.stats.centerLat) * 0.5) * Math.PI / 180);
    const dy5 = (f5.stats.centerLat - jacSc.lat) * 111132;
    const az5 = (Math.atan2(dx5, dy5) * 180 / Math.PI + 360) % 360;

    // Persistent PFAS: no biotic decay or vadose mass loss
    assert.ok(f5.stats.meanMass >= 0.99, `PFAS must remain persistent (meanMass=${f5.stats.meanMass})`);
    // 5-year extent ~2.5–4.5 miles WSW->SSW east of the losing Snake River reach
    assert.ok(y5Mi >= 2.5 && y5Mi <= 4.5, `JAC 5yr PFAS mean travel ${y5Mi.toFixed(2)} mi out of 2.5–4.5 mi range`);
    assert.ok(az5 >= 205 && az5 <= 260, `JAC 5yr PFAS azimuth ${az5.toFixed(1)}° should trend WSW->SSW`);
    // At lat 43.556°N the Snake River mainstem sits at lon ≈ -110.8001; centerLon > -110.800 confirms east-bank path
    assert.ok(f5.stats.centerLon > -110.800, `JAC 5yr plume center lon ${f5.stats.centerLon.toFixed(4)} should stay east of Snake River (-110.8001)`);
    assert.equal(f5.stats.streamDischargedCount, 0, "JAC plume along losing Snake River reach must have 0% artificial river loss");
    assert.equal(f5.stats.streamDischargedPct, 0);

    const imp1 = evaluateImpactedWells(wellIndex, simJac, 365);
    const imp5 = evaluateImpactedWells(wellIndex, simJac, 1825);
    assert.ok(imp5.count >= 5, `expected multiple domestic wells intercepted by JAC 5yr PFAS plume, got ${imp5.count}`);
    assert.ok(imp5.wells.some((w) => String(w.uses || "").includes("DOM")), "expected real DOM drinking-water wells intercepted");

    console.log(
      `        JAC PFAS: v0=${sJac.speedFtDay.toFixed(2)} ft/d (az0=${sJac.azimuthDeg.toFixed(1)}°), ` +
        `breakthrough=${f1.stats.medianBreakthroughDay?.toFixed(1)}d, Y1=${y1Mi.toFixed(2)}mi (${imp1.count} wells), ` +
        `Y5=${y5Mi.toFixed(2)}mi (az=${az5.toFixed(1)}°, ${imp5.count} wells, streamCap=${f5.stats.streamDischargedPct}%)`
    );
  });
} else {
  console.log("\n=== Suite 2: Skipped (data/flow_field.bin not yet generated; pass --real once Worker 1 finishes) ===");
}

console.log(`\nSummary: ${passed} passed, ${failed} failed.`);
if (failed > 0) process.exit(1);
