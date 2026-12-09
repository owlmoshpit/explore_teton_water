import assert from "node:assert/strict";
import test from "node:test";
import {
  ECOLI_PRESETS,
  ELK_REFUGE_DEFAULTS,
  calcDrawdownFt,
  clampParams,
  evaluateEcoliScenarios,
  sampleDrawdownProfile,
  sampleRecoveryCurve,
  sampleWashoutCurve,
  wellFunctionW,
} from "../static/ecoli_model.js";

test("ELK_REFUGE_DEFAULTS match Elk Refuge 14-in 201-ft well geometry", () => {
  assert.equal(ELK_REFUGE_DEFAULTS.wellDepthFt, 201);
  assert.equal(ELK_REFUGE_DEFAULTS.swlFt, 40);
  assert.equal(ELK_REFUGE_DEFAULTS.submergedColumnFt, 161);
  assert.equal(ELK_REFUGE_DEFAULTS.transmissivityFt2Day, 58800);
  assert.ok(
    Math.abs(ELK_REFUGE_DEFAULTS.wellboreVolumeGal - 1287.46) < 0.5,
    `Expected ~1287.5 gal, got ${ELK_REFUGE_DEFAULTS.wellboreVolumeGal}`
  );
});

test("wellFunctionW matches Abramowitz & Stegun E1(u) reference values", () => {
  // Reference values from Abramowitz & Stegun Table 5.1:
  // E1(0.01) = 4.0379296, E1(0.1) = 1.8229240, E1(1.0) = 0.2193839,
  // E1(2.0) = 0.0489005, E1(5.0) = 0.0011483
  assert.ok(Math.abs(wellFunctionW(0.01) - 4.03793) < 1e-4);
  assert.ok(Math.abs(wellFunctionW(0.1) - 1.82292) < 1e-4);
  assert.ok(Math.abs(wellFunctionW(1.0) - 0.219384) < 1e-4);
  assert.ok(Math.abs(wellFunctionW(2.0) - 0.048901) < 1e-4);
  assert.ok(Math.abs(wellFunctionW(5.0) - 0.001148) < 1e-4);
  assert.equal(wellFunctionW(51), 0);
  assert.equal(wellFunctionW(Number.NaN), 0);
  assert.ok(wellFunctionW(0) > 25); // clamped at 1e-12
});

test("clampParams clamps bounds and guards against NaN/Infinity", () => {
  const clamped = clampParams({
    daysIdle: -5,
    pumpingRateGpm: 99999,
    purgeVolumes: Number.NaN,
    chlorineMgL: Number.POSITIVE_INFINITY,
    creekDistFt: 10,
  });
  assert.equal(clamped.daysIdle, 0);
  assert.equal(clamped.pumpingRateGpm, 2500);
  assert.equal(clamped.purgeVolumes, 3.5);
  assert.equal(clamped.chlorineMgL, 0.5);
  assert.equal(clamped.creekDistFt, 50);
});

test("Theis drawdown and recovery curves behave monotonically", () => {
  const sActive950 = calcDrawdownFt(950, ELK_REFUGE_DEFAULTS.rwFt, 0);
  const sIdle14 = calcDrawdownFt(950, ELK_REFUGE_DEFAULTS.rwFt, 14);
  assert.ok(Math.abs(sActive950 - 4.45) < 0.05, `Expected ~4.45 ft, got ${sActive950}`);
  assert.ok(Math.abs(sIdle14 - 0.283) < 0.01, `Expected ~0.283 ft, got ${sIdle14}`);

  const prof = sampleDrawdownProfile(ECOLI_PRESETS.sep2026_observed.params);
  assert.equal(prof.points.length, 9);
  assert.ok(Math.abs(prof.recoveryFraction - 0.9363) < 0.002);
  for (let i = 1; i < prof.points.length; i++) {
    assert.ok(prof.points[i].activeDrawdownFt <= prof.points[i - 1].activeDrawdownFt);
  }

  const rec = sampleRecoveryCurve(ECOLI_PRESETS.sep2026_observed.params);
  assert.equal(rec.length, 12);
  for (let i = 1; i < rec.length; i++) {
    assert.ok(rec[i].drawdownFt <= rec[i - 1].drawdownFt);
    assert.ok(rec[i].vInducedFtDay <= rec[i - 1].vInducedFtDay);
  }

  const wash = sampleWashoutCurve(16.9);
  assert.equal(wash.length, 14);
  for (let i = 1; i < wash.length; i++) {
    assert.ok(wash[i].mpn < wash[i - 1].mpn);
  }
});

test("Preset 1: sep2026_observed matches Pathways C & D (5/5) while ruling out A & B", () => {
  const res = evaluateEcoliScenarios(ECOLI_PRESETS.sep2026_observed.params);
  assert.equal(res.ambientAquifer.positive, false);
  assert.ok(res.ambientAquifer.totalLogReduction > 15.5);

  assert.equal(res.pumpingGwudi.positive, false);
  assert.ok(Math.abs(res.pumpingGwudi.recoveryFraction * 100 - 93.6) < 0.2);
  assert.ok(res.pumpingGwudi.vInducedFtDay < 0.05);

  assert.equal(res.idleBoreholeSlug.initialGrabPositive, true);
  assert.ok(Math.abs(res.idleBoreholeSlug.initialGrabMpn - 13.17) < 0.15);
  assert.equal(res.idleBoreholeSlug.repeatPositive, false);
  assert.ok(Math.abs(res.idleBoreholeSlug.repeatSampleMpn - 0.51) < 0.05);
  assert.ok(Math.abs(res.idleBoreholeSlug.purgeToClearVolumes - 2.83) < 0.05);

  assert.equal(res.rawTapAndChlorine.ctMgMinL, 15.0);
  assert.equal(res.rawTapAndChlorine.logInactivation, 6.0);
  assert.equal(res.rawTapAndChlorine.distributionSafe, true);
  assert.equal(res.rawTapAndChlorine.gwrTriggersBoilAdvisory, true);

  const byId = Object.fromEntries(res.scorecards.map((c) => [c.id, c]));
  assert.equal(byId.ambient_aquifer.statusClass, "fail");
  assert.equal(byId.pumping_gwudi.statusClass, "fail");
  assert.equal(byId.idle_borehole.matchCount, 5);
  assert.equal(byId.idle_borehole.statusClass, "match");
  assert.equal(byId.raw_tap_chlorine.matchCount, 5);
  assert.equal(byId.raw_tap_chlorine.statusClass, "match");
});

test("Preset 2: stagnant_grab stays positive at 0.25x bore purge", () => {
  const res = evaluateEcoliScenarios(ECOLI_PRESETS.stagnant_grab.params);
  assert.equal(res.idleBoreholeSlug.initialGrabPositive, true);
  assert.equal(res.idleBoreholeSlug.repeatPositive, true);
  assert.ok(Math.abs(res.idleBoreholeSlug.repeatSampleMpn - res.idleBoreholeSlug.initialGrabMpn) < 1e-6);
});

test("Preset 3: active_gwudi produces creek-to-well breakthrough under 2,500 gpm at 125 ft", () => {
  const res = evaluateEcoliScenarios(ECOLI_PRESETS.active_gwudi.params);
  assert.equal(res.pumpingGwudi.positive, true);
  assert.equal(res.pumpingGwudi.recoveryFraction, 0);
  assert.ok(res.pumpingGwudi.sWellFt > 11.0);
  assert.ok(res.pumpingGwudi.vInducedFtDay > 80.0);
  assert.ok(res.pumpingGwudi.travelDays < 2.0);
  assert.ok(res.pumpingGwudi.predictedWellMpn > 5.0);
  assert.equal(res.idleBoreholeSlug.cStagnantMpn, 0);
});

test("Preset 4: unchlorinated leaves distribution unprotected", () => {
  const res = evaluateEcoliScenarios(ECOLI_PRESETS.unchlorinated.params);
  assert.equal(res.rawTapAndChlorine.ctMgMinL, 0);
  assert.equal(res.rawTapAndChlorine.logInactivation, 0);
  assert.equal(res.rawTapAndChlorine.distributionSafe, false);
  assert.ok(res.rawTapAndChlorine.treatedTapMpn > 10.0);
  const cardD = res.scorecards.find((c) => c.id === "raw_tap_chlorine");
  assert.equal(cardD.statusClass, "fail");
});
