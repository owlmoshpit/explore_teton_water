// Pure ES module (Browser + Node, zero dependencies) for the
// Town of Jackson September 2026 E. coli Boil Water Advisory explainer.
// Models 4 hydrogeologic / operational pathways at the Elk Refuge municipal wellfield
// (WSEO permits P1385.0W / P1386.0W / P2055.0W / P1945.0W; Qf alluvial fan gravel).

const LN10 = Math.LN10;
const LOG10_2 = Math.LOG10E * Math.LN2;
const GAL_PER_FT3 = 7.48052;
const GPM_TO_CFD = 192.5; // 1 gpm * 1440 min/day / 7.48052 gal/ft^3 = 192.500 ft^3/day

const RW_FT = 14 / 24; // 14-inch casing radius in feet (~0.5833 ft)

export const ELK_REFUGE_DEFAULTS = Object.freeze({
  wellDepthFt: 201,
  swlFt: 40,
  submergedColumnFt: 161,
  casingDiameterIn: 14,
  rwFt: RW_FT,
  wellboreVolumeGal: Math.PI * RW_FT * RW_FT * 161 * GAL_PER_FT3,
  kFtDay: 420,
  ne: 0.24,
  satThicknessFt: 140,
  transmissivityFt2Day: 58800,
  sy: 0.18,
  vAmbientPoreFtDay: 2.5,
  vVadFtDay: 3.0,
  ecoliHalfLifeDays: 14.0,
  ecoliRetardation: 1.2,
  lambdaVadPerFt: 0.40,
  lambdaSatPerFt: 0.035,
  cSourcePeakMpn: 1000,
  cStagCeilingMpn: 18,
  tauStagDays: 5.0,
  epaPositiveMpn: 1.0,
  contactTimeMin: 30.0,
  kCtEcoliLogPerMgMinL: 4.0,
  maxCtLog: 6.0,
  tPumpPriorDays: 30.0,
});

export const ECOLI_PRESETS = Object.freeze({
  sep2026_observed: Object.freeze({
    id: "sep2026_observed",
    label: "Sep 2026 Observed (14d Idle)",
    params: Object.freeze({
      daysIdle: 14,
      pumpingRateGpm: 950,
      purgeVolumes: 3.5,
      chlorineMgL: 0.50,
      creekDistFt: 350,
    }),
  }),
  stagnant_grab: Object.freeze({
    id: "stagnant_grab",
    label: "Initial Raw Grab (0.25× Purge)",
    params: Object.freeze({
      daysIdle: 14,
      pumpingRateGpm: 950,
      purgeVolumes: 0.25,
      chlorineMgL: 0.50,
      creekDistFt: 350,
    }),
  }),
  active_gwudi: Object.freeze({
    id: "active_gwudi",
    label: "Active 2,500 gpm Drawdown",
    params: Object.freeze({
      daysIdle: 0,
      pumpingRateGpm: 2500,
      purgeVolumes: 3.5,
      chlorineMgL: 0.50,
      creekDistFt: 125,
    }),
  }),
  unchlorinated: Object.freeze({
    id: "unchlorinated",
    label: "Disinfection Offline (0 mg/L Cl₂)",
    params: Object.freeze({
      daysIdle: 14,
      pumpingRateGpm: 950,
      purgeVolumes: 0.25,
      chlorineMgL: 0.0,
      creekDistFt: 350,
    }),
  }),
});

export const PARAM_BOUNDS = Object.freeze({
  daysIdle: Object.freeze([0, 30]),
  pumpingRateGpm: Object.freeze([0, 2500]),
  purgeVolumes: Object.freeze([0, 8]),
  chlorineMgL: Object.freeze([0, 1.5]),
  creekDistFt: Object.freeze([50, 600]),
});

function clampNumber(val, min, max, fallback) {
  const n = Number(val);
  if (!Number.isFinite(n)) return fallback;
  if (n < min) return min;
  if (n > max) return max;
  return n;
}

export function clampParams(raw = {}) {
  const src = raw && typeof raw === "object" ? raw : {};
  const def = ECOLI_PRESETS.sep2026_observed.params;
  return {
    daysIdle: clampNumber(src.daysIdle, PARAM_BOUNDS.daysIdle[0], PARAM_BOUNDS.daysIdle[1], def.daysIdle),
    pumpingRateGpm: clampNumber(
      src.pumpingRateGpm,
      PARAM_BOUNDS.pumpingRateGpm[0],
      PARAM_BOUNDS.pumpingRateGpm[1],
      def.pumpingRateGpm
    ),
    purgeVolumes: clampNumber(
      src.purgeVolumes,
      PARAM_BOUNDS.purgeVolumes[0],
      PARAM_BOUNDS.purgeVolumes[1],
      def.purgeVolumes
    ),
    chlorineMgL: clampNumber(
      src.chlorineMgL,
      PARAM_BOUNDS.chlorineMgL[0],
      PARAM_BOUNDS.chlorineMgL[1],
      def.chlorineMgL
    ),
    creekDistFt: clampNumber(
      src.creekDistFt,
      PARAM_BOUNDS.creekDistFt[0],
      PARAM_BOUNDS.creekDistFt[1],
      def.creekDistFt
    ),
  };
}

/**
 * Theis well function W(u) = E1(u) via Abramowitz & Stegun 5.1.53 (0 < u <= 1)
 * and 5.1.56 (u > 1). Returns 0 for u > 50 and clamps u >= 1e-12.
 */
export function wellFunctionW(uRaw) {
  const uNum = Number(uRaw);
  if (!Number.isFinite(uNum)) return 0;
  if (uNum > 50) return 0;
  const u = Math.max(uNum, 1e-12);

  if (u <= 1.0) {
    // Abramowitz & Stegun 5.1.53 (max error < 2e-7)
    const u2 = u * u;
    const u3 = u2 * u;
    const u4 = u2 * u2;
    const u5 = u4 * u;
    return (
      -Math.log(u) -
      0.57721566 +
      0.99999193 * u -
      0.24991055 * u2 +
      0.05519968 * u3 -
      0.00976004 * u4 +
      0.00107857 * u5
    );
  }

  // Abramowitz & Stegun 5.1.56 (max error < 2e-8)
  const u2 = u * u;
  const u3 = u2 * u;
  const u4 = u2 * u2;
  const num = u4 + 8.5733287401 * u3 + 18.0590169730 * u2 + 8.6347608925 * u + 0.2677737343;
  const den = u4 + 9.5733223454 * u3 + 25.6329561486 * u2 + 21.0996530827 * u + 3.9584969228;
  return (num / den) * (Math.exp(-u) / u);
}

/**
 * Theis superposition residual drawdown (ft) at radius rFt after pumping at qGpm
 * for tPumpPriorDays and resting idle for daysIdle.
 */
export function calcDrawdownFt(qGpm, rFt, daysIdle, opts = {}) {
  const q = Number(qGpm);
  if (!Number.isFinite(q) || q <= 0) return 0;

  const T = Number.isFinite(Number(opts.transmissivityFt2Day))
    ? Number(opts.transmissivityFt2Day)
    : ELK_REFUGE_DEFAULTS.transmissivityFt2Day;
  const sy = Number.isFinite(Number(opts.sy)) ? Number(opts.sy) : ELK_REFUGE_DEFAULTS.sy;
  const tPump = Number.isFinite(Number(opts.tPumpPriorDays))
    ? Math.max(0.1, Number(opts.tPumpPriorDays))
    : ELK_REFUGE_DEFAULTS.tPumpPriorDays;
  const rw = Number.isFinite(Number(opts.rwFt)) ? Number(opts.rwFt) : ELK_REFUGE_DEFAULTS.rwFt;

  const r = Math.max(Number.isFinite(Number(rFt)) ? Number(rFt) : rw, rw);
  const idle = Math.max(0, Number.isFinite(Number(daysIdle)) ? Number(daysIdle) : 0);

  const qCfd = q * GPM_TO_CFD;
  const coeff = qCfd / (4 * Math.PI * T);

  if (idle <= 0) {
    const u = (r * r * sy) / (4 * T * tPump);
    return Math.max(0, coeff * wellFunctionW(u));
  }

  const uTotal = (r * r * sy) / (4 * T * (tPump + idle));
  const uIdle = (r * r * sy) / (4 * T * idle);
  return Math.max(0, coeff * (wellFunctionW(uTotal) - wellFunctionW(uIdle)));
}

export function sampleDrawdownProfile(
  rawParams,
  radiiFt = [0.5833, 10, 25, 50, 100, 175, 250, 350, 500]
) {
  const p = clampParams(rawParams);
  const rw = ELK_REFUGE_DEFAULTS.rwFt;
  const sWellActiveFt = calcDrawdownFt(p.pumpingRateGpm, rw, 0);
  const sWellFt = calcDrawdownFt(p.pumpingRateGpm, rw, p.daysIdle);
  const recoveryFraction = sWellActiveFt > 1e-9 ? Math.max(0, Math.min(1, 1 - sWellFt / sWellActiveFt)) : 1;

  const points = radiiFt.map((r) => {
    const rad = Math.max(rw, Number(r) || rw);
    return {
      rFt: rad,
      drawdownFt: calcDrawdownFt(p.pumpingRateGpm, rad, p.daysIdle),
      activeDrawdownFt: calcDrawdownFt(p.pumpingRateGpm, rad, 0),
    };
  });

  return {
    points,
    sWellFt,
    sWellActiveFt,
    recoveryFraction,
  };
}

export function sampleRecoveryCurve(
  rawParams,
  days = [0, 1, 2, 3, 5, 7, 10, 14, 18, 22, 26, 30]
) {
  const p = clampParams(rawParams);
  const d = ELK_REFUGE_DEFAULTS;
  const sWellActiveFt = calcDrawdownFt(p.pumpingRateGpm, d.rwFt, 0);
  const spanFt = Math.max(1, p.creekDistFt - d.rwFt);

  return days.map((dayRaw) => {
    const daysIdle = Math.max(0, Number(dayRaw) || 0);
    const drawdownFt = calcDrawdownFt(p.pumpingRateGpm, d.rwFt, daysIdle);
    const sCreekFt = calcDrawdownFt(p.pumpingRateGpm, p.creekDistFt, daysIdle);
    const inducedGradient = Math.max(0, (drawdownFt - sCreekFt) / spanFt);
    const vInducedFtDay = (d.kFtDay / d.ne) * inducedGradient;
    const recoveryFraction =
      sWellActiveFt > 1e-9 ? Math.max(0, Math.min(1, 1 - drawdownFt / sWellActiveFt)) : 1;
    return {
      daysIdle,
      drawdownFt,
      sCreekFt,
      inducedGradient,
      vInducedFtDay,
      recoveryFraction,
    };
  });
}

export function sampleWashoutCurve(
  cStagnantMpn,
  volumes = [0, 0.25, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8]
) {
  const c0 = Math.max(0, Number.isFinite(Number(cStagnantMpn)) ? Number(cStagnantMpn) : 0);
  const boreVol = ELK_REFUGE_DEFAULTS.wellboreVolumeGal;
  return volumes.map((vRaw) => {
    const v = Math.max(0, Number(vRaw) || 0);
    return {
      volumes: v,
      gallons: v * boreVol,
      mpn: c0 * Math.exp(-v),
    };
  });
}

function buildScorecards(params, ambient, gwudi, bore, rawChlor) {
  const factsMeta = [
    { key: "idle14d", label: "Idle ~14 d prior" },
    { key: "rawTapHit", label: "Raw wellhead positive" },
    { key: "clearedIn24to48h", label: "Cleared in 24–48 h" },
    { key: "distributionClean", label: "Distribution ND (0 ill)" },
    { key: "boilAdvisory44h", label: "44 h Tier 1 advisory" },
  ];

  function finalize(id, code, name, shortName, factResults, verdict, forceStatusClass = null) {
    let matchCount = 0;
    let partialCount = 0;
    const facts = factsMeta.map((fm) => {
      const res = factResults[fm.key] || { status: "fail", note: "" };
      if (res.status === "match") matchCount += 1;
      else if (res.status === "partial") partialCount += 1;
      return {
        key: fm.key,
        label: fm.label,
        status: res.status,
        note: res.note,
      };
    });

    let statusClass = "fail";
    if (forceStatusClass) statusClass = forceStatusClass;
    else if (matchCount === factsMeta.length) statusClass = "match";
    else if (matchCount + partialCount >= 3 && matchCount >= 2) statusClass = "partial";

    return {
      id,
      code,
      name,
      shortName,
      matchCount,
      partialCount,
      totalFacts: factsMeta.length,
      verdict,
      statusClass,
      facts,
    };
  }

  // A. Ambient Aquifer Transport
  const cardA = finalize(
    "ambient_aquifer",
    "A",
    "Ambient Aquifer Transport",
    "Ambient Aquifer",
    {
      idle14d: {
        status: "partial",
        note: `Ambient pore flow (~${ELK_REFUGE_DEFAULTS.vAmbientPoreFtDay.toFixed(1)} ft/d) is steady and unaffected by well shutdown.`,
      },
      rawTapHit: ambient.positive
        ? {
            status: "match",
            note: `Predicts ${ambient.predictedWellMpn.toFixed(1)} MPN/100 mL reaching well.`,
          }
        : {
            status: "fail",
            note: `${ambient.totalLogReduction.toFixed(1)}-log attenuation through 40 ft vadose + ${Math.round(params.creekDistFt)} ft gravel yields non-detect.`,
          },
      clearedIn24to48h: {
        status: "fail",
        note: `Regional aquifer transport (${Math.round(ambient.tTotalDays)} d transit) cannot clear in 24–48 h.`,
      },
      distributionClean: rawChlor.distributionSafe
        ? {
            status: "match",
            note: `Chlorine CT (${rawChlor.ctMgMinL.toFixed(1)} mg·min/L) maintains treated distribution safety.`,
          }
        : {
            status: "fail",
            note: `Without chlorine residual, viable bacteria would reach consumer taps.`,
          },
      boilAdvisory44h: ambient.positive
        ? {
            status: "partial",
            note: "Sustained aquifer contamination would require multi-week corrective action, not a 44 h lift.",
          }
        : {
            status: "fail",
            note: "Does not trigger a raw wellhead positive under observed Elk Refuge geometry.",
          },
    },
    ambient.positive
      ? "Unlikely — aquifer plume cannot clear in 44 h"
      : `Ruled out (${ambient.totalLogReduction.toFixed(1)}-log vadose + aquifer attenuation)`
  );

  // B. Active Pumping Cone (GWUDI)
  const coneActive = params.daysIdle <= 1 && params.pumpingRateGpm >= 500;
  const recPct = (gwudi.recoveryFraction * 100).toFixed(1);
  const cardB = finalize(
    "pumping_gwudi",
    "B",
    "Pumping Cone (GWUDI)",
    "Pumping GWUDI",
    {
      idle14d: coneActive
        ? {
            status: "match",
            note: `Active pumping (${Math.round(params.pumpingRateGpm)} gpm) maintains ${gwudi.sWellFt.toFixed(1)} ft drawdown cone.`,
          }
        : {
            status: "fail",
            note: `After ${params.daysIdle.toFixed(0)} d idle, cone is ${recPct}% recovered (${gwudi.sWellFt.toFixed(2)} ft residual); no creek pull.`,
          },
      rawTapHit: gwudi.positive
        ? {
            status: "match",
            note: `Induced gradient (${gwudi.vInducedFtDay.toFixed(1)} ft/d) delivers ${gwudi.predictedWellMpn.toFixed(1)} MPN/100 mL in ${gwudi.travelDays.toFixed(1)} d.`,
          }
        : {
            status: "fail",
            note: `${gwudi.totalLogReduction.toFixed(1)}-log saturated filtration + die-off over ${Math.round(params.creekDistFt)} ft yields ND.`,
          },
      clearedIn24to48h:
        coneActive && gwudi.positive
          ? {
              status: "partial",
              note: "Shutting off pump collapses cone over days, but true GWUDI requires EPA/WDEQ reclassification.",
            }
          : {
              status: "fail",
              note: "Cannot explain rapid 24–48 h clearance after a 2-week idle period.",
            },
      distributionClean: rawChlor.distributionSafe
        ? {
            status: "match",
            note: `Chlorine CT (${rawChlor.ctMgMinL.toFixed(1)} mg·min/L) achieves ${rawChlor.logInactivation.toFixed(1)}-log kill downstream.`,
          }
        : {
            status: "fail",
            note: "Disinfection offline leaves distribution unprotected.",
          },
      boilAdvisory44h: gwudi.positive
        ? {
            status: "partial",
            note: "Active GWUDI breakthrough would trigger ongoing surface-water treatment rules beyond 44 h.",
          }
        : {
            status: "fail",
            note: "Does not produce a positive sample once pumping ceases.",
          },
    },
    gwudi.positive
      ? `Active GWUDI breakthrough (${gwudi.predictedWellMpn.toFixed(1)} MPN/100 mL)`
      : `Fails when idle (${recPct}% cone recovery; v_ind = ${gwudi.vInducedFtDay.toFixed(2)} ft/d)`
  );

  // C. Idle Wellbore Stagnation & Purge Washout
  const cardC = finalize(
    "idle_borehole",
    "C",
    "Idle Borehole Stagnation & Purge",
    "Idle Borehole Slug",
    {
      idle14d:
        params.daysIdle >= 3
          ? {
              status: "match",
              note: `${params.daysIdle.toFixed(0)} d stagnant standing column (${Math.round(bore.boreVolGal).toLocaleString("en-US")} gal) reaches ${bore.cStagnantMpn.toFixed(1)} MPN/100 mL.`,
            }
          : {
              status: "fail",
              note: `Only ${params.daysIdle.toFixed(1)} d idle produces negligible bore stagnation (${bore.cStagnantMpn.toFixed(1)} MPN/100 mL).`,
            },
      rawTapHit: bore.initialGrabPositive
        ? {
            status: "match",
            note: `Initial raw grab (0.25× bore vol) tests positive at ${bore.initialGrabMpn.toFixed(1)} MPN/100 mL.`,
          }
        : {
            status: "fail",
            note: `Initial raw grab (${bore.initialGrabMpn.toFixed(2)} MPN/100 mL) stays below 1.0 MPN detection threshold.`,
          },
      clearedIn24to48h:
        bore.initialGrabPositive && !bore.repeatPositive
          ? {
              status: "match",
              note: `Flushing ${params.purgeVolumes.toFixed(1)}× bore vol (${Math.round(bore.purgeGallons).toLocaleString("en-US")} gal) drops wellhead to ${bore.repeatSampleMpn.toFixed(2)} MPN (ND).`,
            }
          : bore.initialGrabPositive
            ? {
                status: "partial",
                note: `At ${params.purgeVolumes.toFixed(2)}× purge (${bore.repeatSampleMpn.toFixed(1)} MPN), slug not yet cleared; needs ≥${bore.purgeToClearVolumes.toFixed(2)}× bore vol.`,
              }
            : {
                status: "fail",
                note: "No stagnant slug formed to clear.",
              },
      distributionClean: rawChlor.distributionSafe
        ? {
            status: "match",
            note: `Well isolation + ${params.chlorineMgL.toFixed(2)} mg/L Cl₂ keeps treated distribution ND (0 illnesses).`,
          }
        : {
            status: "fail",
            note: `With Cl₂ offline, ${rawChlor.treatedTapMpn.toFixed(1)} MPN/100 mL enters distribution.`,
          },
      boilAdvisory44h:
        bore.initialGrabPositive && !bore.repeatPositive && rawChlor.gwrTriggersBoilAdvisory && rawChlor.distributionSafe
          ? {
              status: "match",
              note: "Isolated stagnant well + clean repeat & distribution samples match ~44 h EPA lift.",
            }
          : bore.initialGrabPositive
            ? {
                status: "partial",
                note: !rawChlor.distributionSafe
                  ? "Unchlorinated breakthrough would prolong advisory beyond 44 h."
                  : "Repeat sample remains positive until purged past 1.0 MPN threshold.",
              }
            : {
                status: "fail",
                note: "No raw-tap trigger produced at low idle time.",
              },
    },
    bore.initialGrabPositive && !bore.repeatPositive && rawChlor.distributionSafe
      ? "Matches all 5 observed Sep 2026 facts"
      : bore.initialGrabPositive
        ? `Stagnant hit (${bore.initialGrabMpn.toFixed(1)} MPN); purge ≥${bore.purgeToClearVolumes.toFixed(2)}× to clear`
        : "Inactive during continuous pumping (0 d idle)"
  );

  // D. Raw GWR Tap + Chlorination Barrier
  const cardD = finalize(
    "raw_tap_chlorine",
    "D",
    "EPA GWR Raw Tap + Cl₂ Barrier",
    "Raw Tap + Cl₂ Barrier",
    {
      idle14d:
        params.daysIdle >= 3
          ? {
              status: "match",
              note: "EPA GWR (40 CFR 141.402) mandates triggered raw sampling of source wells—including idle backup wells—within 24 h of an RTCR coliform flag.",
            }
          : {
              status: "partial",
              note: "GWR raw-tap rule still applies to active wells after an RTCR coliform hit.",
            },
      rawTapHit: rawChlor.gwrTriggersBoilAdvisory
        ? {
            status: "match",
            note: `Sample collected upstream of chlorination captures ${rawChlor.rawChallengeMpn.toFixed(1)} MPN/100 mL raw water.`,
          }
        : {
            status: "fail",
            note: `Raw source water (${rawChlor.rawChallengeMpn.toFixed(2)} MPN/100 mL) is below 1.0 MPN trigger.`,
          },
      clearedIn24to48h:
        rawChlor.gwrTriggersBoilAdvisory && !bore.repeatPositive && !gwudi.positive && !ambient.positive
          ? {
              status: "match",
              note: "Taking the well offline + 18–24 h lab incubation for clean repeat/distribution tests fits the 44 h window.",
            }
          : {
              status: "partial",
              note: "Persistent raw-source positives extend advisory until source is isolated or verified clean.",
            },
      distributionClean: rawChlor.distributionSafe
        ? {
            status: "match",
            note: `CT = ${rawChlor.ctMgMinL.toFixed(1)} mg·min/L (${rawChlor.logInactivation.toFixed(1)}-log kill) yields ${rawChlor.treatedTapMpn < 0.001 ? "<0.001" : rawChlor.treatedTapMpn.toFixed(3)} MPN/100 mL at taps.`,
          }
        : {
            status: "fail",
            note: `CT = ${rawChlor.ctMgMinL.toFixed(1)} mg·min/L leaves ${rawChlor.treatedTapMpn.toFixed(1)} MPN/100 mL viable in distribution!`,
          },
      boilAdvisory44h:
        rawChlor.gwrTriggersBoilAdvisory && rawChlor.distributionSafe
          ? {
              status: "match",
              note: "40 CFR 141.403 mandates a Tier 1 Boil Water Advisory within 24 h of a raw E. coli confirmation even with clean chlorinated distribution.",
            }
          : {
              status: "fail",
              note: !rawChlor.gwrTriggersBoilAdvisory
                ? "No Tier 1 GWR advisory triggered when raw sample is non-detect."
                : "Loss of disinfection would require an extended boil advisory until Cl₂ is restored.",
            },
    },
    rawChlor.gwrTriggersBoilAdvisory && rawChlor.distributionSafe
      ? "Explains mandatory 44 h advisory & 0 illnesses"
      : !rawChlor.distributionSafe
        ? "Disinfection barrier breached — taps unprotected"
        : "Chlorination barrier ready; no raw-tap trigger",
    !rawChlor.distributionSafe ? "fail" : null
  );

  return [cardA, cardB, cardC, cardD];
}

export function evaluateEcoliScenarios(rawParams) {
  const params = clampParams(rawParams);
  const d = ELK_REFUGE_DEFAULTS;

  // ---- Pathway A: Ambient Aquifer Transport (40 ft vadose + creekDistFt saturated) ----
  const tVadDays = d.swlFt / d.vVadFtDay;
  const tSatDays = (params.creekDistFt / d.vAmbientPoreFtDay) * d.ecoliRetardation;
  const tTotalDays = tVadDays + tSatDays;
  const logVad = (d.lambdaVadPerFt * d.swlFt) / LN10;
  const logSatFilt = (d.lambdaSatPerFt * params.creekDistFt) / LN10;
  const logDieOff = (tTotalDays * LOG10_2) / d.ecoliHalfLifeDays;
  const ambientTotalLog = logVad + logSatFilt + logDieOff;
  const ambientPredictedMpn = d.cSourcePeakMpn * Math.pow(10, -ambientTotalLog);

  const ambientAquifer = {
    tVadDays,
    tSatDays,
    tTotalDays,
    logVad,
    logSatFilt,
    logDieOff,
    totalLogReduction: ambientTotalLog,
    predictedWellMpn: ambientPredictedMpn,
    positive: ambientPredictedMpn >= d.epaPositiveMpn,
  };

  // ---- Pathway B: Active Pumping Cone (GWUDI Induced Creek Infiltration) ----
  // Direct streambed-to-aquifer saturated infiltration bypasses the 40 ft dry vadose zone.
  const sWellActiveFt = calcDrawdownFt(params.pumpingRateGpm, d.rwFt, 0);
  const sWellFt = calcDrawdownFt(params.pumpingRateGpm, d.rwFt, params.daysIdle);
  const sCreekFt = calcDrawdownFt(params.pumpingRateGpm, params.creekDistFt, params.daysIdle);
  const recoveryFraction =
    sWellActiveFt > 1e-9 ? Math.max(0, Math.min(1, 1 - sWellFt / sWellActiveFt)) : 1;
  const spanFt = Math.max(1, params.creekDistFt - d.rwFt);
  const inducedGradient = Math.max(0, (sWellFt - sCreekFt) / spanFt);
  const vInducedFtDay = (d.kFtDay / d.ne) * inducedGradient;
  const vTotalFtDay = d.vAmbientPoreFtDay + vInducedFtDay;
  const travelDays = (params.creekDistFt / vTotalFtDay) * d.ecoliRetardation;
  const gwudiLogDieOff = (travelDays * LOG10_2) / d.ecoliHalfLifeDays;
  const gwudiTotalLog = logSatFilt + gwudiLogDieOff;
  const gwudiPredictedMpn = d.cSourcePeakMpn * Math.pow(10, -gwudiTotalLog);

  const pumpingGwudi = {
    sWellFt,
    sWellActiveFt,
    sCreekFt,
    recoveryFraction,
    inducedGradient,
    vInducedFtDay,
    vTotalFtDay,
    travelDays,
    logSatFilt,
    logDieOff: gwudiLogDieOff,
    totalLogReduction: gwudiTotalLog,
    predictedWellMpn: gwudiPredictedMpn,
    positive: gwudiPredictedMpn >= d.epaPositiveMpn,
  };

  // ---- Pathway C: Idle Wellbore Stagnation & Purge Washout ----
  const boreVolGal = d.wellboreVolumeGal;
  const cStagnantMpn = d.cStagCeilingMpn * (1 - Math.exp(-params.daysIdle / d.tauStagDays));
  const initialGrabMpn = cStagnantMpn * Math.exp(-0.25);
  const initialGrabPositive = initialGrabMpn >= d.epaPositiveMpn;
  const repeatSampleMpn = cStagnantMpn * Math.exp(-params.purgeVolumes);
  const repeatPositive = repeatSampleMpn >= d.epaPositiveMpn;
  const purgeGallons = params.purgeVolumes * boreVolGal;
  const purgeToClearVolumes =
    cStagnantMpn > d.epaPositiveMpn ? Math.log(cStagnantMpn / d.epaPositiveMpn) : 0;
  const purgeToClearGal = purgeToClearVolumes * boreVolGal;
  const purgeTimeMinAtRatedQ =
    params.pumpingRateGpm > 0 ? purgeToClearGal / params.pumpingRateGpm : Infinity;

  const idleBoreholeSlug = {
    boreVolGal,
    cStagnantMpn,
    initialGrabMpn,
    initialGrabPositive,
    repeatSampleMpn,
    repeatPositive,
    purgeGallons,
    purgeToClearVolumes,
    purgeToClearGal,
    purgeTimeMinAtRatedQ,
  };

  // ---- Pathway D: EPA GWR Raw Sample Tap + Chlorination Barrier ----
  const ctMgMinL = params.chlorineMgL * d.contactTimeMin;
  const logInactivation = Math.min(d.maxCtLog, d.kCtEcoliLogPerMgMinL * ctMgMinL);
  const rawChallengeMpn = Math.max(
    ambientPredictedMpn,
    gwudiPredictedMpn,
    initialGrabMpn,
    repeatSampleMpn
  );
  const currentRawTapMpn = Math.max(ambientPredictedMpn, gwudiPredictedMpn, repeatSampleMpn);
  const treatedTapMpn = rawChallengeMpn * Math.pow(10, -logInactivation);
  const distributionSafe = treatedTapMpn < d.epaPositiveMpn;
  const gwrTriggersBoilAdvisory = rawChallengeMpn >= d.epaPositiveMpn;

  const rawTapAndChlorine = {
    ctMgMinL,
    logInactivation,
    rawChallengeMpn,
    currentRawTapMpn,
    treatedTapMpn,
    distributionSafe,
    gwrTriggersBoilAdvisory,
  };

  const scorecards = buildScorecards(
    params,
    ambientAquifer,
    pumpingGwudi,
    idleBoreholeSlug,
    rawTapAndChlorine
  );

  return {
    params,
    defaults: ELK_REFUGE_DEFAULTS,
    ambientAquifer,
    pumpingGwudi,
    idleBoreholeSlug,
    rawTapAndChlorine,
    scorecards,
  };
}
