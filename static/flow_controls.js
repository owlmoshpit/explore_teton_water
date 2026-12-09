// Shared multi-scale playback clock and Tufte timeline scrubber widget
// Used across Map rail (#map), Cross-Section bar (#sections), and Risk Simulations Lab (#simulations).

import {
  FLOW_TIMELINE_TICKS,
  advancePlaybackDays,
  daysToSlider,
  formatFlowTimeLabel,
  getCadenceAdjacentDay,
  sliderToDays,
} from "./flow_model.js";

const PLAY_SPEED_OPTIONS = [
  { value: 0.5, label: "0.5×" },
  { value: 1, label: "1×" },
  { value: 2, label: "2×" },
  { value: 5, label: "5×" },
];

const MAX_DAYS = 1825;

/**
 * Attach a single shared RAF playback clock to a flowStore instance.
 * Advances timeDays non-linearly across daily -> weekly -> monthly -> yearly segments
 * via advancePlaybackDays(), auto-pausing cleanly at Day 1825 (5 yr).
 */
export function attachFlowPlaybackClock(flowStore, { baseFullCycleSec = 36 } = {}) {
  if (!flowStore) {
    throw new Error("attachFlowPlaybackClock requires a flowStore");
  }

  let rafId = null;
  let lastMs = 0;
  let destroyed = false;

  function stop() {
    if (rafId !== null) {
      cancelAnimationFrame(rafId);
      rafId = null;
    }
    lastMs = 0;
  }

  function step(nowMs) {
    rafId = null;
    if (destroyed) return;
    const st = flowStore.getState();
    if (!st.playing || document.hidden) {
      lastMs = 0;
      return;
    }

    const dtSec = lastMs ? Math.min(0.12, Math.max(0.001, (nowMs - lastMs) / 1000)) : 0.016;
    lastMs = nowMs;

    const nextDays = advancePlaybackDays(
      st.timeDays,
      dtSec,
      st.playSpeed || 1,
      baseFullCycleSec
    );

    if (nextDays >= MAX_DAYS) {
      flowStore.setState({ timeDays: MAX_DAYS, playing: false });
      return;
    }

    flowStore.setState({ timeDays: nextDays });
    if (!destroyed && flowStore.getState().playing && !document.hidden) {
      rafId = requestAnimationFrame(step);
    }
  }

  function sync(st) {
    if (destroyed) return;
    if (st && st.playing && !document.hidden) {
      if (rafId === null) {
        lastMs = 0;
        rafId = requestAnimationFrame(step);
      }
    } else {
      stop();
    }
  }

  const unsubscribe = flowStore.subscribe((next) => {
    sync(next);
  });

  function onVisibilityChange() {
    sync(flowStore.getState());
  }
  document.addEventListener("visibilitychange", onVisibilityChange);

  sync(flowStore.getState());

  return {
    destroy() {
      if (destroyed) return;
      destroyed = true;
      stop();
      unsubscribe();
      document.removeEventListener("visibilitychange", onVisibilityChange);
    },
  };
}

function isTickNearDay(days, tickDay) {
  const diff = Math.abs((Number(days) || 0) - tickDay);
  if (tickDay === 0) return diff <= 0.35;
  if (tickDay <= 7) return diff <= 0.45;
  if (tickDay <= 30) return diff <= 1.8;
  if (tickDay <= 365) return diff <= 9;
  return diff <= 25;
}

/**
 * Mount a reactive Tufte multi-scale playback bar inside containerEl.
 * Maps a 0..1000 range input through sliderToDays() / daysToSlider() with aligned
 * clickable tick marks at 0, 1d, 7d, 1m, 6m, 1y, 5y and cadence step buttons.
 */
export function mountFlowTimeline(
  containerEl,
  flowStore,
  { compact = false, onInteract = null } = {}
) {
  if (!containerEl || !flowStore) {
    return { destroy() {}, sync() {} };
  }

  const speedOptsHtml = PLAY_SPEED_OPTIONS.map(
    (opt) => `<option value="${opt.value}">${opt.label}</option>`
  ).join("");

  const ticksHtml = FLOW_TIMELINE_TICKS.map((t, idx) => {
    const pct = (daysToSlider(t.day) * 100).toFixed(3);
    const posCls =
      idx === 0
        ? " is-first"
        : idx === FLOW_TIMELINE_TICKS.length - 1
          ? " is-last"
          : "";
    return `<button type="button" class="ft-tick num${posCls}" data-day="${t.day}" style="left:${pct}%" title="Jump to ${t.label} (Day ${t.day})">${t.label}</button>`;
  }).join("");

  containerEl.innerHTML = `
    <div class="ft-root${compact ? " is-compact" : ""}">
      <div class="ft-top">
        <div class="ft-transport" role="group" aria-label="Plume playback controls">
          <button type="button" class="btn-action btn-action-sm ft-play-btn" aria-pressed="false">Play</button>
          <button type="button" class="ft-step-btn" data-step="-1" title="Previous cadence step" aria-label="Previous cadence step">‹</button>
          <button type="button" class="ft-step-btn" data-step="1" title="Next cadence step" aria-label="Next cadence step">›</button>
          <select class="select-compact ft-speed-select" aria-label="Playback speed">${speedOptsHtml}</select>
        </div>
        <span class="ft-time-label num" aria-live="off">Day 0</span>
      </div>
      <div class="ft-track-wrap">
        <input type="range" class="ft-slider" min="0" max="1000" step="1" value="0" aria-label="Elapsed transport time (multi-scale 0 to 5 years)">
        <div class="ft-ticks" role="group" aria-label="Timeline quick jumps">${ticksHtml}</div>
      </div>
    </div>
  `;

  const playBtn = containerEl.querySelector(".ft-play-btn");
  const stepPrevBtn = containerEl.querySelector('.ft-step-btn[data-step="-1"]');
  const stepNextBtn = containerEl.querySelector('.ft-step-btn[data-step="1"]');
  const speedSelect = containerEl.querySelector(".ft-speed-select");
  const timeLabel = containerEl.querySelector(".ft-time-label");
  const slider = containerEl.querySelector(".ft-slider");
  const tickBtns = Array.from(containerEl.querySelectorAll(".ft-tick"));

  function notifyInteract() {
    if (typeof onInteract === "function") {
      onInteract();
    }
  }

  function sync(st) {
    const state = st || flowStore.getState();
    const days = Number(state.timeDays) || 0;
    const playing = Boolean(state.playing);

    if (playBtn) {
      playBtn.textContent = playing ? "Pause" : "Play";
      playBtn.classList.toggle("is-active", playing);
      playBtn.setAttribute("aria-pressed", String(playing));
    }

    if (speedSelect) {
      const speedVal = Number(state.playSpeed) || 1;
      let bestOpt = "1";
      let bestDiff = Infinity;
      for (const opt of PLAY_SPEED_OPTIONS) {
        const diff = Math.abs(opt.value - speedVal);
        if (diff < bestDiff) {
          bestDiff = diff;
          bestOpt = String(opt.value);
        }
      }
      if (speedSelect.value !== bestOpt) {
        speedSelect.value = bestOpt;
      }
    }

    if (timeLabel) {
      timeLabel.textContent = formatFlowTimeLabel(days);
    }

    if (slider) {
      const uInt = Math.round(daysToSlider(days) * 1000);
      if (Number(slider.value) !== uInt) {
        slider.value = String(uInt);
      }
    }

    for (const btn of tickBtns) {
      const tDay = Number(btn.getAttribute("data-day"));
      btn.classList.toggle("is-active", isTickNearDay(days, tDay));
    }
  }

  function onPlayClick() {
    const st = flowStore.getState();
    if (st.playing) {
      flowStore.setState({ playing: false });
      return;
    }
    const startDays = (Number(st.timeDays) || 0) >= MAX_DAYS - 1 ? 0 : st.timeDays;
    flowStore.setState({
      plumeEnabled: true,
      timeDays: startDays,
      playing: true,
    });
    notifyInteract();
  }

  function onStepClick(dir) {
    const st = flowStore.getState();
    const nextDay = getCadenceAdjacentDay(st.timeDays, dir);
    flowStore.setState({
      plumeEnabled: true,
      timeDays: nextDay,
      playing: false,
    });
    notifyInteract();
  }

  function onSpeedChange() {
    const val = Number(speedSelect.value) || 1;
    flowStore.setState({ playSpeed: val });
  }

  function onSliderInput() {
    const u = Math.max(0, Math.min(1, (Number(slider.value) || 0) / 1000));
    const days = sliderToDays(u);
    flowStore.setState({
      plumeEnabled: true,
      timeDays: days,
      playing: false,
    });
    notifyInteract();
  }

  function onTicksClick(e) {
    const btn = e.target.closest(".ft-tick[data-day]");
    if (!btn) return;
    const day = Number(btn.getAttribute("data-day"));
    if (!Number.isFinite(day)) return;
    flowStore.setState({
      plumeEnabled: true,
      timeDays: day,
      playing: false,
    });
    notifyInteract();
  }

  const onPrev = () => onStepClick(-1);
  const onNext = () => onStepClick(1);
  const ticksContainer = containerEl.querySelector(".ft-ticks");

  playBtn?.addEventListener("click", onPlayClick);
  stepPrevBtn?.addEventListener("click", onPrev);
  stepNextBtn?.addEventListener("click", onNext);
  speedSelect?.addEventListener("change", onSpeedChange);
  slider?.addEventListener("input", onSliderInput);
  ticksContainer?.addEventListener("click", onTicksClick);

  const unsubscribe = flowStore.subscribe((next) => {
    sync(next);
  });

  sync(flowStore.getState());

  return {
    sync,
    destroy() {
      unsubscribe();
      playBtn?.removeEventListener("click", onPlayClick);
      stepPrevBtn?.removeEventListener("click", onPrev);
      stepNextBtn?.removeEventListener("click", onNext);
      speedSelect?.removeEventListener("change", onSpeedChange);
      slider?.removeEventListener("input", onSliderInput);
      ticksContainer?.removeEventListener("click", onTicksClick);
    },
  };
}
