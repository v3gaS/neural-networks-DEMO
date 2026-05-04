import './styles/tokens.css';
import './styles/layout.css';
import './styles/components.css';

import {
  DEFAULT_INPUTS,
  INPUT_LABELS,
  OUTPUT_LABELS,
  SIM_TICK_MS,
} from './constants.js';
import { MLP } from './mlp.js';
import {
  addBurstDecisionSignals,
  spawnSignals,
  type ActiveSignal,
} from './signals.js';
import {
  applyScenario,
  computeSensors,
  createSimState,
  stepSimulation,
  type ScenarioId,
  type StepPolicyOptions,
} from './simulation.js';
import { NeuroNetworkViz } from './viz/nnWebGL.js';
import { SimCanvasView } from './viz/simView.js';
import { runEvolutionAsync } from './evolve.js';
import {
  decodeBrainFromHash,
  encodeBrainToHash,
  loadFromLocalStorage,
  saveToLocalStorage,
  type AppPersisted,
} from './brainShare.js';
import { explainWinner } from './explain.js';
import { runImitationEpoch } from './imitation.js';

let mlp = new MLP();
let inputs = [...DEFAULT_INPUTS];
let activations = mlp.forward(inputs);
let activeSignals: ActiveSignal[] = [];
let liveSignalsEnabled = true;
let animationTime = 0;
let mode: 'manual' | 'sim' = 'manual';
let paused = false;
const simState = createSimState();
let evolveCancelled = false;

function el<T extends HTMLElement>(id: string): T {
  const n = document.getElementById(id);
  if (!n) throw new Error(`Missing #${id}`);
  return n as T;
}

const nnMountEl = el<HTMLDivElement>('nn-mount');
const simMountEl = el<HTMLDivElement>('sim-mount');
const viz = new NeuroNetworkViz(nnMountEl);
const simView = new SimCanvasView(simMountEl);

function reducedMotionPreferred(): boolean {
  return window.matchMedia('(prefers-reduced-motion: reduce)').matches;
}

function readQualityHigh(): boolean {
  return el<HTMLSelectElement>('quality-select').value !== 'low';
}

function syncVizSettings(): void {
  viz.setQuality(readQualityHigh());
  viz.setReducedMotion(reducedMotionPreferred());
}

function refreshSignals(): void {
  activeSignals = spawnSignals(mlp, activations, liveSignalsEnabled);
}

function recomputeActivations(): void {
  activations = mlp.forward(inputs);
  refreshSignals();
}

function getScenario(): ScenarioId {
  const v = el<HTMLSelectElement>('scenario-select').value;
  if (
    v === 'default' ||
    v === 'forest' ||
    v === 'open-plain' ||
    v === 'night-raid'
  ) {
    return v;
  }
  return 'default';
}

function getWorldSeed(): number {
  const n = parseInt(el<HTMLInputElement>('world-seed').value, 10);
  return Number.isFinite(n) ? (n >>> 0) : 424242;
}

function getStepPolicy(): StepPolicyOptions {
  const pol = el<HTMLSelectElement>('policy-select').value;
  const temperature = parseFloat(el<HTMLInputElement>('temp-slider').value);
  return {
    policy: pol === 'softmax' ? 'softmax' : 'argmax',
    temperature: Number.isFinite(temperature) ? temperature : 0.42,
    rng: Math.random,
  };
}

function applyWorldFromUi(): void {
  applyScenario(simState, getScenario(), getWorldSeed());
  simView.draw(simState);
}

function syncSlidersFromMlp(): void {
  el<HTMLInputElement>('h1-slider').value = String(mlp.layerSizes[1]);
  el<HTMLInputElement>('h2-slider').value = String(mlp.layerSizes[2]);
  el('h1-val').textContent = String(mlp.layerSizes[1]);
  el('h2-val').textContent = String(mlp.layerSizes[2]);
  el('act-name').textContent = mlp.activationDisplayName();
}

function replaceBrain(data: AppPersisted): void {
  mlp = MLP.deserialize(data.brain);
  el<HTMLSelectElement>('scenario-select').value = data.scenario;
  syncSlidersFromMlp();
  applyWorldFromUi();
  inputs = computeSensors(simState);
  recomputeActivations();
  tickAllDom();
}

function updateNetworkStats(): void {
  el('network-stats').textContent = NeuroNetworkViz.formatStats(mlp);
}

function behaviorCategory(idx: number): string {
  if ([0, 1, 5, 6, 7].includes(idx)) return 'Movement / consumption';
  if ([2, 3, 11].includes(idx)) return 'Threat response';
  if ([4, 12].includes(idx)) return 'Rest / idle';
  if ([8, 9].includes(idx)) return 'Terminal';
  if (idx === 10) return 'Social';
  return 'Other';
}

function updateExplainPanel(winnerIdx: number): void {
  const panel = el<HTMLDivElement>('explain-panel');
  const paths = explainWinner(mlp, activations, winnerIdx);
  const lines = paths
    .map(
      (p) =>
        `<span class="explain-path">${p.layer}[${p.index}] score ${p.score.toFixed(3)}</span>`,
    )
    .join(' · ');
  panel.innerHTML = `
    <strong>Winner attribution</strong> (approx. path strength toward “${OUTPUT_LABELS[winnerIdx]}”): ${lines}
  `;
}

function updateOutputList(): void {
  const container = el<HTMLDivElement>('output-list');
  const out = activations[3];
  let maxIdx = 0;
  let maxVal = out[0];
  for (let i = 1; i < out.length; i++) {
    if (out[i] > maxVal) {
      maxVal = out[i];
      maxIdx = i;
    }
  }

  container.replaceChildren();
  out.forEach((val, idx) => {
    const row = document.createElement('div');
    const active = val > 0.62;
    const winner = idx === maxIdx && val > 0.55;
    row.className = [
      'output-item',
      active ? 'output-item--active' : '',
      winner ? 'output-item--winner' : '',
    ]
      .filter(Boolean)
      .join(' ');
    row.innerHTML = `
      <div class="output-item__top">
        <span class="output-item__label">${OUTPUT_LABELS[idx]}</span>
        <span class="output-item__cat">${behaviorCategory(idx)}</span>
      </div>
      <div class="output-item__bottom">
        <div class="output-item__bar" role="presentation">
          <div class="output-item__fill" style="width:${val * 100}%"></div>
        </div>
        <span class="output-item__pct">${(val * 100).toFixed(1)}%</span>
      </div>
    `;
    container.appendChild(row);
  });

  updateExplainPanel(maxIdx);
}

function updateInputDisplays(): void {
  INPUT_LABELS.forEach((_, idx) => {
    const slider = document.getElementById(`slider-${idx}`) as HTMLInputElement | null;
    const valDisplay = document.getElementById(`val-${idx}`) as HTMLSpanElement | null;
    if (!slider || !valDisplay) return;
    slider.value = String(inputs[idx]);
    valDisplay.textContent =
      mode === 'manual' ? inputs[idx].toFixed(3) : `${inputs[idx].toFixed(3)} (sim)`;
  });
}

function updateStatusPills(): void {
  el('agent-status').innerHTML = `
    <div class="status-pill">Hunger <strong>${(simState.internalHunger * 100).toFixed(0)}%</strong></div>
    <div class="status-pill">Thirst <strong>${(simState.internalThirst * 100).toFixed(0)}%</strong></div>
    <div class="status-pill">Health <strong>${(simState.internalHealth * 100).toFixed(0)}%</strong></div>
    <div class="status-pill">Time <strong>${(simState.simTime * 100).toFixed(0)}%</strong></div>
  `;
}

function tickAllDom(): void {
  updateNetworkStats();
  updateOutputList();
  updateInputDisplays();
}

function advanceParticles(dtNorm: number): void {
  const step = 0.019 * dtNorm;
  for (let i = activeSignals.length - 1; i >= 0; i--) {
    activeSignals[i].progress += step * activeSignals[i].speed;
    if (activeSignals[i].progress > 1.12) activeSignals.splice(i, 1);
  }
  if (
    liveSignalsEnabled &&
    mode === 'sim' &&
    !paused &&
    activeSignals.length < 12 &&
    Math.random() < 0.35
  ) {
    activeSignals = spawnSignals(mlp, activations, true);
  }
}

let lastFrame = performance.now();
function frame(now: number): void {
  const dt = Math.min(32, now - lastFrame);
  lastFrame = now;
  animationTime += dt * 0.001;
  const motionOk = !reducedMotionPreferred();
  advanceParticles(motionOk ? dt / 16 : dt / 32);
  viz.update(mlp, activations, activeSignals, animationTime);
  requestAnimationFrame(frame);
}

let simTimer: ReturnType<typeof setTimeout> | null = null;

function clearSimTimer(): void {
  if (simTimer !== null) {
    clearTimeout(simTimer);
    simTimer = null;
  }
}

function scheduleSimStep(): void {
  clearSimTimer();
  if (mode !== 'sim' || paused) return;
  simTimer = setTimeout(() => {
    simState.simTime = (simState.simTime + 0.0018) % 1;
    inputs = computeSensors(simState);
    activations = mlp.forward(inputs);
    stepSimulation(simState, activations[3], getStepPolicy());
    activeSignals = spawnSignals(mlp, activations, liveSignalsEnabled);
    tickAllDom();
    simView.draw(simState);
    updateStatusPills();
    scheduleSimStep();
  }, SIM_TICK_MS);
}

function switchMode(newMode: 'manual' | 'sim'): void {
  mode = newMode;
  el<HTMLButtonElement>('btn-manual').classList.toggle('mode-btn--active', newMode === 'manual');
  el<HTMLButtonElement>('btn-sim').classList.toggle('mode-btn--active', newMode === 'sim');

  const slidersRoot = el<HTMLDivElement>('input-sliders');
  slidersRoot.classList.toggle('input-sliders--locked', newMode === 'sim');

  if (newMode === 'manual') {
    paused = true;
    clearSimTimer();
    el<HTMLButtonElement>('pause-btn').textContent = 'Pause sim';
    updateInputDisplays();
  } else {
    paused = false;
    applyWorldFromUi();
    simState.internalHunger = inputs[0];
    simState.internalThirst = inputs[4];
    simState.internalHealth = inputs[7];
    simState.simTime = inputs[8];
    inputs = computeSensors(simState);
    activations = mlp.forward(inputs);
    simView.draw(simState);
    updateStatusPills();
    scheduleSimStep();
  }

  recomputeActivations();
  tickAllDom();
  simView.resize();
}

function randomizeWeights(): void {
  mlp.initWeights();
  recomputeActivations();
  tickAllDom();
}

function updateArchitecture(): void {
  const h1 = parseInt(el<HTMLInputElement>('h1-slider').value, 10);
  const h2 = parseInt(el<HTMLInputElement>('h2-slider').value, 10);
  el('h1-val').textContent = String(h1);
  el('h2-val').textContent = String(h2);
  mlp.setArchitecture(h1, h2);
  recomputeActivations();
  tickAllDom();
}

function cycleActivation(): void {
  mlp.cycleActivation();
  el('act-name').textContent = mlp.activationDisplayName();
  recomputeActivations();
  tickAllDom();
}

function animateSignalFlow(): void {
  const oldLive = liveSignalsEnabled;
  liveSignalsEnabled = true;
  refreshSignals();
  addBurstDecisionSignals(mlp, activations, activeSignals);

  const start = performance.now();
  const duration = 1800;

  function burstLoop(t: number): void {
    animationTime += 0.028;
    for (let i = activeSignals.length - 1; i >= 0; i--) {
      activeSignals[i].progress += 0.022 * (activeSignals[i].speed || 1);
      if (activeSignals[i].progress > 1.15) activeSignals.splice(i, 1);
    }
    viz.update(mlp, activations, activeSignals, animationTime);
    if (t - start < duration) {
      requestAnimationFrame(() => burstLoop(performance.now()));
    } else {
      liveSignalsEnabled = oldLive;
      refreshSignals();
      tickAllDom();
    }
  }
  requestAnimationFrame(() => burstLoop(performance.now()));
}

function toggleLiveSignals(): void {
  liveSignalsEnabled = !liveSignalsEnabled;
  const btn = el<HTMLButtonElement>('live-btn');
  btn.setAttribute('aria-pressed', liveSignalsEnabled ? 'true' : 'false');
  btn.textContent = liveSignalsEnabled ? 'Live signals: on' : 'Live signals: off';
  refreshSignals();
}

function togglePause(): void {
  if (mode !== 'sim') return;
  paused = !paused;
  el<HTMLButtonElement>('pause-btn').textContent = paused ? 'Resume sim' : 'Pause sim';
  if (!paused) scheduleSimStep();
  else clearSimTimer();
}

function resetInputs(): void {
  inputs = [...DEFAULT_INPUTS];
  recomputeActivations();
  tickAllDom();
}

function applyPreset(
  preset: 'starving' | 'thirsty-night' | 'fox-danger',
): void {
  if (mode !== 'manual') switchMode('manual');
  if (preset === 'starving') {
    inputs = [0.92, 0.25, 0.12, 0.88, 0.28, 0.6, 0.55, 0.7, 0.5];
  } else if (preset === 'thirsty-night') {
    inputs = [0.35, 0.7, 0.25, 0.65, 0.91, 0.4, 0.22, 0.85, 0.82];
  } else {
    inputs = [0.55, 0.48, 0.85, 0.18, 0.4, 0.5, 0.6, 0.65, 0.35];
  }
  recomputeActivations();
  tickAllDom();
}

function createInputSliders(): void {
  const container = el<HTMLDivElement>('input-sliders');
  container.replaceChildren();
  INPUT_LABELS.forEach((label, idx) => {
    const div = document.createElement('div');
    div.className = 'input-group';
    div.innerHTML = `
      <label for="slider-${idx}">
        <span>${label}</span>
        <span class="value" id="val-${idx}">${inputs[idx].toFixed(3)}</span>
      </label>
      <input type="range" id="slider-${idx}" min="0" max="1" step="0.001" value="${inputs[idx]}" />
    `;
    container.appendChild(div);
    const slider = div.querySelector(`#slider-${idx}`) as HTMLInputElement;
    const valDisplay = div.querySelector(`#val-${idx}`) as HTMLSpanElement;
    slider.addEventListener('input', () => {
      if (mode !== 'manual') return;
      inputs[idx] = parseFloat(slider.value);
      valDisplay.textContent = inputs[idx].toFixed(3);
      recomputeActivations();
      tickAllDom();
    });
    valDisplay.addEventListener('click', () => {
      if (mode !== 'manual') return;
      const raw = window.prompt(`Set ${label} (0–1):`, String(inputs[idx]));
      if (raw === null) return;
      const v = Math.max(0, Math.min(1, parseFloat(raw)));
      if (Number.isNaN(v)) return;
      inputs[idx] = v;
      slider.value = String(v);
      valDisplay.textContent = v.toFixed(3);
      recomputeActivations();
      tickAllDom();
    });
  });
}

function onResize(): void {
  viz.resize();
  simView.resize();
}

function persistAndNotify(): void {
  const payload: AppPersisted = {
    v: 1,
    brain: mlp.serialize(),
    scenario: getScenario(),
  };
  saveToLocalStorage(payload);
}

function copyBrainLink(): void {
  const payload: AppPersisted = {
    v: 1,
    brain: mlp.serialize(),
    scenario: getScenario(),
  };
  const base = `${location.origin}${location.pathname}${location.search}`;
  const link = `${base}${encodeBrainToHash(payload.brain, payload.scenario)}`;
  navigator.clipboard.writeText(link).then(
    () => {
      el('share-status').textContent = 'Link copied to clipboard.';
    },
    () => {
      el('share-status').textContent = 'Could not copy — copy from address bar after reload.';
    },
  );
}

async function runEvolveUi(): Promise<void> {
  const btn = el<HTMLButtonElement>('btn-evolve');
  const cancelBtn = el<HTMLButtonElement>('btn-evolve-cancel');
  const prog = el<HTMLProgressElement>('evo-progress');
  const status = el('evo-status');
  if (btn.disabled) return;
  evolveCancelled = false;
  btn.disabled = true;
  cancelBtn.hidden = false;
  const generations = parseInt(el<HTMLInputElement>('evo-generations').value, 10);
  const populationSize = parseInt(el<HTMLInputElement>('evo-pop').value, 10);

  const { best } = await runEvolutionAsync(
    mlp,
    {
      generations: Number.isFinite(generations) ? generations : 40,
      populationSize: Number.isFinite(populationSize) ? populationSize : 24,
      scenario: getScenario(),
    },
    (p) => {
      prog.value = Math.round((p.generation / p.generations) * 100);
      status.textContent = `Gen ${p.generation}/${p.generations} · best ${p.bestFitness.toFixed(1)} · mean ${p.meanFitness.toFixed(1)}`;
    },
    () => evolveCancelled,
  );

  mlp = best;
  syncSlidersFromMlp();
  inputs = mode === 'sim' ? computeSensors(simState) : inputs;
  recomputeActivations();
  tickAllDom();
  persistAndNotify();
  status.textContent = evolveCancelled ? 'Evolution cancelled.' : 'Done — best brain loaded.';
  btn.disabled = false;
  cancelBtn.hidden = true;
  prog.value = evolveCancelled ? prog.value : 100;
}

function trainImitationUi(): void {
  const st = el('imitation-status');
  let total = 0;
  const epochs = 36;
  const lr = 0.085;
  for (let e = 0; e < epochs; e++) {
    total += runImitationEpoch(mlp, lr);
  }
  st.textContent = `Imitation avg loss ≈ ${(total / epochs).toFixed(4)} (${epochs} epochs)`;
  recomputeActivations();
  tickAllDom();
  persistAndNotify();
}

function init(): void {
  createInputSliders();

  const hashPayload = decodeBrainFromHash(window.location.hash);
  const stored = loadFromLocalStorage();
  if (hashPayload) {
    replaceBrain(hashPayload);
  } else if (stored) {
    replaceBrain(stored);
  } else {
    applyWorldFromUi();
    inputs = computeSensors(simState);
    recomputeActivations();
  }

  tickAllDom();
  updateStatusPills();

  syncSlidersFromMlp();

  syncVizSettings();
  window.matchMedia('(prefers-reduced-motion: reduce)').addEventListener('change', syncVizSettings);
  el<HTMLSelectElement>('quality-select').addEventListener('change', syncVizSettings);

  el<HTMLButtonElement>('btn-manual').addEventListener('click', () => switchMode('manual'));
  el<HTMLButtonElement>('btn-sim').addEventListener('click', () => switchMode('sim'));
  el<HTMLButtonElement>('btn-reset-inputs').addEventListener('click', resetInputs);
  el<HTMLButtonElement>('preset-starving').addEventListener('click', () => applyPreset('starving'));
  el<HTMLButtonElement>('preset-thirsty').addEventListener('click', () => applyPreset('thirsty-night'));
  el<HTMLButtonElement>('preset-fox').addEventListener('click', () => applyPreset('fox-danger'));

  el<HTMLButtonElement>('btn-randomize').addEventListener('click', randomizeWeights);
  el<HTMLButtonElement>('live-btn').addEventListener('click', toggleLiveSignals);
  el<HTMLButtonElement>('btn-activation').addEventListener('click', cycleActivation);
  el<HTMLButtonElement>('btn-animate-flow').addEventListener('click', animateSignalFlow);

  el<HTMLInputElement>('h1-slider').addEventListener('input', updateArchitecture);
  el<HTMLInputElement>('h2-slider').addEventListener('input', updateArchitecture);

  el<HTMLSelectElement>('scenario-select').addEventListener('change', () => {
    applyWorldFromUi();
    if (mode === 'sim') {
      inputs = computeSensors(simState);
      recomputeActivations();
      tickAllDom();
    }
  });
  el<HTMLInputElement>('world-seed').addEventListener('change', () => {
    applyWorldFromUi();
    if (mode === 'sim') {
      inputs = computeSensors(simState);
      recomputeActivations();
      tickAllDom();
    }
  });

  el<HTMLInputElement>('temp-slider').addEventListener('input', () => {
    el('temp-val').textContent = parseFloat(el<HTMLInputElement>('temp-slider').value).toFixed(2);
  });

  el<HTMLButtonElement>('btn-copy-link').addEventListener('click', copyBrainLink);
  el<HTMLButtonElement>('btn-save-local').addEventListener('click', () => {
    persistAndNotify();
    el('share-status').textContent = 'Saved in local storage for next visit.';
  });

  el<HTMLButtonElement>('btn-evolve').addEventListener('click', () => {
    void runEvolveUi();
  });
  el<HTMLButtonElement>('btn-evolve-cancel').addEventListener('click', () => {
    evolveCancelled = true;
  });
  el<HTMLButtonElement>('btn-imitation').addEventListener('click', trainImitationUi);

  el<HTMLButtonElement>('btn-reset-world').addEventListener('click', () => {
    applyScenario(simState, getScenario(), getWorldSeed());
    simView.draw(simState);
    updateStatusPills();
    if (mode === 'sim') {
      inputs = computeSensors(simState);
      recomputeActivations();
      tickAllDom();
    }
  });
  el<HTMLButtonElement>('pause-btn').addEventListener('click', togglePause);
  el<HTMLButtonElement>('btn-exit-manual').addEventListener('click', () => switchMode('manual'));

  document.addEventListener('keydown', (e) => {
    if (e.key === '?') {
      e.preventDefault();
      window.alert(
        'Shortcuts:\nR — Randomize weights\nA — Animate signal flow\nS — Toggle manual / sim\nP — Pause sim\n? — This help',
      );
    }
    if (e.key.toLowerCase() === 'r') randomizeWeights();
    if (e.key.toLowerCase() === 'a') animateSignalFlow();
    if (e.key.toLowerCase() === 's') switchMode(mode === 'manual' ? 'sim' : 'manual');
    if (e.key.toLowerCase() === 'p' && mode === 'sim') togglePause();
  });

  new ResizeObserver(onResize).observe(nnMountEl);
  window.addEventListener('resize', onResize);
  onResize();

  requestAnimationFrame(frame);

  setTimeout(() => {
    refreshSignals();
  }, 280);
}

document.addEventListener('DOMContentLoaded', init);
