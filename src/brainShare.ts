import type { MLPSerialized } from './mlp.js';
import type { ScenarioId } from './simulation.js';

/** Current key; older builds used `neuroagent-brain-v1`. */
export const STORAGE_KEY = 'nnvs-brain-v1';
const LEGACY_STORAGE_KEY = 'neuroagent-brain-v1';

export interface AppPersisted {
  v: 1;
  brain: MLPSerialized;
  scenario: ScenarioId;
}

export function encodeBrainToHash(brain: MLPSerialized, scenario: ScenarioId): string {
  const payload: AppPersisted = { v: 1, brain, scenario };
  const json = JSON.stringify(payload);
  return `#${btoa(unescape(encodeURIComponent(json)))}`;
}

function normalizeScenario(s: unknown): ScenarioId {
  if (
    s === 'forest' ||
    s === 'open-plain' ||
    s === 'night-raid' ||
    s === 'default'
  ) {
    return s;
  }
  return 'default';
}

export function decodeBrainFromHash(hash: string): AppPersisted | null {
  if (!hash.startsWith('#')) return null;
  const raw = hash.slice(1);
  if (!raw || raw === '') return null;
  try {
    const json = decodeURIComponent(escape(atob(raw)));
    const data = JSON.parse(json) as Partial<AppPersisted>;
    if (data.v !== 1 || !data.brain) return null;
    return { v: 1, brain: data.brain, scenario: normalizeScenario(data.scenario) };
  } catch {
    return null;
  }
}

export function saveToLocalStorage(payload: AppPersisted): void {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(payload));
    localStorage.removeItem(LEGACY_STORAGE_KEY);
  } catch {
    /* ignore quota */
  }
}

export function loadFromLocalStorage(): AppPersisted | null {
  try {
    for (const key of [STORAGE_KEY, LEGACY_STORAGE_KEY]) {
      const raw = localStorage.getItem(key);
      if (!raw) continue;
      const data = JSON.parse(raw) as Partial<AppPersisted>;
      if (data.v !== 1 || !data.brain) continue;
      const scenario = normalizeScenario(data.scenario);
      return { v: 1, brain: data.brain, scenario };
    }
    return null;
  } catch {
    return null;
  }
}
