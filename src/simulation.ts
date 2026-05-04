import { OUTPUT_LABELS } from './constants.js';
import { mulberry32 } from './rng.js';

export interface SimEntity {
  x: number;
  y: number;
  vx: number;
  vy: number;
}

export type ScenarioId = 'default' | 'forest' | 'open-plain' | 'night-raid';

export interface SimState {
  agent: SimEntity;
  food: { x: number; y: number };
  water: { x: number; y: number };
  fox: SimEntity;
  buddy: SimEntity;
  internalHunger: number;
  internalThirst: number;
  internalHealth: number;
  simTime: number;
  lastAction: string;
  scenario: ScenarioId;
}

export interface StepPolicyOptions {
  policy: 'argmax' | 'softmax';
  temperature: number;
  rng: () => number;
}

export interface SimEvalStats {
  foodEvents: number;
  waterEvents: number;
  foxDamage: number;
  steps: number;
}

const WORLD = 300;
const MAX_DIST = 380;

export function createSimState(): SimState {
  return {
    agent: { x: 150, y: 150, vx: 0.4, vy: -0.3 },
    food: { x: 70, y: 70 },
    water: { x: 230, y: 230 },
    fox: { x: 200, y: 90, vx: 0.8, vy: -0.6 },
    buddy: { x: 120, y: 200, vx: 0.25, vy: 0.18 },
    internalHunger: 0.4,
    internalThirst: 0.35,
    internalHealth: 0.9,
    simTime: 0.4,
    lastAction: '',
    scenario: 'default',
  };
}

export function resetSimState(s: SimState): void {
  applyScenario(s, s.scenario, Date.now() % 100000);
}

/** Scenario-specific layout and dynamics (deterministic from seed). */
export function applyScenario(s: SimState, scenario: ScenarioId, seed: number): void {
  s.scenario = scenario;
  const rng = mulberry32(seed);

  s.agent = { x: 150, y: 150, vx: 0.4, vy: -0.3 };
  s.lastAction = '';

  switch (scenario) {
    case 'default': {
      s.food = { x: 70, y: 70 };
      s.water = { x: 230, y: 230 };
      s.fox = { x: 200, y: 90, vx: 0.8, vy: -0.6 };
      s.buddy = { x: 120, y: 200, vx: 0.25, vy: 0.18 };
      s.internalHunger = 0.42;
      s.internalThirst = 0.38;
      s.internalHealth = 0.88;
      s.simTime = 0.42;
      break;
    }
    case 'forest': {
      s.food = { x: 55 + rng() * 80, y: 40 + rng() * 90 };
      s.water = { x: 180 + rng() * 70, y: 160 + rng() * 90 };
      s.fox = { x: 240, y: 80, vx: 0.55, vy: -0.45 };
      s.buddy = { x: 100 + rng() * 40, y: 120 + rng() * 50, vx: 0.15, vy: 0.22 };
      s.internalHunger = 0.45;
      s.internalThirst = 0.4;
      s.internalHealth = 0.85;
      s.simTime = 0.35 + rng() * 0.2;
      break;
    }
    case 'open-plain': {
      s.food = { x: 260, y: 60 };
      s.water = { x: 50, y: 240 };
      s.fox = { x: 150, y: 40, vx: 1.05, vy: 0.55 };
      s.buddy = { x: 220, y: 220, vx: -0.2, vy: -0.15 };
      s.internalHunger = 0.38;
      s.internalThirst = 0.36;
      s.internalHealth = 0.92;
      s.simTime = 0.2 + rng() * 0.15;
      break;
    }
    case 'night-raid': {
      s.food = { x: 90, y: 210 };
      s.water = { x: 210, y: 90 };
      s.fox = { x: 40, y: 150, vx: 1.2, vy: 0.35 };
      s.buddy = { x: 250, y: 250, vx: 0.1, vy: -0.1 };
      s.internalHunger = 0.48;
      s.internalThirst = 0.42;
      s.internalHealth = 0.78;
      s.simTime = 0.72 + rng() * 0.08;
      break;
    }
  }
}

/** Build 9 sensor inputs from world + internals. */
export function computeSensors(s: SimState): number[] {
  const { agent, food, water, fox, buddy } = s;
  const foodDist = Math.min(1, Math.hypot(agent.x - food.x, agent.y - food.y) / MAX_DIST);
  const foxDistRaw = Math.hypot(agent.x - fox.x, agent.y - fox.y);
  const foxDist = Math.min(1, foxDistRaw / MAX_DIST);
  const smellFox = Math.max(0, 1 - foxDistRaw / (MAX_DIST * 0.55));
  const waterDist = Math.min(1, Math.hypot(agent.x - water.x, agent.y - water.y) / MAX_DIST);
  const buddyDist = Math.min(1, Math.hypot(agent.x - buddy.x, agent.y - buddy.y) / MAX_DIST);

  return [
    Math.max(0, Math.min(1, s.internalHunger)),
    foodDist,
    smellFox,
    foxDist,
    Math.max(0, Math.min(1, s.internalThirst)),
    buddyDist,
    waterDist,
    Math.max(0.1, Math.min(1, s.internalHealth)),
    s.simTime % 1,
  ];
}

export function softmaxSample(
  logits: number[],
  temperature: number,
  rng: () => number,
): number {
  if (logits.length === 0) return 0;
  const t = Math.max(1e-6, temperature);
  let max = logits[0];
  for (let i = 1; i < logits.length; i++) if (logits[i] > max) max = logits[i];
  const exps: number[] = new Array(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    const v = Math.exp((logits[i] - max) / t);
    exps[i] = v;
    sum += v;
  }
  if (sum <= 0) return 0;
  let r = rng() * sum;
  for (let i = 0; i < logits.length; i++) {
    r -= exps[i];
    if (r <= 0) return i;
  }
  return logits.length - 1;
}

export function selectActionIndex(
  outputActivations: number[],
  options: StepPolicyOptions,
): number {
  if (options.policy === 'argmax') {
    let maxIdx = 0;
    let maxVal = outputActivations[0];
    for (let i = 1; i < outputActivations.length; i++) {
      if (outputActivations[i] > maxVal) {
        maxVal = outputActivations[i];
        maxIdx = i;
      }
    }
    return maxIdx;
  }
  return softmaxSample(outputActivations, options.temperature, options.rng);
}

function stepBuddy(s: SimState, rng: () => number): void {
  const b = s.buddy;
  b.x += b.vx;
  b.y += b.vy;
  if (b.x < 25 || b.x > WORLD - 25) b.vx *= -1;
  if (b.y < 25 || b.y > WORLD - 25) b.vy *= -1;
  if (rng() < 0.02) {
    b.vx += (rng() - 0.5) * 0.4;
    b.vy += (rng() - 0.5) * 0.4;
    const cap = 0.9;
    b.vx = Math.max(-cap, Math.min(cap, b.vx));
    b.vy = Math.max(-cap, Math.min(cap, b.vy));
  }
}

export function stepSimulation(
  s: SimState,
  outputActivations: number[],
  policy: StepPolicyOptions = {
    policy: 'argmax',
    temperature: 0.35,
    rng: Math.random,
  },
  evalStats?: SimEvalStats,
): void {
  const rng = policy.rng;
  const maxIdx = selectActionIndex(outputActivations, policy);

  s.lastAction = OUTPUT_LABELS[maxIdx] ?? '';

  const steerSpeed = 1.6;
  let targetX = s.agent.x;
  let targetY = s.agent.y;
  let shouldSteer = false;
  const { agent, food, water, fox } = s;

  const prevHealth = s.internalHealth;

  if (maxIdx === 0 || maxIdx === 1) {
    targetX = food.x;
    targetY = food.y;
    shouldSteer = true;
  } else if (maxIdx === 3) {
    const dx = agent.x - fox.x;
    const dy = agent.y - fox.y;
    const d = Math.hypot(dx, dy) || 1;
    targetX = agent.x + (dx / d) * 120;
    targetY = agent.y + (dy / d) * 120;
    shouldSteer = true;
  } else if (maxIdx === 6 || maxIdx === 7) {
    targetX = water.x;
    targetY = water.y;
    shouldSteer = true;
  } else if (maxIdx === 5) {
    if (rng() < 0.04) {
      targetX = 30 + rng() * 240;
      targetY = 30 + rng() * 240;
      shouldSteer = true;
    }
  } else if (maxIdx === 9 || maxIdx === 8) {
    agent.vx *= 0.3;
    agent.vy *= 0.3;
    s.internalHealth = Math.max(0, s.internalHealth - 0.008);
  } else if (maxIdx === 12) {
    agent.vx *= 0.85;
    agent.vy *= 0.85;
  } else if (maxIdx === 11) {
    agent.vx += (rng() - 0.5) * 0.8;
    agent.vy += (rng() - 0.5) * 0.8;
  }

  if (shouldSteer) {
    const dx = targetX - agent.x;
    const dy = targetY - agent.y;
    const dist = Math.hypot(dx, dy) || 1;
    const targetVx = (dx / dist) * steerSpeed;
    const targetVy = (dy / dist) * steerSpeed;
    agent.vx = agent.vx * 0.75 + targetVx * 0.25;
    agent.vy = agent.vy * 0.75 + targetVy * 0.25;
  } else {
    agent.vx *= 0.96;
    agent.vy *= 0.96;
    if (maxIdx === 4 || maxIdx === 5) {
      agent.vx += (rng() - 0.5) * 0.3;
      agent.vy += (rng() - 0.5) * 0.3;
    }
  }

  agent.x += agent.vx;
  agent.y += agent.vy;

  if (agent.x < 15) {
    agent.x = 15;
    agent.vx *= -0.6;
  }
  if (agent.x > WORLD - 15) {
    agent.x = WORLD - 15;
    agent.vx *= -0.6;
  }
  if (agent.y < 15) {
    agent.y = 15;
    agent.vy *= -0.6;
  }
  if (agent.y > WORLD - 15) {
    agent.y = WORLD - 15;
    agent.vy *= -0.6;
  }

  s.internalHunger = Math.min(1, s.internalHunger + 0.00055);
  s.internalThirst = Math.min(1, s.internalThirst + 0.00065);

  const distToFood = Math.hypot(agent.x - food.x, agent.y - food.y);
  if ((maxIdx === 0 || maxIdx === 1) && distToFood < 18) {
    s.internalHunger = Math.max(0, s.internalHunger - 0.035);
    if (evalStats) evalStats.foodEvents += 1;
    if (rng() < 0.3) {
      food.x = 40 + rng() * 220;
      food.y = 40 + rng() * 220;
    }
  }

  const distToWater = Math.hypot(agent.x - water.x, agent.y - water.y);
  if ((maxIdx === 6 || maxIdx === 7) && distToWater < 16) {
    s.internalThirst = Math.max(0, s.internalThirst - 0.04);
    if (evalStats) evalStats.waterEvents += 1;
  }

  const distToFox = Math.hypot(agent.x - fox.x, agent.y - fox.y);
  if (distToFox < 22) {
    s.internalHealth = Math.max(0.05, s.internalHealth - 0.012);
    if (evalStats) evalStats.foxDamage += prevHealth - s.internalHealth;
    const dx = agent.x - fox.x;
    const dy = agent.y - fox.y;
    const d = Math.hypot(dx, dy) || 1;
    agent.vx += (dx / d) * 2.2;
    agent.vy += (dy / d) * 2.2;
  }

  let foxChaseBias = 0.035;
  if (s.scenario === 'night-raid') foxChaseBias = 0.055;
  if (s.scenario === 'forest') foxChaseBias = 0.025;

  fox.x += fox.vx;
  fox.y += fox.vy;
  if (fox.x < 20 || fox.x > WORLD - 20) fox.vx *= -1;
  if (fox.y < 20 || fox.y > WORLD - 20) fox.vy *= -1;

  if (rng() < foxChaseBias && s.internalHealth > 0.4) {
    const dx = agent.x - fox.x;
    const dy = agent.y - fox.y;
    const d = Math.hypot(dx, dy) || 1;
    const chase = s.scenario === 'open-plain' ? 1.35 : 1.1;
    fox.vx = (dx / d) * chase;
    fox.vy = (dy / d) * chase;
  }

  stepBuddy(s, rng);

  if (evalStats) evalStats.steps += 1;
}

/** Aggregate fitness for evolution / comparison (higher is better). */
export function fitnessFromStats(stats: SimEvalStats, finalHealth: number): number {
  return (
    stats.steps * 0.08 +
    stats.foodEvents * 4.2 +
    stats.waterEvents * 4.0 -
    stats.foxDamage * 18 -
    (1 - finalHealth) * 12
  );
}

export function createEvalStats(): SimEvalStats {
  return { foodEvents: 0, waterEvents: 0, foxDamage: 0, steps: 0 };
}

export const SIM_WORLD_SIZE = WORLD;
