import { OUTPUT_LABELS } from './constants.js';

export interface SimEntity {
  x: number;
  y: number;
  vx: number;
  vy: number;
}

export interface SimState {
  agent: SimEntity;
  food: { x: number; y: number };
  water: { x: number; y: number };
  fox: SimEntity;
  internalHunger: number;
  internalThirst: number;
  internalHealth: number;
  simTime: number;
  lastAction: string;
}

const WORLD = 300;
const MAX_DIST = 380;

export function createSimState(): SimState {
  return {
    agent: { x: 150, y: 150, vx: 0.4, vy: -0.3 },
    food: { x: 70, y: 70 },
    water: { x: 230, y: 230 },
    fox: { x: 200, y: 90, vx: 0.8, vy: -0.6 },
    internalHunger: 0.4,
    internalThirst: 0.35,
    internalHealth: 0.9,
    simTime: 0.4,
    lastAction: '',
  };
}

export function resetSimState(s: SimState): void {
  s.agent = { x: 150, y: 150, vx: 0.4, vy: -0.3 };
  s.food = { x: 70, y: 70 };
  s.water = { x: 230, y: 230 };
  s.fox = { x: 200, y: 90, vx: 0.8, vy: -0.6 };
  s.internalHunger = 0.42;
  s.internalThirst = 0.38;
  s.internalHealth = 0.88;
  s.simTime = 0.42;
  s.lastAction = '';
}

/** Build 9 sensor inputs from world + internals (matches legacy agent.html). */
export function computeSensors(s: SimState): number[] {
  const { agent, food, water, fox } = s;
  const foodDist = Math.min(1, Math.hypot(agent.x - food.x, agent.y - food.y) / MAX_DIST);
  const foxDistRaw = Math.hypot(agent.x - fox.x, agent.y - fox.y);
  const foxDist = Math.min(1, foxDistRaw / MAX_DIST);
  const smellFox = Math.max(0, 1 - foxDistRaw / (MAX_DIST * 0.55));
  const waterDist = Math.min(1, Math.hypot(agent.x - water.x, agent.y - water.y) / MAX_DIST);
  const buddyDist = 0.65;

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

export function stepSimulation(
  s: SimState,
  outputActivations: number[],
): void {
  let maxIdx = 0;
  let maxVal = outputActivations[0];
  for (let i = 1; i < outputActivations.length; i++) {
    if (outputActivations[i] > maxVal) {
      maxVal = outputActivations[i];
      maxIdx = i;
    }
  }

  s.lastAction = OUTPUT_LABELS[maxIdx] ?? '';

  const steerSpeed = 1.6;
  let targetX = s.agent.x;
  let targetY = s.agent.y;
  let shouldSteer = false;
  const { agent, food, water, fox } = s;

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
    if (Math.random() < 0.04) {
      targetX = 30 + Math.random() * 240;
      targetY = 30 + Math.random() * 240;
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
    agent.vx += (Math.random() - 0.5) * 0.8;
    agent.vy += (Math.random() - 0.5) * 0.8;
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
      agent.vx += (Math.random() - 0.5) * 0.3;
      agent.vy += (Math.random() - 0.5) * 0.3;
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
    if (Math.random() < 0.3) {
      food.x = 40 + Math.random() * 220;
      food.y = 40 + Math.random() * 220;
    }
  }

  const distToWater = Math.hypot(agent.x - water.x, agent.y - water.y);
  if ((maxIdx === 6 || maxIdx === 7) && distToWater < 16) {
    s.internalThirst = Math.max(0, s.internalThirst - 0.04);
  }

  const distToFox = Math.hypot(agent.x - fox.x, agent.y - fox.y);
  if (distToFox < 22) {
    s.internalHealth = Math.max(0.05, s.internalHealth - 0.012);
    const dx = agent.x - fox.x;
    const dy = agent.y - fox.y;
    const d = Math.hypot(dx, dy) || 1;
    agent.vx += (dx / d) * 2.2;
    agent.vy += (dy / d) * 2.2;
  }

  fox.x += fox.vx;
  fox.y += fox.vy;
  if (fox.x < 20 || fox.x > WORLD - 20) fox.vx *= -1;
  if (fox.y < 20 || fox.y > WORLD - 20) fox.vy *= -1;

  if (Math.random() < 0.035 && s.internalHealth > 0.4) {
    const dx = agent.x - fox.x;
    const dy = agent.y - fox.y;
    const d = Math.hypot(dx, dy) || 1;
    fox.vx = (dx / d) * 1.1;
    fox.vy = (dy / d) * 1.1;
  }
}

export const SIM_WORLD_SIZE = WORLD;
