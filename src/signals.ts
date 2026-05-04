import type { MLP } from './mlp.js';

export interface ActiveSignal {
  layer: 0 | 1 | 2;
  src: number;
  dst: number;
  progress: number;
  speed: number;
  strength: number;
  hue: number;
}

const MAX_SIGNALS = 45;

export function spawnSignals(
  mlp: MLP,
  layerActivations: number[][],
  liveSignalsEnabled: boolean,
): ActiveSignal[] {
  if (!liveSignalsEnabled || layerActivations.length < 4) return [];

  const newSignals: ActiveSignal[] = [];
  const ls = mlp.layerSizes;

  const wMat0 = mlp.w1;
  for (let i = 0; i < ls[0]; i++) {
    for (let j = 0; j < ls[1]; j++) {
      const flow = layerActivations[0][i] * Math.abs(wMat0[i][j]);
      if (flow > 0.18) {
        const strength = Math.min(1, flow * 1.6);
        const num = strength > 0.55 && Math.random() > 0.6 ? 2 : 1;
        for (let k = 0; k < num; k++) {
          if (newSignals.length < MAX_SIGNALS) {
            newSignals.push({
              layer: 0,
              src: i,
              dst: j,
              progress: k * 0.35 + Math.random() * 0.15,
              speed: 0.75 + Math.random() * 0.7,
              strength,
              hue: wMat0[i][j] > 0 ? 145 : 355,
            });
          }
        }
      }
    }
  }

  const wMat1 = mlp.w2;
  for (let i = 0; i < ls[1]; i++) {
    for (let j = 0; j < ls[2]; j++) {
      const flow = layerActivations[1][i] * Math.abs(wMat1[i][j]);
      if (flow > 0.2) {
        const strength = Math.min(1, flow * 1.5);
        const num = strength > 0.5 && Math.random() > 0.65 ? 2 : 1;
        for (let k = 0; k < num; k++) {
          if (newSignals.length < MAX_SIGNALS) {
            newSignals.push({
              layer: 1,
              src: i,
              dst: j,
              progress: k * 0.4 + Math.random() * 0.2,
              speed: 0.85 + Math.random() * 0.55,
              strength,
              hue: wMat1[i][j] > 0 ? 140 : 0,
            });
          }
        }
      }
    }
  }

  const wMat2 = mlp.w3;
  for (let i = 0; i < ls[2]; i++) {
    for (let j = 0; j < ls[3]; j++) {
      const flow = layerActivations[2][i] * Math.abs(wMat2[i][j]);
      if (flow > 0.12) {
        const strength = Math.min(1, flow * 1.8);
        const num = strength > 0.45 ? (Math.random() > 0.4 ? 2 : 1) : 1;
        for (let k = 0; k < num; k++) {
          if (newSignals.length < MAX_SIGNALS) {
            newSignals.push({
              layer: 2,
              src: i,
              dst: j,
              progress: k * 0.3 + Math.random() * 0.25,
              speed: 0.9 + Math.random() * 0.5,
              strength,
              hue: wMat2[i][j] > 0 ? 135 : 5,
            });
          }
        }
      }
    }
  }

  return newSignals;
}

export function addBurstDecisionSignals(
  mlp: MLP,
  layerActivations: number[][],
  activeSignals: ActiveSignal[],
): void {
  const outActs = layerActivations[3];
  for (let j = 0; j < mlp.layerSizes[3]; j++) {
    if (outActs[j] > 0.45) {
      for (let i = 0; i < Math.min(4, mlp.layerSizes[2]); i++) {
        if (activeSignals.length < 55) {
          activeSignals.push({
            layer: 2,
            src: i,
            dst: j,
            progress: -0.15 + Math.random() * 0.3,
            speed: 1.1 + Math.random() * 0.4,
            strength: outActs[j] * 0.9,
            hue: 55,
          });
        }
      }
    }
  }
}
