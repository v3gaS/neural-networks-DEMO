import type { MLP } from './mlp.js';

export interface HiddenContribution {
  layer: 'hidden1' | 'hidden2';
  index: number;
  score: number;
}

/** Rough path-strength attribution for the winning output index. */
export function explainWinner(
  mlp: MLP,
  layerActs: number[][],
  winnerIdx: number,
): HiddenContribution[] {
  const h1 = layerActs[1];
  const h2 = layerActs[2];
  const [n1, n2] = [mlp.layerSizes[1], mlp.layerSizes[2]];
  const out: HiddenContribution[] = [];

  for (let j = 0; j < n2; j++) {
    const w = mlp.w3[j][winnerIdx];
    const score = Math.abs(h2[j] * w);
    out.push({ layer: 'hidden2', index: j, score });
  }

  for (let i = 0; i < n1; i++) {
    let acc = 0;
    for (let j = 0; j < n2; j++) {
      acc += h1[i] * mlp.w2[i][j] * h2[j] * mlp.w3[j][winnerIdx];
    }
    out.push({ layer: 'hidden1', index: i, score: Math.abs(acc) });
  }

  out.sort((a, b) => b.score - a.score);
  return out.slice(0, 6);
}
