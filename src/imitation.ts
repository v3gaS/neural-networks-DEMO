/** Labeled (inputs, target output class index) pairs for imitation fine-tuning. */
export const IMITATION_BATCH: { inputs: number[]; target: number; note: string }[] = [
  {
    note: 'Starving → seek food',
    inputs: [0.92, 0.25, 0.12, 0.88, 0.28, 0.6, 0.55, 0.7, 0.5],
    target: 0,
  },
  {
    note: 'Thirsty → seek water',
    inputs: [0.35, 0.7, 0.25, 0.65, 0.91, 0.4, 0.22, 0.85, 0.82],
    target: 6,
  },
  {
    note: 'Fox nearby → flee',
    inputs: [0.55, 0.48, 0.85, 0.18, 0.4, 0.5, 0.6, 0.65, 0.35],
    target: 3,
  },
  {
    note: 'Low health + fox smell → flee',
    inputs: [0.5, 0.55, 0.75, 0.35, 0.45, 0.5, 0.5, 0.35, 0.5],
    target: 3,
  },
  {
    note: 'Sated + safe → idle',
    inputs: [0.2, 0.7, 0.05, 0.8, 0.22, 0.55, 0.65, 0.9, 0.4],
    target: 4,
  },
];

export function runImitationEpoch(mlp: { trainImitationStep: (i: number[], t: number, lr: number) => number }, lr: number): number {
  let loss = 0;
  for (const row of IMITATION_BATCH) {
    loss += mlp.trainImitationStep(row.inputs, row.target, lr);
  }
  return loss / IMITATION_BATCH.length;
}
