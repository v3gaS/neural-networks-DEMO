import { describe, expect, it } from 'vitest';
import { MLP } from './mlp.js';
import {
  computeSensors,
  createSimState,
  applyScenario,
  selectActionIndex,
} from './simulation.js';

describe('MLP', () => {
  it('forward produces correct layer shapes', () => {
    const mlp = new MLP([9, 4, 4, 13]);
    const acts = mlp.forward(new Array(9).fill(0.5));
    expect(acts.length).toBe(4);
    expect(acts[0].length).toBe(9);
    expect(acts[1].length).toBe(4);
    expect(acts[2].length).toBe(4);
    expect(acts[3].length).toBe(13);
  });

  it('serialize round-trip preserves weights', () => {
    const a = new MLP([9, 5, 5, 13]);
    const b = MLP.deserialize(a.serialize());
    expect(b.toFlat()).toEqual(a.toFlat());
    expect(b.activation).toBe(a.activation);
  });
});

describe('policy', () => {
  it('selectActionIndex softmax returns valid index', () => {
    let call = 0;
    const rng = () => {
      call++;
      return (call % 997) / 997;
    };
    const idx = selectActionIndex([0.2, 0.8, 0.1, 0.4], {
      policy: 'softmax',
      temperature: 0.5,
      rng,
    });
    expect(idx).toBeGreaterThanOrEqual(0);
    expect(idx).toBeLessThan(4);
  });
});

describe('computeSensors', () => {
  it('returns nine values in 0–1 range for bounded internals', () => {
    const s = createSimState();
    applyScenario(s, 'default', 12345);
    const sen = computeSensors(s);
    expect(sen.length).toBe(9);
    for (const v of sen) {
      expect(v).toBeGreaterThanOrEqual(0);
      expect(v).toBeLessThanOrEqual(1);
    }
  });
});
