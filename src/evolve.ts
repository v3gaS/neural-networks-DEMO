import type { MLP } from './mlp.js';
import {
  applyScenario,
  computeSensors,
  createEvalStats,
  createSimState,
  fitnessFromStats,
  stepSimulation,
  type ScenarioId,
  type SimEvalStats,
  type StepPolicyOptions,
} from './simulation.js';
import { mulberry32 } from './rng.js';

export interface EvolutionConfig {
  populationSize: number;
  generations: number;
  evalSteps: number;
  scenario: ScenarioId;
  evalSeed: number;
  mutationRate: number;
  mutationSigma: number;
  eliteCount: number;
}

export interface EvolutionProgress {
  generation: number;
  generations: number;
  bestFitness: number;
  meanFitness: number;
  bestGenome: number[];
}

const DEFAULT_CONFIG: EvolutionConfig = {
  populationSize: 24,
  generations: 40,
  evalSteps: 2200,
  scenario: 'default',
  evalSeed: 42,
  mutationRate: 0.14,
  mutationSigma: 0.22,
  eliteCount: 2,
};

function evaluateIndividual(
  genome: MLP,
  evalSteps: number,
  scenario: ScenarioId,
  evalSeed: number,
): { fitness: number; stats: SimEvalStats } {
  const rng = mulberry32(evalSeed);
  const s = createSimState();
  applyScenario(s, scenario, evalSeed);
  const stats = createEvalStats();
  const policy: StepPolicyOptions = {
    policy: 'argmax',
    temperature: 0.35,
    rng,
  };

  const stepRng = rng;
  for (let t = 0; t < evalSteps; t++) {
    s.simTime = (s.simTime + 0.0018) % 1;
    const inputs = computeSensors(s);
    const acts = genome.forward(inputs);
    const out = acts[3];
    stepSimulation(
      s,
      out,
      {
        ...policy,
        rng: stepRng,
      },
      stats,
    );
    if (s.internalHealth <= 0.06 && s.internalHunger > 0.95 && s.internalThirst > 0.95) {
      break;
    }
  }

  const fitness = fitnessFromStats(stats, s.internalHealth);
  return { fitness, stats };
}

function crossover(a: number[], b: number[], rng: () => number): number[] {
  const out = new Array(a.length);
  for (let i = 0; i < a.length; i++) {
    out[i] = rng() < 0.5 ? a[i] : b[i];
  }
  return out;
}

function mutate(flat: number[], rng: () => number, rate: number, sigma: number): void {
  for (let i = 0; i < flat.length; i++) {
    if (rng() < rate) {
      flat[i] += (rng() - 0.5) * 2 * sigma;
    }
  }
}

function runOneGeneration(
  template: MLP,
  population: number[][],
  cfg: EvolutionConfig,
  gen: number,
  bestEver: MLP,
  bestFitness: number,
): { population: number[][]; bestEver: MLP; bestFitness: number; progress: EvolutionProgress } {
  const scored: { flat: number[]; fitness: number }[] = [];
  const seedOffset = gen * 9973;

  for (let i = 0; i < population.length; i++) {
    const ind = template.clone();
    ind.setFromFlat(population[i]);
    const { fitness } = evaluateIndividual(
      ind,
      cfg.evalSteps,
      cfg.scenario,
      cfg.evalSeed + seedOffset + i * 17,
    );
    scored.push({ flat: population[i], fitness });
  }

  scored.sort((a, b) => b.fitness - a.fitness);
  const meanFitness = scored.reduce((s, x) => s + x.fitness, 0) / scored.length;

  let nextBestEver = bestEver;
  let nextBestFitness = bestFitness;
  if (scored[0].fitness > nextBestFitness) {
    nextBestFitness = scored[0].fitness;
    nextBestEver = template.clone();
    nextBestEver.setFromFlat(scored[0].flat);
  }

  const progress: EvolutionProgress = {
    generation: gen + 1,
    generations: cfg.generations,
    bestFitness: scored[0].fitness,
    meanFitness,
    bestGenome: scored[0].flat.slice(),
  };

  const next: number[][] = [];
  const elite = Math.min(cfg.eliteCount, scored.length);
  for (let e = 0; e < elite; e++) {
    next.push(scored[e].flat.slice());
  }

  const rng = mulberry32(cfg.evalSeed + gen * 4042322161);
  while (next.length < cfg.populationSize) {
    const ia = Math.floor(rng() ** 2 * scored.length);
    const ib = Math.floor(rng() ** 2 * scored.length);
    const parentA = scored[Math.min(ia, scored.length - 1)].flat;
    const parentB = scored[Math.min(ib, scored.length - 1)].flat;
    let child = crossover(parentA, parentB, rng);
    child = child.slice();
    mutate(child, rng, cfg.mutationRate, cfg.mutationSigma);
    next.push(child);
  }

  return {
    population: next,
    bestEver: nextBestEver,
    bestFitness: nextBestFitness,
    progress,
  };
}

export function runEvolution(
  template: MLP,
  config: Partial<EvolutionConfig> = {},
  onProgress?: (p: EvolutionProgress) => void,
): { best: MLP; history: EvolutionProgress[] } {
  const cfg = { ...DEFAULT_CONFIG, ...config };
  const history: EvolutionProgress[] = [];
  let population: number[][] = [];

  const base = template.clone();
  const rngGen = mulberry32(cfg.evalSeed ^ 0x9e3779b9);

  for (let i = 0; i < cfg.populationSize; i++) {
    const g = base.clone();
    if (i > 0) {
      const f = g.toFlat();
      mutate(f, rngGen, 0.35, 0.5);
      g.setFromFlat(f);
    }
    population.push(g.toFlat());
  }

  let bestEver: MLP = base.clone();
  let bestFitness = -Infinity;

  for (let gen = 0; gen < cfg.generations; gen++) {
    const step = runOneGeneration(template, population, cfg, gen, bestEver, bestFitness);
    population = step.population;
    bestEver = step.bestEver;
    bestFitness = step.bestFitness;
    history.push(step.progress);
    onProgress?.(step.progress);
  }

  return { best: bestEver, history };
}

export async function runEvolutionAsync(
  template: MLP,
  config: Partial<EvolutionConfig> = {},
  onProgress?: (p: EvolutionProgress) => void,
  isCancelled?: () => boolean,
): Promise<{ best: MLP; history: EvolutionProgress[] }> {
  const cfg = { ...DEFAULT_CONFIG, ...config };
  const history: EvolutionProgress[] = [];
  let population: number[][] = [];

  const base = template.clone();
  const rngGen = mulberry32(cfg.evalSeed ^ 0x9e3779b9);

  for (let i = 0; i < cfg.populationSize; i++) {
    const g = base.clone();
    if (i > 0) {
      const f = g.toFlat();
      mutate(f, rngGen, 0.35, 0.5);
      g.setFromFlat(f);
    }
    population.push(g.toFlat());
  }

  let bestEver: MLP = base.clone();
  let bestFitness = -Infinity;

  for (let gen = 0; gen < cfg.generations; gen++) {
    if (isCancelled?.()) {
      break;
    }
    const step = runOneGeneration(template, population, cfg, gen, bestEver, bestFitness);
    population = step.population;
    bestEver = step.bestEver;
    bestFitness = step.bestFitness;
    history.push(step.progress);
    onProgress?.(step.progress);
    await new Promise<void>((r) => setTimeout(r, 0));
  }

  return { best: bestEver, history };
}

export { DEFAULT_CONFIG };
