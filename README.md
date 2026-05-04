# Neural Network Visual Simulator (NNVS)

**Official repository:** [github.com/v3gaS/neural-networks-DEMO](https://github.com/v3gaS/neural-networks-DEMO)

**Search-friendly:** *neural network visualizer*, *MLP visualization*, *Three.js brain graph*, *autonomous agent demo*, *browser machine learning education*.

An interactive **multi-layer perceptron (MLP)** “brain” for a small autonomous agent, visualized in real time in the browser. The network is drawn in **WebGL (Three.js)** with bloom, instanced neurons, weighted edges, and flowing signal particles. A top-down world uses **high-DPI Canvas2D** (gradients, trails, day/night). You can drive inputs manually, run a live simulation, **evolve** or **imitation-train** weights, and **share** a reproducible brain via URL or local storage.

> **If you use or adapt this project, please give credit** by linking to [**this repository**](https://github.com/v3gaS/neural-networks-DEMO) and mentioning the project name. See [Attribution](#attribution) below.

## For visitors on GitHub

| What to open | Purpose |
|--------------|---------|
| This **README** | Install, features, layout, community |
| [`agent.md`](./agent.md) | Deeper concept + teaching notes |
| [`package.json`](./package.json) | Scripts and dependencies |
| [`index.html`](./index.html) + [`src/`](./src/) | **Current app** (Vite + TypeScript) — the main experience |
| [`agent.html`](./agent.html) | Legacy **single-file** build (no bundler) for quick static hosting |
| [`legacy/agent.html`](./legacy/agent.html) | Copy of the legacy reference |
| [`LICENSE`](./LICENSE) | MIT License |

**Primary entry for development:** clone the repo, then `npm install` and `npm run dev` — the UI loads from Vite’s dev server.

```bash
git clone https://github.com/v3gaS/neural-networks-DEMO.git
cd neural-networks-DEMO
```

## Quick start

```bash
npm install
npm run dev
```

Open the URL Vite prints (usually `http://localhost:5173`).

| Script | Command |
|--------|---------|
| Dev server | `npm run dev` |
| Production build | `npm run build` → output in `dist/` |
| Preview build | `npm run preview` |
| Unit tests | `npm test` |

## Features (current)

### Visualization & interaction

- **Manual vs autonomous sim** — toggle mode; in manual mode, nine sensor sliders drive the network live.
- **Presets** — Starving, Thirsty night, Fox nearby (snap inputs for teaching).
- **Architecture** — Adjustable hidden layer sizes (sliders), **activation** cycle (Sigmoid / ReLU / Tanh).
- **Live signals** — Particles along edges scaled by activation × weight; toggle on/off.
- **Animate signal flow** — Burst demo along active paths.
- **Quality** — High vs Low GPU load (bloom / particle density).
- **Winner attribution** — Approximate path-strength explanation for the winning output.
- **Keyboard** — `R` randomize weights, `A` animate flow, `S` toggle mode, `P` pause (sim), `?` help.

`prefers-reduced-motion` reduces motion in the 3D view and particles.

### Simulation world

- **Sensors** — Hunger, food distance, fox smell / distance, thirst, **buddy distance**, water distance, health, time of day (nine inputs).
- **Buddy entity** — Moves in the world; buddy distance is a real geometric sensor (not hardcoded).
- **Entities** — Agent, food, water, fox predator.
- **Scenarios** — Default, Forest, Open plain, Night raid (layout + tuning vary).
- **Deterministic seed** — World layout/scenario can be reproduced from the **World seed** field.
- **Action policy** — **Argmax** (deterministic winner) or **softmax sampling** with adjustable temperature.

### Learning & persistence

- **Evolution** — Genetic algorithm over weight vectors; fitness from survival, eating/drinking events, and fox damage (see `simulation.ts`). Progress UI with cancel; best genome loads into the live brain when finished.
- **Imitation training** — Small supervised batch (preset input → desired action) using **SGD / backprop** steps (`trainImitationStep` in `mlp.ts`).
- **Share brain** — **Copy link** encodes brain + scenario in the URL hash; **Save locally** uses `localStorage`.
- **Tests** — `npm test` (Vitest): MLP shapes, serialize round-trip, sensor bounds, policy index.

## Project layout

| Path | Role |
|------|------|
| `src/mlp.ts` | MLP forward, activations, serialize, imitation step |
| `src/rng.ts` | Seeded PRNG (deterministic evals) |
| `src/simulation.ts` | World, sensors, scenarios, policy, fitness |
| `src/signals.ts` | Live signal particles |
| `src/evolve.ts` | Evolution loop (sync + async) |
| `src/explain.ts` | Winner attribution |
| `src/imitation.ts` | Imitation batch + epoch helper |
| `src/brainShare.ts` | URL hash + `localStorage` snapshot |
| `src/viz/nnWebGL.ts` | Three.js brain + postprocessing |
| `src/viz/nnGraph.ts` | Layout + edge splines |
| `src/viz/simView.ts` | Canvas2D world |
| `src/main.ts` | UI wiring + animation loop |
| `src/mlp.test.ts` | Unit tests |
| `legacy/agent.html` | Original single-file version (reference) |

## Requirements

A modern browser with **WebGL2**. If WebGL fails, try **Quality: Low** or check GPU blocklists / software WebGL.

## Attribution

This project is **open source** under the [MIT License](./LICENSE). We ask that you **credit this repository** if you use the code, assets, or ideas in your own project, course, or video—e.g. link to **[Neural Network Visual Simulator on GitHub](https://github.com/v3gaS/neural-networks-DEMO)** and name **Neural Network Visual Simulator (NNVS)**. Not required for strict legal compliance of MIT, but appreciated for discoverability and fair recognition of the maintainers’ work.

**Suggested credit line:**  
“Based on [Neural Network Visual Simulator](https://github.com/v3gaS/neural-networks-DEMO) (MIT License).”

---

*Neural Network Visual Simulator — real-time MLP visualization and agent simulation for learning and demos.*
