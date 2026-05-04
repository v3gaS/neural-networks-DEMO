# Neural Network Visual Simulator (NNVS)

**Canonical source:** [github.com/v3gaS/neural-networks-DEMO](https://github.com/v3gaS/neural-networks-DEMO)

**An educational project to see how a multi-layer perceptron can turn sensory inputs into actions for an autonomous agent — with full in-browser visualization.**

This document complements the main **[README](./README.md)** with teaching context. The **current application** is the Vite + TypeScript app (`npm run dev`); a **legacy single-file** version still exists as [`agent.html`](./agent.html) for static hosting without a build step.

---

## What this demo shows

### Inputs / sensors (9)

Real-time values (sliders in manual mode, or computed in autonomous mode):

| Index | Label | Meaning |
|------|--------|---------|
| 0 | Hunger Level | Internal drive |
| 1 | Food Distance | Geometry to food |
| 2 | Smell Fox | Proximity / threat cue |
| 3 | Fox Distance | Geometry to predator |
| 4 | Thirst Level | Internal drive |
| 5 | Buddy Distance | Distance to a **moving buddy** entity |
| 6 | Water Distance | Geometry to water |
| 7 | Health Level | Vitals |
| 8 | Day Time | Circadian-style phase |

### Neural “brain” (MLP)

- **Input layer:** 9 neurons (sensor vector).
- **Hidden layers:** Two layers, each **3–12** neurons (adjustable).
- **Output layer:** **13** behaviors (see README / `constants.ts` for labels).
- **Activations:** Cycle among **Sigmoid**, **ReLU**, **Tanh**.
- **Visualization (Three.js):** Neurons, weighted edges (positive vs negative), activations, bloom, **live signal particles** along strong pathways.

### Outputs / decisions

Each output is a scalar activation; the simulation uses either:

- **Argmax** — highest activation wins, or  
- **Softmax sampling** — stochastic choice with **temperature** (more exploration when temperature is higher).

### Live world (Canvas2D)

- **Agent** seeks food/water, reacts to a **fox**, wanders near a **buddy** sensor target.
- **Scenarios** (dropdown): Default, Forest, Open plain, Night raid — different placements and tuning.
- **World seed** makes scenario layout **reproducible** for demos and comparisons.

---

## How to run

### Recommended (full feature set)

```bash
npm install
npm run dev
```

Then open the printed URL (e.g. `http://localhost:5173`).

### Legacy single-file

Open [`agent.html`](./agent.html) in a browser — no install. This build may lag behind the Vite app in features; use the npm workflow for evolution, sharing, and latest UX.

---

## Feature highlights (current stack)

| Feature | What it does |
|---------|----------------|
| **Manual / Autonomous** | You control sensors *or* the sim drives them from the world. |
| **Presets** | One-click sensor setups (starving, thirsty night, fox danger). |
| **Evolution** | Genetic algorithm improves weights against a **fitness** function (steps, food/water events, fox damage). Best brain loads when done. |
| **Imitation** | Trains on small preset **(input → target action)** pairs using gradient steps on the MLP. |
| **Share brain** | URL hash + local storage store **weights, architecture, activation, scenario**. |
| **Attribution panel** | Short explanation of which hidden units contribute most to the **winning** output (heuristic). |
| **Policy** | Argmax vs softmax + temperature. |
| **Tests** | `npm test` — shape checks, serialization, sensors, policy. |

---

## Educational takeaways

- **Forward pass:** Sensors → affine layers → nonlinear activations → output vector.
- **Hidden layers:** Stacked nonlinear layers can represent richer policies than a single linear layer.
- **Weights:** Here they start random; **evolution** and **imitation** show how weights can move toward useful behavior without a large ML framework.
- **Embodied AI:** The same vector that looks abstract on a chart **steers** a creature in a simple ecology (food, water, predator, buddy).

---

## Technical notes

- **Stack:** Vite, TypeScript, Three.js; simulation and network run **client-side only**.
- **Tick rate:** Simulation step interval is defined by `SIM_TICK_MS` in `constants.ts` (not identical to display FPS).
- **Accessibility:** `prefers-reduced-motion` reduces visual motion in the 3D view.

---

## Files (quick reference)

| File | Role |
|------|------|
| [`README.md`](./README.md) | Install, full feature list, GitHub orientation, **attribution** |
| [`LICENSE`](./LICENSE) | MIT |
| [`index.html`](./index.html) | Shell for the Vite app |
| [`src/main.ts`](./src/main.ts) | Application entry |
| [`agent.html`](./agent.html) | Legacy all-in-one page |

---

## Attribution

If you use this project in teaching, a fork, a video, or a derivative tool, **please credit the source repository** ([neural-networks-DEMO](https://github.com/v3gaS/neural-networks-DEMO)) and the name **Neural Network Visual Simulator (NNVS)**. Details are in the [README](./README.md#attribution).

---

*Experiment freely — each slider move, architecture change, evolved generation, and simulation tick makes the pipeline from perception to action concrete.*
