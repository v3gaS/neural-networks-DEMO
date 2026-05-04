# NeuroAgent

Interactive educational demo: a small autonomous agent whose “brain” is a multi-layer perceptron, visualized in **Three.js** (WebGL) with bloom, instanced neurons, curved weighted edges, and flowing signal particles. The top-down world view uses a **high-DPI Canvas2D** pass (gradients, ripples, trails, day/night).

## Quick start

```bash
npm install
npm run dev
```

Then open the URL Vite prints (usually `http://localhost:5173`).

- **Production build:** `npm run build` — output in `dist/`.
- **Preview build:** `npm run preview`.

## Controls

- **Manual / Autonomous sim** — toggle mode in the left panel.
- **Sliders** — nine sensory inputs (manual only).
- **Presets** — Starving, Thirsty night, Fox nearby.
- **Randomize weights**, **Live signals**, **Activation** (Sigmoid / ReLU / Tanh), **Hidden layer sizes**, **Animate signal flow**.
- **Quality** — High enables heavier bloom and more particles; Low saves GPU.
- **Keyboard:** `R` randomize, `A` animate flow, `S` toggle mode, `P` pause (sim), `?` help.

`prefers-reduced-motion` lowers orbit, bloom strength, and particle motion.

## Project layout

| Path | Role |
|------|------|
| `src/mlp.ts` | Forward pass, weights, activations |
| `src/signals.ts` | Live signal particles |
| `src/simulation.ts` | World step + sensors |
| `src/viz/nnWebGL.ts` | Three.js brain scene + postprocessing |
| `src/viz/nnGraph.ts` | Layout + edge splines |
| `src/viz/simView.ts` | Canvas2D world |
| `src/main.ts` | UI wiring + loops |
| `legacy/agent.html` | Original single-file version (reference) |

Conceptual overview still lives in [`agent.md`](./agent.md).

## Requirements

Modern evergreen browser with **WebGL2**. If WebGL fails to initialize, check GPU blocklists and try Quality: Low.
