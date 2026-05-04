# NeuroAgent — Interactive Neural Network Visualizer

**An educational tool to understand how machine learning and neural networks power autonomous AI agents.**

This project recreates the spirit of the provided video demonstration (neural network visualization with live inputs/outputs for a creature/agent simulation) as a fully interactive, browser-based learning experience.

## What This Demo Shows

- **Inputs / Sensors**: 9 real-time adjustable values (Hunger Level, Food Distance, Smell Fox, Fox Distance, Thirst Level, Buddy Distance, Water Distance, Health Level, Day Time). These represent what an agent "perceives" about its body and environment.
- **Neural Network "Brain"**: A configurable Multi-Layer Perceptron (MLP) with:
  - Input layer (9 neurons)
  - 1–2 Hidden layers (adjustable 3–12 neurons each)
  - Output layer (13 possible actions/behaviors)
  - Visualized live with weighted connections (green = excite, red = inhibit), neuron activations (brightness + numeric value), and multiple activation functions (Sigmoid / ReLU / Tanh).
- **Outputs / Decisions**: 13 possible behaviors with live activation percentages. The strongest output drives the agent's action.
- **Live Simulation**: In Autonomous mode, watch a creature survive in a small world. Internal drives (hunger/thirst/health) change over time. The neural network continuously reads sensors and chooses actions (seek food, flee predator, drink, sleep, roam...). The visualization updates in real time so you can literally *see the brain thinking*.

## How to Use (Open `agent.html` in any modern browser)

1. **Manual Mode** (default)
   - Move the sliders to simulate different world states.
   - Instantly observe how input changes propagate through the network and change output activations.
   - Try the presets: "Starving", "Thirsty Night", "Fox Nearby".
   - Change hidden layer sizes and click **Randomize Weights** to explore different network architectures and "personalities".

2. **Autonomous Simulation Mode**
   - Click the **Autonomous Sim** button.
   - The agent now lives autonomously. Watch its internal state evolve and see the neural network react.
   - The simulation includes:
     - Dynamic sensor values computed from positions/distances
     - Internal drive decay (hunger & thirst increase)
     - Realistic behaviors (eat when near food + "Go Towards Food" or "Eat" is active, flee from fox, drink, sleep at night-ish, etc.)
     - A wandering predator (fox)

3. **Interactive Visual Features**
   - **Live Signal Animation (NEW)**: Connections now legitimately light up in real-time based on actual signal strength (neuron activation × weight). Glowing particles flow along active pathways continuously — matching the dynamic feel of the original video demo.
   - **Cycle Activation Function** button — switch between Sigmoid, ReLU, and Tanh and watch how it changes neuron behavior.
   - **Animate Signal Flow** button — triggers an impressive multi-wave burst following real high-activation paths.
   - Hover/click values for quick editing in manual mode.
   - Keyboard shortcuts: `R` = randomize weights, `A` = animate flow, `S` = switch mode, `P` = pause sim, `?` = help.
   - Toggle "Live Signals" button in the header to turn the flowing particles on/off.

## Educational Takeaways

- **Forward Propagation**: Raw numbers (sensors) → weighted sums in hidden layers → non-linear activations → meaningful output decisions.
- **Why Hidden Layers Matter**: A single layer can only do linear separation. Multiple layers + non-linear activations allow complex concepts like "I'm hungry *and* food is close *but* a fox is nearby → better to hide or flee".
- **Weights = Knowledge**: The connections (randomly initialized here) are what the network "learned". In real systems these are trained with backpropagation, reinforcement learning, or evolutionary algorithms.
- **Real-time Inference**: Changing inputs or architecture instantly shows how neural networks are fast function approximators — perfect for agents that must react continuously to a changing world.

## Technical Notes

- 100% client-side (vanilla HTML + CSS + JavaScript). No external dependencies.
- The network uses a simple but complete forward-pass implementation with biases.
- Simulation runs at ~18 fps to keep the visualization smooth while showing the full data flow.
- Weights are randomly initialized on load / architecture change. This means behavior is exploratory/chaotic at first — exactly what you would see with an *untrained* brain. The point is to understand *structure and flow*, not to show a perfectly trained policy.

## Files

- `agent.html` — The complete interactive experience (open this file)
- `agent.md` — This documentation

## Future Ideas / Extensions (for learners)

- Add a simple training loop (e.g., evolve weights over many simulated lifetimes using a genetic algorithm).
- Allow clicking individual neurons to inspect incoming/outgoing weights.
- Add more entities (buddy agent, multiple food patches).
- Export/import weight matrices.
- Connect to a real backend (PyTorch / JAX) for actual trained models.

This tool was created to make the abstract concepts from the video tangible and explorable. Experiment freely — every slider change, every architecture tweak, and every simulation run teaches you something new about how neural networks turn perception into intelligent action.

**Open `agent.html` now and start playing with the brain of an AI agent.**