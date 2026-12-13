# Differentiable Tree Riccati Methods for Games with One-Sided Information

Mukesh Ghimire, Zhe Xu, and Yi Ren

This repository contains the PyTorch solver and benchmark suite. The informed player can reveal a private payoff through its actions. The solver learns when to reveal information and computes feedback controls by Riccati recursion on the signaling tree.

![Rollouts in hidden-goal navigation, CartPole, two-drone flight, and two-arm manipulation](docs/assets/benchmarks.jpg)

In Hexner’s homing game, we compare the learned trajectories with the discrete analytical solution and the complete-information equilibrium. Four additional task families adapt MPE2, safe-control-gym, gym-pybullet-drones, and robosuite for policy comparison. All four run headlessly on CPU. A separate PyBullet comparison changes the terminal payoff to depend on a private destination and axis weights. [Hexner trajectories](docs/hexner.md)

## Run the experiment matrix

Start with one end-to-end navigation run. Use the hardware guide for the four CPU environments, the supplemental landing payoff, the frozen opponent pool, and the five-seed comparisons. [Paper experiments](EXPERIMENTS.md)

```bash
bash scripts/install_simulator.sh navigation
.venv/bin/python experiments/run.py --task navigation --profile smoke
```

## Train and evaluate a policy

From a clone of this repository, with [uv](https://docs.astral.sh/uv/) installed, run a short navigation experiment on CPU.

```bash
bash scripts/install_simulator.sh navigation
source .venv/bin/activate
python -m oslqg_bench train --task navigation --method riccati --updates 5 --output runs/nav.pt
python -m oslqg_bench evaluate --checkpoint runs/nav.pt --scenarios 4 --trace --output runs/nav.json
python -m oslqg_bench plot runs/nav.json --output runs/nav.png
```

| Experiment | Entry point |
| --- | --- |
| Reproduce Hexner trajectories or retrain the original policies | [Hexner experiments](docs/hexner.md) |
| Train a planner or RL baseline, evaluate it, and replay an episode | [Simulator setup and benchmark protocol](docs/benchmarks.md) |
| Run the multi-seed comparisons and choose hardware | [Hardware assignments, training grid, and scoring commands](EXPERIMENTS.md) |

The shared solver is in [`oslqg_bench/lq`](oslqg_bench/lq). [License](LICENSE)
