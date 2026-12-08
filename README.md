# One-sided LQ games

PyTorch implementation of **Fast Strategy Solving for the Informed Player in Two-Player Zero-Sum Linear-Quadratic Differential Games with One-Sided Information**, by Mukesh Ghimire, Zhe Xu, and Yi Ren. The informed player can reveal a private payoff through its actions. The solver learns when to reveal information and computes feedback controls by Riccati recursion on the signaling tree. [Paper](https://arxiv.org/abs/2605.03112)

![Rollouts in hidden-goal navigation, CartPole, two-drone flight, and two-arm manipulation](docs/assets/benchmarks.jpg)

Hexner’s homing game provides an analytical accuracy check. Four additional task families adapt MPE2, safe-control-gym, gym-pybullet-drones, Isaac Lab, and robosuite for policy comparison. The figure shows the four CPU environments.

## Run the experiment matrix

Start with one end-to-end navigation run. Use the hardware guide for the four CPU environments, the Isaac Lab flight replication, the frozen opponent pool, and the five-seed comparisons. [Paper experiments](EXPERIMENTS.md)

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
| Run the multi-seed comparisons on CPU and RTX machines | [Hardware assignments, training grid, and scoring commands](EXPERIMENTS.md) |

The shared solver is in [`oslqg_bench/lq`](oslqg_bench/lq). The original package and checkpoints are archived on [`codex/hexner-backup`](https://github.com/ghimiremukesh/1sLQG/tree/codex/hexner-backup). [License](LICENSE)
