# Learning Signaling Strategies in Linear-Quadratic Games with One-Sided Information

Mukesh Ghimire, Zhe Xu, and Yi Ren

This repository contains the PyTorch solver and benchmark suite. The informed player can reveal a private payoff through its actions. The solver learns when to reveal information and computes feedback controls by Riccati recursion on the signaling tree.

![Players, objectives, and private payoff parameters in navigation, CartPole, two-drone flight, and two-arm manipulation](docs/assets/benchmarks.jpg)

Hexner’s homing game provides an analytical accuracy check. Four additional task families adapt MPE2, safe-control-gym, gym-pybullet-drones, Isaac Lab, and robosuite for policy comparison. Gold text identifies the quantity known only to P1. The flight panel shows the PyBullet aircraft.

## Hidden-goal navigation

In MPE2 Simple Adversary, tree Riccati learns to reveal the target on its first move. Across five training seeds and 100 held-out scenarios per opponent, it achieves lower worst-opponent cost than adapted CAMS-MPC in every seed. The mean paired difference is −0.0758 (95% bootstrap interval −0.1192 to −0.0307). Against the strongest opponent, the informed agent finishes 0.00042 world units from its goal with Riccati and 0.280 with CAMS-MPC. The learned policy and forced immediate revelation differ in cost by less than 0.001 in 99.76% of paired episodes.

| Left goal, 25% prior on left | Right goal, 75% prior on left |
| --- | --- |
| ![P1 crosses from the wrong landmark to the left goal](docs/assets/navigation/1000001.gif) | ![P2 crosses toward the initially unlikely right goal](docs/assets/navigation/1000051.gif) |

The teal circle is P1, the rust diamond is P2, and the gold square marks the true goal for the viewer. In both episodes, the first command overturns P2’s initial preference. [Watch all six replays across priors, goals and starting positions.](docs/results/navigation-replays.md)

![Held-out cost differences and validation learning curves for five navigation policies](docs/assets/navigation-results.png)

Tree Riccati and the numerical saddle solver both reach the validation cost target in all five seeds by 50 updates (200 exploration episodes). Their p95 decision times are 1.09 and 1.82 ms, respectively. With eight online refinements, CAMS-MPC misses the target at every sampled checkpoint through 1,500 updates. One public-belief PPO seed reaches it at 1,500 updates.

[Results, episode data and reproduction](docs/results/navigation.md)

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
| Run the multi-seed comparisons and choose hardware | [Paper experiment branch and commands](https://github.com/ghimiremukesh/1sLQG/blob/codex/benchmark-experiments/EXPERIMENTS.md) |

The shared solver is in [`oslqg_bench/lq`](oslqg_bench/lq). [License](LICENSE)
