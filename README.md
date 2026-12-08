# Learning Signaling Strategies in Linear-Quadratic Games with One-Sided Information

Mukesh Ghimire, Zhe Xu, and Yi Ren

This repository contains the PyTorch solver and benchmark suite. The informed player can reveal a private payoff through its actions. The solver learns when to reveal information and computes feedback controls by Riccati recursion on the signaling tree.

![Players, objectives, and private payoff parameters in navigation, CartPole, two-drone flight, and two-arm manipulation](docs/assets/benchmarks.jpg)

In Hexner’s homing game, we compare the learned trajectories with a discrete single-switch reference and the complete-information equilibrium. Four additional task families adapt MPE2, safe-control-gym, gym-pybullet-drones, Isaac Lab, and robosuite for policy comparison. Gold text identifies the quantity known only to P1. The flight panel shows the PyBullet aircraft. [Hexner trajectories](docs/hexner.md)

## Hidden-goal navigation

Both players commit their controls simultaneously. Tree Riccati’s first control raises the posterior on the true goal above 99% across all 500 seed–scenario pairs. P2 can act on that signal on its second move. Against five fixed opponents, tree Riccati achieves lower worst-opponent cost than adapted CAMS-MPC in all five training seeds. The mean paired difference is -0.0764 (95% seed-bootstrap interval -0.1195 to -0.0318).

[Play as the uninformed agent](https://ghimiremukesh.github.io/1sLQG/) against tree Riccati or a trained baseline. Hold the arrow keys to steer in real time. Choose equal goal odds or either 75/25 prior. The opening layout gives you a head start to both landmarks.

| Left goal, equal prior | Right goal, equal prior |
| --- | --- |
| ![P2 starts closer to both landmarks and the hidden goal is on the left](docs/assets/navigation/1000084.gif) | ![P2 starts closer to both landmarks and the hidden goal is on the right](docs/assets/navigation/1000041.gif) |

The uninformed player (rust diamond) starts closer to **both** landmarks in these held-out episodes. On the left, P2 begins 0.54 units from the true goal and P1 begins 1.48 units away. On the right, those distances are 0.86 and 1.61. Gold marks the target for the viewer. [Compare all 18 prior, goal, and starting-layout cases](https://ghimiremukesh.github.io/1sLQG/replays.html)

By update 50, each Riccati seed has a validation cost at most 0.01 above its final value and meets that target at every later checkpoint. At 1,500 updates, public-belief PPO meets that target in three seeds. The numerical saddle solver matches Riccati’s learning curve. Its p95 decision time is 2.25 ms versus 1.49 ms for Riccati.

![Held-out differences and validation learning curves under simultaneous play](docs/assets/navigation-results.png)

[Navigation results, episode data and reproduction](docs/results/navigation.md)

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
