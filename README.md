# Differentiable Tree Riccati Methods for Games with One-Sided Information

Mukesh Ghimire, Zhe Xu, and Yi Ren

This repository contains the PyTorch solver and benchmark suite. The informed player can reveal a private payoff through its actions. The solver learns when to reveal information and computes feedback controls by Riccati recursion on the signaling tree.

![Players, objectives, and private payoff parameters in navigation, CartPole, two-drone flight, and two-arm manipulation](docs/assets/simulator_benchmarks.png)

## When does the private information become clear?

Both players commit simultaneously. Blue is P1, red is P2, and gold marks the goal known to P1. The green curve tracks the public probability of the true type after each move. These selected LQ histories start at even odds. The flight panels show horizontal position and altitude separately. TwoArmLift shows the shared object's displacement.

| Hexner · P1 turns at 0.5 s, P2 follows one move later | Navigation · P1 starts by the wrong goal and reveals on move 23 |
| --- | --- |
| ![Hexner simultaneous play](docs/assets/gallery/hexner.gif) | ![Delayed disclosure in navigation](docs/assets/gallery/navigation.gif) |
| **Coupled flight · disclosure on move 18** | **Private-weight flight · disclosure on move 28** |
| ![Coupled flight](docs/assets/gallery/flight-bullet.gif) | ![Private-weight flight](docs/assets/gallery/flight-landing.gif) |
| **TwoArmLift · the first move reveals the target** | **Nominal landing · partial disclosure on move 1** |
| ![Object motion and yaw](docs/assets/gallery/manipulation.gif) | ![Two-stage disclosure during descent](docs/assets/gallery/landing.gif) |

**CartPole · high effort cost.** After the first move, the public probability that P1 pays the higher effort cost rises from 50% to 99.86%. The traces show the pole angle and cart position over two seconds. The two force bars use different scales.

![Paired LQ CartPole history with simultaneous forces and public belief](docs/assets/gallery/cartpole.gif)

[Recorded states and beliefs](results/simultaneous/gallery.json) · [Reproduce the gallery and results](docs/paired-results.md)

## How much could each player gain by deviating?

For a fixed policy pair, **NashConv** adds the two unilateral gains. We report **exploitability** as half that sum. In Hexner, a single paired run falls from 0.21965 to 0.00000977 over 1,500 updates. The other rows average five P1 seeds at a fixed start and prior.

| Unrestricted LQ game | Initial exploitability | Final | Updates | Response calculation |
| --- | ---: | ---: | ---: | --- |
| Hexner | 0.21965 | 9.768e−6 | 1,500 | Exact |
| Navigation | 0.14568 | 1.892e−6 | 300 | Exact |
| Coupled flight | 0.006338 | 7.088e−5 | 300 | Exact |
| TwoArmLift | 0.0001579 | 1.146e−8 | 300 | Exact |
| CartPole | 5.850e−6 | 1.762e−9 | 2,000 | Lower bound |
| Nominal landing | 2.01586 | 0.14940 | 2,000 | Lower bound |
| Private-weight flight | 0.40825 | 0.01358 | 5,000 | Lower bound |

![Both unilateral gains and exploitability over training, with ranges across P1 seeds](docs/assets/joint.png)

A common causal correction suffices for P2 to use one deterministic action at each public history. This leaves open how to compute the action and whether it is affine. On the three starred grids we fit nonlinear P2 feedback and search numerically for a P1 response. A small lower bound alone cannot establish near-equilibrium play. In nominal landing, the independently computed P2 gain against the same P1 policies drops from 1.286 with affine feedback to 0.206 with neural feedback.

[Hexner pair](results/simultaneous/hexner/paired-initialization.json) · [Exact responses and affine baselines](results/simultaneous/joint) · [Neural P2 results](results/simultaneous/one)

## What changes under physical limits?

Training with bounds increased navigation's advantage over immediate disclosure by **29.1%** against a bounded best response. In CartPole, nonlinear planning reduced mean cost by **0.083%** relative to clipped LQ under the same disturbance search. The CartPole search gives feasible responses.

![Control bounds and disclosure in navigation, and measured cost reductions in CartPole](docs/assets/control.png)

In 30 paired PyBullet flight cases, the clipped and bounded linear planners had nearly identical costs after response search. The mean difference was −1.80e−6 with a 95% interval from −5.34e−6 to 1.74e−6 across five seed means. [Trial scores](results/simultaneous/flight-panel.json)

## Homing with private weights and disturbances

| Nominal · even odds | Disturbed · fixed tree | Same disturbances · re-solve |
| --- | --- | --- |
| ![Nominal private-weight homing](docs/assets/gallery/nominal.gif) | ![Fixed-tree feedback](docs/assets/gallery/fixed.gif) | ![Re-solving after disturbances](docs/assets/gallery/resolve.gif) |

In the disturbed example the true goal starts at 10% probability. The first move raises it to 71%, then it falls below half under both methods. Across 1,600 paired trials, re-solving increased mean P1 cost by 0.381. [Homing results](docs/hexner.md)

## Held-out simulator replays

These examples use shorter planning windows and fixed opponents. Their disclosure times can differ from the full-horizon LQ examples above.

### Hidden-goal navigation

Both players commit their controls simultaneously. Tree Riccati’s first control raises the posterior on the true goal above 99% across all 500 seed–scenario pairs. P2 can act on that signal on its second move. Against five fixed opponents, tree Riccati achieves lower worst-opponent cost than adapted CAMS-MPC in all five training seeds. The mean paired difference is -0.0764 (95% seed-bootstrap interval -0.1195 to -0.0318).

[Play as the uninformed agent](https://ghimiremukesh.github.io/1sLQG/) against tree Riccati or a trained baseline. Hold the arrow keys to steer in real time. Choose equal goal odds or either 75/25 prior. The opening layout gives you a head start to both landmarks.

| Left goal, equal prior | Right goal, equal prior |
| --- | --- |
| ![P2 starts closer to both landmarks and the hidden goal is on the left](docs/assets/navigation/1000084.gif) | ![P2 starts closer to both landmarks and the hidden goal is on the right](docs/assets/navigation/1000041.gif) |

The uninformed player (red diamond) starts closer to **both** landmarks in these held-out episodes. On the left, P2 begins 0.54 units from the true goal and P1 begins 1.48 units away. On the right, those distances are 0.86 and 1.61. Gold marks the target for the viewer. [Compare all 18 prior, goal, and starting-layout cases](https://ghimiremukesh.github.io/1sLQG/replays.html)

By update 50, each Riccati seed has a validation cost at most 0.01 above its final value and meets that target at every later checkpoint. At 1,500 updates, public-belief PPO meets that target in three seeds. The numerical saddle solver matches Riccati’s learning curve. On the original Apple M2 Pro, its mean p95 decision time was 2.25 ms versus 1.49 ms for Riccati. Across all paired episodes, learned signaling had strictly lower cost than immediate revelation in 43.64% of cases.

![Held-out differences and validation learning curves under simultaneous play](docs/assets/navigation-results.png)

[Navigation results, episode data and reproduction](docs/results/navigation.md)

### Adversarial CartPole

P1 knows how costly it is to apply force. For type 2, the penalty on squared force is four times that for type 1. In this held-out episode, Tree Riccati keeps the pole upright while the public probability of the true type falls from 75% to 37.3%.

![CartPole replay showing the pole angle, public belief in type 2 and simultaneous forces from both players](docs/assets/cartpole.gif)

Training seed 0, scenario 1000000, recurrent opponent 1729. The replay shows two seconds of play at one-third speed with pauses at the endpoints. [Recorded trajectory](docs/results/cartpole-replay.json) · [Render with `python tools/render_cartpole_replay.py`](tools/render_cartpole_replay.py)

## Earlier fixed-opponent and analytical comparisons

Each player can change its entire policy while the other policy stays fixed. The earlier plot below uses the sum of the two gains (NashConv) as its gap. In the three-move coupled game, changing P2 from zero control to the optimal history policy reduces this gap from 0.028151 to 0.003154 at update 100 with the same learned P1. In Hexner’s game, the analytical pair achieves zero at reveal move 5. The encoded learned tree paired with optimal P2 has a gap of 0.00008823 over all 1,024 paths.

![Exploitability by reveal time, coupled-game gaps over training, and each player's unilateral gain](docs/assets/exploitability.png)

[Continuous best responses and figure reproduction](EXPERIMENTS.md#5-simultaneous-exploitability-in-the-lq-games) · [Per-update values](results/simultaneous/exploitability/audit.json)

## Differentiable MPC for smooth games

[Run the two-player tree iLQR example](docs/tree-ilqr.md) to differentiate a nonlinear CartPole solve through PyTorch. Supply your own dynamics and costs with `SmoothGame`. The solver checks local stationarity and saddle curvature. Gradients require a regular solution with a stable set of active bounds.

The simulator comparisons above used the specialized planners described in the [evaluation protocols](docs/paired-results.md).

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
| Run the multi-seed comparisons and choose hardware | [Paper comparison protocol](EXPERIMENTS.md) |

The shared solver is in [`oslqg_bench/lq`](oslqg_bench/lq). [License](LICENSE)
