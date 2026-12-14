# Differentiable Tree Riccati Methods for Games with One-Sided Information

Mukesh Ghimire, Zhe Xu, and Yi Ren

How should a player move when each action can give away a private goal or cost? P1 knows the payoff type. P2 learns from completed moves. Both players act simultaneously.

**P1 learns the probabilities of sending each signal.** Those probabilities determine the public beliefs on a tree. A differentiable Riccati recursion computes the continuous feedback controls on that tree, so training can account for how changing a signal changes future play.

In navigation, training with control limits favors earlier disclosure and increases the advantage over immediate disclosure by **29.1%**. For P2, we give a sufficient condition for using one deterministic action per public history. It holds in all seven unrestricted linear-quadratic (LQ) games below.

[CPU example](#cpu-quick-start) · [Main results](#how-much-can-each-player-gain) · [Animations](#when-does-the-private-information-become-clear) · [Reproduce figures](docs/paired-results.md#replay-from-saved-artifacts)

## CPU quick start

Train and evaluate a three-move game from the repository root with [uv](https://docs.astral.sh/uv/). No simulator or GPU is needed.

```bash
uv sync --locked --extra control
source .venv/bin/activate
python -m examples.two_trackers
```

The [example](examples/two_trackers.py) learns the signal probabilities, solves for feedback and prints both deviation gaps. Exploitability falls from about 0.383 to 0.00132. [Define your own matrices and find the paper experiments](docs/solver.md).

Run `python tools/paired_summary.py` to verify the table from saved records with the standard library. Run `python -m experiments.causal_comparison` for the [one-atom matrix test](docs/causal-comparison.md).

## How much can each player gain?

P1 minimizes the cost and P2 maximizes it. Let **J** be the pair's expected cost. Holding P2 fixed, P1 can lower it to **L**. Holding P1 fixed, P2 can raise it to **B**. Their gains are **J − L** and **B − J**. **NashConv** is the sum **B − L**. **Exploitability** is half that sum.

The table reports initial and final **exploitability** for full-horizon LQ policies at a fixed start and prior. Hexner uses one run with a learned initial dual vector and exact P2 feedback. Each other row averages five P1 seeds. Follow a game name for its checkpoint data.

| Game | Identifier | Moves × seconds | Initial | Final | Updates | P2 / total |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| [Hexner](results/simultaneous/hexner/paired-initialization.json) | `hexner` | 10 × 0.1 | 0.21965 | 9.768e−6 | 1,500 | Dual / exact |
| [Navigation](results/simultaneous/joint/navigation.json) | `navigation` | 25 × 0.1 | 0.14568 | 1.892e−6 | 300 | Fixed dual / exact |
| [Coupled flight](results/simultaneous/joint/flight-bullet.json) | `flight-bullet` | 30 × 0.1 | 0.006338 | 7.088e−5 | 300 | Fixed dual / exact |
| [TwoArmLift](results/simultaneous/joint/manipulation.json) | `manipulation` | 32 × 0.05 | 0.0001579 | 1.146e−8 | 300 | Fixed dual / exact |
| [CartPole](results/simultaneous/one/cartpole.json) | `cartpole` | 50 × 0.04 | 5.850e−6 | 1.762e−9 | 2,000 | Neural / lower bound |
| [Nominal landing](results/simultaneous/one/landing.json) | `landing` | 10 × 0.1 | 2.01586 | 0.14940 | 2,000 | Neural / lower bound |
| [Private-weight flight](results/simultaneous/one/flight-landing.json) | `flight-landing` | 30 × 0.1 | 0.40825 | 0.01358 | 5,000 | Neural / lower bound |

Navigation, coupled flight and TwoArmLift have exact totals. Sampling 8,192 paths estimates how NashConv splits between players. TwoArmLift here models object motion with LQ dynamics. It provides no convergence guarantee for MuJoCo contact.

For CartPole, nominal landing and private-weight flight, we compute B and search numerically for a feasible P1 response. A better response could lower L further, so even a tiny reported lower bound cannot certify equilibrium. Nominal landing uses a ten-move descent. Private-weight flight uses the coupled flight horizon with type-dependent target and accuracy weights.

![Both deviation gaps and exploitability over training, with ranges across P1 seeds](docs/assets/joint.png)

Lines show means over five P1 seeds. Shading spans the exploitability estimates. Asterisks mark games where the P1 deviation gap and exploitability are lower bounds. [Hexner curve and response protocols](docs/paired-results.md) · [How P2 feedback affects NashConv](EXPERIMENTS.md#5-how-p2-feedback-affects-nashconv)

**Why does the P2 gap rise at first?** As P1 learns when to reveal its type, P2 faces a changing opponent. In nominal landing, the initial pair has a gap of 0.027 for P2. Against the P1 policy at update 100, the initial P2 has a deviation gap of 2.371. The trained P2 reduces that gap to 1.253. The same pattern appears in private-weight flight. [Replay the checkpoint swaps](docs/paired-results.md#why-the-p2-deviation-gap-changes)

### What does eliminating the controls buy us?

In the ten-move nominal landing game, tree Riccati trains 4,092 signal logits. A joint Adam baseline also trains 12,276 command entries. At about 20 seconds of updates, the mean **P1 one-sided exploitability upper bound** was 0.234 with tree Riccati and 0.697 with joint Adam. The latter almost fully revealed the target on the opening move. Riccati took longer per update and used more peak memory. [Five-seed comparison and reproduction](docs/landing-match.md)

### Does P2 need to randomize?

P1 can use random actions to control what P2 learns about the private type. Does P2 also need to draw a random action? **In all seven unrestricted LQ games, P2 can preserve its guarantee with one action per public history.** P2 can still change its next action in response to what P1 reveals.

The [one-atom theorem](docs/causal-comparison.md) gives a sufficient condition. A single adjustment of P1’s controls, using only past P2 actions, must make the payoff concave in P2’s controls for every type. Then P2 can average over its private randomness without weakening its guarantee. Checking each type separately can miss the need for a common adjustment.

This reduces what we need to compute. P2 needs one feedback action at each history, with no probabilities over alternative actions to learn. The binary dual recursion supplies that action in Hexner, navigation, coupled flight and TwoArmLift. In CartPole, nominal landing and private-weight flight, we train a neural network to choose the action from public information. The theorem does not prescribe an affine or neural policy.

## When does the private information become clear?

Each animation shows one selected path, with the horizon and P2 policy in the table. The six simulator-derived LQ games use seed 0 and type 2 at the final update. Hexner shows the **2,000-update** demonstration with public averaging by P2. Its **1,500-update** paired run measures exploitability separately.

Blue is P1, red is P2, and gold marks the goal known to P1. The green curve tracks the public probability of the true type after each move. These selected LQ histories start at even odds. The flight panels show horizontal position and altitude separately. TwoArmLift shows the shared object's displacement.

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

## What changes under physical limits?

![Players, objectives, and private payoff parameters in navigation, CartPole, two-drone flight, and two-arm manipulation](docs/assets/simulator_benchmarks.png)

These comparisons measure P1 cost under physical limits. They use separate planners and response protocols.

Training with bounds increased navigation's advantage over immediate disclosure by **29.1%** against a bounded best response. In CartPole, nonlinear planning reduced mean cost by **0.083%** relative to clipped LQ under the same disturbance search. Navigation uses 25 moves and five seeds with 100 held-out starts. CartPole uses 50 moves, five seeds and 64 starts at each initial state scale. The disturbance search supplies feasible responses. Matching the discrete dynamics near upright reduces the remaining CartPole improvement below 0.0001%. [Navigation data](results/simultaneous/navigation-control) · [CartPole data](results/simultaneous/cartpole-control) · [Figure command](docs/paired-results.md#replay-from-saved-artifacts)

![Control bounds and disclosure in navigation, and measured cost reductions in CartPole](docs/assets/control.png)

We compared clipped and bounded linear planners in 30 paired PyBullet flight cases at update 200. Each case spans 30 moves. Against the best feasible disturbance found, mean clipped minus bounded cost was −1.80e−6 with a 95% interval from −5.34e−6 to 1.74e−6 across five seed means. [Trial scores](results/simultaneous/flight-panel.json) · [Reproduce the interval](docs/paired-results.md#planner-comparisons)

## Homing with private weights and disturbances

| Nominal · even odds | Disturbed · fixed tree | Same disturbances · re-solve |
| --- | --- | --- |
| ![Nominal private-weight homing](docs/assets/gallery/nominal.gif) | ![Fixed-tree feedback](docs/assets/gallery/fixed.gif) | ![Re-solving after disturbances](docs/assets/gallery/resolve.gif) |

Each clip shows ten 0.1 s LQ moves. P2 averages replies on the active public tree. In the disturbed example the true goal starts at 10% probability. The first move raises it to 71%, then it falls below half under both methods. Across 1,600 paired trials, re-solving increased mean P1 cost by 0.381. [Homing results](docs/hexner.md)

## Held-out simulator replays

Here P1 plans up to four moves ahead against fixed opponents. The scores measure episode cost against that pool. They do not estimate NashConv.

### Hidden-goal navigation

The two 25-move MPE2 clips use seed 0 and a two-step model-based opponent. The move-23 example uses a full-horizon LQ policy and dual P2 feedback. The planning window, start and opponent all change, so the two examples cannot isolate a single cause of the timing difference.

Tree Riccati’s first control raises the posterior on the true goal above 99% across all 500 seed–scenario pairs. P2 can act on that signal on its second move. Against five fixed opponents, tree Riccati achieves lower worst-opponent cost than adapted CAMS-MPC in all five training seeds. The mean paired difference is -0.0764 (95% seed-bootstrap interval -0.1195 to -0.0318).

[Play as the uninformed agent](https://ghimiremukesh.github.io/1sLQG/) against tree Riccati or a trained baseline. Hold the arrow keys to steer in real time. Choose equal goal odds or either 75/25 prior. The opening layout gives you a head start to both landmarks.

| Left goal, equal prior | Right goal, equal prior |
| --- | --- |
| ![P2 starts closer to both landmarks and the hidden goal is on the left](docs/assets/navigation/1000084.gif) | ![P2 starts closer to both landmarks and the hidden goal is on the right](docs/assets/navigation/1000041.gif) |

The uninformed player (red diamond) starts closer to **both** landmarks in these held-out episodes. On the left, P2 begins 0.54 units from the true goal and P1 begins 1.48 units away. On the right, those distances are 0.86 and 1.61. Gold marks the target for the viewer. [Compare all 18 prior, goal, and starting-layout cases](https://ghimiremukesh.github.io/1sLQG/replays.html)

By update 50, each Riccati seed has a validation cost at most 0.01 above its final value and meets that target at every later checkpoint. At 1,500 updates, public-belief PPO meets that target in three seeds. The numerical saddle solver matches Riccati’s learning curve. On the Apple M2 Pro, its mean p95 decision time was 2.25 ms versus 1.49 ms for Riccati. Across all paired episodes, learned signaling had strictly lower cost than immediate revelation in 43.64% of cases.

![Held-out differences and validation learning curves under simultaneous play](docs/assets/navigation-results.png)

[Navigation results, episode data and reproduction](docs/results/navigation.md)

### Adversarial CartPole

The 50-move native replay starts at a different prior and uses a frozen recurrent opponent. The full-horizon LQ example starts at even odds against neural dual feedback. P1 knows how costly it is to apply force. For type 2, the penalty on squared force is four times that for type 1. In this held-out episode, Tree Riccati keeps the pole upright while the public probability of the true type falls from 75% to 37.3%.

![CartPole replay showing the pole angle, public belief in type 2 and simultaneous forces from both players](docs/assets/cartpole.gif)

Training seed 0, scenario 1000000, recurrent opponent 1729. The replay shows two seconds of play at one-third speed with pauses at the endpoints. [Recorded trajectory](docs/results/cartpole-replay.json) · [Render with `python tools/render_cartpole_replay.py`](tools/render_cartpole_replay.py)

## Differentiable MPC for smooth games

[Run the two-player tree iLQR example](docs/tree-ilqr.md) to differentiate a nonlinear CartPole solve through PyTorch. Supply your own dynamics and costs with `SmoothGame`. The solver checks local stationarity and saddle curvature. Gradients require a regular solution with a stable set of active bounds.

The simulator comparisons above used the specialized planners described in the [evaluation protocols](docs/paired-results.md).

## Optional simulator training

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
| Reproduce Hexner trajectories or retrain homing policies | [Hexner experiments](docs/hexner.md) |
| Train a planner or RL baseline, evaluate it, and replay an episode | [Simulator setup and benchmark protocol](docs/benchmarks.md) |
| Run the multi-seed comparisons and choose hardware | [Paper comparison protocol](EXPERIMENTS.md) |

The shared solver is in [`oslqg_bench/lq`](oslqg_bench/lq). [License](LICENSE)
