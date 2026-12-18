# Differentiable Tree Riccati Methods for Games with One-Sided Information

This repository contains the code for the paper *Differentiable Tree Riccati Methods for Games with One-Sided Information*.

[Reproduce the paper](docs/reproduce-paper.md) · [Lean proofs](lean/README.md) · [Signaling](#signaling-in-the-lq-games) · [P2 feedback](#one-atomic-feedback-for-p2) · [Exploitability](#paired-exploitability) · [Physical limits](#control-limits-and-nonlinear-dynamics) · [CPU example](#cpu-quick-start)

## Signaling in the LQ games

### Concealment and partial disclosure

P1 knows the target. P2 learns about it by observing P1’s accelerations. The two panels show one path for each possible target from the same initial state. Gold identifies the true target for the viewer. The green curve gives the probability P2 assigns to that target after each completed move.

**Hexner’s homing game.** Watch the acceleration arrows. P1 first steers toward the target at **0.5 s**. The players move simultaneously, so P2 first responds at **0.6 s**. In this illustration P2 averages the replies on the public tree.

![Both targets give the same initial motion. P1 turns down or up at 0.5 seconds and P2 follows one move later.](docs/assets/gallery/hexner.gif)

We recover the analytical solution on the ten-step grid. Evaluating all paths over five runs, P1’s mean one-sided exploitability fell from 0.435 to 1.3e−5 in 2,000 updates. [Recompute the scores](docs/reproduce-paper.md) · [Analytical trajectories](docs/hexner.md)

**Nominal landing.** The site also determines the tracking weights. On the left, the first acceleration almost completely discloses the site. On the right, P2 assigns the true site **89.1%** probability after the first move. That probability stays near 89.1% through move 7 and exceeds 99.9% on move 8.

![Two landing sites viewed from above. The first acceleration leaves P2 more uncertain on the upper-right trajectory.](docs/assets/gallery/landing.gif)

### Learning the signaling probabilities

Landing lets us compare two ways of training on the same ten-move tree. The private information includes the tracking weights. Both methods train in the primal game and start with the same signal probabilities and saddle controls. Tree Riccati recomputes the controls after each change in probabilities. Joint Adam updates the probabilities and controls together and almost completely reveals the site on the first move.

![Upper bounds on P1 one-sided exploitability by update and elapsed optimizer time in landing](docs/assets/landing-match.png)

We freeze each P1 policy and compute a fresh simultaneous best response for P2. After about 20 seconds of optimizer updates, the mean upper bound on **P1’s one-sided exploitability** was **0.234** with tree Riccati and **0.697** with joint Adam. Riccati took longer per update. [Matched seeds, opening probabilities and timing](docs/landing-match.md)

### Signaling in four simulator-derived models

![Private information and objectives in navigation, CartPole, flight and manipulation](docs/assets/simulator_benchmarks.png)

![P2 learns the type on move 23 in navigation, 1 in CartPole, 18 in pursuit (solid blue) or 28 with private tracking weights (dashed red) in flight, and 1 in TwoArmLift.](docs/assets/disclosure.png)

In navigation P2 learns almost nothing for 22 moves. In TwoArmLift and CartPole the first control nearly gives the type away. The curves average over [all public histories](docs/paired-results.md#timing-of-disclosure) at a fixed start and uniform prior. All five runs agree on the first move that removes 99% of P2’s initial uncertainty. In flight, the solid line shows pursuit and the dashed line shows private tracking weights.

The following replays use the unrestricted LQ models at the final checkpoint of seed 0. Each pair of paths shows the same starting state under two private types. The [paired table](#paired-exploitability) gives the horizon and P2 policy for each game.

**Navigation.** P2 assigns the true goal only 50.6% probability after 22 moves. On move 23 of 25 the probability rises above 99.9%. [Compare with bounded navigation](#control-limits-and-nonlinear-dynamics).

![The two navigation paths stay close until the last few moves. P2 learns which landmark P1 wants on move 23.](docs/assets/gallery/navigation.gif)

**CartPole.** The same force costs P1 four times as much in the right panel as in the left. From the same start, the low-cost type typically pushes with **1.35 N** and the high-cost type with **1.19 N**. This difference almost completely reveals the type. P2’s disturbance is so small that the label gives it in millinewtons.

![The cart and pole move under two simultaneous forces. The same first P2 force faces two different P1 forces.](docs/assets/gallery/cartpole.gif)

**TwoArmLift.** Both arms affect the pot’s pose identically, and P1 pays less for the same command. In this unrestricted primal LQ game, the binary recursion shows that revealing the desired pose immediately is optimal. The gold outline shows the desired shift and yaw from above. The height readout shows the lift. The object pose and gripper positions come from the LQ state. The arm links are schematic.

![Two grippers act on a shared object. The two desired poses have opposite shifts and yaw angles.](docs/assets/gallery/manipulation.gif)

**Flight.** Read across each row to compare the same destination. On these paths P2 assigns the true destination over 99% probability on move **18** in coupled flight and move **28** in private-weight flight. Both games use the same dynamics. The second changes the tracking weights and P2’s objective, so the difference cannot be attributed to the weights alone.

![Coupled and private-weight flight on a shared clock, with left destinations above and right destinations below.](docs/assets/gallery/flights.gif)

[Coupled flight](docs/assets/gallery/flight-bullet.gif) · [Private-weight flight](docs/assets/gallery/flight-landing.gif) · [How the paths were selected](docs/paired-results.md#animation-data)

The curves below average five runs and evaluate P1 against a best response. Subtracting a certified lower bound on the game value from the response cost gives an upper bound on P1’s one-sided exploitability.

![P1 exploitability in Hexner and upper bounds in landing, navigation, CartPole, flight and TwoArmLift](docs/assets/p1-gaps.png)

The CartPole curve measures a single starting state. On [128 held-out starts and priors](results/simultaneous/p1/cartpole-network), the mean cost advantage of immediate disclosure over the policy trained across starts was below 1e−8 in all five runs.

[Type 1 traces](results/simultaneous/alternatives.json) · [Type 2 traces](results/simultaneous/gallery.json) · [P1 traces and evaluation](docs/paired-results.md#p1-training-viewed-separately)

### Training time and exploitability on the LQ games

We compared tree Riccati with CAMS-MPC adapted to LQ dynamics and a variant sampling 256 paths per update. On Hexner and landing, a tree Riccati update took longer but yielded smaller median P1 gaps after 20 seconds of training. In coupled flight, the scalar Riccati policy at initialization already had a smaller median P1 gap than the final sampled policy at 95% simultaneous confidence. The full path arrays would require 120 GiB in flight and 512 GiB in TwoArmLift.

In the unrestricted TwoArmLift LQ game, P2 can drive the cost to infinity against any uniformly bounded P1 by increasing its yaw command. The sampled CAMS-MPC network has bounded outputs. Subtracting P2’s previous public command from P1’s network output gives a [finite comparison](docs/cams-comparison.md#delayed-feedback-in-twoarmlift). The modified baseline’s median pair exploitability is at least 0.00369, compared with at most 1.11e−8 for scalar Riccati.

For [pair exploitability](docs/cams-comparison.md#pair-exploitability-at-the-final-checkpoint), CAMS-MPC uses the primal P1 policy and a separately trained dual P2 policy. We use two atoms for two types and also report the original three-atom baseline. Each dual run receives another 20 optimizer seconds. We report [each player’s deviation and the resulting exploitability](docs/cams-comparison.md#unilateral-deviations) for the same frozen pair. We pair Riccati P1 with our binary dual recursion in Hexner, coupled flight and TwoArmLift, and with our neural dual solver in landing. In Hexner, landing and flight, our median upper bounds on pair exploitability fell below the corresponding CAMS-MPC lower bounds. In landing our median lies in [0.214, 8.24]. Training CAMS-MPC’s P2 against [two opponents](docs/cams-comparison.md#dual-training-in-landing) gives a median lower bound of 20.58. The [seven-game evaluation](#paired-exploitability) reports both players’ deviation gaps and their average at matched checkpoints.

In landing, both CAMS-MPC policies were sensitive to how P1 reacted to P2 deviations. We stored P1’s actions and probabilities at each history generated by P1 and its primal training opponent and used them even when P2 deviated. This change preserved nominal play and reduced the median P1 gaps to 1.005 with full enumeration and 0.851 with sampling. Tree Riccati attained 0.235 or less with unrestricted commands.

[Landing sensitivity](results/simultaneous/landing-sensitivity/README.md) · [Timing, memory and P1 gap bounds](results/simultaneous/cams-lq/README.md) · [Comparison protocol and reproduction](docs/cams-comparison.md)

## One-atomic feedback for P2

P1 may randomize to influence P2’s beliefs. **In all seven unrestricted LQ games, P2 can preserve its security guarantee with one action at each public history.** That action can change after any observed deviation. A sufficient condition is that the same correction to P1’s controls, using only past P2 actions, makes the payoff concave in P2’s controls for every type. Strict saddles for individual types alone do not suffice. [Matrix test and sufficient conditions](docs/causal-comparison.md)

The flight examples illustrate the difference between existence and computation. In coupled flight the types share the quadratic terms and a binary dual recursion gives P2’s feedback. With private tracking weights the one-atom condition still holds. We fit P2’s action with a neural network in this case. [Training and independent responses](docs/paired-results.md)

## Paired exploitability

We now evaluate **both players at the same checkpoint**. At expected cost **J**, P1 can reduce the cost to **L** against the fixed P2 policy, and P2 can raise it to **B** against the fixed P1 policy. The two deviation gaps are **J − L** and **B − J**. Their sum **B − L** is NashConv. Exploitability is half that sum.

The table reports **initial and final pair exploitability** at a fixed start and prior for each game. Hexner uses a separate 1,500-update run with a learned initial dual vector. The other six rows average five P1 seeds in the order shown in the paired curves. Each game links to the checkpoint records.

| Game | Identifier | Moves × seconds | Initial | Final | Updates | P2 / total |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| [Hexner](results/simultaneous/hexner/paired-initialization.json) | `hexner` | 10 × 0.1 | 0.21965 | 9.768e−6 | 1,500 | Dual / exact |
| [Navigation](results/simultaneous/joint/navigation.json) | `navigation` | 25 × 0.1 | 0.14568 | 1.892e−6 | 300 | Fixed dual / exact |
| [CartPole](results/simultaneous/one/cartpole.json) | `cartpole` | 50 × 0.04 | 5.850e−6 | 1.762e−9 | 2,000 | Neural / lower bound |
| [Coupled flight](results/simultaneous/joint/flight-bullet.json) | `flight-bullet` | 30 × 0.1 | 0.006338 | 7.088e−5 | 300 | Fixed dual / exact |
| [TwoArmLift](results/simultaneous/joint/manipulation.json) | `manipulation` | 32 × 0.05 | 0.0001579 | 1.146e−8 | 300 | Fixed dual / exact |
| [Nominal landing](results/simultaneous/one/landing.json) | `landing` | 10 × 0.1 | 2.01586 | 0.14940 | 2,000 | Neural / lower bound |
| [Private-weight flight](results/simultaneous/one/flight-landing.json) | `flight-landing` | 30 × 0.1 | 0.40825 | 0.01358 | 5,000 | Neural / lower bound |

![Deviation gaps and paired exploitability in the six remaining LQ games](docs/assets/joint.png)

For navigation, coupled flight and TwoArmLift, the total is exact. Sampling 8,192 paths estimates the split between players. In CartPole, nominal landing and private-weight flight (starred in the plot), the numerical P1 response search can miss a better deviation. The pair’s exploitability is a **lower bound** in all three. The P1 gap is a lower bound in CartPole and landing. In private-weight flight, sampling estimates the P1 lower bound and the P2 gap. The sampling error cancels in the sum. A small lower bound cannot certify equilibrium. Shading spans the five seeds.

**Changes in P2’s deviation gap.** Against the landing P1 policy at update 100, the initial P2 has a gap of 2.371. Switching to the trained P2 reduces it to 1.253. Both exceed the initial pair’s P2 gap of 0.027. The comparison across checkpoints includes a change of opponent. [Checkpoint swaps](docs/paired-results.md#changes-in-the-p2-deviation-gap) · [Hexner curve](docs/paired-results.md#paired-evaluation) · [Response calculations](EXPERIMENTS.md#5-how-p2-feedback-affects-nashconv)

## Control limits and nonlinear dynamics

**Bounded navigation.** Each row shows the same held-out start and goal under two policies. Each policy faces its own bounded best response. With immediate disclosure P2 can head toward the correct landmark on move 2. On the learned paths P2 remains uncertain until move 20.

![Learned and immediate disclosure with identical control limits. Each row compares the two policies for one goal.](docs/assets/gallery/bounded.gif)

For this start, the expected cost to P1 is **−0.187 with learned signaling** and **−0.031 with immediate disclosure**. Lower is better. These costs average over both types and all paths. We used the first equal-prior start in the held-out set and training seed 0. [Reproduce the comparison](docs/paired-results.md#animation-data).

Across 100 starts and five seeds, learning with bounds increased P1’s advantage over immediate disclosure by **29.1%** relative to clipping the LQ controls at execution.

![Control limits and disclosure in navigation, and measured cost reductions in CartPole](docs/assets/control.png)

In CartPole near upright, nonlinear planning reduced mean cost by **0.083%** relative to clipped LQ. Matching the simulator’s discrete dynamics in the linearization reduced the remaining improvement below 0.0001%. Both policies faced the same feasible disturbance search. With [six times the initial angle range](docs/cartpole-angle.md), nonlinear planning reduced cost by 0.0405% relative to discrete linearization. With both planners set to reveal immediately, the reduction was 0.0404%. The small planning benefit persists when the disclosure rule is fixed.

[Navigation data](results/simultaneous/navigation-control) · [CartPole data](results/simultaneous/cartpole-control) · [Planner comparisons](docs/paired-results.md#planner-comparisons)

We compared clipped and bounded linear planners in 30 paired PyBullet flight cases at update 200. Each case spans 30 moves. Against the best feasible disturbance found, mean clipped minus bounded cost was −1.80e−6 with a 95% interval from −5.34e−6 to 1.74e−6 across five seed means. [Trial scores](results/simultaneous/flight-panel.json) · [Reproduce the interval](docs/paired-results.md#planner-comparisons)

## CPU quick start

Train and evaluate a three-move game from the repository root with [uv](https://docs.astral.sh/uv/). No simulator or GPU is needed.

```bash
uv sync --locked --extra control
source .venv/bin/activate
python -m examples.two_trackers
```

The [example](examples/two_trackers.py) learns the signal probabilities, solves for feedback and prints both deviation gaps. Exploitability falls from about 0.383 to 0.00132. [Define your own matrices and find the paper experiments](docs/solver.md).

Run `python tools/paired_summary.py` to verify the table from saved records with the standard library. Run `python -m experiments.causal_comparison` for the [one-atom matrix test](docs/causal-comparison.md).

[Reproduce the figures](docs/paired-results.md#replay-from-saved-artifacts) · [Additional homing and fixed-opponent replays](docs/additional-replays.md)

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

The shared solver is in [`oslqg_bench/lq`](oslqg_bench/lq).
