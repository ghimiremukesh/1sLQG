# Differentiable Tree Riccati Methods for Games with One-Sided Information

This repository contains the code for the paper *Differentiable Tree Riccati Methods for Games with One-Sided Information*.

[Reproduce the paper](docs/reproduce-paper.md) · [Lean proofs](lean/README.md) · [Signaling](#signaling-in-the-lq-games) · [P2 feedback](#one-atomic-feedback-for-p2) · [Exploitability](#paired-exploitability) · [CAMS-MPC](#training-time-and-exploitability-on-the-lq-games) · [Control limits and nonlinear dynamics](#control-limits-and-nonlinear-dynamics) · [CPU example](#cpu-quick-start)

## Signaling in the LQ games

P1 knows the payoff type. The algorithm learns the probability of each action given that type. For every update, a [Riccati recursion on the belief tree](docs/solver.md) solves for P1’s controls and P2’s responses in the primal game. In simultaneous play, P2 observes P1’s action only after both players act. We compute [P2’s strategy](#one-atomic-feedback-for-p2) separately.

### Concealment and partial disclosure

**Recovery of the analytical solution.** In Hexner’s game, P1 knows which of two targets to reach. We learn the signaling probabilities on the full ten-step tree without specifying a disclosure time. The gold star marks the true target. The green curve shows the probability P2 assigns to it after each move.

![Both targets give the same initial motion. P1 turns down or up at 0.5 seconds and P2 follows one move later.](docs/assets/gallery/hexner.gif)

The learned policy recovers Hexner’s analytical solution. P1 first steers toward its target at **0.5 s** and P2 follows at **0.6 s**. Here P2 averages the replies on the public tree. Over all paths and five runs, P1’s mean exploitability fell from 0.435 to 1.3e−5 in 2,000 updates. [Analytical trajectories](docs/hexner.md) · [Recompute the scores](docs/reproduce-paper.md)

**Partial disclosure.** With two types and common quadratic weights, an optimal primal tree under the paper’s saddle conditions can conceal the type until full disclosure. We test this restriction in a three-dimensional variant of Hexner’s game where the terminal weights depend on the landing site. A rightward opening is possible at either site and raises P2’s belief in B from 50% to 89.1%.

![Two landing sites viewed from above. The first acceleration leaves P2 more uncertain on the upper-right trajectory.](docs/assets/gallery/landing.gif)

The circles in panel d give the primal cost after optimizing the controls for each fixed disclosure time. Even if P1 can randomize the time and adapt it to past play, [the best policy that conceals the site until full disclosure](docs/landing-match.md#partial-disclosure) costs **0.23445**. Learning how much to reveal lowers the mean cost to **0.15191** (diamond).

![Hexner paths match the analytical solution. In landing, P2 learns more from a downward opening than from a rightward one. The learned policy costs less than every fixed disclosure time.](docs/assets/landing-disclosure.png)

### Signaling in four simulator-derived models

When the quadratic weights are common to both types, a scalar recursion predicts the optimal disclosure time. We compare those predictions with the learned policies in navigation, manipulation and pursuit. The second flight model and CartPole let the terminal or effort weights depend on the type.

![Private information and objectives in navigation, CartPole, flight and manipulation](docs/assets/simulator_benchmarks.png)

![P2 learns the type on move 23 in navigation, 1 in CartPole, 18 in pursuit (solid blue) or 28 with private tracking weights (dashed red) in flight, and 1 in TwoArmLift.](docs/assets/disclosure.png)

The curves average over [all public histories](docs/paired-results.md#timing-of-disclosure) at a fixed start and uniform prior. All five runs agree on the first move that removes 99% of P2’s initial uncertainty. The replays show both types from the same start, using the final policies of seed 0 in the unrestricted LQ models.

**Navigation.** The players move independently. Concealing the goal prevents P2 from steering toward the correct landmark. P2 assigns the true goal only 50.6% probability after 22 moves and over 99.9% on move 23. [Navigation with control limits](#control-limits-and-nonlinear-dynamics)

![The two navigation paths stay close until the last few moves. P2 learns which landmark P1 wants on move 23.](docs/assets/gallery/navigation.gif)

**TwoArmLift.** P1 pays about a fifth as much as P2 for the same effort, as in navigation. Here the pot moves with the sum of the commands. In the primal game P2 can counter each observed command with 3/16 of its magnitude in the opposite direction, regardless of the intended pose. Concealment would cost P1 its optimal first turn without weakening that response. The first yaw command reveals the pose.

In the simultaneous replay, P2 sees each command one move later. The gold outline shows the target pose from above. The height readout shows the lift. The object and gripper positions come from the LQ model. The arm links are schematic.

![Two grippers act on a shared object. The two desired poses have opposite shifts and yaw angles.](docs/assets/gallery/manipulation.gif)

**Flight.** Keeping the dynamics fixed, we change the objective from pursuit to tracking a destination with private weights. The first move that removes 99% of the uncertainty shifts from **18 to 28**. We checked all 31 fixed disclosure times in the second game. Move 28 gives the lowest cost. Read across a row to compare the same destination.

![Coupled and private-weight flight on a shared clock, with left destinations above and right destinations below.](docs/assets/gallery/flights.gif)

[Coupled flight](docs/assets/gallery/flight-bullet.gif) · [Private-weight flight](docs/assets/gallery/flight-landing.gif) · [How the paths were selected](docs/paired-results.md#animation-data)

**CartPole.** P1’s effort cost is private. To conceal it, both types would have to use the same force distribution. The low-cost type instead pushes harder, typically 1.35 N versus 1.19 N on the first move. Across [128 held-out starts and priors](results/simultaneous/p1/cartpole-network), the learned policy and immediate disclosure differ by less than 1e−8 in mean cost in each run. P2’s disturbance is shown in millinewtons.

![The cart and pole move under two simultaneous forces. The same first P2 force faces two different P1 forces.](docs/assets/gallery/cartpole.gif)

[Type 1 traces](results/simultaneous/alternatives.json) · [Type 2 traces](results/simultaneous/gallery.json) · [P1 exploitability and upper bounds](docs/paired-results.md#p1-training-viewed-separately)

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

For navigation, coupled flight and TwoArmLift, the total is exact. Sampling 8,192 paths estimates the split between players. In CartPole, nominal landing and private-weight flight (starred in the plot), the numerical P1 response search can miss a better deviation. The reported estimates give **lower bounds** on pair exploitability in these three games. The P1 gap is a lower bound in CartPole and landing. In private-weight flight, sampling estimates the P1 lower bound and the P2 gap. The sampling error cancels in the sum. A small lower bound cannot certify equilibrium. Shading spans the five seeds.

When P2 is learned, both policies can change between checkpoints. To measure the effect of updating P2 alone, compare the initial and trained P2 against the same P1. [Checkpoint swaps](docs/paired-results.md#changes-in-the-p2-deviation-gap) · [Hexner curve](docs/paired-results.md#paired-evaluation) · [Response calculations](EXPERIMENTS.md#5-how-p2-feedback-affects-nashconv)

### Training time and exploitability on the LQ games

The curves above track progress by update. To compare methods with different update costs, we allow **20 seconds of optimizer time per player** on the same CPU. CAMS-MPC trains P1 in its primal solver and P2 separately in its dual solver with two atoms. We use tree Riccati for P1, with binary dual feedback in Hexner and learned one-atom feedback in the private-weight variant.

Each Riccati update on the full tree took longer. In both games, our upper bound on median pair exploitability fell below the lower bounds for both CAMS-MPC variants. The table uses five seeds and simultaneous play.

| Ten-step game | Tree Riccati pair | CAMS-MPC | Sampled CAMS-MPC |
| --- | ---: | ---: | ---: |
| Hexner | ≤ 5.14e−5 | ≥ 0.373 | ≥ 0.340 |
| Private terminal weights (landing) | [0.214, 8.24] | ≥ 26.9 | ≥ 30.3 |

The timed runs have their own [initialization and P2 training protocol](docs/cams-comparison.md#pair-exploitability-at-the-final-checkpoint). The two methods also differ in the information available to P1’s training opponent. A [separate check with joint Adam](docs/landing-match.md#learning-the-controls-jointly) holds the primal tree and initialization fixed.

For the 30- and 32-move games, the full CAMS-MPC path indices alone would take 120 and 512 GiB. We compare with the sampled version. The scalar reduction avoids path enumeration and takes 0.25 seconds for 300 P1 updates in both coupled flight and TwoArmLift.

[Timing, memory and P1 bounds](results/simultaneous/cams-lq/README.md) · [Unilateral deviations](docs/cams-comparison.md#unilateral-deviations) · [Delayed feedback in TwoArmLift](docs/cams-comparison.md#delayed-feedback-in-twoarmlift) · [Sensitivity checks](docs/cams-comparison.md#landing-sensitivity)

## Control limits and nonlinear dynamics

**Bounded navigation.** We compare imposing limits during training with clipping the LQ controls at execution. The replay illustrates the learned policy against immediate disclosure. Each row shows the same held-out start and goal under two policies. Each policy faces its own bounded best response. With immediate disclosure P2 can head toward the correct landmark on move 2. On the learned paths P2 remains uncertain until move 20.

![Learned and immediate disclosure with identical control limits. Each row compares the two policies for one goal.](docs/assets/gallery/bounded.gif)

For this start, the expected cost to P1 is **−0.187 with learned signaling** and **−0.031 with immediate disclosure**. Lower is better. These costs average over both types and all paths. We used the first equal-prior start in the held-out set and training seed 0. [Reproduce the comparison](docs/paired-results.md#animation-data).

Across 100 starts and five seeds, learning with bounds increased P1’s advantage over immediate disclosure by **29.1%** relative to clipping the LQ controls at execution. A simpler rule did best here. Selecting the disclosure time on 300 separate cases gave move 21. Its test cost was **−0.186**, compared with **−0.179** for learned signaling and **−0.148** for clipping.

![Control limits and disclosure in navigation, and measured cost reductions in CartPole](docs/assets/control.png)

**Nonlinear CartPole.** Near upright, nonlinear planning reduced mean cost by **0.083%** relative to clipped LQ. Matching the simulator’s discrete dynamics in the linearization reduced the remaining improvement below 0.0001%. Both policies faced the same feasible disturbance search. With [six times the initial angle range](docs/cartpole-angle.md), nonlinear planning reduced cost by 0.0405% relative to discrete linearization. With both planners set to reveal immediately, the reduction was 0.0404%. The small planning benefit persists when the disclosure rule is fixed.

[Navigation data](results/simultaneous/navigation-control) · [CartPole data](results/simultaneous/cartpole-control) · [Planner comparisons](docs/paired-results.md#planner-comparisons)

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
