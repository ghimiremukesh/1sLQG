# Replaying simultaneous games

## What is measured

Use the [seven-game key and deviation gap definitions](../README.md#how-much-can-each-player-gain). The [summary script](../tools/paired_summary.py) checks both gaps and the factor of two at every saved checkpoint before averaging seeds.

[Hexner](../results/simultaneous/hexner/paired-initialization.json) integrates all 1,024 histories. The paired experiment learns the initial dual vector and uses exact feedback. It ends at update 1,500. The separate demonstration uses the 2,000-update checkpoint.

![Hexner deviation gaps and exploitability](assets/hexner-pair.png)

In [navigation, coupled flight and TwoArmLift](../results/simultaneous/joint), P2 uses fixed exact feedback throughout P1 training. The two response calculations determine NashConv directly. Sampling 8,192 paths estimates the split between players. Shading in the joint plot spans five P1 seeds. The display floor is 1e−12.

In [CartPole, nominal landing and private-weight flight](../results/simultaneous/one), a shared P2 fit per grid uses a stage-specific neural network on state and centered dual coordinates. We adapt the lower-dual objective from *State-Constrained Continuous-Control Zero-Sum Dynamic Games with One-Sided Payoff Information* (Anonymous, 2027, §4.2 and Appendix C). The independent multistart P1 search gives a feasible cost at least L. Subtracting it from B gives a lower bound on NashConv. The joint cost sums CartPole exit histories and nominal landing leaves. Private-weight flight samples uniform tails, affecting only the split between players.

A [common causal correction](causal-comparison.md) permits a single P2 action per history on all seven unrestricted grids. This existence result leaves the computational problem open. Private quadratic weights can make the inverse matrices in elimination depend on posterior belief, so a single quadratic continuation need not close under the recursion. The result does not determine whether an optimal strategy is affine.

## Why the P2 deviation gap changes

The P2 deviation gap compares the chosen P2 policy with a best response to the **same P1**. Along a training curve, that P1 policy changes. To separate the effects, run the following from the repository root in the [replay environment](#replay-from-saved-artifacts).

~~~sh
python -m experiments.deviation_replay
~~~

The [replay](../experiments/deviation_replay.py) holds each P1 checkpoint fixed while switching P2. It recomputes the paired cost, uses the corresponding saved maximizing response and checks the matched rows against the archives. Entries are means across five P1 seeds. Private-weight flight uses the same sampled tail labels for both P2 policies at a fixed P1 checkpoint.

| Game | Fixed P1 update | P2 updates | P2 deviation gap |
| --- | ---: | ---: | ---: |
| Nominal landing | 0 | 0 | 0.0270 |
| Nominal landing | 100 | 0 → 100 | 2.3712 → 1.2530 |
| Private-weight flight | 0 | 0 | 0.00237 |
| Private-weight flight | 250 | 0 → 250 | 0.18860 → 0.07713 |
| Nominal landing | 1,000 | 1,000 → 1,100 | 0.2474 → 0.2670 |
| Private-weight flight | 4,000 | 4,000 → 4,250 | 0.00215 → 0.00284 |

In both games the trained P2 responds better than the initial P2 to the first P1 checkpoint after initialization. The last two rows show a different effect. Even with P1 fixed, an update to P2 can increase its gap. P2 trains against a search for adverse responses, so there is no guarantee of improvement against every particular P1 policy.

## P1 training viewed separately

Here we freeze each P1 checkpoint and compare B with the game value or a fixed lower security level. A lower level gives an upper bound on P1's gap to the value. The paired plots instead track both policies. [P1 traces](../results/simultaneous/p1) cover five seeds at equal prior. Shading spans their range.

![P1 gap and upper bounds over training](assets/p1-gaps.png)

## Selected histories

The illustrative histories are individual paths. Hexner uses the recorded upper goal. Nominal private-weight homing uses the balanced start. The two disturbed panels use trial 0 of scenario 2 with the same velocity disturbances. The other LQ panels use seed 0, type 2 and the final checkpoint. In CartPole the high-cost type always continues. The posterior conditions on the remaining probability of continuation for the low-cost type. The replay checks the expected cost across all exit histories against the paired checkpoint. In the remaining simulator examples we select the most likely signal given that type, restricting private-weight flight to continuing trained prefixes. Only the viewer sees the goal marker. Positions interpolate between recorded decisions and beliefs update at decision boundaries. The navigation and CartPole simulator replays below the LQ results use separate protocols.

## Replay from saved artifacts

Run from the repository root. Use Python 3.12 and the locked environment. The control extra installs CasADi for the smooth-game tests. These commands regenerate the gallery, check the seven causal conditions and replay the six simulator grids without retraining.

~~~sh
uv sync --locked --extra control
source .venv/bin/activate
python tools/paired_summary.py
python -m pytest -q
python -m experiments.causal_comparison
python -m experiments.gallery
python tools/render_gallery.py
python -m experiments.joint navigation flight-bullet manipulation
mkdir -p runs/replay
cp results/simultaneous/one/*.npz runs/replay/
python -m experiments.one_pair runs/replay cartpole landing flight-landing
python -m experiments.joint_figure runs/replay/joint.png
python -m experiments.hexner_pair_figure results/simultaneous/hexner/paired-initialization.json runs/replay/hexner.png
python -m tools.plot_p1_gaps results/simultaneous/p1/traces.json runs/replay/p1.png --cartpole results/simultaneous/p1/private-native.json results/simultaneous/security/cartpole.json
python -m experiments.simulator_comparison runs/replay/control.png
~~~

The summary starts with Hexner at 0.219653 and ends its row at 9.76798e−6. Its paired run replays from saved response values. The trajectory demonstration uses separate [homing arrays](../results/simultaneous/hexner/raw_arrays.npz). The gallery commands rewrite [gallery.json](../results/simultaneous/gallery.json) and the ten GIFs in [assets/gallery](assets/gallery).

The joint command checks 105 rows per game against the archived responses. The neural replay writes 85 CartPole rows and 105 rows for each landing and flight model to `runs/replay`. It reads the saved independent response searches. Plotters read the published data and write `joint.png`, `hexner.png`, `p1.png` and `control.png` under `runs/replay`. [Additional figure commands](../EXPERIMENTS.md#6-reproducing-the-manuscript-figures) include the two NashConv examples.

## Planner comparisons

The control figure uses [navigation](../results/simultaneous/navigation-control) and [CartPole](../results/simultaneous/cartpole-control) scores. The last command prints the relative increase in advantage over immediate disclosure (29.15%) and the near-upright cost reduction against clipped LQ (0.08325%). Both compare means with shared starts and seeds. Navigation uses a bounded best response. CartPole uses a feasible disturbance search with a common disturbance across current signals.

The [PyBullet panel](../results/simultaneous/flight-panel.json) compares clipped and bounded linear planners at update 200. Run `python tools/flight_summary.py` to compute clipped minus bounded cost under zero disturbance and the best feasible response found. The latter gives −1.80e−6. Its 95% Student t interval across five seed means includes zero. These records support only the linear planner comparison. The LQ TwoArmLift and nominal landing rows have no corresponding native performance claim.

## Retraining and optional simulators

The replay uses archived checkpoints. For a fresh neural P2 fit and independent response search, use a separate CPU environment with JAX 0.9.2, NumPy 2.5.3 and SciPy 1.18.1. Set `JAXPY` to that Python executable. Use the locked project environment for export and scoring. The commands write to a separate directory.

~~~sh
mkdir -p runs/refit
python -m experiments.one_data runs/refit cartpole landing flight-landing
"$JAXPY" -m experiments.one_dual runs/refit cartpole landing flight-landing
"$JAXPY" -m experiments.one_audit runs/refit cartpole landing flight-landing
"$JAXPY" -m experiments.one_stress runs/refit cartpole landing flight-landing
python -m experiments.one_pair runs/refit cartpole landing flight-landing
~~~

This refits P2 against the archived game specifications and pairs it with saved P1 policies. For full training see [homing](hexner.md), [P1 training configurations](https://github.com/ghimiremukesh/1sLQG/blob/4a3ead24b8fdab86aa509867474355a088f3665b/docs/p1-gaps.md) and [paired Hexner training](https://github.com/ghimiremukesh/1sLQG/blob/4a3ead24b8fdab86aa509867474355a088f3665b/docs/manuscript-comparisons.md). The latter two links include training code outside this checkout. They are optional for replay.

[Native setup](benchmarks.md) and [fixed-opponent training](../EXPERIMENTS.md#fixed-opponent-evaluation) cover the shorter planning windows. The [smooth game examples](tree-ilqr.md) illustrate the differentiable layer. The measured planner comparisons use specialized implementations.
