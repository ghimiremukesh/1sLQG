# Replaying simultaneous games

## Paired evaluation

Use the [seven-game key and deviation gap definitions](../README.md#paired-exploitability). The [summary script](../tools/paired_summary.py) checks both gaps and the factor of two at every saved checkpoint before averaging seeds.

[Hexner](../results/simultaneous/hexner/paired-initialization.json) integrates all 1,024 histories. The paired experiment learns the initial dual vector and uses exact feedback. It ends at update 1,500. The separate demonstration uses the 2,000-update checkpoint.

![Hexner deviation gaps and exploitability](assets/hexner-pair.png)

In [navigation, coupled flight and TwoArmLift](../results/simultaneous/joint), P2 uses fixed exact feedback throughout P1 training. The two response calculations determine NashConv directly. Sampling 8,192 paths estimates the split between players. Shading in the joint plot spans five P1 seeds. Updates are shown on a log scale.

In [CartPole, nominal landing and private-weight flight](../results/simultaneous/one), a shared P2 fit per grid uses a stage-specific neural network on state and centered dual coordinates. We adapt the lower-dual objective from *State-Constrained Continuous-Control Zero-Sum Dynamic Games with One-Sided Payoff Information* (Anonymous, 2027, §4.2 and Appendix C). The independent multistart P1 search gives a feasible cost at least L. Subtracting it from B gives a lower bound on NashConv. The joint cost sums CartPole exit histories and nominal landing leaves. Private-weight flight samples uniform tails, affecting only the split between players.

A [common causal correction](causal-comparison.md) permits a single P2 action per history on all seven unrestricted grids. This existence result leaves the computational problem open. Private quadratic weights can make the inverse matrices in elimination depend on posterior belief, so a single quadratic continuation need not close under the recursion. The result does not determine whether an optimal strategy is affine.

The [joint archive](../results/simultaneous/joint/README.md) also contains older affine fits. For the three neural rows, only the fixed P1 and its response cost B are shared with those fits. Use the scores in `one/` for Table 1.

## Changes in the P2 deviation gap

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

## Timing of disclosure

Figure 3 uses all histories of each [saved P1 policy](../results/simultaneous/joint) at the final checkpoint. Let $p_k$ be P2’s posterior probability of the first type after move $k$. We plot $1-\mathbb{E}[p_k(1-p_k)]/[p_0(1-p_0)]$ with $p_0=1/2$. The expectation weights each history by its probability. In each of five runs this fraction was below 0.05% before the indicated move and above 99% on that move.

| Game | First move above 99% | Horizon |
| --- | ---: | ---: |
| Navigation | 23 | 25 |
| CartPole | 1 | 50 |
| Coupled flight | 18 | 30 |
| Private-weight flight | 28 | 30 |
| TwoArmLift | 1 | 32 |

[The plotting script](../tools/plot_disclosure.py) also checks the binary primal recursion for navigation, coupled flight and TwoArmLift. Its first positive coefficient in play order predicts each of these three timings. In TwoArmLift both controls enter the pose through the same matrix and P1 pays less for effort. The coefficient stays positive throughout the 32 moves. The optimality argument applies to the unrestricted primal LQ model. CartPole and private-weight flight use type-dependent quadratic costs, so their timings come from the learned policies.

The [disclosure calculation](../experiments/disclosure_schedule.py) also checks all 31 choices in private-weight flight. After 27 shared moves, P1 reveals the target on move 28. This choice gives the lowest primal cost (−0.302601) and simultaneous response cost (−0.434281) in that class. The five encoded P1 policies give mean costs of −0.302595 and −0.434275, respectively. Each has its largest increase in explained variance on move 28. Run python -m experiments.disclosure_schedule flight to recompute both columns.

## Animation data

The [first](../results/simultaneous/alternatives.json) and [second](../results/simultaneous/gallery.json) type files contain physical states and the posterior probability of the true type on each displayed history. The two panels show separate plays. Their probabilities need not add up to one. A selected path does not measure exploitability.

Run `python -m experiments.gallery` and then `python tools/render_gallery.py` from the repository root. The clock counts completed moves. Positions interpolate between recorded states for playback. Beliefs change only at move boundaries. Accelerations and forces show the command applied during the current interval. The final CartPole frame retains the last applied forces.

- Hexner and private-weight homing use the archived paths for both targets at even odds. The disturbed comparison uses the first paired draw of scenario 2 for the upper target.
- For navigation, landing, flight and TwoArmLift we select the more probable action for the actual type at each step of the final seed-0 policy. In the uniform continuation of private-weight flight we take the unshifted action on ties. CartPole uses the most probable exit time for type 1 and the continuing branch for type 2. We check the expected CartPole cost across all exit times against the paired checkpoint. The top view of TwoArmLift projects the end effectors and object onto the horizontal plane. Link angles are illustrative. These LQ trajectories make no claim about contact in the native simulator.
- Bounded navigation uses case 1200009, the first held-out start with equal priors. The left column uses seed 0 at update 5,000. Each panel shows a highest-mass leaf conditional on the true goal. The posterior uses all leaves sharing the observed prefix. The costs use all leaves and both goals. The [additional simulator replays](additional-replays.md#held-out-simulator-replays) use separate protocols.

Run `python -m experiments.bounded_replay` to solve both bounded tracking problems with separate simultaneous best responses and check both expected costs against [heldout.json](../results/simultaneous/navigation-control/heldout.json). This uses the [archived leaf probabilities](../results/simultaneous/navigation-control/gallery-signals.json). After training, `python -m experiments.bounded_replay --net runs/bounded-nav/net` re-exports them from the network checkpoint.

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
python -m experiments.one_pair runs/replay cartpole landing flight-landing --check
python -m experiments.replay --hexner-only
python -m experiments.joint_figure runs/replay/joint.png
python -m experiments.hexner_pair_figure results/simultaneous/hexner/paired-initialization.json runs/replay/hexner.png
python -m tools.plot_p1_gaps results/simultaneous/p1/traces.json runs/replay/p1.png --cartpole results/simultaneous/p1/private-native.json results/simultaneous/security/cartpole.json
python -m experiments.simulator_comparison runs/replay/control.png
~~~

The summary starts with Hexner at 0.219653 and ends its row at 9.76798e−6. The replay recomputes the simultaneous responses and pair costs from the [saved Hexner policies](../results/simultaneous/hexner) and checks all 16 paired checkpoints. The trajectory demonstration uses separate [homing arrays](../results/simultaneous/hexner/raw_arrays.npz). The gallery commands regenerate the [animation data](#animation-data) and the [GIFs](assets/gallery).

The joint command checks 105 rows per game against the archived responses. The neural replay writes 85 CartPole rows and 105 rows for each landing and flight model to `runs/replay`. The `--check` option compares each field against its archived counterpart before writing. It uses the saved independent response searches. The separate refit command below writes new results without requiring a match. Plotters read the published data and write `joint.png`, `hexner.png`, `p1.png` and `control.png` under `runs/replay`. [Additional figure commands](../EXPERIMENTS.md#6-reproducing-the-manuscript-figures) include the two NashConv examples.

## Planner comparisons

The control figure uses [navigation](../results/simultaneous/navigation-control) and [CartPole](../results/simultaneous/cartpole-control) scores. The last command prints the relative increase in advantage over immediate disclosure (29.15%) and the near-upright cost reduction against clipped LQ (0.08325%). Both compare means with shared starts and seeds. Navigation uses a bounded best response. CartPole uses a feasible disturbance search with a common disturbance across current signals.

The dashed line in Figure 5a uses the same disclosure time for all test cases. We searched all 26 possibilities on 300 separate validation starts and priors. The best rule conceals the goal for 20 moves and reveals on move 21. On the 100 held-out cases its mean cost was −0.186, below −0.179 for learned signaling and −0.148 for clipping. Each comparison uses the same bounds and a fresh best response. Run python -m experiments.disclosure_schedule navigation to check the selection and the three test costs.

Figure 5c pairs nonlinear planning with the linearization of the simulator’s discrete dynamics. Both planners use the same signaling policy within each comparison. With the initial angle range increased sixfold, the reduction in mean cost was 0.0405% with learned signaling and 0.0404% with immediate disclosure. Both comparisons use 64 matched starts. The learned policies have five seeds. Immediate disclosure has no trained parameters. The intervals come from paired bootstrap resampling.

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

This refits P2 and scores it against saved P1 policies. For the paired Hexner result, train both players in fresh directories and recompute the simultaneous responses.

~~~sh
python -m experiments.p1_homing hexner runs/pair/p1 --seed 0 --updates 2000 --interval 25
python -m experiments.dual_fit runs/pair/p2 --games hexner --seed 0 --updates 1500
python -m experiments.hexner_pair runs/pair/p1 runs/pair/p2 runs/pair/paired.json
~~~

Expect 16 paired rows ending at update 1,500. To reproduce each simulator-derived P1 policy from its initial seed, run the following. The training loop uses the task configuration, initial state, prior and checkpoint schedule. It exports parameters to runs and checks them against the saved policies after training.

~~~sh
for game in navigation flight-bullet manipulation cartpole landing flight-landing; do
  for seed in 0 1 2 3 4; do
    python -m experiments.retrain_grid "$game" "$seed" runs/grid
  done
done
~~~

For the [matched nominal landing comparison](landing-match.md) use its dedicated driver. The above commands train full-horizon LQ policies. The [native setup](benchmarks.md) is optional. The physical-limit comparisons use specialized planners and fresh output directories.

~~~sh
bash scripts/install_simulator.sh navigation
bash scripts/install_simulator.sh cartpole
source .venv/bin/activate
bash scripts/navigation_control.sh runs/bounded-nav 5
bash scripts/cartpole_control.sh runs/nonlinear-cart 5
~~~

Each run stores summaries in `summary/` and raw checkpoints and response records in sibling directories. The [fixed-opponent protocol](../EXPERIMENTS.md#fixed-opponent-evaluation) uses shorter planning windows.
