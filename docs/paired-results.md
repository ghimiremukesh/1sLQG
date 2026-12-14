# Replaying simultaneous games

## What is measured

P1 minimizes cost and P2 maximizes it. Both act before seeing the current action of the other player. Let J be their paired cost, B the maximum cost against fixed P1 and L the minimum against fixed P2. The gains are J − L and B − J. NashConv is B − L and exploitability is (B − L)/2.

[Hexner](../results/simultaneous/hexner/paired-initialization.json) integrates all 1,024 histories. The paired experiment learns the initial dual vector and uses exact feedback. It ends at update 1,500. The separate demonstration uses the 2,000-update checkpoint.

![Hexner gains and exploitability](assets/hexner-pair.png)

In [navigation, coupled flight and TwoArmLift](../results/simultaneous/joint), P2 uses fixed exact feedback throughout P1 training. The two response calculations determine NashConv directly. Sampling 8,192 paths estimates the split between players. Shading in the joint plot spans five P1 seeds. The display floor is 1e−12.

In the [three private-cost grids](../results/simultaneous/one), a shared P2 fit per grid uses a stage-specific neural network on state and centered dual coordinates. We adapt the lower-dual objective from *State-Constrained Continuous-Control Zero-Sum Dynamic Games with One-Sided Payoff Information* (Anonymous, 2027, §4.2 and Appendix C). The independent multistart P1 search gives a feasible cost at least L. Subtracting it from B gives a lower bound on NashConv. The joint cost sums CartPole exit histories and nominal landing leaves. Private flight samples uniform tails, affecting only the gain split. Files under joint for these three grids contain the earlier affine comparisons. See [neural methods and fit commands](https://github.com/ghimiremukesh/1sLQG/blob/4a3ead24b8fdab86aa509867474355a088f3665b/docs/one.md).

A [common causal correction](causal-comparison.md) permits a single P2 action per history on all seven unrestricted grids. This existence result leaves the computational problem open. Private quadratic weights can make the inverse matrices in elimination depend on posterior belief, so a single quadratic continuation need not close under the recursion. The result does not determine whether an optimal strategy is affine.

## P1 training viewed separately

Here we freeze each P1 checkpoint and compare B with the game value or a fixed lower security level. A lower level gives an upper bound on P1's gap to the value. The paired plots instead track both policies. [P1 protocol and references](https://github.com/ghimiremukesh/1sLQG/blob/4a3ead24b8fdab86aa509867474355a088f3665b/docs/p1-gaps.md)

![P1 gap and upper bounds over training](assets/p1-gaps.png)

## Selected histories

The illustrative histories are individual paths. Hexner uses the recorded upper goal. Nominal private-weight homing uses the balanced start. The two disturbed panels use trial 0 of scenario 2 with the same velocity disturbances. The other LQ panels use seed 0, type 2 and the final checkpoint. In CartPole the high-cost type always continues. The posterior conditions on the remaining probability of continuation for the low-cost type. The replay checks the expected cost across all exit histories against the paired checkpoint. In the remaining simulator examples we select the most likely signal given that type, restricting private-weight flight to continuing trained prefixes. Only the viewer sees the goal marker. Positions interpolate between recorded decisions and beliefs update at decision boundaries. The navigation and CartPole simulator replays below the LQ results use separate protocols.

## Reproduce from the repository root

Use Python 3.12 and the locked environment. The control extra installs CasADi for the smooth-game tests. These commands regenerate the gallery, check the seven causal conditions and replay the six simulator grids without retraining.

~~~sh
uv sync --locked --extra control
source .venv/bin/activate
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

The smooth tree layer accepts time-dependent dynamics and type-dependent costs. [Examples](../tests/test_smooth_game.py) check unequal command dimensions, gradients, bounded navigation and nonlinear CartPole. The historical simulator runs used specialized implementations. [Matched protocols](https://github.com/ghimiremukesh/1sLQG/blob/4a3ead24b8fdab86aa509867474355a088f3665b/docs/manuscript-comparisons.md) cover the independent response searches and Hexner training. The [flight audit](https://github.com/ghimiremukesh/1sLQG/blob/a98154a98eb44962242d17523929f7cb15cf99af/docs/native-panels.md) compares two linear planners in native physics. Only 20 of 30 nonlinear flight records passed the audit, so we omit an aggregate nonlinear comparison. The [TwoArmLift iLQR trial](https://github.com/ghimiremukesh/1sLQG/blob/a98154a98eb44962242d17523929f7cb15cf99af/docs/lift-ilqr.md) reduced the weighted residual but failed the maximum residual test. We report no trained native lift or native landing comparison.
