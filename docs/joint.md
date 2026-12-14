# Paired lower-dual evaluation with affine baselines

The [neural follow-up](one.md) supplies the current private-cost panels. The following commands reproduce the earlier affine comparison.

This experiment specializes the lower-dual feedback objective in *State-Constrained Continuous-Control Zero-Sum Dynamic Games with One-Sided Payoff Information* (Anonymous, 2027, §4.2 and Appendix C, under review). It uses the unsmoothed terminal maximum, type-specific running costs, and one atom on the unrestricted grids. The one-atom justification is the [common causal correction](causal-comparison.md). The policy class and optimizer below are specific to this experiment. This is a separate implementation from football CAMS-MPC.

## Solver decision

With prior weights p, minimizing a pooled control with Hessian H(p) and linear term b(p) contributes −b(p)ᵀH(p)⁻¹b(p)/2. Even the scalar choice H(p)=1+p and b(p)=1 produces a rational function. The binary recursion needs a joint quadratic in state and mean, with a belief curvature independent of state and announcement. Neither property follows from strict individual saddles. At fixed adversarial children one can eliminate each informed control, average and maximize one shared P2 action. One still has to find the worst continuation after every observed move. A bounded number of active tests per node permits exponentially many descendants and branch changes can destroy differentiability. This rules out directly extending the current recursion. It is no complexity lower bound for other algorithms.

The common correction test transfers typewise guarantees by Jensen's inequality. The stronger uniform comparison also gives attainment via closed, locally bounded witness sets. Against a known deterministic P2 every P1 deviation traces a physical sequence. Hence minimizing over all sequences separately per type suffices for L. P2 issues each command before seeing the current informed action.

## Reproduction

Run from the experiment branch with its Python dependencies. The default command replays stored policies, independently solves responses, and checks every recorded row. Append `--refit` to regenerate the P2 parameters and scores in place. P1 is never trained by these commands. Small changes in floating-point linear algebra may change a line-search stopping point.

~~~sh
python -m experiments.joint navigation cartpole flight-bullet manipulation landing flight-landing
python -m experiments.joint_figure runs/p2_joint.pdf main affine
python -m experiments.joint_figure runs/p2_landing.pdf appendix affine
python -m pytest -q tests/test_joint.py tests/test_causal_comparison.py tests/test_dual_exchange.py tests/test_dual_pure.py
~~~

[Policy arrays and results](../results/simultaneous/joint) include the nominal start, uniform prior, update indices including zero, and five P1 seeds. Each s0 through s4 stores the executable strengths or logits. The common model counts strengths from the terminal end. Sparse private flight uses initialization(K, seed, 0.1). The deployment uses the original grid, time step, and 0.001 encoder separation. No clipping or native physics is used. [Hexner](manuscript-comparisons.md#joint-hexner-replay) keeps the original paired initialization experiment.

For navigation, coupled flight and TwoArmLift, the saved P2 matrices and supporting vector are fixed across updates. We independently attain both dual floors and compute the maximizing response by quadratic elimination. At each sampled history the conditional response loss is half the squared norm of the command residual in the negative control Hessian. Telescoping gives B−J. We estimate this split using 8,192 paths with common draws across updates for a given seed. J_se is its within-checkpoint standard error. Unobserved rare branches may contribute even if empirical dispersion is negligible.

For CartPole and both landing grids the single full-horizon fit per game uses stagewise affine heads on public state. The command ignores the inherited dual target. For a fixed policy with typewise minima s, minimizing max_i(z_i−s_i)−pᵀz over z gives −pᵀs at z=s. This eliminates the initial target analytically. The one-atom theorem does not imply optimality in this class. We compare Riccati and dense responses and replay their commands. We sum CartPole exit histories, all 1,024 nominal landing leaves, and conditional moments on uniform private flight tails. Both CartPole bounds coincide numerically at every saved row.

CartPole starts at zero. For separate vehicles we use the informed vehicle state and a bias initialized with the best open-loop sequence. We require a minimum response eigenvalue of 1e−6 and add a log determinant to security with weights 0.01, 0.001, 0.0001 and 0.00001 for at most 100 accepted updates each before unregularized refinement. We pair by accepted update index and freeze P2 when backtracking stops. The last accepted steps were 738, 268 and 420 respectively. These stops do not certify stationarity. Each JSON row records the actual P2 index for trained policies.

| Grid | Mean initial NashConv | Mean final NashConv | Mean final exploitability |
|---|---:|---:|---:|
| Navigation | 0.29137 | 3.7844e−6 | 1.8922e−6 |
| CartPole | 1.1700e−5 | 3.5237e−9 | 1.7619e−9 |
| Coupled flight | 0.012675 | 1.4176e−4 | 7.0879e−5 |
| TwoArmLift | 3.1571e−4 | 2.2915e−8 | 1.1458e−8 |
| Nominal landing | 4.0317 | 1.6509 | 0.82545 |
| Private-weight flight | 0.81650 | 0.045770 | 0.022885 |

NashConv is B−L. The deviation gaps J−L and B−J sum to it. Only the split between players on the common grids depends on path sampling. All response values are numerical. These fixed-start results do not imply performance on new starts or on bounded nonlinear plants. The large nominal landing residual includes a mean P2 deviation gap of 1.2863. This comparison uses the learned P1 policies and is distinct from previously constructed reference pairs.
