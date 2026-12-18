# From a game to a policy pair

Run `python -m examples.two_trackers` from the repository root in the locked environment. The [complete example](../examples/two_trackers.py) uses two positions, a hidden left or right target and three simultaneous moves. On CPU, seed 0 gives exploitability about 0.38293 before training and 0.001317 after 100 updates. The printed posterior rows correspond to the two possible first signals. This small example illustrates the interface.

## Define your game

Subclass [BaseLQGame](../oslqg_bench/lq/games/base_lq_game.py). Supply the initial state and prior and register double precision buffers as in Trackers. For state dimension n, command dimensions m and d, and I private types, use the following shapes.

| Buffer | Shape | Meaning |
| --- | --- | --- |
| A, B1, B2 | n × n, n × m, n × d | Discrete transition Ax + B1u + B2v |
| R, S | I × m × m, I × d × d | Stage cost τ(uᵀRᵢu − vᵀSᵢv)/2 |
| Q, q, c | I × n × n, I × n, I | Terminal cost xᵀQᵢx/2 + qᵢᵀx + cᵢ |

Set the horizon K and total duration T. The step size is τ = T/K. Supply discrete dynamics directly. The dense LQ solver uses unrestricted controls. Use the [smooth game interface](tree-ilqr.md) for bounded or nonlinear examples.

## Scope of the implementation

The dense primal solver accepts `I` private types and `W` control labels per node. The [width example](../experiments/tree_width.py) uses two types and three labels. The [three-target game](../results/simultaneous/three-targets/README.md) uses three of each. The binary logit packing in this example, the scalar reduction and the binary dual recursion are specific to two types.

In [fixed_tree](../oslqg_bench/lq/primal_response.py), `game.I` counts types and `tree.indexer.I` counts labels. The last dimension of the probability array sets the width. Run `python -m experiments.tree_width` to compare pooling, full disclosure and a three-label strategy on the same game.

For the upper bound, the encoder separates nearby controls by shifting only the first coordinate. The implementation uses the Schur complement in that direction, which is bounded above by the largest eigenvalue in the paper. For the lower bound, fixing a feasible P2 policy lets each type minimize against it. State feedback gives the Riccati calculation in Section 6. The simulator comparison in Appendix B.4 also uses feedback affine in completed P1 controls and minimizes a stacked quadratic. Neither calculation assumes an optimal affine P2.

## Train and evaluate

1. The example converts binary logits to a dense probability array indexed by time, public node, type and signal. The dense array has shape `(K, W**K, I, W)`, with `W**k` live nodes at step `k`. Here `I = W = 2`. Memory grows exponentially with the horizon.
2. [fixed_tree](../oslqg_bench/lq/primal_response.py) propagates beliefs and checks the minimizing and maximizing Hessian blocks. Only impossible signals inherit the parent belief. A failed pivot or underflow of a supported conditional probability raises an error. Gradients of the root value train the logits. The primal response observes the current signal.
3. [best_response](../oslqg_bench/lq/primal_response.py) freezes P1, separates nearby actions and optimizes a simultaneous P2 response using completed histories. It rejects cases where P2 can change which encoder region is active. Do not read a failed solve as evidence of equilibrium.
4. [PurePolicy](../oslqg_bench/lq/dual_pure.py) computes deterministic P2 feedback for two types sharing Q, R and S under the binary recursion's pivot conditions. The example checks that the informed player attains both dual floors before printing the gaps. A different game can fail these checks. [One-atom existence](causal-comparison.md) alone does not supply this recursion.

## Find an experiment

| Result | Training | Evaluation and expected output |
| --- | --- | --- |
| Ten-step Hexner | [Dense P1](../experiments/p1_homing.py) and [P2 initialization](../experiments/dual_fit.py) | [Paired replay](paired-results.md#retraining-and-optional-simulators), final exploitability 9.768e−6 |
| Six simulator-derived grids | [Grid trainer](../experiments/retrain_grid.py) | [Saved policies and commands](paired-results.md#replay-from-saved-artifacts) |
| Matched nominal landing | [Comparison driver](../scripts/landing_match.sh) | [One-sided gaps and costs](landing-match.md) |
| Physical limits | [Navigation](../scripts/navigation_control.sh) and [CartPole](../scripts/cartpole_control.sh) | [Control comparisons](paired-results.md#planner-comparisons) |
| Fixed-opponent replays | [Simulator setup](benchmarks.md) | [Test protocol](../EXPERIMENTS.md#fixed-opponent-evaluation) |
