# P2 feedback trees in Hexner's game

The [tree solver](../oslqg_bench/lq/dual_tree.py) maximizes a lower bound on P2's security value at one specified initial state and prior. Each node is indexed by P2's past draws. Its sampling probabilities are fixed across P1 histories. Its actions are affine functions of every completed P1 control. The tree can branch at any subset of moves. It stores the complete horizon and grows exponentially when every move branches.

## Reproduction

Run on the experiment branch with the project environment active. The default is ten moves in one second, one P2 action per node and the effort weights from the paper. A fit takes only the LQ matrices, initial state, prior and branching profile. The analytical trajectories enter the evaluation after training.

~~~bash
python -m experiments.hexner_dual --save runs/security/k10.npz
python -m experiments.hexner_dual --steps 12
python -m experiments.hexner_dual --steps 14
python -m experiments.hexner_dual --atoms 2
python -m pytest -q tests/test_dual_tree.py
~~~

To reproduce [all saved scores](../results/simultaneous/hexner/dual/scores.json) without refitting, use the following commands. Filenames beginning with half use the three-move comparison with half the effort weights. The archive includes the seed and termination message at each training stage. Replaying a saved tree skips the optimizer.

~~~bash
archive=results/simultaneous/hexner/dual
for model in k10 k12 k14 binary10; do
    python -m experiments.hexner_dual --load "$archive/$model.npz"
done
for m in 1 2; do
    python -m experiments.hexner_dual --load "$archive/half$m.npz" --half-effort
    python -m experiments.hexner_dual --steps 3 --atoms "$m" --half-effort
done
~~~

## Response and dual coordinates

For lower timing, P1 sees P2's draw before responding. Given the past label sequence and the vector $h=(1,u_0,\ldots,u_{k-1})$, type $i$ minimizes its quadratic separately for each current draw $a$. We factor the current control block, take the Schur complement and average the resulting costs $b_i^a(h)$ with probabilities $\lambda_a$. For simultaneous timing we average before minimizing. In both calculations P1 sees earlier labels. If different labels induce identical observed controls, disclosing the labels can give P1 extra information. The resulting lower bound remains valid.

Writing $s=\sum_a\lambda_a b^a$, the lower dual split is $y^a=z+b^a-s$. Its mean is $z$. It makes $y^a-b^a$ constant over draws and hence minimizes the expected maximum coordinate of that difference. Subtract the vector of realized stage costs from the chosen child dual to update it after a move. The implementation retains past costs in the quadratic forms. They cancel in $b^a-s$. At the root, the vector of typewise minima $\sigma$ gives the maximizing initial dual up to a common shift for this fixed tree. The overall bound is $p^\top\sigma$.

We use reverse Cholesky scaling when the prior-average control blocks have the required signs. A lower triangular change of coordinates preserves causality. Otherwise we use physical coordinates. A log determinant term promotes positive definite P1 control blocks during early L-BFGS iterations. We remove it in the final stage and reject steps outside the strict domain. The method needs a feasible initial response and gives no general global convergence guarantee. A line search stopping or reaching an iteration budget does not establish recovery.

## Independent bounds

For each type we separately assemble and minimize a sparse quadratic over the entire contingent P1 plan. The 10-move binary case has 4,092 scalar variables per type. This gives a direct check of the recursion, including nonanticipation. The field named clairvoyant_lower grants access even to future draws, a strictly stronger information pattern. This additional diagnostic requires positive definite responses on each frozen leaf. The upper bound maximizes P2's cost against the analytical P1 paths with identical completed histories tied exactly. The gap uses the causal response value. Tiny negative gaps can arise from floating-point error.

| Moves | Actions per node | Lower value | Maximum on-path P2 error |
| ---: | ---: | ---: | ---: |
| 10 | 1 | −0.4490877904 | 6.05e−8 |
| 12 | 1 | −0.4320801630 | 7.52e−10 |
| 14 | 1 | −0.4194327143 | 8.43e−9 |
| 10 | 2 | −0.4490877904 | 3.54e−6 |

All four absolute gaps are below $10^{-10}$. These tests establish numerical recovery on the listed instances. The response on histories outside the equilibrium paths need not coincide with a particular analytical policy.

## Playing P2

~~~python
import numpy as np
from oslqg_bench.lq.dual_tree import FeedbackTree

tree = FeedbackTree.load("results/simultaneous/hexner/dual/binary10.npz")
rng = np.random.default_rng(42)
p, actions = tree.choices([])
a = rng.choice(len(p), p=p)
opening = actions[a]
# After both actions are public, use the actual P1 move.
p, actions = tree.choices([[0.4, -0.2]], labels=[a])
~~~

The stored policies use unconstrained physical actions. For the three-move comparison the raw policy may exceed the box $[-16,16]$ after a deviation. The [bounded Hexner implementation](../experiments/hexner_dual.py) keeps the original policy as a virtual trajectory. At each move it projects the virtual implied target onto the segment between the two targets, then computes the tracking control from the actual projected position. Each positive weighted squared distance to either target can only decrease. By the tracking identity this weakly increases P1's cost for every control and label path. The projected position stays in the unit box by convexity, so the maximum absolute control is at most twice the maximum tracking gain, below 9.73 for this comparison. The analytical P1 path and P2 best reply are feasible in the box. The projected policy therefore retains the same bracket. This argument uses the separated tracking costs of Hexner's game.
