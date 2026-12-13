# Full-horizon evaluation from joint path probabilities

The [path evaluator](../oslqg_bench/lq/path_tree.py) computes the original
unconstrained primal objective. It accepts a distribution over complete
signal paths, conditional on the type, in joint probability coordinates.
It also evaluates a frozen P1 against simultaneous moves. It does not train
a new strategy or specify the time at which a player should reveal a type.

## Equivalence

Let $m_{wi}$ be the joint mass of the length-$K$ label sequence $w$
and type $i$, so $\sum_w m_{wi}=p_i$. At prefix $h$ let
$M_{hi}=\sum_{w\succeq h}m_{wi}$ and $M_h=\sum_i M_{hi}$. For
positive denominators the unique induced quantities are

$$
p_i(h)=M_{hi}/M_h,\quad
\lambda_a(h)=M_{ha}/M_h,\quad
\alpha_i^a(h)=M_{ha,i}/M_{hi}.
$$

On an unreachable type-prefix pair we can choose any probability vector.
The product of the conditional probabilities along a path telescopes to
$m_{wi}/p_i$ for positive $p_i$. Conversely, multiplying the original
behavioral probabilities along a path and weighting by $p_i$ gives the
joint masses. This is an exact change of coordinates for the fixed public
tree with state-independent branch laws. Repeated rows are combined.
A stored path must include every decision. There is no probability cutoff.

The Riccati backup uses one saddle per positive-mass edge. If the support
contains $N$ paths, there are at most $KN$ such edges. Explicit prefix
storage can take $O(K^2N)$ integers. Both costs can remain exponential
when many paths have positive probability. In particular this representation
alone does not make a dense softmax tree small.

## Directional derivatives

Let $J_{wi}$ be the type-$i$ cost obtained by following path $w$ under
the current unencoded primal saddle controls. On a fixed support and
under strict edge saddles, a mass variation $d$ with zero column sums
has derivative

$$
D V(m)[d]=\sum_{w,i} d_{wi} J_{wi}.
$$

Indeed, the root payoff is the sum of the path payoffs weighted by $m$.
The derivative through each optimized control vanishes by stationarity
at the corresponding edge, including the continuation term. Equivalently,
one may differentiate the weighted sum in the finite extensive form.
The formula gives a gradient on the prior-preserving affine space, so
adding a type-specific constant to each column has no effect.

Consider next a previously unused child of a reached prefix $h$.
Insert total mass $\epsilon$ with type probabilities $q$ and a fixed
conditional continuation beginning with that child. Remove the same
type masses from the old paths according to $d_{wi}\geq0$ with
$\sum_w d_{wi}=q_i$. Only positive donor entries can be reduced.
Let $c_{hi}$ denote the accrued cost before the insertion and let
$V_{\rm new}(x_h,q)$ include the new edge and its whole continuation.
Under strict saddles both on the old support and in this new subtree,
the right derivative is

$$
\sum_i q_i c_{hi}+V_{\rm new}(x_h,q)-\sum_{wi}d_{wi} J_{wi}.
$$

To see this, eliminate the new subtree first. Its conditional law is
independent of $\epsilon$, so its contribution to the unnormalized
payoff is $\epsilon V_{\rm new}$. Differentiate the remaining smooth
problem at zero. The old control derivatives cancel as before. The new
state derivative is multiplied by $\epsilon$ and vanishes at zero.

For a single incoming type the continuation is the complete-information
Riccati value, independent of its subsequent labels. The evaluator computes
these marginal costs for every missing sibling. A mixed incoming law can
have a different continuation value. Checking only single-type insertions
cannot establish stationarity against all changes of support. No claim
of convergence for a support-changing optimizer follows from the
bounded-logit stationarity result.

## Execution and verification

In a binary tree only siblings with positive mass need separation. If the
difference between their affine actions is independent of past P2 actions,
the actual encoding offsets are constant along each public prefix. This is
checked by propagating the linear dependence of the reachable state on all
earlier P2 moves. In that case, the [conditional response backup](p1-gaps.md)
gives an exact continuous response, verified by an independent forward
payoff sum. Otherwise we replay a feasible causal response and bound the
supremum with the primal encoding allowance. Neither case discloses the
current P1 label before the simultaneous decision.

Run the regression tests with

~~~bash
python -m pytest -q tests/test_path_tree.py
~~~

The tests compare small trees to dense backward passes, check typewise
mass sensitivities, and check branch insertions by finite differences.
On the 50-move CartPole and 30-move flight approach grids, the tests
compare a known family of mass distributions against a separately coded
recursion and check mixed insertions and responses. These inputs are
numerical checks only.
