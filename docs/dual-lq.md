# Lower-game policies from the LQ matrices

These are development experiments. The default lower game gives the
informed minimizer the current announcement. In simultaneous evaluation
P2 samples a branch privately. Both actions become public only after
the move. The current informed command is absent from the decision API.

## Solver scope

The split actor predicts a centered initial dual target from the public
state and prior. Given the public state, remaining time and current
centered target, it predicts up to one label per type and offsets for
the next targets. After projecting the weights onto the simplex, the
actor subtracts their weighted average offset. The resulting weighted
mean of the targets equals the incoming target. Removing a scalar
common to all coordinates of one offset changes no decision, since the
loss shifts by that scalar. The actor can use one shared trunk or a
network per move. The optional softmax variant keeps positive weights
and can represent fewer actions by duplicating branches.

The physical command comes from a pure-announcement backup. The
implementation offers the following levels of support.

* The split layer and finite mixture LP allow any finite type count.
  The LP needs feasible columns. A certificate from the exchange routine
  additionally needs a global pricing bound.
* The matrix terminal oracle eliminates the informed response separately
  for each type, then maximizes the weighted cost in a common command.
  It checks the control pivots at the requested prices.
* The binary recursion supports common symmetric Q, R and S, with arbitrary
  type-dependent linear and constant terminal terms and common dynamics.
  It checks strict control pivots at every move. No support search or
  learned continuation is required in this domain.
* The scalar-action recursion permits a subset of binary games with
  different terminal Hessians. It propagates supported polynomial pieces
  and rejects unverified closure. Its scalar optimizer uses floating-point
  polynomial roots. The returned command is detached. Only the target
  derivative is supplied, with the envelope interpretation limited to
  regular solutions. At ties a selected branch derivative need not
  describe the directional derivative of the optimal value.

A general multistage backend for arbitrary type-dependent matrices and
control dimensions remains open. All backends use the full supplied
horizon. The code fits one network per game. No transfer between games
is assumed.

## Binary elimination

Write m for the difference between the positive and negative type
probabilities. For a fixed current announcement v, a lower guarantee b
must satisfy
```math
p^\top b \le H(v,m)
  = \inf_u \{ p^\top r(u,v) + L_{k+1}(Ax+B_1u+B_2v,m)\}
\quad\text{for every }m\in[-1,1].
```
Here L is the downstream support function and r includes the time step.
The best height at m is the lower convex envelope of H in m for that
same v. At a known prior the support of the convex hull equals the
support of the union, so maximize this height over v. A prescribed
continuation target can still require mixing.

For common costs, use s equal to the state with an appended one.
Eliminating u yields
```math
H(v,m)=a(s)+b(s)m+c m^2+v^\top(Ds+em)+v^\top Gv/2.
```
Replace the quadratic in m by its convex envelope
`min(c,0) + max(c,0) m²` before maximizing in v. With G negative
definite, completing the square adds a quadratic in (s,m), proving
closure from the terminal type average. At a fixed state write the
result as A + Bm + Cm². For a branch target y put
d = (y₊ − y₋)/2. The maximizing mean for the conjugate is the
projection of (d−B)/(2C) onto the mean interval when C is positive.
For C zero choose a maximizing endpoint or any mean at a tie. The
command is −G⁻¹(Ds+em) at this mean. The fixed-command convex envelope
has the same first derivative there as the maximized support. This
gives equality in the conjugate bound. One action suffices in this
domain. The backward pass has linear dependence on horizon and cubic
cost in the joint matrix dimension per move.

For the scalar backend, substitute the dynamics into the typewise
terminal matrices and propagate quadratics whose coefficients are
quadratic in m. Eliminate u only when its pivot is positive and independent
of m and its linear term is at most affine in m. For state-dependent
curvature, retain both the chord and the original quadratic when their
minimum can be propagated with the same maximizing command. If the
state dependence separates, an affine support cell is accepted only
when a single feasible column attains the prices at both ends. Convexity
then supplies the matching chord upper bound throughout the cell.

At a prescribed target, the worst mean on a cell is an endpoint
or an interior quadratic vertex. As functions of the scalar command
these values are quadratic or rational. Enumerate stationary points,
intersections and validity boundaries, then evaluate the original
quadratics and check stationarity. An unresolved case raises an error.

## Reproduction

Use a fresh output directory for each run. Run from the repository root.

```sh
python -m pytest -q tests/test_dual_binary.py tests/test_dual_scalar.py tests/test_dual_exchange.py
python -m experiments.dual_fit runs/dual/common --seed 0 --updates 1500
python -m experiments.dual_mixed runs/dual/single --steps 500
python -m experiments.dual_history runs/dual/shared --steps 2000 --seed 0
python -m experiments.dual_history runs/dual/separate --steps 2000 --seed 0 --separate
```

The second training command isolates one prescribed continuation. The
last two exercise every stage at varying states and dual targets,
including asymmetric initial priors. The four-move input is the original
shift register with its terminal cross term. No analytical action or
disclosure time is supplied. The comparisons use training-independent
matrix pricing and the exact mixture LP up to numerical tolerance.
Evaluate other seeds by changing the seed argument. The initial target
residual and the split residuals assume optimal future play. They do
not measure full-policy security or joint exploitability. Retain the
failed fits when assessing stability.

## Stability checks

The neuron weights at different times can compete. In a five-seed
development run of the separate-head variant, two seeds had mean
shortfall below 0.004 at the mixed stage and three exceeded 0.12.
The evaluation panel comprised 15 independently drawn continuous
contexts and the zero state at each move. These diagnostics do not
establish robust policy recovery. The single-state test alone misses
this failure. To reproduce the sensitivity runs use seeds 0 through 4
and 2,000 updates. The optional `--spread` flag initializes distinct
offsets and the `--interior` flag uses softmax probabilities. Neither
option supplies target actions or guarantees convergence.

## Independent targets and a differentiable mixture LP

A branch network can instead propose I vectors y independently. From each
pure backup construct a column b = y − N(y)1. Translation equivariance
makes this a feasible guarantee when the worst response to the selected
physical action has been evaluated globally. A local informed response
does not give this certificate.

At the initial prior p take the column with largest p·b. Its physical
command and vector are the opening decision. At later stages the LP
selects weights w minimizing max_i(z_i−Σw_a b_ai). Write B for the
weighted mean column. The adjusted targets z+b_a−B preserve the
incoming mean. They are bounded above by b_a+t1 componentwise, where
t is the LP value. Monotonicity then bounds the loss of each selected
action by t, assuming exact future play. This construction never needs
the informed player's private type.

Let p be an optimal simplex multiplier of the master. On a regular
basis with differentiable pure branches the envelope derivative is
```math
 dt=p^\top dz+\sum_a w_a(\nabla N(y_a)-p)^\top dy_a.
```
The implementation differentiates the optimal value. It does not
differentiate through changes in the selected support. At a tie a
selected multiplier gives no general smoothness guarantee.

With two labels and two types the two columns are weakly incomparable.
Indeed the difference of the pure losses lies between the smallest
and largest coordinate differences of their targets by monotonicity
and translation. Consequently the LP interpolates the two column
differences to match the incoming difference, or selects the nearer
endpoint. When the proposals already preserve the input mean, the
original mixture makes both constraints tight and is optimal for those
columns. Reweighting alone cannot fix poor proposals. The new network
therefore predicts the targets independently of their eventual weights.
For larger menus the code uses the finite master with a basic solution.

Run the independent-target experiment and the lower-game deviation
probes as follows. The latter merge labels producing identical current
actions before choosing an informed response. The second replay includes
the incoming target in the finite menu, which still gives at most I
positive weights. The finite deviations can miss a stronger response.

```sh
for seed in 0 1 2 3 4
do
    python -m experiments.dual_history runs/dual/columns --columns --seed "$seed"
    python -m experiments.dual_replay runs/dual/columns --seed "$seed"
done
```

## Finite quadratic continuations

The module `oslqg_bench.lq.dual_tests` starts from the original terminal
quadratics, one test per type. For each test it eliminates the informed
response separately. If the reduced quadratics are strictly concave in
the announcement, the solver minimizes the largest test loss. It checks
the gap between that maximum and the best available weighted certificate.
The weights here select adversarial tests. P2 still issues a common
command for this pure branch. The actor and mixture LP select P2 atoms.

The final move includes all type tests. At earlier moves, `combine`
averages the reduced quadratics before maximizing over the common
command. This produces new test trees with differentiable weights. Under
the uniform comparison assumptions, retaining a subset of possible trees
can underestimate the shortfall. Even a vanishing numerical gap on
that subset cannot certify a full-game guarantee. The value gradient
uses the envelope at regular optima. The returned action is detached.

## One-action execution on the closed binary family

The first deployment target is the unrestricted uniform saddle domain.
A sufficient condition for one announcement and a tractable formula for
its continuation are separate requirements. The implementation in
`dual_pure` uses the common-curvature binary recursion. It rejects a
game that fails those matrix checks.

The prior and the initial state enter the trained initialization head.
After that, at move k the announced command comes from the exact
remaining-horizon solve at (x,z). Only after the two commands become
public does the controller subtract the vector of running costs from z.
The branch heads of the earlier training experiment are disabled for
this execution test. For the same four grids one can also initialize
directly from the exact supporting vector.

To replay a saved training run use

```sh
python -m experiments.dual_pure runs/dual --seed 0 --steps 0 500 1000 1500
```

Supply the directory written by `experiments.dual_fit`. This computes
the loss of the learned initial target relative to the exact support,
averaged over 64 held-out contexts, with the additional default problem
state logged separately. It also replays the policy after independent
informed deviations. The initialization loss bounds the policy gap when
the exact continuation is used. It does not measure joint exploitability.
