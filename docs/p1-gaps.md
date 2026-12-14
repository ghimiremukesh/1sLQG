# Evaluating a frozen informed strategy

P1 minimizes the cost. At each checkpoint we compute the largest cost
$B$ attainable by P2 against the **same** P1 probabilities and controls.
A P2 decision can depend on every completed move. It cannot depend on
the branch that P1 is about to draw. The P1 strategy gap is $B-V$ for
simultaneous value $V$. A lower security level $L$ gives the upper
bound $B-L$. No P2 training update enters these curves.

![Simultaneous P1 strategy gap in Hexner and upper bounds in five other LQ models. The nominal landing bound levels off above 0.23.](assets/p1-gaps.png)

The solid curve is the arithmetic mean over seeds 0–4. Shading spans the
minimum and maximum. Each panel uses a separate logarithmic scale. All
games use unbounded controls, equal initial probabilities and the paper's
first-coordinate separation rule with distance 0.001. This figure does
not measure performance after clipping or on nonlinear dynamics.

| Game | Moves | Mean final gap or bound | Reference |
| --- | ---: | ---: | --- |
| Hexner | 10 | 1.30e−5 | Exact value −2880/6413 |
| Nominal landing | 10 | 0.23277 | Lower endpoint of a rational interval of width 9.22e−9 or less |
| Navigation | 25 | 3.78e−6 | Numerical lower bound |
| CartPole | 50 | 3.52e−9 | Numerical lower bound |
| Coupled flight | 30 | 1.42e−4 | Numerical lower bound |
| TwoArmLift | 32 | 2.29e−8 | Numerical lower bound |

The two homing games use independent logits at every internal history
and 2,000 Adam updates at 0.03. We score the initialization and every
25th update. The archived Hexner demonstration is a different run.
The nominal landing reference comes from the independently constructed
[strategy pair](p2-history.md#partial-disclosure-in-nominal-landing).
Its gap cannot be attributed to the trained P1. Refining the archived
landing probabilities at the nominal start for 2,000 updates on the
primal objective also left a simultaneous gap of about 0.233.

For CartPole we fit one conditional logit per move at a fixed start.
The plot uses the upper endpoint of the response interval at each of
17 checkpoints per seed. After 2,000 updates, 0.14% of the initial mean
bound remains. This comparison is separate from the network trained
across starts and priors. See the [figure commands](manuscript-comparisons.md)
to reproduce all six panels.

For navigation, flight and TwoArmLift we train the time-conditioned network for 300 Adam
updates at 0.02 and score every iterate. The three numerical lower bounds
come from minimizing over each type's complete continuous control sequence
against a previously saved feasible P2 policy. No optimality assumption
about that policy is needed. We repeat the final comparison at 64 new
starts and priors per game. The mean bounds across the 320 seed–context
pairs are 2.77e−6 for navigation, 1.06e−4 for coupled flight and 1.71e−8 for
TwoArmLift. Each seed uses the same 64 contexts.

### Archived neural policies

The original ten-move networks take the initial state and prior as input
and predict distinct logits for every depth, history, type and action.
The hidden layer has 64 SiLU units. The input helper checks shapes and
does no statistical scaling. Each model was trained in single precision.
We load its weights in double precision and evaluate the entire tree.
The packed files omit only padding rows. Both reproduce all 64 response
costs of the corresponding full checkpoint to within 1e−11.

For each game we use 64 starts and priors from the [held-out
evaluation](p2-amortized.md), then repeat at identical positions and
priors with both players initially at rest as in training. All entries
measure the final network, one archived run per game. The earlier curves
in this document use five independent single-instance runs.

| Policy | Mean gap at rest | Mean gap with velocity perturbations |
| --- | ---: | ---: |
| [Hexner](../results/simultaneous/p1/hexner-network.json) | 2.990e−6 | 3.111e−6 |
| [Nominal landing](../results/simultaneous/p1/landing-network.json) | [0.25273, 0.26076] | [0.25267, 0.26069] |

For Hexner we subtract the analytical value. For landing we recompute
a numerical lower value $L$ using a feasible P2 strategy and an upper
value $H$ using a separate feasible P1 policy. The network's response
cost $B$ then gives the interval $[\max(0,B-H),B-L]$. These intervals
describe uncertainty about the game value. The fixed-start rational
certificate does not extend to the randomized test set.

~~~bash
python -m experiments.p1_networks hexner runs/network-replay
python -m experiments.p1_networks landing runs/network-replay
~~~

The final weights are included. With the original training archives,
append `--root "$ARCHIVE_PARENT/MPC_2p0s1/runs"` to evaluate the saved
intermediate checkpoints. The zero-based checkpoint index 1999 denotes
the final update. Each replay uses the same held-out inputs throughout.

## A finite-grid obstruction in nominal landing

For the same P1 policy let $B^\uparrow$ denote the cost against a best
response that observes the current action and $B$ the cost when P2
moves simultaneously. The nominal landing plant separates by player.
For fixed signal probabilities, P1's actions depend on its own past
controls and private randomness alone. This remains true after encoding.
We can therefore use the **same** realization $U$ against both opponents.

The [two rational matrices](../results/simultaneous/security/landing-timing.json)
provide deviations $E$ and $S$ under the respective observation rules.
Each acts on $(1,U)$, with the constant first and controls in time order.
Divide each entry by $10^{10}$. The verification checks the observation
masks and minimizes two quadratics exactly using positive rational pivots.

$$
4 B^\uparrow+B \geq \tfrac12 \sum_i \inf_U
[4J_i(U,E(U))+J_i(U,S(U))] > 0.2827.
$$

These deviations supply a lower bound for unrestricted best responses.
The coefficient 4 is a weight in the inequality. It does not enter
either game's cost or training procedure. With the independent
simultaneous upper bound $V<-0.52185$, any such P1 scoring at most
0.152 in primal play must have $B-V>0.1965$.

The verifier also demonstrates attainability with an independent
three-path tree of cost 0.15188528 before encoding. It uses rounded
joint masses from the archived opening and posterior split as a
feasibility witness only. The largest possible increment due to
encoding at separation 0.001 is 0.0000343575, even if every step
needs a shift. This follows by holding future controls fixed and
bounding the curvature by the running effort plus terminal tracking
curvature along a unit acceleration. All five final primal scores in
the figure are below 0.15192 before encoding. Further reducing those
scores cannot eliminate the simultaneous gap. The inequality is specific
to this grid, payoff and prior. For P1 policies reacting to past P2
controls the two realizations of $U$ could differ.

~~~bash
python -m experiments.landing_timing
python -m pytest -q tests/test_landing_timing.py tests/test_landing_certificate.py
~~~

The saved matrices suffice for the exact proof. To search for other
witnesses, call `experiments.landing_timing.construct()` and pass its
result to `verify`. The numerical search uses the existing causal matrix
fitter with two copies of P2. Only its outputs are rounded, and the
verification uses the original ten-move costs. Different numerical
libraries may produce different witnesses.

### Accuracy on the original training objective

The nominal ten-move landing tree has minimum primal cost between
0.15186889 and 0.15188528. The [verifier](../experiments/landing_primal_bound.py)
uses exact rational arithmetic. Its [test responses](../results/simultaneous/security/landing-primal-bound.json)
are legal **only when P2 observes the current P1 command**. They cannot
supply a lower bound on the simultaneous value or serve as a policy in
the lower dual game.

The first horizontal acceleration of P1 selects one of four response
matrices using thresholds 9, 10.5 and 10.8. Under primal observations
each row can use P1's commands up to and including that row's decision.
The matrices act on $(1,U)$ and all numerators have denominator $10^{12}$.
For each type and interval we substitute the response, check 29 positive
pivots, minimize out those 29 coordinates, and take the remaining
quadratic's infimum over the closed interval or half-line. Every realized
trajectory satisfies this inequality. Averaging the two typewise minima
bounds the optimal primal cost from below. The three-path example in
the preceding section supplies the upper endpoint.

The maximum final training cost among the five seeds is below 0.151916.
The remaining **primal** error is therefore below $5\times10^{-5}$ for
each seed before encoding. The larger gap in simultaneous play measures
a different objective. No claim of convergence of Adam is needed here.

~~~bash
python -m experiments.landing_primal_bound
python -m pytest -q tests/test_landing_primal_bound.py
~~~

To search for new test responses call the module's constructor and
pass the returned coefficients to its verifier. The generator uses the
same barrier search as the simultaneous certificates with a different
observation mask. The proof needs only the verified coefficients.

## Continuous responses

With P1 fixed, write the action on an edge as $u_a=K_a x+k_a$ including
the encoding offset. The evaluator propagates the dependence of the state
on past P2 actions to check that the encoder selects the same offsets
under every deviation. It rejects cases where this check fails. Given
the child quadratics, form the conditional sum of running and continuation
costs **before** maximizing over a shared control $v$. In homogeneous
coordinates $z=(x,1)$ the sum is

$$
\tfrac12 z^T Q z+v^T C z+\tfrac12 v^T H v.
$$

For $H\prec0$ the optimal response is $-H^{-1}Cz$. The parent matrix is
$Q-C^TH^{-1}C$. This response recursion has no minimization over P1.
We check the signs of both primal edge Hessian blocks and the response
curvature. The direct tests also replay all 1,024 paths and differentiate
the realized cost with respect to the 1,023 independent P2 decisions.

### Common quadratic terms

For the binary split used by the time-conditioned network, a branch $a$
occurs with probability $p_a$ and has posterior $(1-s)p+s e_a$. The control
difference between branches depends only on time and $s$, so the encoder
offset is constant at that depth. Augment the state by $p$. The next state
and both stage controls are affine in $(x,p,v,e_a)$. For a symmetric
matrix $M$ and $y_a=y+G e_a$,

$$
\sum_a p_a y_a^T M y_a
=(y+Gp)^T M(y+Gp)+p_1p_2 d^T G^T M G d,
\qquad d=e_2-e_1 .
$$

Both terms are quadratic in the augmented state and the shared control.
The maximization above therefore closes in one pass over the horizon.
This formula evaluates the learned feedback, including its reaction to
deviations and its encoding cost. Reoptimizing the two P1 controls with
a shared P2 move would evaluate a different problem.

## Reproduction

Use the locked CPU environment from the experiment branch. Each training
command runs in its own process. Recorded peak resident memory includes
the Python runtime. Training seconds exclude response checks. The stored
timings were collected with concurrent processes and are unsuitable for
speed comparisons.

~~~bash
out=runs/p1-reproduction
for seed in 0 1 2 3 4; do
  for game in hexner landing; do
    python -m experiments.p1_homing "$game" "$out/$game-$seed" --seed "$seed"
  done
  for game in navigation flight-bullet manipulation; do
    python -m experiments.p1_common "$game" "$seed" "$out/$game-$seed"
  done
done
python -m experiments.p1_report "$out" "$out/traces.json"
python -m tools.plot_p1_gaps "$out/traces.json" "$out/gaps.png"
python -m experiments.p1_homing landing "$out/landing-warm" --warm
python -m pytest -q tests/test_primal_response.py tests/test_hexner_accuracy.py
~~~

The [reference traces](../results/simultaneous/p1/traces.json) contain
the initial conditions, original costs, gradients, training budgets,
response values and resource measurements. The optional `--archive`
argument to `experiments.p1_common` compares the loss at every training
update and every final model tensor with a supplied original checkpoint.

## Private effort and terminal costs on the archived decision grids

The [additional response audit](../results/simultaneous/p1/held.json) uses
the original five- and ten-decision checkpoints. The two seconds of
CartPole and three seconds of the PyBullet approach are preserved.
The native games instead have 50 and 30 decisions. Results across grids
are not interchangeable.

The original transfer calculation optimized P1's physical controls
again after fixing the split law. To evaluate the frozen strategy, we
first solve a response to the original controls with the completed
branch labels available to P2. Then we play that causal response against
the actual encoded policy. For the flight approach the two plants
separate, so the encoder depends only on the path of P1 actions. We
independently solve the encoded response and verify agreement. For
CartPole, earlier P2 deviations can change the encoder. The feasible
response is a lower bound on the response supremum. For an upper bound
we give P2 the current branch and apply the quadratic encoding allowance
along the first action coordinate. We use a feasible common open-loop
P2 sequence for the lower bound on the simultaneous value.

| Game | Decisions | Mean upper bound on P1 gap |
| --- | ---: | ---: |
| CartPole | 5 | 0.001268 |
| CartPole | 10 | 0.00003476 |
| Flight approach | 5 | 0.08132 |
| Flight approach | 10 | 0.22923 |

Each row covers five policies on the same 100 test inputs. At ten
decisions, changing only the CartPole encoder distance from 0.001 to
0.000001 reduces the mean upper bound to 0.000001201. The allowance
scales quadratically with this distance. These are bounds in the
unconstrained model. In the flight approach all 1,000 trees contain
at least one command outside the simulator box under the evaluated
response. This count does not measure how often saturation occurs in play.

~~~bash
for seed in 0 1 2 3 4; do
  for task in cartpole flight-landing; do
    for k in 5 10; do
      python -m experiments.p1_private "$task" "$k" "$seed" "runs/p1-held/$task-$k-$seed.json"
    done
  done
  python -m experiments.p1_private cartpole 10 "$seed" "runs/p1-small/cartpole-10-$seed.json" --delta 1e-6
done
python -m experiments.p1_private_report runs runs/held.json
~~~

## Native decisions with private effort or terminal weights

![P1 strategy gap and primal optimization error on the full CartPole and flight approach grids.](assets/private-gaps.png)

The [checkpoint scores](../results/simultaneous/p1/private-native.json)
have columns for the iteration, unencoded primal cost, a lower level on
the primal minimum, and the feasible and upper simultaneous response
costs. The separate lower level for simultaneous play comes from a
feasible P2 policy acting before it sees the current command. All three
panels use the same initial state and uniform prior as the corresponding
reference pair. The gap for a single P1 is distinct from the gain of
one player in a fixed pair.

| Problem and training | Updates | Mean upper bound on P1 gap | Largest upper bound on primal error | Mean training time (s) | Peak process memory (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| CartPole, direct | 2,000 | 3.52e−9 | 2.39e−9 | 4.20 | 257 |
| Flight approach, direct | 5,000 | 0.01156 | 9.32e−6 | 41.26 | 269 |
| Flight approach, network | 2,000 | 0.01156 | 2.69e−5 | 28.11 | 285 |

These times are for the CPU runs with one Torch thread per seed.
Training time excludes scoring. Peak memory includes the Python process
and evaluations. Five seeds ran concurrently. The timings are provided
for reproduction planning. The optimizers use different batch sizes
and the hardware was shared.

[CartPole](ordered-effort.md) has 50 independent conditional log odds on the
continuing history. For the [amortized comparison](../results/simultaneous/p1/cartpole-network)
we augment the state direction with its pairwise products and retain
the original prior inputs. At 5,000 updates the mean simultaneous gap
upper bound across 64 evaluation contexts and five seeds was 1.70e−8.
Since these contexts helped diagnose saturation, we also score 128
additional paired inputs. On average the trained tree cost 2.28e−8
less than immediate revelation in the primal game and 5.91e−9 more
in simultaneous play. These are signed differences in expected cost.
A paired win fraction has no optimality interpretation.

The [flight approach](flight-tree.md) has 30 decisions, each of duration
0.1 s. On the original 100 held-out starts and priors the mean upper
bound for the network was 0.01165. These scores apply to the unbounded
LQ model. The [observation timing check](../experiments/flight_timing.py)
uses the fixed start and uniform prior only. There the encoded primal
cost of each of the ten fits is below −0.30255. Every such policy in
this class has a simultaneous gap exceeding 0.01124.

### Reproduction

~~~bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
out=runs/native
mkdir -p "$out"
for i in 0 1 2 3 4; do
  python -m experiments.cartpole_ordered "$i" "$out/cartpole" --direct
  python -m experiments.cartpole_ordered "$i" "$out/products" --quadratic --updates 5000
  python -m experiments.cartpole_response "$out/products" "$i" "$out/cartpole-network"
  python -m experiments.flight_native "$i" "$out/flight/direct-$i"
  python -m experiments.flight_native "$i" "$out/flight/net-$i" --network --updates 2000
done
python -m experiments.flight_bound
python -m experiments.flight_timing
python -m experiments.private_native "$out/cartpole" "$out/flight" "$out/curves.json"
python -m tools.plot_private_gaps "$out/curves.json" "$out/figure.pdf"
python -m pytest -q tests/test_ordered_effort.py tests/test_flight_tree.py
~~~

The rational verification only requires the stored matrices. To fit
new ones in a separate directory use the following commands.

~~~bash
python -m experiments.flight_bound --construct "$out/primal.npy"
python -m experiments.flight_timing --construct "$out/timing.npy"
~~~
