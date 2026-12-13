# Evaluating a frozen informed strategy

P1 minimizes the cost. At each checkpoint we compute the largest cost
$B$ attainable by P2 against the **same** P1 probabilities and controls.
A P2 decision can depend on every completed move. It cannot depend on
the branch that P1 is about to draw. The P1 strategy gap is $B-V$ for
simultaneous value $V$. A lower security level $L$ gives the upper
bound $B-L$. No P2 training update enters these curves.

![Simultaneous P1 strategy gap in Hexner and upper bounds in four other LQ models. The nominal landing bound levels off above 0.23.](assets/p1-gaps.png)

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

For the other games we train the time-conditioned network for 300 Adam
updates at 0.02 and score every iterate. The three numerical lower bounds
come from minimizing over each type's complete continuous control sequence
against a previously saved feasible P2 policy. No optimality assumption
about that policy is needed. We repeat the final comparison at 64 new
starts and priors per game. The mean bounds across the 320 seed–context
pairs are 2.77e−6 for navigation, 1.06e−4 for coupled flight and 1.71e−8 for
TwoArmLift. Each seed uses the same 64 contexts.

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
