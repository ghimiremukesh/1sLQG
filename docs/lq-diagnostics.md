# Full-horizon LQ diagnostics

These tests solve a single finite-horizon game from its initial condition. The objective is expected cost to P1. Lower is better. The [diagnostic records](results/lq-diagnostics.json) use zero-based indices. Move numbers below count from one. The tests use unconstrained controls and ideal public branches. Encoding, actuator limits, nonlinear rollouts and security against deviations require separate checks.

## Information available to P2

The manuscript's auxiliary primal game lets P2 respond to the current branch. Simultaneous play gives P2 only the completed history. For the latter fixed-tree calculation, stack the two P1 commands and **one** P2 command per parent. The two dynamics matrices for this stacked input are $[B_1,0,B_2]$ and $[0,B_1,B_2]$. Weight their quadratics by the branch probabilities before solving the saddle system. The resulting P2 control is a best response for the specified continuation. Off-path security is a separate problem.

For Hexner the [analytical reference](hexner-reference.md) assigns a unit innovation in the posterior mean at move $j$ the coefficient $D_1(j)-D_2(j+1)$ under simultaneous play and $D_1(j)-D_2(j)$ under primal timing. At ten steps both solutions first reveal on move 6. At 12 and 14 steps the primal solutions reveal on moves 7 and 8, while the simultaneous solutions reveal on moves 6 and 7. Transferring the exact primal switches therefore costs 0.001427 and 0.002339 respectively on the balanced grids. This difference persists even with perfect primal optimization.

The released direct checkpoint has a ten-step primal gap of 0.0001990. With simultaneous responses the ideal branch gap is 0.00008806. Encoding adds 0.0000001711 to the [continuous-response audit](../experiments/exploitability.py). The separate archived amortized checkpoint has a primal gap of 0.00000829 at the default state. Across 64 fresh contexts the mean is 0.00000795 and the maximum is 0.00002853. Positions vary independently by up to 0.4, velocities stay zero and prior probabilities range from 0.05 to 0.95. The network receives the initial state and prior. Its output already has separate entries for each time and history.

## Uniform saddle conditions on the full grids

The [comparison certificate](../experiments/saddle_certificate.py) checks
every reachable primal edge of every signaling tree at once. We use the
typewise common off-diagonal entries and take diagonal minima and maxima
of the signed control cost and terminal matrices. For these games that
gives matrix lower and upper bounds. The verifier rejects varying
off-diagonal entries instead of ordering matrices entry by entry.

Given child bounds, form the two comparison Hessians. Test the lower
P1 block and the negative of the upper P2 block for positive definiteness.
Setting the affine terms to zero leaves the quadratic update unchanged.
The quadratic stage plus continuation payoff is ordered at each state and
pair of controls. Maximization, minimization and branch averaging preserve
the order. Two backward recursions therefore enclose the entire tree.

| Game | Moves | Lower bound for P1 curvature | Lower bound for negative P2 curvature | Upper bound for edge condition number |
| --- | ---: | ---: | ---: | ---: |
| Hexner | 10 | 0.005050 | 0.010050 | 12 |
| Nominal landing | 10 | 0.001860 | 0.001495 | 14 |
| Navigation | 25 | 0.012000 | 0.060000 | 15 |
| CartPole | 50 | 0.015468 | 0.396630 | 78 |
| TwoArmLift | 32 | 0.007784 | 0.022180 | 16 |
| Coupled flight | 30 | 0.018666 | 0.060857 | 10 |
| Flight landing | 30 | 0.018668 | 0.062067 | 17 |

All input doubles are interpreted as exact binary rationals. Each Schur
complement uses rational arithmetic. Rounding a symmetric matrix to the
nearest multiple of $10^{-15}$ changes its spectral norm by at most
$n\,10^{-15}/2$. Subtract this amount times the identity at the lower
endpoint and add it at the upper endpoint. Maximum absolute row sums bound
the spectral error. For the inverse bound, let $J$ have signs +1 on P1
and −1 on P2. The mixed terms of $w^\top JHw$ cancel, so the smaller
curvature bound times $\|w\|^2$ is at most $\|w\|\|Hw\|$. Condition
numbers are in the Euclidean norm. The verifier rounds reported margins
down and condition bounds up.

These checks concern the inner unconstrained solve. They do not verify
convergence of the outer optimizer or the correspondence to the simulator.
The [tests](../tests/test_saddle_certificate.py) additionally check the
matrix bounds on mixed subtrees and differentiate the complete Hexner
tree twice. With zero logits the primal cost and its gradient vanish.
Changing only the two rows at every history with five decisions left to
$(t,-t)$ and $(-t,t)$ gives cost $-(1980/5989)\tanh^2(t)$. A zero gradient
can therefore occur at a strictly suboptimal policy.

~~~bash
python -m experiments.saddle_certificate
python -m pytest -q tests/test_saddle_certificate.py
~~~

## Exact reduction for two types with common quadratic terms

Assume $Q,R,S$ are shared, the two types differ only in their terminal affine terms, and the local saddle blocks have strict signs. Use the complete-information Riccati solutions for both types. Their quadratic matrices are identical. The belief-dependent value is the prior average of these solutions plus $p_0 p_1 C_h$ for $h$ moves remaining. Let $H$ be the joint control Hessian, $f=B^T(r_1-r_0)$ the difference of continuation control gradients and

$$
d_h=\tfrac12 f^T H^{-1} f,\qquad
a_h=\tfrac12 f_u^T H_{uu}^{-1} f_u .
$$

Completing the square gives the cost of pooling relative to the average of the two complete-information values. Its coefficient is $C_{h-1}+d_h$. Under simultaneous play, write each P1 action as its branch average plus a zero-mean residual. P2 has only the common action, so the residual optimizes against $H_{uu}$ alone. The reduction in the stage cost is $a_h$ times the variance of the posterior probability. Under primal timing both controls can respond, giving $d_h$ instead.

Let $t_h$ be the fraction of the current Bernoulli variance explained by the signal. Bayes plausibility gives $0\le t_h\le1$. The split with probabilities $p_i$ and posteriors $(1-\sqrt{t_h})p+\sqrt{t_h}e_i$ attains every fraction. With $C_0=0$,

$$
C_h=(1-t_h)(C_{h-1}+d_h)+t_h b_h,\qquad
b_h=0\ \text{(primal)},\quad b_h=d_h-a_h\ \text{(simultaneous)}.
$$

This also proves optimality in the public-branch model by induction. The optimal continuation coefficient at the previous horizon works for every posterior, so no other distribution of posteriors can improve on the smaller endpoint. The exact conditional-variance bound is computed separately for evaluation. For independent logits at every history, the same decomposition sums $d_h$ times expected remaining variance and $b_h$ times expected variance released on that move. This retains every branch and avoids repeated matrix solves.

### Projected gradient on the variance fractions

Set every fraction to 0.5. Differentiate the mean of all subgame coefficients $C_1,\ldots,C_K$ and project $t-\operatorname{sign}(\nabla L)$ onto the unit box. The partial derivative at $h$ equals

$$
\frac{b_h-C_{h-1}-d_h}{K}
\left(1+\sum_{j=h+1}^K\prod_{i=h+1}^j(1-t_i)\right).
$$

The parenthesized factor is positive, including when a later decision fully reveals. Each update therefore minimizes the affine dependence on that coordinate for the previous iterate's continuation. The first coefficient becomes optimal after one update. If the first $h-1$ coefficients are optimal, the next update preserves them and makes the $h$th optimal. Ties leave the fraction unchanged. In exact arithmetic at most $K$ updates suffice. This argument applies to independent fractions, with no neural parameter sharing. It gives no global convergence guarantee for arbitrary neural policies or type-dependent curvature.

On eight Hexner grids with $T=1$, the maximum absolute value error was $2.78\times10^{-16}$. Both simultaneous control sequences for both goals agreed with the analytical controls within $4.45\times10^{-15}$. The projected solver took three passes including the stopping check. The reference enters only after fitting.

## Horizon and gradient checks

One cold dense primal loss and backward pass per fresh process on an M1 Pro, single Torch thread, double precision. Time includes random logits, softmax and backward. Peak memory includes the Python process. These individual timings establish feasibility at the measured horizons.

| Steps | Dense seconds | Peak MiB | Full independent logits, primal gap | Time network, worst primal gap |
| ---: | ---: | ---: | ---: | ---: |
| 10 | 0.097 | 274 | 5.72e-5 | 1.88e-6 |
| 12 | 0.093 | 302 | 6.67e-5 | 2.12e-6 |
| 14 | 0.347 | 448 | 1.32e-4 | 1.01e-6 |
| 16 | 1.249 | 981 | 2.68e-5 | 7.78e-7 |
| 18 | 5.331 | 2385 | 2.40e-5 | 4.47e-7 |
| 25 | | | | 3.23e-7 |
| 50 | | | | 5.23e-8 |
| 100 | | | | 2.59e-8 |

Independent logits use the all-branch variance computation, Adam at 0.1, seed 0 and 1,000 updates. The time network uses a one-hot remaining horizon, 64 SiLU units, Adam at 0.02, five seeds and 300 updates on the mean subgame coefficient. These are different parameterizations and budgets. The 100-step experiment uses the reduction. A dense binary tree still has $2^K-1$ internal histories.

The tests compare the original adjoint against autograd and check directional derivatives by central differences for both information patterns. At depth five they cover Hexner and all five task models. They independently compare reduced values, actions and gradients with expanded trees where applicable.

### Sampled continuation check

The archived on-path trainer uses normalized time but broadcasts one sampled continuation to sibling branches. For three steps, pool on moves one and three and use conditional probabilities $(q,1-q)$ and $(1-q,q)$ on move two. At $q=0.8$, fixing type and first branch while varying the second branch changes the first vertical action from −1.4324 to +1.4324. The dense recursion gives zero. Enumerating all 16 type and path pairs, including derivatives of the path probabilities, gives the following results.

| Computation | Expected primal cost | Derivative with respect to q |
| --- | ---: | ---: |
| Dense | −0.110388 | −0.735918 |
| Archived sampled continuation | −0.059108 | −0.394056 |

The discrepancy survives exact averaging. A valid rollout may follow one realized path once the conditional continuation values are available. A sampled future cannot stand in for those values when computing earlier actions.

## Other LQ models

| Model | Horizon | Primal reveal move | Simultaneous reveal move | Largest saved primal gap, five seeds |
| --- | ---: | ---: | ---: | ---: |
| Navigation | 25 | 23 | 23 | 2.75e-6 |
| Coupled flight | 30 | 18 | 19 | 1.07e-6 |
| TwoArmLift | 32 | 1 | 1 | 1.08e-8 |

Gaps use equal priors. Scoring the existing splits with the simultaneous inner solve gives a coupled flight gap up to 0.000142. Refitting under that timing brings it below 0.000000642 in all five seeds. Three of five fresh simultaneous navigation network fits retained gaps around 0.0044 after 300 updates. The projected update attains the scalar bound for all three tasks under both information patterns. The existing navigation splits already have simultaneous gaps below 0.00000363. These comparisons recompute the inner controls for each timing.

### Type-dependent quadratic terms

At validation scenario 900001, optimize a restricted binary tree directly with no network. One type may separate on each move. The other continues. The eligible type alternates, and both choices of starting type are run. After separation the full remaining complete-information game is solved. All stages enter the objective. This restriction makes the long diagnostic tractable and allows immediate revelation or pooling as limits. The independent lower bound fixes a common open-loop P2 sequence and recomputes P1's optimal response to that sequence by backward LQR for each type.

| Model | Steps | Lower bound | Immediate | Pooled | Two direct primal fits after 300 updates |
| --- | ---: | ---: | ---: | ---: | ---: |
| CartPole | 50 | 0.002394915 | 0.002397304 | 0.002475725 | 0.002397343, 0.002397326 |
| Landing | 30 | −0.876082 | −0.108002 | −0.059508 | −0.300075, −0.301884 |

The CartPole bound limits the possible improvement over immediate revelation to $2.39\times10^{-6}$ at this state. Landing has a substantial remaining interval. Neither check establishes the unrestricted optimum.

## Reproduction

Run from the repository root with the pinned Python environment. These commands use repository files only.

~~~bash
python -m experiments.lq_audit
for k in 10 12 14 16 18; do python -m experiments.lq_audit --benchmark "$k"; done
python -m experiments.lq_fit --full
python -m experiments.lq_fit
python -m experiments.lq_projection
python -m experiments.lq_private
OMP_NUM_THREADS=1 python -m pytest tests/test_lq_timing.py -q
~~~

The remaining checks require the local archive and the five saved full-duration fits per task. The diagnostic records include their hashes. Set ARCHIVE_PARENT to the directory containing MPC_2p0s1.

~~~bash
python -m experiments.lq_audit --amortized "$ARCHIVE_PARENT/MPC_2p0s1/runs/hexner_amortized/latest.pt"
TORCH_COMPILE_DISABLE=1 PYTHONPATH="$PWD:$ARCHIVE_PARENT" python -m experiments.lq_replay
python -m experiments.lq_fit --saved runs/full-nav
~~~
