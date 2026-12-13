# Computing a P2 policy from observed controls

This experimental solver takes a two-type simultaneous LQ game, an initial state and a prior. A single fit returns a P2 policy for every completed P1 control history from that start. It also returns an open-loop P1 plan for each type and two independent best-response values. It works directly on the unconstrained finite game. The signaling network, simulator action limits and branch encoder play no role in this calculation.

## Reproduction

Run from the experiment branch with the project environment active.

~~~bash
python -m experiments.fit_security --game hexner --steps 10 --save runs/security/hexner.npz
python -m experiments.fit_security --game hexner --steps 12 --prior 0.7
python -m experiments.fit_security --game coupled
python -m experiments.fit_security --game navigation
python -m experiments.fit_security --game flight-bullet
python -m experiments.fit_security --game landing
python -m experiments.fit_security --game flight-landing
python -m pytest -q tests/test_history_policy.py
~~~

The optional save path must be new. The following example plays P2 against either type or an arbitrary sequence supplied by a user. For an interactive game, append the observed P1 move only after both players have acted. The history contains physical controls, with one row per completed move.

~~~python
import numpy as np
from oslqg_bench.lq.security import HistoryPolicy

with np.load("runs/security/hexner.npz", allow_pickle=False) as saved:
    p2 = HistoryPolicy(saved["offset"], saved["gain"])
    path = saved["paths"][0]

opening = p2.action([])
second = p2.action(path[:1])
after_deviation = p2.action([[0.4, -0.2]])
~~~

Only P2 has a response rule for arbitrary histories here. P1 commits to the path corresponding to its type. Changing the initial condition, prior or game requires a new solve.

## Lower and upper values

Stack the controls into $U,V$ and eliminate the linear dynamics. For each type $i$ the resulting payoff is quadratic in $(U,V)$. We require strict convexity in $U$ and strict concavity in $V$ over the entire horizon. A local saddle test at a single stage does not imply these conditions.

We optimize over $V=d+LU$, with $L_{ts}=0$ for $s\ge t$. Such a policy has one action at each public history. The typewise guarantee and lower value are

$$
\sigma_i=\min_U J_i(U,d+LU),\qquad L_{\rm sec}=\sum_i p_i\sigma_i.
$$

A feedback deviation by P1 generates a realized sequence $U$, and each sequence can be played open loop. Consequently the quadratic minimization covers arbitrary P1 deviations. For each fixed $U$, concavity in $V$ gives concavity in $(d,L)$. Taking the infimum over $U$ preserves concavity. At a unique minimizing sequence $U_i$, writing $g_i=\nabla_V J_i(U_i,d+LU_i)$, the derivatives with respect to $d$ and $L$ are $g_i$ and $g_iU_i^\top$ restricted to the allowed entries. We average by the prior and use limited-memory BFGS with backtracking. A decreasing log determinant barrier keeps the substituted control Hessians positive definite. The reported lower value excludes the barrier.

For common quadratic terms we center the controls at the mean-type saddle $(\bar U,\bar V)$. Holding $L$ fixed, the intercept $d=\bar V-L\bar U$ makes the average minimizing response equal to $\bar U$ by linearity of the first-order conditions. The average intercept gradient then vanishes. For type-dependent quadratic terms we fit the intercept as well.

We infer a common prefix from the two minimizing responses. Up to the first componentwise difference larger than $10^{-5}$ in maximum norm, we tie the P1 actions exactly. We solve the joint quadratic saddle system with this common prefix and one additional shared move for P2. This produces a feasible P1 candidate. To compute its upper value $B$, we rebuild P2's decision variables from **exact** equality of the resulting completed prefixes and maximize the expected payoff. A difference as small as $10^{-12}$ is observable. Changing the recovery tolerance can affect the candidate and $B$. It cannot change the P2 lower value.

The interval $[L_{\rm sec},B]$ brackets the game value in exact arithmetic. The width is the sum of both unilateral gains. The printed gap is a floating-point difference and may be slightly negative from roundoff. Check its magnitude and the realized payoff independently of the optimizer stopping message. The solver does not establish that an optimal affine policy exists for every game.

When the gap closes, $\sigma$ supports the simultaneous value as a function of the prior. Adding the same constant to all dual coordinates leaves their differences unchanged. With a nonzero gap the support inequality has slack at most $B-L_{\rm sec}$ at the fitted prior.

## Scope of the checks

The tests compare the computed trajectories against the analytical simultaneous Hexner solution on three grids and the typewise guarantees against the exact coupled example. They also replay off-path controls through the original dynamics. The default navigation and coupled-flight models use a zero initial state and uniform prior. The landing game uses the nominal three-dimensional start. The fixed-altitude approach uses the recorded initial state in the private-curvature diagnostics. These are LQ model checks, separate from the held-out simulator experiments.

For the default Hexner, coupled, navigation and coupled-flight cases the absolute gap was below $10^{-8}$ in double precision. The nominal landing and fixed-altitude approach cases retained gaps of approximately 0.70 and 0.34. Neither is solved by this fit. The full CartPole and TwoArmLift models fail the P2 sequence concavity requirement. The solver rejects them before fitting. This does not rule out a deterministic security policy outside this class.
