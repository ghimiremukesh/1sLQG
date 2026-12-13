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

## Full-horizon feedback results

The [feedback experiment](../experiments/feedback_security.py) revisits the four unresolved cases above. It keeps the physical dynamics, simultaneous timing, initial states and priors fixed. The [policies and results](../results/simultaneous/security) use unconstrained controls at one initial state per game. The two flight models have different dynamics, horizons and private terminal costs.

| Game | Moves | P2 lower bound | P1 upper bound | Absolute gap |
| --- | ---: | ---: | ---: | ---: |
| Nominal landing | 10 | −0.52349697 | −0.39873090 | 0.12477 |
| Landing approach | 30 | −0.44583195 | −0.44583195 | 5.01e−10 or less |
| CartPole | 50 | 0.00239667 | 0.00239667 | 1.06e−13 or less |
| TwoArmLift | 32 | 0.01440650 | 0.01440650 | 2e−16 or less |

To replay all four strategies, run the following from the experiment branch.

~~~bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
for game in landing flight-landing cartpole manipulation; do
  python -m experiments.feedback_security "$game" --load "results/simultaneous/security/$game.npz"
done
python -m pytest -q tests/test_causal.py
~~~

To refit a game use, for example, `python -m experiments.feedback_security flight-landing --save runs/security/approach.npz` with a fresh path. Last digits and optimization trajectories may depend on the linear algebra library. The gap for the evaluated policy pair is the relevant comparison.

### Causal coordinates

For CartPole and TwoArmLift we write $U=W+DV$. The strictly lower triangular block matrix $D$ maps a perturbation of P2's controls to P1's response under the complete-information Riccati gain. We use the higher effort type in CartPole. Both players can reconstruct past $W$ and a fixed plan $W$ remains executable. The [implementation](../oslqg_bench/lq/causal.py) verifies negative definiteness in $V$ at fixed $W$ for each type. The largest eigenvalue changes from 70,258 to −0.390 in CartPole and from 0.530 to −0.0198 in TwoArmLift. We set $D=0$ for both landing models.

Given a fitted $V=d+LW$, the physical P2 policy solves $(I+LD)V=d+LU$. The saved physical coefficients can be used directly, with an empty history at the first move.

~~~python
import numpy as np
from oslqg_bench.lq.security import HistoryPolicy

with np.load("results/simultaneous/security/cartpole.npz", allow_pickle=False) as data:
    p2 = HistoryPolicy(data["physical_offset"], data["physical_gain"])
    # P1 draws a plan conditional on its own type, here type 0.
    indices = np.flatnonzero(data["types"] == 0)
    mass = data["mass"][indices]
    j = np.random.default_rng(42).choice(indices, p=mass / mass.sum())
    plan = data["plans"][j]
    D = data["D"].reshape(len(plan), plan.shape[1], len(plan), -1)

opening = p2.action([])
# At move t, P1 adds the response to the actual completed P2 controls.
second_p1 = plan[1] + D[1, :, 0] @ opening
second_p2 = p2.action(plan[:1])
~~~

### Numerical verification

For the two landing models and CartPole we differentiate the one-action security objective twice and use damped Newton steps. The log determinant weight decreases from 0.01 to 1e−9. We keep the final iterate inside the positive definite region and recompute its unregularized value. The approach restricts fitted feedback to the two horizontal axes and trains all intercepts. TwoArmLift uses the limited-memory fit in the transformed game. No P1 reference paths enter P2 training.

For landing, P1 separately optimizes type-dependent distributions over the move at which to depart from a common control sequence. We eliminate the private continuation controls and optimize the probabilities jointly from eight initializations. At evaluation, we remove probabilities below 1e−5, renormalize each type and maximize over P2 controls grouped by exact observed prefixes. P2 never receives the departure time or private type. We take the smallest verified upper bound. For CartPole and TwoArmLift we recover a plan per type from the best responses as described above.

We solve for continuous P1 deviations in both coordinate systems, replay the physical dynamics and check the realized cost against both bounds. CartPole also rebuilds the two response quadratics at 40 decimal digits using mpmath. The unstable open-loop dynamics lead to cancellation in ordinary double precision.

For nominal landing, a separate calculation bounds the best possible security of any affine P2. Let $F_i$ be the Hessian in $U$ against the saved policy, and $U_i^*$ the minimizing sequence. Replace each minimum by an expectation with mean $U_i^*$ and covariance $2\mu F_i^{-1}$ for $\mu=10^{-9}$. For any alternative affine P2 the expectation upper bounds its minimum. The expected payoff is a concave quadratic in the free P2 coefficients, so we can maximize it with one linear solve. Its value is −0.5234969386, less than 5e−8 above the fit.

### Nonlinear feedback in nominal landing

The [switching policy](../experiments/landing_certificate.py) chooses a common opening action. From the second move onward it applies one of two affine laws to the completed history, according to whether P1's first horizontal acceleration exceeded 9. The threshold was selected empirically. It has no access to the site or the opponent's current move.

At the nominal start and uniform prior the policy guarantees −0.5225761030. Every single globally affine law of the completed P1 controls has security at most −0.5234969. The improvement exceeds 0.00092 even if the affine law uses all past controls. With the same P1 strategy as in the table, the gap falls to 0.1238452. The switching policy remains deterministic. Its optimality is open, and these bounds apply only to the unconstrained ten-move game.

Run the first command to verify the [saved coefficients](../results/simultaneous/security/landing-switch.json) without fitting. The second refits the policy and generates a fresh certificate using the saved affine fit to construct four P1 sequences. It requires an unused output path. Use the single-thread settings above.

~~~bash
python -m experiments.landing_certificate
python -m experiments.fit_landing_switch runs/landing-refit.json
python -m pytest -q tests/test_landing_certificate.py
~~~

The fit uses a log barrier with a multiplier for each type and half-space. Altitude separates and remains at its saddle during fitting. For verification we include all three axes and treat the integers in the file as numerators with denominator 1,000,000,000. For each type and piece we minimize over 29 controls at fixed first horizontal acceleration and then minimize the scalar quadratic over its half-line. We include the limiting cost at the open endpoint.

To bound the affine class from above, P1 draws one of two sequences per type with equal probability. The four rows of `coords` supply coordinates $a,b$. The first seven controls use $[1,a]$ times `early`, the eighth uses $[1,a,b]$ times `late`, and `tails` gives the last two controls. A causal affine law must give a common first move and can depend affinely only on $a$ for moves 1 through 7 (zero-based), then on both coordinates at move 8. We allow a distinct last response to every path. Maximizing the expected cost over these responses gives an upper bound. Both calculations use exact rational elimination before converting the displayed results to decimals.

~~~python
from experiments.landing_certificate import SwitchingPolicy

p2 = SwitchingPolicy()
opening = p2.action([])
second_move = p2.action([[9.0, 0.0, 0.0]])
~~~

### Partial disclosure in nominal landing

The [saved pair](../results/simultaneous/security/landing-pair.json) gives P1 two possible first signals at each site. At the first site it sends signal A with probability 0.19584, and at the second with probability 0.96868. P1 samples one plan at the start. The two sites follow the same controls given signal A up to move 7, or given signal B up to move 8, excluding that move and counting from zero. We selected this structure in a preliminary search. P2 observes completed controls only. At move zero all 15 affine laws agree. Thereafter the first horizontal acceleration selects the interval, and the corresponding law uses the full completed history. Equality goes to the interval on the left.

~~~python
import numpy as np
from experiments.landing_pair import LandingPair

pair = LandingPair()
u = pair.sample(0, np.random.default_rng(42))
opening = pair.action([])
next_move = pair.action(u[:1])
~~~

The [paired experiment](../experiments/paired_updates.py) profiles the quadratic saddle cost for each signal distribution, then updates the two conditional probabilities by damped Newton steps. We fixed the 14 thresholds after exploratory fits. The P2 barrier weight decreases from 0.1 to 1e−11. Neither optimizer receives the opponent's final strategy. To refit and independently verify, use the single-thread settings above.

~~~bash
python -m experiments.paired_updates --output runs/paired
python -m experiments.landing_pair --certificate runs/paired/landing-pair.json
python -m experiments.landing_pair
~~~

The [exact verifier](../experiments/landing_pair.py) divides each saved integer by 1,000,000,000,000. To compute the P2 best response it assigns one control per distinct history across the four P1 paths. To compute the P1 best response it eliminates 29 controls on every interval for each site. It checks the endpoints and any interior minimum of the remaining quadratic. The bounds are −0.521854530174 and −0.521854520963 to twelve decimal places. The sum of the unilateral gains is below 1e−8, so exploitability is below 5e−9. This result is for the unconstrained ten-move LQ game at the nominal start and uniform prior.
