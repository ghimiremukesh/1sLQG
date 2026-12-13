# Security policies across states and priors

The [models and all held-out costs](../results/simultaneous/amortized) are for simultaneous, unconstrained LQ games. Both policies receive the new starting state and prior. Only P1 receives the private type. They run to the last move with no online optimization. Acceleration or force clipping and simulator dynamics can change the guarantees.

## Frozen strategies

~~~python
import numpy as np
from oslqg_bench.lq.amortized_security import CommonPolicy
from oslqg_bench.lq.effort_security import EffortPolicy

network = CommonPolicy.load("results/simultaneous/amortized/navigation.npz")
pair = network(np.zeros(8), [0.25, 0.75])
p1, p2 = pair.p1(0), pair.p2
u, v = [], []
for k in range(25):
    first, second = p1.action(v), p2.action(u)
    u.append(first)
    v.append(second)
~~~

For CartPole and the scalar coupled game use `EffortPolicy.load`. The gain arrays use physical controls. At a human deviation, append the control actually applied. P2 sees only past P1 commands. The P1 plan can also react to past P2 moves in CartPole and manipulation.

## Learning and evaluation

The four games with common payoff Hessians share the [same context model](../oslqg_bench/lq/amortized_security.py). A linear layer learns the mean saddle as a function of state and prior. We fit it by least squares on the stationarity right-hand sides. For a centered affine P2, the only gain-dependent term in security is proportional to the product of the two prior probabilities. This reduces the gain optimization over the training distribution to a single interior prior. See Appendix F.9 for the derivation. The stopping message from the line search does not certify a policy. We recompute both best responses for every held-out pair.

The [scalar model](../oslqg_bench/lq/effort_security.py) fits two trajectories with a common opening P2 move. Its features are the prior times the augmented initial state, divided by the prior-weighted curvature of that move. In coordinates where a common lower bound on the payoff Hessians has signs (+I,−I), we extend the pair by a strictly causal contraction. At row t, let P be the identity minus the sum of previous row outer products and a the input difference restricted to the completed prefix. Select the direction Pa and clip the desired output difference to a fraction of the available length sqrt(a'Pa). The cap is selected from six values using only training security. The final gains are transformed back to physical controls. We re-evaluate CartPole at 40 decimal digits to check cancellation.

Every fit uses 128 contexts (seed 2026121301). The test seed 2026121302 gives 64 fresh states and priors per game. The first probability is uniform between 0.05 and 0.95. We independently perturb each position about the default start by up to 0.4 in Hexner, 1 in navigation and 0.15 in coupled flight. Flight starts are centered at (−0.32, −0.55, 0.75) and (0.32, −0.55, 0.75). Velocity perturbations have one tenth the width. The scalar state varies by up to 0.5 around 0.3. CartPole and manipulation vary by up to 0.05 and 0.02 per coordinate around zero.

The records store both best-response costs B and L, the realized cost J, both gains and (B−L)/2. We retain signed roundoff and summarize absolute values. The largest absolute exploitability was below 1e−12 for the four shared-Hessian pairs and the coupled scalar game. CartPole had mean 2.99e−9 and maximum 7.36e−8. With the archived Hexner neural P1 and the new P2, the corresponding values were 1.56e−6 and 7.24e−6. This separate comparison sums all 1,024 leaves after action encoding.

## Reproduction

~~~bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
for game in hexner navigation flight-bullet manipulation; do
  python -m experiments.amortized_security "$game" results/simultaneous/amortized --load
done
for game in coupled cartpole; do
  python -m experiments.effort_security "$game" results/simultaneous/amortized --load --workers 4
done
python -m experiments.two_atom
python -m pytest -q tests/test_amortized_security.py tests/test_atomic.py
~~~

To refit, replace the directory with a new path and omit `--load`. The shipped Hexner network contains only reachable nodes. To regenerate that file from the original checkpoint, run `python -m experiments.export_hexner_p1 "$ARCHIVE_PARENT/MPC_2p0s1/runs/hexner_amortized/latest.pt" runs/hexner-p1.npz`. The exporter checks the source against the original audit hash.

## Randomized P2

[The dual mixture solver](../oslqg_bench/lq/atomic.py) accepts one typewise guarantee vector per candidate action. It solves a linear program at the observed history and returns at most I positive probabilities, their action indices and child duals. Its optimality concerns the supplied menu. An independent argument is needed to cover the continuous action space.

The [four-move example](../experiments/two_atom.py) in Appendix F.8 uses a history-dependent distribution at move 1. P2 attains −1/2. Any deterministic policy guarantees at most −211/400. The independent bound permits all real actions. The example has strict complete-information saddles, but a pooled continuation violates strict edge concavity. The [earlier dual tree](p2-tree.md) restricts each node's mixing probabilities to be constant across P1 histories.

## Landing with private terminal weights

The frozen [landing model](../oslqg_bench/lq/landing_context.py) returns types, joint masses, plans, a P2 history policy and its estimated security. Given a type i, sample its plan with probability mass / prior[i]. P2 has no access to this draw. The code uses separability between the two players' terminal costs. It fits two opening posteriors at the uniform prior across 128 states and evaluates both common prefixes by precomputed generalized eigenvectors. P2 selects the largest predicted security among fixed gains. The gains are fitted at the priors in [the experiment](../experiments/landing_context.py), keeping the best accepted iterate and shrinking it by a factor 0.999999 for numerical conditioning. The six nominal fits at priors 0.05 through 0.10 reached the Newton iteration limit. Independent full-sequence responses evaluate the returned pair even when the optimizer stops early.

The initial test seed was used in development. We use 2026121303 for the fresh 64-context evaluations of each landing game. Nominal landing perturbs each position coordinate by up to 0.1, the approach by 0.05, and velocities by one tenth of those amounts. Estimates for the affine strategy across inputs have larger gaps than the separate piecewise solution at one nominal input.

~~~bash
for game in landing flight-landing; do
  python -m experiments.landing_context "$game" results/simultaneous/amortized --load
done
~~~

Use an empty destination and omit `--load` to refit. See also the [two-role navigation preview](../game/README.md).
