# Native TwoArmLift iLQR diagnostic

This is a fixed-law check on training scenario 940001, seed 2, before the first optimizer update. The original 33 leaves use 560 shared-prefix edges and 32 decisions. The ordered inner problem has two four-component commands per edge. Both are bounded by one. No simulator, reward, time grid, grasp reset or terminal loss was replaced.

The plant adapter differentiates a complete native 20 Hz call. Its local coordinates include MuJoCo configuration tangents, velocities, acceleration warm starts, both previous handle offsets and the six terminal pose coordinates. We preserve the operational space controllers, recompute the handle offsets on each rollout and use the achieved-position mode. The yaw partials follow from the [offset map](native-panels.md). The local Jacobians describe the physical model inside the optimizer. No new state observations are passed to an executing opponent.

Run these commands from the experiment checkout with robosuite installed. The first three sweeps are independent perturbation scales used to validate the initial local model. The reference is a saved full-suffix central-difference Jacobian for zero commands on this same reset. Keep the outputs in the diagnostic directory.

~~~sh
mkdir -p runs/ilqr
cp results/diagnostics/lift-root-reference.npz runs/ilqr/root-reference.npz
for e in 1e-7 1e-9 1e-10
do
    python -m experiments.lift_ilqr "$e"
done
python -m experiments.lift_trial_ilqr
python -m experiments.lift_ilqr_screen
python -m experiments.lift_ilqr_refine 0.0625
python -m experiments.lift_ilqr_audit
~~~

The perturbation sizes are 1e−10 for position tangents, 1e−9 for velocities, 1e−5 for warm starts and 1e−7 for controls. They were chosen using the initial derivative check and are specific to this reset. The search uses the effort diagonal for regularization. A damping coefficient of 2 gave a peak feedforward increment below 0.5. We tried fractions 1, 1/4 and 1/16 in the native feedback rollout. Each resulting command sequence was held fixed for an independent stationarity check. The two probe directions are the initial reach-normalized player gradients divided by their effort coefficients and rescaled to unit maximum component. We re-linearized the 1/16 proposal because both projections decreased and were consistent at two perturbation sizes. A decrease in two projections is only a screening criterion.

## Trial outcome

The mixed-scale local Jacobian product agreed with the independent
terminal Jacobian within 2.97e−6 in maximum absolute error at zero.
A complete new local linearization of the 560 edges at the trial
commands took 207 seconds on four workers in this run. The [audit
record](../results/diagnostics/lift-ilqr.json) contains the trial
metrics and directional checks.

| Projected stationarity residual | Zero commands | 1/16 trial |
| --- | ---: | ---: |
| Reach and effort weighted norm | 0.126112 | 0.043188 |
| Maximum component | 1.000000 | 1.000611 |

Each component uses the difference between the command and its
projection after a signed conditional gradient step divided by the
effort curvature. Although the weighted norm decreased by 65.8%, the
maximum increased slightly. The step therefore fails the maximum
residual acceptance criterion. The positive local iLQR pivots certify
only the quadratic approximation.

Run `python -m experiments.lift_ilqr_coordinate` after the audit.
The worst entry is P1's vertical command on move 11 of leaf index 8.
That edge has a single descendant leaf with reach 0.0295982. The
predicted conditional cost derivative is −0.0148351. At perturbation
2e−8 the two one-sided native derivatives are −0.0148068 and
−0.0148651. This is a feasible local decrease in the ordered training
problem. A test of a single proposal cannot establish whether a
different step or initialization will converge. The trial provides
neither a trained policy nor a simultaneous exploitability estimate.

Before projection, dividing each conditional gradient by its own effort
curvature gives 23 of 4,480 components above one in absolute value at
zero and four at the trial. The largest absolute ratio grows from 1.5600
to 1.9780. Projection compresses these extremes. The concentration of the
remaining error explains how the weighted norm can fall while the worst
component deteriorates. These ratios are diagnostics of the step only.

## Why the local search needs a curvature check

At the same interior P1 coordinate (path 8, move 11), hold every
other command fixed. Propagate the command column through the remaining
state Jacobians to obtain the terminal pose tangent J. The quadratic
model gives effort curvature plus JᵀQJ, or 0.0108091. This is the
open-loop coordinate curvature before feedback elimination. For the
same conditional cost, subtracting the left slope from the right and
dividing by the perturbation gives the following native second differences.

| Perturbation | Second difference |
| --- | ---: |
| 1e−6 | 2874.89 |
| 1e−7 | 2891.50 |
| 2e−8 | 2917.39 |

The simulator slopes agree closely with the first derivative at small
steps, yet the quadratic model misses a large change in slope. The
linearized dynamics omit second derivatives of the terminal pose map.
Contacts and numerical precision can also affect second differences.
This single-coordinate test motivates a curvature-aware step with
native replay. It establishes neither smoothness nor saddle curvature
for the full game. The other three absolute gradient ratios above one
are also P1 entries on paths 8 and 9 at moves 11 and 12, respectively
(path indices start at zero). P2's maximum absolute ratio is 0.23859.
Both players still require a full stationarity check.

## Native coordinate proposals and two-player verification

After the 1/16 trial, use the same machine for all commands below.
Coordinate proposals search for a sign change in a centered difference
on the two affected paths. A sign change can occur at a jump. We keep
a proposal for further optimization only if native replay and a fresh
adjoint of the whole tree support it.

~~~sh
python -m experiments.lift_curvature
python -m experiments.lift_correct
python -m experiments.lift_dense corrected.npz
python -m experiments.lift_witness corrected.npz
python -m experiments.lift_iterate --start corrected.npz --workers 5
python -m experiments.lift_branch --start corrected.npz --workers 3 --steps 4
~~~

The [local diagnostics](../results/diagnostics/lift-curvature) contain
centered slopes and second differences at 1e−6, 1e−7 and 2e−8. The
eight rows at each scale follow P1 then P2 command order. At 1e−7 the
target P1 slope on path 8 fell from −0.014835 to about 1e−9. Path 9
retained a slope of 0.001126 after the sign-change search. On path 8
the P2 vertical second difference was positive at both 1e−6 and 1e−7
(58.8 and 59.6). Thus even the apparent P1 coordinate root needs a
separate P2 curvature check.

Recomputing the changed suffixes gave a weighted norm of 0.030248
and maximum residuals of 0.452632 for P1 and 0.238588 for P2. Both
largest entries are on path 14 at move 23. Direct replay of the full
conditional cost confirmed feasible improvements for both players.
Each probe in witness.json records command change, one-sided slope and
conditional improvement in the ordered problem. These improvements
are lower bounds for a single deviation on this tree. They cannot
be interpreted as simultaneous policy exploitability.

The dense check independently propagates each path's terminal Jacobian,
sums derivatives over the shared prefixes and verifies the backward
pass. On CUDA it forms a double precision 4480 by 4480 Gauss–Newton
matrix and checks both players' signed diagonal blocks after scaling
by reach and effort. This checks the quadratic approximation only.
MuJoCo and robosuite remain on CPU. Native trajectories and derivatives
can differ across platforms, so checkpoints are kept separate.

The full-tree search replays each proposal and checks both residuals.
The branch search freezes shared commands and proposes iLQR updates on
the disjoint suffixes. Each batch evaluates combinations of suffixes
by summing their contributions before projecting the shared gradients.
It checks the selected combination against a full backward pass.
This search is a warm start. It cannot resolve a residual on the
shared controls by directly updating them.

## Extended native search on the fixed tree

The [saved controls and adjoint](../results/diagnostics/lift-curvature/extended.npz)
are a rejected inner solution. To check the [two remaining deviations](../results/diagnostics/lift-curvature/extended.json)
directly, use robosuite 1.5.2, MuJoCo 3.3.7 and NumPy 1.26.4 on the
original Apple silicon platform. The replay checks all 560 pose outputs
before perturbing the largest projected component of each player.
The archive contains the original conditional gradient estimates.
Only the perturbed costs are recomputed in this short check.

~~~sh
python -m experiments.lift_witness --replay results/diagnostics/lift-curvature/extended.npz
~~~

Starting from the corrected local trial, six joint searches picked one
command component per player at the edge with largest residual. Each
search ranked 32 Sobol proposals using two centered slopes at 1e−7,
rechecked at 2e−8, and tried up to three full suffix relinearizations.
The search accepted only a decrease in both the maximum and the weighted
norm. In a separate batch the branch selector required a decrease in the
weighted norm with no increase in the maximum. Its proposals can be
combined only when the shared controls, states and Jacobians agree.

To reconstruct the search, first generate corrected.npz as above.
The local branch searches used CPU selection. The first merge used
the second branch iteration and the second merge used the third.
The four-move update below freezes the first 28 moves during one
optimization step. All objectives, dynamics and checks retain 32 moves.

~~~sh
python -m experiments.lift_pair_step --steps 6
python -m experiments.lift_branch --workers 3 --steps 2
python -m experiments.lift_merge pair.npz branch.npz
cp runs/ilqr/merged.npz runs/ilqr/pre-tail.npz
python -m experiments.lift_branch --workers 2 --start pre-tail.npz --tail 4 --steps 3
python -m experiments.lift_branch --workers 3 --steps 3
python -m experiments.lift_merge pair.npz branch.npz pre-tail.npz tail-4.npz
python -m experiments.lift_pair_step --start merged.npz --output shared.npz --steps 8
python -m experiments.lift_dense shared.npz
python -m experiments.lift_witness shared.npz
~~~

| Local candidate | Weighted norm | Maximum |
| --- | ---: | ---: |
| Zero controls | 0.126112 | 1.000000 |
| Original 1/16 proposal | 0.043188 | 1.000611 |
| Two coordinate changes | 0.030248 | 0.452632 |
| Six joint updates | 0.027123 | 0.164565 |
| Combined suffixes | 0.024722 | 0.164255 |
| Shared move 29 update | 0.023916 | 0.154988 |

One shared command was changed for all four descendant paths 29–32.
The next three proposals failed the joint acceptance test. The signed
Gauss–Newton margins at the resulting point were 1.0000 and 0.9944.
Even with those positive margins, direct native replay on path 4
showed that P1 can lower cost at move 29. P2 can raise cost at move 32
on a different path. Both one-sided slopes agreed with the respective
adjoints within 0.1% at 2e−8. This rules out stationarity of this
candidate. No outer training update used it.

### Independent Phoenix run

We rebuilt the derivative maps on a separate Linux host with the
same simulator versions. A 14-worker CPU sweep took 148 seconds.
The A100 ran the dense gradient and curvature audit and the batched
selection of branch updates. The native trajectories came from CPU
rollouts. The initial 1/16 proposal differed slightly across platforms
and the derivative estimates differed appreciably. Use each platform's
own states and derivatives throughout.

On Phoenix the initial scaled Gauss–Newton P2 block had two modes
with the wrong sign. Starting from that trial we used damping 12
for eight full-tree proposals, then six suffix batches on the last
accepted controls. The weighted norm fell from 0.29216 to 0.07431.
The final signed quadratic margins were 1.000 and 0.907, but the
maximum projected residuals were 0.99768 and 0.08917. Native replay
found conditional improvements of 7.61e−7 at move 22 for P1 and
3.60e−7 at move 25 for P2. The search did not qualify for training.
These results say nothing about the existence of a different saddle.

~~~sh
python -m experiments.lift_dense local-0.0625.npz
python -m experiments.lift_iterate --start local-0.0625.npz --workers 14 --damping 12 --steps 8
python -m experiments.lift_branch --start accepted.npz --workers 14 --steps 6
python -m experiments.lift_dense branch.npz
python -m experiments.lift_witness branch.npz
~~~

The [local search trace](../results/diagnostics/lift-curvature/search.json)
also records the separate full-tree backtracking run. All 12 fractions
from 1 through 4⁻¹¹ failed to improve both norms at the corrected
starting point. The final fraction had a weighted residual of 0.03384
and a maximum of 1.00056. This rejects that direction and step schedule.
It does not establish that the native game has no solution.

## Can contact-aware steps recover stationarity?

We used the same native starting point (`shared.npz`), training reset
940001 and 33 paths. We kept the grasp, 32 moves, original control
limits and shared history constraints. Each of the 560 edges has eight
scalar controls. The local platform was used throughout to preserve
the starting trajectory across replays.

[Suh et al.](https://arxiv.org/abs/2505.02291) motivate controlling
changes in contact during planning. Our heuristic screens proposals
by the fraction of physics substeps at which a discrete signature
changes. This is an adaptation to signed stationarity equations.
We did not implement their contact metric or single-objective planner.
A candidate must change at most 10% of signatures, realize at least
10% of the predicted residual reduction on the proposed block, lower
the weighted norm on the entire tree and preserve or lower its maximum
residual. We recompute sensitivities using the native simulator.

* Geometry screening compares pairs of geometries and constraint activation
  before each substep. Four rounds varied the last four decisions per path.
* The second search additionally records MuJoCo constraint states after
  each substep, uses a Euclidean trust region and updates the local
  model by a secant correction. Six rounds varied the same decisions.
  Several settings changed together, so this comparison cannot isolate
  the effect of the contact signature.
* The full-tree search uses the second model with all 4,480 scalars free.
  Its signature discrepancy is averaged over all physics substeps in the tree.

| Suffix search | Weighted residual | P1 maximum | P2 maximum |
|---|---:|---:|---:|
| Starting point | 0.023916 | 0.154988 | 0.048157 |
| Geometry | 0.023716 | 0.154988 | 0.047534 |
| Constraint states and secant updates | 0.023587 | 0.148455 | 0.047989 |

### Independent native responses

Inspired by [predictive sampling](https://arxiv.org/abs/2212.00541),
we group paths by their shared history through move 28. For each of
29 histories we perturb one player's controls for moves 29–32 using two
linearly interpolated noise knots. Each round retains the best feasible
candidate including the incumbent. We use 12 draws per round with
standard deviations 0.1, 0.03, 0.01 and 0.003. The other player's
controls stay fixed. The verifier evaluates each policy separately,
from the root, with the original path and type masses.

These are feasible gains in the fixed ordered training tree. They
lower-bound the best unilateral improvements in that problem. They
do not estimate simultaneous-game NashConv. Each archive's `separate`
array stores two deviations side by side. Use only the first four or
only the last four columns at a time, retaining the other player from
`a`. Applying both together would evaluate a different quantity.

| Replayed controls | P1 gain | P2 gain |
|---|---:|---:|
| Starting point | 0.00667831 | 0.00004548 |
| Constraint states and secant updates | 0.00666965 | 0.00004244 |

All four gains agreed with independent path replay to absolute
tolerance 1e−12. The worst projected residual fell 4.2%, while P1's
sampled gain fell only 0.13%. Neither candidate qualifies for training.
See the [trace](../results/diagnostics/lift-trust/trace.json) and
[one-coordinate probes](../results/diagnostics/lift-trust/witness.json).
The trace counts negative ratios with unchanged signatures, including
the rejection sentinel for an insufficient predicted decrease.

Run from the repository root after producing `shared.npz` above.
The last three commands replay the archived evidence independently
of the search on the original simulator platform.

~~~sh
python -m experiments.lift_trust
python -m experiments.lift_trust --modes --radius .004 --output modes.npz --steps 6
python -m experiments.lift_global_trust
python -m experiments.lift_sampling --start shared.npz --out sample0.npz --workers 2
python -m experiments.lift_sampling --start modes.npz --out sample1.npz --workers 3
python -m experiments.lift_witness --replay results/diagnostics/lift-trust/candidate.npz
python -m experiments.lift_sample_verify results/diagnostics/lift-trust/sample0.npz
python -m experiments.lift_sample_verify results/diagnostics/lift-trust/sample1.npz
~~~

### Alternating sampled controls

Starting at the six-round candidate, we updated P1 and then let P2
respond to that new P1 within each history. We repeated this once.
To evaluate, we used the same fresh draws at both endpoints and kept
the opponent fixed for each unilateral search. Only the draws were
held out. This is still a single training reset.

| Endpoint | Cost | P1 sampled gain | P2 sampled gain |
|---|---:|---:|---:|
| Before | 0.612566 | 0.00918326 | 0.00004456 |
| After | 0.595968 | 0.01171567 | 0.00024575 |

[Full-path replay](../results/diagnostics/lift-trust/sequential.json)
confirmed the gains. The cost decrease favors P1. Both sampled gains
increased, so these updates give no evidence of equilibrium convergence.
The different P1 gains at the same starting point under two sets of
draws also show the sensitivity of this finite search.

~~~sh
python -m experiments.lift_sampling --start modes.npz --out alt1.npz --seed 1605 --alternate
python -m experiments.lift_sampling --start alt1.npz --out alt2.npz --seed 2605 --alternate
python -m experiments.lift_sampling --start modes.npz --out pre.npz --seed 3605
python -m experiments.lift_sampling --start alt2.npz --out post.npz --seed 3605
python -m experiments.lift_sample_verify results/diagnostics/lift-trust/pre.npz
python -m experiments.lift_sample_verify results/diagnostics/lift-trust/post.npz
~~~

### Full-tree result

All three [full-tree proposals](../results/diagnostics/lift-trust/global.json)
from the original starting point passed the signature screen. All
increased the weighted and maximum projected residuals on native
re-evaluation. The model was updated between attempts, so these are
different directions.

| Radius | Changed substeps | Weighted residual | Maximum |
|---:|---:|---:|---:|
| 0.010000 | 4.82% | 0.02532 | 0.40689 |
| 0.002500 | 1.51% | 0.04075 | 0.99963 |
| 0.000625 | 0.63% | 0.10215 | 1.02541 |

A low average signature mismatch was insufficient to ensure a useful
prediction. The experiment does not distinguish concentrated contact
changes, errors in local derivatives and omitted higher derivatives.
It rejects these three proposals and leaves convergence open.

## Joint sampling with native payoff tables

[Zhang et al.](https://usa.honda-ri.com/w/zsg-mppi) use MPPI and an
analytic policy calculation for disturbance handling. Here both arms
change the same contact dynamics. We instead evaluated joint actions
in the simulator and used exponential weighting for proposals. This
is a separate heuristic inspired by zero-sum sampling.

We started from the six-round trust candidate on the same platform,
using the same 29 histories through move 28. The search changed the
last four moves only. At each history and scale, each arm had its
current commands and four new two-knot perturbations. We evaluated
all 25 combinations, then added a weighted average for each player.
P1 favors low row maxima and P2 favors high column minima. We set the
temperature to 12% of each score range with a floor of 1e−15.
We simulated the 11 extra combinations before choosing a pure pair.

For a cost matrix C with P1 minimizing, the sum of unilateral gains
at (i,j) is max_k C[i,k] − min_l C[l,j]. We chose the smallest sum
in each 6 by 6 table and continued at the next scale. This tests
only the sampled alternatives. Of 174 tables, 163 had a pure pair
with gap below 1e−14. The full-tree maximum residual nevertheless
rose from 0.148455 to 1.192244 and the weighted norm from 0.023587
to 0.306931. We recomputed local derivatives on all changed edges
and propagated them through all earlier shared decisions.

Each of the 29 proposed suffixes individually exceeded the starting
maximum on an edge inside that suffix. No combination of these
disjoint updates can fix that edge by changing another suffix.
We retained the starting checkpoint. This rules out these proposals
under the acceptance test. It leaves other policies and solvers open.

~~~sh
python -m experiments.lift_joint_sampling
python -m experiments.lift_joint_screen
python -m experiments.lift_witness --replay results/diagnostics/lift-joint/candidate.npz
for seed in 605 3605
do
    python -m experiments.lift_sampling --start joint.npz --seed "$seed" --out "joint$seed.npz"
    python -m experiments.lift_sample_verify "results/diagnostics/lift-joint/joint$seed.npz"
done
~~~

[Independent replay](../results/diagnostics/lift-joint/trace.json)
used two evaluation seeds distinct from the proposal seed. Each
row compares the same draws before and after the joint search.

| Seed | P1 before | P1 after | P2 before | P2 after |
|---|---:|---:|---:|---:|
| 605 | 0.006670 | 0.010180 | 0.00004244 | 0.00042788 |
| 3605 | 0.009183 | 0.012084 | 0.00004456 | 0.00039086 |

These are feasible deviations for a single ordered training tree.
They give no simultaneous-game convergence certificate.

## Full-horizon directional derivatives

We independently perturbed each player's entire 32-move command tree
from the six-round trust checkpoint. For each player we divided
their conditional adjoint by signed effort curvature, negated and
normalized to unit maximum magnitude. We evaluated both directions
at 12 step sizes and clipped the perturbed commands to their boxes.

| Player | Predicted slope | Central difference at 1e−7 | Best tested gain |
|---|---:|---:|---:|
| P1 | −0.00248994 | −0.00249009 | 0.06963177 |
| P2 | 0.00389038 | 0.00389039 | 0.00007064 |

The [directional data](../results/diagnostics/lift-bundle/rays.json)
verify these two local slopes to relative error below 0.01%.
They do not validate every derivative or the quadratic model.
For example P1's best step, of length one before clipping, gave
roughly 28 times the improvement predicted by the local slope.
Both arms retained their grasp at every recorded decision in both
selected deviations. [Independent path replay](../results/diagnostics/lift-bundle/rays-verify.json)
verified each change separately. These gains concern the ordered
training problem alone. They exclude a saddle at this checkpoint.

~~~sh
python -m experiments.lift_full_probe
python -m experiments.lift_sample_verify results/diagnostics/lift-bundle/rays.npz 0
~~~

The second argument specifies the unchanged prefix length. Here all
32 commands on every path can change for the deviating player.

### Smoothing the terminal response across contacts

[Suh et al.](https://arxiv.org/abs/2109.05143) motivate using gradients
averaged over nearby trajectories in contact-rich planning. We use
a zero-order Gaussian gradient estimate on the 32-move ordered tree.
Each probe still calls the original CPU simulator, with the same
controllers, timestep, reset, masses and action limits. No noise is
added at deployment. This is a search direction for a smoothed
objective. Direct replay checks the unsmoothed game.

Let K have entries ρ raised to the absolute difference in move indices.
Each of ten independent probes Z has eight independent Gaussian
columns with covariance K. Use common draws across all paths, so shared
commands remain identical. For each leaf evaluate the difference between
terminal costs at the clipped commands a + σZ and a − σZ, conditional
on that leaf's type probabilities. Divide by 2σ and multiply by
K⁻¹Z. Averaging these products estimates the gradient of the Gaussian
convolution of the clipped terminal cost by the Gaussian score
identity. The identity holds path by path because the expected cost
is a sum over paths. Correlation between paths affects variance.

Average over descendants with conditional reach probabilities **before**
temporal preconditioning. Divide by signed effort curvature and add
the unperturbed command, which accounts for the exact quadratic effort.
Apply K on each path, condition on the shared edge again and normalize
by the corresponding row sum of K. Limit each player's resulting
reach-weighted root mean square to 0.15. After the first update at
each bandwidth, use 1.5 times the current direction minus 0.5 times
the previous direction. Project to the original command boxes.
A four-stage schedule uses three updates per stage. The final probe
evaluates the endpoint without taking another step.

The diagnostic checks include a shared-prefix linear example where
a deterministic quadrature recovers the exact preconditioned gradient.
No claim of an unbiased unsmoothed derivative is implied.

~~~sh
python -m experiments.lift_bundle
python -m experiments.lift_bundle_eval
for i in 0 3 6 9 12
do
    python -m experiments.lift_sample_verify "runs/ilqr/check-$i.npz" 0
done
~~~

### Smoothing outcomes and stronger response checks

At every third update we held one player's entire tree fixed and
replaced the other's commands with each of five checkpoint trees,
the original player's ray deviation, and zero. We also separately
offset the player's vertical controls by ±0.1 and ±0.3, clipping to
the command box. All these probes replay the original simulator.
The five checkpoint policies are selected after the run, so this is
a retrospective comparison on one training reset.

| Update | Cost | Mean vertical displacement (mm) | P1 gain | P2 gain |
|---:|---:|---:|---:|---:|
| 0 | 0.612566 | 0.003 | 0.125978 | 0.000071 |
| 3 | 0.522301 | 6.681 | 0.007755 | 0.009379 |
| 6 | 0.516128 | 8.136 | 0.014139 | 0.017344 |
| 9 | 0.515442 | 6.434 | 0.003160 | 0.006588 |
| 12 | 0.522995 | 5.932 | 0.000965 | 0.000000 |

[Trace](../results/diagnostics/lift-bundle/bundle.json) and
[response costs](../results/diagnostics/lift-bundle/bundle-eval.json)
record the joint outcomes, including how often a grasp was missing at
the decision times. Independent replay of all 33 paths reproduced
each selected gain within 1e−12. Zero means the tests found no
improvement. The estimates are lower bounds for the ordered
training problem. They are not simultaneous NashConv estimates.

In the seven-by-seven bank of fixed policies, combining P1 from
update 9 with P2 from update 12 gives a pure saddle at cost 0.522029.
The seven entries of that row and column suffice to check the two
inequalities. This is a restricted result. In particular, a player
may want to change policy only after observing a particular history.

To test this, we allow each player separately to switch once on each
path, before move 1, 17, 25, or 29 in the ordered tree. At every
eligible edge, compare the best continuation gain against the sum
of the optimal gains from waiting for the children. Edge gains already
include reach weights. Stop at that edge if switching wins. Otherwise
descend. This recursion gives the exact best switch among the supplied
continuations. The library includes unused checkpoint trees, scaled
commands and independent perturbations. Replay both deviations
separately from the root.

~~~sh
python -m experiments.lift_cut
python -m experiments.lift_sample_verify runs/ilqr/cut.npz 0
~~~

### Native derivative audit of the smoothed endpoint

We relinearized every edge at update 12 using the original simulator.
The [audit](../results/diagnostics/lift-bundle/witness.json) gave maximum
projected residuals 1.230865 for P1 and 0.887857 for P2. P1's move-15
vertical derivative on path 8 was 0.00923149. At displacements ±1e−6
both replay slopes were about 0.00923. At ±1e−5 both displacements
lowered the conditional cost by about 0.000154. P2's move-30 derivative
was −0.0355143 and a negative change improved P2's conditional payoff.
The local slope agreement is compatible with strong variation at nearby
commands. The endpoint fails the original stationarity check.

~~~sh
python -m experiments.lift_bundle_audit bundle-12 5
python -m experiments.lift_witness --replay results/diagnostics/lift-bundle/endpoint.npz
~~~

### A second model based on the final pose

We queried the six terminal coordinates with paired native control
perturbations along 16 temporal directions. Each command component
uses a constant profile and one rotating cosine mode. Each has squared
norm 32. Projecting the symmetric differences back onto these profiles
gives a low-rank approximation to each path's terminal Jacobian. The
approximation applies to the derivative model. The simulator still
accepts all 4,480 scalar controls, with a shared command at each edge.

Let L be the stacked Jacobian scaled by terminal weights and leaf
probabilities, in coordinates normalized by absolute effort curvature
and reach. Let S be diagonal with P1 signs +1 and P2 signs −1.
The regularized model Hessian is αS + LᵀL. Its P2 block is negative
definite when α exceeds the largest eigenvalue of the P2 column
block's Gram matrix. We set α to at least one and at least that
eigenvalue plus 0.05, then double it until the proposed displacement
fits the step limit. Eliminating the controls reduces the solve to
198 terminal coordinates. We check the signed gradient of the
regularized model before projecting to the command box. The reported
cost always excludes the regularizer.

Six of eight fitted models exceeded the unregularized P2 threshold
of one. This is a property of these approximations, with no
implication that all native policies fail the curvature test.
All eight model equations had maximum absolute error below 1e−12.

The [second solver trace](../results/diagnostics/lift-bundle/pose-model.json)
records the steps. Its endpoint cost was 0.5316453, with both grasps
at all recorded decisions. Neither player improved against the
[fixed policies and vertical offsets](../results/diagnostics/lift-bundle/pose-eval.json).
The comparison uses the previous seven policies plus the candidate
and the same four vertical offsets. In contrast, for the pairing
of updates 9 and 12, the new switch search gave independently
[verified gains](../results/diagnostics/lift-bundle/cut-verify.json)
of 0.00631614 and 0.00753701. This illustrates why a zero gap in a
fixed bank needs a stronger check.

~~~sh
python -m experiments.lift_projected_model
python -m experiments.lift_pose_eval
python -m experiments.lift_sample_verify runs/ilqr/pose-check.npz 0
python -m experiments.lift_cut --source pose-8 --workers 3
python -m experiments.lift_sample_verify runs/ilqr/pose-8-cut.npz 0
python -m experiments.lift_bundle_audit pose-8 5
~~~

### Checking local gradients against direct simulator changes

The [one-switch replay](../results/diagnostics/lift-bundle/pose-cut-verify.json)
at the pose endpoint found gains 0.00099363 and 0.00013827, despite
zero gains from the individual whole policies in that search.

The initial adjoint audit at this endpoint required damping 10000 to
compute a backward step. Damping affects the step and leaves the
first derivative unchanged. [Direct replay](../results/diagnostics/lift-bundle/pose-witness.json)
showed opposite signs at both flagged commands. We therefore traced
the discrepancy on path 9 using two native perturbations per command.
At each transition subtract the observed state tangent from the one
predicted using the **observed incoming** tangent. Contract each
difference with the nominal downstream adjoint. Their sum telescopes
to the difference between the predicted and replay slopes.

[Move 18](../results/diagnostics/lift-bundle/tangent.json) accounted
for nearly the entire discrepancy in both commands during the derivative
calculation. We examined the two edges with absolute entries above
4000 in A or 40 in B, thresholds chosen after inspecting this run.
For each column we compared the forward and backward displacements
from the nominal transition. When their discrepancy exceeded 30% of
the larger norm, we reduced the perturbation by a factor of five.
Three position columns of edge 179 required refinement. Exactly the
same controls and states were used for [the recomputation](../results/diagnostics/lift-bundle/adaptive.json).

| Path 9 command | Original adjoint | Refined adjoint | Native slope at 1e−7 |
|---|---:|---:|---:|
| P1 move 15, x | 0.02716618 | −0.00109044 | −0.00108849 |
| P2 move 16, y | 0.04213286 | −0.00089251 | −0.00089257 |

The recomputed backward pass needed no damping. The
[new largest coordinates](../results/diagnostics/lift-bundle/adaptive-witness.json)
also passed the slope comparison at 1e−7. Their projected residuals
were 0.835718 and 0.558650. Both commands admit profitable changes.
This audit establishes a specific source of gradient error and a
correction on the tested commands. It leaves derivatives at untested
commands uncertified. The endpoint is unsuitable for stationary
implicit differentiation.

~~~sh
python -m experiments.lift_tangent
python -m experiments.lift_adaptive
python -m experiments.lift_witness --replay results/diagnostics/lift-bundle/adaptive.npz
~~~
