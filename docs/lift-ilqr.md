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
