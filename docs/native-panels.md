# Held-out simulator comparisons

These experiments score frozen informed policies. P2 chooses one command
at each public history before it sees the current P1 draw. A finite search
provides a feasible response cost. It can underestimate the continuous
best-response cost, so the panel cannot establish exploitability.

Each of five training seeds is evaluated at three priors on each of two
independent test resets. Commands are bounded in the native engine. The
training horizon is 30 decisions for flight and 32 for TwoArmLift.
The clipped LQ method solves the unconstrained planning problem and clips
only for execution. Checkpoints are indexed by the completed update count.

## Reproduction of baseline panels

Install the simulator dependencies and use an empty output directory.
Run the following from the repository root.

```sh
python -m experiments.lift_resets runs/lift/resets --count 400
python -m experiments.lift_train runs/lift/resets runs/lift/fit --updates 200
python -m experiments.lift_native runs/lift/fit/lq runs/lift/panel
python -m experiments.verify_panel manipulation runs/lift/panel runs/lift/fit/lq
```

For each flight game, supply the corresponding folder of LQ checkpoints
created by `experiments.flight_linear`. Use separate output directories
for each game.

```sh
GAME=flight-bullet
PANEL="runs/$GAME/panel"
CHECKPOINTS="runs/$GAME/fit/lq"
python -m experiments.flight_linear "runs/$GAME/fit" --game "$GAME" --updates 200
python -m experiments.flight_compare "$CHECKPOINTS" lq "$PANEL"
python -m experiments.verify_panel "$GAME" "$PANEL" "$CHECKPOINTS"
```

The flight game names are `flight-bullet` and `flight-landing`.
Both panel generators accept `--workers N --rank j` to partition the
30 cases among independent processes, with ranks starting at zero.

Flight uses the zero response and up to 12 further searches from a common
seeded initial command. At a nondifferentiable point with a valid physical
action, the remaining trials use paired direct probes. A failed physical
solve leaves an explicit error. TwoArmLift uses the zero response and
six paired perturbations in three temporal blocks. This is a restricted
opponent search. Each selected trajectory must pass deterministic replay.

The audit checks case identity, checkpoint digests, control bounds,
initialization and the best score among the trials. It also recomputes
the lift cost from the command histories and physical terminal states.
The optional paired flight summary requires both complete panels. Its
interval uses five independent training-seed means, conditional on the
two reset scenes. A positive difference favors the native policy.

## Current limits

The native flight feedback implementation is for free flight. The
separate impact module measures a local path derivative at regular
contacts. It requires an isolated process for the physics callbacks.
The code rejects unstable resolutions, failed nominal reconstruction
and unresolved contact changes. These tests alone do not certify a
constrained saddle. Neither native landing nor native lift training is
established by the baseline commands above.

## Coupled flight with linear planners

After the flight-bullet baseline commands, run
`python -m experiments.flight_compare runs/flight-bullet/fit/box box runs/flight-bullet/panel`
using the same panel folder as LQ, then
`python -m experiments.flight_bounds_summary runs/flight-bullet/panel runs/flight-bullet/fit`.
[Archived paired scores](../results/simultaneous/flight-panel.json) include every trial.
At update 200, against zero, mean P1 costs were −0.705533 (clipping)
and −0.705748 (training with boxes). Against the best of zero and 12
probes the costs were −0.088358 and −0.088356. The paired difference
(clipped minus bounded) was −1.80e−6 with a descriptive 95% Student
interval [−5.34e−6, 1.74e−6] over five seed means. Both use linear
planning and simultaneous PyBullet execution. These scores give no
comparison with a trained nonlinear flight planner.

## Native TwoArmLift stationarity audit

The 32-move ordered training problem remains unresolved. For each
interior command, divide its gradient by the signed reach-weighted
effort curvature D. The maximum absolute difference between a and
clip(a − g/D, −1, 1) must vanish at a regular saddle. A damped
terminal-linearization trial on the first seed-2 tree (33 paths)
reduced the weighted norm from 0.126114 to 0.054325, but the maximum
residual was 0.999182. On path index 3, move 6, P1's second command
belongs to that path alone. Two-sided native replay at step 2e−8
gave one-sided derivatives −0.000544547 and −0.000544613, bracketing
the adjoint −0.000544566. The full next proposal increased both
directional residuals. At one eighth scale both decreased, but the
same interior coordinate still had derivative +0.00002638 at steps
1e−5 through 1e−7. Decreasing it locally benefits P1. No such
trial qualifies for differentiation as a stationary solution. This
diagnostic concerns one training tree and cannot rule out a different
saddle or establish any held-out performance difference.

Run `python -m experiments.lift_rejection` in the robosuite environment
to replay the feasible deviations. The [diagnostic arrays](../results/diagnostics/lift-rejected.npz)
hold the original edge controls, path indices, masses, terminal states,
effort scaling, first gradient and proposed direction. Neither control
array is a trained checkpoint. One 33-path central-difference sweep
took 554 seconds on five workers. At that measured throughput, 400
training trees per seed with 109, 55, 33, 44 and 33 leaves respectively
would take about 21 days for one such sweep per tree. This is a linear
runtime extrapolation for this implementation. It excludes the multiple
inner steps, sensitivity checks and held-out scoring.

### Native command derivatives

At a fixed prefix let h denote the current handle position relative
to the pot. Each four-component command (x, w) enters the physical
controller through an offset 0.018 x + 0.05 w (e_z × h). If b is
the derivative of the downstream physical cost with respect to x,
its yaw derivative is (0.05/0.018) bᵀ(e_z × h). Add the direct
signed effort derivative in all four coordinates separately. The
identity applies at differentiable points with this prefix held fixed.
When perturbing earlier commands, replay the full suffix so later
handle positions are recomputed. The four-dimensional bounds and
observable commands stay unchanged.

Run `python -m experiments.lift_coordinates` for the native check.
On the rejected tree the script reconstructs 1,120 yaw entries at
560 edges from the archived translation derivatives and independently
replayed handle poses. The largest discrepancy against direct yaw
differences was 1.13e−8, or 9.75e−6 after effort normalization.
It also recomputes all six translation derivatives at the worst
edge by central differences. Six directions instead of eight remove
25% of the perturbation pairs. This is an operation count. It neither
measures end-to-end speedup nor remedies the stationarity failure.

### Incomplete native coupled-flight panel

The [existing native evaluations](../results/diagnostics/flight-incomplete.json)
cover 20 of 30 scheduled cases at update 200. Each completed case
matched both linear baselines on seed, scenario, reset, prior, initial
response and 12 trials. The controller or derivative checks failed in
cases 8, 13, 17, 18, 21, 22, 23, 24, 27 and 28. The archive includes
earlier failed attempts on some recovered cases. Completed counts by
seed were 5, 3, 6, 1 and 5. We retain the failures and omit a pooled
native comparison because the completed subset is selective.
