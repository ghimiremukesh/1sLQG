# Three possible targets

This additional example uses ten simultaneous moves of 0.1 s each. The targets form an equilateral triangle with a uniform prior. P1 learns a distribution over three actions per type and public history in the primal game. For evaluation we pair it with the same deterministic analytical P2 strategy at each update. The private penalty for acceleration perpendicular to the target vanishes on the optimal path. This symmetry permits an exact reference even though the quadratic effort costs depend on type.

## Reproduce the three-target plot

From the repository root, run the following commands in the project environment. SymPy is included with PyTorch.

~~~sh
python -m experiments.three_targets.certificate
python -m experiments.three_targets.report results/simultaneous/three-targets runs/three-targets/figure
~~~

The first command checks the two rational certificates against [exact.json](exact.json). The ordered value is −1980/5989 and the simultaneous value is −2880/6413. The second checks the two deviations and NashConv using [scores.csv](scores.csv) and regenerates the figure and [summary](summary.json). We evaluate the 20 seeds at 12 checkpoints, including initialization. Each seed has an additional final row with a smaller separation distance for sensitivity analysis. Those rows are excluded from the figure.

For ten seeds the largest increase in explained target variance occurs at 0.5 s. In the other ten it occurs at 0.4 s. In the two groups the respective median gaps to the primal optimum are 0.0000348 and 0.00660. Moving one step early has less effect in simultaneous play, where the median exploitabilities are 0.00000597 and 0.000111. The median pair exploitability across all seeds falls from 0.222 to 0.0000823. The reported medians of the two unilateral improvements are calculated separately.

## Retrain and recompute the responses

The full ternary tree has 29,524 internal histories and 59,049 leaves. The [training kernel](../../../experiments/three_targets/projected.cpp) projects the state onto terminal positions under zero additional acceleration. It solves the two quadratic tracking problems conditional on each branch, then uses the signaling envelope for the gradient. The [replay](../../../experiments/three_targets/replay.py) uses the full state and the package's simultaneous response solver. Both sum over all leaves. Run from the repository root on macOS or Linux with a C++17 compiler. Allow about 550 MB for the regenerated weights.

~~~sh
export THREE_TARGETS_OUT=runs/three-targets
mkdir -p "$THREE_TARGETS_OUT"
c++ -O3 -std=c++17 -fPIC -shared experiments/three_targets/projected.cpp -o "$THREE_TARGETS_OUT/projected.so"
python -m experiments.three_targets.train
python -m experiments.three_targets.train $(seq 0 19)
python -m experiments.three_targets.replay $(seq 0 19)
python -m experiments.three_targets.report "$THREE_TARGETS_OUT" "$THREE_TARGETS_OUT/refit"
~~~

The first training command compares the projected objective and every logit derivative to full-state automatic differentiation. For a single run, pass just 0 to the second training command and replay. The report requires all 20 seeds. The optimizer uses independent normal logits with standard deviation 0.1 and 1,000 Adam updates with step size 0.05. The closed-loop replay checks the recorded costs, controls and action separation. We retain the same analytical P2 across machines, since multiple feedback matrices can satisfy the saddle conditions.

To construct candidate matrices again, run the commands below. The linear program supplies candidates only. The certificate uses exact rational linear identities and positive leading principal minors. The simultaneous matrix uses only completed actions, while the primal matrix can also use the current action.

~~~sh
python -m experiments.three_targets.triangle
python -m experiments.three_targets.certificate runs/three-targets
~~~
