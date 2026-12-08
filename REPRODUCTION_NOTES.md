# Scope of the reproduction

The original scientific implementation is preserved. `source_manifest.json` verifies 48 original files, including the game and solver implementations, training entry points, notebooks, and checkpoints. The four packaging initializers omit unrelated games and optional backends. No numerical fixes have been applied to those original files.

The earlier extraction's `scripts/run_hexner_cases.py` was removed: it added noise to an already computed trajectory and did not reproduce the original experiment. The original notebook injects noise during each state transition and uses the disturbed state in subsequent feedback and re-solving. The standalone tests verify this behavior directly by executing the notebook's own function definitions.

## What was checked

- File and checkpoint hashes against the original checkout.
- Original scalar-objective/gradient, rollout, and visualization tests.
- Adjoint versus autograd gradients in the original implementation.
- Actual disturbance propagation to subsequent positions and controls.
- Identical disturbance sequences between paired re-solving and offline runs, and nine online solves per trajectory.
- Exact agreement of trajectories, controls, and beliefs between independent original-checkout and standalone executions for Hexner and nominal landing.
- A full fresh 1,600-pair noisy experiment and comparison with the archived notebook statistics. The final pass/fail evidence is `results/reproduction/verification.json`; runtime measurements are recorded separately from numerical agreement.

Reproduction executes original notebook code cells verbatim. It uses the trained checkpoints already selected by those notebooks, rather than retraining the models. Saved notebook outputs are historical evidence; fresh arrays, figures, CSV tables, and runtime records are under `results/reproduction/`.

## Original experiment conventions

1. The noisy table uses argmax actions, not randomized behavioral rollouts. Its pooled statistics weight all scenario/type pairs equally despite unequal type priors. This reproduces the original empirical table, not an independently certified equilibrium or a prior-weighted population estimate.
2. The experiment uses velocity-noise standard deviation 0.5, hence variance 0.25. This resolves a standard-deviation/covariance ambiguity in the manuscript. The notebook title mentions observation noise, but the executed experiment has fully observed states and noise injected into P2's dynamics.
3. Base running-cost matrices in the game constructors are multiplied by two when stored for the generic half-quadratic objective. The extraction retains this original convention.
4. At `K=10`, the Hexner learned policy starts revealing during the interval `[0.4, 0.5]`; the notebook's discrete reference hardcodes `t_r=0.5` and uses `t_k <= t_r`, so its first revealing control is at `t=0.6`. The largest state difference, 1.0364, is P1's vertical velocity at `t=0.6`, when the reference velocity is still zero. The largest position difference is 0.2845. These are comparisons on the coarse time grid, not extraction errors: original and standalone trajectories agree exactly. A finer-grid convergence study has not been performed in this reproduction. The original notebook and checkpoint are retained unchanged.
5. Original configuration convenience helpers are retained verbatim. `make_hexner_game_config` passes a `game_name` argument that the current `GameConfig` does not accept. The archived experiment notebooks and included training entry points construct `GameConfig` directly and do not call this helper. This unused source inconsistency has not been silently repaired in a purportedly identical copy.

The environment pins a Matplotlib release supporting the original plotting API. A trailing space in the copied plotting source is also retained so its hash stays identical. These are source-preservation decisions, not numerical changes.
