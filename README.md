# 1sLQG: standalone Hexner experiments

This repository is the small, standalone artifact for the paper's Hexner benchmark. It contains the non-single-integrator game: each player is a planar double integrator with state `(x, y, vx, vy)`, and the informed player has two possible target types. The tree-structured Riccati solver and alpha optimization are retained; the other game models from the parent research repository are excluded.

The two experiment cases are represented by the evaluation scripts:

* **Nominal:** `scripts/eval_hexner_rollouts.py` evaluates a trained policy with deterministic double-integrator dynamics.
* **Noisy online/re-solving:** `scripts/eval_hexner_online.py` evaluates the compact online policy and includes the timing/online-vs-tree comparison used for deployment. The online rollout is the place to add the paper's stage-boundary velocity disturbance when reproducing the noisy experiment; the saved policy and tree evaluation remain deterministic references.

For a direct paired nominal/noisy replay, use `scripts/run_hexner_cases.py`. It writes both cases to one JSON artifact and documents the disturbance model. The script deliberately labels this as a robustness replay: it does not claim that the disturbed process has the same equilibrium.

The code is intentionally separated from the parent repository so that a checkpoint, source tree, and experiment outputs can be archived together. The result is a numerical reproduction artifact; it does not certify a global equilibrium or replace the Robotarium safety layer.

## Setup

From this directory:

```bash
uv sync
```

The package is imported as `one_slqg` and requires Python 3.10 or newer, PyTorch, NumPy, and Matplotlib. If using a regular virtual environment instead of `uv`, install the dependencies in `pyproject.toml` and set `PYTHONPATH=.`.

## Train and evaluate

Train the primal Hexner solver with a short smoke run:

```bash
PYTHONPATH=. python scripts/train_hexner_primal.py --max-iters 3 --K 6 --T 1.0 --device cpu --run-dir runs/smoke
```

Then evaluate the checkpoint produced under `runs/smoke`:

```bash
PYTHONPATH=. python scripts/eval_hexner_rollouts.py --checkpoint runs/smoke/checkpoint_final.pt --output-dir reports/nominal
PYTHONPATH=. python scripts/eval_hexner_online.py --checkpoint runs/smoke/checkpoint_final.pt --output-dir reports/online --compare-tree --benchmark
```

The exact checkpoint filename is printed by the training script and may vary with the selected run directory.

## Source scope

`one_slqg/games/hexner_game.py` is the only concrete game model. `one_slqg/config`, `core`, `tree`, `outer_opt`, `compact`, and `viz` contain only the solver dependencies needed by that model. The original parent repository is not required at runtime.

## Reproducibility notes

The nominal and noisy cases should be run with the same checkpoint, initial state, type prior, and random seed. Report the disturbance distribution, whether P1 re-solves at each stage, the number of rollouts per type, and the wall-clock hardware together with any numerical result. Do not describe a noisy rollout as a new equilibrium computation: it is a robustness/deployment experiment around the fixed-tree informed-player policy.
