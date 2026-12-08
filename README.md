# 1sLQG

Standalone code for the original double-integrator Hexner experiments in *Fast Strategy Solving for the Informed Player in Two-Player Zero-Sum Linear-Quadratic Differential Games with One-Sided Information*.

This is an extraction of the existing `MPC_2p0s1` code. The game definitions, Riccati solvers, signaling optimizers, training scripts, notebooks, and selected checkpoints are copied **byte-for-byte**. The Python namespace remains `MPC_2p0s1` so the original imports continue to work. Four package initializers restrict the available modules to the included experiments. New files under `tools/` only package, execute, export, and compare the original computations.

## Included experiments

| Experiment | Original notebook | Checkpoint |
|---|---|---|
| Hexner benchmark, 8D state and 2D acceleration controls | `hexner_2d_demo-discrete.ipynb` | `hexner_primal_test/checkpoint_step_001999.pt` |
| Type-dependent homing/landing, without noise | `rollout_cases_hexner_mod_amortized.ipynb` | `hexner_mod_amortized_long/latest.pt` |
| Type-dependent homing/landing, noisy P2 dynamics; re-solving versus offline feedback | `noisy_obs_hexner_mod_amortized-backup_trace_term.ipynb` | Same amortized checkpoint |

The adjoint version of the Hexner benchmark notebook and its checkpoint are also included. All checkpoints are under `MPC_2p0s1/runs/`. There are no single-integrator, Robotarium, nonlinear quadrotor, or dual-game experiments in this extraction.

## Run

From the repository root, install the locked environment:

```bash
uv sync --locked
uv run python tools/verify_sources.py
uv run pytest -q
```

The reproduction wrapper executes the original notebook cell text unchanged. It saves fresh figures, tables, raw arrays, settings, and environment information under the requested output directory:

```bash
uv run python tools/reproduce.py hexner --output results/my_hexner
uv run python tools/reproduce.py nominal --output results/my_nominal
uv run python tools/reproduce.py noise --output results/my_noise
```

The full noisy case uses 200 paired trials for each of four initial-state/prior scenarios and both types: 1,600 comparisons. It takes several minutes. For a smoke test, add `--trials 2`; this override is recorded in the output and does not reproduce the paper's full table. Output directories must be fresh so previous evidence is not overwritten.

Matplotlib 3.8.4 is pinned because the original notebooks use `cm.get_cmap`. PyTorch 2.9.1 matches the source checkout used for verification. Notebook files retain their historical outputs; `results/reproduction/` contains fresh executions.

## Verified reproduction

All three cases completed using the included checkpoints. The full noisy experiment reproduced the archived notebook statistics:

| Quantity | Fresh execution |
|---|---:|
| Paired comparisons | 1,600 |
| Mean cost difference (re-solving minus offline) | -0.105058 |
| Standard deviation | 0.365639 |
| Bootstrap 95% confidence interval | [-0.123236, -0.087780] |
| Mean re-solving time on the verification machine | 62.36 ms |

Seven tests passed. Independent original-checkout runs matched the standalone arrays exactly for Hexner and nominal landing, and for the first two noisy trials per scenario/type (16 pairs). The full 1,600-pair standalone run matched the archived cost statistics. Timing is machine-dependent; the paper reports 71.51 ms.

See [verification.json](results/reproduction/verification.json) for the numerical checks, [REPRODUCTION_NOTES.md](REPRODUCTION_NOTES.md) for scope and conventions, and each case directory for fresh figures and arrays. To recheck the included evidence:

```bash
uv run python tools/check_reproduction.py
```

## Verify that the code is the same

`source_manifest.json` records the source-relative path and SHA-256 for all 48 original files, including the three selected checkpoints. To compare directly against your original checkout:

```bash
uv run python tools/verify_sources.py --original /path/to/MPC_2p0s1
```

For an independent execution using the original checkout's imports:

```bash
uv run python tools/reproduce.py nominal --original /path/to/MPC_2p0s1 --output results/original_nominal
uv run python tools/compare_runs.py results/original_nominal results/my_nominal --output results/nominal_comparison.json
```

`--original` is optional and is only used for comparison. Normal execution needs no files outside this repository. `tools/extract_sources.py` documents the exact extraction list; it is not needed to run the experiments.

## Original experiment settings

The noisy table comes from the `backup_trace_term` notebook, rather than the later notebook with a noise standard deviation of 1.0. It uses:

- `K=10`, `T=1`, double-integrator dynamics and full state observation.
- P2 velocity noise with standard deviation 0.5 per stage, hence covariance 0.25 in each P2 velocity coordinate; no Brownian time-step scaling.
- Ten Adam iterations per re-solve, with the notebook's early-stop settings and the `0.5 tr(P Sigma)` process-noise correction.
- Argmax prototype selection (`SAMPLE_ACTIONS=False`), with the same disturbance seeds for the re-solving and offline policies.
- Nine online solves per trajectory; the cached root solve is excluded from online timing.

The original pooled table gives equal weight to every scenario/type trial. It is not a prior-weighted estimate over types. We preserve this reporting convention and the original running-cost normalization. The source code stores twice the base running penalty in `R` and `S` because the generic loss has a factor of one half; this differs from reading the manuscript's listed coefficients directly as the generic matrices.

The original nominal notebook also prints expected root-value comparisons separately from the displayed trajectory costs. Neither a displayed argmax path nor a local signaling optimization certifies a global equilibrium. Source behavior is preserved; the coarse-grid Hexner reference comparison is explained in [REPRODUCTION_NOTES.md](REPRODUCTION_NOTES.md).

## Training

Original entry points are retained:

```bash
uv run python scripts/train_hexner_primal.py --help
uv run python scripts/train_hexner_primal_adjoint.py --help
uv run python scripts/train_hexner_mod_amortized.py --help
uv run python scripts/train_hexner_mod_amortized_adjoint.py --help
```

Reproduction uses the included trained checkpoints; it does not retrain them. The original `project_relative` resolves run paths inside `MPC_2p0s1/`. Use an absolute `--run-dir` for new training runs to avoid the archived checkpoint paths.

The source license is retained in `LICENSE`.
