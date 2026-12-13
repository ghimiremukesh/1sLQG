# Hexner and type-dependent homing

Two planar vehicles move toward one of two equally likely targets. Both choose their accelerations every 0.1 s and observe each other's controls after the move. In the analytical solution, P1 first steers toward its private target at 0.50 s. P2 first responds at 0.60 s. The checkpoint recovers this timing on the most likely path for each target. Across both goals and all eleven timestamps, the largest position differences are below 0.000017 for P1 and 0.0000091 for P2. With complete information, both turn toward the true target on the first move. [Trajectories, controls, and beliefs](../results/simultaneous/hexner/raw_arrays.npz)

![Learned, analytical, and complete-information trajectories for both targets. P2’s probability of the upper target rises to one for the upper goal and falls to zero for the lower goal.](assets/hexner_discrete.png)

| Experiment | Notebook | Measured output |
| --- | --- | --- |
| Hexner accuracy | `hexner_2d_demo-discrete-adjoint.ipynb` | [Numerical summary](../results/simultaneous/hexner/summary.json) |
| Type-dependent homing with full state feedback | `rollout_cases_hexner_mod_amortized.ipynb` | [Trajectories and beliefs](../results/simultaneous/nominal/raw_arrays.npz) |
| Re-solving with velocity disturbances | `noisy_obs_hexner_mod_amortized-backup_trace_term.ipynb` | Paired policy costs and solve times |

## Disturbed homing

Across 1,600 paired trials, the mean change in P1 cost for re-solving relative to fixed-tree feedback is +0.38119 (95% interval 0.32746 to 0.43676). At the offset start with a 10/90 prior, re-solving raises the rarer type’s mean cost by 2.902. P2 applies the same public averaging rule to the active signaling tree in each execution. A subgame solve averages 68.43 ms on an Apple M2 Pro with eight single-threaded jobs. The bootstrap keeps shared random draws together and preserves the eight scenario–type counts. [Results by scenario and type](../results/simultaneous/disturbed-homing/summary.json) · [Trajectories, controls and costs](../results/simultaneous/disturbed-homing/raw_arrays.npz)

```bash
uv run python tools/summarize_homing.py results/simultaneous/disturbed-homing/raw_arrays.npz
```

## Reproduce the experiments

Run from the repository root. Each command loads the supplied checkpoint and writes arrays, figures, settings, and summary statistics to a fresh directory.

```bash
uv sync --locked
uv run python tools/reproduce.py hexner --threads 1 --output runs/hexner
uv run python tools/reproduce.py nominal --threads 1 --output runs/nominal
uv run python tools/reproduce.py noise --threads 1 --output runs/noise
```

The full disturbance comparison uses 200 paired draws for each of four starting conditions and both private goals. For a short execution check, pass `--trials 2`. [Game, timing, and cost conventions](hexner-reference.md)

## Train the policies

```bash
uv run python scripts/train_hexner_primal.py --help
uv run python scripts/train_hexner_primal_adjoint.py --help
uv run python scripts/train_hexner_mod_amortized.py --help
uv run python scripts/train_hexner_mod_amortized_adjoint.py --help
```

The implementation is under `oslqg_bench/lq`. Select a separate directory with `--run-dir` when fitting new policies. Check the supplied checkpoints and sources with `uv run python tools/verify_sources.py`.

## Three-dimensional drone landing

P1 and P2 start at rest at (−1, 0, 1) and (1, 0, 1). Only P1 knows the landing site. The two sites (−1, −1, 0) and (1, 1, 0) have different orientations. The diagonal weights on position and velocity are (1, 20, 20, 20, 20, 20) and (20, 1, 20, 20, 20, 20), respectively. Both players incur the same type-dependent tracking penalty with opposite signs. The terminal velocity target is zero. The model has ten held acceleration commands per player over one second.

| Signaling rule | Nominal primal cost |
| --- | ---: |
| Learned | 0.15189 |
| Reveal at the first decision | 0.23445 |
| Pool throughout | 0.59362 |

These are full-tree objectives at a uniform prior and one initial state. The [separate PyBullet approach experiment](benchmarks.md) uses a velocity tracker, a target altitude of 0.85 m and 30 decisions.

Run the following from the repository root to reproduce the table in double precision. The script checks the learned value using an independent NumPy recursion.

~~~bash
uv run python -m experiments.drone_landing
~~~

The [nominal policy](results/landing-nominal.npz) stores both type-conditioned log odds for each of the 1,023 internal histories in breadth-first order. It also records the source checkpoint hash and update index. The original amortized model had 64 SiLU units and trained for 2,000 Adam updates at a learning rate of 0.001 with batches of 32. This file reproduces the nominal evaluation only. The [packed network](../results/simultaneous/amortized/landing-p1.npz) also supports [new starts and priors](p1-gaps.md#archived-neural-policies). To extract the same policy from the original checkpoint, use a fresh output path.

~~~bash
uv run python -m experiments.drone_landing --checkpoint "$ARCHIVE_PARENT/MPC_2p0s1/runs/hexner_mod_3d_amortized_vel_low_running_cost/latest.pt" --output runs/landing-nominal.npz
~~~
