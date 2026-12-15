# Hexner and type-dependent homing

Two planar vehicles move toward one of two equally likely targets. Both choose their accelerations every 0.1 s and observe each other's controls after the move. In the analytical solution, P1 first steers toward its private target at 0.50 s. P2 first responds at 0.60 s. The learned trajectories recover this timing for both targets. The illustration takes the action with highest conditional probability at each move. The separate exploitability calculation integrates all paths. Across both goals and all eleven timestamps, the largest position differences are below 0.000017 for P1 and 0.0000091 for P2. With complete information, both turn toward the true target on the first move. [Trajectories, controls, and beliefs](../results/simultaneous/hexner/raw_arrays.npz)

![Learned, analytical, and complete-information trajectories for both targets. P2’s probability of the upper target rises to one for the upper goal and falls to zero for the lower goal.](assets/hexner_discrete.png)

| Experiment | Python source | Measured output |
| --- | --- | --- |
| Hexner accuracy | [hexner.py](../scripts/homing/hexner.py) | [Numerical summary](../results/simultaneous/hexner/summary.json) |
| Type-dependent homing with full state feedback | [nominal.py](../scripts/homing/nominal.py) | [Trajectories and beliefs](../results/simultaneous/nominal/raw_arrays.npz) |
| Re-solving with velocity disturbances | [disturbed.py](../scripts/homing/disturbed.py) | Paired policy costs and solve times |

## Disturbed homing

Across 1,600 paired trials, the mean change in P1 cost for re-solving relative to fixed-tree feedback is +0.38119 (95% interval 0.32746 to 0.43676). At the offset start with a 10/90 prior, re-solving raises the rarer type’s mean cost by 2.902. P2 applies the same public averaging rule to the active signaling tree in each execution. A subgame solve averages 68.43 ms on an Apple M2 Pro with eight single-threaded jobs. The bootstrap keeps shared random draws together and preserves the eight scenario–type counts. [Results by scenario and type](../results/simultaneous/disturbed-homing/summary.json) · [Trajectories, controls and costs](../results/simultaneous/disturbed-homing/raw_arrays.npz)

```bash
uv run python tools/summarize_homing.py results/simultaneous/disturbed-homing/raw_arrays.npz
```

![Paired re-solving cost changes. Diamonds and circles show the type means. Thick segments span the middle half of trials and thin segments span the 10th to 90th percentiles.](assets/homing_feedback.png)

## Reproduce the experiments

Run from the repository root. Each command loads the supplied checkpoint and writes arrays, figures, settings, and summary statistics to a fresh directory.

```bash
uv sync --locked
uv run python tools/reproduce.py hexner --threads 1 --output runs/hexner
uv run python tools/reproduce.py nominal --threads 1 --output runs/nominal
uv run python tools/reproduce.py noise --threads 1 --output runs/noise
uv run python tools/summarize_homing.py runs/noise/raw_arrays.npz
```

The last command computes the reported confidence interval by keeping shared draws together. The full disturbance comparison uses 200 paired draws for each of four starting conditions and both private goals. For a short execution check, pass `--trials 2`. [Game, timing, and cost conventions](hexner-reference.md)

## Train the policies

```bash
uv run python scripts/train_hexner_primal.py --help
uv run python scripts/train_hexner_primal_adjoint.py --help
uv run python scripts/train_hexner_mod_amortized.py --help
uv run python scripts/train_hexner_mod_amortized_adjoint.py --help
```

The implementation is under `oslqg_bench/lq`. Select a separate directory with `--run-dir` when fitting new policies. Check the supplied checkpoints and sources with `uv run python tools/verify_sources.py`.
