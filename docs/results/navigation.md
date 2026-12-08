# Navigation under primal timing

These archived scores allowed P2 to observe P1’s current control before committing its own. The released simulator and playable demo now use simultaneous moves.

The informed agent in MPE2 Simple Adversary knows which of two landmarks is its target. Its opponent sees both agents’ positions and velocities and the informed agent’s command before responding. We use 25 decisions per episode. The terminal cost is the difference between the agents’ squared distances to the hidden target. The running cost penalizes P1’s control effort and rewards effort spent by P2.

## Held-out results

Each policy faces the same five opponents on 100 shared scenarios per training seed. We report the largest of the five mean costs within a seed and average over seeds 0–4. Goal error and first posterior average over all opponents, scenarios and seeds. Decision time is the mean of five per-seed p95 values on one Apple M2 Pro CPU thread.

| Policy | Worst-opponent cost ↓ | Terminal goal error (world units) ↓ | First posterior on the true goal | p95 (ms) |
| --- | ---: | ---: | ---: | ---: |
| Tree Riccati | −0.07451 | 0.00042 | 0.9992 | 1.09 |
| CAMS-MPC (adapted, eight online steps) | 0.00129 | 0.28863 | 0.7498 | 15.61 |
| Numerical saddle solver | −0.07464 | 0.00043 | 0.9992 | 1.82 |
| Public-belief PPO | −0.04814 | 0.25083 | 0.6049 | 0.18 |
| Recurrent PPO | 0.36063 | 0.57979 | 0.7305 | 0.22 |
| Forced immediate revelation | −0.07453 | 0.00044 | 1.0000 | 1.08 |
| Type-independent signaling | −0.04330 | 0.62262 | 0.5850 | 1.14 |

Tree Riccati achieves lower worst-opponent cost than CAMS-MPC and both PPO baselines in all five seeds. For CAMS-MPC, the paired seed-bootstrap interval for the difference is [−0.1192, −0.0307]. Jointly resampling the shared scenarios and seeds gives [−0.1197, −0.0294]. The numerical solver and the immediate-revelation ablation achieve slightly lower cost than tree Riccati. The two inner solvers meet the 0.01 cost-matching tolerance and the 50 ms decision budget. Numerical/Riccati p95 is 1.67 (95% paired seed-bootstrap interval 1.54–1.79).

The first command resolves 98.93% of prior entropy, averaging over both possible types and commands at each initial test state. The observed posterior assigns at least 0.9944 to the true goal on all 500 distinct seed–scenario pairs. Forcing immediate revelation changes cost by less than 0.001 in 99.76% of paired episodes. In a separate four-step comparison with paired disturbances, re-solving changes cost by −0.000050 relative to retaining the original tree (95% interval −0.000155 to 0.000055).

## Learning and policy recovery

We compare each checkpoint to the fully trained Riccati policy for the same seed on 30 validation scenarios. A checkpoint reaches the target when worst-opponent cost is at most 0.01 above that reference. We sampled updates 0, 1, 5, 10, 25, 50, 100, and 300, plus update 1,500 for PPO. One planning update collects four native episodes. One PPO update collects sixteen across both roles. The exact game value is unknown. At initialization the Riccati policy already computes feedback controls for its initial signaling probabilities and achieves mean validation cost −0.0411. CAMS-MPC learns separate initial control heads for both players and starts at 2.3797.

| Method | First sampled update reaching the target, seeds 0–4 | Seeds reaching the target at the final checkpoint | Final first-action RMSE |
| --- | --- | ---: | ---: |
| Tree Riccati | 10, 25, 50, 10, 50 | 5/5 | 0 |
| Numerical saddle solver | 10, 25, 50, 10, 50 | 5/5 | 0.0038 |
| CAMS-MPC (eight online steps) | —, —, —, —, — | 0/5 | 0.489 |
| Public-belief PPO | —, —, 1,500, —, — | 1/5 | 0.677 |
| Recurrent PPO | —, —, —, —, — | 0/5 | 0.814 |

The two inner solvers meet the target in all seeds at updates 50, 100 and 300. Their seed 0 first meets it at update 10 and misses at 25. The RMSE compares the two type-conditioned mean first commands with the final Riccati commands at shared initial states. Commands have two coordinates in [−1, 1]. For tree Riccati, the mean first posterior on the true goal increases from 0.896 at update 50 to 0.990 at update 100, while first-action RMSE falls from 0.220 to 0.016. The diagnostic uses the validation split exclusively. The separate held-out comparison uses the original training and deployment settings.

### Longer CAMS-MPC training

We continued each original optimizer state with the same hyperparameters and eight online refinements. At 600 and 1,500 offline updates, zero of five seeds reach the cost target. Mean worst-opponent costs are 0.00942 and 0.03599. First-action RMSE falls from 0.489 at update 300 to 0.433 at update 600 and 0.368 at update 1,500. The final mean posterior on the true goal is 0.804. The dotted extension in the figure shows these validation measurements.

### Online refinement

We also hold each original 300-update CAMS-MPC checkpoint fixed and vary the number of online steps. Each setting uses the same 30 validation scenarios per opponent and seed. The reported p95 is the mean of the per-seed values.

| Online steps | Worst-opponent cost | Seeds reaching the cost target | p95 (ms) | Seeds meeting 50 ms |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0.00886 | 0/5 | 0.60 | 5/5 |
| 2 | 0.00833 | 0/5 | 4.57 | 5/5 |
| 8 | 0.00692 | 0/5 | 15.53 | 5/5 |
| 32 | 0.00197 | 1/5 | 59.40 | 0/5 |

## Data and reproduction

The [per-seed results](navigation.json) include opponent-specific costs, paired intervals, per-type behavior probes, latency distributions, the learning curves, and the online refinement sweep. The [episode archive](navigation-episodes.zip) includes the 80 primary evaluation files, 210 validation checkpoints with first-action probes, 15 additional evaluations with different online refinement counts, and ten evaluations from the longer CAMS-MPC fits. Every entry has a SHA-256 digest in the archive. The frozen opponent bank contains passive, random and two-step model-based policies and two PPO opponents trained independently with seed 1729.

From the repository root, an installed project environment can regenerate the figure and the held-out score table.

```bash
python tools/plot_navigation_results.py --output runs/navigation-results.png
unzip -q docs/results/navigation-episodes.zip -d runs/published-navigation
python -m oslqg_bench summarize runs/published-navigation/seed-*/test/*.json \
    --budget-ms 50 --cost-tolerance 0.01 --output runs/navigation-scores.json
```

The [experiment runner at the measured revision](https://github.com/ghimiremukesh/1sLQG/blob/7766d3e2e75c28d1690eb3a39d1578553aabf02f/EXPERIMENTS.md) gives the training, validation, test and fixed-tree commands. Use `--profile paper --task navigation` and seeds 0–4. The runs used PyTorch 2.9.1, MPE2 1.2.0, and a depth-four planning tree.

After training the opponent pool, these commands replay the 50-update Riccati checkpoint for seed 0 and score it on the published validation scenarios. For the CAMS-MPC curve select `--method cams` during training and `--online 8` during evaluation. For either PPO baseline use `--episodes 8 --lr 0.0003` during training.

```bash
python -m oslqg_bench train --task navigation --method riccati --updates 50 \
    --seed 0 --output runs/riccati-seed0-update50.pt
python -m oslqg_bench evaluate --checkpoint runs/riccati-seed0-update50.pt \
    --start 900000 --scenarios 30 \
    --opponent-checkpoint runs/suite/paper/navigation/pool-1729/ppo.pt \
    --opponent-checkpoint runs/suite/paper/navigation/pool-1729/recurrent.pt \
    --output runs/riccati-seed0-update50.json
```
