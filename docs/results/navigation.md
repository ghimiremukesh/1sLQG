# Hidden-goal navigation

Both players choose controls simultaneously in the adapted MPE2 Simple Adversary environment. P1 alone knows its target. P2 observes the current state and all previous controls. The two-step opponent predicts that P1 will repeat its last control, starting with zero. The two PPO opponents trained independently under the same simultaneous information pattern. Learner seeds are 0–4 and the frozen opponent seed is 1729.

## Held-out policy comparisons

| P1 policy | Worst cost ↓ | P1 goal distance ↓ | First posterior on true goal | p95 decision time (ms) |
| --- | ---: | ---: | ---: | ---: |
| Tree Riccati | -0.07534 | 0.00042 | 0.9992 | 1.49 |
| CAMS-MPC (adapted) | 0.00101 | 0.28848 | 0.7498 | 19.15 |
| Numerical saddle solver | -0.07547 | 0.00043 | 0.9992 | 2.25 |
| Public-belief PPO | -0.05422 | 0.24779 | 0.6056 | 0.25 |
| Recurrent adversarial RL | 2.29641 | 1.01547 | 0.7191 | 0.30 |
| Immediate revelation | -0.07536 | 0.00044 | 1.0000 | 1.44 |
| Type-independent signaling | -0.04330 | 0.62262 | 0.5850 | 1.58 |

Each policy faces five opponents on 100 shared test scenarios per seed. The worst cost is the highest opponent-specific mean within a seed, averaged across seeds. The mean paired Riccati-minus-CAMS difference is -0.07635 (95% paired seed-bootstrap interval -0.11949 to -0.03185). The largest test-set mean for Riccati occurs against myopic. Timing uses one CPU thread per process on an Apple M2 Pro, with training seeds evaluated in parallel.

## Information revealed by the first move

Across 500 initial state and training-seed pairs, every realized first control assigns over 99% posterior probability to the true goal. P2 receives that evidence after both first moves. Summing over both possible first commands and true types gives mean Bayes classification error 0.00085 and resolves 98.93% of prior entropy. Immediate revelation differs in episode cost by less than 0.001 in 99.88% of paired episodes. Learned signaling gives strictly lower cost in 43.64% and ties in 0.00%.

In the four-decision comparison, the paired cost change for re-solving versus retaining the initial tree is -0.000062 (95% interval -0.000155 to 0.000031). Both policies face the same disturbances.

17,500 test episodes, 5,250 validation episodes and 5,000 four-decision feedback episodes make up the primary evaluation.
Across all 500 seed–scenario pairs, the minimum first-branch action separation after clipping is 0.028 in normalized units. The command encoder changes zero first actions.

## Learning curves

A checkpoint meets the target if its worst-opponent validation cost is within 0.01 above the final Riccati policy from the same seed. Each checkpoint uses the same 30 scenarios per opponent.

| Updates | Tree Riccati | CAMS-MPC (adapted) | Numerical saddle solver | Public-belief PPO | Recurrent adversarial RL |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | -0.0420 | 2.3723 | -0.0422 | 2.1939 | 2.3025 |
| 1 | -0.0429 | 2.1939 | -0.0431 | 2.1627 | 2.1323 |
| 5 | -0.0484 | 1.7523 | -0.0485 | 1.9696 | 2.1355 |
| 10 | -0.0611 | 1.3976 | -0.0613 | 1.9674 | 2.1978 |
| 25 | -0.0671 | 0.8024 | -0.0674 | 1.5773 | 1.7898 |
| 50 | -0.0719 | 0.7007 | -0.0721 | 0.9014 | 1.2057 |
| 100 | -0.0729 | 0.6258 | -0.0730 | 0.3157 | 3.4190 |
| 300 | -0.0728 | 0.0068 | -0.0729 | 0.0212 | 0.2970 |
| 600 | — | 0.0132 | — | — | — |
| 1500 | — | 0.0374 | — | -0.0615 | 2.2721 |

With eight online refinements, one CAMS-MPC seed meets the validation target at 300 updates and none meet it at 1,500. With 32 refinements at 300 updates, one seed meets the cost target and all five exceed 50 ms. The numerical summary includes per-seed crossings, control errors, and sensitivity to the tolerance.

Tree Riccati has lower held-out worst-opponent cost than both PPO baselines in every training seed. The mean Riccati-minus-public-belief-PPO difference is -0.02111. Recurrent PPO varies substantially across seeds (worst-opponent costs 0.24 to 9.00). Immediate revelation achieves a marginally lower worst-opponent cost in every seed, by 0.000017 on average.

## Sensitivity to opponents, goals and priors

Resampling both training seeds and held-out scenarios gives a 95% interval of -0.11991 to -0.03039 for the Riccati-minus-CAMS difference. Each bootstrap resample retains the same opponent pool and recomputes the worst opponent for each policy.

| Held-out subset | Riccati minus CAMS worst cost |
| --- | ---: |
| type=0 | -0.07584 |
| type=1 | -0.07703 |
| prior=0.25 | -0.06420 |
| prior=0.5 | -0.07731 |
| prior=0.75 | -0.08694 |

The numerical inner solver is within the preselected 0.01 cost tolerance. Its mean p95 decision time is 2.25 ms, compared with 1.49 ms for Riccati. Both timings exclude the simulator and opponent. A cost difference against this finite opponent pool measures policy quality on the benchmark. The continuous-game minimax value is unknown.

## Recovery of the reference policy

First sampled update meeting the cost target at every subsequent measured checkpoint. A dash means the target was missed at the end of training. Action RMSE compares the type-conditional mean opening controls with the final Riccati policy on the same 30 validation scenarios.

| Policy | First sustained updates, seeds 0–4 | Final action RMSE |
| --- | --- | ---: |
| Tree Riccati | 50, 25, 10, 10, 25 | 0.0000 |
| CAMS-MPC (adapted) | 300, —, —, —, — | 0.4892 |
| Numerical saddle solver | 50, 25, 10, 10, 25 | 0.0038 |
| Public-belief PPO | —, 1,500, 1,500, 1,500, — | 0.6822 |
| Recurrent adversarial RL | —, —, —, —, — | 0.7578 |

A planner update collects four native exploration episodes. Each alternating PPO update collects sixteen episodes across both roles. The curves use the same held-out starts and opponents at each checkpoint.

## Data and reproduction

[Episode archive and file checksums](navigation-episodes.zip) · [35 trained policies and two frozen opponents](navigation-policies.zip) · [Seed-level results and policy probes](navigation.json) · [Replay gallery](navigation-replays.md)

Use the [experiment runner](https://github.com/ghimiremukesh/1sLQG/blob/codex/benchmark-experiments/EXPERIMENTS.md) with `--profile paper --task navigation` and seeds 0–4. The saved planner trees optimize the primal objective. The PPO baselines and frozen opponents train in simultaneous self-play.

```bash
unzip -q docs/results/navigation-episodes.zip -d runs/published-navigation
python -m oslqg_bench summarize runs/published-navigation/seed-*/test/*.json \
    --budget-ms 50 --cost-tolerance 0.01 --output runs/navigation-scores.json
```

To score the released weights on a fresh split, unzip `navigation-policies.zip` into `runs/navigation-policies` and run the evaluator from the experiment branch.

```bash
python -m oslqg_bench evaluate --checkpoint runs/navigation-policies/seed-0/policies/riccati.pt \
    --opponent-checkpoint runs/navigation-policies/pool-1729/ppo.pt \
    --opponent-checkpoint runs/navigation-policies/pool-1729/recurrent.pt \
    --start 1100000 --scenarios 100 --output runs/navigation-fresh.json
```
