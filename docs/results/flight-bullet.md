# Coupled flight in PyBullet

**Archived pilot.** These records used an altitude cutoff and limited lookahead. They are excluded from the paper’s fixed-horizon evaluation. For current results and reproduction instructions see [simulator deviations](../simulator-curves.md). To reproduce this archived pilot use the code at commit bda64be.

P1 knows its destination. The other drone tries to stay close to P1. The terminal cost is P1's squared distance to the destination minus 0.35 times the squared separation. Both drones act simultaneously every 0.1 s. We apply the terminal cost after 30 decisions or when either drone drops below 0.12 m, whichever comes first.

## Held-out policy comparisons

| P1 policy | Worst cost ↓ | P1 distance (m) | P2 distance (m) | Separation (m) | First posterior on true goal | Early stops | p95 time (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tree Riccati | 0.00320 | 0.36605 | 0.81855 | 1.12086 | 0.99993 | 265 | 1.66 |
| Numerical saddle solver | 0.00244 | 0.36659 | 0.81832 | 1.12109 | 0.99993 | 265 | 3.40 |
| CAMS-MPC (adapted) | 4.85440 | 2.32962 | 1.01600 | 2.66002 | 0.91697 | 258 | 17.20 |
| Public-belief PPO | 2.37590 | 1.21334 | 0.97545 | 1.72426 | 0.87869 | 547 | 0.43 |
| Recurrent adversarial RL | -0.08504 | 0.34090 | 0.94482 | 1.00571 | 0.92718 | 268 | 0.49 |
| Immediate revelation | 0.00318 | 0.36605 | 0.81854 | 1.12086 | 1.00000 | 265 | 1.70 |
| Type-independent signaling | 0.35297 | 0.64074 | 0.95953 | 1.01426 | 0.58500 | 375 | 1.78 |

Each method faces the same five opponents on 100 scenarios for each of five seeds. We report the maximum opponent-specific mean cost within each seed, then average over seeds. Distances to P1's destination, separation and posterior probability average over all 2,500 episodes per method. Early stops count only episodes ending before decision 30. We retain all episodes in the cost estimate.

The two-step opponent gives Tree Riccati its highest mean cost in every seed. Recurrent RL incurs a larger mean squared goal error against this opponent (0.06034 vs. 0.02266 m²) but also achieves greater mean squared separation (0.52610 vs. 0.15125 m²). The separation term outweighs the increase in error. Recurrent RL achieves the lowest worst-opponent cost. Giving the opponents equal weight reverses the ordering of these two policies, with costs of −0.60555 for Tree Riccati and −0.49950 for recurrent RL.

Tree Riccati reveals almost immediately with four moves of lookahead. Its worst-opponent cost exceeds immediate revelation by 0.0000135 (95% paired seed-bootstrap interval 0.0000058 to 0.0000220). The numerical solver lowers the cost by 0.00076. Both solvers meet the 50 ms budget at comparable cost under the 0.01 absolute tolerance. The mean of the five ratios of numerical to Riccati p95 decision times is 2.07 (95% interval 1.84 to 2.25). Evaluation used one CPU thread on an Apple M1 Pro, one run at a time.

## Fixed-tree comparison

A separate four-decision experiment pairs the initial tree and re-solving under identical disturbances to P2's commands. Re-solving changes worst-opponent cost by −0.0000128 (95% interval −0.0000401 to 0.0000147). The interval includes zero. These 5,000 episodes are separate from the 17,500 full-length test episodes and 5,250 validation episodes.

## Reproduction

The [report](flight-bullet.json) records the frozen policy and opponent hashes, archive hashes, costs, timings and paired intervals. The [episode archive](flight-bullet-episodes.zip) includes all three splits. The [policy archive](flight-bullet-policies.zip) contains all 37 Phoenix checkpoints and their SHA-256 manifest. We trained at revision `087a37f` and evaluated the saved policies with the [paper protocol](../../EXPERIMENTS.md). The landing comparison uses its own payoff and checkpoints.

Run from the repository root to recover the physical measurements and both reports without retraining. Use a fresh output directory.

```bash
python experiments/flight_results.py docs/results/flight-bullet.json
out=$(mktemp -d)
python -m zipfile -e docs/results/flight-bullet-episodes.zip "$out"
for split in test fixed; do
    python -m oslqg_bench summarize "$out"/seed-*/"$split"/*.json \
        --budget-ms 50 --cost-tolerance 0.01 --output "$out/$split.json"
done
```
