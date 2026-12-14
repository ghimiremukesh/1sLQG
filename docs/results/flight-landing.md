# Landing approach in PyBullet

**Archived pilot.** These records used an altitude cutoff and limited lookahead. They are excluded from the paper’s fixed-horizon evaluation. For current results and reproduction instructions see [simulator deviations](../simulator-curves.md). To reproduce this archived pilot use the code at commit bda64be.

Both drones approach the same private site. The two possible targets are (−0.65, 0.5, 0.85) and (0.65, 0.5, 0.85) m. Site 1 weights squared position errors by (1, 20, 1) and site 2 by (20, 1, 1). P1 minimizes its weighted squared error minus P2's, plus signed control effort. We score the approach at a fixed target altitude. The ten-move LQ landing example separately penalizes terminal velocity and targets ground level.

## Held-out policy comparisons

| P1 policy | Worst cost ↓ | First posterior on true site | P1 distance (m) | P2 distance (m) | Separation (m) | Early stops | p95 time (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tree Riccati | -0.61717 | 0.86328 | 0.19688 | 0.89498 | 0.86547 | 550 | 1.65 |
| Numerical saddle solver | -0.62358 | 0.86328 | 0.19608 | 0.89446 | 0.86490 | 550 | 3.11 |
| CAMS-MPC (adapted) | 38.42775 | 0.67672 | 2.22434 | 0.98644 | 2.29572 | 550 | 17.58 |
| Public-belief PPO | 28.78516 | 0.77900 | 1.89223 | 0.98055 | 2.05100 | 1,333 | 0.35 |
| Recurrent adversarial RL | 24.47433 | 0.85256 | 1.42289 | 0.90035 | 1.80173 | 1,093 | 0.39 |
| Immediate revelation | -0.70129 | 1.00000 | 0.16351 | 0.89387 | 0.88739 | 550 | 1.61 |
| Type-independent signaling | -0.26454 | 0.58500 | 0.74069 | 1.05569 | 0.70542 | 570 | 1.61 |

We average the largest opponent-specific mean cost in each of five training seeds. The distances are Euclidean. Each policy faces the same five opponents on 100 test scenarios per seed. All 2,500 episodes contribute to the distance, posterior and separation means. The [coupled flight](flight-bullet.md) and landing experiments share scenarios and initial conditions but each has its own trained policies and opponents. We compare policies within each game because the payoff changes.

With four moves of lookahead, Tree Riccati lowers worst-opponent cost relative to type-independent signaling. Immediate revelation lowers it further in every seed. The paired difference between learned and immediate signaling is +0.08412 (95% seed-bootstrap interval +0.05784 to +0.10614). The learned policy wins 915 of 2,500 paired episodes with zero ties. Both policies stop at the same decision in every pair. Each ends early in all 500 episodes against the recurrent opponent and 50 against the random opponent. The simulator stops when either drone drops below 0.12 m.

## Site-specific costs

The public-belief PPO opponent gives the highest mean cost in four seeds for Tree Riccati and all five for immediate revelation. Both policies complete all 30 decisions in each of their 500 episodes against PPO. We hold this opponent fixed to separate the effects of the two weighted errors and control effort. The following changes subtract immediate revelation from learned signaling. P2's error enters the total with a minus sign.

| Site | Pairs | Δ P1 weighted error | Δ P2 weighted error | Δ signed effort | Δ cost |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 285 | +0.05335 | +0.14448 | +0.01688 | -0.07425 |
| 2 | 215 | +0.01339 | -0.25847 | +0.00761 | +0.27947 |
| All | 500 | +0.03617 | -0.02879 | +0.01290 | +0.07785 |

At the first site the increase in P2's weighted error exceeds the combined increase in P1's error and signed control effort. At the second site P1 becomes less accurate while P2 becomes more accurate. The loss at the second site outweighs the gain at the first. The change of +0.07785 against this one opponent differs from +0.08412 for the worst opponent because the recurrent opponent gives Tree Riccati its highest mean cost in one seed.

## Decision time and fixed-tree comparison

The numerical saddle solver improves worst-opponent cost by 0.00641, within the absolute tolerance of 0.01. Both methods meet the 50 ms budget in each seed. The numerical solver takes 1.90 times as long at the 95th percentile on average (95% seed-bootstrap interval 1.80 to 2.00). We time each policy separately on one CPU thread of an Apple M1 Pro.

In the separate four-decision experiment with matched disturbances to P2's commands, re-solving changes worst-opponent cost by +0.00105 (95% interval −0.00529 to +0.01233). These 5,000 episodes are separate from the 17,500 held-out and 5,250 validation episodes.

## Reproduction

The [report](flight-landing.json) records the archive hashes, frozen checkpoints, main and fixed-tree scores, and paired intervals. The [episode archive](flight-landing-episodes.zip) contains the three splits. We trained the [37 policies and opponents](flight-landing-policies.zip) at revision `087a37f` using the [benchmark protocol](../../EXPERIMENTS.md).

From the repository root, use the recorded episodes to recover the physical measurements and aggregate reports.

```bash
python experiments/flight_results.py docs/results/flight-landing.json
out=$(mktemp -d)
python -m zipfile -e docs/results/flight-landing-episodes.zip "$out"
for split in test fixed; do
    python -m oslqg_bench summarize "$out"/seed-*/"$split"/*.json \
        --budget-ms 50 --cost-tolerance 0.01 --output "$out/$split.json"
done
```

With the flight simulator installed, the following command replays the 500 pairs against PPO, checks every cost against the archived episode and reconstructs the site-specific terms. It leaves the original decision times untouched.

```bash
python -m experiments.landing_costs docs/results/flight-landing.json \
    --output runs/landing-costs.json
```
