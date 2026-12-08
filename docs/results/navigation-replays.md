# Hidden-goal navigation replays

Choose a public prior and compare the two possible true goals. Each of the three starting geometries has six examples. The teal circle is informed P1, the rust diamond is P2, and the gold square identifies the goal for the viewer. The bars show P2’s public posterior after each simultaneous move. All clips use the seed-0 tree Riccati policy and the same two-step model-based opponent.

[Browse the animated pairs](https://ghimiremukesh.github.io/1sLQG/replays.html) · [Play as P2](https://ghimiremukesh.github.io/1sLQG/)

Sixteen examples come from the 100-scenario test split. Two further seeded rollouts illustrate a right true goal with a 75% prior on the left, one for each player having a head start to both goals. The aggregate results use the original 100 scenarios.

## P2 closer to both landmarks

| Prior (left / right) | Left true goal | Right true goal |
| --- | --- | --- |
| 50 / 50 | [1000084](../assets/navigation/1000084.gif) | [1000041](../assets/navigation/1000041.gif) |
| 75 / 25 | [1000075](../assets/navigation/1000075.gif) | [2000001](../assets/navigation/2000001.gif) · additional rollout |
| 25 / 75 | [1000044](../assets/navigation/1000044.gif) | [1000005](../assets/navigation/1000005.gif) |

## P1 closer to both landmarks

| Prior (left / right) | Left true goal | Right true goal |
| --- | --- | --- |
| 50 / 50 | [1000082](../assets/navigation/1000082.gif) | [1000017](../assets/navigation/1000017.gif) |
| 75 / 25 | [1000025](../assets/navigation/1000025.gif) | [2000171](../assets/navigation/2000171.gif) · additional rollout |
| 25 / 75 | [1000063](../assets/navigation/1000063.gif) | [1000000](../assets/navigation/1000000.gif) |

## Each player closer to a different landmark

| Prior (left / right) | Left true goal | Right true goal |
| --- | --- | --- |
| 50 / 50 | [1000094](../assets/navigation/1000094.gif) | [1000071](../assets/navigation/1000071.gif) |
| 75 / 25 | [1000098](../assets/navigation/1000098.gif) | [1000051](../assets/navigation/1000051.gif) |
| 25 / 75 | [1000001](../assets/navigation/1000001.gif) | [1000083](../assets/navigation/1000083.gif) |

The original test split contains 19 P2 head starts, 18 P1 head starts and 63 split starts under these distance comparisons. Each player starts closer to the realized goal in exactly 50 scenarios. Across five training seeds and all 19 P2 head starts, P1’s first command raises the probability of the true goal above 99.71%. [Aggregate evaluation](navigation.md)

An additional equal-prior test replay shows P1 approaching from below while P2 travels along the line between landmarks. [Scenario 1000032](../assets/navigation/1000032.gif)

## Reproduction

The [trace bundle](navigation-replays.json) contains all 25 decisions of each episode, the checkpoint hash, and the case index. Scenario IDs 2000001 and 2000171 identify the two additional rollouts. The other scenarios occur in the [published episode archive](navigation-episodes.zip). To render the GIFs, run `python tools/render_navigation_replays.py`. To reproduce an episode with the seed-0 checkpoint, pass its scenario ID as `--start`.

```bash
python -m oslqg_bench evaluate \
    --checkpoint runs/suite/paper/navigation/seed-0/policies/riccati.pt \
    --start 1000001 --scenarios 1 --opponents myopic --trace \
    --output runs/navigation-1000001.json
```
