# Hidden-goal navigation replays

Each row pairs two held-out MPE2 Simple Adversary episodes with the same prior and different true goals. The teal circle is P1. The rust diamond is P2. The gold square shows the private goal to the viewer. P2 sees P1’s command before responding, and the bars show the public posterior after that command. The animation pauses at the start, after the first command, and at the end.

All eight episodes use the same seed-0 tree Riccati policy and two-step model-based opponent. We selected starting positions that show distinct approaches to the landmarks. The [aggregate evaluation](navigation.md) covers all 100 test scenarios and five training seeds.

## When the uninformed player starts closer

P2 starts closer to both candidate landmarks in 19 of the 100 test scenarios, P1 starts closer to both in 18, and each player starts closer to a different landmark in 63. Each player starts closer to the realized goal in exactly 50 scenarios. Across five training seeds and all 19 P2-favored starts, observing P1’s first command raises the probability of the true goal above 99.71%. Distances below are to the true goal in world units.

| True goal on the left | True goal on the right |
| --- | --- |
| **Scenario 1000084.** Equal prior. P2 starts 0.54 units from the true goal and P1 starts 1.48 units away. | **Scenario 1000041.** Equal prior. P2 starts 0.86 units from the true goal and P1 starts 1.61 units away. |
| ![P2 has the shorter approach to either landmark and the left is the true goal](../assets/navigation/1000084.gif) | ![P2 starts between the landmarks while P1 approaches the right goal from below](../assets/navigation/1000041.gif) |

## Priors and split starts

| True goal on the left | True goal on the right |
| --- | --- |
| **25% prior on left.** P1 starts beside the right landmark while P2 is already beside the left one. | **25% prior on left.** P1 has a short approach. P2 crosses from the far lower-left corner. |
| ![P1 crosses from the right landmark to the unlikely left goal](../assets/navigation/1000001.gif) | ![P2 crosses the arena toward the likely right goal](../assets/navigation/1000000.gif) |
| **50% prior on left.** P1 approaches from below while P2 travels along the line between landmarks. | **50% prior on left.** Both start in the lower-left corner and move diagonally to the right goal. |
| ![The two agents approach the left goal from different directions](../assets/navigation/1000032.gif) | ![Both agents travel across the arena to the right goal](../assets/navigation/1000017.gif) |
| **75% prior on left.** P1 starts below both landmarks. P2 starts above and beyond the right landmark. | **75% prior on left.** P1 starts above the right goal while P2 starts beneath the initially favored left landmark. |
| ![P1 and P2 reach the favored left goal from opposite sides of the landmark line](../assets/navigation/1000098.gif) | ![P2 updates its belief and moves from the left side toward the right goal](../assets/navigation/1000051.gif) |

## Reproduce the animations

The [eight traces](navigation-replays.json) contain the initial states, public beliefs, actions and stage costs for all 25 decisions. Scenario IDs and reset seeds match the [published episode archive](navigation-episodes.zip). To render the GIFs from the repository root, run `python tools/render_navigation_replays.py`. To reproduce a trace in MPE2 with the seed-0 checkpoint, pass the scenario printed on the animation as `--start`.

```bash
python -m oslqg_bench evaluate \
    --checkpoint runs/suite/paper/navigation/seed-0/policies/riccati.pt \
    --start 1000001 --scenarios 1 --opponents myopic --trace \
    --output runs/navigation-1000001.json
```
