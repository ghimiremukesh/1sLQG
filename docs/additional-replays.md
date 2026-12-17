# Additional replays

The [main experiments](../README.md#signaling-in-the-lq-games) evaluate full-horizon strategies. The examples below change the disturbance model or the opponent. Read their costs within each experiment.

## Homing with private weights and disturbances

In the nominal game, P1’s first move leaves P2 more uncertain about the upper target than the lower one. Both panels start at even odds.

![Private-weight homing for both targets from the same start.](assets/gallery/nominal.gif)

With velocity disturbances, the fixed tree and the re-solved tree produce similar trajectories. Watch the green curves on **move 8**. P2’s probability of the true target drops from about 71% to **17.5%** with the fixed tree and **44.8%** with re-solving. These two executions share the same target, draws and disturbances.

![On move 8 the two beliefs diverge despite similar paths. Both start with a 10% prior on the true goal.](assets/gallery/disturbed.gif)

Each replay covers ten 0.1 s moves. P2 averages replies on the active public tree. Across 1,600 paired trials, re-solving increased mean P1 cost by 0.381. [Homing results](hexner.md)

## Held-out simulator replays

Here P1 plans up to four moves ahead against fixed opponents. The scores measure episode cost against that pool. They do not estimate NashConv.

### Hidden-goal navigation

The two 25-move MPE2 clips use seed 0 and a two-step model-based opponent. The [move-23 example in the README](../README.md#signaling-in-four-simulator-derived-models) uses a full-horizon LQ policy and dual P2 feedback. The planning window, start and opponent all change, so the two examples cannot isolate a single cause of the timing difference.

Tree Riccati’s first control raises the posterior on the true goal above 99% across all 500 seed–scenario pairs. P2 can act on that signal on its second move. Against five fixed opponents, tree Riccati achieves lower worst-opponent cost than adapted CAMS-MPC in all five training seeds. The mean paired difference is -0.0764 (95% seed-bootstrap interval -0.1195 to -0.0318).

| Left goal, equal prior | Right goal, equal prior |
| --- | --- |
| ![P2 starts closer to both landmarks and the hidden goal is on the left](assets/navigation/1000084.gif) | ![P2 starts closer to both landmarks and the hidden goal is on the right](assets/navigation/1000041.gif) |

The uninformed player (red diamond) starts closer to **both** landmarks in these held-out episodes. On the left, P2 begins 0.54 units from the true goal and P1 begins 1.48 units away. On the right, those distances are 0.86 and 1.61. Gold marks the target for the viewer.

By update 50, each Riccati seed has a validation cost at most 0.01 above its final value and meets that target at every later checkpoint. At 1,500 updates, public-belief PPO meets that target in three seeds. The numerical saddle solver matches Riccati’s learning curve. On the Apple M2 Pro, its mean p95 decision time was 2.25 ms versus 1.49 ms for Riccati. Across all paired episodes, learned signaling had strictly lower cost than immediate revelation in 43.64% of cases.

![Held-out differences and validation learning curves under simultaneous play](assets/navigation-results.png)

[Navigation results, episode data and reproduction](results/navigation.md)

### Adversarial CartPole

The 50-move native replay starts at a different prior and uses a frozen recurrent opponent. The full-horizon LQ example starts at even odds against neural dual feedback. P1 knows how costly it is to apply force. For type 2, the penalty on squared force is four times that for type 1. In this held-out episode, Tree Riccati keeps the pole upright while the public probability of the true type falls from 75% to 37.3%.

![CartPole replay showing the pole angle, public belief in type 2 and simultaneous forces from both players](assets/cartpole.gif)

Training seed 0, scenario 1000000, recurrent opponent 1729. The replay shows two seconds of play at one-third speed with pauses at the endpoints. [Recorded trajectory](results/cartpole-replay.json) · [Render with `python tools/render_cartpole_replay.py`](../tools/render_cartpole_replay.py)
