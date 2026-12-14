# What changes when the optimizer only learns signals?

We use the ten-move nominal landing game with two private targets, type-dependent terminal weights and unrestricted accelerations. Both methods use the same 1,024 paths and the same five initial logit arrays. The joint optimizer starts at the Riccati saddle commands for each array. Both train in the ordered game, in which P2 sees the current branch. In evaluation a fresh P2 best response must choose one action per completed history.

![P1 one-sided exploitability upper bounds by update and update time in ten-move landing, against a simultaneous best response](assets/landing-match.png)

Lines show means and shading spans five seeds. Smaller values favor P1. We subtract the certified lower endpoint −0.52185453018 from the simultaneous response cost. The value interval is narrower than 1e−8. This measures the informed policy alone.

| Method | 2,000 updates | About 20 s | Seconds to 2,000 | Peak process MiB |
| --- | ---: | ---: | ---: | ---: |
| Tree Riccati | 0.2328 | 0.2343 | 119.7 | 323 |
| Joint Adam | 0.7131 | 0.6971 | 5.19 | 284 |
| Immediate disclosure | 0.6969 | 0.6969 | — | — |
| Pooling | 1.1155 | 1.1155 | — | — |

Tree Riccati learns 4,092 logit entries. Joint Adam additionally updates 12,276 command entries by descent for P1 and ascent for P2. These are stored scalars, including redundant logit offsets. We use step size 0.03. With command step sizes 0.01 and 0.003, keeping the logit step fixed, the joint method gives 0.7168 and 1.1172 at about 20 seconds. This direct baseline implements a joint optimization on this tree. It does not reproduce the CAMS-MPC software. Pooling and immediate disclosure fix the signal law and solve the controls analytically.

At the last time sample, a best guess of the type from the first action has mean error 6.28% for tree Riccati and 0.000169% for default joint Adam. With the uniform prior this is half the sum over signals of the smaller of the two type-conditional probabilities. The saved opening distributions are in each row's `opening` field.

The players drive separate vehicles, so the trained P1 controls can be tabulated along each label path independently of P2. Both methods separate nearby actions with the same encoder. Tree feedback can correct for past encoding shifts. Executing its commands as a table instead changed the score by at most 0.000029 across the saved checkpoints.

Measurements use an Apple M1 Pro with five concurrent single-threaded seed processes. Each seed alternates which primary method runs first by seed parity. The clock sums wall time inside optimizer updates, excluding initialization, checkpoint copies and scoring. Each time marker uses the first completed update at or above the target. The final observations occurred between 20 and 20.075 seconds. Reported memory is the process high-water mark before scoring. The result concerns this game and optimization protocol.

## Reproduction

From the repository root with the locked environment active, redraw the plot from [saved records](../results/simultaneous/landing-match) and print the endpoints.

~~~sh
mkdir -p runs
python -m experiments.landing_pair
python -m experiments.landing_report results/simultaneous/landing-match runs/comparison.pdf
python -m pytest -q tests/test_landing_match.py
~~~

For fresh training and a replay of every checkpoint, use a new output directory.

~~~sh
bash scripts/landing_match.sh runs/fresh-match
~~~

The script saves parameters and response costs for each seed and writes comparison.pdf. Timed checkpoints depend on hardware. The [training code](../experiments/landing_match.py) checks equality of the initial ordered costs. The tests check the envelope gradient and ensure that changing the optimizer's P2 commands cannot change evaluation.
