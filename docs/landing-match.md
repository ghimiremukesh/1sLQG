# Learning the signaling probabilities in nominal landing

We use the ten-move nominal landing game with two private targets, type-dependent terminal weights and unrestricted accelerations. Both methods use the same 1,024 paths and the same five initial logit arrays. The joint optimizer starts at the Riccati saddle commands for each array. Both train in the ordered game, in which P2 sees the current branch. In evaluation a fresh P2 best response must choose one action per completed history.

## Partial disclosure

An informed drone can head toward its site immediately, wait until a fixed move, or choose when to disclose based on what has happened so far. In all these cases the uninformed drone starts with an equal chance of either site and learns nothing until it can identify the site. The optimal such rule in the primal game reveals immediately. Its cost is 0.234449. Partial disclosure gives a lower cost, 0.151912 averaged over the five encoded tree policies at 2,000 updates. A separate response certifies that the primal optimum is at least 0.15186889.

### Reading Figure 1

[The top view](assets/landing-disclosure.png) shows horizontal motion. Site A is at (−1, −1) and site B at (1, 1). The ellipses show equal costs for horizontal position error. At A the y error has 20 times the weight of the x error. B reverses the weights.

We group histories by the actual first acceleration because the two branch labels can switch between runs. For each site and opening, panel b averages P1’s path over all 512 continuations with their conditional probabilities, then over the five seeds. We omit the downward opening at B from panel b because its probability given B is below 0.00014 in every run. Panel c includes both sites for each opening.

With equal priors, the probability of B after a rightward opening is 89.1%. Panel c measures a different quantity. It shows the fraction of the prior variance removed, averaged within each opening. A rightward opening removes 61% of the variance. This stays near 61% through move 7 and reaches 89.4% on move 8. A downward opening removes over 99.9% on the first move. Weighting the two curves by their opening probabilities in each seed recovers the average over all histories.

Panel d counts concealed moves. Zero means immediate disclosure and ten means the site stays hidden. The diamond shares the cost axis but has no fixed disclosure time.

### Comparison with all disclosure times

Proposition 7.1 has a direct proof independent of training. P1 chooses the first of two opening accelerations with probability 4/5 at site 1 and 1/5 at site 2. It reveals the site on move 2 after the first acceleration and on move 8 after the other. Run `python -m experiments.landing_disclosure` to verify both strict inequalities at the nominal weights using rational arithmetic. The same strategy costs 0.225760 in the primal game and −0.288279 in simultaneous play. The [full-tree replay](../tests/test_disclosure_schedule.py) checks both costs with the observed accelerations. Appendix B.2 proves that this policy still beats the entire class when the tracking and effort weights change sufficiently little.

After training, we also evaluate each frozen P1 against a P2 that sees only past controls. The following table uses raw costs in both columns. A lower cost favors P1.

| P1 | P2 sees the current action | P2 sees past actions only |
| --- | ---: | ---: |
| Tree Riccati, 2,000 updates | 0.151912 | −0.289081 |
| Reference used to bound the simultaneous value | 0.394741 | −0.521855 |

The ranking reverses because a move of response delay is substantial on this grid. Learning the primal solution more precisely need not improve the simultaneous score. Even in simultaneous play, however, the learned strategy beats every choice of disclosure time that leaves the prior unchanged until full revelation. The best cost in that class lies between −0.274173 and −0.274172.

[The reference pair](../experiments/landing_pair.py) and [the disclosure comparison](../experiments/landing_disclosure.py) use rational arithmetic. The time-dependent lower bound permits private randomization and adaptation to past controls. Appendix B.2 proves that the two sites remain equally likely given the disclosure time and the preceding controls. The files check the resulting quadratic inequalities.

## Learning the controls jointly

![P1 one-sided exploitability upper bounds by update and update time in ten-move landing, against a simultaneous best response](assets/landing-match.png)

Lines show means and shading spans five seeds. The two Adam curves use the default command step and the best of eight command steps at 20 seconds. The logit step is fixed. For the horizontal lines we solve each tracking problem again. Among fixed disclosure times, revealing on move 7 gives the smallest gap in simultaneous play (0.2636). Smaller values favor P1. We subtract the certified lower endpoint −0.52185453018 from the simultaneous response cost. The value interval is narrower than 1e−8. This measures the informed policy alone.

| Method | 2,000 updates | About 20 s | Seconds to 2,000 | Peak process MiB |
| --- | ---: | ---: | ---: | ---: |
| Tree Riccati | 0.2328 | 0.2343 | 119.7 | 323 |
| Joint Adam, default | 0.7131 | 0.6971 | 5.19 | 284 |
| Immediate disclosure | 0.6969 | 0.6969 | — | — |
| Pooling | 1.1155 | 1.1155 | — | — |

Tree Riccati learns 4,092 logit entries. Joint Adam also updates 12,276 commands by descent for P1 and ascent for its training opponent. These are stored scalars, including redundant logit offsets. The default step is 0.03. Both methods optimize the same primal objective. The P2 commands in this calculation serve only to train P1. We train the deployed P2 [separately](cams-comparison.md#pair-exploitability-at-the-final-checkpoint).

Varying Adam's command step while keeping its logit step fixed gives the following means. Both columns score the same five frozen P1 strategies per row, at the first checkpoint at or after 20 seconds.

| Command step | Primal cost | Simultaneous gap B − V, upper bound |
| ---: | ---: | ---: |
| 0.003 | 0.6608 | 1.1172 |
| 0.01 | 0.2544 | 0.7168 |
| 0.03 | 0.2347 | 0.6971 |
| 0.1 | 0.2670 | 0.6143 |
| 0.3 | 0.2181 | 0.3023 |
| 0.5 | 0.2122 | 0.2887 |
| 1 | 0.1775 | 0.2460 |
| 3 | 0.6426 | 0.8200 |

We selected the command step on these same five seeds. At step size 1, joint Adam reached a mean primal cost of 0.1775 in 20 seconds. Tree Riccati cost less on every seed and averaged 0.1527. Under simultaneous evaluation the two means are closer. Adam gave a lower gap on one seed at step size 1 and two seeds at step size 0.3. For the separate CAMS-MPC experiments see [the paired comparison](cams-comparison.md).

At the last time sample, a best guess of the type from the first action has mean error 6.28% for tree Riccati, 0.000169% for default joint Adam and 6.15% for joint Adam with command step 1. With the uniform prior this is half the sum over signals of the smaller of the two type-conditional probabilities. The saved opening distributions are in each row's `opening` field.

The players drive separate vehicles, so the trained P1 controls can be tabulated along each label path independently of P2. Both methods separate nearby actions with the same encoder. Tree feedback can correct for past encoding shifts. Executing its commands as a table instead changed the score by at most 0.000029 across the saved checkpoints.

Measurements use an Apple M1 Pro with five concurrent single-threaded seed processes. Each seed alternates which primary method runs first by seed parity. The clock sums wall time inside optimizer updates, excluding initialization, checkpoint copies and scoring. Each time marker uses the first completed update at or above the target. The final observations occurred between 20 and 20.075 seconds. Reported memory is the process high-water mark before scoring. The result concerns this game and optimization protocol.

## Reproduction

From the repository root with the locked environment active, redraw the plot from [saved records](../results/simultaneous/landing-match) and print the endpoints.

~~~sh
mkdir -p runs
python -m experiments.landing_pair
python -m experiments.landing_disclosure
python -m experiments.disclosure_schedule landing
python -m experiments.landing_study --grid
python -m experiments.landing_report results/simultaneous/landing-match runs/comparison.pdf
python -m pytest -q tests/test_landing_match.py tests/test_disclosure_schedule.py
~~~

The study reads all 90 saved endpoints across the two budgets, five seeds, tree Riccati and eight Adam step sizes. It checks each seed against its saved simultaneous response. The plot uses the full training records, including intermediate steps.

For fresh training and a replay of every checkpoint, use a new output directory.

~~~sh
bash scripts/landing_match.sh runs/fresh-match
~~~

The script saves parameters and response costs for each seed and writes comparison.pdf. Timed checkpoints depend on hardware. The [training code](../experiments/landing_match.py) checks equality of the initial ordered costs. The tests check the envelope gradient and ensure that changing the optimizer's P2 commands cannot change evaluation.
