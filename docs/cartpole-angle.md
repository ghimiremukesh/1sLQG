# Nonlinear planning at larger pole angles

At six times the original angle range, nonlinear planning lowered mean cost by **0.0405%** relative to planning with the simulator's discrete linearization. The reduction was almost unchanged when both planners had to disclose the type on move one. The measured difference is small and can be reproduced without learning a signaling rule.

| Signaling rule | Paired cases | Nonlinear mean cost | Linearized mean cost | Reduction | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| Learned, five seeds | 320 | 0.051119455 | 0.051140143 | 0.04045% | [0.02443%, 0.05469%] |
| Immediate disclosure | 64 | 0.051122964 | 0.051143649 | 0.04044% | [0.02428%, 0.05462%] |

The nonlinear cost was lower in 286 of 320 learned pairs and 60 of 64 immediate-disclosure pairs. For every seed, the initial nonlinear solve reached a command bound on 25 of the 64 starts. The linearized solve reached a bound on 24. The [per-case records](../results/simultaneous/cartpole-control/angle.csv) include both response scores, optimizer status, active bounds and replay errors. The [summary](../results/simultaneous/cartpole-control/angle.json) gives the individual seed effects.

## Scope and design

This exploratory test reuses the 64 held-out starts and priors. We multiply only the initial pole angle by six, expanding its sampling range from ±0.05 to ±0.30 radians. Both planners enforce the same command box. Each uses its own final network from the original 5,000 training updates, without further training. The fixed disclosure comparison removes that difference between the signaling rules.

We chose a range with complete initial solves before scoring. The [coverage check](../results/simultaneous/cartpole-control/angle-screen.json) records numerical failures at nearby settings. With all four state coordinates quadrupled, three of 320 seed and start pairs lost positive path mass in both planners. At seven times the original angle alone, two pairs lost positive path mass and one additional nonlinear solve reached its iteration limit. All 320 pairs passed at six times the angle. We kept every case at the selected scale. These results do not establish performance outside this range.

The original simultaneous game has 50 moves of 0.04 seconds. Each player uses commands in [−1, 1]. P1 clips commands before encoding with a separation threshold of 0.001 and replans through the original terminal time. P2 chooses one disturbance per completed history, shared across P1's current labels. Both planners face the same two disturbance initializations and up to 40 evaluations per initialization. Of 1,536 searches, 28 missed the optimizer's stopping criterion. We kept the highest feasible cost found for each policy and case. Scores from the two starts differed by at most 4.45 × 10⁻¹⁶. Independent PyBullet replay of all 1,472,640 transitions gave maximum state and cost errors below 5 × 10⁻¹⁶.

The reduction is the difference of the paired means divided by the linearized mean. Each of 10,000 bootstrap replicates resamples starts and, for learned policies, training seeds independently while preserving the method pairing. The intervals describe variation conditional on the selected range and search procedure. Each attained cost lower-bounds the worst cost of its policy. The differences do not bound differences between exact worst costs.

## Reproduction

Run the [tests](../tests/test_cartpole_angle.py) from the repository root with the control extra and C and C++17 compilers installed. They reconstruct both estimates, reject incomplete or corrupted records and repeat a saturated 50-move attack for each planner.

```sh
python -m pytest -q tests/test_cartpole_angle.py
```

For a fresh run, use the CartPole simulator environment with safe-control-gym and PyBullet. The [evaluation](../experiments/cartpole_angle.py) accepts the training directory produced by [the original experiment](../scripts/cartpole_control.sh). If starting without weights, the following commands train only the ten networks needed here. Use fresh directories.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for arm in native tangent; do
  for seed in 0 1 2 3 4; do
    python -m experiments.cartpole_amortized runs/angle-net "$arm" "$seed"
  done
done
python -m experiments.cartpole_angle runs/angle-net runs/angle-check --workers 4
```

The output directory contains the screening results, recorded trajectories, independent simulator checks and the three files linked above.
