# Time and accuracy on four LQ games

![P1 gap bounds over time](cams_cost.png)

Medians over five independent training seeds. Upper and lower refer to bounds on P1 one-sided exploitability. Setup includes JIT or warm-up. Process peak includes the framework. The long-grid lower bounds include evaluation uncertainty as described in the [protocol](../../../docs/cams-comparison.md).

Flight and TwoArmLift use the scalar reduction. In flight the initial Riccati upper bound is below the final sampled CAMS-MPC lower bound. In TwoArmLift an unrestricted yaw deviation gives infinite cost against every bounded P1. This is a property of the policy class. The finite search scores in the JSON files are feasible deviations only.

| Game | Method | Setup (s) | Train (s) | Updates | ms/update | Peak MiB | Initial P1 | Final P1 |
|---|---|---:|---:|---:|---:|---:|---:|
| Hexner | Tree Riccati | 0.52 | 20.02 | 720 | 27.80 | 294 | upper 0.436 | upper 1.03e-4 |
| Hexner | CAMS-MPC | 8.53 | 20.00 | 1617 | 12.37 | 521 | lower 1.43 | lower 0.24 |
| Hexner | Sampled CAMS-MPC | 4.72 | 20.00 | 3903 | 5.13 | 492 | lower 1.43 | lower 0.191 |
| Drone landing | Tree Riccati | 0.71 | 20.03 | 363 | 55.20 | 312 | upper 1.11 | upper 0.235 |
| Drone landing | CAMS-MPC | 10.86 | 20.01 | 1460 | 13.70 | 569 | lower 75.4 | lower 9.31 |
| Drone landing | Sampled CAMS-MPC | 5.60 | 20.00 | 3696 | 5.41 | 497 | lower 75.4 | lower 20.1 |
| Coupled flight | Scalar Riccati | 0.69 | 0.25 | 300 | 0.83 | 277 | upper 0.0127 | upper 1.42e-4 |
| Coupled flight | Sampled CAMS-MPC | 7.67 | 20.01 | 1880 | 10.64 | 748 | lower 0.971 | lower 0.0219 |
| TwoArmLift | Scalar Riccati | 0.50 | 0.25 | 300 | 0.83 | 278 | upper 3.16e-4 | upper 2.21e-8 |
| TwoArmLift | Sampled CAMS-MPC | 7.50 | 20.01 | 1808 | 11.07 | 800 | +∞ | +∞ |

## First recorded upper bound at or below each tolerance

Tree Riccati only. Each entry gives the count out of five and median optimizer seconds among hits. Zero means the initial checkpoint already met the target. The two tightest tolerances were added after checking the TwoArmLift initialization.

| Game | 0.25 | 0.1 | 0.01 | 0.0001 | 1e-06 |
|---|---|---|---|---|---|
| Hexner | 5/5 in 0.325 s | 5/5 in 1.02 s | 5/5 in 5.02 s | 2/5 in 20 s | 0/5 |
| Drone landing | 5/5 in 10 s | 0/5 | 0/5 | 0/5 | 0/5 |
| Coupled flight | 5/5 in 0 s | 5/5 in 0 s | 5/5 in 0.0255 s | 0/5 | 0/5 |
| TwoArmLift | 5/5 in 0 s | 5/5 in 0 s | 5/5 in 0 s | 5/5 in 0.0104 s | 5/5 in 0.0256 s |

## Runs ruled out at every measured checkpoint

Number of CAMS runs whose P1 gap lower bound exceeded each tolerance at every saved checkpoint. The remaining runs are unresolved. A small lower bound cannot certify that a policy reached the tolerance. No claim is made about iterates between checkpoints.

| Game | Method | 0.25 | 0.1 | 0.01 | 0.0001 | 1e-06 |
|---|---|---|---|---|---|---|
| Hexner | CAMS-MPC | 2/5 | 5/5 | 5/5 | 5/5 | 5/5 |
| Hexner | Sampled CAMS-MPC | 0/5 | 5/5 | 5/5 | 5/5 | 5/5 |
| Drone landing | CAMS-MPC | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 |
| Drone landing | Sampled CAMS-MPC | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 |
| Coupled flight | Sampled CAMS-MPC | 0/5 | 0/5 | 5/5 | 5/5 | 5/5 |
| TwoArmLift | Sampled CAMS-MPC | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 |

## Paired strategies

![Pair exploitability for both solvers](cams_dual.png)

![Unilateral gaps and their average](cams_gaps.png)

[Per-seed deviations, NashConv and exploitability](deviations.csv) · [Interpretation of the estimates](../../../docs/cams-comparison.md#unilateral-deviations)

Each method computes its own P2. See the [protocol and paired bounds](../../../docs/cams-comparison.md#pair-exploitability-at-the-final-checkpoint) for the timing conventions and the landing interval.

We sum every joint path for Hexner and landing in the table and curves. The CSV marks each joint cost as enumerated or sampled. Enumerating a pair does not make the deviations best responses.
