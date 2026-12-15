# Time and accuracy on four LQ games

![P1 gap bounds over time](cams_cost.png)

Medians over five independent training seeds. Upper and lower refer to bounds on P1 one-sided exploitability. Setup includes JIT or warm-up. Process peak includes the framework. The long-grid lower bounds include evaluation uncertainty as described in the [protocol](../../../docs/cams-comparison.md).

| Game | Method | Setup (s) | Train (s) | Updates | ms/update | Peak MiB | Final bound |
|---|---|---:|---:|---:|---:|---:|---:|
| Hexner | Riccati | 0.52 | 20.02 | 720 | 27.80 | 294 | upper 0.0001027 |
| Hexner | CAMS-MPC | 3.48 | 20.00 | 2805 | 7.13 | 508 | lower 0.001563 |
| Hexner | Sampled CAMS-MPC | 3.35 | 20.00 | 6970 | 2.87 | 500 | lower 0.001121 |
| Drone landing | Riccati | 0.71 | 20.03 | 363 | 55.20 | 312 | upper 0.234 |
| Drone landing | CAMS-MPC | 3.97 | 20.00 | 2398 | 8.34 | 545 | lower 2021 |
| Drone landing | Sampled CAMS-MPC | 3.98 | 20.00 | 5978 | 3.35 | 529 | lower 2055 |
| Coupled flight | Riccati | 0.69 | 0.25 | 300 | 0.83 | 277 | upper 0.000142 |
| Coupled flight | Sampled CAMS-MPC | 7.67 | 20.01 | 1880 | 10.64 | 748 | lower 0.02192 |
| TwoArmLift | Riccati | 0.50 | 0.25 | 300 | 0.83 | 278 | upper 2.207e-08 |
| TwoArmLift | Sampled CAMS-MPC | 7.50 | 20.01 | 1808 | 11.07 | 800 | lower 2.001 |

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
| Hexner | CAMS-MPC | 1/5 | 1/5 | 1/5 | 5/5 | 5/5 |
| Hexner | Sampled CAMS-MPC | 1/5 | 2/5 | 2/5 | 5/5 | 5/5 |
| Drone landing | CAMS-MPC | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 |
| Drone landing | Sampled CAMS-MPC | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 |
| Coupled flight | Sampled CAMS-MPC | 0/5 | 0/5 | 5/5 | 5/5 | 5/5 |
| TwoArmLift | Sampled CAMS-MPC | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 |
