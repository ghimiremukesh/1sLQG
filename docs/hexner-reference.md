# Homing game conventions

Both players observe the state and all controls from completed steps. Only P1 knows the private goal. The signaling tree solves P1’s primal problem. During simultaneous play, the reference opponent averages its branch-conditioned Riccati replies over all nodes compatible with the public history. P2 can react to a revealing control on the next decision.

## Hexner accuracy

All paths use the adjoint checkpoint’s ten 0.1 s moves, the same constant-acceleration dynamics, zero initial velocities, starting positions (−1, 0) and (1, 0), and targets (0, ±1). In the complete-information game, each player tracks the true target from time zero with its discrete finite-horizon LQR gains. The cost separates across players, so these two tracking solutions give the complete-information equilibrium.

For the incomplete-information reference, we use the notebook’s discrete LQR gains. P1 tracks the prior mean target until a switch, then tracks the true target. P2 tracks the mean target given the controls observed before its move. We score all ten switch times and pooling throughout under the equal prior. The best switch begins at 0.5 s. This comparison measures agreement with the best policy in that family. The learned policy selects its own branches.

In `raw_arrays.npz`, unprefixed policy fields after `type±1.0_` contain the most likely learned path. `switch_` holds the lowest-cost single-switch reference and `complete_` the complete-information equilibrium. `switch_cost` gives the cost for each switch, with pooling throughout in the last entry. The `notebook_x1`, `notebook_x2`, `notebook_u1` and `notebook_u2` fields preserve the notebook’s discrete reference evaluated on the checkpoint grid. Its `t <= 0.5` convention first changes the control at 0.6 s. `notebook_public_` applies that same P1 control sequence with P2 responding one move later. [Arrays](../results/simultaneous/hexner/raw_arrays.npz) · [Checkpoint and grid](../results/simultaneous/hexner/run.json)

## Disturbed homing

P2 receives independent Gaussian velocity disturbances with standard deviation 0.5 in each planar coordinate per step. Both players observe the resulting state. Each fixed-tree and re-solving pair shares its initial condition, private goal, policy draws, and disturbance sequence. The comparison weights all eight scenario–type cells equally. Running costs use half-quadratic normalization. The planner includes the process-noise trace term and takes up to ten Adam steps at each re-solve. Nine subgame timings per episode exclude the initial solve shared by both policies.
