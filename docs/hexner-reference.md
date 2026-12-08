# Homing game conventions

Both players observe the state and all controls from completed steps. Only P1 knows the private goal. The signaling tree solves P1’s primal problem. During simultaneous play, the reference opponent averages its branch-conditioned Riccati replies over all nodes compatible with the public history. P2 can react to a revealing control on the next decision.

## Hexner accuracy

All paths use the same one-second horizon, constant-acceleration dynamics, zero initial velocities, starting positions (−1, 0) and (1, 0), and targets (0, ±1). The learned policy and the complete-information game both use ten 0.1 s moves. In the complete-information game, each player tracks the true target from time zero with its discrete finite-horizon LQR gains.

The analytical curves are `gt_discrete.x1_paths` and `gt_discrete.x2_paths` on the adjoint notebook’s original 100-step grid. Its `t_k <= 0.5` rule first steers both players toward the true target at 0.51 s. In simultaneous play, learned P1 signals on the move starting at 0.50 s and P2 can first use the signal at 0.60 s. We draw the full analytical paths and compare positions at the eleven timestamps shared by both grids.

In `raw_arrays.npz`, each `type±1.0_` prefix identifies the true goal. `notebook_x1`, `notebook_x2`, `notebook_u1` and `notebook_u2` use `analytical_time` (101 states, 100 controls). `x_traj`, `u_traj`, `v_traj` and `belief_traj` hold the most likely learned path on `time` (11 states, 10 controls). The `complete_` arrays use the same ten moves. `analytical_indices_at_rollout_times` selects the reference positions used for the errors reported in the paper. [Arrays](../results/simultaneous/hexner/raw_arrays.npz) · [Checkpoint and grids](../results/simultaneous/hexner/run.json)

## Disturbed homing

P2 receives independent Gaussian velocity disturbances with standard deviation 0.5 in each planar coordinate per step. Both players observe the resulting state. Each fixed-tree and re-solving pair shares its initial condition, private goal, policy draws, and disturbance sequence. The comparison weights all eight scenario–type cells equally. Running costs use half-quadratic normalization. The planner includes the process-noise trace term and takes up to ten Adam steps at each re-solve. Nine subgame timings per episode exclude the initial solve shared by both policies.
