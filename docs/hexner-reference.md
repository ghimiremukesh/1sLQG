# Homing game conventions

Both players observe the state and all controls from completed steps. Only P1 knows the private goal. The signaling tree solves P1’s primal problem. During simultaneous play, the reference opponent averages its branch-conditioned Riccati replies over all nodes compatible with the public history. P2 can react to a revealing control on the next decision.

## Hexner accuracy

All paths use the adjoint checkpoint’s ten 0.1 s moves, the same constant-acceleration dynamics, zero initial velocities, starting positions (−1, 0) and (1, 0), and targets (0, ±1). In the complete-information game, each player tracks the true target from time zero with its discrete finite-horizon LQR gains. The cost separates across players, so these two tracking solutions give the complete-information equilibrium.

The analytical curves are `gt_discrete.x1_paths` and `gt_discrete.x2_paths` from the notebook’s discrete Riccati solution. With `t_k <= 0.5`, both players track the midpoint on the move starting at 0.5 s and first steer toward the true target at 0.6 s. In the learned rollout, P1’s control on the move starting at 0.5 s reveals the goal. P2 can first use it at 0.6 s.

In `raw_arrays.npz`, each `type±1.0_` prefix identifies the true goal. `notebook_x1`, `notebook_x2`, `notebook_u1` and `notebook_u2` hold the analytical states and controls. `x_traj`, `u_traj`, `v_traj` and `belief_traj` hold the most likely learned path. `complete_` identifies the corresponding complete-information equilibrium. [Arrays](../results/simultaneous/hexner/raw_arrays.npz) · [Checkpoint and grid](../results/simultaneous/hexner/run.json)

## Disturbed homing

P2 receives independent Gaussian velocity disturbances with standard deviation 0.5 in each planar coordinate per step. Both players observe the resulting state. Each fixed-tree and re-solving pair shares its initial condition, private goal, policy draws, and disturbance sequence. The comparison weights all eight scenario–type cells equally. Running costs use half-quadratic normalization. The planner includes the process-noise trace term and takes up to ten Adam steps at each re-solve. Nine subgame timings per episode exclude the initial solve shared by both policies.
