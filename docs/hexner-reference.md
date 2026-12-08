# Homing game conventions

Both players observe the state and all controls from completed steps. Only P1 knows the private goal. The signaling tree solves P1’s primal problem. During simultaneous play, the reference opponent averages its branch-conditioned Riccati replies over all nodes compatible with the public history. P2 can react to a revealing control on the next decision.

## Hexner accuracy

All plotted paths use ten simultaneous 0.1 s moves, constant-acceleration dynamics, zero initial velocities, starting positions (−1, 0) and (1, 0), and equally likely targets (0, ±1). In the complete-information game, each player tracks the true target from time zero with its discrete finite-horizon LQR gains.

For the analytical solution, let `D(j,s)` be player j's minimum vertical tracking cost for a unit target revealed before move s. P1 can act on an increment in the posterior mean one move before P2 can use it. Orthogonality of posterior increments bounds the expected cost difference from below by the smallest `D(1,s) − D(2,s+1)`, including zero for a goal that stays private. Revealing the target at the minimizing move attains this bound. Here the minimum occurs at move 5 (time 0.50 s), and P2 first uses the signal at move 6 (0.60 s). The checkpoint learns its signaling policy independently. [Analytical controls](../tools/hexner_reference.py)

In continuous time, P2 can react arbitrarily soon after the paths separate. With these weights, the analytical switch is at $1-(3\sqrt{0.025\cdot 0.1})^{1/3}\approx0.46867$ s. The notebook's numerical continuous-time Riccati calculation estimates 0.480 s with 100 steps and 0.470 s with 1,000 steps.

In `raw_arrays.npz`, each `type±1.0_` prefix identifies the true goal. The learned `x_traj`, `u_traj`, `v_traj` and `belief_traj` use `time` (11 states, 10 controls). The `analytical_` and `complete_` trajectories use the same grid. For notebook reproduction, `notebook_x1`, `notebook_x2`, `notebook_u1` and `notebook_u2` preserve `gt_discrete` on its original 100-step grid (`analytical_time`). That calculation sets the switch to 0.50 s and first uses the goal for both players at 0.51 s. [Arrays](../results/simultaneous/hexner/raw_arrays.npz) · [Checkpoint and grids](../results/simultaneous/hexner/run.json)

## Disturbed homing

P2 receives independent Gaussian velocity disturbances with standard deviation 0.5 in each planar coordinate per step. Both players observe the resulting state. Each fixed-tree and re-solving pair shares its initial condition, private goal, policy draws, and disturbance sequence. The comparison weights all eight scenario–type cells equally. Running costs use half-quadratic normalization. The planner includes the process-noise trace term and takes up to ten Adam steps at each re-solve. Nine subgame timings per episode exclude the initial solve shared by both policies.
