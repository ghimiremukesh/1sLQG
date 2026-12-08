# Homing game conventions

Both players observe the state and all controls from completed steps. Only P1 knows the private goal. The signaling tree solves P1’s primal problem. During simultaneous play, the reference opponent averages its branch-conditioned Riccati replies over all nodes compatible with the public history. P2 can react to a revealing control on the next decision.

## Hexner accuracy

We use ten stages and compare P1’s most likely trajectory for each type with the continuous-time analytical paths. The fifth joint step ends at the analytical revelation time of 0.5 s. The arrays include positions, velocities, both players’ controls, posteriors, and analytical paths. [Measured trajectories](../results/simultaneous/hexner/raw_arrays.npz)

## Disturbed homing

P2 receives independent Gaussian velocity disturbances with standard deviation 0.5 in each planar coordinate per step. Both players observe the resulting state. Each fixed-tree and re-solving pair shares its initial condition, private goal, policy draws, and disturbance sequence. The comparison weights all eight scenario–type cells equally. Running costs use half-quadratic normalization. The planner includes the process-noise trace term and takes up to ten Adam steps at each re-solve. Nine subgame timings per episode exclude the initial solve shared by both policies.
