# Unilateral responses in the flight simulator

Fix the public reset, a distribution $m_{li}$ on complete label paths and types, and a deterministic P1 action for each child of a reached prefix, given the public history. Conditional on a label, the command cannot depend further on the type. Require that siblings be distinct **after** bounding the commands. Then a completed command identifies its label by induction, since both players know the law. Neither the current label nor the type can enter P2's current decision.

At prefix $h$, with public history $H_h$, write $v_h$ for the single P2 command. For each sibling $a$, obtain $u_{ha}$ from P1 at $H_h$ and run the native transition. Record $c_{hai}$, the effort on this move plus the terminal penalty only on move 30. For a fixed array of commands its unconditional contribution satisfies

$$
 D_h(v)=\sum_a\left(\sum_i m_{ha,i}c_{hai}+{\bf1}_{|ha|<30}D_{ha}(v)\right),\qquad
 m_{ha,i}=\sum_{l\succeq ha}m_{li}.
$$

Inductively a deterministic response induces just one reached public history for each prefix. Conversely any such array is executable by decoding past commands. A random response averages over deterministic plans. This argument uses deterministic resets and transitions given the public initial condition and commands. It does not apply if the simulator has additional private noise. For a fixed $v_h$ descendants can be improved independently after the split, but changing $v_h$ requires replaying all affected children. One cannot optimize a different $v_h$ for each child.

An independent computation sums the two type costs along every realized path with weights $m_{li}$. Compare this sum with $D_\varnothing$, check identical observations on shared prefixes and replay the winning proposal from reset. Any feasible maximum found is a lower bound on the supremum of the P1 cost against responses. Differences between attained costs are empirical. They do not certify an upper bound on the P1 strategy gap.

## Reference feedback

For the linear model let $P,q$ be the conditional continuation Hessian and slope at a child. At a leaf they are terminal coefficients averaged over its conditional type distribution. Set $B=[B_1,B_2]$, $H=\Delta t\,\mathrm{diag}(\bar R,-\bar S)+B^\top PB$, averaging effort coefficients at that child. Check the two diagonal blocks for strict convexity and concavity. The ordered solution on this edge is
$$
 [u;v]=Kx+k=-H^{-1}B^\top[PAx+q].
$$
Substitution gives $A^\top P(A+BK)$ and $A^\top(q+PBk)$ for the edge Hessian and slope. Average them over children with conditional probabilities. For execution use the first three rows on the actual observation, clip to the box and apply the binary encoder. The other rows describe an ordered internal solution. Only simultaneous commands enter the simulator. A fixed array of P1 commands used to reproduce a contact is a separate diagnostic and does not represent this feedback.

See [fixed-horizon flight](flight-history.md) for the native checks. All paths include 30 moves, including after physical contact.

## Nonlinear feedback in free flight

The controller starts from the public reset and the frozen joint signal law. At a reached history it reconstructs the attitude and angular velocity by replaying completed command pairs from the reset under the free-flight equations. It checks the resulting positions and velocities against the current public observation. A discrepancy invalidates this calculation. The controller receives neither the current opposing command nor simulator-private observations.

The conditional law weights the remaining paths by their joint probability given the prefix. The controller solves the remaining ordered game to move 30 from the observed state. The original trajectory initializes the solver. Both the physical stationarity and trajectory curvature checks apply again. A failed solve raises an error, including when the trajectory leaves the verified contact-free regime. The evaluation uses the current P1 commands, applies the same sibling encoder as the linear reference, and advances the native game with one shared current P2 command. A derivative along the training trajectory alone does not specify this policy.
