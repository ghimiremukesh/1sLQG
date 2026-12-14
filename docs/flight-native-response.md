# Unilateral responses in the flight simulator

Fix the public reset, a distribution $m_{li}$ on complete label paths and types, and a deterministic P1 action for each child of a reached prefix, given the public history. Conditional on a label, the command cannot depend further on the type. Require that siblings be distinct **after** bounding the commands. Then a completed command identifies its label by induction, since both players know the law. Neither the current label nor the type can enter P2's current decision.

At prefix $h$, with public history $H_h$, write $v_h$ for the single P2 command. For each sibling $a$, obtain $u_{ha}$ from P1 at $H_h$ and run the native transition. Record $c_{hai}$, the effort on this move plus the terminal penalty exactly when the altitude guard fires or the horizon expires. For a fixed array of commands its unconditional contribution satisfies

$$
 D_h(v)=\sum_a\left(\sum_i m_{ha,i}c_{hai}+{\bf1}_{ha\text{ continues}}D_{ha}(v)\right),\qquad
 m_{ha,i}=\sum_{l\succeq ha}m_{li}.
$$

Inductively a deterministic response induces just one reached public history for each live prefix. Conversely any such array is executable by decoding past commands, including when different paths stop together. A random response averages over deterministic plans. This argument uses deterministic resets and transitions given the public initial condition and commands. It does not apply if the simulator has additional private noise. For a fixed $v_h$ descendants can be improved independently after the split, but changing $v_h$ requires replaying all affected children. One cannot optimize a different $v_h$ for each child.

An independent computation sums the two type costs along every realized path with weights $m_{li}$. Compare this sum with $D_\varnothing$, check identical observations on shared prefixes and replay the winning proposal from reset. Any feasible maximum found is a lower bound on the supremum of the P1 cost against responses. Differences between attained costs are empirical. They do not certify an upper bound on the P1 strategy gap.

## Reference feedback

For the linear model let $P,q$ be the conditional continuation Hessian and slope at a child. At a leaf they are terminal coefficients averaged over its conditional type distribution. Set $B=[B_1,B_2]$, $H=\Delta t\,\mathrm{diag}(\bar R,-\bar S)+B^\top PB$, averaging effort coefficients at that child. Check the two diagonal blocks for strict convexity and concavity. The ordered solution on this edge is
$$
 [u;v]=Kx+k=-H^{-1}B^\top[PAx+q].
$$
Substitution gives $A^\top P(A+BK)$ and $A^\top(q+PBk)$ for the edge Hessian and slope. Average them over children with conditional probabilities. For execution use the first three rows on the actual observation, clip to the box and apply the binary encoder. The other rows describe an ordered internal solution. Only simultaneous commands enter the simulator. A fixed array of P1 commands used to reproduce a contact is a separate diagnostic and does not represent this feedback.

## Internal checks

Run the checks in the flight environment described in [the stopping derivation](flight-stopped-tree.md).

```sh
python -m pytest -q tests/test_flight_response.py
python -m experiments.flight_response_audit runs/flight-response
python -m experiments.flight_response_replay runs/flight-response
```

The audit uses one reset and three complete paths. It holds the law fixed while varying the response. It checks Riccati feedback and three diagnostic command arrays from local solves. A diagnostic array prescribes P1 commands at prefixes reached in that solve. If a deviation keeps play alive beyond such a prefix, Riccati feedback supplies the missing continuation from the actual state. This convention only completes the test policies.

For each of the two games every policy faces the same fourteen starts. The first three average each local candidate's internal responses over siblings, with zero where that candidate has stopped. Two starts use zero commands or vertical descent. The remaining nine replace each candidate's vertical commands by three common settings. Starting from the largest attained cost, try both signs of sixty perturbations with projection onto the physical box. Perturb every component independently or apply a common perturbation on a block of moves. Cycle over scales between 0.002 and 1 and retain the largest cost including the initial responses. Repeat for two random seeds and check each winner from reset. Each search stores all scores, lengths, decision-time contact counts and the winning actions and states. Contacts between decision times can escape this count. The simulator still includes their effects on the trajectory. The last command independently decodes recorded actions, replays the winning responses for each type and checks for contacts after every physics step.

This checks response timing, evaluation and sensitivity to deviations. It does not train a signal or estimate the performance of a learned policy on held-out games.
