# Bounded control and a simultaneous response in navigation

Both agents independently follow the same two-dimensional linear dynamics with public controls in the unit box. The only state cost is the difference of their squared terminal tracking errors. The fixed signaling tree gives a distribution of labels for each type. It is chosen before play. Given a completed history and the initial state, P1's observations of P2's motion cannot change its own optimal tracking law on this fixed tree. This permits a global response calculation against the encoded policy without giving P2 its current draw.

## Projected coordinates

Project the current position and velocity to the terminal position that would result from zero future controls. The projected position $y$ then evolves as $y^+=y+h_k a$, with
$$h_k=0.2(1-0.75^{24-k}),\qquad k=0,\ldots,24.$$
This follows by propagating the velocity increment $0.5a$ into each of the remaining position increments of length $0.1$. In particular, the final command still costs effort although $h_{24}=0$.

Fix a coordinate and let $m_l>0$ be leaf reach and $t_l$ the conditional mean target there. For either agent, subtract the conditional target variance (a constant for this fixed law) from its positive tracking cost. The remaining problem is
$$
 \min_{|a_e|\le1}\sum_l m_l r_l(a)^2 + \rho\sum_e m_e a_e^2,\qquad
 r_l=y_0-t_l+\sum_{k=0}^{24}h_k a_{e(l,k)} .
$$
Here $\rho=\tau R/2$ or $\tau S/2$, $m_e$ is the total reach of all leaves using this command, and all controls at different times have different indices. For P1 and the ordered primal response the index uses the prefix of length $k+1$. In simultaneous play P2 can use only the prefix of length $k$. The encoded P1 action permits inference of the completed prefix. The opponent cannot influence P1's state or its branch distribution. Any pure response can be represented by one command per completed prefix because all past commands and states are determined there. Randomizing over responses cannot increase the maximum. P2 minimizes its own positive tracking cost because this cost is subtracted.

## Convex dual problem

For each command take the conditional mean $\bar z_e=\sum_{l\ni e}m_lz_l/m_e$. Write $s_e=h_k\bar z_e/\rho$, $c(s)=\operatorname{clip}(s,-1,1)$ and $H(s)=s c(s)-c(s)^2/2$. Introducing $r_l^2=\sup_{z_l}(2z_lr_l-z_l^2)$ and minimizing over the box gives the feasible commands $a_e=-c(s_e)$ and the lower bound
$$
 D(z)=-2\Phi(z),\qquad
 \Phi(z)=\sum_l m_l(z_l^2/2-(y_0-t_l)z_l)+\sum_e m_e\rho H(s_e).
$$
For the associated commands the upper minus lower value equals
$$
 P(a(z))-D(z)=\sum_l m_l(r_l(a(z))-z_l)^2.
$$
Indeed the commands minimize the linearized terminal loss plus quadratic effort. Subtracting this same expression leaves exactly the squared error of the terminal tangent. No smoothness at active-set changes is needed. Both bounds use the same target variance when restoring the original problem.

The weighted gradient of $\Phi$ is $z-r(a(z))$. In coordinates $\sqrt{m_l}z_l$, the generalized Hessian is the identity plus the sum over free commands of $(h_k^2/\rho)d_e d_e^\top$, where $d_{e,l}=1_{l\ni e}\sqrt{m_l/m_e}$. It is uniformly positive definite. For each decision level the $d_e$ have disjoint supports. Thus its condition number is at most $1+\sum_k h_k^2/\rho$, independent of tiny positive reaches. Newton updates with a descent line search use this matrix. Two leaves share commands only up to their common prefix (one additional move for simultaneous P2), so each matrix entry is obtained from a single prefix sum.

At the unique physical optimum the envelope gradient with respect to a path/type mass is the realized typewise path cost. Restore the target variance before computing this derivative. If the encoded P1 path cost is $C_1$ and the positive P2 tracking optimum lies in $[D,P]$, its simultaneous worst cost lies in $[C_1-P,C_1-D]$ in exact arithmetic. This brackets the best response against this fixed policy, without providing the value of the original game. Numerical roundoff must be accounted for separately. The argument does not cover collision forces, coupled terminal penalties, or signaling that changes as a function of P2's actions.

## Reproduction

From the repository root in a Python 3.12 environment with the locked packages, MPE2 1.2.0 and the optional control dependencies, run

```sh
python -m pytest -q tests/test_navigation_box.py
bash scripts/navigation_control.sh runs/navigation-reproduction 6
```

Supply a fresh output directory and the maximum number of concurrent workers. Each training worker uses one Torch thread. The [published summaries](../results/simultaneous/navigation-control) contain the seed means, information profiles, paired differences, case-level final costs and constraint checks. To redraw the figure alone, run

```sh
python -m experiments.navigation_box_figure results/simultaneous/navigation-control/summary.json navigation_control.pdf
```

The two networks for each seed 0 through 4 start from identical parameters and use the same batches. They take the physical state and prior as inputs, use two 64-unit SiLU hidden layers and output separate conditional binary logits for each initialized history and type. The initial output biases favor label zero by 3 log units. All 25 levels are present. As for [CartPole](primal-control.md), a first child always continues and a second continues with independent probability 0.03. The remaining symmetric subtrees execute a single action per move. The resulting trees have 78, 41, 26, 30 and 26 leaves. This search can miss asymmetric solutions.

Training uses four fresh draws per update with independent uniform initial positions in $[-1,1]^2$, zero initial velocities and first-type priors sampled uniformly from 0.25, 0.5 and 0.75. We use Adam with learning rate 0.001, gradient norm clipping at one, and double precision. The primary endpoint is 5,000 updates. A separate stability check restarts Adam at 0.0001 with a cosine decay to 0.000001 for 1,000 additional updates of batch size eight. Validation uses seeds 900000–900015 and evaluation uses 1200000–1200099. Each checkpoint is checked against stored validation costs. The analytical disclosure time is computed only during evaluation. For each policy we integrate over types and paths and replay every path in the simulator.

The `swap` records exchange the bounded and clipped tracking laws at fixed signal probabilities. In each case feedback is recomputed for the entire remaining horizon from the realized state. The costs include separation with threshold 0.001. The information curves give one minus the expected posterior variance divided by the prior variance after each move. The reported intervals use the 2.5 and 97.5 percentiles of 10,000 paired resamples of the five training seeds and 100 scenarios independently. The repeated training seeds share scenarios. Timing covers training updates only, and memory is the process peak resident set size. Both depend on the machine and worker scheduling.

At the primary endpoint the mean cost falls from −0.14840 to −0.17934. Two LQ seeds reveal on move 22 and three on move 23. The latter is the unconstrained primal optimum. Executing that analytical policy with clipping costs −0.13730. The constrained game value remains unknown.
