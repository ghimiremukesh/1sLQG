# Terminal events on a signaling tree

## Fixed laws and realized costs

Each slot is one 0.1 s transition, including all ten native controller calls. We allocate a full 30-move binary history for every leaf. One edge is a prefix including the current P1 label. Let the root have index 0 and write $p(e)$ for the parent index. The joint mass of leaf $l$ and type $i$ is $m_{li}$. An edge has potential mass $m_{ei}=\sum_{l\succeq e}m_{li}$ even if its parent turns out to be terminal. This convention allows the time of termination to depend on the actions.

At a live node form $x_e=f(x_{p(e)},u_e,v_{\pi(e)})$. Here $\pi(e)=e$ in the ordered primal solve. For a simultaneous deviation against a fixed observable P1 law, $\pi(e)=p(e)$, so all current children share a single command. Use this indexing only if the labels are inferable from the completed public history. P1 may depend on earlier P2 actions. A pure collection of commands on the resulting tree represents an execution. Optimizing a single open-loop collection against another collection in general does **not** solve the sequential game.

Mark an edge terminal if either new altitude is strictly below 0.12 m or the move is the thirtieth. Drop all its descendants from this execution. With $E$ the executed edges and $T$ the terminal edges,
$$
 J=\sum_{e\in E}\sum_i m_{ei} \left[r_i(u_e,v_{\pi(e)}) + {\bf1}_{e\in T}g_i(x_e)\right].
$$
The terminal edges partition the full paths. Equivalently $J=\sum_{li}m_{li}C_{li}$ with $C_{li}$ the corresponding prefix cost including its terminal term once. This follows by interchanging the leaf and edge sums. In particular $C_{li}$ is also the unconstrained partial derivative in the masses at fixed actions, and two leaves below the same terminal edge have identical derivative for each type. Gradients of logits strictly below a stopped edge vanish. Effort at the stopping move is paid and effort after it is zero.

## Adjoint calculation

On a fixed execution pattern where the transitions are smooth, let $a_e=\sum_i m_{ei}g_{i,x}(x_e)$ at a terminal edge. Sweep the tree in reverse order, initializing all other costates and control derivatives to zero. For each executed edge perform
$$
 G^u_e=\sum_i m_{ei}r_{i,u}+f_u^\top a_e,\qquad
 G^v_{\pi(e)}\mathrel{+}=\sum_i m_{ei}r_{i,v}+f_v^\top a_e,\qquad
 a_{p(e)}\mathrel{+}=f_x^\top a_e.
$$
These equations follow by substituting $dx_e=f_x dx_{p(e)}+f_u du_e+f_v dv_{\pi(e)}$ into $dJ$ on each edge. With a differentiable P1 state feedback $u_e(x_{p(e)})$, add $(D_x u_e)^\top G^u_e$ to the parent. With strictly causal dependence on P2's action history apply the transpose of that causal map to $G^u$ instead. An action encoder must be differentiated on its actual smooth branch. No derivative through an instantaneous change in which labels are observable is claimed.

## Boundary and independent checks

Let $b_{ei}$ be the altitude of vehicle $i$ at an executed edge minus the threshold. On a chosen stopping pattern require both $b_{ei}\ge0$ on each nonterminal edge. A stopping edge before the horizon requires at least one strictly negative $b_{ei}$. For fixed terminal vehicle and a positive interior margin $\eta$ a candidate can be sought with $b_{ei}\le-\eta$. A closed problem with $b_{ei}\le0$ can include a spurious terminal state exactly at equality. Always evaluate the strict test on the actual rollout. Reducing $\eta$ probes possible nonattainment. For a weighted sum of guard functions, seed the corresponding altitude costates with those weights and perform the same reverse sweep without payoff derivatives. Since guards are independent of the masses at fixed controls, the local value envelope still uses $C_{li}$ on a differentiable stationary branch satisfying the fixed-pattern constrained KKT equations. The active guard multipliers matter for control derivatives and stationarity. Across competing stopping patterns the value need not be differentiable. Solving only the stationary equations of the no-stop pattern can miss finite deviations.

Use the original headless engine to check complete stopped and surviving histories, including all substeps and the full terminal cost. The differentiable transition is valid in free flight. Contact trajectories require direct simulation and cannot be counted as verified smooth derivatives. The empirical best response must retain feasible contact deviations. Test an inactive path, a mixed stopped and surviving tree, siblings that share a P2 command, variations in post-stop probabilities, the strict boundary convention, native finite differences and a contact counterexample. These are internal checks.

## A local solve on a realized stopping pattern

For the ordered primal history let $l$ now index *distinct realized* terminal edges, with total reach $w_l$ and conditional terminal payoff $g_l$. Group the controls on all live edges into $a$, P1 first and P2 second within an edge. At a nominal trajectory linearize the terminal positions as $Y=b+La$. The $6$ by $6$ block $L_{le}$ is zero unless $e$ precedes or equals $l$. On the path it is the product of subsequent state Jacobians, projected onto positions, times the edge command Jacobian. Between contacts the physical map for each player's vehicle is independent of the other player's commands. The terminal quadratic can still couple both vehicles.

Write $S=\mathrm{diag}(I_3,-I_3)$, $Q_l,q_l$ for the conditional position quadratic in the half-Hessian convention and $D_e=w_e\tau\,\mathrm{diag}(R,S_{\rm effort})$. Let $W$ repeat each terminal reach six times. On a local pattern with no active earlier survival constraints, let $A$ index the altitude coordinates that bind the terminal trigger constraint $Y_j\le t_j=0.12-\eta$. Their multipliers are measured in conditional cost units and use the minimization sign for each player's own problem. Then
$$
 z_l=S(Q_lY_l+q_l)+\mu_l,\qquad
 a(z)=\operatorname{clip}(-D^{-1}L^\top Wz,-1,1).
$$
Indeed the signed gradient of the stage costs is $Da$, and the vehicle separation permits moving the maximizing sign through the transpose of the position map. A nonnegative multiplier enters with positive sign for an upper bound. A stationary point with correct bound signs satisfies these equations and conversely. Rows outside $A$ have residual $z_j-[S(QY+q)]_j$. Rows in $A$ instead have residual $t_j-Y_j$ and the recovered multiplier must be nonnegative. With $P$ the diagonal free-command mask, $dY/dz=-M$ for $M=LPD^{-1}L^\top W$. The Newton matrix has rows of $I+SQM$ outside $A$ and rows of $M$ on $A$. This solves the linearized plant exactly if the residual vanishes. Recompute both the trajectory and $L$ after changing controls, since omitting the dynamics Hessian from the direction does not remove it from the actual optimality conditions. Check final signed projected stationarity directly by the adjoint with the guard multiplier seed $+w_l\mu_j$ for P1 or $-w_l\mu_j$ for P2.

A trigger pattern must come from the game or a feasible test rollout. The equality rows are a candidate active set, not a rule requiring a particular terminal move. The solver must flag a changed or invalid pattern, a negative multiplier, binding earlier survival constraints, failure of convergence or a discrepancy on native replay. A finite menu of patterns yields local candidates only. Their comparison must respect causality. Solving a different P1 command sequence for each future P2 stopping decision and taking the best value for P1 would give the player information that it does not have. A stationary trajectory alone is insufficient for training or security claims.

## Independent smooth checks

On a fixed live tree, let player $j$ vary only its own command vector. Keep the opponent's controls fixed. Differentiate the signed conditional payoff by the projected terminal Jacobian and add the signed effort gradient. The inequality Jacobian for a terminal trigger is minus the corresponding row of this same matrix when the constraint is written as nonnegative slack. This gives independent one-player constrained optimizations in the separable landing payoff on a fixed pattern. In the coupled problem these serve as conditional checks only. A successful line search or a small step in this calculation does not establish stationarity at an internal saturation kink. Inspect one-sided derivatives there.

## Acceleration saturation inside a move

At controller tick $j$ the normalized component of requested acceleration is $b=\operatorname{clip}(a_d-v_d,-1,1)$. At a switch with sign $s\in\{-1,1\}$ write $\sigma=s(a_d-v_d)-1$. Locally $b=s+s\min(\sigma,0)$. Use the saturated side $b=s$ as the smooth extension for this component and impose $\sigma=0$. The extension is only an equation solver. The candidate is evaluated with the original clip.

Append the zero-valued switch equations to the output vector, their Jacobian rows to $L$, the reach of the relevant edge to $W$, and a conditional multiplier $\theta_j$ to $z$. Those residuals are $-\sigma$, so their Newton rows are again rows of $M$. Let $\gamma_j$ be the partial derivative in the substituted $b$ of the signed physical payoff plus the weighted altitude and switch equations, divided by the reach of the edge. A necessary check for a regular minimum along this switch is
$$s\gamma_j\le \theta_j\le 0.$$
Indeed, when $\sigma$ increases from zero the signed derivative contribution after elimination of the smooth stationarity equation is $-\theta_j$. For a decrease it is $s\gamma_j-\theta_j$. The latter must be nonpositive. The sign of each player's payoff has already been incorporated. This calculation assumes that each switch can be varied in either direction on the feasible tangent space. With dependent active gradients no sufficiency or uniqueness is inferred. The stationarity residual is calculated for the augmented equations. An ordinary smooth gradient evaluated at the switch can be nonzero.

Check the multipliers independently by propagating the transpose of the state and guard Jacobians from the terminal positions, including all later switches. Root commands equal to a box endpoint at the reset velocity have only one feasible side. These ties must use the derivative from within the command box. The calculation does not certify a global saddle, exclude other event patterns or differentiate through a contact impulse.

We can stabilize the local step by adding a diagonal term $\kappa D(a-a_{\rm old})$ to the signed stationarity equation of the linearized solve. This replaces the projected argument by $(\kappa a_{\rm old}-D^{-1}L^\top Wz)/(1+\kappa)$ and divides $M$ by $1+\kappa$. The added term vanishes at a fixed point. Check final stationarity against the original unregularized equations. To initialize the guard multipliers near a candidate we fit the free-coordinate control equations by least squares with all other position slopes set by the observed terminal cost. This initialization has no effect on the stationarity criteria.

## Running the checks

Use the locked Python environment with CasADi and the headless flight dependencies from the simulator installation script. The original checks used gym-pybullet-drones 2.2.0 with pybullet-arm64 3.2.8. From the repository root run

```sh
python -m pytest -q tests/test_flight_transition.py tests/test_flight_stopped.py tests/test_flight_pattern.py
python -m experiments.flight_contact_audit runs/flight-contact/audit.json
```

The first command checks the dynamics, both information patterns, derivatives, a local terminal solve and the native replay gate. An optional dependency missing at test time can cause skips. The contact audit perturbs a full path in both players' commands solely to check numerical sensitivity. It repeats the original commands between perturbations and records the returned costs, contacts observed at decision times and actual lengths. It is neither a unilateral deviation nor a benchmark score. Small differences in the physical engine or initial commands may change contact outcomes.

The tests cover the common full horizon and two observed stopping patterns under each payoff. They initialize an active set by conditional constrained optimization, then solve the joint first-order equations. An initialization may reach its iteration limit. The joint residual, one-sided multiplier signs and independent replay remain separate checks. Only the exact controller with physical clipping is used on replay. The ordered examples include contacts that must fail verification of their free-flight models. No sample is dropped from the tests. Do not use a free-flight objective for a policy with failed verification. Contact responses need native scoring. Whether the inner game is solved also depends on sequential optimality against alternative responses and terminal events. None of these local checks supplies a simultaneous strategy gap.
