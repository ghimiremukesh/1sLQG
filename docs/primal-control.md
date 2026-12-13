# Differentiating the primal tree under control bounds

For the fixed conditional signaling law at a root, let $m_{ei}$ be the joint probability of reaching nonempty prefix $e$ with type $i$. Ancestor masses are sums of descendant masses. The probabilities are unchanged when the inner controls vary. Solve one control pair $(u_e,v_e)$ per edge for the primal order. At the execution and evaluation stage P2 has only completed public observations. In particular, the $v_e$ computed by this layer is an internal optimizing variable, never an implementable simultaneous policy.

Use dynamics equality $f(x_{parent},u_e,v_e)-x_e=0$ for every edge and Lagrangian
$$
\mathcal L=\sum_e\left(\sum_i m_{ei}[\tau\ell_i(u_e,v_e)+1_{|e|=K}g_i(x_e)]+\lambda_e^\top(f(x_{parent},u_e,v_e)-x_e)\right).
$$
Every control component is within the physical box. Write $s=1$ for a minimizing and $s=-1$ for a maximizing control. At a bound require $s\partial_c\mathcal L>0$ at the lower endpoint or $s\partial_c\mathcal L<0$ at the upper endpoint for strict complementarity. At all other coordinates require stationarity. In a fixed active set $A$, remaining variables $F$ satisfy
$$
D_m y_A=0,\qquad \mathcal L_{FF}D_m y_F=-\mathcal L_{Fm},\qquad D_m V=\mathcal L_m.
$$
Compose with the original conditional probability map for the signaling gradient. These formulas require differentiable dynamics, interior nonbinding coordinates, strict complementarity, a nonsingular free Jacobian and locally unchanged labels. The value derivative follows by stationarity and fixed active bounds. Linear solves with the same Jacobian give feedback derivatives with respect to the initial state.

For local saddle verification, compose each child value Hessian with the transition Jacobian, include the dynamics Hessian weighted by the costate, and test the positive minimizing and negative maximizing free blocks separately. Schur elimination gives the local value Hessian and local feedback derivatives. Summing these contributions over siblings gives the Hessian at their parent since weights were included at each stage. Branchwise induction recovers the original primal Bellman recursion for a linear plant with inactive bounds. A stacked open-loop Hessian test alone would be inappropriate in a feedback game. No statement about global optimality in a nonlinear or constrained game follows.

Verification must include every command of the prescribed game, with nontrivial shared prefixes and unequal posterior probabilities. Check all physical controls and values in the inactive LQ limit, finite differences of fixed-active solutions and their values, feedback on perturbed states, activity transitions, failures at ambiguous bounds or termination surfaces, and a native headless simulator replay. A few supplied trees suffice for these unit tests only. Training still needs a signaling law and an executable policy under off-path deviations. No receding horizon is introduced.

## Solver interface and validation

Install the control dependency with `uv sync --extra control` in a new
environment. The optional headless simulator check additionally requires
the CartPole environment from the simulator installation script. Then run
`python -m pytest -q tests/test_primal_control.py`. Check the skip count
if the simulator dependencies are unavailable.

`PrimalControl` in `oslqg_bench.lq.primal_control` requires one distinct
binary label sequence per leaf and all scheduled decisions on each
path. Given fixed positive path reach, `solve` returns the KKT variables,
the derivatives of the value and all variables with respect to the
initial state and masses, the active set, and the minimum separation
between raw sibling actions. An invalid local saddle or an ambiguous
active set raises an error. The projected Newton residual is scaled by
reach for the primal control and state equations. The Newton direction
uses the original symmetric KKT matrix. Dynamics feasibility is always
measured in physical units.

`differentiable_solve` connects this solve to double-precision Torch
computations of the path masses. It returns the unencoded objective and
KKT variables. Its backward pass provides first derivatives only.
For example, the test compares derivatives of the value and first
command through a softmax map with central differences. The test paths
exercise shared prefixes in a fixed-law calculation. No assumption is
made that such a small tree suffices for training a nonlinear policy.

## Bounded action separation

Distinct signals can saturate at the same bound. At a solved binary
root, keep the first raw command. If the second lies within Euclidean
distance $\delta$ of it, add $3\delta$ to the second command's first
component when feasible and subtract $3\delta$ otherwise. When
$3\delta$ does not exceed the symmetric box radius, at least one
direction is feasible. The reverse triangle inequality gives separation
of at least $2\delta$. This agrees with the previous encoder away from
the upper bound. An active control can have a nonzero first derivative
of cost, so the unconstrained quadratic encoding allowance does not
automatically carry over. This step acts only on the solved root.
The next state must be computed using the actual controls. Evaluation of
the resulting strategy under simultaneous deviations is a separate task.
