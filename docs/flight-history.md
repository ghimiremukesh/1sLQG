# Fixed-horizon flight on a signaling tree

## Conditional laws and costs

Both games have $K=30$ moves of 0.1 s each. Each move includes ten native controller calls. For a complete path $l$ and type $i$ let $m_{li}$ denote the joint mass. Every edge $e$ has mass $m_{ei}=\sum_{l\succeq e}m_{li}$. Write $p(e)$ for the preceding public prefix.

At each edge form $x_e=f(x_{p(e)},u_e,v_{\pi(e)})$. Here $\pi(e)=e$ in the ordered primal solve. For a simultaneous deviation against observable P1 feedback, $\pi(e)=p(e)$, so all current children share a single command. P1 can depend on completed P2 actions. With $T$ the edges at depth 30, compute
$$
 J=\sum_e\sum_i m_{ei} \left[r_i(u_e,v_{\pi(e)}) + {\bf1}_{e\in T}g_i(x_e)\right].
$$
Equivalently $J=\sum_{li}m_{li}C_{li}$, where $C_{li}$ includes all thirty stage costs and the terminal term exactly once. The partial derivative in $m_{li}$ at fixed commands is $C_{li}$. A complete array of commands describes an execution. A policy must also specify the response to deviations.

## Adjoint calculation

Where the transitions are smooth, let $a_e=\sum_i m_{ei}g_{i,x}(x_e)$ at a terminal edge. Sweep the tree in reverse order, initializing all other costates and control derivatives to zero. For each executed edge perform
$$
 G^u_e=\sum_i m_{ei}r_{i,u}+f_u^\top a_e,\qquad
 G^v_{\pi(e)}\mathrel{+}=\sum_i m_{ei}r_{i,v}+f_v^\top a_e,\qquad
 a_{p(e)}\mathrel{+}=f_x^\top a_e.
$$
These equations follow by substituting $dx_e=f_x dx_{p(e)}+f_u du_e+f_v dv_{\pi(e)}$ into $dJ$ on each edge. With a differentiable P1 state feedback $u_e(x_{p(e)})$, add $(D_x u_e)^\top G^u_e$ to the parent. With strictly causal dependence on P2's action history apply the transpose of that causal map to $G^u$ instead. An action encoder must be differentiated on its actual smooth branch. No derivative through an instantaneous change in which labels are observable is claimed.

## Local free-flight equations

For the ordered primal history let $l$ now index terminal edges, with total reach $w_l$ and conditional terminal payoff $g_l$. Group the controls on all edges into $a$, P1 first and P2 second within an edge. At a nominal trajectory linearize the terminal positions as $Y=b+La$. The $6$ by $6$ block $L_{le}$ is zero unless $e$ precedes or equals $l$. On the path it is the product of subsequent state Jacobians, projected onto positions, times the edge command Jacobian. Between contacts the physical map for each player's vehicle is independent of the other player's commands. The terminal quadratic can still couple both vehicles.

Write $S=\mathrm{diag}(I_3,-I_3)$, $Q_l,q_l$ for the conditional position quadratic in the half-Hessian convention and $D_e=w_e\tau\,\mathrm{diag}(R,S_{\rm effort})$. Let $W$ repeat each terminal reach six times. The signed gradients of stage effort are $Da$. Each vehicle's free-flight motion is independent of the other player's commands. This lets the maximizing sign pass through the transpose of the terminal position Jacobian. With $Q$ block diagonal in the leaves, the projected equations become
$$
 z_l=S(Q_lY_l+q_l),\qquad
 a(z)=\operatorname{clip}(-D^{-1}L^\top Wz,-1,1).
$$
With $P$ the diagonal free-command mask, $dY/dz=-M$ for $M=LPD^{-1}L^\top W$. The Newton matrix for $z-S(QY+q)$ is $I+SQM$. Recompute both the trajectory and $L$ after changing controls. Check final stationarity against the original nonlinear equations. This is a local check. Native replay is required, since the free-flight model excludes impacts.

## Acceleration saturation inside a move

At controller tick $j$ the normalized component of requested acceleration is $b=\operatorname{clip}(a_d-v_d,-1,1)$. At a switch with sign $s\in\{-1,1\}$ write $\sigma=s(a_d-v_d)-1$. Locally $b=s+s\min(\sigma,0)$. Use the saturated side $b=s$ as the smooth extension for this component and impose $\sigma=0$. The extension is only an equation solver. The candidate is evaluated with the original clip.

Append the zero-valued switch equations to the output vector, their Jacobian rows to $L$, the reach of the relevant edge to $W$, and a conditional multiplier $\theta_j$ to $z$. Those residuals are $-\sigma$, so their Newton rows are again rows of $M$. Let $\gamma_j$ be the partial derivative in the substituted $b$ of the signed physical payoff plus the weighted switch equations, divided by the reach of the edge. A necessary check for a regular minimum along this switch is
$$s\gamma_j\le \theta_j\le 0.$$
Indeed, when $\sigma$ increases from zero the signed derivative contribution after elimination of the smooth stationarity equation is $-\theta_j$. For a decrease it is $s\gamma_j-\theta_j$. The latter must be nonpositive. The sign of each player's payoff has already been incorporated. This calculation assumes that each switch can be varied in either direction on the feasible tangent space. With dependent active gradients no sufficiency or uniqueness is inferred. The stationarity residual is calculated for the augmented equations. An ordinary smooth gradient evaluated at the switch can be nonzero.

Check the multipliers independently by propagating the transpose of the state and guard Jacobians from the terminal positions, including all later switches. Root commands equal to a box endpoint at the reset velocity have only one feasible side. These ties must use the derivative from within the command box. The calculation does not certify a global saddle or differentiate through a contact impulse.

We can stabilize the local step by adding a diagonal term $\kappa D(a-a_{\rm old})$ to the signed stationarity equation of the linearized solve. This replaces the projected argument by $(\kappa a_{\rm old}-D^{-1}L^\top Wz)/(1+\kappa)$ and divides $M$ by $1+\kappa$. The added term vanishes at a fixed point. Check final stationarity against the original unregularized equations. To initialize the guard multipliers near a candidate we fit the free-coordinate control equations by least squares with all other position slopes set by the observed terminal cost. This initialization has no effect on the stationarity criteria.

## Condensed linear systems for coupled flight

The Newton update keeps the full ordered history tree, all command bounds, and the same trial and acceptance rules. In the absence of contact the two vehicles' state transitions are independent at fixed commands. Terminal payoffs couple the positions. This distinction permits a change of linear solver under specific conditions.

Let W repeat each positive leaf mass six times and let D be the diagonal matrix of edge masses times positive effort weights and the time increment. Let L be the Jacobian of the six terminal positions per leaf with respect to the bounded commands. Let F be the diagonal mask of free commands at this Newton iterate. The terminal block of the Jacobian has the form

    J = I + T M,    M = L F D^{-1} L^T W / (1 + kappa).

Here T contains signed terminal Hessians with the maximizing rows negated, and kappa is the nonnegative search damping. Internal acceleration variables are held independent in this partial derivative. The full Jacobian can include additional rows and columns for their equilibrium equations. Write R = sqrt(W). Since T acts independently at each leaf, it commutes with R. The equation J z = b is equivalent to

    (T^{-1} + R M R^{-1}) y = T^{-1} R b,     z = R^{-1} y.

The second summand is symmetric positive semidefinite since it is a Gram matrix. It has no cross-player terms since L is vehicle-separable and the mask and effort matrix are diagonal. For the coupled game, each coordinate of each leaf contributes

    T = [[1.3, 0.7], [-0.7, 0.7]],   T^{-1} = [[1/2, -1/2], [1/2, 13/14]].

The corresponding private-weight game has two positive diagonal blocks. Thus after grouping coordinates by player the transformed system is

    A u + C v = f,   -C^T u + B v = g,

with A and B symmetric positive definite, even if some commands are saturated or some rows of L are dependent. Elimination gives

    (A + C B^{-1} C^T) u = f - C B^{-1} g,   v = B^{-1}(g + C^T u).

Both inner solves admit Cholesky factorization. For a conjugate gradient solve of the first equation use a fixed accurate B solve. Inexact or changing inner inverses need a separate error analysis. These variables are transformed Newton increments. Eliminating one group is algebraic and has no effect on the players' information or move order.

For the full Newton matrix [[J,U],[V,G]] use the same factors for all columns of [b,U]. For right-hand side [b,h], write [q,P] = J^{-1}[b,U]. Then solve (G - V P) a = h - V q, followed by z = q - P a. The remaining system can be nonsymmetric or singular. Use a general solve for this part and test the residual in the original unscaled equations. This is a change of coordinates for a single Newton step. It gives no convergence guarantee, no positive definiteness result for the full game, and no claim about impact dynamics.

The link to [Adabag et al.](https://arxiv.org/pdf/2510.06179) is the use of structured elimination to expose positive definite solves. Their preconditioner for a chain does not follow from this tree calculation.


The optional PyTorch implementation groups systems with the same leaf and switch counts. The first Newton equation can be timed separately for genuine starting states. Each timing includes the residual check. CUDA timings separate a resident batch from a round trip including host transfers. These measurements exclude building the Jacobian, the nonlinear iteration, curvature checks, and independent simulator replays. The reference training path continues to use its direct CPU solver.

```sh
python -m experiments.flight_newton --seed 0 --count 16 --device cpu
python -m experiments.flight_newton --seed 0 --count 16 --device cuda
python -m pytest -q tests/test_flight_schur.py
```

## Verification

Run in the locked environment with CasADi and headless flight dependencies.

~~~sh
python -m pytest -q tests/test_flight_transition.py tests/test_flight_history.py tests/test_flight_pattern.py tests/test_flight_response.py
python -m experiments.flight_contact_audit runs/flight-contact/audit.json
~~~

The tests cover all thirty moves, both information patterns, derivatives, a local solve and the native replay gate. The contact audit perturbs both players' commands on a full path to check numerical sensitivity. It does not measure exploitability.

## Compiled derivatives and local feedback

The compiled implementation passes the rotation matrix between controller calls. It converts to rotation vectors only at the two decision times. The ten calls of the same controller and their twenty physics steps are differentiated as one map. Code generation uses a local C compiler, with contraction disabled for comparisons against the original unrolled expression.

For a smooth edge write $J=[A,B]$ for the state and command Jacobian of that map. Let $p,P$ be the conditional state gradient and Hessian after this edge. At the terminal time take the posterior average of the type derivatives. Including the running cost $r$ in conditional units gives
$$
 g=r'+J^\top p, \qquad H=r''+J^\top P J+\sum_j p_j f_j''.
$$
The last term is essential to checking the actual nonlinear game. Hold strictly active box coordinates fixed. Check their multiplier signs, the residual on the free coordinates $F$, and strict convexity and concavity of the two free diagonal blocks. Solve $K_F=-H_{FF}^{-1} H_{Fx}$ and set the remaining rows to zero. Average $g_x$ and $H_{xx}+H_{xF}K_F$ over siblings to obtain the parent coefficients. This test is local to a regular branch. The routine rejects ambiguous command bounds and any unaccounted acceleration switch. It does not validate free-flight dynamics through contact. Other controller operations, including the rotor allocation, must be smooth locally.

For a specified set of acceleration switches let $C=[C_x,C_F]$ be the Jacobian of their equalities on an edge. Each equality involves only one vehicle and its own commands. Recover the conditional multipliers $\lambda$ in the original payoff convention from $g_F+C_F^\top\lambda=0$. Require full row rank of $C_F$, accurate equalities, strict box multipliers and strict one-sided inequalities, using $\theta=\lambda$ for the minimizer and $\theta=-\lambda$ for the maximizer. Differentiate the Lagrangian, adding $C^\top\lambda$ to the gradient and the weighted second derivatives of the equalities to $H$. Test the signed diagonal blocks on the respective null spaces of the command constraints. On a regular branch the local feedback and multiplier sensitivities satisfy
$$
\begin{bmatrix}H_{FF}&C_F^\top\\ C_F&0\end{bmatrix}
\begin{bmatrix}K_F\\ \Lambda\end{bmatrix}
=-\begin{bmatrix}H_{Fx}\\ C_x\end{bmatrix}.
$$
The conditional state Hessian entering the sibling average is $H_{xx}+H_{xF}K_F+C_x^\top\Lambda$. The tests compare the resulting commands at every depth, the root value derivatives and the signaling gradient to independent re-solves. These are local derivatives of the ordered inner problem. A simultaneous opponent observing the completed history cannot condition its current command on the current draw.

Run the compiled derivative and local curvature checks with
`python -m pytest -q tests/test_flight_curvature.py`.

## Tracking the active acceleration limits

During an update of the signaling probabilities, a command can cross several acceleration limits. Starting from the preceding solution, trace the physical controller at all ten ticks of every move. For each candidate switch introduce an auxiliary variable $c$ with $b=s(1+c)$ and $h=s(a_d-v_d)-1$. Near this side of the clip, $c=\min(h,0)$. Denote the Jacobian of the augmented position and guard output in $c$ by $B$. It includes the effects of earlier ticks on later guards. With $W_c$ the diagonal reach weights of the guards, the conditional signed slopes are $d=W_c^{-1} B^\top Wz$.

For $d<0$ the three cases are equivalent to the two complementarity pairs
$$
0\leq\theta-d\perp-c\geq0, \qquad
0\leq-\theta\perp h-c\geq0.
$$
On the interior side $c=h<0$ forces $\theta=d$. On the saturated side $h>0$ forces $c=\theta=0$. At equality the interval is $d\leq\theta\leq0$. A positive slope cannot support a regular minimum at the switch. In that case only the two smooth sides are tried.

The direction solver uses the residual $l+r-\sqrt{l^2+r^2+\mu^2}$ on each pair, with positive slack scaling. The smoothing parameter decreases within the direction solve. The nonlinear iterations update the projected commands and auxiliary coordinates together. Only the candidate active set is retained. The routine then re-solves the physical equations and checks the original one-sided slopes and stationarity. Failure to find a regular candidate gives no evidence that the game has no solution.

A stationary candidate alone is insufficient for a gradient update. Check the local feedback conditions and native flight trajectory independently. In particular, a command bound and an acceleration limit may have dependent gradients in the current command coordinates even when the full trajectory equations determine different multipliers. In that case the ordinary edge feedback derivative has no rank guarantee.

Run the trace, Jacobian and activation tests with
`python -m pytest -q tests/test_flight_active.py`.

## Flight trajectory derivatives when two limits coincide

Consider a fixed initial state and a fixed positive law of the ordered signaling tree. Keep all thirty moves. The acceleration at the first tick depends on the commanded velocity minus the incoming velocity. At command bound $a_d=s$ and incoming velocity $v_d=0$, the active command and saturation equalities have variations $\delta a_d=0$ and $s(\delta a_d-\delta v_d)=0$. Eliminating the command leaves $\delta v_d=0$. The full trajectory can satisfy this through earlier commands, even though the conditional optimizer cannot maintain both active equalities for every perturbation of the incoming velocity.

### Full tree test

Use the signed switch multipliers of the full trajectory solve. Convert them to conditional payoff multipliers with the player's sign. Recheck all active command multipliers, both one-sided switch slopes, equality feasibility and free stationarity. At an edge let $H$ be the Hessian of the physical Lagrangian on the pinned extension, including the multiplier times the second derivative of each local switch. Use child gradients and Hessians that already include their weighted nominal multipliers. Let $C$ contain local equality gradients and all residual child state constraints multiplied by the dynamics Jacobian. The child constraints are needed only for admissible variations. Their nominal multiplier contributions have already been included.

Eliminate fixed box commands. On each vehicle separately decompose $C_F$ by orthogonal row operations into independent rows $A$ and zero rows. Apply the same row transformation to $C_x$, producing $B$ and $D$ respectively. Require the rows of $D$ to be independent and pass $D\delta x=0$ to the parent. Test each signed diagonal Hessian on the null space of its own $A$ and use
$$
\begin{bmatrix}H_{FF}& A^\top\\ A&0\end{bmatrix}
\begin{bmatrix}K\\ L\end{bmatrix}=-\begin{bmatrix}H_{Fx}\\ B\end{bmatrix}.
$$
For $D\delta x=0$, substitution of $\delta a_F=K\delta x$ in the second variation gives
$$
H_{xx}+H_{xF}K+B^\top L.
$$
This identity follows by expanding the quadratic, using $AK=-B$ and $H_{FF}K=-H_{Fx}-A^\top L$. Average the resulting Hessians over siblings and concatenate their residual equalities since every positive-probability branch must be feasible. A residual at the initial state prevents an unrestricted derivative with respect to that state and is flagged. The elimination uses only linearized equality constraints on variations, leaving the original nonlinear command set, costs and observations unchanged.

For a fixed root, independent equalities, strict signed reduced curvature and strict one-sided multipliers, this calculation tests regularity of the full trajectory equations. For variations of the signaling probabilities only, these equations have no direct dependence of the constraints on the parameters. Hence stationarity cancels the control derivatives in the cost differential, leaving the ordinary leaf-cost envelope. Check it by perturbing logits and independently re-solving. Conditional state feedback returned by this calculation is defined on the feasible tangent only. It does not determine an off-trajectory policy across both sides of the switch. In particular neither a successful logit derivative nor successful replay under nominal commands validates arbitrary opposing play.

## Conditioning on completed moves

Given completed labels $h$ and the current state, group the leaves that start with $h$. Normalize the joint leaf and type masses in that group by the probability of $h$. For each surviving path the remaining conditional objective drops exactly the already incurred effort. Its terminal cost still appears once at move 30. Edges in the continuation retain absolute decision depths so that an equality on the first controller tick after a deviation is treated using the incoming velocity. Only the game reset has the special zero-velocity identity.

The continuation API takes no horizon argument. It maps local leaves and edges back to the original tree. An ordered physical solve at a reached history supplies P1's current commands. Its internal per-child P2 commands cannot be used as a simultaneous response. Always replay the entire policy from the public reset in the simulator.

## Bounded linear comparison

For the fixed signaling law use the same command box and the full remaining
linear flight dynamics. For either vehicle and each coordinate, a command
on move $j$ contributes $h_j=0.1(1-0.65^{K-j})$ to the final position
(zero-based $j$). This follows by summing its geometric contribution to
the updated velocity. Each coordinate separates across axes, but the two
players remain coupled. On each leaf write $y$ for the two terminal
positions along this axis, $T=S Q$ and $b=S q$ for the signed conditional
quadratic and linear terms, with $S=\mathrm{diag}(1,-1)$. In coupled
flight, $T$ has rows $(1.3,0.7)$ and $(-0.7,0.7)$. Its symmetric part
is positive definite. The private landing payoff yields a positive
diagonal $T$ after conditioning.

Given $z=T y+b$, the control on an edge of depth $j+1$ is
$-\mathrm{clip}(h_j E[z\mid e]/d,-1,1)$ with $d$ equal to the player's
positive stage effort coefficient including the time step. Write $y(z)$
for the positions under these controls. Solve
$T^{-1}(z-b)-y(z)=0$ on the leaves. For each player the derivative of
$-y$ has entry $(l,k)$ equal to the mass of leaf $k$ times the sum of
$h_j^2/(d w_e)$ over free edges shared by both leaves. Multiplication by
the diagonal of leaf masses makes this term positive semidefinite.
The symmetric part of the weighted inverse-terminal term is positive
definite by congruence. This implies uniqueness and nonsingularity for
each active set. A finite Newton budget may still fail. Check the
unweighted residual on every leaf, including leaves of small reach.

The ordered optimization at fixed positive reaches is strictly convex
in P1 commands and strictly concave in P2 commands by the effort terms
and the terminal diagonal blocks. The unique saddle restricts to the
saddle of any reached continuation, since replacing either player's
continuation scales its conditional cost change by the positive prefix
reach. Recompute the conditional saddle at the observed state after
each completed command pair. This defines P1 feedback under deviations.
For a perturbation of the joint path masses the envelope derivative
is the vector of complete path costs by type. The argument concerns
the unencoded fixed law. The simultaneous simulator applies the same
encoding and observation timing to every comparison.

## Coincident first-tick limits

For two siblings with a switch at the first controller tick on the same
vehicle and coordinate, write $a_i-v=s_i$ and $a_j-v=s_j$ for the
pinned equalities. The incoming velocity $v$ is shared. Thus the strict
box equality $a_j=s_j$ already implies $a_i=s_i$. In the trajectory
curvature test, a negligible multiplier on this redundant bound can be
checked as a free stationarity residual. Keep both strict switches and
the strict sibling box. This preserves the tangent and avoids propagating
duplicate velocity constraints to the parent. The argument uses a shared
incoming velocity and does not extend to a later controller tick in
general. It does not relax any physical command constraint or establish
unrestricted feedback differentiability.

## Parallel training and checkpoint validation

For the coupled game the three experiments use the same 30 decision
levels, network, seeds, reset distribution, initial weights and two draws
per update. The linear experiments differ in whether the command box
enters the inner optimization. The native experiment uses the nonlinear
flight transition, solves the constrained trajectory equations, checks
the active limits and local curvature, and independently replays every
path in PyBullet. A failed solve or replay halts the affected seed before
the optimizer step. Each seed saves the initial model and then the model
and Adam state at every step. Use a separate output directory for each
configuration. Running the same command again resumes from the latest
complete step.

The optional CUDA path needs an A100-compatible NVCC and a GCC-compatible
host compiler. First generate the controller derivatives in double
precision. After the forward sweep, each ordinary edge and vehicle
provides a state and command vector of dimension 15. A thread propagates
one of the 15 basis tangents over ten controller ticks. The chain rule
gives its column of the derivative of the entire move. The CPU retains
the special derivatives at the reset and at pinned limits. The GPU
forward values must reproduce the CPU values. The native simulator
workers receive disjoint groups of paths with their original joint
probabilities. Each path starts from its own reset. Summing their
unnormalized costs recovers the full expectation. Workers can complete
out of order since no update is applied before all paths for both
samples pass. The number of workers controls scheduling only.

Example commands for two A100s with 16 allocated CPU cores follow.
Set scratch paths as needed and install the flight simulator dependencies
along with the control extra. Use the same Python environment throughout.

```sh
export CC=gcc CXX=g++ OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q tests/test_flight_{train,tangents,history,box,response}.py
python -m experiments.flight_update --seed 2 --cuda --repeats 2
python -m experiments.flight_train runs/flight/native --devices 0 1 --workers 2 --replayers 11 --updates 200
python -m experiments.flight_linear runs/flight --updates 200 --workers 5
python -m experiments.flight_panel runs/flight/native runs/flight/panel native --device 0
python -m experiments.flight_panel runs/flight/lq runs/flight/panel lq
python -m experiments.flight_panel runs/flight/box runs/flight/panel box
```

Omit the devices argument for CPU training and the device argument for
CPU validation. The timing comparison runs the same initial update
several times and does not train a policy. The validation panel uses
four additional resets and the three training priors. For each seed
and checkpoint it reports the mean ordered cost and the norm of the
mean network gradient. These quantities assess training in each method's
own model. Comparing strategies requires playing them in the same native
game with the simultaneous observation rule. The ordered inner responses
cannot serve as that evaluation.
