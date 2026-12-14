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

## Feedback under deviations

`FrozenSignals.decide(state, history)` takes the actual pre-move state and
only completed public labels. It conditions the original path law on
this prefix and resolves the physical controls for all remaining moves
through the original terminal time. The policy never refits signal
probabilities. Its cache holds symbolic equations only. A deviation
changes subsequent states and physical controls without giving P1
access to P2's current command. A type that cannot reach the given
history has no conditional probability defined by this law.

For a fixed start and deterministic dynamics, one P2 decision variable
per completed history suffices to parametrize an arbitrary deterministic
response to the encoded tree. Earlier P2 commands and all earlier
states are then determined on each history. P2 can infer the history
from past actions by applying the same encoder. Siblings must share
a single P2 command. This response problem has different information
than the inner solve used to train P1.

On a region with constant activity and encoding choices,
write $D_e$ for the Jacobian of the frozen P1 command with respect to
the pre-move state. Along an edge, let $A,B,C$ be the Jacobians of the
plant with respect to state, P1 and P2. Weight stage and terminal
derivatives by the unconditional joint masses at that edge. The next
adjoint $a_e$ is the terminal gradient at a leaf. At each parent h,
$$
a_h=\sum_{e\text{ child of } h}\left[D_e^\top r_{u,e}+
(A+B D_e)^\top a_e\right],\qquad
\nabla_{v_h} J=\sum_{e\text{ child of } h}\left[r_{v,e}+C^\top a_e\right].
$$
The formula uses state-independent running costs. At activity, label
or termination switches, a finite difference crossing that boundary
need not agree with this smooth derivative. A local maximization of
this objective supplies only a feasible response.

The independent response search in `primal_deviation.py` uses a fixed
evaluation budget, a feasible starting command for every completed
history, and box-constrained L-BFGS-B. It retains the best actual score
even if the search exhausts its budget. The boolean solver termination
flag describes the numerical optimizer only. No optimal response to
the nonlinear model is assumed. Inner failures are propagated to the
caller. Run `python -m pytest -q tests/test_primal_deviation.py` to check
the adjoint and the LQ reference response.

## Full-grid CartPole experiments

The CartPole specialization uses a C++17 compiler, a C compiler and the
Python control extra. CasADi generates derivatives of the four simulator
substeps in a temporary directory. Set CC and CXX to the compiler
executables if the defaults cc and c++ are unavailable. Replaying the
result requires the headless safe-control-gym and PyBullet installations
described in the simulator instructions.

The solver eliminates the Newton equations backward and propagates
increments forward. Costates are divided by node reach. The local
quadratic includes the Hessian of the transition weighted by the old
costate. At a regular solution the derivative of the value with respect
to joint path and type mass equals that path's realized cost for the
type. This envelope derivative trains the conditional logits without
forming a matrix of all state sensitivities to all leaf masses.
The physical elimination uses linear storage in the number of edges
at fixed state and control dimensions. The number of edges itself can
grow exponentially.

All four variants optimize 50 controls per path over two seconds.
The original LQ model is unconstrained in training for `lq` and
box constrained for `original`. The `tangent` model uses the exact
upright derivative of the simulator with the same box. The `native`
model uses the nonlinear substeps and the box. All four use the same
bounded execution, with clipping before label separation. The LQ
limit is checked against an independent tree Riccati calculation
through the sparse KKT reference.

The direct fits use the same random prefix initialization for each
model within a seed. Each initialized prefix has two trainable logits
per type. Its first child remains initialized and the second remains
initialized with probability 0.03. All descendants of a dormant child
begin uniform. With identical continuations and a symmetric local
solution, both subtrees have the same conditional physical solution
and the same typewise envelope derivatives. Their contribution is
unchanged by summing their reaches. The gradient of the omitted
conditional logits is zero by the softmax derivative, so zero-initialized
Adam moments preserve this symmetry. This does not imply that a better
asymmetric solution is impossible. In execution identical dormant
continuations use a single physical action. Perturbing a redundant
label would define a different policy. The comparison uses this
convention for every arm. The original ordered-effort experiment uses
a different parameterization and is kept separate.

Run the following from the experiment checkout with the environment
active. Use a new output folder for each configuration.

```sh
out=runs/cartpole-fixed-start
for seed in 0 1 2 3 4; do
  python -m experiments.cartpole_tree "$out/fits" "$seed"
done
python -m experiments.cartpole_deviation "$out/responses" "$out"/fits/*.npz
python -m experiments.cartpole_replay "$out/fits" "$out/replay" "$out"/responses/*.json
```

The default fit is a single initial state and balanced prior with
5,000 Adam updates. Checkpoints include the logit gradient norm,
inner residuals, cold-start discrepancy, and elapsed update time.
Peak memory is the process high-water mark, including any preceding
fits in that process. Use one arm per process for separate memory
measurements. The latter two commands evaluate the last checkpoint.
Pass e.g. `--iterations 0 250 1000 5000` to evaluate multiple saved
checkpoints. For each response, L-BFGS-B works in coordinates
$w_h=\sqrt{m_h\tau S}\,v_h$, where $m_h$ is the reach of history $h$
and $S$ is the scalar P2 effort weight. The transformed bounds
and gradients use the same change of variables. Each of two starts
has a budget of 20 evaluations. Replay runs the larger-cost response
on every reached branch in the headless simulator, restoring the
realized parent state before each transition. It checks total type
mass, physical limits and agreement with the calculated cost.

The nonlinear solve may fail outside a regular region. Failures are
raised and must be accounted for. These one-state comparisons measure
feasible responses. They do not measure NashConv or generalization.

## Amortized CartPole evaluation

Run `bash scripts/cartpole_control.sh runs/cartpole-reproduction 6` in the
activated project environment. The output folder must be new. The second
argument is the number of parallel workers. We used Python 3.12, NumPy
1.26.4, SciPy 1.14.1, Torch 2.9.1, CasADi 3.7.2, safe-control-gym 2.0.0
and pybullet-arm64 3.2.8. The [results](../results/simultaneous/cartpole-control)
contain all 20 training traces, both attack scores for every policy and
case, and the paired summaries. The script also saves policy checkpoints,
states, disturbances and branch masses for replay.

For each model and seed we train one network for 5,000 updates with two
fresh examples per update. The two 64-unit hidden layers use SiLU. We pass
the state divided by 0.05, the prior and all 16 pairwise products of the
scaled state entries to the network. Dynamics and costs use the original
physical units. Each output head indexes a time, history, type and label.
The prefix initialization is shared across models. Training samples use
the same distribution as the earlier ordered-effort experiment. Here we
retain the physical scale in the inner solve, since scaling the state to
unit norm changes constrained and nonlinear problems. Validation uses a
separate fixed set of 16 starts. We evaluate the final iterate regardless
of its validation rank.

The three protocols share 64 state and prior draws. The first uses
the standard reset range and a separation threshold of 0.001. The second
triples each state component with no retraining. The third uses the
standard starts and reduces only the threshold to 0.00001. These two
sensitivity checks are exploratory. Each protocol evaluates four models,
five network seeds per model and two fixed disclosure baselines per model.
Seed −1 denotes an untrained baseline. The pooling baseline uses one path.
Immediate disclosure uses one path per type with different initial labels.
The same physical solve and execution limits apply to all policies.

Each of two searches is allowed 40 evaluations per input. A search can
terminate early, fail its line search or exhaust its budget. We retain the
higher feasible cost in all cases. The native evaluator conditions each
continuation on the actual state and solves through move 50. For a linear
homogeneous model the evaluator first checks feasibility of the entire
unconstrained continuation, using a bounded solve if any component could
bind. Tests compare actions, states, gradients and full path lengths with
the independent Python implementation. Verification restores each policy,
recomputes the stronger attack and checks every reached transition and
the aggregate cost in headless PyBullet. The comparison is between feasible
attacks, without a claim of global best response.

The training CSV reports cumulative training time excluding setup and
validation. Its memory column is peak process RSS in bytes. Evaluation
times include both response searches and depend on parallel load. Peak
evaluation RSS includes preceding jobs on the same worker. Pairing is by
training seed and state–prior pair. Bootstrap intervals use 10,000 independent
resamples of the two factors, retaining the original method pairing.

See [bounded navigation](navigation-box.md) for the projection, response certificate and reproduction commands for MPE2.

## Smooth dynamics and costs

Pass a SmoothGame to PrimalControl with the full set of supported label paths.
The transition receives (time, state, u, v), running costs receive
(time, type, state, u, v) including the stage duration, and the terminal
cost receives (type, state). Supply CasADi expressions and optionally a
numeric state validity check. Time and type indices start at zero.
The players may have different command dimensions. The time index stays
absolute when FrozenSignals re-solves after a deviation. Training allows
an edge response. During simultaneous play the opponent acts before
observing the current label. Sensitivities apply on regular fixed active
sets. A contact simulator requires separate derivative and mode checks.

See [executable examples](../tests/test_smooth_game.py) for navigation,
CartPole and a three-type nonlinear game.

## Two-player iLQR and differentiable MPC

The same layer interface supports an iterative linear-quadratic forward
solve. Run the [solver tests](../tests/test_tree_ilqr.py) with
`python -m pytest -q tests/test_tree_ilqr.py`. A minimal training step is

```python
import torch
from oslqg_bench.tasks import make_task
from oslqg_bench.lq.primal_control import FrozenSignals, differentiable_solve
from oslqg_bench.lq.tree_ilqr import DifferentiableILQR

task = make_task("cartpole")
paths = [(0,)*50, (0,)*25 + (1,)*25, (1,)*50]
solver = DifferentiableILQR(task, paths, nonlinear=True)
x = torch.tensor([-.03, .01, -.02, .012], dtype=torch.float64)
logits = torch.randn(3, 2, dtype=torch.float64, requires_grad=True)
mass = logits.softmax(0) / 2
value, variables = differentiable_solve(solver, x, mass)
value.backward()
law = FrozenSignals(solver, mass.detach().numpy())
opening = law.decide(x.numpy(), ())
```

Each column of the joint leaf mass has the prescribed prior mass.
To train a signaling network replace the logits by its output. For
arbitrary smooth transitions and losses, pass a SmoothGame in place of
the task and omit the CartPole-specific nonlinear flag. The input
dimensions can differ across players. Physical controls use a common
symmetric box. The public label alphabet is binary.

The forward pass linearizes one physical interval per edge and forms
a quadratic expansion of each local loss. The backward pass eliminates
the minimizing and maximizing increments together on a fixed active
face. It checks the two diagonal saddle blocks separately, then averages
the child quadratic models using conditional reach probabilities.
Opposite signs on the two regularizers preserve the roles of both
players. The forward rollout scales the feedforward increment and uses
the full feedback correction. Backtracking requires a reduction in
the maximum projected stationarity residual over all reached edges.

At convergence the implicit adjoint uses the original fixed-face KKT
system, including costate-weighted transition Hessians. The final
KKT check allows zero Newton updates. This separates the approximate
search curvature from the actual solution derivatives. Failed saddle
checks, ambiguous active sets and nonconvergence raise exceptions.
The method gives local derivatives and does not certify global optimality.

The ordered training solve gives P2 an edge response. Simultaneous
execution instead uses one opponent command per completed history.
FrozenSignals recomputes P1 actions after deviations through the original
terminal time. DeviationProblem accepts smooth callbacks, with terminal
costs evaluated only at the last move. Its adjoint includes the effect
of changes to the public state on the recomputed P1 commands.
