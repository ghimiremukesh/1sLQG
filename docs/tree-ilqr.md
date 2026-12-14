# Differentiable MPC on a signaling tree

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
