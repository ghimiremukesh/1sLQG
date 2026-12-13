# Flight with private terminal weights

Keep both labels at every node. In the dense logit problem consider a subtree for which all logits vanish, independently for each type. Its signals carry no information. The optimal physical controls there are the prior-averaged, full remaining Riccati controls on every path. The derivative of the objective with respect to any one logit in this subtree is zero. Indeed the realized typewise costs at its children are identical and the two child probability derivatives sum to zero. This remains true under arbitrary changes outside the subtree, including changes to the entering state and prior. Uncoupled Adam coordinates with zero moments remain zero. For a network with a separate last-layer row for each type and history the same argument applies when those rows and their biases start at zero. Their contributions to shared hidden-layer gradients are zero throughout. Hence dense training with that initialization can be calculated without storing those rows, including its full gradient norm. This is an equality of trajectories for that initialization. Uniform subtrees can be saddles. Their invariance does not imply global optimality. All positive-probability labels, including redundant ones, retain the action encoder at evaluation.

Project each drone to its terminal position under zero future commands. The projected position y updates by h_t u with h_t computed from the full plant at each time. For one axis let P y² − 2 q y + c represent the positive tracking cost, with effort ρ u². Conditional minimization replaces the coefficients by P/d, q/d, c−l q²/d, where l=h_t²/ρ and d=1+lP. The command is h_t(q−Py)/(ρd). The update composes by adding l. Thus all neutral suffixes, conditional on entering beliefs, use a single update with the sum of the remaining l. Both drones track independently and the cost is their difference. For primal timing average the two children's updated coefficients. For simultaneous response to the frozen P1, average P2's child coefficients before the update. Earlier P2 commands cannot affect P1's control or the encoder.

When the second action shifts by 3δ the excess P1 cost over its minimizing action is (ρ+h_t² P_child)(3δ)² for the first axis, evaluated at the actual projected position and weighted by the shifted child probability. This follows by completing the square at every edge, then telescoping. At a neutral node the shift always occurs for the second label with probability 1/2. P_child there is the prior-averaged terminal curvature propagated through all subsequent commands. The shift cost therefore sums exactly over all neutral labels, independently of the state. At an informative node propagate the realized shifted state to check the next sibling separation.

## Initialization and its limits

At each initialized history, initialize its first child recursively
and its second child with probability 0.1. Give the first label the
same log odds bias of 3 for both types. This bias alone reveals no
information. In direct training each logit also receives independent
Gaussian noise of standard deviation 0.15. With equal label
probabilities at the nearby histories, the gradient at a particular
late history is attenuated by its small reach probability. The common
bias keeps substantial probability on one continuing history at every
depth. All decisions have separate parameters. We never compare candidate
revelation times or set a decision at which a signal must occur.

The uninitialized subtrees remain symmetric. Their gradients vanish
exactly in real arithmetic. A different dense initialization need not
follow these iterates. To assess the cost of this choice we bound the
suboptimality relative to the unrestricted primal game at the nominal
start. This argument cannot establish global optimality across inputs.
Tests compare dense and compressed Adam steps, check the complete
30-move derivative, and recompute the encoded response using dense
physical tracking on the smaller grids.

## Independent checks of the timing effect

Let E use P1 controls up to the current move and S use only completed
controls. The two costs have the same realized P1 sequence U because
P1's drone and encoder are independent of P2's commands. For any such
maps, five times the primal response plus the simultaneous response
is at least the expectation over types of the minimum over U of
$5J_i(U,E(U))+J_i(U,S(U))$. Neither map is assumed optimal. The
current-action map is never used to score simultaneous play.

For the lower bound we eliminate the independent vertical coordinate
in closed form. The remaining controls number 60 per drone. We check
all required zero blocks and substitute the supplied affine maps
into the two horizontal costs. The projected position coefficients
are $(1-(13/20)^{30-k})/10$, the effort penalties are 9/1000 and
3/100, and the stored starting coordinates are read as exact binary
rationals. We subtract a candidate lower endpoint from each homogeneous
quadratic and clear denominators. For the resulting integer matrix M
we propose a square integer matrix T using a floating-point Cholesky
factor. We check with integer arithmetic that $T^\top M T$ is symmetric
and each diagonal entry exceeds the sum of absolute off-diagonal
entries in its row. This proves positivity and nonsingularity of T.
Applying the same test with a single current-action response proves
the primal lower endpoint.

The simultaneous upper bound uses four feasible paths from the
reference strategy. We round controls and masses to multiples of
$10^{-10}$ and recheck the prior. We maximize over one command
per completed prefix by rational elimination. Combining the two
certificates gives $5 B^\uparrow+B>-1.947337$ and $V<-0.445831$.
Consequently, an encoded primal score at most −0.30255 implies
$B-V>0.01124$. This conditional implication uses exact arithmetic.
The trained strategies' scores are computed numerically.
