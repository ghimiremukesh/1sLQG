# Ordered effort costs and exact compression of the primal tree

## Statement

Suppose there are two types, with positive prior $(p_0,p_1)$. Controls are unconstrained, dynamics are type-independent and linear, and we have strict edge saddles for every public signaling tree. The realized type costs satisfy $J_1(U,V)=J_0(U,V)+\Delta(U,V)$ with $\Delta$ jointly convex in the control sequences. The CartPole LQ game has $\Delta=\tau(R_1-R_0)\sum_t u_t^2/2$.

There exists a primal optimum in the following class. Type 1 always takes the continuing branch. At each move type 0 may continue or separate. After separating, the complete-information strategy for type 0 is used. Neither the time nor the probability of separation is prescribed. This is a claim about the **primal** order, where P2 sees the current P1 action. It makes no statement that a P2 acting first may see this action.

## Proof

For the type 0 complete-information Riccati solution write $\delta u,\delta v$ for deviations from the two saddle actions at the current realized state. Complete the square in the maximizing control first. Let $D=-H_{vv}$, $C=H_{uu}+H_{uv}D^{-1}H_{vu}$, and

$$
 a_t=C^{1/2}\delta u,\qquad
 b_t=D^{1/2}(\delta v-D^{-1}H_{vu}\delta u).
$$

Both transformations are invertible in event order, since $a_t$ uses only the past and current $u_t$, and $b_t$ may also use $v_t$. Telescoping yields $J_0=V_0+\tfrac12(\|a\|^2-\|b\|^2)$ for every realized path. The transformation is affine, so $\Delta$ remains convex.

Write $\nu_j$ for the conditional probability that type 0 follows the continuing path for exactly $j$ moves, $0\le j\le K$. Type 0 uses the continuing path up to $j$, and zero transformed controls from $j$ on. The value for these probabilities is the stationary cost of

$$
 F=V_0+\tfrac12\sum_{t=0}^{K-1}(p_1+p_0\sum_{j>t}\nu_j)
 (\|a_t\|^2-\|b_t\|^2)+p_1\Delta(a,b).
$$

Indeed the terminal complete-information tails have zero remaining increments. Eliminating controls in reverse order recovers the original tree recursion. All continuing prefixes have mass at least $p_1$, so this recursion is smooth on the simplex, even when some exits have zero probability. The expected realized payoff is stationary in the continuing controls by backward induction. No global concavity in the stacked $V$ is being assumed.

At the optimum over this compact simplex, put $d_j=\sum_{t<j}(\|a_t\|^2-\|b_t\|^2)$, $d_0=0$. By the envelope identity, the derivative for a transfer from $i$ to $j$ is $p_0(d_j-d_i)/2$. Thus every used prefix minimizes $d_j$. We will show that **any** point satisfying this first-order condition attains the unrestricted primal value.

Write $a^j,b^j$ for the two sequences stopped just before $j$ and padded by zeros. We construct a causal contraction $L$ with an offset $c$ such that
$$b=c+La,\qquad b^j=c+La^j,\qquad a^j=L^\top b^j$$
for every minimizing $j$.

A causal linear contraction mapping one input sequence to another exists whenever the output energy up to each prefix does not exceed the corresponding input energy. To see sufficiency, keep a scalar store initialized at zero. At each time map the previous store and the new input to the desired output and a new store equal to the square root of the remaining energy. This is possible by a linear contraction since the two joined vectors have the same norm. Take the zero map if both are zero. Summing the energy inequalities proves contractivity for arbitrary inputs.

Split the horizon into intervals at all minima of $d$. Up to the first minimum, every suffix has at least as much $b$ energy as $a$ energy. Apply the construction in reverse time mapping $b$ to $a$, transpose, and use $c=b-La$ on this interval. Between consecutive minima, map $a$ to $b$ forwards with zero offset. Every prefix obeys the energy inequality and the total energies are equal, so $L^\top b=a$ there. After the final minimum the forward construction still maps $a$ to $b$ with zero offset. Concatenating these maps proves all three identities, including minima at the endpoints.

Now P2 can use $b=c+La$ after observing the current $u$. Against this rule the type 0 objective is convex with Hessian $I-L^\top L$. It is minimized at each used $a^j$ by the adjoint identity. The type 1 objective is also convex. Substituting the same rule into $F$ gives a function of $a$ alone that is stationary at the original continuing path. By causality its type 0 terms are the costs of the stopped paths under this same rule. Each of those terms has zero gradient. Since $p_1>0$, the type 1 cost must be stationary there, hence globally minimized. Thus the rule guarantees the tree value against arbitrary type-dependent sequences, including any arising from randomized feedback. This lower bound matches the primal tree's cost. Labels can be ignored by this test response. If physical controls coincide, the primal player may retain the sampled branch privately, or apply arbitrarily small separation as in the manuscript.

## Verification criteria

For a nonoptimal input use any global prefix minimum for the reverse and forward construction. The type 0 lower bound is exact, and the type 1 lower bound is obtained by minimizing its convex quadratic in $a$. A numerical certificate must check the contraction, the reconstruction residual and the curvature of the response problem. A second independent calculation should use the physical controls and the original cost. This is a test response to bound the P1 training objective, not a simultaneous policy or a lower dual solver.

## Training and evaluation

For conditional exit logit $z_t$, let $h_t=\operatorname{sigmoid}(z_t)$ and $r_t=\prod_{s<t}(1-h_s)$. The envelope gradient is
$$
\frac{\partial F^*}{\partial z_t}=
\tfrac12p_0 r_t h_t(1-h_t)
\left[d_t-\mathbb E[d_J\mid J>t,\text{type }0]\right].
$$
The conditional expectation is computed by reverse recursion, including at limiting probabilities. A small logit gradient can arise just from saturation. The independent lower bound checks the objective itself. At any interior prior the continuing node has positive mass even when $r_t$ vanishes. Updating the cached complete-information solution with one continuing solve at each of $K$ times takes linear time for fixed dimensions. The numerical witness separately solves a dense $K$-dimensional system.

For homogeneous costs the value at fixed signaling probabilities is quadratic in the initial state. Along with normalized state $d=x/\|x\|$ and prior, the optional augmented network receives the entries of $4dd^\top$ in four dimensions. This preserves all original inputs and exposes the quadratic features to the first layer. Both versions use one conditional logit per continuing history. No disclosure time is supplied. Direct optimization has no network.

## Simultaneous response

After an exit the complete-information feedback solves the remaining game. Until exit P2 has observed only continuing labels, so its remaining free choices are a single sequence $v$ on this history. The current choice applies to both possible labels. Under deterministic dynamics all states before exit are affine functions of this sequence. The continuing control is unchanged by the encoder. Shifting the exit control by $3\delta$ adds an affine function of $v$ to that exit's payoff, by the square completion in the proof. Each shift is triggered by an affine slab in $v$.

For a fixed list of shifts, the response objective has Hessian $-H$, which we check is negative definite. Let $v_c$ maximize the quadratic for the list selected at the unshifted maximizer. Write $B_c$ for its unconstrained maximum. A list inconsistent with $v_c$ can still be used for the expansion. Flipping flag $i$ adds $e_i+g_i^\top(v-v_c)$. At distance $r=\|v-v_c\|_H$ the true payoff is bounded by

$$ B_c+\sum_{i\in A}(e_i)_++r\sum_{i\in A}\|g_i\|_{H^{-1}}-r^2/2. $$

Initially $A$ contains all positive-mass exit flags. Evaluate both candidate sequences with their actual flags to obtain a feasible score. The larger root where the displayed bound equals this score bounds the distance of every competitive sequence. Remove any flag whose switching boundary cannot intersect this ball and repeat. Maximizing the displayed parabola bounds the supremum even when a switch makes the payoff discontinuous. Floating-point endpoints are numerical estimates. The simultaneous P1 gap uses the upper endpoint minus an independently evaluated simultaneous lower security level at the identical state and prior. The primal witness above cannot supply this level.

## Reproduction

From the experiment checkout, with the project environment active, run

```sh
python -m pytest -q tests/test_ordered_effort.py
for seed in 0 1 2 3 4; do
  python -m experiments.cartpole_ordered "$seed" runs/direct --direct
  python -m experiments.cartpole_ordered "$seed" runs/plain
  python -m experiments.cartpole_ordered "$seed" runs/products --quadratic --updates 5000
  python -m experiments.cartpole_response runs/products "$seed" runs/score
  python -m experiments.cartpole_response runs/products "$seed" runs/sensitivity --delta 0.000001
done
```

The primary comparison uses 64 contexts paired with the archived simultaneous lower values. Since these contexts also helped diagnose saturation, a further 128 new contexts are used for a paired comparison to immediate separation. Each run records optimization time excluding audits and process peak resident memory including evaluation. The simultaneous response is recalculated with frozen probabilities and controls at each saved iteration. These comparisons refer only to unbounded linear dynamics. No nonlinear simulator claim follows.
