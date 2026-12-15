# Common causal correction for P2

For each unrestricted LQ grid define $G_j=[A^{K-1}B_j,\ldots,B_j]$ and $G=[G_1,G_2]$. The Hessian in stacked $U,V$ is
$$
 M_i=\tau\operatorname{diag}(I_K\otimes R_i,-I_K\otimes S_i)+G^\top Q_iG.
$$
The state and target affect the affine part. Use a single strictly block lower triangular $D$ for all types. Check $[D;I]^\top M_i[D;I]\preceq0$ for every type. With $U=W+DV$ the plan $W$ remains inferable from past controls. Against fixed $W$, average P2's response over its private randomness. Concavity gives weakly higher security for each type by Jensen's inequality. This argument assumes measurable strategies, publicly observed completed controls and finite second moments on the relevant plays. It transfers attained guarantees. A proof of optimality or a solver requires additional work.

The upper Riccati gains define $\delta u_k=K^+_{1,k}\delta x_k$ with initial variation zero. Stacking gives $D$. Define $L\delta V$ to have blocks $\delta v_k-K^+_{2,k}\delta x_k$. For the upper game the projected Hessian equals $L^\top\operatorname{diag}(H^+_{vv,k})L$. The unit block lower triangular map $L$ is invertible. The exact stage comparison thus implies strict negativity also for every dominated type. This argument concerns the exact upper recursion. Outward rational bounds on that recursion verify the signs of its stage blocks.

Run from the repository root with the test environment.

```sh
python -m experiments.causal_comparison
python -m pytest -q tests/test_causal_comparison.py tests/test_saddle_certificate.py
```

The script also constructs the full payoff matrices independently in double precision, compares both sides of the identity and reports the largest eigenvalue per type. The integer margin is the rational lower bound on the stage margin multiplied by one million and rounded down. It is not the eigenvalue of the stacked matrix. The numerical check with $D=0$ fails for CartPole and manipulation. The common correction succeeds on all seven grids. The four-move test exhibits disjoint requirements for a common correction, even though each type separately has one. Failure of this sufficient condition alone says nothing conclusive about the need for mixing. No analogous claim is made for control boxes or nonlinear simulators.

## The four-move security gap

The four-move example in the paper uses a different argument to establish the need for mixing. P2 can guarantee −1/2 by randomizing at move 1. Every deterministic P2 policy has security at most −211/400, a loss of at least 11/400. The proof checks both orders of optimization and both information patterns. It requires each policy to produce square-integrable controls against every fixed open-loop opponent sequence. For adaptive opponents the proof uses responses with finitely many possible actions to ensure compatibility.

The [exact arithmetic regression](../tests/test_causal_comparison.py) checks the payoff cancellation, the two rounding bounds at selected points and the deterministic separation. The proof in the paper handles the full continuous action spaces.
