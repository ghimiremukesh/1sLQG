# Lean proofs for one-sided LQ games

The statements use real inner product spaces, finite horizons and Borel policies. The formalization is in progress. The scope below describes the statements checked so far.

## Reproduce

Install Elan, then run these commands from this directory. The first command downloads the mathlib build cache for the imports used here. The toolchain and dependency revisions are pinned.

```sh
lake exe cache get $(awk '/^import Mathlib\./ {print $2}' Signaling/*.lean | sort -u)
./check.sh
```

The build treats warnings as errors. The script checks the module list, builds the library and runs [Audit.lean](Audit.lean). For every declaration from a Signaling module, including private helpers, the audit follows transitive dependencies and permits only Lean's standard propositional extensionality, classical choice and quotient soundness. In particular, proofs using a placeholder or an extra axiom fail the audit. A passing audit concerns the statements below. The numerical experiments are separate.

## Proof map

| Manuscript | Main declarations | Scope |
| --- | --- | --- |
| Theorem 4.2 | [solve_saddle](Signaling/Saddle.lean), [Stage.edge and closure](Signaling/Closure.lean) | Strict diagonal pivots, unique joint saddle, all three reduced coefficients and induction on the fixed tree. |
| Binary splitting remark | [Splitting](Signaling/Splitting.lean) | Dispersion identity, posterior variance, and optimality of pooling or revelation by induction over arbitrary binary splits. |
| Theorem 6.1 and §8.1 | [strategy_gap and approximate_exploitability](Signaling/Gaps.lean) | Given the ordered strategy embedding and the upper certificate, prove the simultaneous bracket and both deviation bounds. Quantify the shortfall from using feasible responses. |
| Theorem 8.1 and Proposition C.2 | [common_correction](Signaling/OneAtom.lean), [one_atomic and adaptive_floor](Signaling/Security.lean) | Common projected curvature given in stacked controls. Weak transfer and strict attainment for a positive prior. |
| Proposition A.1 | [compare_step and inverse_bound](Signaling/Comparison.lean) | [Uniform](Signaling/Uniform.lean) constructs the tower from the two diagonal tests and propagates the comparison and inverse estimates through an arbitrary finite tree. |
| Proposition A.2 | [Logits](Signaling/Logits.lean) and [Approximation](Signaling/Approximation.lean) | Smoothing, path overlap and both minima for normalized path masses. The continuity proof uses bounded costs for the two crossed feedbacks. |
| Proposition A.3 | [Descent](Signaling/Descent.lean) and [Stationarity](Signaling/Stationarity.lean) | [Smooth](Signaling/Smooth.lean) checks softmax, posterior averaging, Bayes, the strict-pivot inverse, Schur products, evaluation and the gradient. From a continuously differentiable gradient on a compact convex set, establish the Lipschitz estimate, termination, step floor, finite-iteration bound and stationarity of subsequential limits. |
| Lemma A.4 | [Encoding](Signaling/Encoding.lean) | First legal offset, separation and displacement, [measurability and branch posterior](Signaling/Decode.lean). |
| Proposition A.5 | [eliminate_v, centered_response and encoded_bound](Signaling/Penalty.lean) | Eliminate the current maximizing control, bound its cost increase by the Schur curvature and propagate the allowance in the decoded Bellman recursion. |
| Proposition A.6 | [best_response and informed_response](Signaling/Response.lean) | Affine P2, arbitrary P1 control paths and type-dependent mixtures of paths. The minimizing paths are attained. |
| Hexner grid | [Tracking](Signaling/Tracking.lean), [Innovations](Signaling/Innovations.lean) and [Hexner](Signaling/Hexner.lean) | L² projection, adapted tracking, exact unique minimizing time and scalar acceleration comparisons. |
| Proposition C.3 | [Example](Signaling/Example.lean), [Menu](Signaling/Menu.lean), [Value](Signaling/Value.lean), [Orders](Signaling/Orders.lean) | Both security directions in the four-move game, including finite-menu compatibility and the deterministic gap. The common payoff relation must agree with the observed histories defined in `Restrictions`. |
| Proposition C.1 | [Binary](Signaling/Binary.lean), [Elimination](Signaling/Elimination.lean), [Dual](Signaling/Dual.lean) | Augmented-coordinate Schur steps, exact interval convexification, supporting-vector propagation and a pair of pure contingent plans from the local Bellman eliminations. |

The proof of Theorem 8.1 uses full input strings with strict prefix dependence proved in [Causality](Signaling/Causality.lean). The set `Tested` asks only for guarantees against type-dependent fixed corrected plans. Both timings allow all these plans. The selected strategy dominates every such guarantee and gives a pointwise floor against every physical control string. This also covers adaptive inputs by integration. [Selection](Signaling/Selection.lean), [Viability](Signaling/Viability.lean) and [Attainment](Signaling/Attainment.lean) prove measurable selection, closedness and existence of a maximizing target in corrected coordinates. [Moments](Signaling/Moments.lean) checks square integrability. These are existence proofs using classical choice.

[Feedback](Signaling/Feedback.lean) constructs the strictly causal correction from the comparison gains. [Certificate](Signaling/Certificate.lean) takes the stacked Hessian as its trajectory quadratic form and proves strict negativity and the finite lower guarantee from the comparison recursions.

The map lists checked results at their stated interfaces. Work remains on deriving all of these interfaces directly from the game data and on supporting calculations. No claim of whole-paper verification is made.
