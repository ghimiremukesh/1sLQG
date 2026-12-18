# Lean proofs for one-sided LQ games

The library formalizes the mathematical arguments behind the tree recursion, the strategy certificates and the examples. It uses finite-dimensional real control spaces, finite horizons and measurable policies. The [proof map](#proof-map) gives the hypotheses and scope of each result.

## Reproduce

With Elan installed, run the following commands from the repository root. The first Lake command fetches the mathlib build cache for the imports in this library. The toolchain is Lean 4.34.0 and the dependency revisions are pinned in `lake-manifest.json`.

```sh
cd lean
lake exe cache get $(awk '/^import Mathlib\./ {print $2}' Signaling/*.lean | sort -u)
sh check.sh
```

[check.sh](check.sh) checks the module list and builds the library with warnings treated as errors. [Audit.lean](Audit.lean) follows the transitive axiom dependencies of every declaration from a project module, including definitions and private helpers. It permits only Lean's standard propositional extensionality, classical choice and quotient soundness. A proof placeholder, a custom axiom or an unapproved external proof oracle fails the check.

To inspect the exact hypotheses of a theorem in the Lean editor, import the library and use `#check`. For example,

```lean
import Signaling
#check Signaling.FixedTree.solve
#check Signaling.Width.group_gradients
#check Signaling.Width.compress_prior
#check Signaling.Width.Example.forced_masses
#check Signaling.Disclosure.lower_bound
#check Signaling.Splitting.SharedInput.yaw_separation
#check Signaling.Primal.strategy_gap
#check Signaling.Timing.all_floors
#check Signaling.Timing.strict_moments
#check Signaling.Timing.uniform_optimal
#check Signaling.Timing.transfer
#check Signaling.Timing.optimal
#check Signaling.weak_transfer
#check Signaling.uniform_one_atomic
#check Signaling.one_atomic
#print axioms Signaling.one_atomic
#check Signaling.Example.Four.counterexample
#print axioms Signaling.Example.Four.counterexample
#check Signaling.Logits.fromModel
#check Signaling.Binary.Physical.Grid.attains
#print axioms Signaling.Binary.Physical.Grid.attains
#check Signaling.Binary.Game.security
```

## Proof map

| Paper | Entry points | Checked statements |
| --- | --- | --- |
| Theorem 4.2 | [Saddle](Signaling/Saddle.lean), [Closure](Signaling/Closure.lean), [FixedTree](Signaling/FixedTree.lean) | Strict diagonal pivots imply a unique joint saddle. The Schur update gives all three coefficients and posterior averaging preserves quadratic values throughout the tree. |
| Binary splitting remark | [Splitting](Signaling/Splitting.lean), [BinaryUpdate](Signaling/BinaryUpdate.lean), [BinaryTree](Signaling/BinaryTree.lean) | Derive the scalar excess from the full Riccati update. One schedule of pooling or revelation minimizes the cost over all binary posterior trees for every initial state and prior. |
| Appendix B.3 | [SharedInput](Signaling/SharedInput.lean) | For a common input through the sum of the controls, the saddle inequalities with opposite commands give the sign of the coefficient. If all coefficients are nonnegative, revealing immediately attains the minimum excess. If all are nonpositive, pooling throughout does. For the nominal splits this concerns labels. The yaw stationarity equations separately give an 8/17 difference in TwoArmLift's opening P1 controls. |
| Theorem 4.3 and Appendix A.6 | [Width](Signaling/Width.lean), [WidthExample](Signaling/WidthExample.lean) | For a finite family, regroup the branches preserving the response gradient with at most m₂ + 1 active elements per group. Compress a mixture of posteriors to at most I elements at the same prior without increasing cost. Check the common maximum and the example forcing masses 1/4, 1/2, 1/4 on three different posteriors. |
| Theorem 6.1 and §8.1 | [Gaps](Signaling/Gaps.lean), [Primal](Signaling/Primal.lean), [BellmanBounds](Signaling/BellmanBounds.lean), [Paired](Signaling/Paired.lean), [IntegralGame](Signaling/IntegralGame.lean) | The encoded tree and a common affine opponent bracket the ordered Bellman value. The difference bounds the sum of both simultaneous deviation gaps for that pair. Feasible numerical responses give a lower estimate of exploitability. |
| Proposition 7.1 | [Disclosure](Signaling/Disclosure.lean) | Balance on successive concealment events implies balance on the event of disclosure on a given move, tested against the same statistic of preceding actions. Integrate a lower bound at an arbitrary bounded random date. |
| Theorem 8.1 | [Strategy](Signaling/Strategy.lean), [Security](Signaling/Security.lean), [Certificate](Signaling/Certificate.lean), [Timings](Signaling/Timings.lean), [PolicySecurity](Signaling/PolicySecurity.lean) | Strict projected curvature, a finite guarantee and an interior prior give a measurable deterministic maximizer. The two comparison games imply both security hypotheses. |
| Proposition A.1 | [Comparison](Signaling/Comparison.lean), [Uniform](Signaling/Uniform.lean) | The two diagonal tests give the comparison tower, the edge signs and the inverse bounds throughout any tree. |
| Proposition A.2 | [Logits](Signaling/Logits.lean), [Approximation](Signaling/Approximation.lean), [CrossTree](Signaling/CrossTree.lean), [Family](Signaling/Family.lean), [Posteriors](Signaling/Posteriors.lean), [Construction](Signaling/Construction.lean) | Continuous feedback from the comparison tower, Bayes consistency, row smoothing, path overlap, boundary continuity, attainment of both minima and the finite-logit error bound. |
| Proposition A.3 | [Smooth](Signaling/Smooth.lean), [Clipping](Signaling/Clipping.lean), [Descent](Signaling/Descent.lean), [Stationarity](Signaling/Stationarity.lean) | [Domains](Signaling/Domains.lean) supplies the two saddle certificates. [Coordinates](Signaling/Coordinates.lean) matches the coefficient update with Riccati elimination. [Composition](Signaling/Composition.lean) and [SmoothTree](Signaling/SmoothTree.lean) prove regularity. [Optimization](Signaling/Optimization.lean) constructs the backtracking run, bounds the rate and proves stationarity of its subsequential limits. |
| Lemma A.4 | [Encoding](Signaling/Encoding.lean), [Decode](Signaling/Decode.lean) | Greedy offset existence, displacement, separation, measurability and the posterior obtained by observing the encoded control. |
| Proposition A.5 | [Penalty](Signaling/Penalty.lean), [ControlBook](Signaling/ControlBook.lean), [EncodedPlay](Signaling/EncodedPlay.lean) | Starting with the encoded controls and type-dependent branch probabilities, derive a measurable decoder, the exact Schur penalty and both bounds on the supremum against randomized responses. |
| Proposition A.6 | [Response](Signaling/Response.lean), [PublicResponse](Signaling/PublicResponse.lean) | Optimal response to the same public affine feedback for all types, including arbitrary type-dependent mixtures of control paths. |
| Hexner grid | [Tracking](Signaling/Tracking.lean), [Innovations](Signaling/Innovations.lean), [Hexner](Signaling/Hexner.lean) | Orthogonal projection on nested information spaces, adapted tracking, the unique minimizing grid time, acceleration bounds for bounded posterior histories and the continuous scalar minimizer. |
| Proposition C.1 | [Binary](Signaling/Binary.lean), [Elimination](Signaling/Elimination.lean), [Dual](Signaling/Dual.lean), [Execution](Signaling/Execution.lean), [Plans](Signaling/Plans.lean), [Augmented](Signaling/Augmented.lean), [PhysicalGame](Signaling/PhysicalGame.lean) | Starting with two costs sharing the terminal Hessian, derive the augmented quadratic, both ordered Schur steps and convexification. The same deterministic plan attains the lower value and guarantees it in simultaneous play. |
| Proposition C.2 | [Causality](Signaling/Causality.lean), [OneAtom](Signaling/OneAtom.lean), [Feedback](Signaling/Feedback.lean), [PolicySecurity](Signaling/PolicySecurity.lean) | Causal feedback, Jensen transfer, strict second variation from the comparison gains and one deterministic replacement preserving every finite typewise guarantee. |
| Proposition C.3 | [FourMove](Signaling/FourMove.lean), [FourDynamics](Signaling/FourDynamics.lean), [Counterexample](Signaling/Counterexample.lean) | Both orders of optimization give −1/2 for both timings. P2 attains this value with two actions at one move. Every deterministic P2 has security at most −211/400. |

## One-atomic strategies

A causal map on input strings has to agree at time k whenever the two histories agree strictly before k. The random strategy is simulated against each corrected input. The proof takes the mean of those controls and solves the feedback equations to give a policy in the physical inputs. [Moments](Signaling/Moments.lean) proves preservation of square integrability in the strict case.

[Selection](Signaling/Selection.lean), [Viability](Signaling/Viability.lean) and [Attainment](Signaling/Attainment.lean) prove measurable selection, closedness of the viable targets and existence of a maximizer. The upper comparison in `one_atomic` tests randomized policies against fixed corrected plans. Both timings allow those plans. The attaining policy gives a pathwise guarantee for every physical input string, which `adaptive_floor` integrates against arbitrary compatible deviations. These are existence arguments using classical choice.

`Timing.observes` distinguishes the two games. In simultaneous play P1 sees only controls strictly before the current move. In lower play the current P2 control is also visible. P2 sees only completed moves in both. The proof constructs the unique joint play from independent private seeds. Compatibility means that the realized controls have finite second moments. Every admissible P2 strategy passes this test against each fixed corrected plan.

* Under weak curvature, `Timing.all_floors` uses one correction D for every type. A single deterministic replacement preserves every finite guarantee of the original policy. If security is −∞ for one type, the guarantees for other types are still preserved.
* `Timing.strict_moments` shows that strict curvature and a finite floor for one protected type suffice for the replacement to map square-integrable inputs to square-integrable responses.
* Under strict curvature for all types, an interior prior and a finite security floor, `Timing.optimal` proves that the same deterministic policy attains the maximin in both games. `Timing.uniform_optimal` derives this conclusion from the comparison recursions. These are sufficient conditions. They do not give an algorithm for computing the policy or imply it is affine.

## The four-move counterexample

`Signaling.Example.Four.counterexample` takes a single Boolean argument. Choose `false` for simultaneous play or `true` for lower play, where P1 observes the current P2 action. [FourMove](Signaling/FourMove.lean) defines the policy classes, plays all four moves and checks square integrability under the product of the private seed laws. [FourDynamics](Signaling/FourDynamics.lean) recovers the payoff from the linear transition and quadratic costs and proves the strict stage saddle inequalities for a known type.

[Orders](Signaling/Orders.lean) first proves an abstract result for games satisfying four hypotheses about the responses and their payoffs. The theorem `Four.restrictions` proves all four for this game. [InformedTests](Signaling/InformedTests.lean) constructs the responses to P2, [CoinMove](Signaling/CoinMove.lean) implements P2’s draw with a uniform seed and [UninformedTests](Signaling/UninformedTests.lean) integrates the resulting payoffs. The proof uses the payoff identities in [Example](Signaling/Example.lean), the finite responses and tail estimates in [Menu](Signaling/Menu.lean) and the value bounds in [Value](Signaling/Value.lean).

## Representation and scope

* In Theorem 4.2, `FixedTree.Tree` contains state-independent weights, posteriors and child trees. Zero-probability branches can be dropped. `FixedTree.Value` defines evaluation by the two players' saddle inequalities for the dynamics and posterior-averaged costs. `FixedTree.solve` constructs an evaluation from the strict pivots and proves uniqueness of its value. `Stage.edge` gives the unique controls and all three coefficients.
* A.5 represents a response to a fixed finite policy tree by a table indexed by decoded commands at each history. `Node.table_decoded` realizes the table from the observed control. `Executed.worst_response` uses a pure response for the lower inequality. For the upper inequality it allows any distribution of tables with integrable cost.
* A.6 takes the positive-prior types as its index set. The dynamics and affine policy are shared. The proof handles all realized control paths and their integrable cost mixtures.
* In Theorem 6.1, `Primal.strategy_gap` uses the Bellman equation in Section 3. `Costs.law` takes the type-conditional distributions on the Borel action space and requires the Bayes identity on each measurable event. `public_law` derives the public mixture. `AtAction` uses a single response for all types at the observed control. The supremum is taken after averaging over the posterior and before integrating over observed controls.
* `bellman` takes the infimum over finite integrable candidates, with an explicit sum for distinct atoms. `bounded` rules out an unbounded decrease in the presence of the affine certificate. `direct` supplies finite candidates along the encoded tree and proves the bracket for the resulting infimum. `Upper` is an auxiliary relation used in the lower-bound proof.
* `Policy.simultaneous` requires a common current P2 control across branches, then allows different continuations after the move becomes public. `Policy.ignore_current` proves the inclusion in ordered responses. `Policy.playAffine` constructs the actual pair. Both unilateral improvements use its payoff.
* The cost in `Certificate` is a quadratic in stacked inputs. The dynamics and stage costs specify its Hessian through the trajectory quadratic form. Public histories are represented by control prefixes.
* For A.2, `fromModel` starts with the comparison tower and an unsolved tree. Its inputs specify the conditional probabilities, stage matrices and running costs. The rows and matrices vary continuously in the belief and signaling coordinates, and each stage matrix represents the conditional mean running cost. `Model.solve` derives the strict pivots and continuous feedback for this tree.
* `finite_logits` uses compactness of the Bayes-consistent domain and covers all signaling laws. An impossible observation permits a fallback posterior. Subsequent rows must still satisfy Bayes’ rule. The proof compares one realized path with P1 from one tree and P2 from the other. It bounds costs over all these pairs, including each tree paired with itself. This choice of the existential constant M gives a direct proof at zero-mass histories.
* The smoothness lemmas cover softmax, Bayes, averaging, inversion at a strict pivot, the Schur update, quadratic evaluation and the gradient. The induction in `root_regular` starts from constant prior weights and allows zero prior weights. `Projected.tree_backtracking` works for smooth logit parametrizations, including coordinate tables. Its `Domain` is supplied by `comparisonDomain` or `separableDomain`.
* For C.1, `Physical.terminal_mean` evaluates the augmented quadratic at the physical state and binary mean. `Dynamics.transition` and `Dynamics.running` recover one physical move. `Grid.compile` proves payoff equality for the whole horizon. `Grid.integrable` derives integrability from the second moments of the controls actually played.
* `Grid.attains` uses independent private seeds. A lower-game P2 candidate must induce square-integrable controls against the informed policy used for the upper inequality. The attaining deterministic P2 plan protects the same value in simultaneous play. This statement uses a measurable maximizing choice and does not prescribe how numerical code should break ties.
* For Theorem 4.3, the inputs to the reductions are finite lists of conditional gradients, posteriors and costs. The construction of these lists from the Bellman recursion, the induction attaching continuation trees and the compactness step giving a strictly positive cost for all binary trees in the example are in Appendix A.6. The [two-move example](../experiments/tree_width.py) also evaluates the game with the tree solver.
* For Proposition 7.1, the input to the date argument is a family of centered integrals, as obtained from the posterior condition in Appendix B.2. The coupling of the two plays and the finite approximation of the response are in the paper. The [landing calculation](../experiments/landing_disclosure.py) verifies the rational inequalities separately.
* The formal statements start from these mathematical representations. Each representation makes its assumptions explicit. The audit covers the Lean library. Matching those assumptions to the prose remains a mathematical review step. It does not certify the experiment code, benchmark matrices or numerical runs.
