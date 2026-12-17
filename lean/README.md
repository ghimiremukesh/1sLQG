# Lean proofs for one-sided LQ games

The library formalizes the mathematical arguments behind the tree recursion, the strategy certificates and the examples. It uses finite-dimensional real control spaces, finite horizons and measurable policies. The [proof map](#proof-map) gives the hypotheses and scope of each result.

## Reproduce

With Elan installed, run the following commands from the repository root. The first Lake command fetches the mathlib build cache for the imports in this library. The toolchain is Lean 4.34.0 and the dependency revisions are pinned in `lake-manifest.json`.

```sh
cd lean
lake exe cache get $(awk '/^import Mathlib\./ {print $2}' Signaling/*.lean | sort -u)
./check.sh
```

[check.sh](check.sh) checks the module list and builds the library with warnings treated as errors. [Audit.lean](Audit.lean) follows the transitive axiom dependencies of every declaration from a project module, including definitions and private helpers. It permits only Lean's standard propositional extensionality, classical choice and quotient soundness. A proof placeholder, a custom axiom or an unapproved external proof oracle fails the check.

To inspect the exact hypotheses of a theorem in the Lean editor, import the library and use `#check`. For example,

```lean
import Signaling
#check Signaling.Timing.transfer
#check Signaling.Timing.optimal
#check Signaling.weak_transfer
#check Signaling.uniform_one_atomic
#check Signaling.one_atomic
#print axioms Signaling.one_atomic
#check Signaling.Example.Four.counterexample
#print axioms Signaling.Example.Four.counterexample
#check Signaling.Logits.fromModel
#check Signaling.Binary.Game.security
```

## Proof map

| Paper | Entry points | Checked statements |
| --- | --- | --- |
| Theorem 4.2 | [Saddle](Signaling/Saddle.lean), [Closure](Signaling/Closure.lean) | Strict diagonal pivots imply a unique joint saddle. The Schur update gives all three coefficients and posterior averaging preserves quadratic values throughout the tree. |
| Binary splitting remark | [Splitting](Signaling/Splitting.lean), [BinaryUpdate](Signaling/BinaryUpdate.lean), [BinaryTree](Signaling/BinaryTree.lean) | Derive the scalar excess from the full Riccati update. One schedule of pooling or revelation minimizes the cost over all binary posterior trees for every initial state and prior. |
| Theorem 6.1 and §8.1 | [Gaps](Signaling/Gaps.lean), [Primal](Signaling/Primal.lean), [BellmanBounds](Signaling/BellmanBounds.lean) | The encoded tree and a common affine opponent bracket the ordered value. The difference bounds the sum of both simultaneous deviation gaps. Feasible numerical responses give a lower estimate of exploitability. |
| Theorem 8.1 | [Strategy](Signaling/Strategy.lean), [Security](Signaling/Security.lean), [Certificate](Signaling/Certificate.lean), [Timings](Signaling/Timings.lean), [PolicySecurity](Signaling/PolicySecurity.lean) | Strict projected curvature, a finite guarantee and an interior prior give a measurable deterministic maximizer. The two comparison games imply both security hypotheses. |
| Proposition A.1 | [Comparison](Signaling/Comparison.lean), [Uniform](Signaling/Uniform.lean) | The two diagonal tests give the comparison tower, the edge signs and the inverse bounds throughout any tree. |
| Proposition A.2 | [Logits](Signaling/Logits.lean), [Approximation](Signaling/Approximation.lean), [CrossTree](Signaling/CrossTree.lean), [Family](Signaling/Family.lean), [Posteriors](Signaling/Posteriors.lean), [Construction](Signaling/Construction.lean) | Continuous feedback from the comparison tower, Bayes consistency, row smoothing, path overlap, boundary continuity, attainment of both minima and the finite-logit error bound. |
| Proposition A.3 | [Smooth](Signaling/Smooth.lean), [Clipping](Signaling/Clipping.lean), [Descent](Signaling/Descent.lean), [Stationarity](Signaling/Stationarity.lean) | [Domains](Signaling/Domains.lean) supplies the two saddle certificates. [Coordinates](Signaling/Coordinates.lean) matches the coefficient update with Riccati elimination. [Composition](Signaling/Composition.lean) and [SmoothTree](Signaling/SmoothTree.lean) prove regularity. [Optimization](Signaling/Optimization.lean) constructs the backtracking run, bounds the rate and proves stationarity of its subsequential limits. |
| Lemma A.4 | [Encoding](Signaling/Encoding.lean), [Decode](Signaling/Decode.lean) | Greedy offset existence, displacement, separation, measurability and the posterior obtained by observing the encoded control. |
| Proposition A.5 | [Penalty](Signaling/Penalty.lean), [ControlBook](Signaling/ControlBook.lean), [EncodedPlay](Signaling/EncodedPlay.lean) | Starting with the encoded controls and type-dependent branch probabilities, derive a measurable decoder, the exact Schur penalty and both bounds on the supremum against randomized responses. |
| Proposition A.6 | [Response](Signaling/Response.lean), [PublicResponse](Signaling/PublicResponse.lean) | Optimal response to the same public affine feedback for all types, including arbitrary type-dependent mixtures of control paths. |
| Hexner grid | [Tracking](Signaling/Tracking.lean), [Innovations](Signaling/Innovations.lean), [Hexner](Signaling/Hexner.lean) | Orthogonal projection on nested information spaces, adapted tracking, the unique minimizing grid time, acceleration bounds for bounded posterior histories and the continuous scalar minimizer. |
| Proposition C.1 | [Binary](Signaling/Binary.lean), [Elimination](Signaling/Elimination.lean), [Dual](Signaling/Dual.lean), [Execution](Signaling/Execution.lean), [Plans](Signaling/Plans.lean) | Convexification, both augmented-state Schur steps, measurable actions, propagation of the supporting guarantee and security against compatible private seeds. |
| Proposition C.2 | [Causality](Signaling/Causality.lean), [OneAtom](Signaling/OneAtom.lean), [Feedback](Signaling/Feedback.lean) | Causal feedback, Jensen transfer and strict second variation from the comparison gains. |
| Proposition C.3 | [FourMove](Signaling/FourMove.lean), [FourDynamics](Signaling/FourDynamics.lean), [Counterexample](Signaling/Counterexample.lean) | Both orders of optimization give −1/2 for both timings. P2 attains this value with two actions at one move. Every deterministic P2 has security at most −211/400. |

## One-atomic strategies

A causal map on input strings has to agree at time k whenever the two histories agree strictly before k. The random strategy is simulated against each corrected input. The proof takes the mean of those controls and solves the feedback equations to give a policy in the physical inputs. [Moments](Signaling/Moments.lean) proves preservation of square integrability in the strict case.

[Selection](Signaling/Selection.lean), [Viability](Signaling/Viability.lean) and [Attainment](Signaling/Attainment.lean) prove measurable selection, closedness of the viable targets and existence of a maximizer. The upper comparison in `one_atomic` tests randomized policies against fixed corrected plans. Both timings allow those plans. The attaining policy gives a pathwise guarantee for every physical input string, which `adaptive_floor` integrates against arbitrary compatible deviations. These are existence arguments using classical choice.

`Timing.observes` distinguishes the two games. In simultaneous play P1 sees only controls strictly before the current move. In lower play the current P2 control is also visible. P2 sees only completed moves in both. The proof constructs the unique joint play from independent private seeds. `Timing.transfer` uses a single D across types and transfers guarantees against compatible policies. `Timing.optimal` proves that under strict curvature, an interior prior and a finite security floor the same deterministic policy attains the maximin in both games.

## The four-move counterexample

`Signaling.Example.Four.counterexample` takes a single Boolean argument. Choose `false` for simultaneous play or `true` for lower play, where P1 observes the current P2 action. [FourMove](Signaling/FourMove.lean) defines the policy classes, plays all four moves and checks square integrability under the product of the private seed laws. [FourDynamics](Signaling/FourDynamics.lean) recovers the payoff from the linear transition and quadratic costs and proves the strict stage saddle inequalities for a known type.

[Orders](Signaling/Orders.lean) first proves an abstract result for games satisfying four hypotheses about the responses and their payoffs. The theorem `Four.restrictions` proves all four for this game. [InformedTests](Signaling/InformedTests.lean) constructs the responses to P2, [CoinMove](Signaling/CoinMove.lean) implements P2’s draw with a uniform seed and [UninformedTests](Signaling/UninformedTests.lean) integrates the resulting payoffs. The proof uses the payoff identities in [Example](Signaling/Example.lean), the finite responses and tail estimates in [Menu](Signaling/Menu.lean) and the value bounds in [Value](Signaling/Value.lean).

## Representation and scope

* A.5 represents a response to a fixed finite policy tree by a table indexed by decoded commands at each history. `Node.table_decoded` realizes the table from the observed control. `Executed.worst_response` uses a pure response for the lower inequality. For the upper inequality it allows any distribution of tables with integrable cost.
* A.6 takes the positive-prior types as its index set. The dynamics and affine policy are shared. The proof handles all realized control paths and their integrable cost mixtures.
* For Theorem 6.1, `Primal.certificate` represents the Bellman value by the infimum of finite upper costs. `Upper.law` permits general square-integrable actions and requires the posterior to average to the prior. `Upper.finite` includes distinct encoded actions. An infinite response supremum has no finite upper cost. `gap_from_certificates` gives the strategy form separately. Equivalence of the two representations is outside these proofs.
* The simultaneous game enters `Primal.certificate` through two facts. The pair cost belongs to both response sets and simultaneous P2 responses are among the ordered ones, since P2 may ignore the current P1 action. These inclusions are hypotheses of that theorem.
* The cost in `Certificate` is a quadratic in stacked inputs. The dynamics and stage costs specify its Hessian through the trajectory quadratic form. Public histories are represented by control prefixes.
* For A.2, `fromModel` starts with the comparison tower and an unsolved tree. Its inputs specify the conditional probabilities, stage matrices and running costs. The rows and matrices vary continuously in the belief and signaling coordinates, and each stage matrix represents the conditional mean running cost. `Model.solve` derives the strict pivots and continuous feedback for this tree.
* `finite_logits` uses compactness of the Bayes-consistent domain and covers all signaling laws. An impossible observation permits a fallback posterior. Subsequent rows must still satisfy Bayes’ rule. The proof compares one realized path with P1 from one tree and P2 from the other. It bounds costs over all these pairs, including each tree paired with itself. This choice of the existential constant M gives a direct proof at zero-mass histories.
* The smoothness lemmas cover softmax, Bayes, averaging, inversion at a strict pivot, the Schur update, quadratic evaluation and the gradient. The induction in `root_regular` starts from constant prior weights and allows zero prior weights. `Projected.tree_backtracking` works for smooth logit parametrizations, including coordinate tables. Its `Domain` is supplied by `comparisonDomain` or `separableDomain`.
* In the binary ordered game, `Game.security` constructs a single pair of plans. At each move the chosen control is jointly measurable in the initial parameters and the observations available at that move. The security bounds hold for these same plans under every compatible distribution of the opponent’s private seed.
* The formal statements start from these mathematical representations. Each representation makes its assumptions explicit. The audit covers the Lean library. Matching those assumptions to the prose remains a mathematical review step. It does not certify the experiment code, benchmark matrices or numerical runs.
