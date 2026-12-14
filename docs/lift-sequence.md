# A finite continuation game for native TwoArmLift

This diagnostic tests whether the gains seen in [native replay](lift-ilqr.md)
persist after solving the finite response game. It uses the original
32-move ordered training tree, fixed reset 940001 and seed 2. The
simulator, objective, action bounds and signal probabilities are
unchanged. The restrictions are on the policy library and switch
times. This game does not provide a stationary solution of the
continuous problem or a simultaneous deployment policy.

## Why solve for mixtures?

Start with the terminal-pose endpoint. Each player may independently
keep the original commands or switch to one of 13 continuations at
an eligible edge. A player can switch at most once along a path.
The eligible moves are 1, 17, 25 and 29. Decisions depend on the
ordered signal history. Each player's plan is drawn independently
and does not react to the other player's library choice.

The 13 alternatives are six controls from smoothed updates 0, 3,
6, 8, 10 and 11, two rescalings, zero and four perturbations.
The bank is held fixed throughout. In particular the perturbations
are relative to the original controls, never to a new opponent.

First we let P1 take a best response against the original P2. Then
we [alternated exact best responses](../results/diagnostics/lift-sequence/exchange.json)
in this finite family. The command arrays after updates 3 and 7 of
the alternating loop agree exactly, with the same player to act.
The four-update cycle motivates solving for mixtures. A cycle alone
does not prove that pure equilibria are absent.

## Realization probabilities

For each player associate a nonnegative number x(e,b) with switching
at edge e to continuation b. It is the unconditional probability of
making that switch given the signal path, including the probability of
waiting earlier. Stack these variables into x. Write M for the matrix
with one row per leaf and one column per switch. A column is the
indicator of all paths containing its edge. The constraints are

    x >= 0,   M x <= 1.

These inequalities suffice. At an eligible edge that has been reached
without switching, divide each switch probability by one minus the
sum of its ancestors' switch probabilities. If this denominator is
zero the conditional choice is immaterial. The resulting plan has
the required probabilities by induction. Common edges have one shared
decision. There are 988 variables per player and 33 path constraints.

Each leaf has 53 possibilities per player, consisting of no switch
and 13 continuations at each of four depths. The no-switch
probability is one minus the sum of the path's switch probabilities.
For fixed controls, store each leaf's two costs separately, one per
type. Weighting by the two joint masses and expanding the expected
cost gives

    constant + gᵀx + hᵀy + xᵀC y.

On a reduced set of variables with path constraints Mx ≤ 1 and Ny ≤ 1,
dualizing P2's maximizing linear program gives the minimization

    min gᵀx + 1ᵀz
    subject to Mx ≤ 1, Nᵀz ≥ h + Cᵀx, x ≥ 0, z ≥ 0.

The dual multipliers on the second block recover P2's realization
probabilities. We generate additional switch variables by computing
each player's best response over the **entire finite library**. Native
payoffs are cached only for pairs required by these operations. A
missing entry may be ignored only if its probability is zero in
every calculation using that array. The verifier checks coverage,
nonnegativity and common-prefix consistency, then recomputes both
response gaps by backward induction independently of the LP.

## First native result

At reset 940001, the [sequence of LP solves](../results/diagnostics/lift-sequence/seq.json)
ended at iteration 7 with a value of **0.531279802289063**.
The generated game used 90 P1 and 100 P2 switch variables. We
computed 14,880 of the 92,697 possible pairs of leaf continuations.
The last full finite best-response checks returned gains below
1e−12 for both players. Probabilities are fractional on every leaf.
This is one equilibrium in the library. It does not establish that
randomization is required in the underlying continuous game.

[Independent dynamic programming and native replay](../results/diagnostics/lift-sequence/seq-verify.json)
verified the value and gaps. All 179 positive-probability
leaf and action combinations were replayed from the same grasp.
The maximum discrepancy in a type cost was 1.11e−16 and both
grasps were present at all recorded moves.

### Signaling derivatives

For a fixed bank on a differentiable value branch, the derivative
with respect to a leaf and type mass is the expected cost for that
leaf and type under the two equilibrium plans. The feasibility
constraints are independent of the masses. The envelope calculation
therefore needs no derivative through the contact events that
generated the bank. This also means it does not differentiate a
change to the bank itself. At a change of optimal face the value
may fail to be differentiable.

We reconstructed the 64 independent log odds of the original binary
signal model from the 33 leaf masses. We then re-solved the LP at
both signs of a 1e−5 change to each log odds parameter. The maximum
[gradient discrepancy](../results/diagnostics/lift-sequence/seq-grad.json)
was 7.82e−12. The largest absolute unilateral gap in these solves
was 2.23e−16. The cached solver raises an error if it cannot verify
the requested mass vector against all allowed switches.

Using the original seed-2 network checkpoint at step zero reproduced
the initial masses. The [network check](../results/diagnostics/lift-sequence/seq-network.json)
gave gradient norm 0.001569291892 and directional slope
0.001569291891. One normalized gradient step of length 0.001
lowered the objective from 0.5312798023 to 0.5312782324.
This is a one-reset derivative check. The original training
checkpoints are untouched.

### Outside the action library

After the plan is drawn, allow a player to offset the last four
commands with a two-knot perturbation. For each of 29 signal histories
through move 28, choose the best of twelve fresh perturbations and
zero. Average over both plans **before** choosing each perturbation.
The deviator has no access to the opponent's private draw.
[These searches](../results/diagnostics/lift-sequence/seq-stress.json)
gave 0.00007462 for P1 and 0.00005226 for P2. Their sum 0.00012689
is a lower bound for the sum of gains in the larger ordered game.
The zero finite-game gap cannot be used as a bound on that sum.

### Reproduction

Run from the experiment repository after the native steps in
[lift-ilqr.md](lift-ilqr.md). The first two commands generate the
pure cycle and the finite LP. The network test uses the original
local reset records and step-zero LQ network.

~~~sh
python -m experiments.lift_exchange
python -m experiments.lift_sequence
python -m experiments.lift_sequence_verify
python -m experiments.lift_sequence_grad
python -m experiments.lift_sequence_network
python -m experiments.lift_sequence_stress
~~~

To check the archived equilibrium on a CPU without replaying
MuJoCo, run `python -m pytest -q tests/test_lift_sequence.py`.
The archive stores the two players' plans, the command library,
per-type payoffs and masks represented by missing entries in the
payoff cache. Every response to either plan has full payoff coverage.

## Sensitivity to the action library

We added one complete randomized plan per player, obtained by applying
the history-dependent perturbations found in the preceding test to
that player's original plan. The original randomization probabilities
inside these additional plans are frozen. A player chooses between
the added plan and the original finite family before the path is drawn.
The LP therefore gets one more column of ones in each incidence
matrix. Recombining the two original plans with their best perturbations
reproduces the two earlier gains to absolute tolerance 1e−12.

The [expanded value](../results/diagnostics/lift-sequence/expanded.json)
is 0.5312309967. [Independent replay](../results/diagnostics/lift-sequence/expanded-verify.json)
of all 409 supported path and command combinations reproduced both
type costs to 1.11e−16 and retained both grasps throughout.
The maximum [signaling derivative discrepancy](../results/diagnostics/lift-sequence/expanded-grad.json)
was 7.94e−12. Repeating the perturbation search with [fresh random
draws](../results/diagnostics/lift-sequence/expanded-stress.json)
found further gains of 0.00008391 for P1 and 0.00001422 for P2.
The fresh draws differ from those used to build the library, so the
two tests cannot by themselves measure the change in exploitability.

~~~sh
python -m experiments.lift_expand
python -m experiments.lift_expanded_verify
python -m experiments.lift_sequence_stress --expanded
~~~

## Does the first move favor disclosure?

At the original step-zero network let b₀ and b₁ denote the two
type-conditional probabilities of branch zero. Increase their
absolute difference while holding the branch's marginal frequency
fixed. For prior (p₀,p₁) the direction in probability coordinates
is sign(b₀ − b₁) times (p₁, −p₀). Keep all later conditional signals
unchanged. This increases the variance of the first posterior belief
for the same prior. A negative derivative of the value means P1
benefits locally from a more informative first signal.

| Training reset | LQ derivative | Native finite derivative |
|---|---:|---:|
| 940001 | −0.010117 | −0.005718 |
| 940002 | −0.013363 | −0.008157 |

On the first reset, adding the two response plans gave −0.005442.
[Direct re-solves](../results/diagnostics/lift-sequence/disclosure.json)
at ±1e−5 matched every slope to absolute error below 2e−10.
The LQ controls stayed inside the action bounds. The second reset
uses the same prior and frozen control library as the first, with its
own post-grasp state, native payoffs and network outputs. These are
the first two training samples. The comparison checks the direction
of a local change. It cannot identify the optimal revelation time
in the unrestricted contact game or isolate the effect of dynamics
from that of restricting the controls.

~~~sh
python -m experiments.lift_transfer
python -m experiments.lift_sequence_verify --second
python -m experiments.lift_pair_train
python -m experiments.lift_signal_check
~~~

The [second reset replay](../results/diagnostics/lift-sequence/second/seq-verify.json)
confirmed the equilibrium value 0.5331221553. It covered 195 supported
combinations with maximum type cost discrepancy 1.11e−16. All
recorded grasps were retained. The two LPs were then used in
[one Adam update](../results/diagnostics/lift-sequence/paired/record.json)
from the original seed-2 network and optimizer on the original first
training pair. Both cases passed the independent backward response
checks before and after the update. The mean training objective changed
from 0.53220098 to 0.53214753. Re-solving after the update required
294 and 438 additional leaf-pair costs, respectively. These are
stored with the before and after masses and plans. They quantify
the cost of changing the signaling law even for this finite game.
This is a training check only. It does not compare trained policies
on held-out starts.
