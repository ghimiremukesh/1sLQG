# Full-game exploitability and simulator deviations

[The records](../results/simultaneous/simulators) use scenario 900001 and a uniform prior. Each run solves one instance from initialization and records every accepted P2 step. For a pair with cost J, let L be the lowest cost P1 can obtain against current P2 and B the highest cost P2 can obtain against current P1. We report (B − L)/2, retaining signed roundoff in the data. The plot floors values at 1e−12 and spaces ticks by log(1 + iteration).

* Navigation, coupled flight and manipulation use projected simultaneous variance updates from full disclosure. P1 retains its strategy once the update leaves the fractions unchanged. P2 maximizes security by limited-memory BFGS. In CartPole we recover the common prefix from the two current minimizing paths with tolerance 1e−5, then refit. In the landing approach we update a two-signal tree with one damped Newton step per P2 update. The two private-curvature models use damped Newton for P2. See the manuscript appendix for the schedule and model details.
* All horizons cover the terminal cost. P2's best response shares each decision across identical completed prefixes. P1's best response minimizes a quadratic per type with positive definite control Hessian. Both costs are replayed using the original dynamics. We also recompute CartPole at 40 decimal digits.
* Native deviations use a fixed public start, applied controls, the fixed horizon and terminal cost, and both types. The simulator entries are **lower bounds**. We include current play, supported P1 paths, the clipped LQ responses, zero commands and two-sided search over six step sizes. Each P2 proposal is projected onto indistinguishable histories before each move. A single P2 deviation is retained based on the joint expectation. No policy receives the current opponent command. The search array records the increasing lower bound after each pair of trial policies. These trials cannot establish optimality.

All policies and deviations run to the fixed terminal time. In both flight games each player issues 30 commands. Ground contact affects the dynamics. We test vertical commands −0.4, −0.6, −0.8 and −1 with zero horizontal commands and with the horizontal coordinates of the best proposal from the preceding search. Each of the eight probes records both players’ path lengths. Across 21 flight checkpoints all 2,258 episodes last 30 moves. At the final coupled-flight iterate the gains found for P1 and P2 are 0.000378 and 0.0000131, respectively. For the approach they are 1.379 and 0.0211. The resulting lower bounds on mean gain are 0.000195 and 0.700. These numbers concern the simultaneous reference pairs. See [flight dynamics](flight-transition.md) for the derivative checks.

Regenerate the figure from the saved records with `python -m tools.plot_simulator_curves runs/plot`. To recompute the full records with native benchmark dependencies installed, use a fresh directory.

~~~bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
for game in navigation cartpole flight-bullet flight-landing manipulation; do
  python -m experiments.simulator_curves "$game" runs/curves
  python -m experiments.native_deviations "$game" runs/curves
done
python -m tools.plot_simulator_curves runs/verified --collect runs/curves
python -m pytest -q tests/test_simulator_curves.py
~~~

Use `--shard j n` for native evaluation to distribute checkpoints over n processes with j from zero through n−1. The starts file lets the LQ runs proceed without simulator installations. Native replays check the recorded state at every reset. Near convergence, numerical libraries can change the number of accepted optimizer updates.
