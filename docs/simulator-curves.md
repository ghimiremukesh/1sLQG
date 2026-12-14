# Full-game exploitability and simulator deviations

[The records](../results/simultaneous/simulators) use scenario 900001 and a uniform prior. Each run solves one instance from initialization and records every accepted P2 step. For a pair with cost J, let L be the lowest cost P1 can obtain against current P2 and B the highest cost P2 can obtain against current P1. We report (B − L)/2, retaining signed roundoff in the data. The plot floors values at 1e−12 and spaces ticks by log(1 + iteration).

* Navigation, coupled flight and manipulation use projected simultaneous variance updates from full disclosure. P1 retains its strategy once the update leaves the fractions unchanged. P2 maximizes security by limited-memory BFGS. In CartPole we recover the common prefix from the two current minimizing paths with tolerance 1e−5, then refit. In the landing approach we update a two-signal tree with one damped Newton step per P2 update. The two private-curvature models use damped Newton for P2. See the manuscript appendix for the schedule and model details.
* All horizons cover the terminal cost. P2's best response shares each decision across identical completed prefixes. P1's best response minimizes a quadratic per type with positive definite control Hessian. Both costs are replayed using the original dynamics. We also recompute CartPole at 40 decimal digits.
* Native deviations use a fixed public start, applied controls, the original simulator termination and cost, and both types. The simulator entries are **lower bounds**. We include current play, supported P1 paths, the clipped LQ responses, zero commands and two-sided search over six step sizes. Each P2 proposal is projected onto indistinguishable histories before each move. A single P2 deviation is retained based on the joint expectation. No policy receives the current opponent command. The search array records the increasing lower bound after each pair of trial policies. These trials cannot establish optimality.

The two flight payoffs use the same additional unilateral probes at every checkpoint. The simulator applies the terminal cost on the first move for which either altitude is below 0.12 m. For each player we test vertical commands −0.4, −0.6, −0.8 and −1 with zero horizontal commands and with the horizontal coordinates of the best proposal from the preceding search. We keep the first 14 search entries intact. The eight additional entries record the resulting lower bounds, with path lengths in the descent records. The strongest P2 descent ends both games on move 9 at the last checkpoint. P2's gain is 0.69058 for coupled flight and 4.55615 for the approach. The lower bounds on mean gain are 0.34548 and 2.96775, respectively. This search leaves the LQ calculations unchanged. See [flight dynamics](flight-transition.md) for a separate free-flight derivative check.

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
