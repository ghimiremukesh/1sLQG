# Reproducing the paper

Use Python 3.12 from the repository root. The first block checks the archive and replays published policies without retraining. All large assets are stored in parts smaller than 8 MB. The restore command works offline, verifies the original SHA-256 digests and leaves existing checked files alone. The homing commands also restore the required checkpoint automatically.

~~~bash
uv sync --locked --extra control
source .venv/bin/activate
python tools/restore_assets.py
python tools/verify_sources.py
python tools/paired_summary.py
python -m experiments.replay
python -m experiments.joint navigation flight-bullet manipulation cartpole landing flight-landing
python -m experiments.causal_comparison
python -m pytest -q
~~~

The summary checks arithmetic. The replay recomputes 405 Hexner response costs, all 16 Hexner pairs (Table 1) and the joint costs of 295 neural pairs. It checks each against the archive, including initialization. The neural replay uses the stored independent deviations and bounds. See [fresh response searches](paired-results.md#retraining-and-optional-simulators) to recompute those too. The joint command verifies the three fixed-P2 games and recomputes B for the 295 learned P1 checkpoints. Only B carries over from the older affine pairs to the neural P2 evaluation.

The first and last exploitability columns in the summary average the two deviation gaps at initialization and the final update. The last three columns report the final individual gaps and NashConv. Each row is checked before averaging across seeds. The three neural rows give lower bounds on NashConv and exploitability. Sampling affects the individual gaps in the three fixed-P2 games and private-weight flight.

The legacy homing checkpoint and optional simulator replays are used by the additional examples and tests. The paired replay itself needs only the data in `results/simultaneous`. The older disturbance experiments in `results/reproduction` do not supply the paper figures.

## Signaling and disclosure

These commands verify the landing inequalities, replay the same P1 with the two observation rules and evaluate fixed disclosure times for landing, bounded navigation and private-weight flight. The replay uses the archived P1 policies throughout.

~~~bash
python -m experiments.landing_pair
python -m experiments.landing_disclosure
python -m experiments.landing_study --grid
python -m experiments.disclosure_schedule all
~~~

See [the landing calculations](landing-match.md) and the [formal proof map](../lean/README.md#proof-map) for the distinction between algebraic checks, computational evaluation and the general statements proved in the paper.

## Figures and tables

| Paper result | Input and reproduction path |
| --- | --- |
| Figure 1 and Appendix B.2 | Check [Hexner’s analytical trajectories](hexner.md), then compare [partial disclosure](landing-match.md#partial-disclosure) with optimizing the disclosure time. The [opening controls](../experiments/landing_openings.py) determine the groups in the plot. |
| Figure 2 | Follow the forward belief update and backward control solve in the [bilevel algorithm](assets/bilevel.tex). The TikZ diagram uses the two-type example from the introduction and the arrows.meta library. |
| Figure 3 | Compare [when the private type is revealed](paired-results.md#timing-of-disclosure) as the dynamics and costs vary. The plot uses final P1 checkpoints from the [simulator-derived LQ games](../results/simultaneous/joint). |
| Figure 4 and Table 1 | Measure [both deviation gaps and pair exploitability](paired-results.md#paired-evaluation) in simultaneous play at initialization and during training. |
| Section 8.1 and Tables 2 and 3 | Compare [the two solvers under a common time budget](cams-comparison.md#pair-exploitability-at-the-final-checkpoint). Table 2 gives median bounds. Table 3 reports mean unilateral gaps for the same pairs. The two short games allow [enumeration of joint costs](cams-comparison.md#replay-from-saved-weights). |
| Appendix D.2 | Check the effect of [eliminating the controls](landing-match.md#learning-the-controls-jointly) on one primal tree with matched initializations. The paper reports the 20-second primal costs. |
| Figure 5 | Check [control limits and nonlinear dynamics](paired-results.md#planner-comparisons). Navigation compares training under bounds with clipping and a fixed disclosure time. CartPole compares the nonlinear model with its discrete linearization. |

~~~bash
export MPLBACKEND=Agg
mkdir -p runs/figures
D=results/simultaneous
F=runs/figures
python -m tools.plot_hexner "$D/hexner/raw_arrays.npz" "$F/hexner_results.pdf" --paper-data "$D"
python tools/plot_simulators.py "$F/simulator_benchmarks.pdf"
python -m tools.plot_disclosure "$F/disclosure.pdf"
python -m experiments.joint_figure "$F/p2_joint.pdf" main
python -m experiments.simulator_comparison "$F/p1_simulators.pdf"
mkdir -p "$F/cams/delayed"
cp "$D/cams-lq/"*.json "$F/cams/"
cp "$D/cams-lq/delayed/records.json" "$F/cams/delayed/"
python -m experiments.cams_report "$F/cams" --paper
python -m experiments.cams_pairs runs/endpoints --rescore
python -m experiments.cams_dual_score runs/dual-replay --check
python -m experiments.cams_riccati runs/riccati.json --check
~~~

For training from scratch see [paired refitting](paired-results.md#retraining-and-optional-simulators) and [CAMS-MPC training](cams-comparison.md#reproduction). The latter needs the external ICLR solver and a separate JAX environment. The saved endpoint audit above runs in PyTorch. Wall-clock checkpoints depend on the processor.

## Additional checks and archived plots

Use the environment and shell variables above. The [joint Adam plot](landing-match.md#learning-the-controls-jointly) and [P1 curves](paired-results.md#p1-training-viewed-separately) evaluate P1 alone. Figure 4 and the two-atom CAMS-MPC comparison evaluate pairs. The three-atom comparison and the sensitivity studies are additional checks.

~~~bash
python -m tools.plot_p1_gaps "$D/p1/traces.json" "$F" --main-rows --cartpole "$D/p1/private-native.json" "$D/security/cartpole.json"
python -m experiments.landing_report "$D/landing-match" "$F/landing_match.pdf"
python -m tools.plot_simulator_curves "$F" --benchmark-row
python -m experiments.hexner_pair_figure "$D/hexner/paired-initialization.json" "$F/hexner_pair.pdf"
python -m experiments.joint_figure "$F/p2_landing.pdf" appendix
mkdir -p "$F/landing"
cp -R "$D/landing-sensitivity/." "$F/landing/"
python -m experiments.landing_sensitivity "$F/landing"
python -m experiments.cams_landing_stress runs/dual-replay
~~~

See also [three-target homing](../results/simultaneous/three-targets/README.md), [alternative dual training](cams-comparison.md#dual-training-in-landing), and [command sensitivity](cams-comparison.md#landing-sensitivity).

### Reference pairs

The simulator plot command above uses saved scores. To fit the four LQ reference pairs from their initial states and verify both responses on the original dynamics, run the following commands. The CartPole check solves the response quadratics at 40-digit precision. The optimizer may accept a different number of updates on other machines. Each fit checks the initial and final costs against the archive. These reference curves are separate from the policies evaluated in Figure 4.

~~~bash
python -m experiments.reference_curves runs/reference
python -m tools.plot_simulator_curves runs/refit-figures --benchmark-row --reference-dir runs/reference
~~~

## CartPole generalization

The single-start curve and this separate experiment answer different questions. Train on batches of states and priors, then compare with immediate disclosure on 128 fresh contexts shared across seeds. The independent simultaneous improvements in the [saved records](../results/simultaneous/p1/cartpole-network) are negative for all five seeds.

~~~bash
for seed in 0 1 2 3 4; do
  python -m experiments.cartpole_ordered "$seed" runs/contexts --quadratic --updates 5000
  python -m experiments.cartpole_response runs/contexts "$seed" runs/contexts
done
~~~

## TwoArmLift signaling derivative

Run `python -m experiments.lift_sequence_grad` to solve the finite one-switch game using the [cached native payoffs](../results/simultaneous/lift-sequence). The cache records the reset, path indices, type masses, command library and evaluated costs. The check compares 64 derivatives with central differences obtained by solving the game again. It checks both restricted response gaps after each perturbation. This measures sensitivity to the signaling distribution with the commands held fixed. It makes no claim about differentiability of the contact dynamics.

## PyBullet comparison

Run `python tools/flight_summary.py` to verify the interval from all 30 matched cases. For fresh native evaluation install the flight dependencies and CasADi. Training writes two sets of 200 updates for five seeds. Test both planners at each of two resets and three priors. The comparison retains the best feasible disturbance found in twelve trials and uses five paired seed means for its interval.

~~~bash
bash scripts/install_simulator.sh flight-bullet
uv sync --locked --extra control --inexact
python -m experiments.flight_linear runs/flight/fit --updates 200
for method in lq box; do
  python -m experiments.flight_compare "runs/flight/fit/$method" "$method" runs/flight/panel
done
python -m experiments.flight_bounds_summary runs/flight/panel runs/flight/fit > runs/flight/report.json
~~~
