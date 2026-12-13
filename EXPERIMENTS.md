# Paper experiments

Run Hexner once to check numerical accuracy. The [three-dimensional drone landing game](docs/hexner.md#three-dimensional-drone-landing) uses type-dependent terminal position penalties and a zero-velocity target. The primary suite consists of four headless CPU tasks. Use coupled PyBullet flight in the four-family score. Run the landing payoff comparison separately. The optional Isaac adapter is outside this protocol. The source, cost coefficients, observations, native dependencies and single-policy commands are in the [benchmark guide](docs/benchmarks.md).

The [P1 strategy gap study](docs/p1-gaps.md) evaluates frozen policies against continuous simultaneous responses.

See the [full-horizon LQ diagnostics](docs/lq-diagnostics.md) for the separate analytical checks, gradient tests and two information patterns.

See [amortized P2 and history-dependent randomization](docs/p2-amortized.md) for held-out strategy pairs and the four-move counterexample.

See [P2 from observed controls](docs/p2-history.md) to fit a causal affine strategy, replay it after deviations and compute both players' best-response values for the simultaneous LQ game.

The [P2 feedback tree guide](docs/p2-tree.md) covers the one-action and binary Hexner fits, saved policies, and independent contingent best responses.

The [full-horizon feedback results](docs/p2-history.md#full-horizon-feedback-results) include both landing models, CartPole and TwoArmLift, with saved strategies for both players. The [landing certificate](docs/p2-history.md#nonlinear-feedback-in-nominal-landing) verifies a deterministic strategy that improves on all globally affine history policies.

## Hardware assignment

| Job | Machine | Scheduling |
| --- | --- | --- |
| Hexner accuracy | CPU laptop or Linux node, Python 3.12 | One job with the supplied checkpoint. |
| `navigation`, `cartpole` | CPU workstation or Linux CPU nodes | Shard independent `(task, training seed)` jobs. Small trees and MLPs default to one Torch thread. |
| `flight-bullet`, `flight-landing` | CPU nodes with PyBullet | One two-drone DIRECT simulation per process. Use the same planner device and thread count across methods. |
| `manipulation` | CPU nodes with MuJoCo | Allocate independent cores for seeds. Reserve more elapsed time for scripted two-gripper resets. Cameras are disabled during training and timing. |
| `flight-isaac` (optional) | Ubuntu x86-64 with an Isaac Sim 5.1-supported GPU with RT cores (e.g., RTX 4080) | Use one process per GPU. Bind a job with `CUDA_VISIBLE_DEVICES`. Launch each command in the Isaac Python 3.11 environment. |

An **A100 or H100** can train the PyTorch policies for navigation, CartPole, Bullet flight, and manipulation while the host CPU runs the simulator. Use the same `--device` choice for all methods in a timing comparison. `flight-isaac` starts Isaac Sim in the same process even when cameras are disabled. NVIDIA excludes the A100 and H100 from its supported Isaac Sim 5.1 hardware because they lack RT cores. [NVIDIA hardware requirements](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/requirements.html)

For an end-to-end check on an A100 or H100 node with CUDA-enabled PyTorch, run the following from the activated CPU-simulator environment.

```bash
python experiments/run.py --task flight-bullet --profile smoke --device cuda:0 --root runs/cuda-smoke
```

The runner defaults to CPU policy computation on every task. Run latency evaluations on an otherwise idle machine with one process. The CPU backend and simulator version are part of the evaluation metadata. A CPU machine can analyze the JSON files from every engine.

## 1. Installation and short checks

```bash
git clone --branch codex/benchmark-experiments https://github.com/ghimiremukesh/1sLQG.git
cd 1sLQG
bash scripts/install_simulator.sh cpu
source .venv/bin/activate
python -m pytest -q
python tools/reproduce.py hexner --threads 1 --output runs/accuracy/hexner
python tools/compare_runs.py results/simultaneous/hexner runs/accuracy/hexner --output runs/accuracy/comparison.json
for task in navigation cartpole flight-bullet flight-landing manipulation; do
    python experiments/run.py --profile smoke --task "$task"
done
```

For optional Isaac checks only, follow the [Isaac installation and one-policy check](docs/benchmarks.md#installation). From the same repository revision and activated Isaac environment, run the complete short matrix.

```bash
CUDA_VISIBLE_DEVICES=0 python experiments/run.py --profile smoke --task flight-isaac
```

The smoke profile uses one optimizer update, depth two, four decisions, and two held-out scenarios per split. It exercises checkpointing, policy reload, cross-play, all three ablations and both split directories. Smoke scores measure execution only.

## Frozen navigation replay

The original M2 Pro measurements used concurrent seeds. Preserve that release for policy quality and learning curves. To measure decision times on a new host, evaluate all seven saved policies serially with the two saved opponents, one Torch thread and the default warm-up. Run on an idle host after other training stops. Keep the M2 Pro timing and training metadata separate. Use a fresh root for every timing session.

```bash
archive=runs/navigation-release
mkdir -p "$archive" runs/simultaneous/paper/navigation
for kind in policies episodes; do
    git show "81321260bd17b00f211f564770fb8afa8073469a:docs/results/navigation-$kind.zip" > "$archive/$kind.zip"
done
unzip -q "$archive/policies.zip" -d runs/simultaneous/paper/navigation
for seed in 0 1 2 3 4; do
    python experiments/run.py --profile paper --task navigation --phase test --seed "$seed"
    python experiments/run.py --profile paper --task navigation --phase fixed --seed "$seed"
done
python experiments/compare_navigation.py "$archive/episodes.zip" runs/simultaneous/paper/navigation
```

The checker verifies policy and opponent hashes, pairing, configuration and termination. Inspect maximum absolute differences in cost and first posterior before replacing any measurement. For a portability check only, use `--root runs/checks --scenarios 2` for the test commands, extract the policies under `runs/checks/paper/navigation`, and pass that path with `--scenarios 2` to the checker. Never use those timings in the paper.

## Full-horizon signaling

For navigation, coupled flight and manipulation, the Riccati training command
uses the entire episode by default. The public belief and state determine the
feedback command, and a network learns the signal strength for each remaining
time. Train a navigation policy with the following command.

~~~bash
python -m oslqg_bench train --task navigation --method riccati --seed 0 --updates 300 --output runs/nav25.pt
~~~

To reproduce Appendix J after extracting the original navigation opponent pool
above, run the following command in the CPU simulator environment.

~~~bash
bash scripts/check_full_horizon.sh runs/simultaneous/paper/navigation/pool-1729 runs/full-horizon
~~~

The [recorded summary](results/simultaneous/full-horizon/summary.json)
contains five seeds per task. Navigation reuses scenarios 1200000–1200099
and five opponents from the previous training study. The separate flight
pilot uses validation scenarios 900000–900029 and three scripted opponents.
TwoArmLift only has a planning-model check here. Each immediate baseline
runs once because its first action reveals the type and the subsequent
on-path feedback is identical across training seeds. No timing comparison
is made. Slurm jobs and the original benchmark directory are independent.

The two types share the quadratic terms Q, R and S. Their complete-information
Riccati gains coincide. Given a posterior b, the difference between the
branch value and the average complete-information value is a scalar times
b[0] b[1]. [The recursion](oslqg_bench/full_horizon.py) trains all remaining
times jointly through this scalar. It uses neither trajectory samples nor a
search over disclosure times. The gap in the summary is the equal-prior
difference from the minimum of the unconstrained primal recursion. Clipping,
command separation and simultaneous opponent timing affect simulator scores.
The reduction does not apply to the type-dependent quadratic terms in
CartPole or landing.

### CartPole over two seconds

The [full-duration CartPole study](experiments/cartpole_full.py) holds both
controls constant over each of five or ten intervals. One interval composes
ten or five native linear transitions respectively. Both control effort
and the terminal state are evaluated over two seconds. Each network maps
the initial state direction and prior to one complete signaling tree.
Training weights directions equally because every fixed-tree cost is
homogeneous quadratic. Evaluation uses physical states. We train on 16
contexts per update for 300 updates and report all five seeds per grid.

Replay the archived networks without retraining.

~~~bash
archive=results/simultaneous/full-horizon/cartpole
mkdir -p runs/cartpole-replay
unzip -n "$archive/policies.zip" -d runs/cartpole-replay
python -m experiments.cartpole_full runs/cartpole-replay --replay --workers 8
~~~

To fit from scratch, run `python -m experiments.cartpole_full runs/cartpole-new --workers 8`
with a fresh destination. The [scores](results/simultaneous/full-horizon/cartpole/scores.json)
include scenarios 1200000–1200099. Compare floating-point values with tolerance
across platforms. The primal and immediate costs allow P2 to respond to the
current public branch. The transfer column recomputes controls with one P2
action per parent for the same split law. The lower bound fixes a common
open-loop P2 sequence and optimizes the two type-specific responses before
maximizing over that sequence. These are unconstrained linearized game values.
The native simulator comparison in Table 1 has its own training protocol.

### Coupled flight over three seconds

We use the five saved 30-move policies for both the LQ calculation
and the headless PyBullet test. For every date, condense the effect
of a posterior innovation into a terminal control problem. Under
simultaneous play, the response of P2 to that innovation starts one
move later. The final entry in each coefficient vector corresponds
to retaining the information. The equal-prior gap in the simultaneous
column holds the split law fixed and re-solves the controls.

Replay the [archived results](results/simultaneous/full-horizon/flight-bullet)
without training or running a physics engine.

~~~bash
archive=results/simultaneous/full-horizon/flight-bullet
run=runs/full-flight-replay
mkdir -p "$run"
unzip -n "$archive/policies.zip" -d "$run"
unzip -n "$archive/episodes.zip" -d "$run"
python -m experiments.full_duration_check flight-bullet "$run" "$run/model.json"
python -m experiments.full_duration_scores "$run"
~~~

For a fresh PyBullet run, extract the policies into a new directory
and extract `pool-1729/*` from `docs/results/flight-bullet-policies.zip`
there. Run `scripts/full_flight.sh DIRECTORY` with that directory.
We use the five original opponents and scenarios 1200000–1200099.
The immediate baseline is run once. Each opponent sees exactly the
same contexts across the five learned policies. We replay the PPO
opponent to record which drone crosses the altitude threshold.
Intervals resample the five learned seeds, conditional on the test
contexts and opponents. Parallel worker times are excluded.

### Landing with private terminal weights over three seconds

The [landing networks](experiments/landing_full.py) receive both initial
positions centered at their nominal starts and divided by the 0.04 m
perturbation radius, along with the prior. Both vehicles start at rest.
The inner solve uses physical coordinates, including the type-specific
terminal matrices. We use the CartPole training budget and held-out scenario
indices, with 6 or 3 original transitions per decision. Results are
unconstrained primal costs, separate from the four-move PyBullet policies.

~~~bash
archive=results/simultaneous/full-horizon/flight-landing
mkdir -p runs/landing-replay
unzip -n "$archive/policies.zip" -d runs/landing-replay
python -m experiments.landing_full runs/landing-replay --replay --workers 8
~~~

Compare `landing-scores.json` to the archived `scores.json`. To refit,
use `python -m experiments.landing_full runs/new-landing --workers 8` in a fresh
directory. The reported upper bound on suboptimality uses a single P2
open-loop sequence across types. It is loose in this game.

### TwoArmLift linearization over 1.6 seconds

Each of the five [saved fits](results/simultaneous/full-horizon/manipulation)
uses all 32 controls. We check the individual saddle blocks in the backward
recursion and independently recover the cost of each posterior innovation.
The comparison optimizes the public split in the unconstrained model.
It does not require joint concavity in the entire P2 sequence or measure
performance in MuJoCo.

~~~bash
archive=results/simultaneous/full-horizon/manipulation
run=runs/full-arm-replay
mkdir -p "$run"
unzip -n "$archive/policies.zip" -d "$run"
python -m experiments.full_duration_check manipulation "$run" "$run/model.json"
cmp "$archive/model.json" "$run/model.json"
~~~

### Historical simulator comparison

The historical `experiments/run.py --profile paper` matrix preserves Table 1's
four-move window for the dense planners. For a standalone dense run specify
`--depth H` (1–8) explicitly. The horizon is stored in the checkpoint.
Do not mix full-horizon results with Table 1 or its timing comparisons.

## Learning delayed revelation

For the limited-lookahead navigation ablation, use the two training options together. They preserve
the four-step objective and the number of network parameters. Both are opt-in
so the original benchmarks and saved policies remain reproducible.

~~~bash
python -m oslqg_bench train --task navigation --method riccati --depth 4 --seed 0 --updates 300 \
    --align-horizon --backward-stage-updates 60 --output runs/nav-backward.pt
python -m oslqg_bench evaluate --checkpoint runs/nav-backward.pt --mode learned \
    --scenarios 4 --trace --output runs/nav-backward.json
~~~

The evaluation above is a quick check. To use a saved fit, unzip
[the five policies](results/simultaneous/navigation-training/policies.zip)
into a fresh directory and pass `both-0.pt` through `both-4.pt` as the checkpoint.
The checkpoint records the output indexing. At depth h the network uses its
last h levels. The root can therefore learn different splits for three and
four moves remaining. During training the active levels start at the last
move and grow by one every 60 updates. Earlier levels use uniform branch
probabilities until released. The last 120 updates train all levels jointly.
Evaluation uses the network's probabilities directly with no online refinement
or comparison of revelation times.

To reproduce Appendix I, unpack the original policies as in the frozen replay
above and run the following from the repository root with a new output path.

~~~bash
bash scripts/check_navigation_training.sh runs/simultaneous/paper/navigation runs/nav-training
~~~

The script trains both single-change ablations and the combined policy for
seeds 0–4. It reports the root derivative at validation state 900001 and
the mean planning costs and branch separation on states 900000–900029.
Separation is total variation between the two types' branch distributions.
Accuracy uses the most probable goal after each history, weighted by its
probability under the prior. The original and combined policies face the
same five opponents on validation and on fresh scenarios 1200000–1200099.
Each test trajectory is replayed to check cost and recover the posterior.
The [saved summary](results/simultaneous/navigation-training/summary.json)
reports the mean across seeds of the largest opponent-specific mean cost,
with a paired bootstrap over training seeds for the change. These runs do
not replace the original timing comparison. The guarded mode in the older
planning checks below is a separate diagnostic.

## 2. Train the policies and freeze the comparison

For each task, `pool` trains the two held-out P2 policies once with seed 1729. All P1 methods and training seeds for that task face the same two checkpoints plus passive, uniform-random and two-step model-based opponents. Use a shared output root per task across seeds. If nodes have separate disks, copy the frozen `pool-1729/` directory byte-for-byte to each node. Concurrent `pool` jobs on a shared POSIX filesystem acquire a file lock.

```bash
# CPU host. Run each task/seed training job separately on a cluster if available.
for task in cartpole flight-bullet flight-landing manipulation; do
    python experiments/run.py --profile paper --task "$task" --phase pool
    for seed in 0 1 2 3 4; do
        python experiments/run.py --profile paper --task "$task" --seed "$seed" --phase train
        python experiments/run.py --profile paper --task "$task" --seed "$seed" --phase validation
    done
done
```

```bash
# Optional replication only, on an RTX host with the Isaac environment
export CUDA_VISIBLE_DEVICES=0
python experiments/run.py --profile paper --task flight-isaac --phase pool
for seed in 0 1 2 3 4; do
    python experiments/run.py --profile paper --task flight-isaac --seed "$seed" --phase train
    python experiments/run.py --profile paper --task flight-isaac --seed "$seed" --phase validation
done
```

| Setting | Paper profile |
| --- | --- |
| Planner training | 300 Adam updates, 4 exploration episodes per update, 4 sampled contexts per episode, width 64, learning rate 0.001 |
| RL training | 1,500 alternating updates, 8 fresh episodes per role, 3 PPO epochs, width 64, learning rate 0.0003 |
| Tree horizon | 4 decisions. Training also samples shorter horizons for the end of an episode. |
| Numerical inner solve | 16 extragradient iterations per stage |
| CAMS-MPC adaptation | 8 online refinement steps per decision after amortized initialization |
| Validation | 30 scenarios beginning at 900000, paired across all opponents and methods |
| Held-out test | 100 scenarios beginning at 1000000, paired identically |
| Trainable configurations per P1 seed | Riccati, CAMS-MPC, numerical saddle solver, public-belief PPO, recurrent adversarial RL, immediate revelation, and type-independent signaling |

Use validation to choose training duration and compute settings. The defaults are starting budgets. A reproducible sweep uses depths 3, 4 and 5, numerical inner counts 4, 16 and 64, and CAMS refinement counts 2, 8 and 32. Use `--depth`, `--inner`, `--cams-online`, `--updates` and `--rl-updates` with a different `--root` for each training configuration. For online-only CAMS sweeps, evaluate the same saved checkpoint with `python -m oslqg_bench evaluate --online N` and the two frozen opponent checkpoints. Retain the same opponent bank across candidate configurations; the direct `evaluate` command accepts those files from any directory. Choose the lowest validation worst-opponent cost meeting the prespecified latency budget. Freeze the selected checkpoints and settings before testing. Record a separate absolute matched-cost tolerance for each task when its units require it.

Check learning with the full `updates` history inside each checkpoint. `train_seconds` records elapsed update time, including simulator sampling and optimization. For wall-time estimates on a new machine, run a pilot with a separate `--root` and divide by its completed updates. Evaluate before pooling results across hardware. Independent training seeds provide uncertainty estimates.

### Parallel TwoArmLift training in an existing Slurm allocation

Clone the experiment branch under `/scratch/$USER` and run from that checkout.
The launcher puts its environment, caches, temporary files, logs and checkpoints in
`runs/slurm` under the checkout. It requests no GPUs. Use a single-node allocation
with 16 CPU slots, or set `WORKERS` to the number assigned. From a separate login
session, pass the running allocation ID as a second argument to `smoke` and `train`.
Run setup where the Python package indexes are accessible.

```bash
bash scripts/slurm_manipulation.sh setup
bash scripts/slurm_manipulation.sh smoke
bash scripts/slurm_manipulation.sh train
```

The smoke run uses an isolated one-update opponent checkpoint in `checks/`.
The paper run assigns the 12 PPO and recurrent fits (including two pool opponents)
to ranks 0–11 and distributes the 25 planner fits across the other four ranks.
Each worker uses one thread. Rerunning the training command resumes saved updates.
Do not launch the sequential trainer on the same destination concurrently.

After completion verify `SHA256SUMS` under `runs/slurm/paper/manipulation`.
Transfer that directory to the common evaluation host and verify the manifest
again before validation. Keep the training hardware metadata with the checkpoints.
Run latency measurements serially on the evaluation host.

### Headless flight training on Phoenix HTC

Submit from a scratch checkout with a Python 3.12 environment in
`runs/flight/env` containing the CPU PyTorch and PyBullet dependencies in
`scripts/install_simulator.sh`. Use a fresh output directory for a new study.
The two smoke jobs use the separate `smoke/` tree. Check both before training.

```bash
mkdir -p runs/flight/logs
sbatch --array=0-1 --time=00:15:00 scripts/slurm_flight.sh smoke
# After both smoke jobs finish successfully
sbatch scripts/slurm_flight.sh
# After all training jobs finish
bash scripts/slurm_flight.sh verify
```

Even indices run coupled flight and odd indices run the landing comparison.
Each task has twelve single-policy RL workers and five planner workers.
Every job requests one CPU, 3 GiB and at most four hours. If a job times out,
resubmit its index with `sbatch --array=INDEX scripts/slurm_flight.sh` after the
previous job has stopped. Each fit resumes from its most recent complete update.
Verify both 37-file manifests again on the common evaluation host. Keep the
Linux training metadata separate from evaluation timings.

## 3. Held-out and fixed-tree evaluations

```bash
# CPU host, using the trained defaults above
for task in cartpole flight-bullet flight-landing manipulation; do
    for seed in 0 1 2 3 4; do
        python experiments/run.py --profile paper --task "$task" --seed "$seed" --phase test
        python experiments/run.py --profile paper --task "$task" --seed "$seed" --phase fixed
    done
done
```

For optional replication on an RTX host run the same two commands for `--task flight-isaac` and seeds 0 through 4. `--phase all` runs every phase sequentially for a single task/seed. Repeating a command resumes training from the last completed update. The runner reuses evaluations only when their checkpoint and opponent hashes, protocol and settings match. Use a fresh output root when changing the experiment design.

Immediate revelation fixes the root type-to-branch map to the identity. Its first observed command reveals the type. Type-independent signaling ties the two probability rows throughout the tree. Both ablations receive their own training runs. The fixed-tree comparison loads one learned Riccati checkpoint for both policies. One policy retains the entire initial tree and evaluates its affine gains at each observed state. The other recomputes the remaining tree. Both use a horizon equal to the tree depth and paired Gaussian execution disturbances on P2’s command (standard deviation 0.1 before clipping). This places both policies on the same complete finite tree. Report this short-horizon comparison separately from the full-length task scores.

## 4. Aggregate and inspect

The four primary tasks must share evaluation hardware, software versions, timing protocol and scenario split for a combined report. Summarize historical measurements separately. The following example uses a 50 ms decision budget and an absolute cost tolerance of 0.01. Set the values chosen before test evaluation. Use a separate per-task report for task-specific tolerances.

```bash
python -m oslqg_bench summarize runs/simultaneous/paper/*/seed-*/test/*.json \
    --budget-ms 50 --cost-tolerance 0.01 --output runs/simultaneous/paper/scores.json
python -m oslqg_bench summarize runs/simultaneous/paper/*/seed-*/fixed/*.json \
    --budget-ms 50 --cost-tolerance 0.01 --output runs/simultaneous/paper/fixed-scores.json
python -m oslqg_bench plot runs/simultaneous/paper/navigation/seed-0/test/riccati.json --output runs/navigation.png
python -m oslqg_bench replay runs/simultaneous/paper/manipulation/seed-0/test/riccati.json --output runs/grasp.gif
```

- **Policy quality.** Each training seed contributes its largest opponent-specific mean cost. The report preserves every opponent mean and aggregates across training seeds. The 95% interval resamples training seeds 4,000 times. A single-seed run has no interval.
- **Choosing when to reveal.** Pair episodes by opponent, scenario seed, reset seed, type and prior. Count strictly lower Riccati costs and report exact ties separately, keeping ties in the denominator. Average navigation, CartPole, coupled PyBullet flight and manipulation equally. Both methods must meet the budget in all four primary tasks with the same training seeds.
- **Flight comparison.** Compare methods separately under each payoff. The report retains landing and optional Isaac results by task and excludes both from family aggregates. Check that all five seeds and 100 held-out scenarios are present before using an aggregate in the paper.
- **Timing.** Per-decision P1 latency includes the public belief update, synchronous policy computation and control emission. Physics, P2 inference and replay are outside the timer. The first held-out episode per opponent is preceded by a warm-up episode. `within_budget` requires each training seed’s measured p95 to meet the bound. A budget is a measured eligibility criterion, not a real-time guarantee. `cost_matched` tests whether the absolute difference of the mean worst-opponent costs is within the chosen tolerance. Report matched-cost timing only for eligible configurations.
- **Physical outcomes.** The report includes per-type distances, pole-angle RMS and force effort, flight separation, pot pose errors, grasp retention and early-termination frequencies. Use the raw episode JSON to inspect individual opponents and failures. Compare convergence, terminal tracking and effort alongside game cost.

Each `seed-N/policies/` directory contains the seven P1 checkpoints. `validation/`, `test/` and `fixed/` contain one JSON file per evaluated configuration. The raw per-decision timings and paired scenario identifiers are retained so alternative summaries can be computed without rerunning the simulators.

## 5. Simultaneous exploitability in the LQ games

Run from the experiment checkout with the locked CPU environment. The audit uses the saved Hexner logits, NumPy, PyTorch, SymPy and Matplotlib. It requires no native simulators. Keep Python assertions enabled.

```bash
python experiments/p2_security.py
python experiments/exploitability.py --output runs/exploitability
python -m experiments.paired_updates --output runs/paired
python -m experiments.landing_pair
python -m pytest -q tests/test_security.py tests/test_paired_updates.py
```

The first command checks the analytical security policies. The second writes the separate [fixed-opponent audit](results/simultaneous/exploitability/audit.json) and renders the appendix figure from the [archived current-policy traces](results/simultaneous/exploitability/paired.json). The third trains both players and regenerates the traces, vector figure, PNG preview and landing strategies. The fourth checks the saved landing pair in rational arithmetic. Use the single-thread settings in [P2 from observed controls](docs/p2-history.md) for numerical reproducibility. The count of accepted optimizer steps can depend on the linear algebra library.

For each iteration k we evaluate the current strategies, including at initialization. Write J for the expected cost, B for P2's best response against the current P1 and L for P1's best response against the current P2. The two gains are J − L and B − J. Their sum B − L is NashConv, also called the strategy gap here. Two-player exploitability is **(B − L)/2**, following [OpenSpiel](https://github.com/google-deepmind/open_spiel/blob/master/open_spiel/python/algorithms/exploitability.py). Values are in game cost units. There is no temporal averaging or selection of the best iterate. The theorem bounds the full gap. The five-opponent pool measures performance against those opponents.

### Paired runs in the appendix figure

For Hexner and the coupled game, take a P1 step at every accepted P2 affine security update. In Hexner use Adam at 0.03 on the ten-step primal objective written in posterior increments. Enumerate all 1,024 leaves to score both players. The paired run uses seed 20261207 and ends when the affine fit stops after 691 updates. In the coupled game use the original 100 projected P1 updates and keep the current P2 after its solver stops at 45. In landing take a P1 probability step with each accepted barrier update. See [the strategy pair](docs/p2-history.md#partial-disclosure-in-nominal-landing) for both executable policies.

| Game | Updates | P1 gain | P2 gain | Exploitability |
| --- | ---: | ---: | ---: | ---: |
| Hexner | 691 | 1.611e−4 | 4.562e−6 | 8.282e−5 |
| Coupled | 100 | 3.148e−3 | 6.277e−6 | 1.577e−3 |
| Nominal landing | 111 | 5.391e−9 | 3.820e−9 | 4.606e−9 |

### Fixed-opponent comparisons in the tables

- **Hexner.** Re-evaluate the ten-step checkpoint logits in float64 over all 1,024 paths with an action separation threshold of 0.001. P1 tracks the branch posterior mean. The maximizing response tracks the mean before the current moves. The reference security policy instead maps P1's previous implied target to P2's current one, so it is defined even after deviations. The reveal-step sweep uses analytical policies, with step 10 denoting no revelation. The learned-policy gap is recorded separately. The audit checks direct trajectory payoffs against an orthogonal-increment calculation.
- **Coupled scalar game.** The NumPy tree routines match the manuscript companion. Use initialization 20261207, logit radius 3 and 100 projected updates. For each tree, optimize one continuous P2 control per internal node before observing P1's current branch. Enumerate the 64 nonroot encoder cases and bound each infeasible quadratic maximizer using its distance to the switching thresholds. The best feasible payoff must agree with the largest case bound to within 1e-10 on every iterate. Compare the zero policy with the analytical P2 policy that uses the observed opening control. This is one deterministic convergence trace. No policy is selected using simulator test data.

## 6. Reproducing the manuscript figures

Use the paper archives for the figures. The simulator overview uses the original three simulator images in `tools/figure_assets` and the eight-step navigation paths from the same illustration. It does not read the smoke runs. The solver diagram is typeset directly in the manuscript.

```sh
mkdir -p runs/figures
python tools/plot_hexner.py results/simultaneous/hexner/raw_arrays.npz runs/figures/hexner_discrete.pdf
python tools/plot_simulators.py runs/figures/simulator_benchmarks.pdf
python tools/plot_homing.py results/simultaneous/disturbed-homing/raw_arrays.npz runs/figures/homing_feedback.pdf
git show 81321260bd17b00f211f564770fb8afa8073469a:docs/results/navigation.json > runs/figures/navigation.json
python tools/plot_navigation_results.py --data runs/figures/navigation.json --output runs/figures/navigation_results.pdf
python experiments/exploitability.py --output runs/figures
```

For new figures, use `tools/paper_style.py` to keep type sizes, panel headings, axes and colors consistent at the final printed width. Use blue for P1 and red for P2 when identifying players. Include a distinct marker, line pattern or direct label alongside color. Export vector PDFs with embedded fonts. The plots prefer Arial and fall back to Liberation Sans or DejaVu Sans.

## Planning diagnostics

To learn a single four-step tree directly, use one of the following commands.
The default is the first validation scenario with equal prior odds (900001).
Only the signaling logits are optimized. The five starts use the same state and
prior, with independent random logits. Each JSON contains the initial state,
first controls, posteriors, convergence history, and all final probabilities.
Branch labels may switch across starts. Compare posteriors or controls by type.

~~~bash
python -m experiments.single_state --task cartpole --output runs/direct-cartpole.json
python -m experiments.single_state --task cartpole --bullet-substeps --output runs/direct-substeps.json
python -m experiments.single_state --task navigation --output runs/direct-navigation.json
~~~

The substep variant linearizes four semi-implicit Euler steps per decision.
The original planner uses an exact zero-order hold on the continuous linearization.
Both are local models about the upright equilibrium. The native simulator remains nonlinear.
The same direct fit accepts the other simulator names except flight-isaac.

After the original navigation and CartPole experiments, run the complete
post-hoc comparison in a new directory. The first argument contains both task
folders, with the frozen seed policies, held-out opponent pool and test files.

~~~bash
bash scripts/check_planning.sh runs/simultaneous/paper runs/planning-checks
~~~

The checks use scenario IDs 900000–900029 for validation, 1000000–1000099
for the original test set and 1100000–1100099 for the additional evaluation.
The script copies checkpoints before extending training and preserves the originals.
In checks.json the CartPole columns are original, normalized and immediate.
The two navigation columns are original and guarded. The paired changes use
the second column minus the first. Intervals resample training seeds.

- Training with `--unit-state` uses a state-only normalization layer and evaluates
  the training quadratic on the unit sphere. At deployment the feedback still
  uses physical units. This option is limited to homogeneous CartPole LQ planners.
- Evaluating with `--mode guarded` compares the learned tree with all fixed
  revelation dates and full pooling at each public state. At depth four this
  requires six tree solves. Each candidate uses the same prior and the
  decision is independent of the realized type. Re-solving may postpone
  revelation repeatedly. This only bounds the unconstrained planning objective
  at the current root. Action clipping, command encoding, simultaneous moves,
  nonlinear dynamics and future re-solving all affect episode cost.
- The script reports costs only. Run the latency comparison separately and
  serially before changing the main paper budget or timing results.

[Saved planning checks](results/simultaneous/planning) include the five
single-state fits for each reported model, the 500 navigation roots, and
the independent CartPole bounds on 500 additional seed–scenario pairs.
Each direct fit stores only the active nodes at each depth in the archived
tree. The raw script output also includes unused padding. In the navigation
audit, move five means pooling through all four decisions.
