# Training time and exploitability on LQ games

This experiment uses the public CAMS-MPC implementation from [Ghimire et al., Solving Football by Exploiting Equilibrium Structure of 2p0s Differential Games with One-Sided Information, ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/0df745d55f0c45ffc3d408a27cb1785f-Abstract-Conference.html). Obtain the external MPC directory from the paper's code link at commit `a17e2915012ad79974d6f11cb16feef306bd8150` on the iclr branch. Retain its license. The adapter checks the three source digests at import. The dependency is external and its code is excluded from this repository.

## Protocol

Use the same discrete dynamics, costs, nominal starts and uniform priors as the paper. Hexner and nominal landing use ten steps, coupled flight 30 and TwoArmLift 32. The simulator tasks use the unrestricted LQ models throughout. We compare implementations on CPU in double precision. Each seed runs in a fresh process. Time begins after initialization and a warm-up with no retained update. The JAX timer includes synchronized gradient and optimizer steps. The Torch timer includes forward, backward and Adam. Setup includes model construction and warm-up including JAX compilation, excluding imports. Checkpoint serialization and evaluation are outside both timers. Process high-water RSS includes the runtime. CPU backend, compilation, network size and parameterization affect these numbers.

Our P1 solver uses the primal game. P2 can respond separately to each current control when we compute the ordered value. The CAMS-MPC baseline uses the released path construction, loss, gradients and clipped momentum optimizers with an LQ environment. Its training opponent reads the state, belief and time before P1 draws its action. This implementation choice differs from the ordered Bellman update. We evaluate all policies under the same simultaneous observation rule. We batch updates under JIT and disable pruning and per-step logging. The last label law is fixed to reveal the type.

For Hexner and landing, both players and their training opponents have free root commands and linear command outputs. We keep two width-32 hidden layers, using ReLU followed by tanh. A fixed policy therefore has bounded features for arbitrary opponent actions. Its weights set the output range. There is no prescribed command limit during training, execution or response evaluation. This is an adaptation of CAMS-MPC. A preliminary trial with two ReLU layers and linear outputs produced extreme responses in landing and is excluded. For flight and TwoArmLift the original networks use two ReLU layers and tanh commands scaled by 3. The games and evaluation allow unrestricted deviations.

The solver defaults are 0.003 and 0.01 learning rates, momentum 0.6 and gradient norm clip √10. These are configurations of the released solver, not a replication of a specific published runtime or hyperparameter sweep.

The released full path constructor stores a K-column int32 matrix before pruning. For flight and TwoArmLift the index storage alone is 120 and 512 GiB respectively. The latter also exceeds signed int32 indexing. These are calculated storage requirements. No full-grid timing is reported there.

The sampled arm uses 256 new independent public paths per update. At a node it draws a label with the marginal probability obtained by averaging the neural type-specific distributions under the current belief. It integrates out type at the terminal state. The gradient includes both the derivative along each realized path and the derivative of its log probability, with a leave-one-out cost baseline. It retains the full horizon and solver networks. The same numerical Bayes denominator floor as the release applies. This is an experimental extension. Compare the average of 128 batches with exact loss and gradient at the seed-zero initialization using the validation command below.

The Riccati arm fits the ordered primal game. For the two ten-step games we optimize all logits using Adam at 0.03. For flight and TwoArmLift we use the paper's binary common-curvature reduction, time network and Adam at 0.02 for 300 updates. All other P1 runs stop just after 20 seconds of optimizer time. The two methods use different training games and policies. All tests score P1 under simultaneous play.

### Initialization and training

In flight the initial scalar Riccati policy already uses the exact conditional controls. Its median upper bound of 0.0127 is below the final sampled CAMS-MPC lower bound of 0.0219 at simultaneous 95% confidence. This comparison includes the effect of solving for the controls at initialization. The ten-step games compare the full trees at a common P1 optimizer budget. The [table](../results/simultaneous/cams-lq/README.md) includes both endpoints.

### Unrestricted response in TwoArmLift

In the 32-step LQ model, P2 can issue the same yaw command of magnitude t at every move. For any uniformly bounded P1, the terminal yaw error then equals 32 × 0.025 × t plus a bounded term. After subtracting P2's effort cost, the coefficient of t² is 5 × (32 × 0.025)² − 32 × 0.05 × 0.8 / 2 = 2.56 for either target. Every finite t is admissible. Hence the worst-case cost B, the P2 deviation gap, NashConv and exploitability are infinite for the sampled CAMS-MPC P1 at every checkpoint and both dual widths. Riccati state feedback can grow with past commands. We exclude TwoArmLift from comparisons of optimizer performance.

The [matrix check](../experiments/cams_inputs.py) verifies this direction and strict negative P2 curvature for the other three grids. The JSON traces retain the finite scores for the deviations we tried. For this game those scores only describe the search. The summary flags the unbounded response, and the tables and CSV give the analytical result. This observation concerns the unrestricted LQ model only.

### Delayed feedback in TwoArmLift

We repeated the sampled comparison with the previous public P2 command subtracted from each P1 output, including the P1 opponent in dual training. Write uₖ = wₖ − vₖ₋₁ with v₋₁ = 0. The sampled network output wₖ retains scale 3. Neither player sees the other's current draw. The game is unchanged. The two input matrices agree in the target coordinates, so only the last v enters the terminal error directly. With W held fixed the Hessian in V has largest eigenvalue −0.02218 for both types. Terms involving bounded W grow at most linearly with ‖V‖, even when W adapts to the history. This gives finite B. Bounded P2 commands and nonnegative P1 effort and tracking costs give finite L.

The [five new runs](../results/simultaneous/cams-lq/delayed/records.json) use 20 optimizer seconds per player, 256 sampled paths per update and two dual atoms. The deterministic prefix bounds on B and L use 14 and eight moves respectively. Median exploitability is **at least 0.00369**, versus **at most 1.11e−8** for scalar Riccati. The mean of the selected deviation estimates falls from 0.713 to 0.0659. The final estimated improvements are 0.131 for P1 and 0.000813 for P2. The smaller estimate is sensitive to sampling and selection. These numbers concern the unrestricted LQ model.

Replay the initial and final pairs with `python -m experiments.cams_delayed`. To retrain, set PY, J and CAMS_MPC as below, then run `bash experiments/cams_delayed.sh runs/twoarm-feedback` with a fresh directory. Put the resulting `analysis/delayed` folder next to the other comparison JSON files before rebuilding the optional plots and Table 3.

## Response evaluation

Each saved Riccati P1 uses the paper's encoder with separation 0.001. Quadratic elimination gives the simultaneous worst-response cost. In landing we subtract the certified reference endpoints to obtain an interval. On the other grids we use analytical or numerically matching security values.

For neural P1 on short grids, keep one P2 vector per completed history. Optimize these vectors by L-BFGS-B from zero and the rollout of the primal response network. Evaluate all 1,024 paths after each deviation, recomputing actions and probabilities. Retain only witnesses with distinct sibling actions on the response tree. Any such response is executable from observed controls, even if the other P2 policies tried during optimization have collisions. The deviation gives a lower bound on P1 exploitability. Independent JAX replay recomputes the final costs using the upstream loss.

On the long grids, evaluate a previously fitted feasible causal affine P2 on 8,192 fresh paths. The estimate has sampling error. We also enumerate all prefixes of length 14, minimize the remaining quadratic cost by type against this same P2 and average over prefixes. This relaxes P1's remaining decisions and yields a deterministic lower bound. For a second bound subtract the typewise minimum from the realized cost and average over the terminal posterior. These nonnegative residuals are truncated at each of 0.002, 0.01, 0.02, 0.05, 0.2 and 1. For cap c, subtract c times sqrt(log(540/0.05)/(2 × 8192)) from the sample mean. Add back the prior-weighted minima and subtract the reference upper endpoint. Hoeffding's inequality with a union bound over two games, five seeds, nine checkpoints and six caps gives simultaneous 95% coverage under independent evaluation draws. Take the larger of this bound and the prefix bound. Evaluation draws are shared across checkpoints, which does not require independence between checkpoints.

## Reproduction

Use a fresh workspace for each sweep. Set CAMS_MPC to the absolute path of the external MPC directory. Run from the repository root with Python 3.12.

```bash
uv sync --locked
export PY="$PWD/.venv/bin/python"
export W="$(mktemp -d)"
uv venv --python 3.12 "$W/jax"
export J="$W/jax/bin/python"
uv pip install --python "$J" jax==0.9.2 jaxlib==0.9.2 flax==0.12.6 optax==0.2.8 numpy==2.5.3 scipy==1.18.1
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=True
"$PY" -m experiments.cams_inputs "$W/games"
"$J" -m experiments.cams_train "$W/games/hexner.npz" "$W/check" --unrestricted --check --times .1
"$J" -m experiments.cams_validate "$W/games" > "$W/validation.json"
bash experiments/cams_runs.sh
"$PY" -m experiments.cams_score "$W/games" "$W/official"/*
"$J" -m experiments.cams_replay "$W/official" "$W/games" > "$W/replay.json"
```

The sampled and full CAMS arms use identical initial weights for a given game and seed. Riccati uses its own parameterization. Wall-time checkpoints can differ in update count across machines. New weights and response tables are written to W. The original final checkpoints for the timing comparison are included below.

We reused the existing Riccati and long-grid checkpoints and retrained all ten-step neural policies at both support sizes. Up to four neural training jobs ran concurrently on the same CPU with some simultaneous evaluation. The optimizer times measure elapsed update time under that load. Update counts depend on hardware and contention. The default driver alternates training order across seeds. The deployed policy uses normalized Bayes updates on all grids. On the short grids we keep the original numerical floor during the response search and primal diagnostics, then score each feasible candidate with normalized beliefs as in joint play. A training denominator below 1e-8 would break the score identity. We make no unconditional unbiasedness claim. The earlier runs with prescribed output ranges are separate sensitivity experiments. Changing the hidden activation as well as the command head prevents attributing differences solely to removing a limit.

## Rebuild the comparison

After the replay command, collect the 50 P1 runs with the following command.

```bash
"$PY" -m experiments.cams_report "$W/report" --collect "$W"
```

The [archived results](../results/simultaneous/cams-lq/README.md) include the direction of each bound, individual seeds, first recorded times and the input policies for the long-grid evaluation. The two portable reference files store the starts, priors, P2 affine policies, number of shared opening moves and the causal coordinate correction D. Export recomputes both security endpoints directly. To recreate the figure without training, copy the archived results to a writable directory and run `python -m experiments.cams_report` with that directory as its only argument.

## Landing sensitivity

The fixed-range screen below uses the original scaled tanh architecture. Its settings and bounded response diagnostic are separate from the primary results. The final command also tabulates the primary P1 checkpoints without a prescribed command range.

Use the two Python environments, exported game and external solver above. Start with an empty directory S. The screen uses 512 updates per fit with seeds 10 and 11. The grid in experiments/landing_sweep.py varies both players' command scale and width together, and the two learning rates jointly or separately. The feedback selection minimizes the mean final gap lower bound from the stronger of two feasible deviations per seed. One search is unrestricted. The other caps each P2 coordinate at 14, even for networks scaled by 3 or 64. This cap never changes the reference game. A weak optimizer can make the feedback score optimistic.

The additional deployment precomputes P1 actions and type-conditioned probabilities at every prefix with the primal response network. At execution it indexes that table by completed P1 branches, regardless of P2's actual play. Sibling commands must be distinct. This preserves the original pair's cost and changes play against deviations. The best response to this P1 table is computed by quadratic elimination and checked by independent rollout and differentiation in all 1,023 P2 decisions. Select the smallest mean table gap upper endpoint separately. Confirmation rotates the order of solvers across five new seeds and uses 20 optimizer seconds per fit. Evaluation, tabulation and screen time are excluded. A table requires exponential storage, including for the sampled solver.

The command clipping diagnostic is post hoc. For landing, P1's Riccati commands are independent of the other drone's state. Tabulate them once, clip each coordinate and shift the second sibling's first coordinate inward by 0.001 if clipping creates a tie. Keep the learned branch probabilities. Replay the original tree before scoring these variants. The range-3 lower bound uses exact rational arithmetic for the tracking problems and the published upper endpoint of the value interval. Positive pivots and box optimality conditions certify the minima.

```bash
export S="$W/landing-sensitivity"
export O="$W/landing-report"
export G="$W/games/landing.npz"
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false"
"$PY" -m experiments.landing_range
"$PY" -m experiments.landing_sweep "$G" "$S" screen
"$PY" -m experiments.landing_sweep_score "$S" "$W/games" screen
"$J" -m experiments.landing_sweep_replay "$S" "$G" screen
"$PY" -m experiments.landing_sweep "$G" "$S" confirm
"$PY" -m experiments.landing_sweep_score "$S" "$W/games" test
"$J" -m experiments.landing_sweep_replay "$S" "$G" test
"$PY" -m experiments.landing_sensitivity "$O" --collect "$S" --game "$G" --official "$W/official"
```

The recorded confirmation used the test scorer with `--follow` alongside training. For a report without retraining, copy the archived landing-sensitivity directory to a writable location and run `python -m experiments.landing_sensitivity` with that directory as the only argument.

## Pair exploitability at the final checkpoint

For the last column of Table 2, CAMS-MPC uses the informed policy from the primal solve and a two-atom uninformed policy from a separate dual solve. The primal training opponent approximates a best response. We use it to initialize the dual variables and for the landing sensitivity study. For the Riccati rows we compute P2 from the game matrices and prior using our binary dual recursion in Hexner, coupled flight and TwoArmLift. In the separate paired Hexner experiment in Table 1 we learn the initial dual vector. In landing, we fit a one-atom neural dual policy independently for each of the five seeds. We use the timed P1 checkpoints throughout. The value references are used for evaluation only.

![Pair exploitability during dual training](../results/simultaneous/cams-lq/cams_dual.png)

| Grid | Riccati and our dual solver | Full primal and dual | Sampled primal and dual |
| --- | ---: | ---: | ---: |
| Hexner | ≤ 5.14e−5 | ≥ 0.373 | ≥ 0.340 |
| Landing | [0.214, 8.24] | ≥ 26.9 | ≥ 30.3 |
| Coupled flight | ≤ 7.10e−5 | — | ≥ 0.112 |
| TwoArmLift | ≤ 1.11e−8 | — | +∞ |

The dual training objective replaces the maximum over types at the terminal state with log-sum-exp. Its P1 response network selects one control per parent before the current P2 draw. The theoretical lower game allows a response after that draw. This adaptation trains a candidate P2. The deviation checks below assess the resulting strategy independently of its training objective.

The main comparison uses two dual atoms for two types. This is a fixed-width variant of CAMS-MPC motivated by the support bound for the ordered game. We also train [three-atom policies](../results/simultaneous/cams-lq/dual-three.json) with the same P1 checkpoints, initial dual coordinates and dual budget. With full enumeration their median lower bounds were 0.392 and 27.4 in Hexner and landing. With sampling, the bounds for Hexner, landing and flight were 0.355, 28.1 and 0.109. The TwoArmLift response remains unbounded. The full dual tree shrinks from 59,049 leaves to 1,024 when going from three atoms to two. Median updates increased from 648 to 6,222 in Hexner and from 515 to 5,826 in landing. Lower bounds cannot determine which width produced less exploitable play.

These are medians of bounds over five seeds at the nominal start. The CAMS policies receive 20 optimizer seconds each, first primal and then dual. Plot time starts after the primal solve. Dual jobs ran concurrently on CPU, so these results do not measure end-to-end solver speed. The [per-seed records](../results/simultaneous/cams-lq/dual.json) include the untrained pair, the final P1 with the initial dual network, and eight further dual checkpoints. We recompute the starting dual coordinates for the untrained pair using the initial primal policies.

The [Riccati pair records](../results/simultaneous/cams-lq/riccati.json) include both initial and final P1 and each saved P2. In Hexner, flight and TwoArmLift we time the backward recursion and dual initialization from the game arrays. The medians were 1.3, 3.6 and 3.5 ms. These are single solves, shown as diamonds. We verify that a feasible P1 control sequence attains the dual floor for each type. Both response values are exact up to floating point. The simulated joint cost in the two long games affects the individual gaps only.

For landing, we train up to 2,000 updates or 20 optimizer seconds, whichever comes first. All five fits reached 2,000 updates in 12.6–13.6 seconds (median 13.08). Neural timings exclude input preparation, setup, compilation, evaluation and checkpoint writes on both sides. The independent multistart search produces a feasible P1 response, hence a lower bound on exploitability. For an upper bound on exploitability, we need a lower bound on the informed player's minimum cost L. We fixed the same P2 weights and used the relation between the network inputs and outputs. The running cost is identical across types. Its accumulated difference stays zero, so the inputs are affine in earlier hidden outputs and P1 actions. Write h = tanh(s) and r = s − h. Both are odd and nondecreasing. Thus (hᵢ ± hⱼ)(rᵢ ± rⱼ) ≥ 0 with matching signs. We use pairs within each layer and differences from fixed inputs 0, ±0.75 and ±2.

The [certificate verifier](../experiments/landing_neural_certificate.py) writes each type's cost as a quadratic in (1, h, U). It subtracts nonnegative multiples of those products and adds diagonal shifts on the constant and hidden entries. All hidden shifts must be nonnegative. If the result is positive semidefinite, the original cost is bounded below by minus the sum of the shifts since |h| ≤ 1. We average over types. These floating-point checks include a positive margin and cover all 100 trained checkpoints. This reduced the final median upper bound from 23.4 to 8.24. The interval still allows substantial uncertainty in the exact value.

### Unilateral deviations

![Both unilateral gaps and their average](../results/simultaneous/cams-lq/cams_gaps.png)

For each seed, freeze both policies and evaluate their joint cost J in simultaneous play. P1 minimizes, so its deviation gap is J − L. P2 maximizes, so its gap is B − J. NashConv is their sum and exploitability is half that sum. The [per-checkpoint data](../results/simultaneous/cams-lq/deviations.csv) include the initial pair, the dual phase with final P1 fixed and the final pair. The binary recursion is solved once for each run. Its initial pair uses the initial P1 and solved P2. The table of means uses the same five pairs for all columns. Averages use unrounded values.

Against the binary Riccati policies both best-response values are exact up to roundoff. Sampling the joint cost affects the division into two gaps on the long grids. For neural landing P2, the numerical P1 response makes the reported P1 gap and the resulting exploitability lower bounds. The independent upper bound uses the activation inequalities above.

For CAMS-MPC we compare the independent response described below, keeping the original strategy, and a final-move deviation. Only at the last move, each player can replace its random action by its conditional mean. P1 conditions on its own type and P2 uses its own dual state. The payoff change for a quadratic equals half the conditional variance weighted by the corresponding signed curvature. When the terminal control cross term is zero P1 instead takes the exact minimizing last action. We integrate these final changes over the action laws conditional on each history. This never requires observing the opponent’s current action. We retain the largest estimated improvement for each player.

For Hexner and landing we sum all 4¹⁰ joint paths for every two-atom point in the plot and 6¹⁰ paths for the archived initial and final three-atom checks. This gives the pair cost J and the last-move improvements up to floating point error. The largest feasible improvement gives a lower bound on each best-response gap. We round these CAMS-MPC bounds down. The [240 sums](../results/simultaneous/cams-lq/joint-costs.json) use the policies in the original traces. For the five full landing runs with two atoms and 20 seconds per player, Table 3 uses the same enumerated costs as the independent [dual training check](#dual-training-in-landing).

For long games and the unplotted intermediate three-atom checkpoints we keep the original sampling estimates. The CSV column 'joint_evaluation' labels each row. Sampling and selecting a deviation can overstate or understate the result. The unbounded TwoArmLift response is analytical. The medians in Table 2 use bounds independent of J.

### Dual training in landing

The [landing stress test](../results/simultaneous/cams-lq/landing-stress/results.json) holds the five full-tree primal policies and starting dual coordinates fixed. The opponent trained within the dual game is separate from the primal policy used to evaluate simultaneous play. We reconstructed the training opponent after the last update and checked that every original P2 parameter matched the archived checkpoint. In all five seeds the learned opponent approached the first site. Steering P1 to the second site raised the mean dual objective from 0.058 to 86.14 at the same weights. The two fixed approaches use complete-information tracking, with the target chosen before the game. The replay puts each sequence directly into a single response network using its root command and output biases. It checks that the controls agree with tracking at every prefix. For each leaf it computes both the training log-sum-exp and the exact maximum over types before averaging over paths. Rescoring the same controls with the exact terminal maximum gives 0.058 and 86.14 to the displayed precision. This verifies that the response network missed a better solution. It does not establish what caused the error.

For a sensitivity check we initialized two training opponents from identical weights. Each first takes 128 gradient steps toward its own site against zero P2 commands. After clearing momentum, both ascend the original dual objective. P2 descends the larger of the two expected costs. The initialization updates count toward the time limit. These exploratory runs shared CPU resources. The long runs keep P1 fixed and extend only the dual budget. Fixed-count replay can run faster or slower on other machines.

| Opponents | P2 seconds | Trained objective | Best fixed approach | P1 gap | P2 gap | Exploitability |
|---|---:|---:|---:|---:|---:|---:|
| One | 20 | 0.058 | 86.14 | 3.70 | 56.55 | 30.13 |
| One | 200 | 0.021 | 92.61 | 4.08 | 58.53 | 31.30 |
| Two | 20 | 0.200 | 1.47 | 1.71 | 29.93 | 15.82 |
| Two | 50 | 0.312 | 3.74 | 1.83 | 30.77 | 16.30 |

The last three columns are lower bounds on means, rounded down. We integrate over all 1,024 dual and 1,048,576 joint paths and consider the same feasible deviations used for the estimates above. We tighten the bounds using the reference interval and L ≤ V ≤ B. Use `joint_exact`, `delta1_lower`, `delta2_lower` and `enumerated_lower` for this table. The sampled fields are retained for comparison. The two-opponent median lower bound of 20.58 exceeds our upper bound of 8.24. Two individual runs have lower bounds below 8.24, so this is a comparison of medians.

For each seed the 20-second fits face the same deployed P1. Its best-response cost B is finite and unchanged, so the change in the actual P2 deviation gap B − J is J(one) − J(two). Full enumeration gives a mean decrease of 26.61 across five runs, with four decreases and one increase. The best-response cost against P2 can change, so this does not rank joint exploitability.

With the environments above, the first command verifies all 20 saved fits without JAX. The second retrains seed zero for the recorded update counts. Omit the seed argument to replay every fit. For fresh training, add `--seconds 20` and pass the resulting checkpoint to `--score` with the corresponding seed.

~~~sh
"$PY" -m experiments.cams_landing_stress "$W/games"
"$J" -m experiments.cams_landing_stress "$W/games" --train "$W/stress" --seed 0
~~~

### Replay from saved weights

~~~sh
python -m experiments.cams_pairs runs/endpoints --rescore
python -m experiments.cams_dual_score runs/dual-replay --check
python -m experiments.cams_riccati runs/riccati.json --check
python -m experiments.cams_enumerate --atoms 2
python -m experiments.cams_enumerate --atoms 3
~~~

The first command recomputes the independent P2 responses against 50 frozen P1 policies. Its separate [primal opponent diagnostic](../results/simultaneous/cams-lq/pairs.json) concerns the best-response networks used during primal training. It does not enter Table 2. The second command checks all 60 dual policies ([two atoms](../results/simultaneous/cams-lq/dual) and [three atoms](../results/simultaneous/cams-lq/dual-three)) against their [primal checkpoints](../results/simultaneous/cams-lq/endpoints), recomputes the starting dual variables, the deviation by P1 and cross-play, and checks the resulting bounds against the archive. The third command rebuilds the binary policies, replays the neural deviations on the original dynamics and checks the 20 Riccati pairs. The last two commands reconstruct 200 two-atom and 40 three-atom costs from the released networks, including initialization. For a faster check add --endpoints --seeds 0. The three-atom run visits 60,466,176 joint leaves per pair. The [compact archives](../results/simultaneous/cams-lq/checkpoints) share initial weights between full and sampled runs. Each policy still uses its own archived dual coordinates. The original Monte Carlo scores are retained for checking the checkpoints.

To draw the figures directly from the scores, copy the JSON records, including joint-costs.json and delayed/records.json, to a fresh directory and run python -m experiments.cams_report DIRECTORY --paper. The long-grid intermediate fits and fixed-range sensitivity fits are represented by scores. The 20 additional landing dual checks include weights.

### Landing dual training

Use the JAX interpreter and work directory from the reproduction commands above.

~~~sh
for seed in 0 1 2 3 4; do
    folder="$W/landing-dual/$seed"
    mkdir -p "$folder"
    cp results/simultaneous/one/landing.npz "$folder/"
    "$J" -m experiments.cams_landing "$folder" "$seed"
done
~~~

The [released checkpoints](../results/simultaneous/cams-lq/riccati) include every 100th update. Each seed changes the initial hidden weights. As in the original training procedure, the inner solver uses a common schedule of starting points. The held-out response search runs after training.

### CAMS-MPC dual training

Follow the primal training instructions above first. The public ICLR branch supplies the primal solver. This repository includes a portable implementation of the dual model used for these LQ runs. The dual trainer uses the same command parameterization as the corresponding primal trainer. Save each support size in its own directory.

~~~sh
for atoms in 2 3; do
    dir="$W/dual"
    if [ "$atoms" = 3 ]; then dir="$W/dual-three"; fi
    "$PY" -m experiments.cams_dual_start "$W" "$dir"
    for game in flight-bullet manipulation; do
        "$J" -m experiments.cams_dual_train "$W/games/$game.npz" "$dir" --atoms "$atoms" --sample --scale 3
    done
    for game in hexner landing; do
        "$J" -m experiments.cams_dual_train "$W/games/$game.npz" "$dir" --atoms "$atoms" --unrestricted --sample
        "$J" -m experiments.cams_dual_train "$W/games/$game.npz" "$dir" --atoms "$atoms" --unrestricted
    done
    "$PY" -m experiments.cams_dual_score "$W" "$dir"/*
done
~~~

Use a fresh output directory for a new sweep. The trainer skips completed fits. The two conditional costs of the primal networks initialize the dual variable, by enumeration on the short grids and 8,192 draws per type on the long grids. Each dual head outputs a distribution on M commands and M vectors translated so their weighted mean equals the current dual variable. Subtract the incurred stage loss from both coordinates after each move. Terminal training uses log-sum-exp of the dual coordinates minus the typewise terminal losses. The auxiliary P1 response sees the state and first dual coordinate before the draw. Both are approximations to the ordered dual recursion. Training uses the primal width and command heads, momentum 0.6, norm clipping at √10, ascent at 0.003 for the P1 opponent and descent at 0.01 for dual P2. Enumeration sums all M^10 terminal histories via common prefixes. The sampled version draws 256 paths with a leave-one-out baseline.

### Rebuild the paired comparison from fresh runs

After both sets of dual runs, the primal replay and the [delayed-feedback run](../experiments/cams_delayed.sh), use a separate output directory. The following commands assume that the delayed-feedback run was saved to `runs/twoarm-feedback` as above.

~~~sh
mkdir -p "$W/paired/delayed"
cp runs/twoarm-feedback/analysis/delayed/records.json "$W/paired/delayed/"
"$PY" -m experiments.cams_report "$W/paired" --collect "$W" --paired --paper
~~~

This checks the paired steps, assembles the CAMS-MPC dual scores, solves the binary duals, evaluates the five new landing policies and generates the rows for Tables 2 and 3 and the additional plots. Use the two-atom CAMS-MPC rows for the paper. Timings depend on hardware. Both CAMS-MPC variants keep their support size fixed throughout. The adaptive solver that grows from one to at most two atoms on a binary game is a different algorithm and was not benchmarked. The reported P2 times exclude neural setup and initialization. Each binary solve includes its own initialization.

### Independent responses

The deployed policies make simultaneous draws. To test P2, let each type use its complete-information saddle feedback. The resulting cost is the complete-information value less a sum of nonnegative quadratic residuals in P2's actions. For ten steps the script sums the cost over all dual paths and checks the square identity. For longer games the first eight moves give a deterministic upper bound on the attainable cost. We tighten it with 8,192 independent pairs of trajectories using capped residuals. The confidence calculation covers 540 original tests for the P2 response and 1,800 additional tests for the P1 response over the two support sizes, giving simultaneous 95% coverage for the pair analysis. We use the value interval to tighten both endpoints. Half their nonnegative difference bounds exploitability from below.

The controlled comparison uses the same primal checkpoints at both dual widths. Neither the initialization nor any training update uses a best response from the pair evaluation.
