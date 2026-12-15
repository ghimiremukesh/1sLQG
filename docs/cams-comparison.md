# Comparing P1 learning on LQ games

This experiment uses the public CAMS-MPC implementation from [Ghimire et al., Solving Football by Exploiting Equilibrium Structure of 2p0s Differential Games with One-Sided Information, ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/0df745d55f0c45ffc3d408a27cb1785f-Abstract-Conference.html). Obtain the external MPC directory from the paper's code link at commit `a17e2915012ad79974d6f11cb16feef306bd8150` on the iclr branch. Retain its license. The adapter checks the three source digests at import. The dependency is external and its code is excluded from this repository.

## Protocol

Use the same discrete dynamics, costs, nominal starts and uniform priors as the paper. Hexner and nominal landing use ten steps, coupled flight 30 and TwoArmLift 32. The simulator tasks use the unrestricted LQ models throughout. We compare implementations on CPU in double precision. Each seed runs in a fresh process. Time begins after initialization and a warm-up with no retained update. The JAX timer includes synchronized gradient and optimizer steps. The Torch timer includes forward, backward and Adam. Setup includes model construction and warm-up including JAX compilation, excluding imports. Checkpoint serialization and evaluation are outside both timers. Process high-water RSS includes the runtime. CPU backend, compilation, network size and parameterization affect these numbers.

The full CAMS arm uses the released players, path construction, loss, gradients, clipped momentum optimizers and simultaneous timing. We supply an LQ environment, batch the optimizer calls under JIT and disable pruning and per-step logging. The tests compare one update against the upstream step. The neural networks have two 32-unit hidden layers per step after the root, tanh command heads scaled by 14 on the homing games and 3 on the long grids, and a fixed revealing final label law. The scales restrict the neural policy class. The games and evaluation allow unrestricted deviations. The solver defaults are 0.003 and 0.01 learning rates, momentum 0.6 and gradient norm clip √10. These are configurations of the released solver, not a replication of a specific published runtime or hyperparameter sweep.

The released full path constructor stores a K-column int32 matrix before pruning. For flight and TwoArmLift the index storage alone is 120 and 512 GiB respectively. The latter also exceeds signed int32 indexing. These are calculated storage requirements. No full-grid timing is reported there.

The sampled arm uses 256 new independent public paths per update. At a node it draws a label with the marginal probability obtained by averaging the neural type-specific distributions under the current belief. It integrates out type at the terminal state. The gradient includes both the derivative along each realized path and the derivative of its log probability, with a leave-one-out cost baseline. It retains the full horizon and solver networks. The same numerical Bayes denominator floor as the release applies. This is an experimental extension. Compare the average of 128 batches with exact loss and gradient at the seed-zero initialization using the validation command below.

The Riccati arm fits the ordered primal game. For the two ten-step games we optimize all logits using Adam at 0.03. For flight and TwoArmLift we use the paper's binary common-curvature reduction, time network and Adam at 0.02 for 300 updates. Other runs stop just after 20 seconds of optimizer time. The two methods use different training games and policies. All tests score P1 under simultaneous play.

## Response evaluation

Each saved Riccati P1 uses the paper's encoder with separation 0.001. Quadratic elimination gives the simultaneous worst-response cost. In landing we subtract the certified reference endpoints to obtain an interval. On the other grids we use analytical or numerically matching security values.

For neural P1 on short grids, keep one P2 vector per completed history. Optimize these vectors by L-BFGS-B from zero and the rollout of the trained P2. Evaluate all 1,024 paths after each deviation, recomputing actions and probabilities. Retain only witnesses with distinct sibling actions on the response tree. Any such response is executable from observed controls, even if the other P2 policies tried during optimization have collisions. The deviation gives a lower bound on P1 exploitability. The landing sensitivity check separately restricts all P2 components to ±14 and repeats the search at the last checkpoint. Independent JAX replay recomputes the final costs using the upstream loss.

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
"$J" -m experiments.cams_train "$W/games/hexner.npz" "$W/check" --check --times .1
"$J" -m experiments.cams_validate "$W/games" > "$W/validation.json"
bash experiments/cams_runs.sh
"$PY" -m experiments.cams_score "$W/games" "$W/official"/*
"$PY" -m experiments.cams_witness "$W/games" "$W/official"/landing-*
"$J" -m experiments.cams_replay "$W/official" "$W/games" > "$W/replay.json"
```

The sampled and full CAMS arms use identical initial weights for a given game and seed. Riccati uses its own parameterization. Wall-time checkpoints can differ in update count across machines. All individual weights and response tables stay in W.

The reported sweep ran the neural jobs first (WITH_TREE=0), then the default driver to add the tree jobs. The default fresh run alternates order across seeds. CPU evaluations may run alongside training in the recorded sweep. Use the same hardware and inspect absolute times only within this protocol. For the long-grid evaluation the stochastic policy uses exactly normalized Bayes updates. A training denominator below 1e-8 would break the score identity. We make no unconditional unbiasedness claim. The rational reference in landing includes a P1 command of magnitude 50.41. Restricting the P2 search alone leaves this policy-class difference in place.

## Rebuild the comparison

After the replay command, collect all 50 fresh runs with the following command.

```bash
"$PY" -m experiments.cams_report "$W/report" --collect "$W"
```

The [archived results](../results/simultaneous/cams-lq/README.md) include the direction of each bound, individual seeds, first recorded times and the input policies for the long-grid evaluation. The two portable reference files store the starts, priors, P2 affine policies, number of shared opening moves and the causal coordinate correction D. Export recomputes both security endpoints directly. To recreate the figure without training, copy the archived results to a writable directory and run `python -m experiments.cams_report` with that directory as its only argument.
