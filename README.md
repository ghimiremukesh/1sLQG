# Hidden goal

[Play as the uninformed player](https://ghimiremukesh.github.io/1sLQG/) in the MPE2 Simple Adversary adaptation from [Learning Signaling Strategies in Linear-Quadratic Games with One-Sided Information](https://github.com/ghimiremukesh/1sLQG). Both players choose their controls simultaneously at each of the 25 decisions. P2 sees the prior at reset and can use P1’s last control starting at the next decision. Hold the arrow keys or drag on the arena to steer in real time. Release to coast. Space pauses or resumes. The browser samples your force once per 0.1-second simulator step and interpolates positions between decisions. At full speed a round lasts 2.5 seconds. The default half speed gives you five seconds, and quarter speed gives you ten. The result gives your payoff and both terminal goal distances. The public belief is an optional aid.

The symmetric prior assigns 50% to each landmark. The asymmetric priors assign 75% to the left or right. The [replay gallery](https://ghimiremukesh.github.io/1sLQG/replays.html) pairs the two true goals for each prior and each of three starting geometries. Two clips use additional seeded simulations for cases absent from the published test split.

## Playable policies

All four opponents use the seed-0 policy checkpoints from the navigation experiments. Tree Riccati and its type-independent ablation use 300 primal training updates. Public-belief PPO and recurrent PPO each use 1,500 updates of simultaneous self-play. The [manifest](assets/navigation.json) records model dimensions, training updates and source checkpoint hashes. The opening round puts the human at least 0.35 world units closer to each landmark. New-round settings also allow P1 to have that head start, put each player within 0.45 units of a different landmark, or draw positions without restriction. Layouts condition the benchmark’s uniform initial-position distribution on public distances. The private goal is drawn independently from the selected prior.

The browser uses the MPE2 navigation equations, the released running and terminal costs, and a new policy evaluation on every decision. For navigation, both goal types share the same quadratic matrices and the two axes and players separate. The tree solver therefore uses one scalar Riccati gain per horizon and averages the goal-dependent linear term over descendant edges. The public-action encoding and Bayesian update follow the benchmark. The PPO actors use their exported continuous-action distributions and the recurrent actor carries its GRU state across decisions. As in any client-side game, someone inspecting the runtime can discover a round’s private state.

## Reproduce or update the site

The `gh-pages` branch serves the static site from its root. Preview it locally with `python -m http.server 8000 --bind 127.0.0.1`, then visit `http://127.0.0.1:8000/`.

To update the navigation policies, use the benchmark Python environment with `oslqg_bench` and MPE2 installed. Set `SEED_DIR` to a completed paper run, for example `runs/simultaneous/paper/navigation/seed-0` in the experiments checkout. Run these commands from the Pages checkout.

```bash
python tools/export_navigation.py "$SEED_DIR/policies"
python tools/reference_navigation.py "$SEED_DIR" /tmp/navigation-reference.json
node tools/check_parity.mjs /tmp/navigation-reference.json
```

The parity check compares every command, public posterior, physical state and final score to native PyTorch/MPE2 rollouts. It covers the six prior/goal combinations and supplies two opponent action sequences per scenario. The two-step opponent’s costs are also checked against the paper’s saved evaluation. The second sequence exercises responses outside the recorded trajectories. Commit the exported manifest and weights together after this check passes.
