# Neural one-atom feedback

The unrestricted CartPole, nominal landing and private-weight flight comparisons use the lower-dual objective in *State-Constrained Continuous-Control Zero-Sum Dynamic Games with One-Sided Payoff Information* (Anonymous, 2027, §4.2 and Appendix C). This JAX adaptation uses a single branch, a linear output without clipping, full physical horizons and no terminal smoothing. The original bounded-action application is separate. See [mathematical checks](causal-comparison.md) and [affine baseline](joint.md).

A common strictly causal correction works on all three grids. In the two landing models the uninformed vehicle's terminal block is negative semidefinite and its effort penalty is strict. Zero correction works. In CartPole only the effort matrix R varies. Subtracting the smaller effort penalty from the larger gives a positive semidefinite difference. The upper type's causal correction therefore transfers to both types. Positive stage margins for both players are verified by the rational comparison. Neither argument requires the optimal action to be affine.

## Reproduce

Run from the repository root. Use the project Python for game export, scoring and plotting. Set JAXPY to a Python with CPU JAX 0.9.2, NumPy 2.5.3 and SciPy 1.18.1 for fitting, search and gradient checks. Reproduction writes to a separate folder. The plot and derivative commands read the archived [neural arrays](../results/simultaneous/one). The P1 checkpoints and maximizing responses are the same as in the earlier [paired runs](../results/simultaneous/joint).

~~~sh
mkdir -p runs/one-repro
python -m experiments.one_data runs/one-repro cartpole landing flight-landing
"$JAXPY" -m experiments.one_dual runs/one-repro cartpole landing flight-landing
"$JAXPY" -m experiments.one_audit runs/one-repro cartpole landing flight-landing
"$JAXPY" -m experiments.one_stress runs/one-repro cartpole landing flight-landing
python -m experiments.one_pair runs/one-repro cartpole landing flight-landing
"$JAXPY" -m experiments.one_verify
python -m pytest -q tests/test_one_policy.py tests/test_joint.py tests/test_causal_comparison.py tests/test_saddle_certificate.py
python -m experiments.joint_figure runs/one-repro/main.pdf main
python -m experiments.joint_figure runs/one-repro/landing.pdf appendix
~~~

For each fixed initial context a stage-specific tanh network with 24 hidden units adds a nonlinear residual to the initial command. CartPole starts at zero. In the separate trackers the initial controller maximizes the prior-weighted tracking reward of the uninformed vehicle. The output uses only the public state and the change in relative dual coordinates since initialization. Centering absorbs a fixed initial target into each hidden bias. The relative coordinate evolves with differences in running costs, so it is identically zero in the separate trackers. Their physical feedback still depends nonlinearly on the observed motion.

For fixed centered weights the policy is invariant to the initial dual offset. With typewise infima s, minimizing max_i(z_i−s_i)−pᵀz over z gives −pᵀs. We approximate each infimum with L-BFGS in causal Riccati coordinates. The response uses the initial controller's best-response feedback plus an increment mapped through the inverse transpose of the response pivot's Cholesky factor. This map is triangular and invertible for every deployed deterministic policy. Adam updates the actor at the worst trajectory found for each type. Training uses eight starts, four retained and four refreshed, and at most 24 response iterations per update. The actor learning rate follows cosine decay from 0.003 to 0.00015. The stored networks include initialization and every paired checkpoint.

The audit uses 16 starts per type with separate random seeds, reference plans and previous responses. It allows 180 iterations and 350 refinement iterations. Eight further batches of 16 starts at the final policies changed the weighted costs by less than 1e−12. All physical minimizing paths are saved. The search is local. The found cost is an upper bound on the infimum against P2. Hence the reported NashConv and exploitability are numerical **lower bounds**, even when gradients are small. The cost for the policy pair is integrated over CartPole exits and nominal landing histories. Private flight uses 32 draws per uniform tail with exact prefix probabilities, which affects only the estimated gain split.

| Mean over five final P1 seeds against one P2 fit | P1 deviation gap found | P2 deviation gap | Exploitability lower bound |
|---|---:|---:|---:|
| CartPole | 3.378e−9 | 1.461e−10 | 1.762e−9 |
| Nominal landing | 0.092565 | 0.206238 | 0.149402 |
| Private-weight flight | 0.024851 | 0.002307 | 0.013579 |

Run `python -m experiments.deviation_replay` to compare P2 policies against the same P1. For P1 at update 100 in nominal landing, switching P2 from initialization to update 100 reduces its deviation gap from 2.371 to 1.253. For P1 at update 250 in private-weight flight the corresponding gap falls from 0.189 to 0.077. Comparing matched pairs at different times also changes P1, so the P2 gap can rise even when P2 responds better to the new P1.
