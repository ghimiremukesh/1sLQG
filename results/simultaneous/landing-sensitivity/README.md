# Nominal landing sensitivity

The P1 gap is the worst simultaneous response cost less the unrestricted game value. Each feedback entry is a feasible lower bound. Table entries use simultaneous quadratic elimination, displaying the upper endpoint rounded to nearest (interval width below 1e-8 before rounding).

## Sensitivity to a fixed output range

Means across seeds 10 and 11 after 512 updates. Rate factors multiply 0.003 for P1 and 0.01 for P2. Full enumerates 1,024 paths. Sample draws 256 per update.

| ID | Scale | Width | P1 factor | P2 factor | Full feedback | Full table | Sample feedback | Sample table |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 3 | 32 | 0.1 | 0.1 | 72.639 | 39.587 | 73.883 | 41.078 |
| 1 | 3 | 32 | 1 | 1 | 24.415 | 16.245 | 24.957 | 16.921 |
| 2 | 3 | 32 | 3 | 3 | 18.518 | 15.62 | 19.7 | 15.649 |
| 3 | 14 | 32 | 0.1 | 0.1 | 2386.9 | 49.447 | 2987.2 | 54.937 |
| 4 | 14 | 32 | 1 | 1 | 2691.9 | 2.0936 | 1983.6 | 2.3171 |
| 5 | 14 | 32 | 3 | 3 | 2013.6 | 2.8137 | 2604.3 | 2.4895 |
| 6 | 64 | 32 | 0.1 | 0.1 | 64458 | 4323.7 | 68847 | 3939.1 |
| 7 | 64 | 32 | 1 | 1 | 39447 | 432.28 | 49432 | 300.87 |
| 8 | 64 | 32 | 3 | 3 | 63722 | 57.486 | 15979 | 378.92 |
| 9 | 3 | 16 | 1 | 1 | 23.272 | 16.358 | 27.046 | 16.937 |
| 10 | 3 | 64 | 1 | 1 | 16.482 | 16.14 | 17.398 | 16.884 |
| 11 | 14 | 16 | 1 | 1 | 2037.6 | 2.2524 | 1976.7 | 2.1001 |
| 12 | 14 | 64 | 1 | 1 | 1818.4 | 2.5119 | 2607.8 | 2.7802 |
| 13 | 64 | 16 | 1 | 1 | 55170 | 280.97 | 27236 | 268.45 |
| 14 | 64 | 64 | 1 | 1 | 20576 | 158.38 | 32330 | 106.25 |
| 15 | 14 | 128 | 1 | 1 | 1898.4 | 3.1557 | 2173.6 | 2.3642 |
| 16 | 14 | 32 | 0.1 | 1 | 2554.1 | 89.482 | 2346.1 | 161.98 |
| 17 | 14 | 32 | 1 | 0.1 | 3741.3 | 1.7483 | 3494.4 | 1.6176 |

## Confirmation

Each deployment selects its smallest screening mean independently. Smaller feedback bounds can also reflect weaker responses. Both deployments are scored at the same final weights for each selected setting. Entries are medians over seeds 20–24 after 20 optimizer seconds. The box column limits only the P2 deviation to ±14. Wins count seeds where the table upper endpoint falls below the feedback lower bound.

| Solver | Selected by | ID | Steps | Feedback | Box | Table | Wins |
|---|---|---:|---:|---:|---:|---:|---:|
| full | feedback | 10 | 1304 | 15.3919 | 15.3919 | 15.5512 | 1/5 |
| full | table | 17 | 2417 | 2464.55 | 311.677 | 0.935749 | 5/5 |
| sample | feedback | 10 | 2986 | 15.4332 | 15.4332 | 15.502 | 1/5 |
| sample | table | 17 | 6074 | 2202.32 | 411.281 | 0.747853 | 5/5 |

## Riccati command sensitivity

We clipped the final P1 commands after fitting and kept the probabilities fixed. This measures sensitivity to clipping. The deployed policies were never optimized subject to these limits.

| P1 limit | Minimum gap | Median gap | Maximum gap |
|---|---:|---:|---:|
| None | 0.233937 | 0.234171 | 0.234214 |
| 3 | 20.5533 | 20.5535 | 20.5546 |
| 14 | 1.22375 | 1.22469 | 1.22778 |
| 64 | 0.234029 | 0.234257 | 0.234561 |

## Landing without a prescribed command range

These are the primary fits for seeds 0–4, each evaluated twice at the same final weights. Only the P1 deployment changes. See [paired records](defaults.json).

| Solver | Median feedback lower bound | Median table gap | Table below feedback bound |
|---|---:|---:|---:|
| full | 9.31755 | 1.00468 | 5/5 |
| sample | 20.1508 | 0.85078 | 5/5 |

For screening and confirmation we replayed 384 response costs with the upstream loss. Maximum absolute discrepancy was 2.91e-11.

[Protocol and commands](../../../docs/cams-comparison.md) · [Screen records](screen.json) · [Confirmation records](test.json)
