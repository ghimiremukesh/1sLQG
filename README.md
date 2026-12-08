# 1sLQG

Learn how an informed player should move and when its actions should reveal a private goal. The PyTorch solver optimizes signaling probabilities through a tree of linear–quadratic games. The repository includes the original Hexner experiments, trained policies, and reproducible comparisons with the analytical solution.

![Analytical and learned trajectories for both private targets in Hexner’s homing game](results/reproduction/hexner/cell_26_figure_0.png)

## Choose an experiment

| Question | Start here | Hardware |
| --- | --- | --- |
| Can I reproduce the published homing trajectories? | [Hexner setup, checkpoints, and training commands](HEXNER.md) | CPU, Python 3.12 |
| How close are the saved results to the analytical and archived references? | [Verification report](results/reproduction/verification.json) and [interpretation of the discrete reference](REPRODUCTION_NOTES.md) | CPU |
| How do I train policies for navigation, stabilization, flight, and manipulation? | [Simulator experiment branch and hardware runbook](https://github.com/ghimiremukesh/1sLQG/blob/codex/benchmark-experiments/EXPERIMENTS.md) | CPU simulators for four families; Linux and NVIDIA RTX for the second flight engine |

## Run Hexner

```bash
git clone https://github.com/ghimiremukesh/1sLQG.git
cd 1sLQG
uv sync --locked
uv run python tools/verify_sources.py
uv run python tools/reproduce.py hexner --output results/my_hexner
uv run python tools/check_reproduction.py
```

Use a fresh output directory. The reproduction command loads a supplied checkpoint and writes trajectories, plots, and numerical summaries. To retrain the informed policy, start with `uv run python scripts/train_hexner_primal.py --help`. For the simulator suite, switch to `codex/benchmark-experiments` and follow `EXPERIMENTS.md` on that branch.

## Repository map

| Path | Contents |
| --- | --- |
| [`MPC_2p0s1/`](MPC_2p0s1/) | LQ games, belief updates, Riccati solvers, signaling networks, and checkpoints |
| [`scripts/`](scripts/) | Hexner training entry points |
| [`notebooks/`](notebooks/) | Original experiments and visualizations |
| [`tools/`](tools/) | Reproduction, source-integrity checks, and comparison utilities |
| [`results/reproduction/`](results/reproduction/) | Saved numerical evidence and figures |

[Paper](https://arxiv.org/abs/2605.03112) · [Reproduction guide](HEXNER.md) · [License](LICENSE)
