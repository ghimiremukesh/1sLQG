"""Figure 3. Integrate type uncertainty over all public histories of the saved P1 policies."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.ticker import PercentFormatter

from oslqg_bench.lq.flight_tree import FlightTree, initialization
from oslqg_bench.tasks import make_task
from tools.paper_style import BLUE, INK, RED, STYLE

ROOT = Path(__file__).resolve().parents[1] / "results/simultaneous/joint"
PANELS = ("navigation", "cartpole", "flight-bullet", "manipulation")
UPDATES = {"cartpole": 2000, "flight-landing": 5000}


def primal_coefficients(task):
    """Return C*_(h-1) + d_h in play order for the common-quadratic primal tree."""
    for matrix in (task.R, task.S, task.Q):
        np.testing.assert_array_equal(matrix[0], matrix[1])
    A, B = task.A, np.hstack((task.B1, task.B2))
    R, S = task.R[0], task.S[0]
    m = len(R)
    running = np.zeros((B.shape[1], B.shape[1]))
    running[:m, :m], running[m:, m:] = task.dt * R, -task.dt * S
    P, r = task.Q[0], task.q[0] - task.q[1]
    C = 0.0
    scores = []
    for _ in range(task.steps):
        H, F, z = running + B.T @ P @ B, B.T @ P @ A, B.T @ r
        np.linalg.cholesky(H[:m, :m])
        np.linalg.cholesky(-H[m:, m:])
        offset = np.linalg.solve(H, z)
        scores.append(C + 0.5 * z @ offset)
        C = min(0.0, scores[-1])
        r = A.T @ r - F.T @ offset
        P = A.T @ P @ A - F.T @ np.linalg.solve(H, F)
        P = (P + P.T) / 2
    return np.array(scores[::-1])


def fraction(task, x, p, w, seed):
    """One minus expected conditional variance divided by prior variance."""
    if task.name == "flight-landing":
        # The tree sums squared posterior increments by reach probability.
        # Uniform suffixes have zero increments. Use the martingale identity.
        tree = FlightTree(task, initialization(task.steps, seed, 0.1))
        score = tree.evaluate(*(torch.from_numpy(a[None]) for a in (x, p, w)), 0.001)
        return score.innovation[0].numpy().cumsum() / np.prod(p)
    if w.shape != (task.steps,) or not np.isfinite(w).all():
        raise ValueError("Invalid signal sequence")
    if task.name == "cartpole":
        # Only the low-effort type can exit. All exited paths have zero variance.
        survival = np.exp(-np.logaddexp(0, w)).cumprod()
        return 1 - survival / (p[1] + p[0] * survival)
    if np.any((w < 0) | (w > 1)):
        raise ValueError("Invalid split strength")
    # The scalar parameters are indexed by remaining horizon, in reverse order.
    return 1 - (1 - w[::-1] ** 2).cumprod()


def read_runs(name, root=ROOT):
    task = make_task(name)
    with np.load(root / f"{name}-p1.npz") as data:
        np.testing.assert_array_equal(data["p"], [0.5, 0.5])
        if data["steps"][-1] != UPDATES.get(name, 300):
            raise ValueError("Missing final checkpoint")
        runs = np.stack(
            [
                fraction(task, data["x"], data["p"], data[f"s{seed}"][-1], seed)
                for seed in range(5)
            ]
        )
    if (
        runs.shape != (5, task.steps)
        or not np.isfinite(runs).all()
        or runs.min() < -1e-12
        or runs.max() > 1 + 1e-12
        or np.any(np.diff(runs, axis=1) < -1e-12)
    ):
        raise ValueError("Invalid total variance decomposition")
    return np.column_stack((np.zeros(5), runs))


def reveal_moves(runs):
    crossed = runs >= 0.99
    if not crossed.any(axis=1).all():
        raise ValueError("A run does not reach 99% disclosure")
    return crossed.argmax(axis=1)


def draw(output):
    curves = {name: read_runs(name) for name in (*PANELS, "flight-landing")}
    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(6.75, 1.23))
        for i, name in enumerate(PANELS):
            # Align with the artwork in plot_simulators.py (units in points).
            ax = fig.add_axes([(30 + 122.958 * i) / 486, 0.31, 81 / 486, 0.61])
            K = curves[name].shape[1] - 1
            ax.set_xlim(-0.02 * K, 1.01 * K)
            ax.set_ylim(-0.045, 1.045)
            ax.set_xticks([0, K // 2, K])
            ax.set_yticks([0, 0.5, 1])
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
            ax.grid(axis="y", lw=0.45, color="#d6d6d6")
            ax.set_axisbelow(True)
            ax.tick_params(axis="both", pad=2)
            series = [name] if i != 2 else [name, "flight-landing"]
            for game in series:
                runs = curves[game]
                moves = reveal_moves(runs)
                if not np.all(moves == moves[0]):
                    raise ValueError("Use a range for the disclosure move")
                k = int(moves[0])
                if game not in UPDATES:
                    scores = primal_coefficients(make_task(game))
                    if not (np.all(scores[: k - 1] < 0) and scores[k - 1] > 0):
                        raise ValueError(
                            "Primal prediction differs from the learned timing"
                        )
                    print(
                        game,
                        "primal coefficient around first disclosure",
                        scores[max(0, k - 2) : k],
                    )
                print(
                    game,
                    "move",
                    k,
                    "before",
                    runs[:, k - 1].max(),
                    "after",
                    runs[:, k].min(),
                )
                private = game == "flight-landing"
                color = RED if private else BLUE
                xs = np.arange(K + 1)
                ax.step(
                    xs,
                    runs.mean(0),
                    where="post",
                    lw=1.4,
                    linestyle="--" if private else "-",
                    color=color,
                )
                ax.plot(
                    k,
                    runs[:, k].mean(),
                    "s" if private else "o",
                    ms=3.1,
                    color=color,
                    clip_on=False,
                )
                right = k < K / 2
                ax.annotate(
                    str(k) if i == 2 else f"Move {k}",
                    (k, 0.5),
                    xytext=(4 if right else -4, 0),
                    textcoords="offset points",
                    color=color,
                    weight="bold",
                    ha="left" if right else "right",
                    va="center",
                    fontsize=8,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5},
                )
        fig.text(
            0.5,
            0.018,
            "Reduction in P2’s uncertainty by completed move",
            ha="center",
            size=8,
            color=INK,
        )
        fig.savefig(
            output,
            dpi=210,
            metadata={"CreationDate": None} if Path(output).suffix == ".pdf" else None,
        )
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    torch.set_num_threads(1)
    draw(parser.parse_args().output)
