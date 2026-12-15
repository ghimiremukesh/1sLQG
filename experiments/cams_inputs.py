"""Export exactly the nominal games used in the one-sided gap plots."""

import json
from pathlib import Path

import numpy as np

from oslqg_bench.lq.security import HistoryPolicy, SequenceGame

from .fit_security import problem
from .landing_match import LOWER, UPPER

ROOT = Path(__file__).resolve().parents[1] / "results/simultaneous"

GAMES = ("hexner", "landing", "flight-bullet", "manipulation")


def bounded_p1_response_unbounded(name):
    """Check for a positive pure P2 quadratic direction on these LQ grids.

    For bounded P1, all terms involving its actions grow at most linearly
    along a fixed P2 ray. A positive quadratic term for every type proves
    B = +infinity. This check does not apply to Riccati state feedback.
    """
    game, x, _ = problem(name)
    seq = SequenceGame.condense(game, x)
    start = seq.steps * seq.du
    vv = seq.matrix[:, start:-1, start:-1]
    # In TwoArmLift a constant yaw command suffices. On the other three
    # grids strict negative curvature in V rules out unbounded growth.
    if np.linalg.eigvalsh(vv).max() < 0:
        return False
    if name == "manipulation":
        yaw = np.tile(np.eye(seq.dv)[3], seq.steps)
        if np.all(yaw @ vv @ yaw > 0):
            return True
    raise ValueError(f"Unresolved response curvature for {name}")


def export(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for name in GAMES:
        g, x, p = problem(name)
        if name in GAMES[2:]:
            with np.load(ROOT / "cams-lq" / f"{name}.npz") as data:
                x, p, D = data["x"], data["p"], data["D"]
                first = int(data["first"])
                policy = HistoryPolicy(data["offset"], data["gain"])
            seq = SequenceGame.condense(g, x)
            lo = p @ seq.best_response(policy)[0]
            # The reference P1 plans use strictly causal coordinates U = Z + D V.
            n, m = seq.steps * seq.du, seq.steps * seq.dv
            if np.any(D[np.arange(n)[:, None] // seq.du <= np.arange(m) // seq.dv]):
                raise ValueError("Reference uses a current or future action")
            T = np.eye(n + m + 1)
            T[:n, n:-1] = D
            H = T.T @ seq.matrix @ T
            transformed = SequenceGame(
                (H + H.transpose(0, 2, 1)) / 2, seq.steps, seq.du, seq.dv
            )
            hi = transformed.worst_cost(p, transformed.shared_prefix(p, first))
            np.testing.assert_allclose(lo, hi, atol=1e-10, rtol=0)
            lo, hi = min(lo, hi), max(lo, hi)
        elif name == "landing":
            lo, hi = LOWER, UPPER
        else:
            lo = hi = json.loads((ROOT / "p1/traces.json").read_text())[name][
                "value_lower"
            ]
        arrays = {
            k: np.asarray(getattr(g, k), dtype=float)
            for k in ("A", "B1", "B2", "R", "S", "Q", "q", "c")
        }
        for key in ("R", "S"):
            np.testing.assert_array_equal(*arrays[key])
        np.savez(
            folder / f"{name}.npz",
            **arrays,
            x=x,
            p=p,
            K=g.cfg.K,
            tau=g.cfg.tau,
            lo=lo,
            hi=hi,
        )


if __name__ == "__main__":
    import sys

    export(Path(sys.argv[1]))
