"""Compare signaling with a fixed time for full disclosure in decoupled tracking games.

The index s counts the initial moves on which the type is hidden. If s<K,
P1 first uses a type-dependent command on move s+1 and the simultaneous P2
can first respond on move s+2. Each player solves its own tracking problem.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import sympy as sp
import torch

from oslqg_bench.lq.navigation_box import NavigationBox, evaluate

from .landing_certificate import eliminate, tracking
from .landing_match import LOWER, UPPER, DroneLanding, score

DATA = Path(__file__).resolve().parents[1] / "results/simultaneous"


def landing_tracker(player, shared):
    """Exact own tracking cost with the first 'shared' accelerations tied."""
    if player not in (0, 1) or not 0 <= shared <= 10:
        raise ValueError("Invalid drone or length of shared history")
    n = 20 - shared
    # z = (common prefix, first suffix, second suffix, 1).
    maps = []
    for kind in range(2):
        first = shared + kind * (10 - shared)
        rows = [*range(shared), *range(first, first + 10 - shared), n]
        maps.append(sp.eye(n + 1)[rows, :])
    value = sp.S.Zero
    separation2 = sp.S.Zero
    for axis in range(3):
        H = sp.zeros(n + 1)
        for i, M in enumerate(maps):
            H += M.T * tracking(i, player, axis) * M / 2
        value += eliminate(H, n)[0, 0]
        if shared < 10:
            # Compare the two controls on the first untied move.
            a = -H[:n, :n].inv(method="DM") * H[:n, n]
            separation2 += (a[shared] - a[10]) ** 2
    return value, separation2


@torch.no_grad()
def replay_landing(s):
    """Independently replay the rule through the full tree and P2 response."""
    game = DroneLanding()
    z = game.A.new_full((2**10 - 1, 2, 2), -torch.inf)
    z[:, :, 0] = 0
    if s < 10:
        z[2**s - 1, 1] = z[2**s - 1, 1].flip(0)
    return score(game, z)["B"]


def landing(root=DATA):
    own = [landing_tracker(0, s) for s in range(11)]
    other = [landing_tracker(1, s)[0] for s in range(11)]
    costs = [v - other[min(s + 1, 10)] for s, (v, _) in enumerate(own)]
    if min(sep for _, sep in own[:-1]) <= sp.Rational(1, 1000) ** 2:
        raise ValueError("An intended disclosure needs the action encoder")
    np.testing.assert_allclose(
        [replay_landing(s) for s in range(11)],
        list(map(float, costs)),
        atol=1e-10,
        rtol=0,
    )
    s = min(range(11), key=costs.__getitem__)
    learned = {}
    for arm in ("riccati", "joint"):
        sample = []
        for seed in range(5):
            run = json.loads(
                (root / f"landing-match/full/{arm}-{seed}.json").read_text()
            )
            if run["seed"] != seed or run["arm"] != arm or run["limits"][-1] != 20:
                raise ValueError("Inconsistent training run")
            row = next(r for r in run["rows"] if r["step"] == run["milestones"][-1])
            if not 20 <= row["seconds"] < 20.08:
                raise ValueError("Unexpected checkpoint time")
            np.testing.assert_allclose(
                [run["fixed"][key]["B"] for key in ("immediate", "pooling")],
                [float(costs[0]), float(costs[-1])],
                atol=1e-10,
                rtol=0,
            )
            # Read and score the released endpoint without using P2's
            # training commands. The response sees completed histories only.
            path = root / f"landing-match/full/{arm}-{seed}-20s.npz"
            with np.load(path, allow_pickle=False) as saved:
                if int(saved["step"]) != row["step"]:
                    raise ValueError("Mismatched endpoint")
                z = torch.from_numpy(saved["param0"])
                u = torch.from_numpy(saved["param1"]) if arm == "joint" else None
            np.testing.assert_allclose(
                z[0].softmax(-1).numpy(), row["opening"], atol=1e-12, rtol=0
            )
            np.testing.assert_allclose(
                score(DroneLanding(), z, u)["B"], row["B"], atol=1e-10, rtol=0
            )
            sample.append(row["B"])
        learned[arm] = np.array(sample)
    from .landing_disclosure import primal_floors, verify

    floors, ceiling = verify(root / "security/landing-disclosure.json")
    ordered = primal_floors()
    if ordered[0] != own[0][0] - other[0] or ordered[0] != min(ordered):
        raise ArithmeticError("Check the immediate-disclosure strategy")
    timing = float(min(floors))
    best = float(costs[s])
    return {
        "primal_by_shared": [float(v - other[j]) for j, (v, _) in enumerate(own)],
        "primal_timing_only": float(ordered[0]),
        "shared": s,
        "split_distance": float(sp.sqrt(own[s][1])),
        "cost_by_shared": list(map(float, costs)),
        "best_gap": [best - UPPER, best - LOWER],
        "gap_upper": {k: (v - LOWER).tolist() for k, v in learned.items()},
        "timing_only_cost": [timing, float(ceiling)],
        "timing_only_gap": [timing - UPPER, float(ceiling) - LOWER],
        "timing_only_margin": (timing - learned["riccati"]).tolist(),
        "decrease": (best - learned["riccati"]).tolist(),
        "gap_fraction_saved": (best - learned["riccati"].mean()) / (best - LOWER),
    }


def navigation_cases():
    """300 separate validation starts. Each prior gets 100 independent draws."""
    x = np.zeros((300, 8))
    x[:, [0, 1, 4, 5]] = np.random.default_rng(8675309).uniform(-1, 1, (300, 4))
    p = np.tile([0.25, 0.5, 0.75], 100)
    return list(zip(x, np.column_stack([p, 1 - p]), strict=True))


def navigation_costs(s, cases, replay=False):
    paths = [(0,) * 25]
    if s < 25:
        paths.append((0,) * s + (1,) * (25 - s))
    t = NavigationBox(paths)
    costs = []
    for x, p in cases:
        m = np.diag(p) if s < 25 else p[None, :]
        a = t.tracking(x, m, 1)
        b = t.tracking(x, m, 2, simultaneous=True)
        if max(a.gap, b.gap) > 1e-19:
            raise ValueError("Excessive gap in a box-constrained solve")
        value = a.value - b.value
        # Acceleration on the final move cannot change terminal position.
        # The two nominal controls can coincide, so score actual encoded play.
        collision = (
            s < 25 and np.linalg.norm(a.controls[0, s] - a.controls[1, s]) <= 0.001
        )
        if replay or collision:
            out = evaluate(t, x, m, bounded=True, delta=0.001)
            if not collision:
                np.testing.assert_allclose(out.cost, value, atol=1e-11, rtol=0)
            value = out.cost
        costs.append(float(value))
    return np.asarray(costs)


def navigation(root=DATA):
    val = navigation_cases()
    validation = [float(navigation_costs(s, val).mean()) for s in range(26)]
    s = int(np.argmin(validation))
    held = json.loads((root / "navigation-control/heldout.json").read_text())
    test = [(np.array(x), np.array(p)) for _, x, p, _ in held["cases"]]
    fixed = navigation_costs(s, test, replay=True)
    known = {}
    for arm, delay in (("pool", 25), ("immediate", 0)):
        known[arm] = next(r["cost"] for r in held["traces"] if r["arm"] == arm)
        np.testing.assert_allclose(
            navigation_costs(delay, test), known[arm], atol=1e-11, rtol=0
        )
    learned = {}
    for arm in ("box", "lq"):
        rows = [
            r
            for r in held["traces"]
            if r["arm"] == arm and not r["swap"] and r["step"] == 5000
        ]
        if sorted(r["seed"] for r in rows) != list(range(5)) or len(test) != 100:
            raise ValueError("Incomplete held-out scores")
        learned[arm] = np.array(
            [r["cost"] for r in sorted(rows, key=lambda r: r["seed"])]
        )
    diff = learned["box"] - fixed
    immediate = np.array(known["immediate"])
    return {
        "shared": s,
        "validation_by_shared": validation,
        "test_mean": float(fixed.mean()),
        "immediate_mean": float(immediate.mean()),
        "pooled_mean": float(np.mean(known["pool"])),
        "learned_mean": {arm: float(v.mean()) for arm, v in learned.items()},
        "learned_minus_fixed": diff.mean(1).tolist(),
        "minimum_difference": float(diff.min()),
        "fraction_of_improvement": float(
            (learned["box"] - immediate).mean() / (fixed - immediate).mean()
        ),
    }


def flight_tracker(game, start, prior, player, shared):
    """Optimize the 30 moves subject to a common prefix for the two targets.

    Position at the deadline is y + b @ actions. After the common
    prefix, eliminating the remaining controls decreases each terminal
    weight w to w*c/(c+w*||b_suffix||²), with c the stage effort price.
    """
    K = game.steps
    if game.name != "flight-landing" or player not in (0, 1) or not 0 <= shared <= K:
        raise ValueError("Expected a valid prefix in the private-weight flight game")
    axis = slice(6 * player, 6 * player + 3)
    y = (np.linalg.matrix_power(game.A, K) @ start)[axis]
    b = game.dt * (1 - 0.65 ** np.arange(K, 0, -1))
    W = np.diagonal(game.Q[:, :3, :3], axis1=1, axis2=2) / 2
    c = game.dt * (game.R if player == 0 else game.S)[0, 0, 0] / 2
    target = game.targets - y
    pre, post = b[:shared] @ b[:shared], b[shared:] @ b[shared:]
    reduced = W * c / (c + W * post)
    direction = (prior @ (reduced * target)) / (c + pre * (prior @ reduced))
    cost = c * pre * (direction @ direction) + prior @ (
        reduced * (target - pre * direction) ** 2
    ).sum(axis=1)
    if shared < K and player == 0:
        first = b[shared] * W * (target - pre * direction) / (c + W * post)
        if np.linalg.norm(first[0] - first[1]) <= 1e-3:
            raise ArithmeticError(
                "The intended move does not separate the two destinations"
            )
    return float(cost)


@torch.no_grad()
def flight(root=DATA):
    """Check all fixed disclosure times and replay the five final sparse signaling trees."""
    from oslqg_bench.lq.flight_tree import FlightTree, initialization
    from oslqg_bench.tasks import make_task

    task = make_task("flight-landing")
    learned = []
    with np.load(root / "joint/flight-landing-p1.npz") as data:
        x, p = data["x"], data["p"]
        if data["steps"][-1] != 5000:
            raise ValueError("Missing final checkpoint")
        for seed in range(5):
            tree = FlightTree(task, initialization(task.steps, seed, 0.1))
            w = data[f"s{seed}"][-1]
            score = tree.evaluate(*(torch.from_numpy(a[None]) for a in (x, p, w)), 1e-3)
            np.testing.assert_allclose(
                score.simultaneous.item(), data["br"][seed, -1], atol=1e-11, rtol=0
            )
            learned.append(
                [
                    score.primal.item(),
                    score.encoding.item(),
                    score.simultaneous.item(),
                    int(score.innovation.argmax()) + 1,
                ]
            )
    c1, c2 = np.array(
        [
            [flight_tracker(task, x, p, j, s) for s in range(task.steps + 1)]
            for j in (0, 1)
        ]
    )
    ordered = c1 - c2
    deployed = c1 - np.r_[c2[1:], c2[-1]]
    a, extra, B, move = np.array(learned).T
    return {
        "primal_by_shared": ordered.tolist(),
        "cost_by_shared": deployed.tolist(),
        "best_primal_shared": int(ordered.argmin()),
        "best_simultaneous_shared": int(deployed.argmin()),
        "learned_primal": a.tolist(),
        "encoded_primal": (a + extra).tolist(),
        "learned_simultaneous": B.tolist(),
        "largest_disclosure_move": move.astype(int).tolist(),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "game",
        choices=["landing", "navigation", "flight", "all"],
        default="all",
        nargs="?",
    )
    args = ap.parse_args()
    torch.set_num_threads(1)
    for f in (landing, navigation, flight):
        if args.game in (f.__name__, "all"):
            print(f.__name__, json.dumps(f(), indent=2), flush=True)
