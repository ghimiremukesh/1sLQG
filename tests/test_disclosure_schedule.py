"""Check the disclosure strategies, response timing and physical costs."""

import json

import numpy as np
import pytest
from scipy.optimize import lsq_linear

from experiments.disclosure_schedule import DATA, landing, navigation_costs
from oslqg_bench.tasks import make_task


def test_landing_uncertainty_conditioned_on_first_action():
    import torch

    from experiments.landing_openings import landing_openings
    from tools.plot_hexner import uncertainty_reduced

    reductions = []
    for seed in range(5):
        file = DATA / f"landing-match/full/riccati-{seed}-2000.npz"
        with np.load(file) as archive:
            logits = archive["param0"]
        run = landing_openings(torch.from_numpy(logits))
        # The denominator is the prior variance, including for the very
        # first move. Recover the unconditional result before averaging seeds.
        mass = run.probability.mean(0)
        post_b = run.probability[1] / (2 * mass)
        np.testing.assert_allclose(run.reduction[:, 1], (2 * post_b - 1) ** 2, atol=1e-12)
        np.testing.assert_allclose(
            mass @ run.reduction, uncertainty_reduced(logits), atol=1e-12, rtol=0
        )
        assert run.probability[1, 0] < 0.00014
        assert run.probability[0, 1] == pytest.approx(0.123, abs=0.0001)
        assert run.paths[0, 0, 1, 1] < 0
        assert run.paths[0, 1, 1, 0] > run.paths[0, 1, 0, 0]
        # The two paths starting right only diverge visibly on move 8.
        a, b = run.paths[:, 1, :, :2]
        np.testing.assert_allclose(a[:8], b[:8], atol=0.001, rtol=0)
        assert a[8, 1] < 0 < b[8, 1]
        reductions.append(run.reduction)
    down, right = np.mean(reductions, axis=0)
    assert np.all(down[1:] > 0.999)
    np.testing.assert_allclose(right[1:8], 0.61, atol=0.0002)
    assert right[8] == pytest.approx(0.894, abs=0.0001)


def test_landing_openings_invariant_to_root_label_swap():
    import torch

    from experiments.landing_openings import landing_openings

    with np.load(DATA / "landing-match/full/riccati-0-2000.npz") as archive:
        z = torch.from_numpy(archive["param0"])
    # Swap both the first labels and the corresponding descendant subtrees.
    swapped = z.clone()
    swapped[0] = z[0].flip(-1)
    for level in range(1, 10):
        n = 2**level
        nodes = slice(n - 1, 2 * n - 1)
        swapped[nodes] = z[nodes].roll(n // 2, dims=0)

    a, b = landing_openings(z), landing_openings(swapped)
    for field in ("probability", "paths", "reduction"):
        np.testing.assert_allclose(
            getattr(a, field), getattr(b, field), rtol=0, atol=1e-12
        )


def test_landing_all_dates_against_full_tree():
    result = landing()
    assert min(result["primal_by_shared"]) == result["primal_timing_only"]
    assert result["primal_by_shared"].index(result["primal_timing_only"]) == 0
    assert result["shared"] == 6 and result["split_distance"] > 46
    assert result["cost_by_shared"][6] == pytest.approx(-0.258275913531273, abs=1e-13)
    assert result["best_gap"][0] > max(result["gap_upper"]["riccati"])
    assert min(result["decrease"]) > 0.0289
    lo, hi = result["timing_only_gap"]
    assert 0.24768 < lo < hi < 0.24769
    assert max(result["gap_upper"]["riccati"]) < 0.235
    assert min(result["timing_only_margin"]) > 0.0130


def test_one_partial_policy_beats_all_disclosure_times_in_both_games():
    import torch

    from experiments.landing_disclosure import partial_disclosure, primal_floors, verify
    from experiments.landing_match import DroneLanding
    from experiments.landing_study import evaluate

    primal, simultaneous = partial_disclosure()
    lower, _ = verify()
    assert primal < min(primal_floors())
    assert simultaneous < min(lower)

    # Replay the same policy through the full tree. By default both types
    # take child zero. Only the first move and the two revelations can split.
    game = DroneLanding()
    logits = game.A.new_full((2**game.cfg.K - 1, 2, 2), -torch.inf)
    logits[:, :, 0] = 0
    logits[0] = game.A.new_tensor([[0.8, 0.2], [0.2, 0.8]]).log()
    for prefix in ("0", "1000000"):
        node = 2 ** len(prefix) - 1 + int(prefix, 2)
        logits[node, 1] = logits[node, 1].flip(0)
    replay = evaluate(logits)
    assert replay["site2"] == pytest.approx([0.2, 0.8])
    assert replay["ordered"] == pytest.approx(float(primal), abs=1e-12)
    assert replay["B"] == pytest.approx(float(simultaneous), abs=1e-12)


def test_ordered_and_simultaneous_scores_of_same_landing_policy():
    from experiments.landing_study import compare

    out = compare()
    assert out["best_primal_date"] == pytest.approx(0.2344494618011, abs=1e-12)
    assert out["ordered_floor"] == pytest.approx(0.1518688936094, abs=1e-12)
    assert out["worst_ordered"] - out["ordered_floor"] < 5e-5
    assert out["worst_deployed"] < -0.289
    assert out["riccati"]["error"] == pytest.approx(0.061524, abs=1e-6)
    assert out["riccati"]["ordered"] < out["reference"]["ordered"]
    assert out["riccati"]["B"] > out["reference"]["B"]


def direct_navigation(x, p, player, shared):
    """Build a box-constrained least squares problem from the physical plant."""
    game = make_task("navigation")
    n = game.steps
    A = game.A
    cols = game.B1 if player == 1 else game.B2
    offset = 0 if player == 1 else 4
    C = np.eye(8)[offset : offset + 2]
    state = C @ np.linalg.matrix_power(A, n) @ x
    B = np.hstack([C @ np.linalg.matrix_power(A, n - k - 1) @ cols for k in range(n)])
    effort = (game.R if player == 1 else game.S)[0, 0, 0] * game.dt / 2
    E = np.eye(2 * (2 * n - shared))
    blocks = []
    targets = []
    for i, prob in enumerate(p):
        start = 2 * shared + i * 2 * (n - shared)
        W = np.vstack((E[: 2 * shared], E[start : start + 2 * (n - shared)]))
        blocks.append(np.sqrt(prob) * np.vstack((B @ W, np.sqrt(effort) * W)))
        targets.append(np.sqrt(prob) * np.r_[game.targets[i] - state, np.zeros(2 * n)])
    result = lsq_linear(
        np.vstack(blocks),
        np.hstack(targets),
        bounds=(-1.0, 1.0),
        method="bvls",
        tol=1e-13,
    )
    assert result.success and result.optimality < 1e-10
    return 2 * result.cost


@pytest.mark.parametrize("s", [0, 19, 20, 21, 25])
def test_navigation_best_response_delay(s):
    held = json.loads((DATA / "navigation-control/heldout.json").read_text())
    cases = [(np.asarray(x), np.asarray(p)) for _, x, p, _ in held["cases"][:3]]
    score = navigation_costs(s, cases, replay=True)
    independent = [
        direct_navigation(x, p, 1, s) - direct_navigation(x, p, 2, min(s + 1, 25))
        for x, p in cases
    ]
    np.testing.assert_allclose(score, independent, atol=1e-12, rtol=0)


def direct_flight(task, x, p, player, shared):
    """Constrain copies of the physical command sequence, only tying the prefix."""
    n = task.steps
    cols = task.B1 if player == 0 else task.B2
    sign = 1 if player == 0 else -1
    H = sum(
        (
            np.linalg.matrix_power(task.A, n - 1 - j)
            @ cols
            @ np.eye(3 * n)[3 * j : 3 * (j + 1)]
        )
        for j in range(n)
    )
    y = np.linalg.matrix_power(task.A, n) @ x
    region = slice(6 * player, 6 * player + 3)
    cost = task.dt * (task.R if player == 0 else task.S)[0, 0, 0] / 2
    eye = np.eye(3 * (2 * n - shared))
    design = []
    rhs = []
    for i in range(2):
        first = 3 * (shared + i * (n - shared))
        M = np.vstack((eye[: 3 * shared], eye[first : first + 3 * (n - shared)]))
        weight = np.linalg.cholesky(sign * task.Q[i, region, region] / 2).T
        design.append(
            np.sqrt(p[i]) * np.vstack((weight @ H[region] @ M, np.sqrt(cost) * M))
        )
        rhs.append(
            np.sqrt(p[i])
            * np.r_[weight @ (task.targets[i] - y[region]), np.zeros(3 * n)]
        )
    D, b = np.vstack(design), np.hstack(rhs)
    u = np.linalg.lstsq(D, b, rcond=None)[0]
    return np.linalg.norm(D @ u - b) ** 2


def test_private_flight_all_dates():
    from experiments.disclosure_schedule import flight, flight_tracker

    task = make_task("flight-landing")
    with np.load(DATA / "joint/flight-landing-p1.npz") as data:
        x, p = data["x"], data["p"]
    for player in (0, 1):
        for s in range(task.steps + 1):
            assert flight_tracker(task, x, p, player, s) == pytest.approx(
                direct_flight(task, x, p, player, s), rel=0, abs=2e-13
            )
    result = flight()
    assert result["best_primal_shared"] == result["best_simultaneous_shared"] == 27
    assert result["largest_disclosure_move"] == [28] * 5
    assert max(result["encoded_primal"]) - min(result["primal_by_shared"]) < 1e-5
    assert max(result["learned_simultaneous"]) - min(result["cost_by_shared"]) < 1.3e-5


def test_landing_step_sweep():
    from experiments.landing_study import grid

    runs = list(grid())
    assert len(runs) == 18
    assert {r["budget"] for r in runs} == {"2000", "20s"}
    timed = [r for r in runs if r["method"] == "joint" and r["budget"] == "20s"]
    assert {r["command_lr"] for r in timed} == {0.003, 0.01, 0.03, 0.1, 0.3, 0.5, 1, 3}
    a = min(timed, key=lambda r: r["mean_primal"])
    assert a["command_lr"] == 1
    assert a["mean_primal"] == pytest.approx(0.177523134, abs=1e-8)
    assert a["mean_gap"] == pytest.approx(0.246018671, abs=1e-8)


def test_two_arm_complete_information_openings_are_distinct():
    """Roll the entire state Riccati recursion back to the physical first command."""
    task = make_task("manipulation")
    A = task.A
    B = np.column_stack([task.B1, task.B2])
    with np.load(DATA / "joint/manipulation-p1.npz") as data:
        x = data["x"]
    yaw = []
    for i in (0, 1):
        P, q = task.Q[i], task.q[i]
        stage = task.dt * np.block(
            [
                [task.R[i], np.zeros_like(task.R[i])],
                [np.zeros_like(task.S[i]), -task.S[i]],
            ]
        )
        for _ in range(task.steps):
            H = stage + B.T @ P @ B
            assert np.linalg.eigvalsh(H[:4, :4]).min() > 0
            assert np.linalg.eigvalsh(H[4:, 4:]).max() < 0
            D, e = B.T @ P @ A, B.T @ q
            gain, offset = -np.linalg.solve(H, D), -np.linalg.solve(H, e)
            P, q = A.T @ P @ A + D.T @ gain, A.T @ q + D.T @ offset
        yaw.append((gain @ x + offset)[3])
    np.testing.assert_allclose(yaw, [-4 / 17, 4 / 17], rtol=0, atol=1e-13)
