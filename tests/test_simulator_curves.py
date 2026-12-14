import json

import numpy as np
import pytest

from experiments.fit_security import problem
from experiments.native_deviations import joint_paths
from experiments.simulator_curves import NAMES, ROOT, splits
from oslqg_bench.lq.causal import newton_policy
from oslqg_bench.lq.security import SequenceGame
from tools.plot_simulator_curves import validate


def test_simultaneous_clipped_histories():
    # Two proposed plans differ on move one, but the actuator masks it.
    z = np.array([[[2.0], [1.0], [0.0]], [[3.0], [0.0], [0.0]]])
    proposed = np.array([[[-1.0], [-1.0], [-1.0]], [[1.0], [1.0], [1.0]]])
    u, v = joint_paths(z, np.zeros((3, 3)), np.array([0.25, 0.75]), proposal=proposed)
    np.testing.assert_array_equal(u[:, 0], 1.0)
    np.testing.assert_array_equal(v[:, :, 0], [[0.5, 0.5, -1.0], [0.5, 0.5, 1.0]])


def test_controls_and_last_newton_callback():
    g, x, p = problem("coupled")
    seq = SequenceGame.condense(g, x)
    snapshots = []
    last = newton_policy(seq, p, callback=snapshots.append)
    assert len(snapshots) > 1
    np.testing.assert_array_equal(last.gain, snapshots[-1].gain)
    np.testing.assert_array_equal(last.offset, snapshots[-1].offset)
    plans = seq.shared_prefix(p, 1)
    B, V = seq.worst_cost(p, plans, controls=True)
    np.testing.assert_array_equal(V[0, :2], V[1, :2])
    y = np.c_[plans[:, :, 0], V[:, :, 0], np.ones(2)]
    np.testing.assert_allclose(B, p @ np.einsum("bi,bij,bj->b", y, seq.matrix, y) / 2)


@pytest.mark.parametrize(
    ("game", "first"), [("navigation", 22), ("flight-bullet", 18), ("manipulation", 0)]
)
def test_projected_disclosure(game, first):
    moves = list(splits(game))
    assert moves[0] == 0 and moves[-1] == first


@pytest.mark.parametrize("game", NAMES)
def test_full_game_curves(game):
    data = json.loads((ROOT / f"{game}.json").read_text())
    g, _, p = problem(game)
    assert data["horizon"] == g.cfg.K
    np.testing.assert_array_equal(data["prior"], p)
    validate(data)
    assert abs(data["rows"][-1]["exploitability"]) < 1e-9
    assert data["native"][-1]["iteration"] == len(data["rows"]) - 1


@pytest.mark.parametrize("game", ["flight-bullet", "flight-landing"])
def test_terminal_deviation_both_payoffs(game):
    result = json.loads((ROOT / f"{game}.json").read_text())
    for row in result["native"]:
        # The previous probes are still available and must never beat the new bound.
        assert row["lower_bound"] >= row["search"][13]
    last = result["native"][-1]
    descent = last["descent"][-1]
    assert descent["speed"] == 1 and descent["mode"] == "horizontal"
    assert set(descent["p2_lengths"]) == {9}
    assert descent["p2_cost"] == last["p2_cost"]
    assert descent["p2_cost"] > last["pair"] + 0.5
