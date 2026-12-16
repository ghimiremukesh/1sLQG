"""Coverage, replay integrity and simultaneous timing for the angle stress panel."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from experiments.cartpole_angle import ARMS, BUDGET, DELTA, summarize
from experiments.cartpole_records import write
from experiments.cartpole_transfer import attack, baseline

DATA = Path(__file__).resolve().parents[1] / "results/simultaneous/cartpole-control"


def test_complete_archive():
    result = summarize(DATA / "angle.csv")
    expected = json.loads((DATA / "angle.json").read_text())
    for kind, n in (("immediate", 64), ("net", 320)):
        assert result[kind]["pairs"] == n
        for key, value in result[kind].items():
            assert value == pytest.approx(expected[kind][key], abs=1e-12, rel=0)
    for key in ("protocol", "checks", "active_cases"):
        assert result[key] == expected[key]
    assert result["checks"]["attacks"] == 1536
    assert json.loads((DATA / "angle-screen.json").read_text())["angle_x6"] == []


def test_reject_unpaired_or_unverified_records(tmp_path):
    with (DATA / "angle.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    path = tmp_path / "data.csv"
    for bad in [rows[:-1], rows + [rows[0]]]:
        write(path, bad)
        with pytest.raises(ValueError, match="Incomplete|duplicate"):
            summarize(path)
    for key, invalid in (
        ("x2", 0.9),
        ("p0", 1.0),
        ("steps_1", 41),
        ("edges", 99),
        ("cost_error", 1e-5),
        ("cost_0", 100),
        ("peak_v", 1.1),
    ):
        row = rows[0].copy()
        row[key] = invalid
        write(path, [row, *rows[1:]])
        with pytest.raises(ValueError):
            summarize(path)


@pytest.mark.parametrize("arm", ARMS)
def test_saturated_disclosure_replay(arm):
    pytest.importorskip("casadi")
    with (DATA / "angle.csv").open() as stream:
        row = next(
            r
            for r in csv.DictReader(stream)
            if r["arm"] == arm and r["kind"] == "immediate" and r["case"] == "33"
        )
    x = np.array([float(row[f"x{i}"]) for i in range(4)])
    p = float(row["p0"])
    tree = baseline(arm, "immediate")
    metrics, result = attack(x, tree, np.diag([p, 1 - p]), 33, DELTA, BUDGET)
    assert metrics["cost"] == pytest.approx(float(row["cost"]), rel=0, abs=1e-11)
    assert metrics["active"] > 0
    assert result.commands.shape == (1 + 2 * 49, 1)
    assert np.isfinite(result.score.actions).sum() == 100
    a, b = (result.score.actions[tree.index[h]] for h in tree.children[()])
    assert max(abs(a), abs(b)) == pytest.approx(1.0)
    assert abs(a - b) > DELTA
