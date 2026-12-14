"""Check the shared CartPole marker and the paired disturbance budgets."""

import csv
import json

import pytest

from experiments.simulator_comparison import ROOT, cartpole, check_training

DATA = ROOT / "cartpole-control"


@pytest.mark.parametrize("tag", ["test", "triple"])
def test_four_models_share_inputs_and_two_markers_agree(tag):
    protocol = json.loads((DATA / f"{tag}.json").read_text())["protocol"]
    check_training(DATA / "training.csv")
    results = cartpole(DATA / f"{tag}.csv", protocol)
    assert results["original"].shape == (5, 64)


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ({"cost": "1", "cost_0": "1"}, "separately"),
        ({"steps_1": "41"}, "budget"),
        ({"x0": "1.1"}, "Unpaired"),
        ({"peak_u": "1.01"}, "Invalid"),
    ],
)
def test_reject_unmatched_comparison(tmp_path, change, error):
    with (DATA / "test.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    row = next(r for r in rows if r["arm"] == "original" and r["kind"] == "net")
    row.update(change)
    path = tmp_path / "changed.csv"
    with path.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match=error):
        cartpole(path, json.loads((DATA / "test.json").read_text())["protocol"])
