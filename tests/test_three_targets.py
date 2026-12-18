"""Check two exact saddle certificates and all twenty three-target runs."""

import csv
import json

import numpy as np

from experiments.three_targets.certificate import certify, here
from experiments.three_targets.report import summarize


def test_three_target_certificates():
    refs = json.loads((here / "references.json").read_text())
    assert [(r["lag"], r["first_move_zero_based"]) for r in refs] == [(0, 5), (1, 5)]
    exact = [certify(item) for item in refs]
    assert exact == json.loads((here / "exact.json").read_text())
    assert [x["value"] for x in exact] == ["-1980/5989", "-2880/6413"]


def test_three_target_cohort():
    with (here / "scores.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    result, _, _, _, times = summarize(rows)
    assert result == json.loads((here / "summary.json").read_text())
    assert np.count_nonzero(times == 0.5) == np.count_nonzero(times == 0.4) == 10
    assert result["gradient_error"] < 1e-8
    assert result["root_difference"] < 1e-10
    assert result["max_encoder_effect"] < 2e-7
