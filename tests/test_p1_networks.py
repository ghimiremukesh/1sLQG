"""Replay archived networks without access to training folders."""

import json

import numpy as np
import pytest

from experiments.p1_networks import ARCHIVE, final_report


@pytest.mark.parametrize("name", ["landing", "hexner"])
def test_packed_homing_model_on_paired_test_inputs(name):
    saved = json.loads(
        (ARCHIVE.parents[1] / "p1" / (name + "-network.json")).read_text()
    )
    actual = final_report(name)
    for field in ["checkpoint", "keys", "game"]:
        assert actual[field] == saved[field]
    for key in ["rest", "velocity"]:
        data = actual[key]
        rows = np.asarray(data["rows"])
        assert rows.shape == (64, 4)
        np.testing.assert_allclose(rows, saved[key]["rows"], atol=1e-9, rtol=0)
        np.testing.assert_allclose(rows.mean(0), saved[key]["mean"], atol=1e-9, rtol=0)
        assert rows[:, 3].max() == pytest.approx(saved[key]["max_upper"], abs=1e-9)
        assert np.all(rows[:, 2] <= rows[:, 3] + 1e-12)
        if name == "hexner":
            np.testing.assert_array_equal(rows[:, 2], rows[:, 3])
        else:
            assert np.all(rows[:, 2] > 0)
