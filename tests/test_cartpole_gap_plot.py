"""Use the simultaneous upper response endpoint in the P1 gap figure."""

import json
from pathlib import Path

import numpy as np
import pytest

from tools.plot_p1_gaps import cartpole_series

ROOT = Path(__file__).resolve().parents[1] / "results/simultaneous"


def archived():
    return (
        json.loads((ROOT / "p1/private-native.json").read_text())["cartpole"],
        json.loads((ROOT / "security/cartpole.json").read_text()),
    )


def test_direct_cartpole_bounds():
    records, ref = archived()
    data = cartpole_series(records, ref)
    gap = data["br_p2"] - data["value_lower"]
    assert gap.shape == (5, 17)
    assert 100 * gap[:, -1].mean() / gap[:, 0].mean() == pytest.approx(
        0.137358024, abs=1e-8
    )
    records[0]["rows"][0][4] += 1e-6
    updated = cartpole_series(records, ref)
    assert updated["br_p2"][0, 0] == records[0]["rows"][0][4]
    np.testing.assert_array_equal(
        updated["update"], [row[0] for row in records[0]["rows"]]
    )


@pytest.mark.parametrize(
    "corrupt", ["horizon", "seed", "step", "reference", "interval"]
)
def test_mismatched_records(corrupt):
    records, ref = archived()
    if corrupt == "horizon":
        ref["steps"] = 4
    if corrupt == "seed":
        records[0]["seed"] = 1
    if corrupt == "step":
        records[1]["rows"][3][0] += 1
    if corrupt == "reference":
        records[0]["lower"] -= 0.01
    if corrupt == "interval":
        records[0]["rows"][0][3] += 0.1
    with pytest.raises(ValueError):
        cartpole_series(records, ref)
