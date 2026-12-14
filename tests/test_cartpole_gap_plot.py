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


def test_paper_gap_rows(monkeypatch, tmp_path):
    from matplotlib.figure import Figure

    from tools.plot_p1_gaps import main_rows

    data = json.loads((ROOT / "p1/traces.json").read_text())
    cart = cartpole_series(*archived())
    expected = {
        "landing_gap": ("landing",),
        "simulator_gaps": ("navigation", "cartpole", "flight-bullet", "manipulation"),
    }

    def inspect(fig, path, **kwargs):
        for ax, game in zip(fig.axes, expected.pop(path.stem), strict=True):
            record = cart if game == "cartpole" else data[game]
            costs = np.asarray(record["br_p2"])
            line = ax.lines[0]
            np.testing.assert_array_equal(line.get_xdata(), record["update"])
            np.testing.assert_allclose(
                line.get_ydata(),
                (costs - record["value_lower"]).mean(axis=0),
                rtol=1e-12,
            )
            assert ax.get_yscale() == "log"
            assert ax.get_ylim()[0] <= (costs - record["value_lower"]).min()
            assert ax.get_ylim()[1] >= (costs - record["value_lower"]).max()

    monkeypatch.setattr(Figure, "savefig", inspect)
    main_rows(data, cart, tmp_path)
    assert not expected


def test_hexner_figure_reports_hexner_only(monkeypatch, tmp_path):
    from matplotlib.figure import Figure

    from tools.plot_hexner import plot

    trace = json.loads((ROOT / "p1/traces.json").read_text())["hexner"]

    def inspect(fig, path, **kwargs):
        assert len(fig.axes) == 4
        assert not any("landing" in label.get_text().lower() for label in fig.texts)
        line = fig.axes[3].lines[0]
        np.testing.assert_array_equal(line.get_xdata(), trace["update"])
        np.testing.assert_allclose(
            line.get_ydata(),
            (np.asarray(trace["br_p2"]) - trace["value_lower"]).mean(0),
        )

    monkeypatch.setattr(Figure, "savefig", inspect)
    plot(ROOT / "hexner/raw_arrays.npz", tmp_path / "hexner_results.pdf", gap=trace)
