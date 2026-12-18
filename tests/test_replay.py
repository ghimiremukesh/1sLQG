"""The replay must catch stale scores even when all gap identities still hold."""

import pytest

from experiments.replay import compare_rows


def test_detect_changed_pair_cost_preserving_nashconv():
    row = {
        "step": 0,
        "seed": 0,
        "J": 1.0,
        "B": 3.0,
        "L_found": 0.0,
        "p1_found": 1.0,
        "p2": 2.0,
    }
    changed = dict(row, J=1.5, p1_found=1.5, p2=1.5)
    with pytest.raises(ValueError, match="J"):
        compare_rows([changed], [row], "example")


def test_checkpoint_matching():
    a = {"step": 0, "seed": 1, "J": 0.0}
    b = {"step": 25, "seed": 1, "J": 0.25}
    compare_rows([a, b], [b, a], "example")
    for bad in ([a], [a, a], [a, dict(b, seed=2)], [a, dict(b, J=float("nan"))]):
        with pytest.raises(ValueError):
            compare_rows(bad, [a, b], "example")


def test_table_includes_initial_and_paired_bounds(tmp_path):
    import json

    from experiments.cams_report import summaries, tables
    from experiments.replay import DATA

    root = DATA / "cams-lq"
    scores = summaries(json.loads((root / "traces.json").read_text()))
    # A partial report without joint costs must not claim full enumeration.
    dual, own = (json.loads((root / file).read_text()) for file in ("dual.json", "riccati.json"))
    tables(scores, tmp_path, dual, own)
    assert "sum every joint path" not in (tmp_path / "README.md").read_text()
    (tmp_path / "joint-costs.json").write_bytes((root / "joint-costs.json").read_bytes())
    tables(scores, tmp_path, dual, own)
    for filename in ("README.md", "rows.tex"):
        assert (tmp_path / filename).read_text() == (root / filename).read_text()
    for name in ("flight-bullet", "manipulation"):
        tree = scores[f"{name}-tree"]
        sampled = scores[f"{name}-sample"]
        assert tree["direction"] == "upper" and sampled["direction"] == "lower"
        assert tree["median"] < tree["init"] < sampled["median"]


def test_paired_bounds_use_actual_p2():
    import json

    import numpy as np

    from experiments.cams_riccati import BASE, landing_floor, landing_witness, network

    pairs = json.loads((BASE / "riccati.json").read_text())
    traces = json.loads((BASE / "traces.json").read_text())
    for tag, runs in pairs.items():
        assert len(runs) == 5
        for seed, run in enumerate(runs):
            last = traces[tag][seed]["rows"][-1]
            assert run["primal_sha256"] == last["checkpoint_sha256"]
            assert run["rows"][0]["primal_step"] == 0
            assert run["rows"][-1]["B"] == pytest.approx(last["B"], abs=1e-11)
            for r in run["rows"]:
                assert r["pair_lower"] <= r["pair_upper"] + 1e-11
                for side in ("lower", "upper"):
                    assert r["p1_" + side] + r["p2"] == pytest.approx(
                        2 * r["pair_" + side], abs=1e-10
                    )
            if tag != "landing-tree":
                assert run["solver"] == "binary"
                assert all(r["L_lower"] == r["L_upper"] for r in run["rows"])
                continue
            a, w, doc, digest = network(BASE / "riccati" / str(seed))
            assert digest == run["dual_sha256"]
            assert doc["seed"] == seed
            # The zero output layer makes the relaxation exact at initialization.
            np.testing.assert_allclose(
                landing_floor(a, w[0]), landing_witness(a, w[0], 0), atol=1e-10, rtol=0
            )
            for k, r in enumerate(run["rows"][1:]):
                assert r["L_lower"] == pytest.approx(landing_floor(a, w[k]), abs=1e-10)
                assert r["L_upper"] == pytest.approx(
                    min(r["J"], landing_witness(a, w[k], k)), abs=1e-10
                )
            assert run["rows"][-1]["pair_lower"] > last["upper"] / 2
