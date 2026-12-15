"""The replay must catch stale scores even when all gap identities still hold."""

import pytest

from experiments.replay import compare_rows


def test_detect_changed_pair_cost_preserving_nashconv():
    row = dict(step=0, seed=0, J=1.0, B=3.0, L_found=0.0, p1_found=1.0, p2=2.0)
    changed = dict(row, J=1.5, p1_found=1.5, p2=1.5)
    with pytest.raises(ValueError, match="J"):
        compare_rows([changed], [row], "example")


def test_checkpoint_matching():
    a = dict(step=0, seed=1, J=0.0)
    b = dict(step=25, seed=1, J=0.25)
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
    tables(scores, tmp_path, json.loads((root / "pairs.json").read_text()))
    for filename in ("README.md", "rows.tex"):
        assert (tmp_path / filename).read_text() == (root / filename).read_text()
    for name in ("flight-bullet", "manipulation"):
        tree = scores[f"{name}-tree"]
        sampled = scores[f"{name}-sample"]
        assert tree["direction"] == "upper" and sampled["direction"] == "lower"
        assert tree["median"] < tree["init"] < sampled["median"]
