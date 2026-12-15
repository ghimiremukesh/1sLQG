"""Integration checks for assets that are easy to omit from an anonymous archive."""

import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import pytest

from tools.restore_assets import restore

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/simultaneous"


@pytest.mark.parametrize("name", ["cartpole", "landing", "flight-landing"])
def test_neural_audit_inputs(name):
    with np.load(DATA / "security" / f"{name}.npz") as ref:
        types, plans = ref["types"], ref["plans"]
        assert set(types) == {0, 1}
        assert len(plans) == len(types)
        assert (types == 0).sum() == (types == 1).sum()
        assert np.isfinite(plans).all()


def test_mirror_reassembly(tmp_path):
    (tmp_path / "docs").mkdir()
    shutil.copy(ROOT / "docs/assets-parts.json", tmp_path / "docs")
    (tmp_path / "docs/parts").symlink_to(ROOT / "docs/parts", target_is_directory=True)
    restore(root=tmp_path)
    for item in json.loads((tmp_path / "docs/assets-parts.json").read_text()):
        data = (tmp_path / item["path"]).read_bytes()
        assert hashlib.sha256(data).hexdigest() == item["sha256"]
    # Never overwrite a locally modified checkpoint.
    target = tmp_path / "oslqg_bench/lq/runs/hexner_mod_amortized_long/latest.pt"
    target.write_bytes(b"local")
    with pytest.raises(ValueError):
        restore("homing", tmp_path)
    assert target.read_bytes() == b"local"


def test_timed_final_pairs():
    root = DATA / "cams-lq"
    records = json.loads((root / "traces.json").read_text())
    pairs = json.loads((root / "pairs.json").read_text())
    assert set(records) == set(pairs) and len(records) == 10
    for tag, runs in records.items():
        assert len(runs) == 5
        for run, result in zip(runs, pairs[tag], strict=True):
            end = run["rows"][-1]
            assert (result["seed"], result["step"]) == (run["seed"], end["step"])
            file = root / "endpoints" / f"{tag}-{run['seed']}.npz"
            assert (
                hashlib.sha256(file.read_bytes()).hexdigest()
                == end["checkpoint_sha256"]
            )
            if tag.endswith("-tree"):
                assert result["common_p2"] == end["upper"] / 2
            else:
                assert result["minimum_separation"] > 0
                assert result["pair_lower"] == pytest.approx(
                    max(
                        0, end["lower"] / 2, (result["B_lower"] - result["L_found"]) / 2
                    )
                )
                if "pair" in end:
                    assert result["pair"] == pytest.approx(end["pair"])
                    assert result["p1_lower"] >= -1e-10
                    assert result["p2_lower"] >= -1e-10
