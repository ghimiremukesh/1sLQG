"""One genuine optimizer update on the original training pair in the fixed bank."""

import json
import shutil
from pathlib import Path

import numpy as np
import torch

from oslqg_bench.lq.tree_ilqr import Tree

from .lift_full_probe import load
from .lift_sequence import generate
from .lift_sequence_grad import cached_game, layer
from .lift_sequence_verify import check
from .lift_train import BinarySignals, LiftSignals, batch


def run(folder):
    base = Path("runs/phase2/lift")
    x, p = batch(base / "resets", 0)
    s = BinarySignals(32, 2, 0.03)
    model = LiftSignals(len(s.histories)).double()
    ckpt = torch.load(
        base / "fit/lq/step-2-0.pt", map_location="cpu", weights_only=True
    )
    assert ckpt["step"] == 0 and ckpt["paths"] == s.paths and ckpt["seed"] == 2
    model.load_state_dict(ckpt["model"])
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    opt.load_state_dict(ckpt["optimizer"])
    task, t, *_ = load()
    out = folder / "paired"
    out.mkdir(exist_ok=True)

    def solve(k):
        rows = []
        losses = []
        logits = model(x, p)
        for j, d in enumerate((folder, folder / "second")):
            sid = 940001 + j
            m = s.masses(logits[j], p[j])
            tree = Tree(t.idx, m.detach().numpy(), 4)
            work = out / str(sid)
            work.mkdir(exist_ok=True)
            cache = work / "seq-cost.npz"
            if not cache.exists():
                shutil.copyfile(d / "seq-cost.npz", cache)
            with np.load(cache) as data:
                raw, controls = data["raw"], data["controls"]
                assert int(data["sid"]) == sid
                np.testing.assert_array_equal(data["idx"], tree.idx)
            try:
                loss, gaps, u, v = layer(cached_game(raw, tree), raw, m)
            except ArithmeticError:
                raw, _, _ = generate(work, task, tree, controls, sid)
                loss, gaps, u, v = layer(cached_game(raw, tree), raw, m)
            value, independent = check(tree, raw, u, v)
            np.testing.assert_allclose(loss.item(), value, atol=1e-11, rtol=0)
            assert max(map(abs, independent)) < 1e-9
            rows.append({"sid": sid, "value": value, "lp": gaps, "dp": independent})
            np.savez_compressed(work / f"step-{k}.npz", m=m.detach().numpy(), x=u, y=v)
            losses.append(loss)
        total = torch.stack(losses).mean()
        return total, {"step": k, "value": total.item(), "cases": rows}

    loss, before = solve(0)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), 1.0, error_if_nonfinite=True
    )
    opt.step()
    _, after = solve(1)
    record = {
        "initial": before,
        "updated": after,
        "gradient_norm": norm.item(),
        "scope": "finite continuation game on first training pair",
    }
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "seed": 2,
            "step": 1,
            "paths": s.paths,
            "record": record,
        },
        out / "step-2-1.pt",
    )
    (out / "record.json").write_text(
        json.dumps(record, indent=2, allow_nan=False) + "\n"
    )
    print(record)


if __name__ == "__main__":
    torch.set_num_threads(1)
    run(Path("runs/ilqr"))
