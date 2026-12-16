"""Compute initial dual coordinates from frozen primal type-conditional costs."""

import json
import sys
from pathlib import Path

import torch

from experiments.cams_score import network, read, stage, terminal


@torch.no_grad()
def initial(g, w, scale, seed, count=8192):
    K = int(g["K"])
    samples = K > 10
    n = count * 2 if samples else 1
    rng = torch.Generator().manual_seed(28000 + seed)
    x = g["x"].expand(n, -1)
    p = g["p"].expand(n, -1)
    cond = torch.ones_like(p)
    cost = x.new_zeros(n)
    if samples:
        types = torch.arange(2).repeat_interleave(count)
        ids = torch.arange(n)
    previous = None
    for k in range(K):
        mu, law = network(w, x, p, k, scale, "a", previous=previous)
        v = network(w, x, p, k, scale, "b")
        if samples:
            a = (
                torch.rand(n, generator=rng, dtype=x.dtype) >= law[ids, types, 0]
            ).long()
            u = mu[ids, a]
            previous = v
            prob = p * law[ids, :, a]
        else:
            u = mu.flatten(0, 1)
            v = v.repeat_interleave(2, 0)
            x = x.repeat_interleave(2, 0)
            cost = cost.repeat_interleave(2)
            cond = (cond[:, :, None] * law).transpose(1, 2).reshape(-1, 2)
            prob = (p[:, :, None] * law).transpose(1, 2).reshape(-1, 2)
        p = prob / prob.sum(1, True).clamp_min(1e-8)
        x = x @ g["A"].T + u @ g["B1"].T + v @ g["B2"].T
        cost = cost + stage(g, u, v)
    values = cost[:, None] + terminal(g, x)
    if samples:
        return values[ids, types].reshape(2, -1).mean(1)
    torch.testing.assert_close(cond.sum(0), torch.ones_like(g["p"]))
    return (values * cond).sum(0)


if __name__ == "__main__":
    torch.set_num_threads(1)
    src, dst = map(Path, sys.argv[1:])
    for folder in sorted((src / "official").iterdir()):
        if "-tree-" in folder.name:
            continue
        run = json.loads((folder / "score.json").read_text())
        g = read(src / "games" / (run["game"] + ".npz"))
        rows = [run["rows"][0], run["rows"][-1]]
        init = []
        for row in rows:
            w = read(folder / f"{row['step']}.npz")
            phat = initial(g, w, run["scale"], run["seed"])
            if int(g["K"]) == 10:
                assert abs(float(g["p"] @ phat) - row["pair"]) < 1e-8
            init.append(phat.tolist())
        out = dst / folder.name
        out.mkdir(parents=True, exist_ok=True)
        (out / "start.json").write_text(json.dumps(init))
        print(folder.name, init[-1], flush=True)
