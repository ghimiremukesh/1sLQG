"""Audit the actual two networks, restricting P1 deviations to avoid undefined posteriors."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

import torch

from .cams_inputs import ROOT, export
from .cams_score import network, read, stage, terminal


@torch.no_grad()
def response(g, weights, scale, seed, samples=8192):
    """Follow a public label prefix, then optimize the final command for each type."""
    steps = int(g["K"])
    exact = steps == 10
    count = 1 if exact else samples
    x = g["x"].expand(count, -1)
    p = g["p"].expand(count, -1)
    mass = p.clone()
    costs = x.new_zeros(count)
    rng = torch.Generator().manual_seed(seed + 420000)
    separation = float("inf")
    for k in range(steps):
        u, law = network(weights, x, p, k, scale, "a")
        v = network(weights, x, p, k, scale, "b")
        base = x @ g["A"].T + v @ g["B2"].T
        if k == steps - 1:
            # The frozen P2 move is predictable from the prefix in simultaneous play.
            values = []
            for i in range(2):
                b, q = g["B1"], g["Q"][i]
                H = g["tau"] * g["R"][i] + b.T @ q @ b
                torch.linalg.cholesky(H)
                h = (base @ q + g["q"][i]) @ b
                last = torch.linalg.solve(H, -h.T).T
                y = base + last @ b.T
                values.append(costs + stage(g, last, v) + terminal(g, y)[:, i])
                torch.testing.assert_close(last @ H.T + h, torch.zeros_like(h))
            best, ids = torch.stack(values).min(dim=1)
            L_found = g["p"] @ best
            break
        distance = (u[:, 0] - u[:, 1]).norm(dim=1)
        separation = min(separation, distance.min().item())
        if separation <= 0:
            raise ValueError("An observed action does not determine its label")
        prob = p[:, :, None] * law
        if exact:
            mass = (mass[:, :, None] * law).transpose(1, 2).reshape(-1, 2)
            # Use the same numerical floor as the deployed ten-step evaluator.
            z = prob.transpose(1, 2).reshape(-1, 2)
            p = z / z.sum(1, keepdim=True).clamp_min(1e-8)
            a = u.flatten(0, 1)
            costs = costs.repeat_interleave(2) + stage(g, a, v.repeat_interleave(2, 0))
            x = base.repeat_interleave(2, 0) + a @ g["B1"].T
        else:
            ids = torch.arange(samples)
            pick = (
                torch.rand(samples, generator=rng, dtype=x.dtype)
                >= prob[:, :, 0].sum(1)
            ).long()
            a = u[ids, pick]
            z = prob[ids, :, pick]
            p = z / z.sum(1, keepdim=True)
            costs = costs + stage(g, a, v)
            x = base + a @ g["B1"].T
    if exact:
        # Integrate the last draw under the original policy to recover the pair cost.
        torch.testing.assert_close(mass.sum(0), g["p"])
        pair = 0.0
        for label in range(2):
            a = u[:, label]
            outcomes = (costs + stage(g, a, v))[:, None] + terminal(
                g, base + a @ g["B1"].T
            )
            pair += (mass * law[:, :, label] * outcomes).sum().item()
        if L_found > pair + 1e-9:
            raise ArithmeticError("Deviation did not improve on the pair")
    else:
        pair = None
    return dict(
        L_found=L_found.item(),
        pair=pair,
        minimum_separation=separation,
        prefix_count=len(costs),
        selected=ids.tolist(),
        type_costs=best.tolist(),
    )


def evaluate(work, checkpoints, rescore=False):
    from .cams_score import score

    export(work / "games")
    traces = json.loads((ROOT / "cams-lq/traces.json").read_text())
    report = {}
    for tag, trials in traces.items():
        rows = []
        for d in trials:
            key = f"{tag}-{d['seed']}"
            end = d["rows"][-1]
            file = checkpoints / f"{key}.npz"
            if (
                hashlib.sha256(file.read_bytes()).hexdigest()
                != end["checkpoint_sha256"]
            ):
                raise ValueError(f"Checkpoint hash mismatch for {key}")
            g = read(work / "games" / f"{d['game']}.npz")
            if rescore:
                folder = work / key
                folder.mkdir(exist_ok=True)
                (folder / f"{end['step']}.npz").write_bytes(file.read_bytes())
                inputs = {
                    k: d[k] for k in ("game", "seed", "scale", "samples") if k in d
                }
                inputs["rows"] = [dict(step=end["step"])]
                (folder / "train.json").write_text(json.dumps(inputs))
                score(folder, work / "games")
                fresh = json.loads((folder / "score.json").read_text())["rows"][0]
                if abs(fresh["lower"] - end["lower"]) > 1e-7 * (1 + abs(end["lower"])):
                    raise ValueError(f"Response mismatch for {key}")
            tree = tag.endswith("-tree")
            r = dict(
                seed=d["seed"],
                step=end["step"],
                common_p2=(end["upper"] if tree else end["lower"]) / 2,
            )
            if not tree:
                r.update(response(g, read(file), d["scale"], d["seed"]))
                if r["pair"] is not None:
                    if abs(r["pair"] - end["pair"]) > 1e-8:
                        raise ValueError(f"Pair replay mismatch for {key}")
                    r.update(
                        p1_lower=r["pair"] - r["L_found"], p2_lower=end["B"] - r["pair"]
                    )
                # L <= min(L_found,V_hi) for any admissible completion of P2.
                r["B_lower"] = end["lower"] + g["hi"].item()
                r["pair_lower"] = max(
                    0.0, r["common_p2"], (r["B_lower"] - r["L_found"]) / 2
                )
            rows.append(r)
        report[tag] = rows
        print(
            tag,
            median(r["common_p2"] for r in rows),
            median(r["pair_lower"] for r in rows) if not tree else "",
            flush=True,
        )
    (work / "pairs.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--checkpoints", type=Path, default=ROOT / "cams-lq/endpoints")
    parser.add_argument("--rescore", action="store_true")
    args = parser.parse_args()
    evaluate(args.work, args.checkpoints, args.rescore)
