"""Analyze learned navigation policies without any search over revelation times."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from oslqg_bench.engines import make_engine
from oslqg_bench.experiment import checkpoint_id, restore, save_json
from oslqg_bench.report import interval, paired, score
from oslqg_bench.rollout import rollout, scenario
from oslqg_bench.tasks import make_task


def checkpoint(root, out, tag, seed):
    if tag == "orig":
        return root / f"seed-{seed}/policies/riccati.pt"
    return out / f"{tag}-{seed}.pt"


def separation(alpha):
    """Total variation between the types' distributions over two commands."""
    return abs(float(alpha[0, 0]) - float(alpha[1, 0]))


@torch.no_grad()
def planning(model, engine, index):
    reset, prior, kind, *_ = scenario(index)
    state = engine.reset(reset, kind)
    cost, tree = model.objective(state, prior, 4, want_plan=True)
    _, shorter = model.objective(state, prior, 3, want_plan=True)
    # Integrate over the type and both branches, not the single sampled path.
    mass = prior[None, :]
    accuracy = []
    for level in tree.alpha[:2].numpy():
        mass = (mass[:, :, None] * level[: len(mass)]).transpose(0, 2, 1).reshape(-1, 2)
        accuracy.append(float(mass.max(axis=1).sum()))
    return [
        float(cost),
        separation(tree.alpha[0, 0]),
        separation(shorter.alpha[0, 0]),
        *accuracy,
    ]


def gradient_probe(model, engine):
    """Root derivative for two prescribed continuation strengths in Appendix I."""
    reset, prior, kind, *_ = scenario(900001)
    x = model.game.A.new_tensor(engine.reset(reset, kind))
    p = x.new_tensor(prior)
    direction = torch.eye(2, dtype=x.dtype) - 0.5
    result = {}
    for s in (0.0, 0.99):
        r = x.new_tensor(0.5, requires_grad=True)
        alpha = x.new_full((4, model.index.max_nodes_per_depth, 2, 2), 0.5)
        alpha[0, 0] = 0.5 + r * direction
        alpha[1] = 0.5 + s * direction
        value = model._inner(alpha, model.index, x, p, False)
        result[str(s)] = torch.autograd.grad(value, r)[0].item()
    return result


def replay(args, engine, seed):
    """Independently replay each paired test case to recover all posterior paths."""
    root, out = args.original, args.out
    opponents = {o: o for o in ("passive", "random", "myopic")}
    ids = opponents.copy()
    for tag in ("ppo", "recurrent"):
        path = root / f"pool-1729/{tag}.pt"
        opponents[tag + "-1729"] = restore(path, "cpu")[1].eval().p2
        ids[tag + "-1729"] = checkpoint_id(path)
    path = checkpoint(root, out, "both", seed)
    model = restore(path, "cpu")[1].eval()
    doc = json.loads((out / f"1200000/both-{seed}.json").read_text())
    assert doc["opponents"] == ids and doc["checkpoint"] == checkpoint_id(path)
    records = []
    for row in doc["episodes"]:
        obs, _ = rollout(
            model.task,
            engine,
            model,
            opponents[row["opponent"]],
            row["scenario"],
            25,
            trace=True,
        )
        np.testing.assert_allclose(obs["cost"], row["cost"], rtol=0, atol=1e-8)
        belief = np.asarray(obs["trace"]["belief"])
        hits = np.flatnonzero(belief[:, row["type"]] > 0.99)
        # A late crossing could still hide a substantial earlier signal.
        before = float(np.max(np.abs(belief[:23, 0] - belief[0, 0])))
        records.append(
            [row["scenario"], row["opponent"], int(hits[0]) if len(hits) else 0, before]
        )
    save_json(out / f"posterior-{seed}.json", records)


def summarize(args, engine):
    out = args.out
    labels = ("orig", "aligned", "backwards", "both")
    data = {name: [] for name in labels}
    costs = {900000: [], 1200000: []}
    counts = Counter()
    drift = []
    for seed in range(5):
        for tag in labels:
            path = checkpoint(args.original, out, tag, seed)
            ck, model = restore(path, "cpu")
            assert ck["config"]["seed"] == seed and len(ck["updates"]) == 300
            if tag == "orig":
                original = ck["config"]
            else:
                assert all(ck["config"][k] == v for k, v in original.items())
            assert model.align_horizon == (tag in ("aligned", "both"))
            assert ck["config"].get("backward_stage_updates", 0) == (
                60 if tag in ("backwards", "both") else 0
            )
            data[tag].append(
                np.mean(
                    [planning(model, engine, i) for i in range(900000, 900030)], axis=0
                ).tolist()
            )
        for start, rows in costs.items():
            docs = []
            for tag in ("orig", "both"):
                d = json.loads((out / f"{start}/{tag}-{seed}.json").read_text())
                assert d["checkpoint"] == checkpoint_id(
                    checkpoint(args.original, out, tag, seed)
                )
                assert (
                    d["mode"] == "learned"
                    and d["online"] == 0
                    and d["timing"] == "simultaneous"
                )
                assert (
                    d["steps"] == 25
                    and d["start"] == start
                    and d["actuator_noise"] == 0
                )
                assert len(d["episodes"]) == (150 if start == 900000 else 500)
                docs.append(d)
            assert docs[0]["opponents"] == docs[1]["opponents"]
            paired(*[d["episodes"] for d in docs])
            if start == 1200000:
                test = docs[1]["episodes"]
            rows.append([score(d["episodes"])["worst_cost"] for d in docs])
        records = json.loads((out / f"posterior-{seed}.json").read_text())
        assert [(i, o) for i, o, _, _ in records] == [
            (r["scenario"], r["opponent"]) for r in test
        ]
        counts.update(t for _, _, t, _ in records)
        drift.extend(d for _, _, _, d in records)
    summary = {
        "root_derivative_by_second_separation": gradient_probe(model, engine),
        "max_posterior_shift_through_move_22": max(drift),
        "mean_peak_posterior_shift_through_move_22": float(np.mean(drift)),
        "planning_columns": [
            "cost",
            "four_left_tv",
            "three_left_tv",
            "accuracy_1",
            "accuracy_2",
        ],
        "validation_by_seed": data,
        "validation_means": {k: np.mean(v, axis=0).tolist() for k, v in data.items()},
        "cost_columns": ["original", "backward_aligned"],
        "costs_by_seed": costs,
        "first_true_posterior_above_99_percent_zero_if_never": dict(counts),
    }
    for start, rows in costs.items():
        a = np.asarray(rows)
        summary[str(start)] = {
            "means": a.mean(axis=0).tolist(),
            "change": interval(a[:, 1] - a[:, 0]),
        }
    save_json(out / "summary.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--replay-seed", type=int, choices=range(5))
    options = parser.parse_args()
    torch.set_num_threads(1)
    env = make_engine(make_task("navigation"))
    try:
        if options.replay_seed is None:
            summarize(options, env)
        else:
            replay(options, env, options.replay_seed)
    finally:
        env.close()
