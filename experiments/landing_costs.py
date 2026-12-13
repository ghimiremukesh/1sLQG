"""Recover the weighted landing costs from paired PyBullet trajectories."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import torch

from oslqg_bench.engines import make_engine
from oslqg_bench.experiment import restore, save_json
from oslqg_bench.rollout import rollout
from oslqg_bench.tasks import make_task


def components(task, row):
    trace = row["trace"]
    state = np.asarray(trace["state"][-1])
    i = row["type"]
    goal = task.targets[i]
    weights = np.array([1, 20, 1] if i == 0 else [20, 1, 1])
    u, v = (np.asarray(trace[key]) for key in ("p1", "p2"))
    terms = {
        "p1_error": float(weights @ (state[:3] - goal) ** 2),
        "p2_error": float(weights @ (state[6:9] - goal) ** 2),
        "effort": float(0.05 * (0.18 * (u**2).sum() - 0.6 * (v**2).sum())),
        "cost": row["cost"],
    }
    total = terms["p1_error"] - terms["p2_error"] + terms["effort"]
    np.testing.assert_allclose(total, row["cost"], atol=1e-9, rtol=0)
    return terms


def replay(report, cache, episodes, policies, engine, task):
    def model(name, digest):
        content = policies.read(name)
        if hashlib.sha256(content).hexdigest() != digest:
            raise ValueError(f"Unexpected checkpoint {name}")
        checkpoint = cache / "policy.pt"
        checkpoint.write_bytes(content)
        return restore(checkpoint, "cpu")[1].eval()

    frozen = report["frozen"]
    opponent = "ppo-1729"
    opp_hash = frozen["opponents"][opponent]
    p2 = model("pool-1729/ppo.pt", opp_hash).p2
    pairs = []
    for seed in range(5):
        runs = {}
        for tag in ("riccati", "immediate"):
            doc = json.loads(episodes.read(f"seed-{seed}/test/{tag}.json"))
            digest = frozen["policies"][f"{seed}/{tag}"]
            if doc["checkpoint"] != digest or doc["opponents"][opponent] != opp_hash:
                raise ValueError("Episode and checkpoint hashes disagree.")
            p1 = model(f"seed-{seed}/policies/{tag}.pt", digest)
            runs[tag] = {}
            for saved in doc["episodes"]:
                if saved["opponent"] != opponent:
                    continue
                idx = saved["scenario"]
                row, _ = rollout(task, engine, p1, p2, idx, 30, doc["mode"], trace=True)
                for field in ("reset_seed", "type", "prior", "decisions"):
                    if row[field] != saved[field]:
                        raise ValueError(
                            f"Replay differs at {seed}/{tag}/{idx}/{field}"
                        )
                np.testing.assert_allclose(
                    row["cost"], saved["cost"], rtol=0, atol=1e-8
                )
                if row["decisions"] != 30 or idx in runs[tag]:
                    raise ValueError("Expected distinct, full-duration PPO episodes.")
                runs[tag][idx] = (row["type"], components(task, row))
            if set(runs[tag]) != set(range(1_000_000, 1_000_100)):
                raise ValueError("Incomplete test split.")
        for idx, (kind, a) in runs["riccati"].items():
            other, b = runs["immediate"][idx]
            if other != kind:
                raise ValueError("Unpaired types.")
            pairs.append(
                {
                    "seed": seed,
                    "scenario": idx,
                    "type": kind + 1,
                    "riccati": a,
                    "immediate": b,
                }
            )
        print(f"Verified seed {seed}", flush=True)
    return pairs


def compare(path):
    report = json.loads(path.read_text())
    if report["task"] != "flight-landing":
        raise ValueError("Supply the PyBullet landing report.")
    files = [
        path.with_name(f"flight-landing-{kind}.zip")
        for kind in ("episodes", "policies")
    ]
    for file in files:
        if (
            hashlib.sha256(file.read_bytes()).hexdigest()
            != report["archives"][file.name]
        ):
            raise ValueError(f"Archive hash mismatch for {file}")
    torch.set_num_threads(1)
    task = make_task(report["task"])
    engine = make_engine(task)
    try:
        with (
            TemporaryDirectory() as cache,
            ZipFile(files[0]) as episodes,
            ZipFile(files[1]) as policies,
        ):
            pairs = replay(report, Path(cache), episodes, policies, engine, task)
    finally:
        engine.close()
    summary = {}
    for group in (1, 2, "all"):
        sample = [r for r in pairs if group == "all" or r["type"] == group]
        summary[str(group)] = {
            "count": len(sample),
            "riccati_minus_immediate": {
                k: fmean(r["riccati"][k] - r["immediate"][k] for r in sample)
                for k in sample[0]["riccati"]
            },
        }
    return {"opponent": "ppo-1729", "summary": summary, "pairs": pairs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = compare(args.report)
    save_json(args.output, result)
    print(json.dumps(result["summary"], indent=2))
