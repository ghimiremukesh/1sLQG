"""Check frozen opponents, pair native scenarios and score full-duration policies."""

import argparse
import json
from pathlib import Path

import numpy as np

from oslqg_bench.experiment import save_json
from oslqg_bench.report import interval, paired
from oslqg_bench.rollout import scenario
from oslqg_bench.tasks import make_task

START = 1200000
COUNT = 100


def check_trace(task, row):
    tr = row["trace"]
    n = row["decisions"]
    assert len(tr["state"]) == len(tr["belief"]) == n + 1
    assert tr["belief"][0] == row["prior"] and tr["belief"][1] == row["first_posterior"]
    costs = [
        task.cost(np.array(x), np.array(u), np.array(v), row["type"], j == n - 1)
        for j, (x, u, v) in enumerate(
            zip(tr["state"][1:], tr["p1"], tr["p2"], strict=True)
        )
    ]
    np.testing.assert_allclose(costs, tr["stage_cost"], atol=1e-12, rtol=0)
    np.testing.assert_allclose(sum(costs), row["cost"], atol=1e-12, rtol=0)


def score(root):
    lq = json.loads((root / "model.json").read_text())
    task = make_task(lq["task"])
    report = Path("docs/results") / (task.name + ".json")
    bank = json.loads(report.read_text())["frozen"]["opponents"]
    opponents = {"passive": "passive", "myopic": "myopic", "random": "random", **bank}
    assert len(opponents) == 5 and task.steps == lq["K"]
    contexts = {i: scenario(i)[:3] for i in range(START, START + COUNT)}
    keys = {(o, i) for o in opponents for i in contexts}
    records = []
    for mode, seed in [("immediate", 0), *(("learned", i) for i in range(5))]:
        doc = json.loads((root / f"{mode}-{seed}.json").read_text())
        cfg = doc["config"]
        assert (
            doc["mode"],
            doc["timing"],
            doc["updates"],
            doc["start"],
            doc["scenarios"],
        ) == (mode, "simultaneous", 300, START, COUNT)
        assert (
            cfg["full_horizon"]
            and cfg["depth"] == cfg["steps"] == doc["steps"] == task.steps
        )
        assert (
            cfg["task"] == task.name
            and cfg["seed"] == seed
            and doc["opponents"] == opponents
        )
        assert doc["checkpoint"] == lq["policies"][seed]["sha256"]
        assert doc["actuator_noise"] == doc["online"] == 0
        rows = doc["episodes"]
        assert (
            len(rows) == len(keys)
            and {(r["opponent"], r["scenario"]) for r in rows} == keys
        )
        for r in rows:
            reset, p, t = contexts[r["scenario"]]
            assert (reset, p.tolist(), t) == (r["reset_seed"], r["prior"], r["type"])
            assert 1 <= r["decisions"] <= task.steps and (
                r["decisions"] == task.steps or r["native_terminated"]
            )
            if r["scenario"] == START:
                check_trace(task, r)
        if mode == "immediate":
            baseline = rows
        by_opponent = {
            o: float(np.mean([r["cost"] for r in rows if r["opponent"] == o]))
            for o in opponents
        }
        additional = {}
        if task.name == "flight-bullet":
            replay = json.loads((root / f"{mode}-{seed}.altitudes").read_text())
            ppo = {r["scenario"]: r for r in rows if r["opponent"] == "ppo-1729"}
            assert len(replay) == COUNT and {x["i"] for x in replay} == set(ppo)
            for x in replay:
                ref = ppo[x["i"]]
                assert (
                    abs(ref["cost"] - x["cost"]) < 1e-10
                    and ref["decisions"] == x["steps"]
                )
                assert ref["native_terminated"] == (min(x["p1"], x["p2"]) < 0.12)
            stops = [r for r in replay if r["steps"] < task.steps]
            additional = {
                "ppo_early": len(stops),
                "ppo_p2_only": sum(r["p1"] >= 0.12 > r["p2"] for r in stops),
            }
        records.append(
            {
                **additional,
                "mode": mode,
                "seed": seed,
                "by_opponent": by_opponent,
                "worst": max(by_opponent.values()),
                "uniform": float(np.mean(list(by_opponent.values()))),
                "early": sum(r["decisions"] < task.steps for r in rows),
                "paired": paired(rows, baseline),
            }
        )
    summary = {}
    for label in ("worst", "uniform"):
        base = records[0][label]
        values = [d[label] for d in records[1:]]
        summary[label] = {
            "immediate": base,
            "learned": float(np.mean(values)),
            "change": interval(np.array(values) - base),
        }
    return {
        "task": task.name,
        "start": START,
        "count": COUNT,
        "opponents": opponents,
        "summary": summary,
        "runs": records,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    result = score(args.root)
    save_json(args.root / "scores.json", result)
    print(json.dumps(result["summary"], indent=2))
