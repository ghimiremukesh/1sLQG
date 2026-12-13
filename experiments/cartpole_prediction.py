"""Replay recorded controls open loop from each observed CartPole state."""

import argparse
import json
from pathlib import Path

import numpy as np

from oslqg_bench.tasks import make_task


def errors(trace, model, steps):
    states = np.array(trace["state"])
    commands = np.column_stack([trace["p1"], trace["p2"]])
    if len(commands) != len(states) - 1 or steps > len(commands):
        raise ValueError("Incomplete CartPole trace")
    x = states[:-steps]
    for i in range(steps):
        x = x @ model.A.T + commands[i : i + len(x)] @ np.hstack([model.B1, model.B2]).T
    return x - states[steps:]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evaluations", type=Path, nargs="+")
    traces = []
    for file in parser.parse_args().evaluations:
        doc = json.loads(file.read_text())
        if doc["config"]["task"] != "cartpole" or doc["actuator_noise"] != 0:
            raise ValueError("Expected CartPole with no actuator noise")
        traces.extend(r["trace"] for r in doc["episodes"] if "trace" in r)
    for matched in [False, True]:
        for k in [1, 4]:
            model = make_task("cartpole", bullet_substeps=matched)
            delta = np.vstack([errors(t, model, k) for t in traces])
            print(
                "substeps",
                matched,
                "horizon",
                k,
                "windows",
                len(delta),
                "RMSE",
                np.sqrt(np.mean(delta**2, 0)),
            )
