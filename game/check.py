"""Test the deployed JavaScript in both roles against the Python policies."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

from oslqg_bench.lq.amortized_security import CommonPolicy
from oslqg_bench.tasks import make_task

JS = """
import {pairedGame} from "./navigation.mjs";
import {readFileSync} from "node:fs";
import assert from "node:assert/strict";
const read=(name)=>JSON.parse(readFileSync("./assets/"+name+".json","utf8"));
const m=read("navigation"), weights=read("pair");
for(const c of JSON.parse(readFileSync(0,"utf8"))){
 const random=[...c.draws],game=pairedGame(weights,m,c.prior,"random",c.role,()=>random.shift());
 const start=game.view();
 assert.equal("privateGoal" in start,c.role==="p1");
 assert.equal("belief" in start,c.role==="p2");
 assert.equal(start.result,undefined);
 const views=c.moves.map(a=>game.move(a));
 assert(views.slice(0,-1).every(frame=>!frame.result));
 const last=views.at(-1);
 assert.equal(last.result.goal,c.kind);
 assert.equal(last.count,25);
 assert.deepEqual(game.move([1,1]),last);
 console.log(JSON.stringify({states:last.history,commands:views.map(f=>f.lastCommand),score:last.result.score}));
}
"""


def check(folder):
    net = CommonPolicy.load(
        Path(__file__).resolve().parents[1]
        / "results/simultaneous/amortized/navigation.npz"
    )
    task = make_task("navigation")
    rng = np.random.default_rng(31)
    cases = []
    expected = []
    for a in (0.25, 0.5, 0.75):
        for i in range(2):
            for role in ("p1", "p2"):
                for moves in (
                    rng.uniform(-1, 1, (25, 2)),
                    np.ones((25, 2)),
                    np.zeros((25, 2)),
                ):
                    draws = rng.random(4)
                    x = np.r_[2 * draws[:2] - 1, 0.0, 0.0, 2 * draws[2:] - 1, 0.0, 0.0]
                    pair = net(x, [a, 1 - a])
                    states = [x]
                    other = []
                    cost = 0.0
                    for t, command in enumerate(moves):
                        if role == "p1":
                            u = command
                            v = np.clip(pair.p2.action(moves[:t]), -1, 1)
                            other.append(v)
                        else:
                            v = command
                            u = np.clip(pair.p1(i).action(moves[:t]), -1, 1)
                            other.append(u)
                        x = task.A @ x + task.B1 @ u + task.B2 @ v
                        states.append(x)
                        cost += task.cost(x, u, v, i, t == 24)
                    cases.append(
                        {
                            "kind": i,
                            "draws": [*draws, 0.99 if i else 0.01],
                            "moves": moves.tolist(),
                            "role": role,
                            "prior": a,
                        }
                    )
                    expected.append((states, other, cost if role == "p2" else -cost))
    lines = subprocess.check_output(
        ["node", "--input-type=module", "-e", JS],
        cwd=folder,
        input=json.dumps(cases),
        text=True,
    ).splitlines()
    for line, values in zip(lines, expected, strict=True):
        actual = json.loads(line)
        for key, y in zip(("states", "commands", "score"), values, strict=True):
            np.testing.assert_allclose(actual[key], y, rtol=0, atol=1e-11)
    print(len(lines), "rounds verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    check(parser.parse_args().folder)
