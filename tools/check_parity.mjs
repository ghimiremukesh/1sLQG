import assert from "node:assert/strict";
import fs from "node:fs";
import {
  loadPolicies,
  newGame,
  treeAction,
  actorAction,
  advance,
  stageScore,
  distances,
} from "../navigation.mjs";

const assets = new URL("../assets/", import.meta.url);
const manifest = JSON.parse(
  fs.readFileSync(new URL("navigation.json", assets)),
);
const bytes = fs.readFileSync(new URL("navigation.f32", assets));
const policies = loadPolicies(
  manifest,
  bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength),
);
// Fix the public geometry and policy random draws. Changing only the private
// goal must leave the initial view identical. Changing P2's current control
// must leave P1's control and its Bayesian update identical.
for (const model of Object.values(policies)) {
  for (const prior of [0.25, 0.5, 0.75]) {
    const setup = (goalDraw) => {
      const draws = [0.2, 0.4, 0.6, 0.8, goalDraw];
      return newGame(model, manifest, prior, "random", () => draws.shift() ?? 0.4);
    };
    const left = setup(0), right = setup(0.99), otherControl = setup(0);
    assert.deepEqual(left.view(), right.view());
    assert.deepEqual(left.view().belief, [prior, 1 - prior]);
    assert.equal(left.view().lastCommand, null);
    assert.equal(left.view().command, undefined);
    for (let k = 0; k < manifest.steps; k++) {
      const a = left.move([0, 0]), b = otherControl.move([k ? 0 : 1, 0]);
      if (k === 0) {
        assert.deepEqual(a.lastCommand, b.lastCommand);
        assert.deepEqual(a.belief, b.belief);
      }
      assert.deepEqual(left.view().lastCommand, a.lastCommand);
      assert.equal(a.command, undefined);
    }
  }
}
const rows = JSON.parse(fs.readFileSync(process.argv[2]));
const worst = { command: 0, posterior: 0, state: 0, score: 0 };
function compare(key, got, ref) {
  const err = Math.max(...got.map((x, i) => Math.abs(x - ref[i])));
  assert(Number.isFinite(err));
  worst[key] = Math.max(worst[key], err);
}
for (const row of rows) {
  const model = policies[row.name],
    steps = row.turns.length;
  let x = row.state,
    p = row.prior,
    prev = [0, 0, 0, 0],
    h = Array(64).fill(0),
    score = 0;
  for (const [k, t] of row.turns.entries()) {
    const a = model.gains
      ? treeAction(model, x, p, steps - k, row.goal, t.draw)
      : actorAction(
          model,
          x,
          prev,
          p,
          row.prior,
          (steps - k) / steps,
          h,
          row.goal,
          t.draw,
        );
    x = advance(x, a.command, t.v);
    score += stageScore(a.command, t.v);
    p = a.posterior;
    prev = [...a.command, ...t.v];
    h = a.hidden ?? h;
    compare("command", a.command, t.u);
    compare("posterior", p, t.posterior);
    compare("state", x, t.state);
  }
  const [d1, d2] = distances(x, manifest.targets[row.goal]);
  compare("score", [score + d1 * d1 - d2 * d2], [row.cost]);
}
console.log(
  rows.length +
    " trajectories, " +
    rows.reduce((n, r) => n + r.turns.length, 0) +
    " moves",
  worst,
);
for (const key of Object.keys(worst))
  assert(worst[key] < 0.0001, key + " exceeds tolerance");
