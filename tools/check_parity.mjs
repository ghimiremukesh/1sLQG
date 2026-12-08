import assert from "node:assert/strict";
import fs from "node:fs";
import {
  loadPolicies,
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
