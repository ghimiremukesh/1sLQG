"""Independent Torch evaluation of JAX CAMS policies and tree checkpoints."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from oslqg_bench.full_horizon import FullHorizonPlanner
from oslqg_bench.lq.primal_response import best_response, common_response
from oslqg_bench.lq.security import HistoryPolicy
from oslqg_bench.tasks import make_task

from .cams_inputs import ROOT
from .fit_security import problem
from .p1_homing import probabilities


def command(raw, scale):
    """A null scale denotes unbounded output in both training and replay."""
    return raw if scale is None else scale * raw.tanh()


def network(w, x, p, k, scale, side, *, previous=None):
    """Decode a policy. The delayed TwoArmLift variant reads only past P2 moves."""
    moves = _network(w, x, p, k, scale, side)
    if side != "a" or "a/delayed" not in w or k == 0:
        return moves
    if previous is None or previous.shape != moves[0][:, 0].shape:
        raise ValueError("Missing previous P2 command")
    return moves[0] - previous[:, None, :], moves[1]


def _network(w, x, p, k, scale, side):
    if k == 0:
        mu = (
            w[side + "/root_mu"].unsqueeze(0).expand(len(x), -1, -1)
            if side == "a"
            else w["b/root_mu"][None].expand(len(x), -1)
        )
        if side == "b":
            return command(mu, scale)
        return command(mu, scale), w["a/root_logits"].softmax(-1)[None].expand(
            len(x), -1, -1
        )
    stem = f"{side}/step{k}/Dense_"

    def layer(h, n):
        return h @ w[stem + str(n) + "/kernel"] + w[stem + str(n) + "/bias"]

    h = layer(layer(torch.cat((x, p[:, :1]), 1), 0).relu(), 1)
    h = h.tanh() if scale is None else h.relu()
    mu = command(layer(h, 2), scale)
    if side == "b":
        return mu
    if stem + "3/bias" in w:
        law = layer(h, 3).view(-1, 2, 2)
    else:
        law = x.new_tensor([[50.0, -50.0], [-50.0, 50.0]])[None].expand(len(x), -1, -1)
    return mu.view(len(x), 2, -1), law.softmax(-1)


def stage(g, u, v):
    return (
        0.5 * g["tau"] * ((u * (u @ g["R"][0])).sum(-1) - (v * (v @ g["S"][0])).sum(-1))
    )


def terminal(g, x):
    return 0.5 * torch.einsum("bi,tij,bj->bt", x, g["Q"], x) + x @ g["q"].T + g["c"]


def posterior(prob):
    """Normalize each reached branch, even if its marginal mass is below 1e-8."""
    mass = prob.sum(-1, keepdim=True)
    return prob / torch.where(mass > 0, mass, torch.ones_like(mass))


def enumerate_cost(g, w, scale, plan=None, trace=False, *, training=False):
    """P2 sees the prefix only. A response table has a single row per past history."""
    x, p = g["x"][None], g["p"][None]
    mass = p
    value = x.new_zeros(())
    saved = []
    sep = []
    for k in range(int(g["K"])):
        mu, law = network(w, x, p, k, scale, "a")
        n = len(x)
        v = (
            network(w, x, p, k, scale, "b")
            if plan is None
            else plan[n - 1 : 2 * n - 1] * np.sqrt(n)
        )
        if trace:
            saved.append(v / np.sqrt(n))
            sep.append((mu[:, 0] - mu[:, 1]).norm(dim=1).min())
        mass = (mass[:, :, None] * law).transpose(1, 2).reshape(-1, 2)
        prob = (p[:, :, None] * law).transpose(1, 2).reshape(-1, 2)
        # Retain the original loss for optimization and primal diagnostics.
        # Re-score each feasible P2 deviation using the policy used in joint play.
        if training or plan is None:
            p = prob / prob.sum(-1, keepdim=True).clamp_min(1e-8)
        else:
            p = posterior(prob)
        u = mu.flatten(0, 1)
        v = v.repeat_interleave(2, 0)
        value = value + mass.sum(1) @ stage(g, u, v)
        x = x.repeat_interleave(2, 0) @ g["A"].T + u @ g["B1"].T + v @ g["B2"].T
    value = value + (mass * terminal(g, x)).sum()
    if trace:
        torch.testing.assert_close(mass.sum(0), g["p"])
        return float(value), torch.cat(saved), min(sep).item()
    return value


def search(g, w, scale, iters=50):
    from scipy.optimize import minimize

    pair, plan, _sep = enumerate_cost(g, w, scale, trace=True)

    def objective(z):
        v = torch.from_numpy(z).reshape_as(plan).requires_grad_()
        loss = -enumerate_cost(g, w, scale, v, training=True)
        return loss.item(), torch.autograd.grad(loss, v)[0].numpy().ravel()

    results = []
    bounded = []
    factors = torch.cat(
        [plan.new_full((2**k, 1), np.sqrt(2**k)) for k in range(int(g["K"]))]
    )

    def record(candidate):
        value, _, distance = enumerate_cost(g, w, scale, candidate, True)
        if distance > 0 and np.isfinite(value):
            results.append((value, distance, candidate))
        if scale is None:
            return
        limits = scale / factors
        clipped = candidate.clamp(-limits, limits)
        val, _, dist = enumerate_cost(g, w, scale, clipped, True)
        if dist > 0 and np.isfinite(val):
            bounded.append(val)

    for initial in (plan, torch.zeros_like(plan)):
        record(initial)
        r = minimize(
            objective,
            initial.numpy().ravel(),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": iters, "ftol": 1e-12, "gtol": 1e-9},
        )
        record(torch.from_numpy(r.x).reshape_as(plan))
    if not results:
        raise ArithmeticError("Indistinguishable branches")
    B, distance, chosen = max(results, key=lambda item: item[0])
    return {
        "pair": pair,
        "B": B,
        "sep": distance,
        "kind": "feasible response",
        "se": 0.0,
        "max_control": float((chosen * factors).abs().max()),
        "bounded_lower": max(bounded) - g["hi"].item() if bounded else None,
    }, chosen


def prefix_floor(g, w, scale, policy, game, depth=14):
    """Sum all prefixes exactly; let P1 choose its best possible tail for each type."""
    from oslqg_bench.lq.security import SequenceGame

    seq = SequenceGame.condense(game, g["x"].numpy())
    n = seq.steps * seq.du
    mat = np.column_stack([policy.gain.reshape(-1, n), policy.offset.ravel()])
    floors, center, _, H = seq._responses(mat)
    cut = depth * seq.du
    if not 0 < depth <= seq.steps:
        raise ValueError(depth)
    W = H[:, :cut, :cut]
    if cut < n:
        W = W - H[:, :cut, cut:] @ np.linalg.solve(H[:, cut:, cut:], H[:, cut:, :cut])
    offset, gain = torch.tensor(policy.offset), torch.tensor(policy.gain)
    x, mass = g["x"][None], g["p"][None]
    past = x.new_empty((1, 0))
    previous = None
    for k in range(depth):
        p = mass / mass.sum(1, keepdim=True)
        u, law = network(w, x, p, k, scale, "a", previous=previous)
        v = offset[k] + past @ gain[k, :, :k].flatten(1).T
        if "a/delayed" in w:
            previous = v.repeat_interleave(2, 0)
        mass = (mass[:, :, None] * law).transpose(1, 2).reshape(-1, 2)
        past = torch.cat((past.repeat_interleave(2, 0), u.flatten(0, 1)), 1)
        x = (x @ g["A"].T + v @ g["B2"].T).repeat_interleave(2, 0) + u.flatten(
            0, 1
        ) @ g["B1"].T
    torch.testing.assert_close(mass.sum(0), g["p"])
    total = 0.0
    for i in range(2):
        diff = past - torch.from_numpy(center[i, :cut])
        total += mass[:, i] @ (
            floors[i] + 0.5 * ((diff @ torch.from_numpy(W[i])) * diff).sum(1)
        )
    return total.item()


def sample_cost(g, w, scale, policy, seed, game, n=8192):
    # Independent paths sampled under the marginal law, integrating out type.
    # P2's fixed affine response reads physical controls, never labels.
    rng = torch.Generator().manual_seed(seed)
    offset = torch.tensor(policy.offset)
    gain = torch.tensor(policy.gain)
    kmax, d = offset.shape
    x, p = g["x"].expand(n, -1), g["p"].expand(n, -1)
    past = x.new_zeros((n, kmax * d))
    cost = x.new_zeros(n)
    previous = None
    for k in range(kmax):
        mu, law = network(w, x, p, k, scale, "a", previous=previous)
        v = offset[k] + past[:, : k * d] @ gain[k, :, :k].reshape(d, k * d).T
        previous = v
        prob = p[:, :, None] * law
        idx = (
            torch.rand(n, generator=rng, dtype=x.dtype) >= prob[:, :, 0].sum(1)
        ).long()
        ids = torch.arange(n)
        u = mu[ids, idx]
        past[:, k * d : (k + 1) * d] = u
        z = prob[ids, :, idx]
        p = z / z.sum(-1, keepdim=True)
        cost += stage(g, u, v)
        x = x @ g["A"].T + u @ g["B1"].T + v @ g["B2"].T
    cost += (p * terminal(g, x)).sum(-1)
    from oslqg_bench.lq.security import SequenceGame

    seq = SequenceGame.condense(game, g["x"].numpy())
    floors = torch.from_numpy(seq.best_response(policy)[0])
    residual = cost - p @ floors
    if residual.min() < -1.0e-8:
        raise ArithmeticError("Path below typewise minimum")
    # Simultaneous one-sided Hoeffding bounds over 2 games, 5 seeds, 9 checkpoints,
    # and 6 truncation levels. Independence is needed across draws, not checkpoints.
    caps = cost.new_tensor([0.002, 0.01, 0.02, 0.05, 0.2, 1.0])
    means = torch.minimum(residual[:, None], caps).mean(0)
    penalty = caps * np.sqrt(np.log(2 * 5 * 9 * len(caps) / 0.05) / (2 * n))
    lower = (means - penalty).max() + g["p"] @ floors - g["hi"]
    return {
        "B": cost.mean().item(),
        "se": cost.std().item() / np.sqrt(n),
        "kind": "sampled affine response",
        "confidence_lower": lower.item(),
        "capped_means": means.tolist(),
        "draws": n,
    }


def read(path):
    with np.load(path) as d:
        return {k: torch.from_numpy(d[k]) for k in d.files}


def score(folder, games):
    doc = json.loads((folder / "train.json").read_text())
    name = doc["game"]
    g = read(games / f"{name}.npz")
    k = int(g["K"])
    if k > 10:
        game = FullHorizonPlanner(make_task(name), k, 64, "cpu").game
        with np.load(ROOT / "cams-lq" / f"{name}.npz") as data:
            policy = HistoryPolicy(data["offset"], data["gain"])
    else:
        game = problem(name)[0]
    for key in ("A", "B1", "B2", "Q", "q", "R", "S", "c"):
        torch.testing.assert_close(g[key], getattr(game, key), rtol=0, atol=0)
    for row in doc["rows"]:
        w = read(folder / f"{row['step']}.npz")
        if "logits" in w:
            ans = best_response(game, probabilities(w["logits"], k), g["x"], g["p"])
            r = {"B": ans.value, "kind": "exact response", "se": 0.0}
        elif "strengths" in w:
            r = {
                "B": common_response(game, w["strengths"], g["x"], g["p"]),
                "kind": "exact response",
                "se": 0.0,
            }
        elif k == 10:
            r, witness = search(g, w, doc["scale"])
            np.save(folder / f"response-{row['step']}.npy", witness.numpy())
            if row["step"] == 0 and not doc["samples"]:
                np.testing.assert_allclose(
                    r["pair"], doc["initial"], atol=1e-9, rtol=1e-10
                )
        else:
            r = sample_cost(g, w, doc["scale"], policy, 70000 + doc["seed"], game)
            r["prefix_lower"] = (
                prefix_floor(g, w, doc["scale"], policy, game) - g["hi"].item()
            )
            r["lower"] = max(r["prefix_lower"], r["confidence_lower"])
        if "lower" not in r:
            r["lower"] = r["B"] - g["hi"].item()
        row.update(
            r,
            excess=r["B"] - g["hi"].item(),
            upper=(r["B"] - g["lo"].item() if r["kind"] == "exact response" else None),
        )
    print(folder.name, doc["rows"][-1]["excess"], flush=True)
    (folder / "score.json").write_text(
        json.dumps(doc, allow_nan=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("games", type=Path)
    parser.add_argument("folders", nargs="+", type=Path)
    args = parser.parse_args()
    for f in args.folders:
        if (f / "train.json").exists() and not (f / "score.json").exists():
            score(f, args.games)
